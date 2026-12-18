//! Only the 13 global layers grow with context. The local and draft rings
//! reserve a whole prompt chunk beyond the window for parallel writes.
//! Snapshots store just live rows in chronological order across ring wrap.

use super::*;
use crate::dflash2::DFlash2State;
use crate::engine::{DecodeStateApi, Persistence, PrefixVisitor, Segment, SnapshotApi};
use crate::metal::MetalContext;
use crate::tensor::DType;
use std::io::Read;

const GLOBAL: usize = LAYERS / 4;
pub(super) const PER_TOKEN: usize = GLOBAL * 4 * KV;
const SLOTS: usize = WINDOW + PREFILL;
const DRAFT_WIDTH: usize = 1024;
const DRAFT_LAYERS: usize = 5;

pub struct State {
    pub(super) pos: usize,
    pub(super) kv: Vec<[Tensor; 2]>,
    pub(super) draft: Option<DFlash2State>,
    pub(super) pending: Option<super::spec::Verification>,
    capacity: usize,
    max: usize,
}

pub struct Snapshot {
    pos: usize,
    rings: Vec<Tensor>,
}

fn layout(pos: usize, tensors: impl IntoIterator<Item = Tensor>) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec())];
    out.extend(tensors.into_iter().map(|t| Segment::tensor(&t)));
    out
}

impl SnapshotApi for Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.rings.iter().map(Tensor::byte_len).sum()
    }
    fn layout(&self) -> Result<Vec<Segment>> {
        Ok(layout(self.pos, self.rings.iter().cloned()))
    }
}

fn pair(ctx: &MetalContext, slots: usize) -> Result<[Tensor; 2]> {
    let alloc = || Tensor::zeros(ctx, &[slots, KV], DType::F16);
    Ok([alloc()?, alloc()?])
}

impl Glimmer {
    /// Count checkpoint rows separately. A warm-up snapshot only has
    /// four live rows, while planning reserves each full sliding window.
    pub(super) fn session_cost(&self, capacity: usize, checkpoint_rows: usize) -> u64 {
        let local = (LAYERS - GLOBAL) * 4 * KV;
        let draft =
            if self.draft.is_some() { DRAFT_LAYERS * 4 * DRAFT_WIDTH } else { 0 };
        let slots = self.draft.as_ref().map_or(0, |d| d.config.ring_slots);
        (capacity * PER_TOKEN
            + local * SLOTS
            + draft * slots
            + checkpoint_rows * (local + draft)) as u64
    }
    pub(super) fn state(&self, ctx: &MetalContext, capacity: usize) -> Result<State> {
        let capacity = capacity.max(1);
        let max = (self.context + VERIFY).min(CONTEXT);
        ensure!(capacity <= max, "Glimmer capacity {capacity} exceeds {max}");
        let kv = (0..LAYERS)
            .map(|i| pair(ctx, if local(i) { SLOTS } else { capacity }))
            .collect::<Result<_>>()?;
        let draft = self
            .draft
            .as_ref()
            .map(|d| DFlash2State::new(ctx, &d.config))
            .transpose()?;
        Ok(State { kv, pos: 0, capacity, max, draft, pending: None })
    }
}

/// The two runs of physical slots covering the window ending before pos.
pub(super) fn runs(pos: usize, slots: usize) -> [(usize, usize); 2] {
    let len = pos.min(WINDOW);
    let start = (pos - len) % slots;
    let first = len.min(slots - start);
    [(start, first), (0, len - first)]
}

impl State {
    fn rings(&self) -> impl Iterator<Item = &Tensor> {
        self.kv
            .iter()
            .enumerate()
            .filter(|(i, _)| local(*i))
            .flat_map(|(_, kv)| kv)
            .chain(self.draft.iter().flat_map(|d| d.k_rings.iter().chain(&d.v_rings)))
    }
    fn window(&self, pos: usize) -> Result<Vec<Tensor>> {
        let mut out = Vec::new();
        for t in self.rings() {
            let slots = t.shape()[0];
            let width = t.numel() / slots;
            for (start, count) in runs(pos, slots) {
                if count > 0 {
                    out.push(t.view(start * width, &[count * width])?);
                }
            }
        }
        Ok(out)
    }
    fn take(&self, ctx: &MetalContext, pos: usize) -> Result<Snapshot> {
        let rings = self
            .window(pos)?
            .into_iter()
            .map(|t| Tensor::from_bytes(ctx, t.raw_bytes(), t.shape(), t.dtype()))
            .collect::<Result<_>>()?;
        Ok(Snapshot { pos, rings })
    }
}

impl DecodeStateApi for State {
    type Snapshot = Snapshot;
    fn pos(&self) -> usize {
        self.pos
    }
    fn advance(&mut self, n: usize) {
        self.pos += n;
    }
    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.pending = None;
        if let Some(d) = &self.draft {
            d.reset_rng();
        }
        Ok(())
    }
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(tokens <= self.max, "Glimmer context exceeds {} tokens", self.max);
        let cap = tokens.max(2 * self.capacity).min(self.max);
        for (i, old) in self.kv.iter_mut().enumerate() {
            if local(i) {
                continue;
            }
            let new = pair(ctx, cap)?;
            for (a, b) in new.iter().zip(old.iter()) {
                a.view(0, &[self.pos * KV])?
                    .write_bytes(&b.raw_bytes()[..self.pos * KV * 2])?;
            }
            *old = new;
        }
        self.capacity = cap;
        Ok(())
    }
    fn bytes(&self) -> usize {
        self.kv.iter().flatten().map(Tensor::byte_len).sum::<usize>()
            + self.draft.as_ref().map_or(0, DFlash2State::bytes)
    }
    fn snapshot(&self, ctx: &MetalContext) -> Result<Snapshot> {
        self.take(ctx, self.pos)
    }
    fn can_snapshot_at(&self) -> bool {
        true
    }
    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Snapshot>> {
        // A rejected verify suffix may already have written VERIFY-1 slots.
        if fed_from > pos
            || pos > self.pos
            || self.pos + VERIFY - pos.saturating_sub(WINDOW) > SLOTS
        {
            return Ok(None);
        }
        self.take(ctx, pos).map(Some)
    }
    fn restore(&mut self, _ctx: &MetalContext, s: &Snapshot) -> Result<()> {
        ensure!(s.pos <= self.capacity, "snapshot exceeds context");
        let dst = self.window(s.pos)?;
        ensure!(dst.len() == s.rings.len(), "incompatible Glimmer snapshot");
        for (a, b) in dst.iter().zip(&s.rings) {
            a.write_bytes(b.raw_bytes())?;
        }
        self.pos = s.pos;
        self.pending = None;
        Ok(())
    }
    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix exceeds source");
        self.ensure_capacity(ctx, tokens)?;
        for (i, kv) in self.kv.iter().enumerate() {
            if local(i) {
                continue;
            }
            for (a, b) in kv.iter().zip(&from.kv[i]) {
                a.view(0, &[tokens * KV])?
                    .write_bytes(&b.raw_bytes()[..tokens * KV * 2])?;
            }
        }
        Ok(())
    }
    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        v: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        for (i, kv) in self.kv.iter().enumerate() {
            if !local(i) {
                for t in kv {
                    v.rows(t, 0, tokens, written - tokens, KV)?;
                }
            }
        }
        Ok(())
    }
    fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(layout(self.pos, self.window(self.pos)?))
    }
}

impl Persistence for Glimmer {
    fn persistence_format(&self) -> Option<String> {
        self.draft.is_none().then(|| "glimmer15-f16-v1".into())
    }
    fn read_snapshot(&self, ctx: &MetalContext, r: &mut dyn Read) -> Result<Snapshot> {
        let mut bytes = [0; 8];
        r.read_exact(&mut bytes)?;
        let pos = usize::try_from(u64::from_le_bytes(bytes))?;
        ensure!(self.draft.is_none() && pos <= CONTEXT, "invalid Glimmer snapshot");
        let mut rings = Vec::new();
        for _ in 0..2 * (LAYERS - GLOBAL) {
            for (_, n) in runs(pos, SLOTS) {
                if n == 0 {
                    continue;
                }
                let t = Tensor::zeros(ctx, &[n * KV], DType::F16)?;
                t.fill_from(r)?;
                rings.push(t);
            }
        }
        crate::engine::expect_layout_end(r, "Glimmer snapshot")?;
        Ok(Snapshot { pos, rings })
    }
}
