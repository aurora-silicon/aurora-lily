//! Session state, ring/KV cache allocation, snapshots, restores, and
//! short-convolution rollback helpers for [`Inkling2GraphExec`].

use super::*;

/// The `sconv_rollback` table for `slots` and their verify `trace`: per
/// short-conv history, the GPU addresses of its trace and of the history, and
/// its width.
pub(super) fn rollback_table(slots: &[SlotCache], trace: &[[Tensor; 4]]) -> Vec<u64> {
    let addr = |t: &Tensor| t.buffer().address() + t.binding().1 as u64;
    let mut entries = Vec::with_capacity(slots.len() * 4 * 3);
    for (sc_slot, tr) in slots.iter().zip(trace) {
        let kw = sc_slot.k_hist.shape()[1] as u64;
        let h = sc_slot.attn_hist.shape()[1] as u64;
        for (t_src, h_dst, width) in [
            (&tr[0], &sc_slot.k_hist, kw),
            (&tr[1], &sc_slot.v_hist, kw),
            (&tr[2], &sc_slot.attn_hist, h),
            (&tr[3], &sc_slot.ffn_hist, h),
        ] {
            entries.extend([addr(t_src), addr(h_dst), width]);
        }
    }
    entries
}

/// Restore every short-conv history of `slots` to the `hist_len` rows of their
/// verify `trace` from row `kept - 1` on, on the CPU.
pub(super) fn host_rollback(
    slots: &[SlotCache],
    trace: &[[Tensor; 4]],
    kept: usize,
    hist_len: usize,
) -> Result<()> {
    ensure!(kept >= 1, "a verify keeps at least its first row");
    let row = kept - 1;
    for (sc_slot, tr) in slots.iter().zip(trace) {
        for (src, dst) in [
            (&tr[0], &sc_slot.k_hist),
            (&tr[1], &sc_slot.v_hist),
            (&tr[2], &sc_slot.attn_hist),
            (&tr[3], &sc_slot.ffn_hist),
        ] {
            let width = dst.shape()[1];
            let window = src.view(row * width, &[hist_len, width])?;
            host_copy(&window, dst, width * hist_len * 4);
        }
    }
    Ok(())
}

pub(super) fn read_recurrent(
    cfg: &Config,
    kv_format: KvFormat,
    dflash2: Option<&crate::dflash2::DFlash2Config>,
    ctx: &MetalContext,
    r: &mut dyn Read,
) -> Result<Inkling2GraphSnapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let bytes = snapshot_bytes_for_cfg(cfg, pos, kv_format);
    let recurrent = checkpoint::read_tensor(ctx, r, bytes, DType::I8)?;
    let dflash2 = dflash2
        .map(|df| {
            crate::dflash2::DFlash2Snapshot::read(ctx, df, df.ring_slots, pos, r)
                .map(Rc::new)
        })
        .transpose()?;
    expect_layout_end(r, "Inkling snapshot")?;
    Ok(Inkling2GraphSnapshot {
        pos,
        recurrent,
        dspark_f_rnn: None,
        dspark_pos: 0,
        dflash2,
    })
}

/// Per-slot KV cache and causal short-convolution states.
pub(super) struct SlotCache {
    pub(super) swa: bool,
    pub(super) slots: usize,
    pub(super) k: Tensor,
    pub(super) v: Tensor,
    pub(super) k_hist: Tensor,
    pub(super) v_hist: Tensor,
    pub(super) attn_hist: Tensor,
    pub(super) ffn_hist: Tensor,
}

/// Snapshot of the live sliding windows and short-convolution histories in disk
/// order, stored on GPU for single-pass copy transfers. The two drafters, when
/// present, keep their own in-memory state.
#[derive(Clone)]
pub(crate) struct Inkling2GraphSnapshot {
    pos: usize,
    recurrent: Tensor,
    dspark_f_rnn: Option<Tensor>,
    dspark_pos: usize,
    dflash2: Option<Rc<crate::dflash2::DFlash2Snapshot>>,
}

impl Inkling2GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Snapshot payload size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        let ds = self.dspark_f_rnn.as_ref().map_or(0, Tensor::byte_len);
        let df2 = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        self.recurrent.byte_len() + ds + df2
    }

    /// Disk serialization segment layout matching
    /// [`Inkling2GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dspark_f_rnn.is_none(),
            "Inkling DSpark state cannot be persisted"
        );
        let mut out = checkpoint::layout(self.pos, [&self.recurrent]);
        if let Some(d) = &self.dflash2 {
            out.extend(d.layout(self.pos));
        }
        Ok(out)
    }
}

enum Transfer {
    Save,
    Restore,
}

/// Per-session KV caches, short-convolution histories, drafter state, and
/// sequence position for [`Inkling2GraphExec`].
pub(crate) struct Inkling2GraphState {
    pub(super) id: u64,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    pub(super) slots: Vec<SlotCache>,
    window: usize,
    histories: Tensor,
    pub(super) dspark: Option<DsparkState>,
    pub(super) dflash2: Option<crate::dflash2::DFlash2State>,
    pub(super) hybrid: Option<crate::dflash2::HybridDrafter>,
    pub(super) last_draft_dflash2: bool,
    pub(super) last_verified_dflash2: bool,
    pub(super) last_dflash2_drafts: Vec<u32>,
}

impl Inkling2GraphState {
    pub(super) fn base(
        ctx: &MetalContext,
        cfg: &Config,
        cap: usize,
        max_cap: usize,
        swa_slots: usize,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let hist_len = cfg.sconv_l_cache - 1;
        let size = recurrent_bytes_for_rows(cfg, 0, kv_format) / DType::F32.size();
        let histories = Tensor::zeros(ctx, &[size], DType::F32)?;
        let mut cursor = 0;
        let mut history = |width: usize| -> Result<Tensor> {
            let view = histories.view(cursor, &[hist_len, width])?;
            cursor += hist_len * width;
            Ok(view)
        };
        let mut short = None;
        if swa_slots == ATTN_ROWS {
            let mut width = 0;
            let mut dtype = DType::F16;
            for p in (0..cfg.n_visits).map(|slot| cfg.phys_of_slot(slot)) {
                if cfg.swa[p] {
                    let (ty, row) = gated::kv_cache_layout(kv_format, cfg.kv_width(p))?;
                    (dtype, width) = (ty, width + row);
                }
            }
            if width > 0 {
                short = Some(Tensor::zeros(ctx, &[2 * swa_slots * width], dtype)?);
            }
        }
        let mut offset = 0;
        let mut slots = Vec::with_capacity(cfg.n_visits);
        for slot in 0..cfg.n_visits {
            let p = cfg.phys_of_slot(slot);
            let swa = cfg.swa[p];
            let n_slots = if swa { swa_slots } else { cap };
            let kw = cfg.kv_width(p);
            let (dtype, row) = gated::kv_cache_layout(kv_format, kw)?;
            let h = cfg.hidden;
            let mut kv = || {
                let shape = [n_slots, row];
                if let Some(slab) = short.as_ref().filter(|_| swa) {
                    let view = slab.view(offset, &shape)?;
                    offset += n_slots * row;
                    Ok(view)
                } else {
                    Tensor::zeros(ctx, &shape, dtype)
                }
            };
            slots.push(SlotCache {
                swa,
                slots: n_slots,
                k: kv()?,
                v: kv()?,
                k_hist: history(kw)?,
                v_hist: history(kw)?,
                attn_hist: history(h)?,
                ffn_hist: history(h)?,
            });
        }
        debug_assert_eq!(cursor, size);
        static NEXT_STATE_ID: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            id: NEXT_STATE_ID.fetch_add(1, Ordering::Relaxed),
            pos: 0,
            capacity: cap,
            max_capacity: max_cap,
            window: cfg.window,
            histories,
            slots,
            dspark: None,
            dflash2: None,
            hybrid: None,
            last_draft_dflash2: false,
            last_verified_dflash2: false,
            last_dflash2_drafts: Vec::new(),
        })
    }

    pub(super) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        match &self.hybrid {
            Some(h) => h.active() == crate::dflash2::DrafterKind::DFlash2,
            None => true,
        }
    }

    fn recurrent_ranges(
        &self,
        pos: usize,
    ) -> impl Iterator<Item = (&Tensor, usize, usize)> {
        let rings = self.slots.iter().filter(|s| s.swa).flat_map(move |s| {
            let ring = Ring { slots: s.slots, window: self.window };
            [&s.k, &s.v].into_iter().flat_map(move |t| {
                let stride = t.byte_len() / ring.slots;
                ring.transfers(pos, stride).map(move |(at, _, n)| (t, at, n))
            })
        });
        rings.chain([(&self.histories, 0, self.histories.byte_len())])
    }

    fn transfer_recurrent(
        &self,
        ctx: &MetalContext,
        pos: usize,
        packed: &Tensor,
        direction: Transfer,
    ) -> Result<()> {
        let pass = ctx.begin_concurrent()?;
        let (buffer, base) = packed.binding();
        let mut offset = 0;
        for (live, start, n) in self.recurrent_ranges(pos) {
            ensure!(
                start + n <= live.byte_len() && offset + n <= packed.byte_len(),
                "Inkling checkpoint range out of bounds"
            );
            let (ring, at) = live.binding();
            match direction {
                Transfer::Save => {
                    pass.copy_buffer(ring, at + start, buffer, base + offset, n)?
                }
                Transfer::Restore => {
                    pass.copy_buffer(buffer, base + offset, ring, at + start, n)?
                }
            }
            offset += n;
        }
        ensure!(offset == packed.byte_len(), "Inkling checkpoint size mismatch");
        pass.commit_wait()
    }

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Current allocated KV capacity in tokens.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
        if let Some(h) = &self.hybrid {
            h.invalidate_mtp();
        }
    }

    /// Resets the state to position 0 and clears all short-convolution
    /// histories and drafter states.
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.histories.zero_fill();
        if let Some(ds) = &mut self.dspark {
            ds.reset();
        }
        if let Some(d) = &self.dflash2 {
            d.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    /// Clamps the state back to `pos`. Short-conv histories are not rewound;
    /// restore from a snapshot when rewinding recurrent state.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Rewinds the position cursor to `pos` (failing if `pos > self.pos`).
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    /// Grows global KV caches (and short local rings on their first growth) so
    /// at least `tokens` positions fit.
    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "context {tokens} exceeds {}",
            self.max_capacity
        );
        let mut new_cap = self.capacity.max(64);
        while new_cap < tokens {
            new_cap = (new_cap * 2).min(self.max_capacity);
        }
        let short = self.capacity <= ATTN_ROWS
            && self.slots.iter().any(|s| s.swa && s.slots == ATTN_ROWS);
        if short && tokens <= ATTN_ROWS {
            new_cap = new_cap.min(ATTN_ROWS);
        }
        let group = if short { self.slots.len() } else { 1 };
        let mut pending = Vec::new();
        for chunk in self.slots.chunks_mut(group) {
            for s in chunk {
                let slots = if s.swa {
                    if new_cap <= ATTN_ROWS {
                        continue;
                    }
                    self.window + ATTN_ROWS
                } else {
                    new_cap
                };
                if slots <= s.slots {
                    continue;
                }
                ensure!(self.pos <= s.slots, "cannot grow a wrapped cache");
                // Same element type and row as before: f16 or packed q8.
                let shape = [slots, s.k.shape()[1]];
                let k = Tensor::uninit(ctx, &shape, s.k.dtype())?;
                let v = Tensor::uninit(ctx, &shape, s.v.dtype())?;
                pending.push((s, k, v));
            }
            if self.pos > 0 && !pending.is_empty() {
                let pass = ctx.begin_concurrent()?;
                for (s, k, v) in &pending {
                    let bytes = self.pos * (s.k.byte_len() / s.slots);
                    for (src, dst) in [(&s.k, k), (&s.v, v)] {
                        let (from, read) = src.binding();
                        let (to, write) = dst.binding();
                        pass.copy_buffer(from, read, to, write, bytes)?;
                    }
                }
                pass.commit_wait()?;
            }
            for (s, k, v) in pending.drain(..) {
                s.slots = k.shape()[0];
                s.k = k;
                s.v = v;
            }
        }
        self.capacity = new_cap;
        if let Some(ds) = &mut self.dspark {
            ds.ensure_capacity(ctx, new_cap)?;
        }
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        let slots_bytes = self.histories.byte_len()
            + self.slots.iter().map(|s| s.k.byte_len() + s.v.byte_len()).sum::<usize>();
        let ds_bytes: usize = self.dspark.as_ref().map_or(0, |ds| {
            ds.k_ctx.iter().map(Tensor::byte_len).sum::<usize>()
                + ds.v_ctx.iter().map(Tensor::byte_len).sum::<usize>()
                + ds.f_rnn_last.byte_len()
        });
        let df2_bytes = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        slots_bytes + ds_bytes + df2_bytes
    }

    /// Captures a snapshot of all sliding-window rings, short-conv histories,
    /// and drafter states at `self.pos`.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Inkling2GraphSnapshot> {
        let size = self.recurrent_ranges(self.pos).map(|(_, _, n)| n).sum();
        let recurrent = Tensor::uninit(ctx, &[size], DType::I8)?;
        self.transfer_recurrent(ctx, self.pos, &recurrent, Transfer::Save)?;
        let (dspark_f_rnn, dspark_pos) = match &self.dspark {
            Some(ds) => (Some(clone_tensor(ctx, &ds.f_rnn_last)?), ds.pos),
            None => (None, 0),
        };
        let dflash2 =
            self.dflash2.as_ref().map(|d| d.snapshot(ctx).map(Rc::new)).transpose()?;
        Ok(Inkling2GraphSnapshot {
            pos: self.pos,
            recurrent,
            dspark_f_rnn,
            dspark_pos,
            dflash2,
        })
    }

    /// Short-conv histories cannot be reconstructed at arbitrary past positions.
    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Inkling2GraphSnapshot>> {
        Ok(None)
    }

    /// Whether [`Self::snapshot_at`] can reconstruct historical windows.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    /// Restores sliding-window rings, short-conv histories, drafter states,
    /// and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Inkling2GraphSnapshot,
    ) -> Result<()> {
        ensure!(
            self.dflash2.is_some() == snapshot.dflash2.is_some(),
            "only one of the session and its snapshot has a DFlash2 drafter"
        );
        self.ensure_capacity(ctx, snapshot.pos)?;
        self.transfer_recurrent(
            ctx,
            snapshot.pos,
            &snapshot.recurrent,
            Transfer::Restore,
        )?;
        if let (Some(ds), Some(f_src)) = (&mut self.dspark, &snapshot.dspark_f_rnn) {
            host_copy(f_src, &ds.f_rnn_last, f_src.byte_len());
            ds.pos = snapshot.dspark_pos;
        }
        if let (Some(dst), Some(df_snap)) = (&mut self.dflash2, &snapshot.dflash2) {
            dst.restore(ctx, df_snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = snapshot.pos;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    /// Disk serialization layout of the live sliding-window rings, short-conv
    /// histories and DFlash2 context rings.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dspark.is_none(), "Inkling DSpark state cannot be persisted");
        let mut out = checkpoint::layout(self.pos, []);
        out.extend(
            self.recurrent_ranges(self.pos)
                .map(|(t, start, n)| Segment::host(&t.contents()[start..start + n])),
        );
        if let Some(d) = &self.dflash2 {
            out.extend(d.layout(self.pos));
        }
        Ok(out)
    }

    /// Visits global-layer KV prefix rows for disk session tier persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        for s in self.slots.iter().filter(|s| !s.swa) {
            for t in [&s.k, &s.v] {
                visitor.rows(t, 0, tokens, written - tokens, t.shape()[1])?;
            }
        }
        Ok(())
    }

    /// Copies the first `tokens` global KV rows (and drafter context) from
    /// `from` into `self` and sets `self.pos = tokens`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "copy_prefix {tokens} > {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.slots.iter_mut().zip(&from.slots) {
            if dst.swa {
                continue;
            }
            ensure!(
                dst.k.dtype() == src.k.dtype() && dst.k.shape()[1] == src.k.shape()[1],
                "copy_prefix between K/V caches of different formats"
            );
            let bytes = tokens * (dst.k.byte_len() / dst.slots);
            if bytes > 0 {
                host_copy(&src.k, &dst.k, bytes);
                host_copy(&src.v, &dst.v, bytes);
            }
        }
        if let (Some(dst_ds), Some(src_ds)) = (&mut self.dspark, &from.dspark) {
            let ds_tokens = tokens.min(src_ds.pos);
            dst_ds.ensure_capacity(ctx, ds_tokens)?;
            let bytes = ds_tokens * dst_ds.kv_w * 2;
            if bytes > 0 {
                for l in 0..dst_ds.k_ctx.len() {
                    host_copy(&src_ds.k_ctx[l], &dst_ds.k_ctx[l], bytes);
                    host_copy(&src_ds.v_ctx[l], &dst_ds.v_ctx[l], bytes);
                }
            }
            host_copy(
                &src_ds.f_rnn_last,
                &dst_ds.f_rnn_last,
                src_ds.f_rnn_last.byte_len(),
            );
            dst_ds.pos = ds_tokens;
        }
        if let (Some(dst_df), Some(src_df)) = (&mut self.dflash2, &from.dflash2) {
            dst_df.copy_from(ctx, src_df)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            }
        }
        self.pos = tokens;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }
}
