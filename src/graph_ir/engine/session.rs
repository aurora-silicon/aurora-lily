//! Per-session state, snapshots, scratch buffers, and disk persistence for
//! [`GraphModel`].

use std::cell::RefCell;
use std::io::Read;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::{
    DecodeStateApi, Persistence, PrefixVisitor, ScratchApi, Segment, SnapshotApi,
};
#[cfg(test)]
use crate::graph_ir::inkling2_exec::{Inkling2GraphSnapshot, Inkling2GraphState};
use crate::graph_ir::qwen4exp_exec::Qwen4BatchDraftScratch;
use crate::graph_ir::runner::{
    ExecScratch, GenericMtpSnapshot, GraphSpecScratch, GraphSpecState, LoadedGraph,
    MAX_BATCH_ROWS,
};
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::state::{LayerStatePlan, UnifiedSnapshot, UnifiedState};
use crate::kernels::sample::SamplerScratch;
use crate::kernels::state_codec::{self, CachedStates};
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};

use super::{
    GraphBackend, GraphModel, GraphScratchInner, GraphSnapshotInner, GraphStateInner,
};

fn visit_kv_cache_rows(
    cache: &crate::kernels::attention::KvCache,
    tokens: usize,
    skip: usize,
    visitor: &mut PrefixVisitor<'_>,
) -> Result<()> {
    for store in cache.tensors() {
        let [heads, capacity, width] = *store.shape() else {
            bail!("invalid graph_ir MTP cache shape");
        };
        ensure!(tokens <= capacity, "graph_ir MTP prefix past capacity");
        for head in 0..heads {
            visitor.rows(store, head * capacity, tokens, skip, width)?;
        }
    }
    Ok(())
}

fn generic_snapshot_bytes(
    plans: &[LayerStatePlan],
    cached_states: CachedStates,
) -> Result<u64> {
    let mut total = 8u64;
    let use_int8 = cached_states == CachedStates::Int8;
    let mut gdn_count = 0usize;
    let mut gdn_shape: Option<(usize, usize)> = None;
    for plan in plans {
        if let LayerStatePlan::Gdn { qkv_dim, conv_kernel, v_heads, head_dim, .. } =
            *plan
        {
            if use_int8 {
                let rows = v_heads
                    .checked_mul(head_dim)
                    .context("GDN state codec rows overflow")?;
                match gdn_shape {
                    None => gdn_shape = Some((rows, head_dim)),
                    Some(prev) => ensure!(
                        prev == (rows, head_dim),
                        "GDN state codec requires uniform layer shapes, got {prev:?} and ({rows}, {head_dim})"
                    ),
                }
                gdn_count += 1;
            } else {
                let state_bytes = (v_heads as u64)
                    .checked_mul(head_dim as u64)
                    .and_then(|n| n.checked_mul(head_dim as u64))
                    .and_then(|n| n.checked_mul(DType::F32.size() as u64))
                    .context("GDN state snapshot size overflow")?;
                total = total
                    .checked_add(state_bytes)
                    .context("GDN snapshot size overflow")?;
            }
            let conv_bytes = (qkv_dim as u64)
                .checked_mul(conv_kernel.saturating_sub(1).max(1) as u64)
                .and_then(|n| n.checked_mul(DType::F32.size() as u64))
                .context("GDN conv snapshot size overflow")?;
            total =
                total.checked_add(conv_bytes).context("GDN snapshot size overflow")?;
            if head_dim == crate::kernels::gdn::GDN_HEAD_DIM && conv_kernel == 4 {
                let bf16_bytes = (qkv_dim as u64)
                    .checked_mul(3)
                    .and_then(|n| n.checked_mul(DType::BF16.size() as u64))
                    .context("GDN conv_bf16 snapshot size overflow")?;
                total = total
                    .checked_add(bf16_bytes)
                    .context("GDN snapshot size overflow")?;
            }
        } else {
            ensure!(
                matches!(plan, LayerStatePlan::LinearKv { .. }),
                "unexpected non-LinearKv/Gdn slot in generic graph snapshot"
            );
        }
    }
    if use_int8 && let Some((rows, cols)) = gdn_shape {
        ensure!(
            rows > 0 && cols > 0 && cols.is_multiple_of(state_codec::STATE_CODEC_BLOCK),
            "GDN state codec requires non-zero rows and columns divisible by {}, got {rows}x{cols}",
            state_codec::STATE_CODEC_BLOCK
        );
        let codes_bytes = (gdn_count as u64)
            .checked_mul(state_codec::state_codec_layer_bytes(rows, cols) as u64)
            .context("GDN state codec snapshot size overflow")?;
        total = total.checked_add(codes_bytes).context("GDN snapshot size overflow")?;
    }
    Ok(total)
}

#[derive(Clone)]
pub(super) struct GenericGraphSnapshot {
    core: UnifiedSnapshot,
    dflash2: Option<Rc<crate::dflash2::DFlash2Snapshot>>,
    mtp: Option<GenericMtpSnapshot>,
    mtp_pending: Option<Vec<u8>>,
}

impl GenericGraphSnapshot {
    fn pos(&self) -> usize {
        self.core.pos()
    }

    fn bytes(&self) -> usize {
        self.core.bytes()
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
            + self.mtp.as_ref().map_or(0, GenericMtpSnapshot::bytes)
            + self.mtp_pending.as_ref().map_or(0, Vec::len)
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "graph_ir DFlash2 state cannot be persisted");
        let mut out = self.core.layout()?;
        if let Some(pending) = self
            .mtp_pending
            .as_deref()
            .or_else(|| self.mtp.as_ref().map(|m| m.pending_h.as_slice()))
        {
            out.push(Segment::Bytes(pending.to_vec()));
        }
        Ok(out)
    }
}

/// Snapshot recording the position and any recurrent/sliding-window state
/// owned by a [`GraphState`] across all Graph IR execution backends.
#[derive(Clone)]
pub struct GraphSnapshot {
    pub(super) inner: GraphSnapshotInner,
}

#[cfg(test)]
impl GraphSnapshot {
    pub(crate) fn from_inkling2(inner: Inkling2GraphSnapshot) -> Self {
        Self { inner: GraphSnapshotInner::Inkling2(Box::new(inner)) }
    }
}

impl SnapshotApi for GraphSnapshot {
    fn pos(&self) -> usize {
        dispatch_inner!(GraphSnapshotInner, &self.inner, |s| s.pos())
    }

    fn bytes(&self) -> usize {
        dispatch_inner!(GraphSnapshotInner, &self.inner, |s| s.bytes())
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        dispatch_inner!(GraphSnapshotInner, &self.inner, |s| s.layout())
    }
}

pub(super) struct GenericGraphState {
    pub(super) core: UnifiedState,
    pub(super) spec: GraphSpecState,
}

impl GenericGraphState {
    fn position(&self) -> usize {
        self.core.pos()
    }

    fn capacity(&self) -> usize {
        self.core.capacity()
    }

    fn bytes(&self) -> usize {
        self.core.bytes() + self.spec.bytes()
    }

    fn advance(&mut self, n: usize) {
        self.core.advance(n);
        if n > 0
            && let Some(h) = self.spec.hybrid_mut()
        {
            h.invalidate_mtp();
        }
    }

    fn truncate(&mut self, pos: usize) {
        self.core.truncate(pos);
        self.spec.truncate(pos);
    }

    fn rollback(&mut self, pos: usize) -> Result<()> {
        self.core.rollback(pos)?;
        self.spec.truncate(pos);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.core.reset()?;
        self.spec.reset();
        Ok(())
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if let Some(dst) = self.spec.dflash2_state_mut() {
            dst.ensure_full_capacity_for_pos(ctx, tokens, self.core.pos())?;
        }
        if let Some(m) = self.spec.mtp_state_mut() {
            m.ensure_capacity(ctx, tokens)?;
        }
        self.core.ensure_capacity(ctx, tokens)
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<GenericGraphSnapshot> {
        let core = self.core.snapshot(ctx)?;
        let dflash2 = self.spec.snapshot(ctx)?.map(Rc::new);
        let mtp = self.spec.snapshot_mtp(core.pos());
        Ok(GenericGraphSnapshot { core, dflash2, mtp, mtp_pending: None })
    }

    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<GenericGraphSnapshot>> {
        if self.spec.dflash2_state().is_some() || self.spec.mtp_state().is_some() {
            return Ok(None);
        }
        Ok(self.core.snapshot_at(ctx, pos, fed_from)?.map(|core| {
            GenericGraphSnapshot { core, dflash2: None, mtp: None, mtp_pending: None }
        }))
    }

    fn can_snapshot_at(&self) -> bool {
        self.core.can_snapshot_at()
            && self.spec.dflash2_state().is_none()
            && self.spec.mtp_state().is_none()
    }

    fn restore(
        &mut self,
        ctx: &MetalContext,
        snap: &GenericGraphSnapshot,
    ) -> Result<()> {
        self.core.restore(ctx, &snap.core)?;
        self.spec.restore(ctx, snap.dflash2.as_deref())?;
        if let Some(m) = &snap.mtp {
            self.spec.restore_mtp(Some(m))?;
        } else if let Some(pending) = &snap.mtp_pending {
            ensure!(self.spec.mtp_state().is_some(), "graph_ir MTP snapshot mismatch");
            self.spec.restore_mtp_pending(snap.core.pos(), pending)?;
        } else {
            self.spec.restore_mtp(None)?;
        }
        Ok(())
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        self.core.visit_prefix(tokens, written, visitor)?;
        if let Some(m) = self.spec.mtp_state() {
            let skip = written - tokens;
            visit_kv_cache_rows(&m.k, tokens, skip, visitor)?;
            visit_kv_cache_rows(&m.v, tokens, skip, visitor)?;
        }
        Ok(())
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.spec.dflash2_state().is_none(),
            "graph_ir DFlash2 state cannot be persisted"
        );
        ensure!(!self.spec.is_pending(), "a speculative step is still pending");
        let mut out = self.core.live_layout()?;
        if let Some((_, pending)) = self.spec.mtp_pending_snapshot() {
            out.push(Segment::Bytes(pending));
        }
        Ok(out)
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        src: &Self,
        tokens: usize,
    ) -> Result<()> {
        let from_pos = src.core.pos();
        ensure!(tokens <= from_pos, "prefix of {tokens} from a state at {from_pos}");
        // A GDN fork restores its recurrent slots from the caller's saved
        // checkpoint. It need not synthesize an older snapshot from live state.
        ensure!(
            self.spec.dflash2_state().is_none() || tokens == from_pos,
            "cannot copy partial prefix ({tokens} < {from_pos}) of DFlash2 state",
        );
        ensure!(
            self.spec.mtp_state().is_some() == src.spec.mtp_state().is_some(),
            "graph_ir MTP prefix copy mismatch",
        );
        let dst_pos = self.core.pos();
        if let Some(dflash2) = self.spec.dflash2_state_mut() {
            dflash2.ensure_full_capacity_for_pos(ctx, tokens, dst_pos)?;
        }
        if let Some(m) = self.spec.mtp_state_mut() {
            m.ensure_capacity(ctx, tokens)?;
        }
        self.core.copy_prefix_from(ctx, &src.core, tokens)?;
        self.spec.copy_prefix_from(&src.spec, tokens)
    }
}

/// Per-session KV caches, optional recurrent GDN states or sliding-window rings,
/// and sequence position for [`GraphModel`].
pub struct GraphState {
    pub(super) inner: GraphStateInner,
}

#[cfg(test)]
impl GraphState {
    pub(crate) fn from_inkling2(inner: Inkling2GraphState) -> Self {
        Self { inner: GraphStateInner::Inkling2(Box::new(inner)) }
    }

    pub(crate) fn as_inkling2(&self) -> Option<&Inkling2GraphState> {
        match &self.inner {
            GraphStateInner::Inkling2(s) => Some(&**s),
            _ => None,
        }
    }

    pub(crate) fn as_inkling2_mut(&mut self) -> Option<&mut Inkling2GraphState> {
        match &mut self.inner {
            GraphStateInner::Inkling2(s) => Some(&mut **s),
            _ => None,
        }
    }
}

impl GraphState {
    /// Exact KV truncation back to `pos` (clamped to the current position).
    /// Note: models with recurrent GDN/KDA/GDP layers cannot rewind via
    /// truncation, and sliding-window rings only retain the most recent
    /// window; restore from a [`GraphSnapshot`] or call
    /// [`DecodeStateApi::reset`].
    pub fn truncate(&mut self, pos: usize) {
        match &mut self.inner {
            GraphStateInner::Generic(s) => s.truncate(pos),
            GraphStateInner::Gemma4(s) => s.truncate(pos),
            GraphStateInner::Glimmer(s) => s.truncate(pos),
            GraphStateInner::Glm53(s) => s.pos = s.pos.min(pos),
            GraphStateInner::Ds4(s) => s.truncate(pos),
            GraphStateInner::Qwen4Exp(s) => s.truncate(pos),
            GraphStateInner::Inkling2(s) => s.truncate(pos),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.truncate(pos),
        }
    }

    /// Rewinds the state cursor back to `pos`, failing if `pos` is past the
    /// current position.
    pub fn rollback(&mut self, pos: usize) -> Result<()> {
        match &mut self.inner {
            GraphStateInner::Generic(s) => s.rollback(pos),
            GraphStateInner::Gemma4(s) => s.rollback(pos),
            GraphStateInner::Glimmer(s) => {
                ensure!(pos <= s.pos(), "cannot rollback from {} to {pos}", s.pos());
                s.rollback(s.pos() - pos);
                Ok(())
            }
            GraphStateInner::Glm53(s) => {
                ensure!(pos <= s.pos, "cannot rollback from {} to {pos}", s.pos);
                s.pos = pos;
                Ok(())
            }
            GraphStateInner::Ds4(s) => s.rollback(pos),
            GraphStateInner::Qwen4Exp(s) => s.rollback(pos),
            GraphStateInner::Inkling2(s) => s.rollback(pos),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.rollback(pos),
        }
    }
}

impl DecodeStateApi for GraphState {
    type Snapshot = GraphSnapshot;

    fn pos(&self) -> usize {
        match &self.inner {
            GraphStateInner::Generic(s) => s.position(),
            GraphStateInner::Gemma4(s) => s.position(),
            GraphStateInner::Glimmer(s) => s.pos(),
            GraphStateInner::Glm53(s) => s.position(),
            GraphStateInner::Ds4(s) => s.position(),
            GraphStateInner::Qwen4Exp(s) => s.position(),
            GraphStateInner::Inkling2(s) => s.position(),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.position(),
        }
    }

    fn advance(&mut self, n: usize) {
        dispatch_inner!(GraphStateInner, &mut self.inner, |s| s.advance(n));
    }

    fn advance_batch(&mut self) {
        match &mut self.inner {
            GraphStateInner::Generic(gs) => {
                gs.core.advance(1);
                if let Some(m) = gs.spec.mtp_state_mut() {
                    m.pos = gs.core.pos();
                }
            }
            _ => self.advance(1),
        }
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        match &mut self.inner {
            GraphStateInner::Qwen4Exp(s) => s.set_rope_delta(delta),
            _ => {
                ensure!(
                    delta == 0,
                    "this model has no image positions (rope delta {delta})"
                );
                Ok(())
            }
        }
    }

    fn reset(&mut self) -> Result<()> {
        dispatch_inner!(GraphStateInner, &mut self.inner, |s| s.reset())
    }

    fn capacity(&self) -> usize {
        match &self.inner {
            GraphStateInner::Generic(s) => s.capacity(),
            GraphStateInner::Gemma4(s) => s.capacity(),
            GraphStateInner::Glimmer(s) => s.capacity(),
            GraphStateInner::Glm53(s) => s.capacity,
            GraphStateInner::Ds4(s) => s.capacity,
            GraphStateInner::Qwen4Exp(s) => s.capacity(),
            GraphStateInner::Inkling2(s) => s.capacity,
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.capacity(),
        }
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        dispatch_inner!(GraphStateInner, &mut self.inner, |s| {
            s.ensure_capacity(ctx, tokens)
        })
    }

    fn bytes(&self) -> usize {
        dispatch_inner!(GraphStateInner, &self.inner, |s| s.bytes())
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Self::Snapshot> {
        let inner = map_state_to_snapshot!(&self.inner, |s| s.snapshot(ctx)?);
        Ok(GraphSnapshot { inner })
    }

    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Self::Snapshot>> {
        macro_rules! map_opt {
            ($s:expr, $V:ident) => {
                Ok($s.snapshot_at(ctx, pos, fed_from)?.map(|snap| GraphSnapshot {
                    inner: GraphSnapshotInner::$V(Box::new(snap)),
                }))
            };
        }
        match &self.inner {
            GraphStateInner::Generic(s) => map_opt!(s, Generic),
            GraphStateInner::Gemma4(s) => map_opt!(s, Gemma4),
            GraphStateInner::Glimmer(s) => map_opt!(s, Glimmer),
            GraphStateInner::Glm53(s) => map_opt!(s, Glm53),
            GraphStateInner::Ds4(_) => Ok(None),
            GraphStateInner::Qwen4Exp(s) => map_opt!(s, Qwen4Exp),
            GraphStateInner::Inkling2(s) => map_opt!(s, Inkling2),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(_) => Ok(None),
        }
    }

    fn can_snapshot_at(&self) -> bool {
        match &self.inner {
            GraphStateInner::Generic(s) => s.can_snapshot_at(),
            GraphStateInner::Gemma4(s) => s.can_snapshot_at(),
            GraphStateInner::Glimmer(s) => s.can_snapshot_at(),
            GraphStateInner::Glm53(s) => s.can_snapshot_at(),
            GraphStateInner::Ds4(_) => false,
            GraphStateInner::Qwen4Exp(s) => s.can_snapshot_at(),
            GraphStateInner::Inkling2(s) => s.can_snapshot_at(),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(_) => false,
        }
    }

    fn restore(&mut self, ctx: &MetalContext, snapshot: &Self::Snapshot) -> Result<()> {
        dispatch_state_pair!(
            &mut self.inner,
            GraphSnapshotInner => &snapshot.inner,
            |s, snap| s.restore(ctx, snap),
            mismatch: "graph_ir snapshot backend does not match state backend"
        )
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        dispatch_inner!(GraphStateInner, &self.inner, |s| {
            s.visit_prefix(tokens, written, visitor)
        })
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        dispatch_inner!(GraphStateInner, &self.inner, |s| s.live_layout())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        dispatch_state_pair!(
            &mut self.inner,
            GraphStateInner => &from.inner,
            |dst, src| dst.copy_prefix_from(ctx, src, tokens),
            mismatch: "graph_ir copy_prefix_from backend mismatch"
        )
    }
}

pub(in crate::graph_ir) struct GenericGraphScratch {
    pub(super) core: UnifiedScratch,
    pub(super) exec: RefCell<ExecScratch>,
    pub(super) spec: RefCell<GraphSpecScratch>,
}

impl GenericGraphScratch {
    pub(in crate::graph_ir) fn new(
        ctx: &MetalContext,
        graph: &LoadedGraph,
        cap: usize,
        gpu_batch: bool,
    ) -> Result<Self> {
        let vocab = graph.spec.dims.vocab_size;
        let batch_logits =
            if gpu_batch || graph.has_dflash2() || graph.max_copy_drafts() > 0 {
                Tensor::zeros(ctx, &[MAX_BATCH_ROWS, vocab], DType::F32)?
            } else {
                Tensor::zeros(ctx, &[vocab], DType::F32)?
            };
        let logits = batch_logits.view(0, &[vocab])?;
        let core = UnifiedScratch::from_parts(
            vocab,
            MAX_BATCH_ROWS,
            Tensor::zeros(ctx, &[2], DType::U32)?,
            logits,
            Tensor::zeros(ctx, &[MAX_BATCH_ROWS], DType::U32)?,
            batch_logits,
            Tensor::zeros(ctx, &[MAX_BATCH_ROWS], DType::U32)?,
            SamplerScratch::new(ctx, vocab)?,
        );
        Ok(Self {
            core,
            exec: RefCell::new(ExecScratch::new(ctx, graph, cap)?),
            spec: RefCell::new(GraphSpecScratch::new(ctx, graph)?),
        })
    }
}

/// Reusable per-engine buffers and sampler state for [`GraphModel`].
pub struct GraphScratch {
    pub(super) inner: GraphScratchInner,
    pub(super) qwen4_batch_draft: Option<Box<Qwen4BatchDraftScratch>>,
}

impl GraphScratch {
    pub(super) fn core(&self) -> &UnifiedScratch {
        dispatch_inner!(GraphScratchInner, &self.inner, |b| &b.core)
    }

    pub(super) fn core_mut(&mut self) -> &mut UnifiedScratch {
        dispatch_inner!(GraphScratchInner, &mut self.inner, |b| &mut b.core)
    }
}

impl ScratchApi for GraphScratch {
    fn next_token(&self) -> &Tensor {
        &self.core().next_token
    }

    fn logits(&self) -> &Tensor {
        &self.core().logits
    }

    fn begin_request(&self) {
        self.core().begin_request();
        if let GraphScratchInner::Generic(sc) = &self.inner {
            sc.spec.borrow_mut().clear_copy_drafts();
        }
    }
}

impl Persistence for GraphModel {
    fn persistence_format(&self) -> Option<String> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.persistence_format_for(
                graph.spec.arch_family.as_str(),
                graph.kv_format,
            ),
            GraphBackend::Gemma4(exec) => exec.persistence_format(),
            GraphBackend::Glimmer(exec) => exec.persistence_format(),
            GraphBackend::Glm53(exec) => exec.persistence_format_opt(),
            GraphBackend::Ds4(exec) => {
                (!exec.has_dspark()).then(|| exec.persistence_format())
            }
            GraphBackend::Qwen4Exp(exec) => {
                (!exec.has_dflash2()).then(|| exec.persistence_format())
            }
            GraphBackend::Inkling2(exec) => exec.persistence_format(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => Some(exec.persistence_format()),
        }
    }

    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<GraphSnapshot> {
        let inner = map_backend_to!(
            &self.backend,
            GraphSnapshotInner,
            generic: |graph| {
                ensure!(
                    !graph.has_dflash2(),
                    "graph_ir DFlash2 state cannot be persisted"
                );
                let plans = graph.state_plans();
                if graph.has_mtp() {
                    let core_len =
                        generic_snapshot_bytes(&plans, graph.cached_states())?;
                    let core = UnifiedState::read_snapshot_with_mode(
                        ctx,
                        &plans,
                        self.max_seq,
                        graph.cached_states(),
                        &mut (&mut *r).take(core_len),
                    )?;
                    let mut pending =
                        vec![0u8; graph.spec.dims.hidden_size * DType::F32.size()];
                    r.read_exact(&mut pending)?;
                    crate::engine::expect_layout_end(r, "snapshot")?;
                    GenericGraphSnapshot {
                        core,
                        dflash2: None,
                        mtp: None,
                        mtp_pending: Some(pending),
                    }
                } else {
                    let core = UnifiedState::read_snapshot_with_mode(
                        ctx,
                        &plans,
                        self.max_seq,
                        graph.cached_states(),
                        r,
                    )?;
                    GenericGraphSnapshot {
                        core,
                        dflash2: None,
                        mtp: None,
                        mtp_pending: None,
                    }
                }
            },
            other: |exec| exec.read_snapshot(ctx, r)?
        );
        Ok(GraphSnapshot { inner })
    }
}

pub(super) fn new_state(
    model: &GraphModel,
    ctx: &MetalContext,
    capacity: usize,
) -> Result<GraphState> {
    let cap = capacity.max(1).min(model.max_seq);
    let inner = match &model.backend {
        GraphBackend::Generic(graph) => {
            let plans = graph.state_plans();
            let mut core = UnifiedState::new(ctx, &plans, cap, model.max_seq, false)?;
            core.set_cached_states(graph.cached_states());
            let spec =
                GraphSpecState::new_with_capacity(ctx, graph, cap, model.max_seq)?;
            GraphStateInner::Generic(Box::new(GenericGraphState { core, spec }))
        }
        GraphBackend::Gemma4(exec) => {
            GraphStateInner::Gemma4(Box::new(exec.new_state(ctx, capacity)?))
        }
        GraphBackend::Glimmer(exec) => {
            GraphStateInner::Glimmer(Box::new(exec.new_state(ctx, cap)?))
        }
        GraphBackend::Glm53(exec) => {
            GraphStateInner::Glm53(Box::new(exec.new_state(ctx, cap)?))
        }
        GraphBackend::Ds4(exec) => {
            GraphStateInner::Ds4(Box::new(exec.new_state(ctx, cap)?))
        }
        GraphBackend::Qwen4Exp(exec) => {
            GraphStateInner::Qwen4Exp(Box::new(exec.new_state(ctx, cap)?))
        }
        GraphBackend::Inkling2(exec) => {
            GraphStateInner::Inkling2(Box::new(exec.new_state(ctx, cap)?))
        }
        #[cfg(target_os = "linux")]
        GraphBackend::Mistral5(exec) => {
            GraphStateInner::Mistral5(Box::new(exec.new_state(ctx, cap)?))
        }
    };
    Ok(GraphState { inner })
}

pub(super) fn new_scratch_with_capacity(
    model: &GraphModel,
    ctx: &MetalContext,
    capacity_tokens: usize,
) -> Result<GraphScratch> {
    let cap = capacity_tokens.min(model.max_seq);
    let inner = match &model.backend {
        GraphBackend::Generic(graph) => GraphScratchInner::Generic(Box::new(
            GenericGraphScratch::new(ctx, graph, cap, model.gpu_batch)?,
        )),
        GraphBackend::Gemma4(exec) => {
            GraphScratchInner::Gemma4(Box::new(exec.new_batch_scratch(ctx, cap)?))
        }
        GraphBackend::Glimmer(exec) => {
            GraphScratchInner::Glimmer(Box::new(exec.new_batch_scratch(ctx)?))
        }
        GraphBackend::Glm53(exec) => {
            GraphScratchInner::Glm53(Box::new(exec.new_batch_scratch(ctx, cap)?))
        }
        GraphBackend::Ds4(exec) => {
            GraphScratchInner::Ds4(Box::new(exec.new_batch_scratch(ctx, cap)?))
        }
        GraphBackend::Qwen4Exp(exec) => {
            GraphScratchInner::Qwen4Exp(Box::new(exec.new_batch_scratch(ctx, cap)?))
        }
        GraphBackend::Inkling2(exec) => {
            GraphScratchInner::Inkling2(Box::new(exec.new_batch_scratch(ctx, cap)?))
        }
        #[cfg(target_os = "linux")]
        GraphBackend::Mistral5(exec) => {
            GraphScratchInner::Mistral5(Box::new(exec.new_batch_scratch(ctx, cap)?))
        }
    };
    let qwen4_batch_draft = match &model.backend {
        GraphBackend::Qwen4Exp(exec) => exec.new_batch_draft_scratch(ctx)?,
        _ => None,
    };
    Ok(GraphScratch { inner, qwen4_batch_draft })
}
