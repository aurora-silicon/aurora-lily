//! Adapts Lily's declarative Graph IR executors ([`LoadedGraph`],
//! [`Gemma4GraphExec`], [`GlimmerGraphExec`], [`Glm53GraphExec`],
//! [`Ds4GraphExec`], [`Qwen4ExpGraphExec`], [`Inkling2GraphExec`], and on
//! Linux [`Mistral5GraphExec`]) to the server, benchmark, and probe
//! [`LanguageModel`] contracts.
//!
//! Each session owns an independent backend state ([`GraphState`]): generic
//! graphs hold position-indexed BF16 KV caches and optional FP32 GDN
//! recurrent states; standalone executors manage their native F16/F32/quantized
//! KV caches, sliding-window rings, compressed caches, and recurrent states.
//! Fully GPU-resident graphs pipeline single-token decode via
//! [`LanguageModel::encode_decode_step`] and continuous batching via
//! [`rows::DeviceGraph`]; graphs requiring host fallbacks (or streamed
//! experts) stay on [`Scheduling::run_adaptive_decode_step`].

use std::cell::RefCell;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::{
    BatchRow, CountsSlot, DecodeStateApi, DraftRequest, Draw, LanguageModel,
    LoadOptions, MemoryPolicy, ModelState, Persistence, Prefill, PrefixVisitor,
    RowsInFlight, RowsStepTiming, Scheduling, ScratchApi, Segment, SnapshotApi,
    Speculation, TreeOutcome, VerifyBlock, prefill, rows,
};
use crate::gguf::Gguf;
use crate::graph_ir::deepseek4_exec::{
    Ds4GraphBatchScratch, Ds4GraphExec, Ds4GraphSnapshot, Ds4GraphState,
};
use crate::graph_ir::gemma4_exec::{
    Gemma4GraphBatchScratch, Gemma4GraphExec, Gemma4GraphSnapshot, Gemma4GraphState,
};
use crate::graph_ir::glimmer_exec::{
    GlimmerGraphBatchScratch, GlimmerGraphExec, GlimmerGraphSnapshot, GlimmerGraphState,
};
use crate::graph_ir::glm53_exec::{
    Glm53GraphBatchScratch, Glm53GraphExec, Glm53GraphSnapshot, Glm53GraphState,
};
use crate::graph_ir::inkling2_exec::{
    Inkling2GraphBatchScratch, Inkling2GraphExec, Inkling2GraphSnapshot,
    Inkling2GraphState,
};
#[cfg(target_os = "linux")]
use crate::graph_ir::mistral5_exec::{
    Mistral5GraphBatchScratch, Mistral5GraphExec, Mistral5GraphSnapshot,
    Mistral5GraphState,
};
use crate::graph_ir::presets;
use crate::graph_ir::qwen4exp_exec::{
    Qwen4ExpGraphBatchScratch, Qwen4ExpGraphExec, Qwen4ExpGraphSnapshot,
    Qwen4ExpGraphState,
};
use crate::graph_ir::runner::{
    ExecScratch, GenericMtpSnapshot, GraphLoadOptions, GraphSpecScratch,
    GraphSpecState, LoadedGraph, LogitsMode, MAX_BATCH_ROWS, SessionRun, flush_pass,
    open_pass,
};
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::state::{LayerStatePlan, UnifiedSnapshot, UnifiedState};
use crate::graph_ir::validate::{validate_spec, validate_spec_gguf};
use crate::kernels::attention::KvFormat;
use crate::kernels::sample::{SamplerScratch, SamplingParams, sample_f32};
use crate::kernels::state_codec::{self, CachedStates};
use crate::metal::{Buffer, ComputePass, EncodedPass, MetalContext, PendingPass};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// Architecture identifier registered in [`crate::generation_backends!`].
pub const ARCH: &str = "graph_ir";

/// Standard split-attention kernel context cap used by every backend except
/// Glimmer (which has its own 1M-token attention kernels).
const STD_KERNEL_CONTEXT: usize = crate::kernels::attention::MAX_SEQ;

/// Computes the served model id for a Gemma 4 checkpoint from its
/// `general.name`, per-layer embedding width, and layer count, matching
/// `origin/main:src/gemma4/engine.rs`.
pub(crate) fn gemma4_served_id_of(
    name: &str,
    ple_dim: u64,
    block_count: u64,
) -> &'static str {
    let is_med = name.to_ascii_lowercase().contains("medgemma");
    if ple_dim > 0 {
        if is_med {
            "medgemma-2-e4b-it"
        } else if block_count == 35 {
            "gemma-4-e2b"
        } else {
            "gemma-4-e4b"
        }
    } else if is_med {
        "medgemma-2-26b-a4b-it"
    } else {
        "gemma-4-26b-a4b"
    }
}

fn qwen35_served_id(name: &str) -> &'static str {
    let mut id = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() || c == '.' {
            id.push(c);
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
    }
    let id = id.trim_end_matches('-');
    if id.is_empty() {
        "qwen3.5"
    } else {
        Box::leak(id.to_string().into_boxed_str())
    }
}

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
        if let LayerStatePlan::Gdn {
            qkv_dim,
            conv_kernel,
            v_heads,
            head_dim,
            ..
        } = *plan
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
            total = total
                .checked_add(conv_bytes)
                .context("GDN snapshot size overflow")?;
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
        total = total
            .checked_add(codes_bytes)
            .context("GDN snapshot size overflow")?;
    }
    Ok(total)
}

enum GraphBackend {
    Generic(LoadedGraph),
    Gemma4(Gemma4GraphExec),
    Glimmer(GlimmerGraphExec),
    Glm53(Glm53GraphExec),
    Ds4(Ds4GraphExec),
    Qwen4Exp(Qwen4ExpGraphExec),
    Inkling2(Inkling2GraphExec),
    #[cfg(target_os = "linux")]
    Mistral5(Mistral5GraphExec),
}

impl GraphBackend {
    fn max_prefill_chunk(&self) -> usize {
        match self {
            Self::Generic(graph) => graph.prefill_chunk_rows(),
            Self::Gemma4(exec) => exec.prefill_rows(),
            Self::Glimmer(exec) => exec.prefill_chunk_tokens(),
            Self::Glm53(exec) => exec.prefill_rows(),
            Self::Ds4(exec) => exec.prefill_rows(),
            Self::Qwen4Exp(exec) => exec.prefill_chunk(),
            Self::Inkling2(exec) => exec.prefill_rows(),
            #[cfg(target_os = "linux")]
            Self::Mistral5(exec) => exec.prefill_rows(),
        }
    }
}

/// Immutable weights and compiled schedule for a declarative `lily-graph.json` model.
pub struct GraphModel {
    backend: GraphBackend,
    spec: ModelGraphSpec,
    max_seq: usize,
    prefill_chunk: usize,
    gpu_decode: bool,
    gpu_batch: bool,
    verify_batch_rows: usize,
}

#[derive(Clone)]
enum GraphSnapshotInner {
    Generic {
        core: UnifiedSnapshot,
        dflash2: Option<Rc<crate::dflash2::DFlash2Snapshot>>,
        mtp: Option<GenericMtpSnapshot>,
        mtp_pending: Option<Vec<u8>>,
    },
    Gemma4(Gemma4GraphSnapshot),
    Glimmer(GlimmerGraphSnapshot),
    Glm53(Glm53GraphSnapshot),
    Ds4(Ds4GraphSnapshot),
    Qwen4Exp(Qwen4ExpGraphSnapshot),
    Inkling2(Inkling2GraphSnapshot),
    #[cfg(target_os = "linux")]
    Mistral5(Mistral5GraphSnapshot),
}

/// Snapshot recording the position and any recurrent/sliding-window state
/// owned by a [`GraphState`] across all Graph IR execution backends.
#[derive(Clone)]
pub struct GraphSnapshot {
    inner: GraphSnapshotInner,
}

#[cfg(test)]
impl GraphSnapshot {
    pub(crate) fn from_inkling2(inner: Inkling2GraphSnapshot) -> Self {
        Self { inner: GraphSnapshotInner::Inkling2(inner) }
    }
}

impl SnapshotApi for GraphSnapshot {
    fn pos(&self) -> usize {
        match &self.inner {
            GraphSnapshotInner::Generic { core, .. } => core.pos(),
            GraphSnapshotInner::Gemma4(s) => s.pos(),
            GraphSnapshotInner::Glimmer(s) => s.pos(),
            GraphSnapshotInner::Glm53(s) => s.pos(),
            GraphSnapshotInner::Ds4(s) => s.pos(),
            GraphSnapshotInner::Qwen4Exp(s) => s.pos(),
            GraphSnapshotInner::Inkling2(s) => s.pos(),
            #[cfg(target_os = "linux")]
            GraphSnapshotInner::Mistral5(s) => s.pos(),
        }
    }

    fn bytes(&self) -> usize {
        match &self.inner {
            GraphSnapshotInner::Generic { core, dflash2, mtp, mtp_pending } => {
                core.bytes()
                    + dflash2.as_ref().map_or(0, |d| d.bytes())
                    + mtp.as_ref().map_or(0, GenericMtpSnapshot::bytes)
                    + mtp_pending.as_ref().map_or(0, Vec::len)
            }
            GraphSnapshotInner::Gemma4(s) => s.bytes(),
            GraphSnapshotInner::Glimmer(s) => s.bytes(),
            GraphSnapshotInner::Glm53(s) => s.bytes(),
            GraphSnapshotInner::Ds4(s) => s.bytes(),
            GraphSnapshotInner::Qwen4Exp(s) => s.bytes(),
            GraphSnapshotInner::Inkling2(s) => s.bytes(),
            #[cfg(target_os = "linux")]
            GraphSnapshotInner::Mistral5(s) => s.bytes(),
        }
    }

    fn layout(&self) -> Result<Vec<Segment>> {
        match &self.inner {
            GraphSnapshotInner::Generic { core, dflash2, mtp, mtp_pending } => {
                ensure!(
                    dflash2.is_none(),
                    "graph_ir DFlash2 state cannot be persisted"
                );
                let mut out = core.layout()?;
                if let Some(pending) = mtp_pending
                    .as_deref()
                    .or_else(|| mtp.as_ref().map(|m| m.pending_h.as_slice()))
                {
                    out.push(Segment::Bytes(pending.to_vec()));
                }
                Ok(out)
            }
            GraphSnapshotInner::Gemma4(s) => s.layout(),
            GraphSnapshotInner::Glimmer(s) => s.layout(),
            GraphSnapshotInner::Glm53(s) => s.layout(),
            GraphSnapshotInner::Ds4(s) => s.layout(),
            GraphSnapshotInner::Qwen4Exp(s) => s.layout(),
            GraphSnapshotInner::Inkling2(s) => s.layout(),
            #[cfg(target_os = "linux")]
            GraphSnapshotInner::Mistral5(s) => s.layout(),
        }
    }
}

enum GraphStateInner {
    Generic {
        core: UnifiedState,
        spec: GraphSpecState,
    },
    Gemma4(Gemma4GraphState),
    Glimmer(GlimmerGraphState),
    Glm53(Glm53GraphState),
    Ds4(Ds4GraphState),
    Qwen4Exp(Qwen4ExpGraphState),
    Inkling2(Inkling2GraphState),
    #[cfg(target_os = "linux")]
    Mistral5(Mistral5GraphState),
}

/// Per-session KV caches, optional recurrent GDN states or sliding-window rings,
/// and sequence position for [`GraphModel`].
pub struct GraphState {
    inner: GraphStateInner,
}

#[cfg(test)]
impl GraphState {
    pub(crate) fn from_inkling2(inner: Inkling2GraphState) -> Self {
        Self { inner: GraphStateInner::Inkling2(inner) }
    }

    pub(crate) fn as_inkling2(&self) -> Option<&Inkling2GraphState> {
        match &self.inner {
            GraphStateInner::Inkling2(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_inkling2_mut(&mut self) -> Option<&mut Inkling2GraphState> {
        match &mut self.inner {
            GraphStateInner::Inkling2(s) => Some(s),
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
            GraphStateInner::Generic { core, spec } => {
                core.truncate(pos);
                spec.truncate(pos);
            }
            GraphStateInner::Gemma4(s) => s.truncate(pos),
            GraphStateInner::Glimmer(s) => s.truncate(pos),
            GraphStateInner::Glm53(s) => s.pos = s.pos.min(pos),
            GraphStateInner::Ds4(s) => s.truncate(pos),
            GraphStateInner::Qwen4Exp(s) => s.truncate(pos),
            GraphStateInner::Inkling2(s) => s.truncate(pos),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.pos = s.pos.min(pos),
        }
    }

    /// Rewinds the state cursor back to `pos`, failing if `pos` is past the
    /// current position.
    pub fn rollback(&mut self, pos: usize) -> Result<()> {
        match &mut self.inner {
            GraphStateInner::Generic { core, spec } => {
                core.rollback(pos)?;
                spec.truncate(pos);
                Ok(())
            }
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
            GraphStateInner::Mistral5(s) => {
                ensure!(pos <= s.pos, "cannot rollback from {} to {pos}", s.pos);
                s.pos = pos;
                Ok(())
            }
        }
    }
}

impl DecodeStateApi for GraphState {
    type Snapshot = GraphSnapshot;

    fn pos(&self) -> usize {
        match &self.inner {
            GraphStateInner::Generic { core, .. } => core.pos(),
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
        match &mut self.inner {
            GraphStateInner::Generic { core, spec } => {
                core.advance(n);
                if n > 0
                    && let Some(h) = spec.hybrid_mut()
                {
                    h.invalidate_mtp();
                }
            }
            GraphStateInner::Gemma4(s) => s.advance(n),
            GraphStateInner::Glimmer(s) => s.advance(n),
            GraphStateInner::Glm53(s) => s.advance(n),
            GraphStateInner::Ds4(s) => s.advance(n),
            GraphStateInner::Qwen4Exp(s) => s.advance(n),
            GraphStateInner::Inkling2(s) => s.advance(n),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.advance(n),
        }
    }

    fn advance_batch(&mut self) {
        match &mut self.inner {
            GraphStateInner::Generic { core, spec } => {
                core.advance(1);
                if let Some(m) = spec.mtp_state_mut() {
                    m.pos = core.pos();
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
        match &mut self.inner {
            GraphStateInner::Generic { core, spec } => {
                core.reset()?;
                spec.reset();
                Ok(())
            }
            GraphStateInner::Gemma4(s) => s.reset(),
            GraphStateInner::Glimmer(s) => s.reset(),
            GraphStateInner::Glm53(s) => s.reset(),
            GraphStateInner::Ds4(s) => s.reset(),
            GraphStateInner::Qwen4Exp(s) => s.reset(),
            GraphStateInner::Inkling2(s) => s.reset(),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.reset(),
        }
    }

    fn capacity(&self) -> usize {
        match &self.inner {
            GraphStateInner::Generic { core, .. } => core.capacity(),
            GraphStateInner::Gemma4(s) => s.capacity(),
            GraphStateInner::Glimmer(s) => s.capacity(),
            GraphStateInner::Glm53(s) => s.capacity,
            GraphStateInner::Ds4(s) => s.capacity,
            GraphStateInner::Qwen4Exp(s) => s.capacity(),
            GraphStateInner::Inkling2(s) => s.capacity,
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.capacity,
        }
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        match &mut self.inner {
            GraphStateInner::Generic { core, spec } => {
                if let Some(dst) = spec.dflash2_state_mut() {
                    dst.ensure_full_capacity_for_pos(ctx, tokens, core.pos())?;
                }
                if let Some(m) = spec.mtp_state_mut() {
                    m.ensure_capacity(ctx, tokens)?;
                }
                core.ensure_capacity(ctx, tokens)
            }
            GraphStateInner::Gemma4(s) => s.ensure_capacity(ctx, tokens),
            GraphStateInner::Glimmer(s) => s.ensure_capacity(ctx, tokens),
            GraphStateInner::Glm53(s) => s.ensure_capacity(ctx, tokens),
            GraphStateInner::Ds4(s) => s.ensure_capacity(ctx, tokens),
            GraphStateInner::Qwen4Exp(s) => s.ensure_capacity(ctx, tokens),
            GraphStateInner::Inkling2(s) => s.ensure_capacity(ctx, tokens),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.ensure_capacity(ctx, tokens),
        }
    }

    fn bytes(&self) -> usize {
        match &self.inner {
            GraphStateInner::Generic { core, spec } => core.bytes() + spec.bytes(),
            GraphStateInner::Gemma4(s) => s.bytes(),
            GraphStateInner::Glimmer(s) => s.bytes(),
            GraphStateInner::Glm53(s) => s.bytes(),
            GraphStateInner::Ds4(s) => s.bytes(),
            GraphStateInner::Qwen4Exp(s) => s.bytes(),
            GraphStateInner::Inkling2(s) => s.bytes(),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.bytes(),
        }
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Self::Snapshot> {
        let inner = match &self.inner {
            GraphStateInner::Generic { core, spec } => {
                let core = core.snapshot(ctx)?;
                let dflash2 = spec.snapshot(ctx)?.map(Rc::new);
                let mtp = spec.snapshot_mtp(core.pos());
                GraphSnapshotInner::Generic { core, dflash2, mtp, mtp_pending: None }
            }
            GraphStateInner::Gemma4(s) => GraphSnapshotInner::Gemma4(s.snapshot(ctx)?),
            GraphStateInner::Glimmer(s) => {
                GraphSnapshotInner::Glimmer(s.snapshot(ctx)?)
            }
            GraphStateInner::Glm53(s) => GraphSnapshotInner::Glm53(s.snapshot(ctx)?),
            GraphStateInner::Ds4(s) => GraphSnapshotInner::Ds4(s.snapshot(ctx)?),
            GraphStateInner::Qwen4Exp(s) => {
                GraphSnapshotInner::Qwen4Exp(s.snapshot(ctx)?)
            }
            GraphStateInner::Inkling2(s) => {
                GraphSnapshotInner::Inkling2(s.snapshot(ctx)?)
            }
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => {
                GraphSnapshotInner::Mistral5(s.snapshot(ctx)?)
            }
        };
        Ok(GraphSnapshot { inner })
    }

    fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Self::Snapshot>> {
        match &self.inner {
            GraphStateInner::Generic { core, spec } => {
                if spec.dflash2_state().is_some() || spec.mtp_state().is_some() {
                    return Ok(None);
                }
                Ok(core.snapshot_at(ctx, pos, fed_from)?.map(|core| GraphSnapshot {
                    inner: GraphSnapshotInner::Generic {
                        core,
                        dflash2: None,
                        mtp: None,
                        mtp_pending: None,
                    },
                }))
            }
            GraphStateInner::Gemma4(s) => Ok(s
                .snapshot_at(ctx, pos, fed_from)?
                .map(|snap| GraphSnapshot { inner: GraphSnapshotInner::Gemma4(snap) })),
            GraphStateInner::Glimmer(s) => {
                Ok(s.snapshot_at(ctx, pos, fed_from)?.map(|snap| GraphSnapshot {
                    inner: GraphSnapshotInner::Glimmer(snap),
                }))
            }
            GraphStateInner::Glm53(s) => Ok(s
                .snapshot_at(ctx, pos, fed_from)?
                .map(|snap| GraphSnapshot { inner: GraphSnapshotInner::Glm53(snap) })),
            GraphStateInner::Ds4(_) => Ok(None),
            GraphStateInner::Qwen4Exp(s) => {
                Ok(s.snapshot_at(ctx, pos, fed_from)?.map(|snap| GraphSnapshot {
                    inner: GraphSnapshotInner::Qwen4Exp(snap),
                }))
            }
            GraphStateInner::Inkling2(s) => {
                Ok(s.snapshot_at(ctx, pos, fed_from)?.map(|snap| GraphSnapshot {
                    inner: GraphSnapshotInner::Inkling2(snap),
                }))
            }
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(_) => Ok(None),
        }
    }

    fn can_snapshot_at(&self) -> bool {
        match &self.inner {
            GraphStateInner::Generic { core, spec } => {
                core.can_snapshot_at()
                    && spec.dflash2_state().is_none()
                    && spec.mtp_state().is_none()
            }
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
        match (&mut self.inner, &snapshot.inner) {
            (
                GraphStateInner::Generic { core, spec },
                GraphSnapshotInner::Generic {
                    core: snap_core,
                    dflash2,
                    mtp,
                    mtp_pending,
                },
            ) => {
                core.restore(ctx, snap_core)?;
                spec.restore(ctx, dflash2.as_deref())?;
                if let Some(m) = mtp {
                    spec.restore_mtp(Some(m))?;
                } else if let Some(pending) = mtp_pending {
                    ensure!(
                        spec.mtp_state().is_some(),
                        "graph_ir MTP snapshot mismatch"
                    );
                    spec.restore_mtp_pending(snap_core.pos(), pending)?;
                } else {
                    spec.restore_mtp(None)?;
                }
                Ok(())
            }
            (GraphStateInner::Gemma4(s), GraphSnapshotInner::Gemma4(snap)) => {
                s.restore(ctx, snap)
            }
            (GraphStateInner::Glimmer(s), GraphSnapshotInner::Glimmer(snap)) => {
                s.restore(ctx, snap)
            }
            (GraphStateInner::Glm53(s), GraphSnapshotInner::Glm53(snap)) => {
                s.restore(ctx, snap)
            }
            (GraphStateInner::Ds4(s), GraphSnapshotInner::Ds4(snap)) => {
                s.restore(ctx, snap)
            }
            (GraphStateInner::Qwen4Exp(s), GraphSnapshotInner::Qwen4Exp(snap)) => {
                s.restore(ctx, snap)
            }
            (GraphStateInner::Inkling2(s), GraphSnapshotInner::Inkling2(snap)) => {
                s.restore(ctx, snap)
            }
            #[cfg(target_os = "linux")]
            (GraphStateInner::Mistral5(s), GraphSnapshotInner::Mistral5(snap)) => {
                s.restore(ctx, snap)
            }
            _ => bail!("graph_ir snapshot backend does not match state backend"),
        }
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        match &self.inner {
            GraphStateInner::Generic { core, spec } => {
                core.visit_prefix(tokens, written, visitor)?;
                if let Some(m) = spec.mtp_state() {
                    let skip = written - tokens;
                    visit_kv_cache_rows(&m.k, tokens, skip, visitor)?;
                    visit_kv_cache_rows(&m.v, tokens, skip, visitor)?;
                }
                Ok(())
            }
            GraphStateInner::Gemma4(s) => s.visit_prefix(tokens, written, visitor),
            GraphStateInner::Glimmer(s) => s.visit_prefix(tokens, written, visitor),
            GraphStateInner::Glm53(s) => s.visit_prefix(tokens, written, visitor),
            GraphStateInner::Ds4(s) => s.visit_prefix(tokens, written, visitor),
            GraphStateInner::Qwen4Exp(s) => s.visit_prefix(tokens, written, visitor),
            GraphStateInner::Inkling2(s) => s.visit_prefix(tokens, written, visitor),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.visit_prefix(tokens, written, visitor),
        }
    }

    fn live_layout(&self) -> Result<Vec<Segment>> {
        match &self.inner {
            GraphStateInner::Generic { core, spec } => {
                ensure!(
                    spec.dflash2_state().is_none(),
                    "graph_ir DFlash2 state cannot be persisted"
                );
                ensure!(!spec.is_pending(), "a speculative step is still pending");
                let mut out = core.live_layout()?;
                if let Some((_, pending)) = spec.mtp_pending_snapshot() {
                    out.push(Segment::Bytes(pending));
                }
                Ok(out)
            }
            GraphStateInner::Gemma4(s) => s.live_layout(),
            GraphStateInner::Glimmer(s) => s.live_layout(),
            GraphStateInner::Glm53(s) => s.live_layout(),
            GraphStateInner::Ds4(s) => s.live_layout(),
            GraphStateInner::Qwen4Exp(s) => s.live_layout(),
            GraphStateInner::Inkling2(s) => s.live_layout(),
            #[cfg(target_os = "linux")]
            GraphStateInner::Mistral5(s) => s.live_layout(),
        }
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        match (&mut self.inner, &from.inner) {
            (
                GraphStateInner::Generic { .. },
                GraphStateInner::Generic { .. },
            ) => {
                {
                    let GraphStateInner::Generic { core: src, spec: src_spec } =
                        &from.inner
                    else {
                        unreachable!()
                    };
                    let GraphStateInner::Generic { core: dst, spec: dst_spec } =
                        &self.inner
                    else {
                        unreachable!()
                    };
                    let from_pos = src.pos();
                    ensure!(
                        tokens <= from_pos,
                        "prefix of {tokens} from a state at {from_pos}"
                    );
                    ensure!(
                        dst.can_snapshot_at() || tokens == from_pos,
                        "cannot copy partial prefix ({tokens} < {from_pos}) of recurrent GDN state",
                    );
                    ensure!(
                        dst_spec.dflash2_state().is_none() || tokens == from_pos,
                        "cannot copy partial prefix ({tokens} < {from_pos}) of DFlash2 state",
                    );
                    ensure!(
                        dst_spec.mtp_state().is_some()
                            == src_spec.mtp_state().is_some(),
                        "graph_ir MTP prefix copy mismatch",
                    );
                }
                let GraphStateInner::Generic { core: src, spec: src_spec } =
                    &from.inner
                else {
                    unreachable!()
                };
                let GraphStateInner::Generic { core: dst, spec: dst_spec } =
                    &mut self.inner
                else {
                    unreachable!()
                };
                if let Some(dflash2) = dst_spec.dflash2_state_mut() {
                    dflash2.ensure_full_capacity_for_pos(ctx, tokens, dst.pos())?;
                }
                if let Some(m) = dst_spec.mtp_state_mut() {
                    m.ensure_capacity(ctx, tokens)?;
                }
                dst.copy_prefix_from(ctx, src, tokens)?;
                dst_spec.copy_prefix_from(src_spec, tokens)
            }
            (GraphStateInner::Gemma4(_), GraphStateInner::Gemma4(src)) => {
                let GraphStateInner::Gemma4(dst) = &mut self.inner else {
                    unreachable!()
                };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            (GraphStateInner::Glimmer(_), GraphStateInner::Glimmer(src)) => {
                let GraphStateInner::Glimmer(dst) = &mut self.inner else {
                    unreachable!()
                };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            (GraphStateInner::Glm53(_), GraphStateInner::Glm53(src)) => {
                let GraphStateInner::Glm53(dst) = &mut self.inner else {
                    unreachable!()
                };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            (GraphStateInner::Ds4(_), GraphStateInner::Ds4(src)) => {
                let GraphStateInner::Ds4(dst) = &mut self.inner else { unreachable!() };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            (GraphStateInner::Qwen4Exp(_), GraphStateInner::Qwen4Exp(src)) => {
                let GraphStateInner::Qwen4Exp(dst) = &mut self.inner else {
                    unreachable!()
                };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            (GraphStateInner::Inkling2(_), GraphStateInner::Inkling2(src)) => {
                let GraphStateInner::Inkling2(dst) = &mut self.inner else {
                    unreachable!()
                };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            #[cfg(target_os = "linux")]
            (GraphStateInner::Mistral5(_), GraphStateInner::Mistral5(src)) => {
                let GraphStateInner::Mistral5(dst) = &mut self.inner else {
                    unreachable!()
                };
                dst.copy_prefix_from(ctx, src, tokens)
            }
            _ => bail!("graph_ir copy_prefix_from backend mismatch"),
        }
    }
}

enum GraphScratchInner {
    Generic {
        core: UnifiedScratch,
        exec: RefCell<ExecScratch>,
        spec: RefCell<GraphSpecScratch>,
    },
    Gemma4(Gemma4GraphBatchScratch),
    Glimmer(GlimmerGraphBatchScratch),
    Glm53(Glm53GraphBatchScratch),
    Ds4(Ds4GraphBatchScratch),
    Qwen4Exp(Qwen4ExpGraphBatchScratch),
    Inkling2(Inkling2GraphBatchScratch),
    #[cfg(target_os = "linux")]
    Mistral5(Mistral5GraphBatchScratch),
}

/// Reusable per-engine buffers and sampler state for [`GraphModel`].
pub struct GraphScratch {
    inner: GraphScratchInner,
}

impl GraphScratch {
    fn core(&self) -> &UnifiedScratch {
        match &self.inner {
            GraphScratchInner::Generic { core, .. } => core,
            GraphScratchInner::Gemma4(b) => &b.core,
            GraphScratchInner::Glimmer(b) => &b.core,
            GraphScratchInner::Glm53(b) => &b.core,
            GraphScratchInner::Ds4(b) => &b.core,
            GraphScratchInner::Qwen4Exp(b) => &b.core,
            GraphScratchInner::Inkling2(b) => &b.core,
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => &b.core,
        }
    }

    fn core_mut(&mut self) -> &mut UnifiedScratch {
        match &mut self.inner {
            GraphScratchInner::Generic { core, .. } => core,
            GraphScratchInner::Gemma4(b) => &mut b.core,
            GraphScratchInner::Glimmer(b) => &mut b.core,
            GraphScratchInner::Glm53(b) => &mut b.core,
            GraphScratchInner::Ds4(b) => &mut b.core,
            GraphScratchInner::Qwen4Exp(b) => &mut b.core,
            GraphScratchInner::Inkling2(b) => &mut b.core,
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => &mut b.core,
        }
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
        if let GraphScratchInner::Generic { spec, .. } = &self.inner {
            spec.borrow_mut().clear_copy_drafts();
        }
    }
}

impl ModelState for GraphModel {
    type State = GraphState;
    type Scratch = GraphScratch;
}

impl MemoryPolicy for GraphModel {
    fn uses_single_session_expert_plan(&self) -> bool {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.uses_single_session_expert_plan(),
            _ => false,
        }
    }

    fn expert_cache_stats(&self) -> Option<crate::experts::ExpertCacheStats> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.expert_cache_stats(),
            GraphBackend::Qwen4Exp(exec) => exec.expert_cache_stats(),
            GraphBackend::Inkling2(exec) => exec.expert_cache_stats(),
            _ => None,
        }
    }

    fn expert_cache_slots(&self) -> Option<usize> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.expert_cache_slots(),
            GraphBackend::Qwen4Exp(exec) => exec.expert_cache_slots(),
            GraphBackend::Inkling2(exec) => exec.expert_cache_slots(),
            _ => None,
        }
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_chunk)
    }

    fn ngram_table_bytes(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.ngram_table_bytes(),
            _ => None,
        }
    }

    fn warm_storage(&self, lock: bool) -> Result<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.warm_storage(lock),
            _ => Ok(0),
        }
    }

    fn paged_table(&self) -> Option<std::sync::Arc<crate::engine::ngram::PagedTable>> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.paged_table(),
            _ => None,
        }
    }

    fn paged_storage_bytes(&self) -> usize {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.paged_storage_bytes(),
            _ => 0,
        }
    }

    fn extra_resident_bytes(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.ane_non_vulkan_bytes(),
            GraphBackend::Gemma4(exec) => exec.extra_resident_bytes(),
            GraphBackend::Glimmer(exec) => exec.extra_resident_bytes(),
            GraphBackend::Qwen4Exp(exec) => exec.ane_non_vulkan_bytes(),
            GraphBackend::Inkling2(exec) => exec.extra_resident_bytes(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.extra_resident_bytes(),
            _ => 0,
        }
    }

    fn planned_memory(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.planned_memory(),
            _ => None,
        }
    }

    fn memory_limit(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.memory_limit(),
            GraphBackend::Gemma4(exec) => exec.memory_limit(),
            GraphBackend::Glimmer(exec) => exec.memory_limit(),
            GraphBackend::Glm53(exec) => exec.memory_limit(),
            GraphBackend::Ds4(exec) => exec.memory_limit(),
            GraphBackend::Qwen4Exp(exec) => exec.memory_limit(),
            GraphBackend::Inkling2(exec) => exec.memory_limit(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.memory_limit(),
        }
    }

    fn session_reserve(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.session_reserve(),
            _ => None,
        }
    }

    fn acquire_reserve(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.acquire_reserve(),
            GraphBackend::Gemma4(exec) => exec.acquire_reserve(),
            GraphBackend::Glimmer(exec) => exec.acquire_reserve(),
            GraphBackend::Glm53(exec) => exec.acquire_reserve(),
            GraphBackend::Ds4(exec) => exec.acquire_reserve(),
            GraphBackend::Qwen4Exp(exec) => exec.acquire_reserve(),
            GraphBackend::Inkling2(exec) => exec.acquire_reserve(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(_) => None,
        }
    }

    fn bytes_per_token(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph
                .kv_shapes
                .iter()
                .map(|&(kvh, hd)| 2 * kvh * hd * DType::BF16.size())
                .sum(),
            GraphBackend::Gemma4(exec) => exec.bytes_per_token(),
            GraphBackend::Glimmer(exec) => exec.bytes_per_token(),
            GraphBackend::Glm53(exec) => exec.bytes_per_token(),
            GraphBackend::Ds4(exec) => exec.bytes_per_token(),
            GraphBackend::Qwen4Exp(exec) => exec.bytes_per_token(),
            GraphBackend::Inkling2(exec) => exec.bytes_per_token(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.bytes_per_token(),
        }
    }

    fn kv_format(&self) -> KvFormat {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.kv_format(),
            GraphBackend::Inkling2(exec) => exec.kv_format(),
            _ => KvFormat::Bf16,
        }
    }

    fn kv_format_name(&self) -> &'static str {
        match &self.backend {
            GraphBackend::Generic(_) => KvFormat::Bf16.name(),
            GraphBackend::Gemma4(_) => "f16",
            GraphBackend::Glimmer(exec) => exec.kv_format_name(),
            GraphBackend::Glm53(_) => "f16",
            GraphBackend::Ds4(_) => "f16",
            GraphBackend::Qwen4Exp(exec) => exec.kv_format().name(),
            GraphBackend::Inkling2(exec) => exec.kv_format_name(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.kv_format_name(),
        }
    }

    fn cache_budget_floor(&self) -> Option<usize> {
        match &self.backend {
            GraphBackend::Generic(_) => {
                Some(self.bytes_per_token().saturating_mul(256).max(1 << 20))
            }
            GraphBackend::Gemma4(exec) => Some(exec.cache_budget_floor().max(1 << 20)),
            GraphBackend::Glimmer(exec) => {
                Some(exec.session_bytes(256, 0).max(1 << 20))
            }
            GraphBackend::Glm53(exec) => Some(exec.session_bytes(256, 0).max(1 << 20)),
            GraphBackend::Ds4(exec) => Some(exec.session_bytes(256, 0).max(1 << 20)),
            GraphBackend::Qwen4Exp(exec) => {
                Some(exec.session_bytes(256, 0).max(1 << 20))
            }
            GraphBackend::Inkling2(exec) => {
                Some(exec.session_bytes(256, 0).max(1 << 20))
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                Some(exec.cache_budget_floor().max(1 << 20))
            }
        }
    }

    fn weight_buffers(&self) -> Vec<Buffer> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.weight_buffers(),
            GraphBackend::Gemma4(exec) => exec.weight_buffer_handles(),
            GraphBackend::Glimmer(exec) => exec.owned_weight_buffers(),
            GraphBackend::Glm53(exec) => exec.weight_buffer_handles(),
            GraphBackend::Ds4(exec) => exec.weight_buffer_handles(),
            GraphBackend::Qwen4Exp(exec) => exec.weight_buffer_handles(),
            GraphBackend::Inkling2(exec) => exec.weight_buffer_handles(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.weight_buffer_handles(),
        }
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        match &self.backend {
            GraphBackend::Generic(graph) => {
                Some(graph.session_bytes_for(capacity, checkpoints))
            }
            GraphBackend::Gemma4(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
            GraphBackend::Glimmer(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
            GraphBackend::Glm53(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
            GraphBackend::Ds4(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
            GraphBackend::Qwen4Exp(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
            GraphBackend::Inkling2(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                Some(exec.session_bytes(capacity, checkpoints) as u64)
            }
        }
    }
}

impl Persistence for GraphModel {
    fn persistence_format(&self) -> Option<String> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.persistence_format_for(
                graph.spec.arch_family.as_str(),
                KvFormat::Bf16,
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
        let inner = match &self.backend {
            GraphBackend::Generic(graph) => {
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
                    GraphSnapshotInner::Generic {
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
                    GraphSnapshotInner::Generic {
                        core,
                        dflash2: None,
                        mtp: None,
                        mtp_pending: None,
                    }
                }
            }
            GraphBackend::Gemma4(exec) => {
                GraphSnapshotInner::Gemma4(exec.read_snapshot(ctx, r)?)
            }
            GraphBackend::Glimmer(exec) => {
                GraphSnapshotInner::Glimmer(exec.read_snapshot(ctx, r)?)
            }
            GraphBackend::Glm53(exec) => {
                GraphSnapshotInner::Glm53(exec.read_snapshot(ctx, r)?)
            }
            GraphBackend::Ds4(exec) => {
                GraphSnapshotInner::Ds4(exec.read_snapshot(ctx, r)?)
            }
            GraphBackend::Qwen4Exp(exec) => {
                GraphSnapshotInner::Qwen4Exp(exec.read_snapshot(ctx, r)?)
            }
            GraphBackend::Inkling2(exec) => {
                GraphSnapshotInner::Inkling2(exec.read_snapshot(ctx, r)?)
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                GraphSnapshotInner::Mistral5(exec.read_snapshot(ctx, r)?)
            }
        };
        Ok(GraphSnapshot { inner })
    }
}

impl Speculation for GraphModel {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        match &mut self.backend {
            GraphBackend::Generic(graph) => graph.dflash2_weights_mut(),
            GraphBackend::Glimmer(exec) => exec.calibration_head(),
            GraphBackend::Glm53(exec) => exec.calibration_head(),
            GraphBackend::Qwen4Exp(exec) => exec.calibration_head(),
            GraphBackend::Inkling2(exec) => exec.calibration_head(),
            _ => None,
        }
    }

    fn default_mtp_drafts(&self, ctx: &MetalContext) -> usize {
        match &self.backend {
            GraphBackend::Glimmer(exec) => exec.default_mtp_drafts(ctx),
            #[cfg(target_os = "linux")]
            GraphBackend::Qwen4Exp(exec) => exec.default_mtp_drafts(ctx),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.default_mtp_drafts(ctx),
            _ => 2,
        }
    }

    fn serial_draft_ramp(&self) -> bool {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.serial_draft_ramp(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.serial_draft_ramp(),
            _ => false,
        }
    }

    fn max_drafts(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.max_drafts(),
            GraphBackend::Gemma4(exec) => exec.max_drafts(),
            GraphBackend::Glimmer(exec) => exec.max_drafts(),
            GraphBackend::Glm53(exec) => exec.max_drafts(),
            GraphBackend::Ds4(exec) => exec.max_drafts(),
            GraphBackend::Qwen4Exp(exec) => exec.max_drafts(),
            GraphBackend::Inkling2(exec) => exec.max_drafts(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.max_drafts(),
        }
    }

    fn max_copy_drafts(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.max_copy_drafts(),
            GraphBackend::Gemma4(exec) => exec.max_copy_drafts(),
            GraphBackend::Glimmer(exec) => exec.max_copy_drafts(),
            GraphBackend::Glm53(exec) => exec.max_copy_drafts(),
            GraphBackend::Ds4(exec) => exec.max_copy_drafts(),
            GraphBackend::Qwen4Exp(exec) => exec.max_copy_drafts(),
            GraphBackend::Inkling2(exec) => exec.max_drafts(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.max_copy_drafts(),
        }
    }

    fn can_trim_drafts(&self, drafts: usize) -> bool {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.can_trim_drafts(drafts),
            GraphBackend::Ds4(exec) => exec.can_trim_drafts(drafts),
            GraphBackend::Qwen4Exp(exec) => exec.can_trim_drafts(drafts),
            _ => false,
        }
    }

    fn supports_sampled_copy(&self) -> bool {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.supports_sampled_copy(),
            GraphBackend::Gemma4(exec) => exec.supports_sampled_copy(),
            GraphBackend::Glimmer(exec) => exec.supports_sampled_copy(),
            GraphBackend::Glm53(exec) => exec.supports_sampled_copy(),
            GraphBackend::Ds4(exec) => exec.supports_sampled_copy(),
            GraphBackend::Qwen4Exp(exec) => exec.supports_sampled_copy(),
            GraphBackend::Inkling2(_) => false,
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.supports_sampled_copy(),
        }
    }

    fn verifies_plain_steps(&self) -> bool {
        match &self.backend {
            GraphBackend::Glimmer(exec) => exec.verifies_plain_steps(),
            GraphBackend::Inkling2(exec) => exec.verifies_plain_steps(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.verifies_plain_steps(),
            _ => false,
        }
    }

    fn self_gating_drafts(&self, state: &GraphState, drafts: usize) -> bool {
        match (&self.backend, &state.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { spec, .. },
            ) => graph.self_gating_drafts(spec, drafts),
            (GraphBackend::Glimmer(exec), GraphStateInner::Glimmer(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            (GraphBackend::Glm53(exec), GraphStateInner::Glm53(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            (GraphBackend::Inkling2(exec), GraphStateInner::Inkling2(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphStateInner::Mistral5(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            _ => false,
        }
    }

    fn observe_spec_step(
        &self,
        state: &mut GraphState,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        match (&self.backend, &mut state.inner) {
            (GraphBackend::Generic(_), GraphStateInner::Generic { core, spec }) => {
                let verified = if spec.last_verified_dflash2() {
                    crate::spec::control::DrafterKind::DFlash2
                } else {
                    crate::spec::control::DrafterKind::Mtp
                };
                let pos = core.pos();
                if let Some(hybrid) = spec.hybrid_mut() {
                    hybrid.observe(
                        pos, verified, max_drafts, proposed, accepted, step_ms,
                        from_copy,
                    );
                }
            }
            (GraphBackend::Glm53(exec), GraphStateInner::Glm53(st)) => {
                exec.observe_spec_step(
                    st, max_drafts, proposed, accepted, step_ms, from_copy,
                );
            }
            (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) => {
                exec.observe_spec_step(
                    st, max_drafts, proposed, accepted, step_ms, from_copy,
                );
            }
            (GraphBackend::Inkling2(exec), GraphStateInner::Inkling2(st)) => {
                exec.observe_spec_step(
                    st, max_drafts, proposed, accepted, step_ms, from_copy,
                );
            }
            _ => {}
        }
    }

    fn reset_draft_rng(&self, state: &mut GraphState) {
        match (&self.backend, &mut state.inner) {
            (GraphBackend::Generic(_), GraphStateInner::Generic { spec, .. }) => {
                spec.reset_rng();
            }
            (GraphBackend::Glimmer(exec), GraphStateInner::Glimmer(st)) => {
                exec.reset_draft_rng(st);
            }
            (GraphBackend::Glm53(exec), GraphStateInner::Glm53(st)) => {
                exec.reset_draft_rng(st);
            }
            (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) => {
                exec.reset_draft_rng(st);
            }
            (GraphBackend::Inkling2(exec), GraphStateInner::Inkling2(st)) => {
                exec.reset_draft_rng(st);
            }
            _ => {}
        }
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic { spec, .. }) => {
                graph.set_copy_draft_dists(spec.get_mut(), drafts)
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                exec.set_copy_draft_dists(batch, drafts)
            }
            (GraphBackend::Glm53(exec), GraphScratchInner::Glm53(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Inkling2(_), _) => {
                bail!("inkling2 graph_ir does not support sampled ContextCopy drafts")
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            _ => bail!("graph_ir backend/scratch mismatch during set_copy_draft_dists"),
        }
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        if let (
            GraphBackend::Generic(_),
            GraphStateInner::Generic { core: st, .. },
            GraphScratchInner::Generic { .. },
        ) = (&self.backend, &state.inner, &scratch.inner)
        {
            let need = st.pos().saturating_add(1 + drafts).min(self.max_seq);
            state.ensure_capacity(ctx, need)?;
        }
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { core: st, spec },
                GraphScratchInner::Generic { core, exec, spec: spec_sc },
            ) => {
                let exec = exec.get_mut();
                exec.ensure_splits(ctx, graph, st.capacity())?;
                graph.draft_initial_with_exec(
                    ctx,
                    exec,
                    &core.sampler,
                    spec,
                    spec_sc.get_mut(),
                    st.pos(),
                    self.max_seq,
                    first,
                    drafts,
                    params,
                    step0,
                )
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => exec.draft_initial(ctx, st, batch, first, drafts, params, step0),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            _ => bail!("graph_ir backend/state/scratch mismatch during draft_initial"),
        }
    }

    fn draft_initial_tree(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        #[cfg(target_os = "linux")]
        if let (
            GraphBackend::Glimmer(exec),
            GraphStateInner::Glimmer(st),
            GraphScratchInner::Glimmer(batch),
        ) = (&self.backend, &mut state.inner, &mut scratch.inner)
        {
            return exec
                .draft_initial_tree(ctx, st, batch, first, drafts, params, step0);
        }
        self.draft_initial(ctx, state, scratch, first, drafts, params, step0)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        if let (
            GraphBackend::Generic(graph),
            GraphStateInner::Generic { core: st, .. },
            GraphScratchInner::Generic { .. },
        ) = (&self.backend, &state.inner, &scratch.inner)
            && drafts.len() <= graph.max_copy_drafts()
        {
            let need = st.pos().saturating_add(1 + drafts.len() + 1).min(self.max_seq);
            state.ensure_capacity(ctx, need)?;
        }
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { core: st, spec },
                GraphScratchInner::Generic { core, exec, spec: spec_sc },
            ) => {
                let exec = exec.get_mut();
                exec.ensure_splits(ctx, graph, st.capacity())?;
                graph.verify(
                    ctx,
                    st,
                    self.max_seq,
                    exec,
                    &core.batch_logits,
                    &core.sampler,
                    spec,
                    spec_sc.get_mut(),
                    pending,
                    drafts,
                    params,
                    step0,
                    next_drafts,
                )
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => {
                exec.verify(ctx, st, batch, pending, drafts, params, step0, next_drafts)
            }
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts),
            _ => bail!("graph_ir backend/state/scratch mismatch during verify"),
        }
    }

    fn verify_tree<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<Option<(TreeOutcome, PendingPass<'a>)>> {
        #[cfg(target_os = "linux")]
        if let (
            GraphBackend::Glimmer(exec),
            GraphStateInner::Glimmer(st),
            GraphScratchInner::Glimmer(batch),
        ) = (&self.backend, &mut state.inner, &mut scratch.inner)
        {
            return exec.verify_tree(
                ctx,
                st,
                batch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            );
        }
        let _ = (ctx, state, scratch, pending, drafts, params, step0, next_drafts);
        Ok(None)
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { core: st, spec },
                GraphScratchInner::Generic { core, exec, spec: spec_sc },
            ) => {
                let exec = exec.get_mut();
                exec.ensure_splits(ctx, graph, st.capacity())?;
                graph.finish_speculation_with_exec(
                    ctx,
                    st,
                    self.max_seq,
                    exec,
                    &core.sampler,
                    spec,
                    spec_sc.get_mut(),
                    accepted,
                    propose,
                    draft,
                )
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => exec.finish_speculation(ctx, st, b, accepted, propose, draft),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => exec.finish_speculation(ctx, st, batch, accepted, propose, draft),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => exec.finish_speculation(ctx, st, b, accepted, propose, draft),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.finish_speculation(ctx, st, b, accepted, propose, draft),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.finish_speculation(ctx, st, b, accepted, propose, draft),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => exec.finish_speculation(ctx, st, b, accepted, propose, draft),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => exec.finish_speculation(ctx, st, b, accepted, propose, draft),
            _ => bail!(
                "graph_ir backend/state/scratch mismatch during finish_speculation"
            ),
        }
    }
}

impl GraphModel {
    /// Loaded declarative graph specification.
    pub fn spec(&self) -> &ModelGraphSpec {
        &self.spec
    }

    /// Configured chunk size for prefill scheduling.
    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk
    }

    /// Sets the chunk size used by [`Prefill`] (`1..=max_prefill_chunk`).
    pub fn set_prefill_chunk_size(&mut self, chunk: usize) -> Result<()> {
        let max_chunk = self.backend.max_prefill_chunk();
        ensure!(
            (1..=max_chunk).contains(&chunk),
            "graph_ir prefill chunk {chunk} out of 1..={max_chunk}"
        );
        self.prefill_chunk = chunk;
        Ok(())
    }

    fn prefill_inner(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty graph_ir prefill");
        let vocab = self.vocab_size();
        for &tok in tokens {
            ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
        }
        state.ensure_capacity(ctx, state.pos() + tokens.len())?;
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { core: st, spec: spec_state },
                GraphScratchInner::Generic { core, exec, spec: spec_sc },
            ) => {
                let exec = exec.get_mut();
                let spec_sc = spec_sc.get_mut();
                exec.ensure_splits(ctx, graph, st.capacity())?;
                let chunk_cap = self.prefill_chunk.min(exec.max_m());
                let logits_view = core.logits.view(0, &[1, vocab])?;
                if graph.has_mtp() {
                    if let Some(d) = draw {
                        let mut fed = 0usize;
                        prefill::chunks(tokens, chunk_cap, stop, |chunk, last| {
                            if !last {
                                fed += graph.prefill_mtp(
                                    ctx,
                                    st,
                                    exec,
                                    &logits_view,
                                    spec_state,
                                    spec_sc,
                                    chunk,
                                    &|| false,
                                )?;
                                return Ok(());
                            }
                            let chunk_len = chunk.len();
                            let pos0 = st.pos();
                            let h = graph.spec.dims.hidden_size;
                            spec_state.note_input(pos0, chunk);
                            spec_state.ensure_capacity(
                                ctx,
                                graph,
                                pos0 + chunk_len,
                                pos0,
                            )?;
                            let m = spec_state
                                .mtp_state()
                                .context("missing MTP state")?;
                            spec_sc
                                .mtp_hbuf()
                                .view(0, &[h])?
                                .write_bytes(m.pending_h.contents())?;
                            let tok_v = spec_sc.mtp_tokens_buf().view(0, &[chunk_len])?;
                            tok_v.write_bytes(bytemuck::cast_slice(chunk))?;
                            let df_aux = spec_sc
                                .dflash2_aux_prefill()
                                .map(|t| (t, 0usize, chunk_len));
                            let mut pass = None;
                            let runs =
                                [SessionRun { state: st, pos: pos0, len: chunk_len }];
                            graph.forward_layout_pass_with_mtp(
                                ctx,
                                &mut pass,
                                None,
                                &runs,
                                exec,
                                None,
                                Some(chunk),
                                &logits_view,
                                LogitsMode::Last,
                                None,
                                df_aux,
                                None,
                                Some(spec_sc.mtp_hidden_norm()),
                            )?;
                            if graph.has_dflash2() {
                                let p = open_pass(ctx, &mut pass)?;
                                graph.materialize_dflash2_prefill(
                                    ctx, p, spec_state, spec_sc, pos0, chunk_len,
                                )?;
                            }
                            let ms = spec_state
                                .mtp_state()
                                .context("missing MTP state")?;
                            graph.encode_mtp_prompt(
                                ctx, &mut pass, ms, exec, spec_sc, &tok_v, pos0,
                                chunk_len,
                            )?;
                            let p = open_pass(ctx, &mut pass)?;
                            sample_f32(
                                ctx,
                                p,
                                &core.logits,
                                &core.sampler,
                                d.params,
                                d.step,
                                &core.next_token.view(0, &[1])?,
                            )?;
                            flush_pass(&mut pass)?;
                            if let Some(ms) = spec_state.mtp_state_mut() {
                                let last_bf = spec_sc
                                    .mtp_hidden_norm()
                                    .view((chunk_len - 1) * h, &[h])?;
                                let last_f32: Vec<f32> =
                                    bytemuck::cast_slice::<u8, half::bf16>(
                                        last_bf.contents(),
                                    )
                                    .iter()
                                    .map(|v| v.to_f32())
                                    .collect();
                                ms.pending_h
                                    .write_bytes(bytemuck::cast_slice(&last_f32))?;
                                ms.pos = pos0 + chunk_len;
                            }
                            if let Some(hybrid) = spec_state.hybrid_mut() {
                                hybrid.reset_for_generation();
                            }
                            st.advance(chunk_len);
                            fed += chunk_len;
                            Ok(())
                        })?;
                        return Ok(fed);
                    }
                    let mut fed = 0usize;
                    while fed < tokens.len() {
                        if fed > 0 && stop() {
                            break;
                        }
                        let chunk_len = (tokens.len() - fed).min(chunk_cap);
                        let n = graph.prefill_mtp(
                            ctx,
                            st,
                            exec,
                            &logits_view,
                            spec_state,
                            spec_sc,
                            &tokens[fed..fed + chunk_len],
                            stop,
                        )?;
                        fed += n;
                        if n < chunk_len {
                            break;
                        }
                    }
                    return Ok(fed);
                }
                prefill::chunks(tokens, chunk_cap, stop, |part, last| {
                    let need_logits = last && draw.is_some();
                    let mut pass = None;
                    let mut pending = std::collections::VecDeque::new();
                    if graph.has_dflash2() {
                        let pos0 = st.pos();
                        spec_state.ensure_capacity(
                            ctx,
                            graph,
                            pos0 + part.len(),
                            pos0,
                        )?;
                        let df_aux = spec_sc
                            .dflash2_aux_prefill()
                            .map(|t| (t, 0usize, part.len()));
                        let runs = [SessionRun { state: st, pos: pos0, len: part.len() }];
                        let mode = if need_logits {
                            LogitsMode::Last
                        } else {
                            LogitsMode::None
                        };
                        graph.forward_layout_pass_with_spec(
                            ctx,
                            &mut pass,
                            Some(&mut pending),
                            &runs,
                            exec,
                            None,
                            Some(part),
                            &logits_view,
                            mode,
                            None,
                            df_aux,
                            None,
                        )?;
                        let p = open_pass(ctx, &mut pass)?;
                        graph.materialize_dflash2_prefill(
                            ctx,
                            p,
                            spec_state,
                            spec_sc,
                            pos0,
                            part.len(),
                        )?;
                        st.advance(part.len());
                    } else {
                        graph.forward_chunk_pass(
                            ctx,
                            st,
                            exec,
                            &logits_view,
                            part,
                            need_logits,
                            &mut pass,
                            Some(&mut pending),
                        )?;
                    }
                    if last && let Some(d) = draw {
                        let p = open_pass(ctx, &mut pass)?;
                        sample_f32(
                            ctx,
                            p,
                            &core.logits,
                            &core.sampler,
                            d.params,
                            d.step,
                            &core.next_token.view(0, &[1])?,
                        )?;
                    }
                    flush_pass(&mut pass)?;
                    for p in pending {
                        p.wait()?;
                    }
                    Ok(())
                })
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, b, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        d.params,
                        d.step,
                        &b.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, batch.scratch_mut(), part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &batch.core.logits,
                        &batch.core.sampler,
                        d.params,
                        d.step,
                        &batch.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, b, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        d.params,
                        d.step,
                        &b.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, b, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        d.params,
                        d.step,
                        &b.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, b, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        d.params,
                        d.step,
                        &b.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, b, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        d.params,
                        d.step,
                        &b.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, b, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        d.params,
                        d.step,
                        &b.core.next_token.view(0, &[1])?,
                    )?;
                    p.commit_wait()?;
                }
                Ok(())
            }),
            _ => bail!("graph_ir backend/state/scratch mismatch during prefill"),
        }
    }
}

impl Prefill for GraphModel {
    #[cfg(target_os = "linux")]
    fn ane_window(&self) -> Option<(usize, usize, &str)> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.ane_window(),
            GraphBackend::Mistral5(exec) => exec.ane_window(),
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn set_ane_min_rows(&mut self, rows: usize) {
        match &mut self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.set_ane_min_rows(rows),
            GraphBackend::Mistral5(exec) => exec.set_ane_min_rows(rows),
            _ => {}
        }
    }

    #[cfg(target_os = "linux")]
    fn finish_ane_calibration(&mut self, rows: usize) {
        match &mut self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.finish_ane_calibration(rows),
            GraphBackend::Mistral5(exec) => exec.finish_ane_calibration(rows),
            _ => {}
        }
    }

    fn vision_tower(&self) -> Option<crate::engine::VisionTower> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.vision_tower(),
            GraphBackend::Glimmer(exec) => exec.vision_tower(),
            GraphBackend::Qwen4Exp(exec) => exec.vision_tower(),
            GraphBackend::Inkling2(exec) => exec.vision_tower(),
            _ => None,
        }
    }

    fn audio_tower(&self) -> Option<crate::engine::VisionTower> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.audio_tower(),
            _ => None,
        }
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_inner(ctx, state, scratch, tokens, draw, &|| false).map(|_| ())
    }

    fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&crate::engine::media::VisionInput<'_>>,
    ) -> Result<()> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(sc),
            ) => exec.prefill_with_vision(ctx, st, sc, tokens, draw, vision),
            _ => {
                ensure!(vision.is_none(), "this model has no vision path");
                self.prefill(ctx, state, scratch, tokens, draw)
            }
        }
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(sc),
            ) => exec.prefill_until_vision(ctx, st, sc, tokens, vision, stop),
            _ => {
                ensure!(vision.is_none(), "this model has no vision path");
                self.prefill_inner(ctx, state, scratch, tokens, None, stop)
            }
        }
    }

    fn encode_image(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(sc)) => {
                exec.encode_image_raw(ctx, sc, pixels, grid_h, grid_w)
            }
            _ => bail!("this model has no vision tower loaded"),
        }
    }

    fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        media: &[crate::engine::media::PreparedMedia],
        reused: usize,
    ) -> Result<Vec<(crate::engine::media::MediaSpan, Vec<f32>)>> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(sc)) => {
                exec.encode_media(ctx, sc, media, reused)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(sc)) => {
                exec.encode_media(ctx, sc, media, reused)
            }
            _ => bail!("this model has no multimodal towers loaded"),
        }
    }

    fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        media: &[(crate::engine::media::MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(sc),
            ) => exec.prefill_until_media(ctx, st, sc, tokens, media, stop),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(sc),
            ) => exec.prefill_until_media(ctx, st, sc, tokens, media, stop),
            _ => bail!("this model has no multimodal prefill"),
        }
    }
}

impl rows::BatchScratch for GraphScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(self.core())
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(self.core(), slot)
    }
}

impl rows::DeviceGraph for GraphModel {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &GraphScratch,
        layout: rows::Layout<'_, GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        match (&self.backend, &sc.inner) {
            (
                GraphBackend::Generic(graph),
                GraphScratchInner::Generic { core, exec, spec },
            ) => {
                let mut runs = Vec::new();
                let mut max_cap = 1usize;
                for r in layout.runs() {
                    let GraphStateInner::Generic { core: st, .. } = &r.state.inner
                    else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    max_cap = max_cap.max(st.capacity());
                    runs.push(SessionRun { state: st, pos: st.pos(), len: r.len });
                }
                exec.borrow_mut().ensure_splits(ctx, graph, max_cap)?;
                let spec_sc = spec.borrow();
                let df_aux =
                    spec_sc.dflash2_aux_prefill().map(|t| (t, 0usize, layout.len()));
                let mut pass = Some(ctx.begin_concurrent()?);
                let mtp_hidden_out =
                    graph.has_mtp().then_some(spec_sc.mtp_hidden_norm());
                graph.forward_layout_pass_with_mtp(
                    ctx,
                    &mut pass,
                    None,
                    &runs,
                    &exec.borrow(),
                    Some(ids),
                    None,
                    &core.batch_logits,
                    LogitsMode::All,
                    None,
                    df_aux,
                    None,
                    mtp_hidden_out,
                )?;
                if graph.has_dflash2() {
                    let p = pass
                        .as_ref()
                        .context("GPU batch pass unexpectedly flushed")?;
                    graph.materialize_dflash2_rows(
                        ctx,
                        p,
                        &spec_sc,
                        true,
                        layout.len(),
                        |i| {
                            let (st, within) = layout.state_and_offset_at(i);
                            let GraphStateInner::Generic {
                                core: st_core,
                                spec: st_spec,
                            } = &st.inner
                            else {
                                bail!("graph_ir encode_batch state backend mismatch");
                            };
                            Ok((
                                st_spec
                                    .dflash2_state()
                                    .context("missing DFlash2 state")?,
                                st_core.pos() + within,
                                0,
                            ))
                        },
                    )?;
                }
                if graph.has_mtp() {
                    let mut mtp_states = Vec::with_capacity(runs.len());
                    for r in layout.runs() {
                        let GraphStateInner::Generic { spec: st_spec, .. } =
                            &r.state.inner
                        else {
                            bail!("graph_ir encode_batch state backend mismatch");
                        };
                        mtp_states.push(st_spec.mtp_state());
                    }
                    graph.encode_mtp_sessions(
                        ctx,
                        &mut pass,
                        &runs,
                        &mtp_states,
                        &exec.borrow(),
                        &spec_sc,
                        ids,
                    )?;
                }
                pass.context("GPU batch pass unexpectedly flushed")
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                let sessions = matches!(
                    layout,
                    rows::Layout::Sessions(_) | rows::Layout::Blocks(_)
                );
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Gemma4(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push((st, r.offset, r.len));
                }
                exec.encode_batch_runs(ctx, b, runs, layout.len(), sessions, ids)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let is_blocks = matches!(layout, rows::Layout::Blocks(_));
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Glimmer(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push(rows::Run { state: st, offset: r.offset, len: r.len });
                }
                exec.encode_batch_runs(ctx, batch, runs, layout.len(), is_blocks, ids)
            }
            (GraphBackend::Glm53(exec), GraphScratchInner::Glm53(b)) => {
                let sessions = matches!(layout, rows::Layout::Sessions(_));
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Glm53(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push((st, r.offset, r.len));
                }
                exec.encode_batch_runs(ctx, b, runs, layout.len(), sessions, ids)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                let defer = matches!(layout, rows::Layout::Blocks(_));
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Ds4(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push((st, r.offset, r.len));
                }
                exec.encode_batch_runs(ctx, b, runs, layout.len(), defer, ids)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Qwen4Exp(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push((st, r.offset, r.len));
                }
                exec.encode_batch_runs(ctx, b, runs, layout.len(), ids)
            }
            (GraphBackend::Inkling2(exec), GraphScratchInner::Inkling2(b)) => {
                let sessions = matches!(layout, rows::Layout::Sessions(_));
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Inkling2(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push((st, r.offset, r.len));
                }
                exec.encode_batch_runs(ctx, b, runs, layout.len(), sessions, ids)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                let sessions = matches!(layout, rows::Layout::Sessions(_));
                let blocks = matches!(layout, rows::Layout::Blocks(_));
                let mut runs = Vec::new();
                for r in layout.runs() {
                    let GraphStateInner::Mistral5(st) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    runs.push((st, r.offset, r.len));
                }
                exec.encode_batch_runs(
                    ctx,
                    b,
                    runs,
                    layout.len(),
                    sessions,
                    blocks,
                    ids,
                )
            }
            _ => bail!("graph_ir backend/scratch mismatch during encode_batch"),
        }
    }

    fn note_input(state: &mut Self::State, pos: usize, token: u32) {
        if let GraphStateInner::Generic { spec, .. } = &mut state.inner {
            spec.note_input(pos, &[token]);
        }
    }
}

impl Scheduling for GraphModel {
    fn supports_parking(&self) -> bool {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => !exec.uses_adaptive_decode(),
            _ => false,
        }
    }

    fn encode_parked_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &GraphState,
        scratch: &GraphScratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        match (&self.backend, &state.inner, &scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => {
                let value = b.scratch.sync.arm()?;
                let encode = || -> Result<EncodedPass<'a>> {
                    let tok_in = b.core.next_token.view(slot_in, &[1])?;
                    let tok_out = b.core.next_token.view(slot_out, &[1])?;
                    let p = exec.encode_decode_pass_parked(
                        ctx,
                        st,
                        &b.scratch,
                        &tok_in,
                        &b.core.logits,
                        Some(value),
                    )?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.core.logits,
                        &b.core.sampler,
                        draw.params,
                        draw.step,
                        &tok_out,
                    )?;
                    b.scratch.sync.signal_done(&p)?;
                    p.end()
                };
                match encode() {
                    Ok(pass) => Ok(pass),
                    Err(e) => {
                        b.scratch.sync.release()?;
                        Err(e)
                    }
                }
            }
            _ => bail!("this model does not support parked decode steps"),
        }
    }

    fn release_parked(&self, scratch: &GraphScratch) -> Result<()> {
        match &scratch.inner {
            GraphScratchInner::Qwen4Exp(b) => {
                let r1 = b.scratch.sync.release();
                let r2 = b.sync.release();
                r1.and(r2)
            }
            _ => Ok(()),
        }
    }

    // Fully GPU-resident graphs pipeline decode through `encode_decode_step`;
    // graphs needing host fallbacks stay on `run_adaptive_decode_step`.
    fn uses_adaptive_decode(&self) -> bool {
        !self.gpu_decode
    }

    fn max_batch_rows(&self) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        match &self.backend {
            GraphBackend::Generic(graph) => {
                graph.max_batch_rows().min(self.verify_batch_rows)
            }
            GraphBackend::Gemma4(exec) => exec.max_batch_rows(),
            GraphBackend::Glimmer(exec) => exec.max_batch_rows(),
            GraphBackend::Glm53(exec) => exec.max_batch_rows(),
            GraphBackend::Ds4(exec) => exec.max_batch_rows(),
            GraphBackend::Qwen4Exp(exec) => exec.max_batch_rows(),
            GraphBackend::Inkling2(exec) => exec.max_batch_rows(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.max_batch_rows(),
        }
    }

    fn supports_speculation_turns(&self) -> bool {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.has_drafter(),
            GraphBackend::Glimmer(exec) => exec.supports_speculation_turns(),
            _ => false,
        }
    }

    fn max_verify_batch_rows(&self, sc: &GraphScratch) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        match (&self.backend, &sc.inner) {
            (
                GraphBackend::Generic(graph),
                GraphScratchInner::Generic { core, spec, .. },
            ) => {
                if graph.memory_limit().is_some() || graph.max_copy_drafts() == 0 {
                    0
                } else {
                    core.batch_draws
                        .numel()
                        .min(spec.borrow().verify_rows)
                        .min(self.verify_batch_rows)
                }
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.max_verify_batch_rows(b)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(b)) => {
                exec.max_verify_batch_rows(b)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                exec.max_verify_batch_rows(&b.scratch)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                exec.max_verify_batch_rows(&b.scratch)
            }
            _ => 0,
        }
    }

    fn verify_rows_at(&self, sc: &GraphScratch, end: usize) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        match (&self.backend, &sc.inner) {
            (
                GraphBackend::Generic(graph),
                GraphScratchInner::Generic { core, spec, .. },
            ) => {
                if graph.memory_limit().is_some() || graph.max_copy_drafts() == 0 {
                    0
                } else {
                    core.batch_draws
                        .numel()
                        .min(spec.borrow().verify_rows)
                        .min(self.verify_batch_rows)
                }
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.verify_rows_at(b, end)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(b)) => {
                exec.verify_rows_at(b, end)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                exec.verify_rows_at(&b.scratch, end)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                exec.verify_rows_at(&b.scratch, end)
            }
            _ => 0,
        }
    }

    fn max_verify_block_drafts(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.max_verify_block_drafts(),
            GraphBackend::Gemma4(exec) => exec.max_verify_block_drafts(),
            GraphBackend::Glimmer(exec) => exec.max_verify_block_drafts(),
            GraphBackend::Ds4(exec) => exec.max_verify_block_drafts(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.max_verify_block_drafts(),
            _ => usize::MAX,
        }
    }

    fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut GraphScratch,
        blocks: &mut [VerifyBlock<'_, GraphState>],
    ) -> Result<Vec<u32>> {
        match (&self.backend, &mut sc.inner) {
            (
                GraphBackend::Generic(graph),
                GraphScratchInner::Generic { core, exec, spec },
            ) => {
                let slots = self
                    .max_batch_rows()
                    .min(crate::engine::scheduling::DEFAULT_MAX_BATCH);
                let n: usize = blocks.iter().map(|b| 1 + b.drafts.len()).sum();
                let max_rows = if self.gpu_batch
                    && graph.memory_limit().is_none()
                    && graph.max_copy_drafts() > 0
                {
                    core.batch_draws
                        .numel()
                        .min(spec.borrow().verify_rows)
                        .min(self.verify_batch_rows)
                } else {
                    0
                };
                ensure!(
                    (2..=slots).contains(&blocks.len()) && n <= max_rows,
                    "cannot verify {} requests in {n} rows",
                    blocks.len()
                );
                let vocab = self.vocab_size();
                let mut last_slot = 0usize;
                let mut depth = 0usize;
                let mut max_cap = 1usize;
                let mut ids = Vec::with_capacity(n);
                for (i, b) in blocks.iter().enumerate() {
                    let row = &b.row;
                    ensure!(
                        row.slot < slots
                            && blocks[..i].iter().all(|a| a.row.slot != row.slot),
                        "invalid or duplicate verification slot {}",
                        row.slot
                    );
                    let GraphStateInner::Generic { core: st, spec: st_spec } =
                        &row.state.inner
                    else {
                        bail!("graph_ir verify_batch state backend mismatch");
                    };
                    ensure!(!st_spec.is_pending(), "a verify pass is already pending");
                    let pos = st.pos();
                    let capacity = st.capacity();
                    ensure!(
                        pos > 0
                            && capacity.saturating_sub(pos) > b.drafts.len()
                            && b.drafts.len() <= graph.max_copy_drafts()
                            && b.drafts.len() <= graph.max_verify_block_drafts(),
                        "verification block {i} exceeds available rows"
                    );
                    last_slot = last_slot.max(row.slot);
                    depth = depth.max(b.drafts.len());
                    max_cap = max_cap.max(capacity);
                    ids.push(row.token);
                    ids.extend_from_slice(b.drafts);
                }
                ensure!(
                    ids.iter().all(|&id| (id as usize) < vocab),
                    "invalid verification token"
                );
                core.resize_session_slots(ctx, last_slot + 1)?;
                let kv_count = graph.kv_shapes.len();
                for b in blocks.iter_mut() {
                    if let GraphStateInner::Generic { core: st, spec: st_spec } =
                        &mut b.row.state.inner
                    {
                        st_spec.clear_last_drafts();
                        if !b.drafts.is_empty() {
                            for g in 0..graph.gdn_shapes.len() {
                                st.ensure_gdn_rollback_alt(ctx, kv_count + g)?;
                            }
                        }
                    }
                }
                exec.get_mut().ensure_splits(ctx, graph, max_cap)?;
                let tokens_view = core.batch_tokens.view(0, &[n])?;
                tokens_view.write_bytes(bytemuck::cast_slice(&ids))?;
                let runs: Vec<SessionRun<'_>> = blocks
                    .iter()
                    .map(|b| match &b.row.state.inner {
                        GraphStateInner::Generic { core: st, .. } => Ok(SessionRun {
                            state: st,
                            pos: st.pos(),
                            len: 1 + b.drafts.len(),
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                spec.get_mut().clear_copy_drafts();
                let pass = graph.verify_batch_runs(
                    ctx,
                    &runs,
                    exec.get_mut(),
                    spec.get_mut(),
                    &tokens_view,
                    &core.batch_logits,
                )?;
                drop(runs);
                if graph.has_dflash2() {
                    graph.materialize_dflash2_rows(
                        ctx,
                        &pass,
                        spec.get_mut(),
                        false,
                        n,
                        |i| {
                            let mut cur = i;
                            for b in blocks.iter() {
                                let len = 1 + b.drafts.len();
                                if cur < len {
                                    let GraphStateInner::Generic {
                                        core: st_core,
                                        spec: st_spec,
                                    } = &b.row.state.inner
                                    else {
                                        bail!(
                                            "graph_ir verify_batch state backend mismatch"
                                        );
                                    };
                                    return Ok((
                                        st_spec
                                            .dflash2_state()
                                            .context("missing DFlash2 state")?,
                                        st_core.pos() + cur,
                                        0,
                                    ));
                                }
                                cur -= len;
                            }
                            bail!("verify_batch row index {i} out of range")
                        },
                    )?;
                }
                #[cfg(target_os = "linux")]
                let greedy_done = {
                    let mut first: Option<&SamplerScratch> = None;
                    let mut ok = true;
                    for b in blocks.iter() {
                        if crate::kernels::sample::samples(b.row.draw.params) {
                            ok = false;
                            break;
                        }
                        let Some(s) = core.session_samplers.get(b.row.slot) else {
                            ok = false;
                            break;
                        };
                        if first.get_or_insert(s).vocab() != s.vocab() {
                            ok = false;
                            break;
                        }
                    }
                    if ok && let Some(s) = first {
                        s.try_argmax_rows(
                            ctx,
                            &pass,
                            &core.batch_logits,
                            &core.batch_draws,
                            n,
                        )?
                    } else {
                        false
                    }
                };
                #[cfg(not(target_os = "linux"))]
                let greedy_done = false;
                if !greedy_done {
                    for local in 0..=depth {
                        let mut offset = 0usize;
                        for b in blocks.iter() {
                            let row = &b.row;
                            if local <= b.drafts.len() {
                                let sampler = core
                                    .session_samplers
                                    .get(row.slot)
                                    .ok_or_else(|| {
                                        anyhow::anyhow!(
                                            "missing batch sampler {}",
                                            row.slot
                                        )
                                    })?;
                                let vocab = sampler.vocab();
                                let idx = offset + local;
                                sample_f32(
                                    ctx,
                                    &pass,
                                    &core.batch_logits.view(idx * vocab, &[vocab])?,
                                    sampler,
                                    row.draw.params,
                                    row.draw.step + local,
                                    &core.batch_draws.view(idx, &[1])?,
                                )?;
                            }
                            offset += 1 + b.drafts.len();
                        }
                        if local < depth {
                            pass.memory_barrier()?;
                        }
                    }
                }
                pass.commit_wait()?;
                core.batch_draws.view(0, &[n])?.to_u32()
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                let mut inner: Vec<VerifyBlock<'_, Gemma4GraphState>> = blocks
                    .iter_mut()
                    .map(|blk| match &mut blk.row.state.inner {
                        GraphStateInner::Gemma4(st) => Ok(VerifyBlock {
                            row: BatchRow {
                                state: st,
                                token: blk.row.token,
                                draw: blk.row.draw,
                                slot: blk.row.slot,
                            },
                            drafts: blk.drafts,
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch(ctx, b, &mut inner)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let mut inner: Vec<VerifyBlock<'_, GlimmerGraphState>> = blocks
                    .iter_mut()
                    .map(|blk| match &mut blk.row.state.inner {
                        GraphStateInner::Glimmer(st) => Ok(VerifyBlock {
                            row: BatchRow {
                                state: st,
                                token: blk.row.token,
                                draw: blk.row.draw,
                                slot: blk.row.slot,
                            },
                            drafts: blk.drafts,
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch(ctx, batch, &mut inner)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                let runs: Vec<(&Ds4GraphState, usize, u32, &[u32], Draw<'_>)> = blocks
                    .iter()
                    .map(|blk| match &blk.row.state.inner {
                        GraphStateInner::Ds4(st) => Ok((
                            st,
                            blk.row.slot,
                            blk.row.token,
                            blk.drafts,
                            blk.row.draw,
                        )),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch_runs(ctx, b, &runs)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                let runs: Vec<(&Mistral5GraphState, usize, u32, &[u32], Draw<'_>)> =
                    blocks
                        .iter()
                        .map(|blk| match &blk.row.state.inner {
                            GraphStateInner::Mistral5(st) => Ok((
                                st,
                                blk.row.slot,
                                blk.row.token,
                                blk.drafts,
                                blk.row.draw,
                            )),
                            _ => bail!("graph_ir verify_batch state backend mismatch"),
                        })
                        .collect::<Result<_>>()?;
                exec.verify_batch_runs(ctx, b, runs)
            }
            _ => bail!("this graph_ir model cannot verify multiple requests"),
        }
    }

    fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        sc: &mut GraphScratch,
        block: &mut VerifyBlock<'_, GraphState>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        match (&self.backend, &block.row.state.inner, &sc.inner) {
            (
                GraphBackend::Generic(_),
                GraphStateInner::Generic { .. },
                GraphScratchInner::Generic { .. },
            ) => {
                rows::finish_block(sc, block, draws, kept)?;
                let (
                    GraphBackend::Generic(graph),
                    GraphStateInner::Generic { core: st, spec: st_spec },
                    GraphScratchInner::Generic { spec, .. },
                ) = (&self.backend, &mut block.row.state.inner, &sc.inner)
                else {
                    unreachable!()
                };
                spec.borrow_mut().clear_copy_drafts();
                graph.finish_verify_block_with_mtp(
                    ctx,
                    st,
                    st_spec,
                    &spec.borrow(),
                    offset,
                    draws.len(),
                    kept,
                    block.row.token,
                    &block.drafts[..kept.saturating_sub(1)],
                )
            }
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(_),
                GraphStateInner::Mistral5(_),
                GraphScratchInner::Mistral5(_),
            ) => {
                rows::finish_block(sc, block, draws, kept)?;
                let (
                    GraphBackend::Mistral5(exec),
                    GraphStateInner::Mistral5(st),
                    GraphScratchInner::Mistral5(b),
                ) = (&self.backend, &mut block.row.state.inner, &sc.inner)
                else {
                    unreachable!()
                };
                exec.finish_verify_block(ctx, b, st, offset, draws, kept)
            }
            (GraphBackend::Gemma4(_), _, _) => {
                let pos0 = block.row.state.pos();
                rows::finish_block(sc, block, draws, kept)?;
                let GraphScratchInner::Gemma4(b) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Gemma4(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                st.keep_verified(&mut b.scratch, pos0, offset, draws.len(), kept)
            }
            (GraphBackend::Glimmer(exec), _, _) => {
                let GraphScratchInner::Glimmer(batch) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Glimmer(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                let mut inner = VerifyBlock {
                    row: BatchRow {
                        state: st,
                        token: block.row.token,
                        draw: block.row.draw,
                        slot: block.row.slot,
                    },
                    drafts: block.drafts,
                };
                exec.finish_verify_block(ctx, batch, &mut inner, offset, draws, kept)
            }
            (GraphBackend::Ds4(exec), _, _) => {
                let GraphScratchInner::Ds4(b) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Ds4(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                exec.finish_verify_block(
                    ctx,
                    b,
                    st,
                    block.row.slot,
                    block.row.draw.params,
                    block.drafts.len(),
                    offset,
                    draws,
                    kept,
                )
            }
            _ => bail!("this graph_ir model cannot finish a packed verification"),
        }
    }

    fn draft_initial_batch(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        requests: &mut [DraftRequest<'_, GraphState>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if let (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) =
            (&self.backend, &mut scratch.inner)
        {
            let mut inner: Vec<DraftRequest<'_, GlimmerGraphState>> = requests
                .iter_mut()
                .map(|r| match &mut r.state.inner {
                    GraphStateInner::Glimmer(st) => Ok(DraftRequest {
                        state: st,
                        slot: r.slot,
                        first: r.first,
                        drafts: r.drafts,
                        params: r.params,
                        step0: r.step0,
                    }),
                    _ => bail!("graph_ir draft_initial_batch state backend mismatch"),
                })
                .collect::<Result<_>>()?;
            return exec.draft_initial_batch(ctx, batch, &mut inner);
        }
        Ok(None)
    }

    fn supports_rows_parking(&self) -> bool {
        if self.max_batch_rows() == 0 {
            return false;
        }
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.supports_rows_parking(),
            _ => true,
        }
    }

    fn commit_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &mut GraphScratch,
        rows: &mut [BatchRow<'_, GraphState>],
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => rows::submit(
                self,
                rows,
                timed,
                |r, st| match &st.inner {
                    GraphStateInner::Qwen4Exp(qs) => {
                        ensure!(
                            qs.pos < qs.capacity,
                            "row {r}: decode step past state capacity {}",
                            qs.capacity
                        );
                        Ok(())
                    }
                    _ => bail!("graph_ir commit_rows state backend mismatch"),
                },
                |rows, ids, last_slot| {
                    let GraphScratchInner::Qwen4Exp(b) = &mut scratch.inner else {
                        bail!("graph_ir backend/scratch mismatch during commit_rows");
                    };
                    if b.sampler_at(last_slot).is_none()
                        && last_slot < self.max_batch_rows()
                    {
                        b.core.resize_session_slots(ctx, last_slot + 1)?;
                    }
                    b.buffers()
                        .tokens
                        .view(0, &[rows.len()])?
                        .write_bytes(bytemuck::cast_slice(ids))?;
                    let mut staged: Vec<(&mut Qwen4ExpGraphState, u32)> = rows
                        .iter_mut()
                        .map(|r| match &mut r.state.inner {
                            GraphStateInner::Qwen4Exp(qs) => Ok((qs, r.token)),
                            _ => bail!("graph_ir commit_rows state backend mismatch"),
                        })
                        .collect::<Result<_>>()?;
                    exec.stage_batch_runs(b, &mut staged)?;
                    Ok(&*scratch)
                },
                |sc, rows| {
                    let GraphScratchInner::Qwen4Exp(b) = &sc.inner else {
                        bail!("graph_ir backend/scratch mismatch during commit_rows");
                    };
                    let mut runs = Vec::with_capacity(rows.len());
                    for (i, r) in rows.iter().enumerate() {
                        let GraphStateInner::Qwen4Exp(qs) = &r.state.inner else {
                            bail!("graph_ir commit_rows state backend mismatch");
                        };
                        runs.push((qs, i, 1));
                    }
                    let io = b.buffers();
                    let ids_view = io.tokens.view(0, &[rows.len()])?;
                    let pass =
                        exec.encode_batch_runs(ctx, b, runs, rows.len(), &ids_view)?;
                    rows::sample(ctx, &pass, rows, io.logits, io.draws, |slot| {
                        b.sampler_at(slot)
                    })?;
                    Ok(pass)
                },
            ),
            _ => rows::commit(self, ctx, scratch, rows, timed),
        }
    }

    fn park_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &GraphScratch,
        rows: &mut [BatchRow<'_, GraphState>],
        after: &RowsInFlight<'a>,
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        if let GraphBackend::Qwen4Exp(exec) = &self.backend {
            let GraphScratchInner::Qwen4Exp(b) = &scratch.inner else {
                bail!("graph_ir backend/scratch mismatch during park_rows");
            };
            let sync = exec.config().ple.is_some().then_some(&b.sync);
            return crate::engine::batch::park(
                rows,
                after,
                sync,
                timed,
                |rows, input, output| {
                    crate::engine::batch::validate(
                        rows,
                        self.max_batch_rows(),
                        |_, st| match &st.inner {
                            GraphStateInner::Qwen4Exp(_) => Ok(()),
                            _ => bail!("graph_ir park_rows state backend mismatch"),
                        },
                    )?;
                    Ok((input, output))
                },
                |(input, output), rows, value| {
                    let mut runs = Vec::with_capacity(rows.len());
                    for (i, r) in rows.iter().enumerate() {
                        let GraphStateInner::Qwen4Exp(qs) = &r.state.inner else {
                            bail!("graph_ir park_rows state backend mismatch");
                        };
                        runs.push((qs, i, 1));
                    }
                    let io = b.buffers();
                    let ids_buf = if input == 0 { io.draws } else { io.tokens };
                    let draws_buf = if output == 0 { io.draws } else { io.tokens };
                    let ids_view = ids_buf.view(0, &[rows.len()])?;
                    let pass = exec.encode_batch_runs_parked(
                        ctx,
                        b,
                        runs,
                        rows.len(),
                        &ids_view,
                        value,
                    )?;
                    rows::sample(ctx, &pass, rows, io.logits, draws_buf, |slot| {
                        b.sampler_at(slot)
                    })?;
                    Ok(pass)
                },
            );
        }
        rows::park(self, ctx, scratch, rows, after, timed)
    }

    fn release_rows(
        &self,
        scratch: &GraphScratch,
        step: &mut RowsInFlight<'_>,
        rows: &mut [BatchRow<'_, GraphState>],
    ) -> Result<()> {
        if let GraphBackend::Qwen4Exp(exec) = &self.backend {
            let GraphScratchInner::Qwen4Exp(b) = &scratch.inner else {
                bail!("graph_ir backend/scratch mismatch during release_rows");
            };
            let sync = exec.config().ple.is_some().then_some(&b.sync);
            return step.release(sync, rows, |rows| {
                let mut staged: Vec<(&mut Qwen4ExpGraphState, u32)> = rows
                    .iter_mut()
                    .map(|r| match &mut r.state.inner {
                        GraphStateInner::Qwen4Exp(qs) => Ok((qs, r.token)),
                        _ => bail!("graph_ir release_rows state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.stage_batch_runs(b, &mut staged)
            });
        }
        rows::release::<Self>(step, rows)
    }

    fn finish_rows(
        &self,
        scratch: &GraphScratch,
        step: RowsInFlight<'_>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        rows::finish(scratch, step)
    }

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if !self.gpu_batch {
            return None;
        }
        match &self.backend {
            GraphBackend::Generic(graph) => {
                graph.rotation_reserve(max_seq, checkpoints)
            }
            GraphBackend::Gemma4(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
            GraphBackend::Glimmer(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
            GraphBackend::Glm53(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
            GraphBackend::Ds4(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
            GraphBackend::Qwen4Exp(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
            GraphBackend::Inkling2(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
            }
        }
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        slots: usize,
    ) -> Result<()> {
        match &mut scratch.inner {
            GraphScratchInner::Gemma4(b) => b.resize_session_slots(ctx, slots),
            GraphScratchInner::Glimmer(b) => b.resize_session_slots(ctx, slots),
            _ => scratch.core_mut().resize_session_slots(ctx, slots),
        }
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        match &mut scratch.inner {
            GraphScratchInner::Gemma4(b) => b.move_sampler_counts(ctx, from, to),
            GraphScratchInner::Glimmer(b) => b.move_sampler_counts(ctx, from, to),
            _ => scratch.core_mut().move_sampler_counts(ctx, from, to),
        }
    }

    fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &GraphScratch,
        _slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let vocab = self.vocab_size();
        ensure!((token as usize) < vocab, "token id {token} out of vocab {vocab}");
        ensure!(slot_out < 2, "invalid draw slot {slot_out}");
        match (&self.backend, &scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphScratchInner::Generic { core, exec, .. },
            ) => {
                let next = state.pos() + 1;
                state.ensure_capacity(ctx, next)?;
                let GraphStateInner::Generic { core: st, spec } = &mut state.inner
                else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                spec.note_input(st.pos(), &[token]);
                exec.borrow_mut().ensure_splits(ctx, graph, st.capacity())?;
                let exec_ref = exec.borrow();
                let logits_view = core.logits.view(0, &[1, vocab])?;
                let mut pass = None;
                graph.forward_chunk_pass(
                    ctx,
                    st,
                    &exec_ref,
                    &logits_view,
                    &[token],
                    true,
                    &mut pass,
                    None,
                )?;
                let p = match pass {
                    Some(p) => p,
                    None => ctx.begin_concurrent()?,
                };
                sample_f32(
                    ctx,
                    &p,
                    &core.logits,
                    &core.sampler,
                    draw.params,
                    draw.step,
                    &core.next_token.view(slot_out, &[1])?,
                )?;
                Ok(Some(p.commit()?))
            }
            (GraphBackend::Gemma4(_), _) => {
                bail!("gemma4 graph_ir uses pipelined GPU decode (encode_decode_step)")
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let GraphStateInner::Glimmer(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                exec.decode_step(ctx, st, batch.scratch(), token)?;
                let p = ctx.begin_concurrent()?;
                sample_f32(
                    ctx,
                    &p,
                    batch.scratch().logits(),
                    batch.sampler(),
                    draw.params,
                    draw.step,
                    &batch.scratch().next_token().view(slot_out, &[1])?,
                )?;
                Ok(Some(p.commit()?))
            }
            (GraphBackend::Glm53(_), _) => {
                bail!("glm53 graph_ir uses pipelined GPU decode (encode_decode_step)")
            }
            (GraphBackend::Ds4(_), _) => {
                bail!(
                    "deepseek4 graph_ir uses pipelined GPU decode (encode_decode_step)"
                )
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let GraphStateInner::Qwen4Exp(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                exec.run_adaptive_decode_step(
                    ctx, st, b, _slot_in, slot_out, token, draw,
                )
            }
            (GraphBackend::Inkling2(_), _) => {
                bail!(
                    "inkling2 graph_ir uses pipelined GPU decode (encode_decode_step)"
                )
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                let GraphStateInner::Mistral5(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                let input = b.core.batch_tokens.view(0, &[1])?;
                input.write_bytes(bytemuck::cast_slice(&[token]))?;
                st.ensure_capacity(ctx, st.pos + 1)?;
                let p =
                    exec.encode_decode_pass(ctx, st, b, &input, &b.core.logits)?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &b.core.next_token.view(slot_out, &[1])?,
                )?;
                let pending = p.commit()?;
                st.advance(1);
                Ok(Some(pending))
            }
            _ => bail!("graph_ir backend/state/scratch mismatch during decode step"),
        }
    }
}

impl GraphModel {
    /// Loads a GGUF checkpoint directly with an explicit [`ModelGraphSpec`],
    /// taking the machine-wide instance lock before mapping weights.
    pub fn load_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
    ) -> Result<Self> {
        crate::instance::acquire()?;
        Self::from_gguf_with_spec(ctx, gguf_path, spec, &LoadOptions::default())
    }

    /// Loads a GGUF checkpoint using the built-in preset for its
    /// `general.architecture` (`qwen35`, `qwen35moe`, `gemma4`,
    /// `muse-glimmer`, `glm5-next`, `deepseek4`, `qwen4exp`,
    /// `inkling2_loop`, or `inkling2`), taking the machine-wide instance lock.
    pub fn load_gguf_preset(ctx: &MetalContext, gguf_path: &Path) -> Result<Self> {
        crate::instance::acquire()?;
        Self::load_gguf_preset_unlocked(ctx, gguf_path, &LoadOptions::default())
    }

    /// Builds the built-in [`ModelGraphSpec`] preset for a supported GGUF
    /// architecture, or `Ok(None)` when the architecture has no preset.
    pub fn gguf_preset_spec(g: &Gguf) -> Result<Option<ModelGraphSpec>> {
        let Some(arch) =
            g.metadata.get("general.architecture").and_then(|v| v.as_str())
        else {
            return Ok(None);
        };
        let spec = match arch {
            crate::qwen36::config::ARCH | crate::qwen36::config::ARCH_DENSE => {
                let cfg = crate::qwen36::config::Config::from_gguf(g)?;
                presets::qwen36_spec_from_gguf(g, &cfg)
            }
            crate::gemma4::config::ARCH => {
                let cfg = crate::gemma4::config::Config::from_gguf(g)?;
                presets::gemma4_spec_from_gguf(g, &cfg)
            }
            crate::glimmer::ARCH => presets::glimmer_spec(),
            crate::glm53::config::ARCH => {
                let cfg = crate::glm53::config::Config::from_gguf(g)?;
                let mut spec = presets::glm53_spec_from_config(&cfg);
                if let Ok(stops) = crate::glm53::tokenizer::stop_ids(g)
                    && !stops.is_empty()
                {
                    spec.dims.eos_token_ids = stops;
                }
                spec
            }
            crate::deepseek4::config::ARCH => {
                let cfg = crate::deepseek4::config::Config::from_gguf(g)?;
                presets::deepseek4_spec_from_config(&cfg)
            }
            crate::qwen4exp::gguf::ARCH => {
                let cfg = crate::qwen4exp::gguf::config_from_gguf(g)?;
                presets::qwen4exp_spec_from_config(&cfg)
            }
            crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN => {
                let cfg = crate::inkling2::config::Config::from_gguf(g)?;
                presets::inkling2_spec_from_config(&cfg)
            }
            _ => return Ok(None),
        };
        Ok(Some(spec))
    }

    fn from_graph(ctx: &MetalContext, graph: LoadedGraph, max_seq: usize) -> Self {
        let max_seq = graph.context_cap().min(max_seq).clamp(1, STD_KERNEL_CONTEXT);
        let gpu_decode = graph.is_fully_gpu_for_rows(ctx, 1);
        let default_batch = crate::engine::scheduling::DEFAULT_MAX_BATCH;
        let gpu_batch = gpu_decode
            && graph.max_batch_rows() > 0
            && graph.is_fully_gpu_for_rows(ctx, default_batch);
        let verify_batch_rows = if gpu_batch {
            (default_batch..=MAX_BATCH_ROWS)
                .rev()
                .find(|&r| graph.is_fully_gpu_for_rows(ctx, r))
                .unwrap_or(default_batch)
        } else {
            0
        };
        let prefill_chunk = graph.prefill_chunk_rows();
        let spec = graph.spec.clone();
        Self {
            backend: GraphBackend::Generic(graph),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows,
        }
    }

    fn from_gemma4(exec: Gemma4GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Gemma4(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_glimmer(exec: GlimmerGraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.max_seq();
        let prefill_chunk = exec.prefill_chunk_tokens();
        let gpu_decode = exec.is_canonical();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Glimmer(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_glm53(exec: Glm53GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Glm53(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_deepseek4(exec: Ds4GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.max_seq();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Ds4(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_qwen4exp(exec: Qwen4ExpGraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_chunk();
        let gpu_decode = !exec.uses_adaptive_decode();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Qwen4Exp(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_inkling2(exec: Inkling2GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.context_cap();
        let prefill_chunk = exec.prefill_rows();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Inkling2(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    #[cfg(target_os = "linux")]
    fn from_mistral5(exec: Mistral5GraphExec, spec: ModelGraphSpec) -> Self {
        let max_seq = exec.max_seq();
        let prefill_chunk = exec.prefill_rows();
        let gpu_decode = !exec.uses_adaptive_decode();
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Mistral5(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode,
            gpu_batch,
            verify_batch_rows: 0,
        }
    }

    fn from_gguf_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
        options: &LoadOptions,
    ) -> Result<Self> {
        let is_qwen4 = matches!(
            spec.arch_family.as_str(),
            crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe"
        );
        if !is_qwen4 {
            ensure!(
                options.loop_sidecar.is_none(),
                "--loop-sidecar is only supported for Qwen4 checkpoints"
            );
        }
        let max_seq = if spec.arch_family == crate::glimmer::ARCH {
            spec.dims
                .max_position_embeddings
                .clamp(1, crate::graph_ir::glimmer_exec::CONTEXT)
        } else {
            spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT)
        };
        match spec.arch_family.as_str() {
            crate::gemma4::config::ARCH => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Gemma4GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_gemma4(exec, spec))
            }
            crate::glimmer::ARCH => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = GlimmerGraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_glimmer(exec, spec))
            }
            crate::glm53::config::ARCH | "glm5_next" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Glm53GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_glm53(exec, spec))
            }
            crate::deepseek4::config::ARCH | "deepseek_v4" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Ds4GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_deepseek4(exec, spec))
            }
            crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Qwen4ExpGraphExec::load_gguf_for_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_qwen4exp(exec, spec))
            }
            crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Inkling2GraphExec::load_gguf_with_options(
                    ctx, &gguf, &spec, max_seq, options,
                )?;
                Ok(Self::from_inkling2(exec, spec))
            }
            _ => {
                let graph = LoadedGraph::load_gguf_with_options(
                    ctx,
                    gguf_path,
                    spec,
                    &graph_load_options(Some(gguf_path), options),
                )?;
                let max_seq = graph.context_cap().clamp(1, STD_KERNEL_CONTEXT);
                Ok(Self::from_graph(ctx, graph, max_seq))
            }
        }
    }

    fn load_gguf_preset_unlocked(
        ctx: &MetalContext,
        gguf_path: &Path,
        options: &LoadOptions,
    ) -> Result<Self> {
        let g = Gguf::open(gguf_path)?;
        let arch = g.metadata.get("general.architecture").and_then(|v| v.as_str());
        let spec = Self::gguf_preset_spec(&g)?.with_context(|| {
            format!(
                "no built-in graph_ir preset for GGUF {} (architecture {arch:?})",
                gguf_path.display()
            )
        })?;
        drop(g);
        Self::from_gguf_with_spec(ctx, gguf_path, spec, options)
    }

    /// Loads a direct GGUF checkpoint (via its built-in preset), a supported
    /// directory checkpoint (`mistral5_nano`, oMLX `glm5_next` /
    /// `deepseek_v4`, Lily affine / oMLX `qwen4_exp` / `qwen4_moe`), or a
    /// `lily-graph.json` checkpoint directory using a
    /// caller-supplied instance lock hook. Production callers use
    /// [`LanguageModel::load`] (which takes the machine-wide
    /// [`crate::instance::acquire`] lock); unit tests pass a no-op hook so
    /// they can run alongside a live server.
    pub(crate) fn load_locked(
        ctx: &MetalContext,
        dir: &Path,
        options: &LoadOptions,
        acquire: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        acquire()?;
        if crate::gguf::is_gguf(dir) {
            return Self::load_gguf_preset_unlocked(ctx, dir, options);
        }
        let graph_path = dir.join("lily-graph.json");
        if !graph_path.is_file() {
            #[cfg(target_os = "linux")]
            if crate::mistral5::candidate(dir) {
                ensure!(
                    options.loop_sidecar.is_none(),
                    "--loop-sidecar is only supported for Qwen4 checkpoints"
                );
                let spec = presets::mistral5_nano_spec();
                let max_seq =
                    spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT);
                let exec = Mistral5GraphExec::load_dir_with_options(
                    ctx, dir, &spec, max_seq, options,
                )?;
                return Ok(Self::from_mistral5(exec, spec));
            }
            let cfg_path = dir.join("config.json");
            if cfg_path.is_file()
                && let Ok(bytes) = std::fs::read(&cfg_path)
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
            {
                let model_type = val
                    .get("model_type")
                    .or_else(|| {
                        val.get("text_config").and_then(|t| t.get("model_type"))
                    })
                    .and_then(serde_json::Value::as_str);
                match model_type {
                    Some("glm5_next") => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg = crate::glm53::config::Config::from_config_json(&val)?;
                        let spec = presets::glm53_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Glm53GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_glm53(exec, spec));
                    }
                    Some("deepseek_v4") => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg =
                            crate::deepseek4::config::Config::from_config_json(&val)?;
                        let spec = presets::deepseek4_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Ds4GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_deepseek4(exec, spec));
                    }
                    Some("qwen4_exp" | "qwen4_moe") => {
                        let cfg =
                            crate::qwen4exp::config::Qwen4ExpConfig::from_model_dir(
                                dir,
                            )?;
                        let spec = presets::qwen4exp_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Qwen4ExpGraphExec::load_dir_for_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_qwen4exp(exec, spec));
                    }
                    Some(
                        crate::qwen36::config::ARCH
                        | crate::qwen36::config::ARCH_DENSE
                        | "qwen3_5"
                        | "qwen3_5_text"
                        | "qwen3_5_moe",
                    ) if crate::qwen36::mlx::is_mlx_dir(dir) => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let spec = presets::qwen36_mlx_spec_from_dir(dir)?;
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let graph = LoadedGraph::load_mlx_with_options(
                            ctx,
                            dir,
                            spec,
                            &graph_load_options(Some(dir), options),
                        )?;
                        return Ok(Self::from_graph(ctx, graph, max_seq));
                    }
                    Some(crate::gemma4::config::ARCH | "gemma4_text")
                        if crate::gemma4::mlx::is_mlx_dir(dir) =>
                    {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg = crate::gemma4::config::Config::from_hf_dir(dir)?;
                        let spec = presets::gemma4_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Gemma4GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_gemma4(exec, spec));
                    }
                    Some(
                        crate::inkling2::config::ARCH_LOOP
                        | crate::inkling2::config::ARCH_PLAIN,
                    ) => {
                        ensure!(
                            options.loop_sidecar.is_none(),
                            "--loop-sidecar is only supported for Qwen4 checkpoints"
                        );
                        let cfg = crate::inkling2::config::Config::from_hf_dir(dir)?;
                        let spec = presets::inkling2_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, STD_KERNEL_CONTEXT);
                        let exec = Inkling2GraphExec::load_dir_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_inkling2(exec, spec));
                    }
                    _ => {}
                }
            }
        }
        let bytes = std::fs::read(&graph_path)
            .with_context(|| format!("reading {}", graph_path.display()))?;
        let spec: ModelGraphSpec = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", graph_path.display()))?;
        if let Some(gguf_path) = find_single_gguf(dir) {
            let gguf = Gguf::open(&gguf_path)?;
            let validated = validate_spec_gguf(&spec, &gguf).map_err(|report| {
                anyhow::anyhow!(
                    "invalid {} for {}: {}",
                    graph_path.display(),
                    gguf_path.display(),
                    report.to_repair_prompt()
                )
            })?;
            let is_qwen4 = matches!(
                validated.spec.arch_family.as_str(),
                crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe"
            );
            if !is_qwen4 {
                ensure!(
                    options.loop_sidecar.is_none(),
                    "--loop-sidecar is only supported for Qwen4 checkpoints"
                );
            }
            let max_seq = if validated.spec.arch_family == crate::glimmer::ARCH {
                validated
                    .spec
                    .dims
                    .max_position_embeddings
                    .clamp(1, crate::graph_ir::glimmer_exec::CONTEXT)
            } else {
                validated
                    .spec
                    .dims
                    .max_position_embeddings
                    .clamp(1, STD_KERNEL_CONTEXT)
            };
            return match validated.spec.arch_family.as_str() {
                crate::gemma4::config::ARCH => {
                    let exec = Gemma4GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_gemma4(exec, validated.spec))
                }
                crate::glimmer::ARCH => {
                    let exec = GlimmerGraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_glimmer(exec, validated.spec))
                }
                crate::glm53::config::ARCH | "glm5_next" => {
                    let exec = Glm53GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_glm53(exec, validated.spec))
                }
                crate::deepseek4::config::ARCH | "deepseek_v4" => {
                    let exec = Ds4GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_deepseek4(exec, validated.spec))
                }
                crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe" => {
                    let exec = Qwen4ExpGraphExec::load_gguf_for_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_qwen4exp(exec, validated.spec))
                }
                crate::inkling2::config::ARCH_LOOP
                | crate::inkling2::config::ARCH_PLAIN => {
                    let exec = Inkling2GraphExec::load_gguf_with_options(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                        options,
                    )?;
                    Ok(Self::from_inkling2(exec, validated.spec))
                }
                _ => {
                    ensure!(
                        options.mmproj.is_none(),
                        "--mmproj is not supported for lily-graph.json checkpoints ({})",
                        dir.display()
                    );
                    let graph = LoadedGraph::load_gguf_with_options(
                        ctx,
                        &gguf_path,
                        validated.spec,
                        &graph_load_options(Some(&gguf_path), options),
                    )?;
                    Ok(Self::from_graph(ctx, graph, max_seq))
                }
            };
        }
        ensure!(
            options.mmproj.is_none(),
            "--mmproj is not supported for lily-graph.json checkpoints ({})",
            dir.display()
        );
        ensure!(
            options.loop_sidecar.is_none(),
            "--loop-sidecar is only supported for Qwen4 checkpoints"
        );
        let ckpt = Checkpoint::open(dir)?;
        let validated = validate_spec(&spec, &ckpt).map_err(|report| {
            anyhow::anyhow!(
                "invalid {}: {}",
                graph_path.display(),
                report.to_repair_prompt()
            )
        })?;
        let max_seq =
            validated.spec.dims.max_position_embeddings.clamp(1, STD_KERNEL_CONTEXT);
        let graph = LoadedGraph::load(ctx, ckpt, &validated.spec)?;
        Ok(Self::from_graph(ctx, graph, max_seq))
    }
}

fn graph_load_options(path: Option<&Path>, options: &LoadOptions) -> GraphLoadOptions {
    GraphLoadOptions {
        dflash2: options.dflash2.clone(),
        draft_depth: options.mtp_drafts,
        memory_limit: options.memory_limit,
        session_checkpoints: options.session_checkpoints,
        cached_states: options.cached_states,
        mtp_drafts: options.mtp_drafts,
        source_path: path.map(Path::to_path_buf),
        enable_ane: true,
    }
}

fn find_single_gguf(dir: &Path) -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut ggufs: Vec<std::path::PathBuf> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    if ggufs.len() == 1 { ggufs.pop() } else { None }
}

impl LanguageModel for GraphModel {
    const MODEL_ID: &'static str = ARCH;
    const KERNEL_CONTEXT: usize = crate::graph_ir::glimmer_exec::CONTEXT;

    fn served_id(path: &Path) -> &'static str {
        if path.is_dir() {
            if path.join("lily-graph.json").is_file() {
                return Self::MODEL_ID;
            }
            if crate::mistral5::candidate(path) {
                return "mistral-5-nano";
            }
            if crate::gemma4::mlx::is_mlx_dir(path) {
                return match crate::gemma4::mlx::parse_hf_dir(path) {
                    Ok(hf) => gemma4_served_id_of(
                        "",
                        hf.cfg.ple_dim as u64,
                        hf.cfg.n_layer as u64,
                    ),
                    Err(_) => "gemma-4-26b-a4b",
                };
            }
            if crate::qwen36::mlx::is_mlx_dir(path) {
                return crate::qwen36::mlx::served_id(path);
            }
            if crate::glm53::mlx::is_mlx_dir(path) {
                return "glm-5.3-flash";
            }
            if crate::deepseek4::mlx::is_mlx_dir(path) {
                return "deepseek-v4-flash";
            }
            let cfg_path = path.join("config.json");
            if cfg_path.is_file()
                && let Ok(bytes) = std::fs::read(&cfg_path)
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
            {
                let model_type = val
                    .get("model_type")
                    .or_else(|| {
                        val.get("text_config").and_then(|t| t.get("model_type"))
                    })
                    .and_then(serde_json::Value::as_str);
                match model_type {
                    Some(
                        crate::inkling2::config::ARCH_LOOP
                        | crate::inkling2::config::ARCH_PLAIN,
                    ) => return "inkling-2-mini",
                    Some("qwen4_exp" | "qwen4_moe") => return "Qwen3.8-Flash-Next",
                    _ => {}
                }
            }
            return Self::MODEL_ID;
        }
        let Ok(g) = Gguf::open(path) else {
            return Self::MODEL_ID;
        };
        match g.architecture().ok() {
            Some(crate::qwen36::config::ARCH_DENSE) => {
                qwen35_served_id(g.str("general.name").unwrap_or("qwen3.5"))
            }
            Some(crate::qwen36::config::ARCH) => "qwen3.6-35b-a3b",
            Some(crate::gemma4::config::ARCH) => gemma4_served_id_of(
                g.str("general.name").unwrap_or(""),
                g.u64("gemma4.embedding_length_per_layer_input").unwrap_or(0),
                g.u64("gemma4.block_count").unwrap_or(0),
            ),
            Some(crate::glimmer::ARCH) => "muse-glimmer-1.5-30b",
            Some(crate::glm53::config::ARCH) => "glm-5.3-flash",
            Some(crate::deepseek4::config::ARCH) => "deepseek-v4-flash",
            Some(crate::qwen4exp::gguf::ARCH) => {
                if g.get("qwen4exp.embedding_length")
                    .and_then(crate::gguf::Value::as_u64)
                    == Some(2048)
                {
                    "qwen4-35b-a3b"
                } else {
                    "Qwen3.8-Flash-Next"
                }
            }
            Some(
                crate::inkling2::config::ARCH_LOOP
                | crate::inkling2::config::ARCH_PLAIN,
            ) => "inkling-2-mini",
            _ => Self::MODEL_ID,
        }
    }

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        match g.architecture()? {
            crate::qwen36::config::ARCH | crate::qwen36::config::ARCH_DENSE => {
                crate::qwen36::tokenizer::stop_ids(g).map(Some)
            }
            crate::gemma4::config::ARCH => {
                crate::gemma4::tokenizer::stop_ids(g).map(Some)
            }
            crate::glimmer::ARCH => Ok(Some(crate::glimmer::STOPS.to_vec())),
            crate::glm53::config::ARCH => {
                crate::glm53::tokenizer::stop_ids(g).map(Some)
            }
            crate::deepseek4::config::ARCH => {
                crate::deepseek4::tokenizer::stop_ids(g).map(Some)
            }
            crate::qwen4exp::gguf::ARCH => {
                crate::qwen4exp::tokenizer::stop_ids(g).map(Some)
            }
            crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN => {
                crate::inkling2::tokenizer::stop_ids(g).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn load(ctx: &MetalContext, dir: &Path, options: &LoadOptions) -> Result<Self> {
        Self::load_locked(ctx, dir, options, crate::instance::acquire)
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_seq
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.spec.dims.eos_token_ids.clone(),
            GraphBackend::Gemma4(exec) => exec.eos_token_ids(),
            GraphBackend::Glimmer(exec) => exec.eos_token_ids(),
            GraphBackend::Glm53(exec) => exec.eos_token_ids(),
            GraphBackend::Ds4(exec) => exec.eos_token_ids(),
            GraphBackend::Qwen4Exp(exec) => exec.eos_token_ids(),
            GraphBackend::Inkling2(exec) => exec.eos_token_ids(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.eos_token_ids(),
        }
    }

    fn vocab_size(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.spec.dims.vocab_size,
            GraphBackend::Gemma4(exec) => exec.vocab_size(),
            GraphBackend::Glimmer(exec) => exec.vocab_size(),
            GraphBackend::Glm53(exec) => exec.vocab_size(),
            GraphBackend::Ds4(exec) => exec.vocab_size(),
            GraphBackend::Qwen4Exp(exec) => exec.vocab_size(),
            GraphBackend::Inkling2(exec) => exec.vocab_size(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.vocab_size(),
        }
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<GraphState> {
        let cap = capacity.max(1).min(self.max_seq);
        let inner = match &self.backend {
            GraphBackend::Generic(graph) => {
                let plans = graph.state_plans();
                let mut core = UnifiedState::new(ctx, &plans, cap, self.max_seq, false)?;
                core.set_cached_states(graph.cached_states());
                let spec =
                    GraphSpecState::new_with_capacity(ctx, graph, cap, self.max_seq)?;
                GraphStateInner::Generic { core, spec }
            }
            GraphBackend::Gemma4(exec) => {
                GraphStateInner::Gemma4(exec.new_state(ctx, capacity)?)
            }
            GraphBackend::Glimmer(exec) => {
                GraphStateInner::Glimmer(exec.new_state(ctx, cap)?)
            }
            GraphBackend::Glm53(exec) => {
                GraphStateInner::Glm53(exec.new_state(ctx, cap)?)
            }
            GraphBackend::Ds4(exec) => GraphStateInner::Ds4(exec.new_state(ctx, cap)?),
            GraphBackend::Qwen4Exp(exec) => {
                GraphStateInner::Qwen4Exp(exec.new_state(ctx, cap)?)
            }
            GraphBackend::Inkling2(exec) => {
                GraphStateInner::Inkling2(exec.new_state(ctx, cap)?)
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                GraphStateInner::Mistral5(exec.new_state(ctx, cap)?)
            }
        };
        Ok(GraphState { inner })
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        capacity_tokens: usize,
    ) -> Result<GraphScratch> {
        let cap = capacity_tokens.min(self.max_seq);
        let inner = match &self.backend {
            GraphBackend::Generic(graph) => {
                let vocab = graph.spec.dims.vocab_size;
                let batch_logits = if self.gpu_batch
                    || graph.has_dflash2()
                    || graph.max_copy_drafts() > 0
                {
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
                GraphScratchInner::Generic {
                    core,
                    exec: RefCell::new(ExecScratch::new(ctx, graph, cap)?),
                    spec: RefCell::new(GraphSpecScratch::new(ctx, graph)?),
                }
            }
            GraphBackend::Gemma4(exec) => {
                GraphScratchInner::Gemma4(exec.new_batch_scratch(ctx, cap)?)
            }
            GraphBackend::Glimmer(exec) => {
                GraphScratchInner::Glimmer(exec.new_batch_scratch(ctx)?)
            }
            GraphBackend::Glm53(exec) => {
                GraphScratchInner::Glm53(exec.new_batch_scratch(ctx, cap)?)
            }
            GraphBackend::Ds4(exec) => {
                GraphScratchInner::Ds4(exec.new_batch_scratch(ctx, cap)?)
            }
            GraphBackend::Qwen4Exp(exec) => {
                GraphScratchInner::Qwen4Exp(exec.new_batch_scratch(ctx, cap)?)
            }
            GraphBackend::Inkling2(exec) => {
                GraphScratchInner::Inkling2(exec.new_batch_scratch(ctx, cap)?)
            }
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => {
                GraphScratchInner::Mistral5(exec.new_batch_scratch(ctx, cap)?)
            }
        };
        Ok(GraphScratch { inner })
    }

    fn prepare_step_inputs(
        &self,
        state: &mut GraphState,
        scratch: &GraphScratch,
        token: u32,
    ) -> Result<()> {
        let vocab = self.vocab_size();
        ensure!((token as usize) < vocab, "token id {token} out of vocab {vocab}");
        match (&self.backend, &mut state.inner, &scratch.inner) {
            (
                GraphBackend::Generic(_),
                GraphStateInner::Generic { core, spec },
                GraphScratchInner::Generic { .. },
            ) => {
                spec.note_input(core.pos(), &[token]);
            }
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => {
                exec.prepare_step_inputs(st, &b.scratch, token)?;
            }
            (GraphBackend::Qwen4Exp(_), _, _) => {
                bail!("graph_ir backend/state/scratch mismatch in prepare_step_inputs");
            }
            (
                GraphBackend::Inkling2(exec),
                _,
                GraphScratchInner::Inkling2(b),
            ) => {
                exec.prepare_step_inputs(&b.scratch, token)?;
            }
            (GraphBackend::Inkling2(_), _, _) => {
                bail!("graph_ir backend/state/scratch mismatch in prepare_step_inputs");
            }
            _ => {}
        }
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &GraphState,
        scratch: &GraphScratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(
            self.gpu_decode,
            "graph_ir uses adaptive single-step decode (run_adaptive_decode_step)"
        );
        ensure!(state.pos() < state.capacity(), "decode step past state capacity");
        ensure!(slot_in < 2 && slot_out < 2, "invalid draw slot");
        match (&self.backend, &state.inner, &scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { core: st, spec: st_spec },
                GraphScratchInner::Generic { core, exec, spec },
            ) => {
                exec.borrow_mut().ensure_splits(ctx, graph, st.capacity())?;
                let vocab = self.vocab_size();
                let tok_in = core.next_token.view(slot_in, &[1])?;
                let tok_out = core.next_token.view(slot_out, &[1])?;
                let logits_view = core.logits.view(0, &[1, vocab])?;
                let run = SessionRun { state: st, pos: st.pos(), len: 1 };
                let spec_sc = spec.borrow();
                let df_aux = spec_sc.dflash2_aux_verify().map(|t| (t, 0usize, 1));
                let mut pass = Some(ctx.begin_concurrent()?);
                graph.forward_layout_pass_with_spec(
                    ctx,
                    &mut pass,
                    None,
                    &[run],
                    &exec.borrow(),
                    Some(&tok_in),
                    None,
                    &logits_view,
                    LogitsMode::Last,
                    None,
                    df_aux,
                    None,
                )?;
                let p = pass.context("GPU decode pass unexpectedly flushed")?;
                if graph.has_dflash2() {
                    graph.materialize_dflash2_verify(
                        ctx, &p, st_spec, &spec_sc, st.pos(), 1,
                    )?;
                }
                sample_f32(
                    ctx,
                    &p,
                    &core.logits,
                    &core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => {
                let tok_in = b.core.next_token.view(slot_in, &[1])?;
                let tok_out = b.core.next_token.view(slot_out, &[1])?;
                let p =
                    exec.encode_decode_pass(ctx, st, b, &tok_in, &b.core.logits)?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => {
                let tok_in = batch.core.next_token.view(slot_in, &[1])?;
                let tok_out = batch.core.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_step_pass(
                    ctx,
                    st,
                    batch.scratch(),
                    &tok_in,
                    &batch.core.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &batch.core.logits,
                    &batch.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => {
                let tok_in = b.core.next_token.view(slot_in, &[1])?;
                let tok_out = b.core.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.core.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => {
                let tok_in = b.core.next_token.view(slot_in, &[1])?;
                let tok_out = b.core.next_token.view(slot_out, &[1])?;
                let p =
                    exec.encode_decode_pass(ctx, st, b, &tok_in, &b.core.logits)?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => {
                let tok_in = b.core.next_token.view(slot_in, &[1])?;
                let tok_out = b.core.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.core.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                b.scratch.sync.signal_done(&p)?;
                p.end()
            }
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => {
                let tok_in = b.core.next_token.view(slot_in, &[1])?;
                let tok_out = b.core.next_token.view(slot_out, &[1])?;
                let p =
                    exec.encode_decode_pass(ctx, st, b, &tok_in, &b.core.logits)?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => {
                let tok_in = b.core.next_token.view(slot_in, &[1])?;
                let tok_out = b.core.next_token.view(slot_out, &[1])?;
                let p =
                    exec.encode_decode_pass(ctx, st, b, &tok_in, &b.core.logits)?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            _ => bail!("graph_ir backend/state/scratch mismatch during decode step"),
        }
    }
}
