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
    Speculation, TreeOutcome, VerifyBlock, checkpoint, expect_layout_end, prefill,
    rows,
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
    AttentionState, ExecScratch, GdnState, GraphLoadOptions, GraphSpecScratch,
    GraphSpecState, LoadedGraph, LogitsMode, MAX_BATCH_ROWS, SessionRun, flush_pass,
    open_pass,
};
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::validate::{validate_spec, validate_spec_gguf};
use crate::kernels::attention::KvFormat;
use crate::kernels::sample::{SamplerScratch, SamplingParams, sample_f32};
use crate::metal::{Buffer, ComputePass, EncodedPass, MetalContext, PendingPass};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// Architecture identifier registered in [`crate::generation_backends!`].
pub const ARCH: &str = "graph_ir";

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
        pos: usize,
        gdn: Vec<(Vec<u8>, Vec<u8>)>,
        dflash2: Option<Rc<crate::dflash2::DFlash2Snapshot>>,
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

impl SnapshotApi for GraphSnapshot {
    fn pos(&self) -> usize {
        match &self.inner {
            GraphSnapshotInner::Generic { pos, .. } => *pos,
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
            GraphSnapshotInner::Generic { gdn, dflash2, .. } => {
                gdn.iter().map(|(s, c)| s.len() + c.len()).sum::<usize>()
                    + dflash2.as_ref().map_or(0, |d| d.bytes())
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
            GraphSnapshotInner::Generic { pos, gdn, dflash2 } => {
                ensure!(
                    dflash2.is_none(),
                    "graph_ir DFlash2 state cannot be persisted"
                );
                let mut out = Vec::with_capacity(1 + gdn.len() * 2);
                out.push(Segment::Bytes((*pos as u64).to_le_bytes().to_vec()));
                for (state, conv) in gdn {
                    out.push(Segment::host(state));
                    out.push(Segment::host(conv));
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
        kv_caches: Vec<AttentionState>,
        gdn_states: Vec<GdnState>,
        spec: GraphSpecState,
        pos: usize,
        capacity: usize,
        max_seq: usize,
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

impl GraphState {
    /// Exact KV truncation back to `pos` (clamped to the current position).
    /// Note: models with recurrent GDN/KDA/GDP layers cannot rewind via
    /// truncation, and sliding-window rings only retain the most recent
    /// window; restore from a [`GraphSnapshot`] or call
    /// [`DecodeStateApi::reset`].
    pub fn truncate(&mut self, pos: usize) {
        match &mut self.inner {
            GraphStateInner::Generic { pos: cur, .. } => *cur = (*cur).min(pos),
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
            GraphStateInner::Generic { pos: cur, .. } => {
                ensure!(pos <= *cur, "cannot rollback from {} to {pos}", *cur);
                *cur = pos;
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
            GraphStateInner::Generic { pos, .. } => *pos,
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
            GraphStateInner::Generic { pos, .. } => *pos += n,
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
            GraphStateInner::Generic { pos, gdn_states, spec, .. } => {
                *pos = 0;
                for g in gdn_states {
                    g.reset()?;
                }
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
            GraphStateInner::Generic { capacity, .. } => *capacity,
            GraphStateInner::Gemma4(s) => s.capacity,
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
            GraphStateInner::Generic {
                kv_caches,
                spec,
                pos,
                capacity,
                max_seq,
                ..
            } => {
                if let Some(dst) = spec.dflash2_state_mut() {
                    dst.ensure_full_capacity_for_pos(ctx, tokens, *pos)?;
                }
                if tokens <= *capacity {
                    return Ok(());
                }
                ensure!(
                    tokens <= *max_seq,
                    "requested KV capacity {tokens} exceeds max_position_embeddings {}",
                    *max_seq
                );
                let new_cap = tokens.max(capacity.saturating_mul(2)).min(*max_seq);
                let mut next = Vec::with_capacity(kv_caches.len());
                for old in kv_caches.iter() {
                    let grown = AttentionState::new(
                        ctx,
                        new_cap,
                        old.num_kv_heads,
                        old.head_dim,
                    )?;
                    grown.copy_prefix_from(old, *pos)?;
                    next.push(grown);
                }
                *kv_caches = next;
                *capacity = new_cap;
                Ok(())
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
            GraphStateInner::Generic { kv_caches, gdn_states, spec, .. } => {
                kv_caches.iter().map(AttentionState::bytes).sum::<usize>()
                    + gdn_states.iter().map(GdnState::bytes).sum::<usize>()
                    + spec.bytes()
            }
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
            GraphStateInner::Generic { pos, gdn_states, spec, .. } => {
                let gdn = gdn_states
                    .iter()
                    .map(GdnState::snapshot_host)
                    .collect::<Result<Vec<_>>>()?;
                let dflash2 = spec.snapshot(ctx)?.map(Rc::new);
                GraphSnapshotInner::Generic { pos: *pos, gdn, dflash2 }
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
            GraphStateInner::Generic { pos: cur, gdn_states, spec, .. } => {
                if !gdn_states.is_empty() || spec.dflash2_state().is_some() {
                    return Ok(None);
                }
                Ok((pos >= fed_from && pos <= *cur).then_some(GraphSnapshot {
                    inner: GraphSnapshotInner::Generic {
                        pos,
                        gdn: Vec::new(),
                        dflash2: None,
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
            GraphStateInner::Generic { gdn_states, spec, .. } => {
                gdn_states.is_empty() && spec.dflash2_state().is_none()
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
                GraphStateInner::Generic { pos, capacity, gdn_states, spec, .. },
                GraphSnapshotInner::Generic { pos: snap_pos, gdn, dflash2 },
            ) => {
                ensure!(
                    *snap_pos <= *capacity,
                    "snapshot pos {snap_pos} exceeds state capacity {}",
                    *capacity
                );
                ensure!(
                    gdn.len() == gdn_states.len(),
                    "snapshot GDN layer count {} != state {}",
                    gdn.len(),
                    gdn_states.len()
                );
                for (dst, (sb, cb)) in gdn_states.iter().zip(gdn) {
                    ensure!(
                        sb.len() == dst.state_tensor().byte_len(),
                        "snapshot GDN state len {} != expected {}",
                        sb.len(),
                        dst.state_tensor().byte_len()
                    );
                    let expected_conv = dst.conv_tensor().byte_len()
                        + dst.conv_bf16_tensor().map_or(0, Tensor::byte_len);
                    ensure!(
                        cb.len() == expected_conv,
                        "snapshot GDN conv len {} != expected {expected_conv}",
                        cb.len(),
                    );
                    dst.restore_host(sb, cb)?;
                }
                spec.restore(ctx, dflash2.as_deref())?;
                *pos = *snap_pos;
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
            GraphStateInner::Generic { kv_caches, max_seq, .. } => {
                ensure!(
                    written <= *max_seq,
                    "graph_ir prefix len {written} exceeds max_seq {}",
                    *max_seq
                );
                ensure!(
                    tokens <= written,
                    "graph_ir prefix tokens {tokens} exceeds written {written}"
                );
                for kv in kv_caches {
                    for cache in [kv.k_cache(), kv.v_cache()] {
                        for store in cache.tensors() {
                            let [heads, capacity, width] = *store.shape() else {
                                bail!(
                                    "invalid graph_ir KV cache shape {:?}",
                                    store.shape()
                                );
                            };
                            ensure!(
                                tokens <= capacity,
                                "graph_ir prefix {tokens} past cache capacity {capacity}"
                            );
                            for head in 0..heads {
                                visitor.rows(
                                    store,
                                    head * capacity,
                                    tokens,
                                    written - tokens,
                                    width,
                                )?;
                            }
                        }
                    }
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
            GraphStateInner::Generic { pos, gdn_states, spec, .. } => {
                ensure!(
                    spec.dflash2_state().is_none(),
                    "graph_ir DFlash2 state cannot be persisted"
                );
                let mut out = Vec::with_capacity(1 + gdn_states.len() * 3);
                out.push(Segment::Bytes((*pos as u64).to_le_bytes().to_vec()));
                for g in gdn_states {
                    out.push(Segment::tensor(g.state_tensor()));
                    out.push(Segment::tensor(g.conv_tensor()));
                    if let Some(cb) = g.conv_bf16_tensor() {
                        out.push(Segment::tensor(cb));
                    }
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
        match (&self.inner, &from.inner) {
            (
                GraphStateInner::Generic { gdn_states, spec, .. },
                GraphStateInner::Generic {
                    kv_caches: from_kv,
                    gdn_states: from_gdn,
                    pos: from_pos,
                    ..
                },
            ) => {
                ensure!(
                    tokens <= *from_pos,
                    "prefix of {tokens} from a state at {from_pos}"
                );
                ensure!(
                    gdn_states.is_empty() || tokens == *from_pos,
                    "cannot copy partial prefix ({tokens} < {from_pos}) of recurrent GDN state",
                );
                ensure!(
                    spec.dflash2_state().is_none() || tokens == *from_pos,
                    "cannot copy partial prefix ({tokens} < {from_pos}) of DFlash2 state",
                );
                self.ensure_capacity(ctx, tokens)?;
                let GraphStateInner::Generic { kv_caches, gdn_states, .. } =
                    &mut self.inner
                else {
                    unreachable!()
                };
                for (dst, src) in kv_caches.iter().zip(from_kv) {
                    dst.copy_prefix_from(src, tokens)?;
                }
                for (dst, src) in gdn_states.iter().zip(from_gdn) {
                    dst.copy_from(src)?;
                }
                Ok(())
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
        next_token: Tensor,
        logits: Tensor,
        batch_tokens: Tensor,
        batch_draws: Tensor,
        batch_logits: Tensor,
        sampler: SamplerScratch,
        session_samplers: Vec<SamplerScratch>,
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

impl ScratchApi for GraphScratch {
    fn next_token(&self) -> &Tensor {
        match &self.inner {
            GraphScratchInner::Generic { next_token, .. } => next_token,
            GraphScratchInner::Gemma4(b) => &b.scratch.next_token,
            GraphScratchInner::Glimmer(b) => b.scratch().next_token(),
            GraphScratchInner::Glm53(b) => &b.scratch.next_token,
            GraphScratchInner::Ds4(b) => &b.scratch.next_token,
            GraphScratchInner::Qwen4Exp(b) => b.scratch.next_token(),
            GraphScratchInner::Inkling2(b) => b.scratch.next_token(),
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => &b.scratch.next_token,
        }
    }

    fn logits(&self) -> &Tensor {
        match &self.inner {
            GraphScratchInner::Generic { logits, .. } => logits,
            GraphScratchInner::Gemma4(b) => &b.scratch.logits_last,
            GraphScratchInner::Glimmer(b) => b.scratch().logits(),
            GraphScratchInner::Glm53(b) => &b.scratch.logits_last,
            GraphScratchInner::Ds4(b) => &b.scratch.logits_last,
            GraphScratchInner::Qwen4Exp(b) => b.scratch.logits(),
            GraphScratchInner::Inkling2(b) => b.scratch.logits(),
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => &b.scratch.logits,
        }
    }

    fn begin_request(&self) {
        match &self.inner {
            GraphScratchInner::Generic { sampler, spec, .. } => {
                sampler.reset_counts();
                spec.borrow_mut().clear_copy_drafts();
            }
            GraphScratchInner::Gemma4(b) => b.scratch.begin_request(),
            GraphScratchInner::Glimmer(b) => b.begin_request(),
            GraphScratchInner::Glm53(b) => b.scratch.begin_request(),
            GraphScratchInner::Ds4(b) => b.scratch.begin_request(),
            GraphScratchInner::Qwen4Exp(b) => b.scratch.begin_request(),
            GraphScratchInner::Inkling2(b) => b.scratch.begin_request(),
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => b.scratch.begin_request(),
        }
    }
}

impl ModelState for GraphModel {
    type State = GraphState;
    type Scratch = GraphScratch;
}

impl MemoryPolicy for GraphModel {
    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_chunk)
    }

    fn ngram_table_bytes(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.ngram_table_bytes(),
            _ => None,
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

    fn memory_limit(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.memory_limit(),
            GraphBackend::Glimmer(exec) => exec.memory_limit(),
            GraphBackend::Glm53(exec) => exec.memory_limit(),
            GraphBackend::Qwen4Exp(exec) => exec.memory_limit(),
            GraphBackend::Inkling2(exec) => exec.memory_limit(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.memory_limit(),
            _ => None,
        }
    }

    fn acquire_reserve(&self) -> Option<u64> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.acquire_reserve(),
            GraphBackend::Glimmer(exec) => exec.acquire_reserve(),
            GraphBackend::Glm53(exec) => exec.acquire_reserve(),
            GraphBackend::Qwen4Exp(exec) => exec.acquire_reserve(),
            GraphBackend::Inkling2(exec) => exec.acquire_reserve(),
            _ => None,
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
            GraphBackend::Inkling2(_) => "f16",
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
                let kv = (capacity.max(1) as u64)
                    .checked_mul(self.bytes_per_token() as u64)?;
                let gdn = gdn_bytes_per_copy(graph);
                let live_gdn_copies =
                    if graph.has_dflash2() || graph.max_copy_drafts() > 0 {
                        2u64
                    } else {
                        1u64
                    };
                let gdn_total = gdn
                    .checked_mul(live_gdn_copies.saturating_add(checkpoints as u64))?;
                let df_ring = match graph.dflash2_weights() {
                    Some(df) => {
                        let cfg = &df.config;
                        let full_slots = if cfg.has_full_attention() {
                            crate::dflash2::ring_slots_for_window(
                                capacity.max(cfg.sliding_window),
                            )
                            .ok()?
                        } else {
                            cfg.ring_slots
                        };
                        let per_slot = 2u64
                            .checked_mul(cfg.num_key_value_heads as u64)?
                            .checked_mul(cfg.head_dim as u64)?
                            .checked_mul(2)?;
                        cfg.layer_sliding_window.iter().try_fold(0u64, |acc, w| {
                            let slots =
                                if w.is_some() { cfg.ring_slots } else { full_slots };
                            acc.checked_add(per_slot.checked_mul(slots as u64)?)
                        })?
                    }
                    None => 0,
                };
                let df_total =
                    df_ring.checked_mul(1u64.saturating_add(checkpoints as u64))?;
                kv.checked_add(gdn_total)?.checked_add(df_total)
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
            GraphBackend::Generic(graph) => (!graph.has_dflash2()).then(|| {
                checkpoint::tag(
                    "graph_ir",
                    graph.checkpoint_id(),
                    (
                        graph.spec_hash(),
                        graph.spec.arch_family.as_str(),
                        graph.spec.dims.num_layers,
                        &graph.kv_shapes,
                        &graph.gdn_shapes,
                    ),
                )
            }),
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
                let pos = checkpoint::read_position(r, self.max_seq)?;
                let mut gdn = Vec::with_capacity(graph.gdn_shapes.len());
                for &(qkv_dim, conv_kernel, v_heads, head_dim) in &graph.gdn_shapes {
                    let conv_len = conv_kernel.saturating_sub(1).max(1);
                    let state_len = v_heads
                        .checked_mul(head_dim)
                        .and_then(|n| n.checked_mul(head_dim))
                        .and_then(|n| n.checked_mul(DType::F32.size()))
                        .context("GDN state byte length overflow")?;
                    let conv_f32_len = qkv_dim
                        .checked_mul(conv_len)
                        .and_then(|n| n.checked_mul(DType::F32.size()))
                        .context("GDN conv byte length overflow")?;
                    let conv_bf16_len = if head_dim == crate::kernels::gdn::GDN_HEAD_DIM
                        && conv_kernel == 4
                    {
                        qkv_dim
                            .checked_mul(3)
                            .and_then(|n| n.checked_mul(DType::BF16.size()))
                            .context("GDN conv_bf16 byte length overflow")?
                    } else {
                        0
                    };
                    let conv_bytes_len = conv_f32_len
                        .checked_add(conv_bf16_len)
                        .context("GDN total conv byte length overflow")?;
                    let mut state_bytes = vec![0u8; state_len];
                    r.read_exact(&mut state_bytes)?;
                    let mut conv_bytes = vec![0u8; conv_bytes_len];
                    r.read_exact(&mut conv_bytes)?;
                    gdn.push((state_bytes, conv_bytes));
                }
                expect_layout_end(r, "snapshot")?;
                GraphSnapshotInner::Generic { pos, gdn, dflash2: None }
            }
            GraphBackend::Gemma4(exec) => {
                GraphSnapshotInner::Gemma4(exec.read_snapshot(r)?)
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
            (GraphBackend::Generic(graph), GraphStateInner::Generic { .. }) => {
                graph.self_gating_drafts(drafts)
            }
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
            GraphStateInner::Generic { pos, .. },
            GraphScratchInner::Generic { .. },
        ) = (&self.backend, &state.inner, &scratch.inner)
        {
            let need = pos.saturating_add(1 + drafts).min(self.max_seq);
            state.ensure_capacity(ctx, need)?;
        }
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic { spec, pos, .. },
                GraphScratchInner::Generic { spec: spec_sc, .. },
            ) => graph.draft_initial(
                ctx,
                spec,
                spec_sc.get_mut(),
                *pos,
                self.max_seq,
                first,
                drafts,
                params,
            ),
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => exec.draft_initial(ctx, st, batch, first, drafts, params, step0),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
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
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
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
            GraphStateInner::Generic { pos, .. },
            GraphScratchInner::Generic { .. },
        ) = (&self.backend, &state.inner, &scratch.inner)
            && drafts.len() <= graph.max_copy_drafts()
        {
            let need = pos.saturating_add(1 + drafts.len() + 1).min(self.max_seq);
            state.ensure_capacity(ctx, need)?;
        }
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic {
                    kv_caches,
                    gdn_states,
                    spec,
                    pos,
                    capacity,
                    ..
                },
                GraphScratchInner::Generic {
                    batch_logits,
                    sampler,
                    exec,
                    spec: spec_sc,
                    ..
                },
            ) => {
                let exec = exec.get_mut();
                exec.ensure_splits(ctx, graph, *capacity)?;
                graph.verify(
                    ctx,
                    kv_caches,
                    gdn_states,
                    pos,
                    self.max_seq,
                    exec,
                    batch_logits,
                    sampler,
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
            ) => exec.verify(
                ctx,
                st,
                &mut b.scratch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            ),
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
            ) => exec.verify(
                ctx,
                st,
                &mut b.scratch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            ),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.verify(
                ctx,
                st,
                &mut b.scratch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            ),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.verify(
                ctx,
                st,
                &mut b.scratch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            ),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => exec.verify(
                ctx,
                st,
                &mut b.scratch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            ),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => exec.verify(
                ctx,
                st,
                &mut b.scratch,
                pending,
                drafts,
                params,
                step0,
                next_drafts,
            ),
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
                GraphStateInner::Generic { gdn_states, spec, pos, .. },
                GraphScratchInner::Generic { sampler, spec: spec_sc, .. },
            ) => graph.finish_speculation(
                ctx,
                gdn_states,
                pos,
                self.max_seq,
                sampler,
                spec,
                spec_sc.get_mut(),
                accepted,
                propose,
                draft,
            ),
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => exec.finish_speculation(
                ctx,
                st,
                &mut b.scratch,
                accepted,
                propose,
                draft,
            ),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => exec.finish_speculation(ctx, st, batch, accepted, propose, draft),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => exec.finish_speculation(
                ctx,
                st,
                &mut b.scratch,
                accepted,
                propose,
                draft,
            ),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.finish_speculation(
                ctx,
                st,
                &mut b.scratch,
                accepted,
                propose,
                draft,
            ),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.finish_speculation(
                ctx,
                st,
                &mut b.scratch,
                accepted,
                propose,
                draft,
            ),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => exec.finish_speculation(
                ctx,
                st,
                &mut b.scratch,
                accepted,
                propose,
                draft,
            ),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => exec.finish_speculation(
                ctx,
                st,
                &mut b.scratch,
                accepted,
                propose,
                draft,
            ),
            _ => bail!(
                "graph_ir backend/state/scratch mismatch during finish_speculation"
            ),
        }
    }
}

fn gdn_bytes_per_copy(graph: &LoadedGraph) -> u64 {
    graph
        .gdn_shapes
        .iter()
        .map(|&(qkv_dim, conv_kernel, v_heads, head_dim)| {
            let conv_len = conv_kernel.saturating_sub(1).max(1) as u64;
            let state = (v_heads as u64)
                .saturating_mul(head_dim as u64)
                .saturating_mul(head_dim as u64)
                .saturating_mul(DType::F32.size() as u64);
            let conv = (qkv_dim as u64)
                .saturating_mul(conv_len)
                .saturating_mul(DType::F32.size() as u64);
            let conv_bf16 =
                if head_dim == crate::kernels::gdn::GDN_HEAD_DIM && conv_kernel == 4 {
                    (qkv_dim as u64)
                        .saturating_mul(3)
                        .saturating_mul(DType::BF16.size() as u64)
                } else {
                    0
                };
            state.saturating_add(conv).saturating_add(conv_bf16)
        })
        .sum()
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
                GraphStateInner::Generic {
                    kv_caches,
                    gdn_states,
                    spec: spec_state,
                    pos,
                    capacity,
                    ..
                },
                GraphScratchInner::Generic {
                    next_token,
                    logits,
                    sampler,
                    exec,
                    spec: spec_sc,
                    ..
                },
            ) => {
                let exec = exec.get_mut();
                let spec_sc = spec_sc.get_mut();
                exec.ensure_splits(ctx, graph, *capacity)?;
                prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                    let need_logits = last && draw.is_some();
                    let logits_view = logits.view(0, &[1, vocab])?;
                    let mut pass = None;
                    let mut pending = std::collections::VecDeque::new();
                    if graph.has_dflash2() {
                        let pos0 = *pos;
                        spec_state.ensure_capacity(
                            ctx,
                            graph,
                            pos0 + part.len(),
                            pos0,
                        )?;
                        let df_aux = spec_sc
                            .dflash2_aux_prefill()
                            .map(|t| (t, 0usize, part.len()));
                        let runs = [SessionRun {
                            kv_caches,
                            gdn_states,
                            pos: pos0,
                            len: part.len(),
                        }];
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
                        *pos += part.len();
                    } else {
                        graph.forward_chunk_pass(
                            ctx,
                            kv_caches,
                            gdn_states,
                            pos,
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
                            logits,
                            sampler,
                            d.params,
                            d.step,
                            &next_token.view(0, &[1])?,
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
                exec.prefill(ctx, st, &mut b.scratch, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.scratch.logits_last,
                        &b.scratch.sampler,
                        d.params,
                        d.step,
                        &b.scratch.next_token.view(0, &[1])?,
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
                        batch.scratch().logits(),
                        batch.sampler(),
                        d.params,
                        d.step,
                        &batch.scratch().next_token().view(0, &[1])?,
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
                exec.prefill(ctx, st, &mut b.scratch, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.scratch.logits_last,
                        &b.scratch.sampler,
                        d.params,
                        d.step,
                        &b.scratch.next_token.view(0, &[1])?,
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
                exec.prefill(ctx, st, &mut b.scratch, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.scratch.logits_last,
                        &b.scratch.sampler,
                        d.params,
                        d.step,
                        &b.scratch.next_token.view(0, &[1])?,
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
                exec.prefill(ctx, st, &mut b.scratch, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.scratch.logits,
                        &b.scratch.sampler,
                        d.params,
                        d.step,
                        &b.scratch.next_token.view(0, &[1])?,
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
                exec.prefill(ctx, st, &mut b.scratch, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.scratch.logits,
                        &b.scratch.sampler,
                        d.params,
                        d.step,
                        &b.scratch.next_token.view(0, &[1])?,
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
                exec.prefill(ctx, st, &mut b.scratch, part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        &b.scratch.logits,
                        &b.scratch.sampler,
                        d.params,
                        d.step,
                        &b.scratch.next_token.view(0, &[1])?,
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
        let uncached: Vec<crate::engine::media::PreparedMedia> = media
            .iter()
            .filter(|item| item.spans.iter().any(|sp| sp.end() > reused))
            .cloned()
            .collect();
        if uncached.is_empty() {
            return Ok(Vec::new());
        }
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(sc)) => {
                exec.encode_media(ctx, sc, &uncached)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(sc)) => {
                exec.encode_media(ctx, sc, &uncached)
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
        match &self.inner {
            GraphScratchInner::Generic {
                batch_tokens,
                batch_logits,
                batch_draws,
                ..
            } => rows::Buffers {
                tokens: batch_tokens,
                logits: batch_logits,
                draws: batch_draws,
            },
            GraphScratchInner::Gemma4(b) => b.buffers(),
            GraphScratchInner::Glimmer(b) => b.buffers(),
            GraphScratchInner::Glm53(b) => b.buffers(),
            GraphScratchInner::Ds4(b) => b.buffers(),
            GraphScratchInner::Qwen4Exp(b) => b.buffers(),
            GraphScratchInner::Inkling2(b) => b.buffers(),
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => b.buffers(),
        }
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        match &self.inner {
            GraphScratchInner::Generic { session_samplers, .. } => {
                session_samplers.get(slot)
            }
            GraphScratchInner::Gemma4(b) => b.sampler_at(slot),
            GraphScratchInner::Glimmer(b) => b.sampler_at(slot),
            GraphScratchInner::Glm53(b) => b.sampler_at(slot),
            GraphScratchInner::Ds4(b) => b.sampler_at(slot),
            GraphScratchInner::Qwen4Exp(b) => b.sampler_at(slot),
            GraphScratchInner::Inkling2(b) => b.sampler_at(slot),
            #[cfg(target_os = "linux")]
            GraphScratchInner::Mistral5(b) => b.sampler_at(slot),
        }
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
                GraphScratchInner::Generic { batch_logits, exec, spec, .. },
            ) => {
                let mut runs = Vec::new();
                let mut max_cap = 1usize;
                for r in layout.runs() {
                    let GraphStateInner::Generic {
                        kv_caches,
                        gdn_states,
                        pos,
                        capacity,
                        ..
                    } = &r.state.inner
                    else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    max_cap = max_cap.max(*capacity);
                    runs.push(SessionRun {
                        kv_caches,
                        gdn_states,
                        pos: *pos,
                        len: r.len,
                    });
                }
                exec.borrow_mut().ensure_splits(ctx, graph, max_cap)?;
                let spec_sc = spec.borrow();
                let df_aux =
                    spec_sc.dflash2_aux_prefill().map(|t| (t, 0usize, layout.len()));
                let mut pass = Some(ctx.begin_concurrent()?);
                graph.forward_layout_pass_with_spec(
                    ctx,
                    &mut pass,
                    None,
                    &runs,
                    &exec.borrow(),
                    Some(ids),
                    None,
                    batch_logits,
                    LogitsMode::All,
                    None,
                    df_aux,
                    None,
                )?;
                let p = pass.context("GPU batch pass unexpectedly flushed")?;
                if graph.has_dflash2() {
                    graph.materialize_dflash2_rows(
                        ctx,
                        &p,
                        &spec_sc,
                        true,
                        layout.len(),
                        |i| {
                            let (st, within) = layout.state_and_offset_at(i);
                            let GraphStateInner::Generic { spec: st_spec, pos, .. } =
                                &st.inner
                            else {
                                bail!("graph_ir encode_batch state backend mismatch");
                            };
                            Ok((
                                st_spec
                                    .dflash2_state()
                                    .context("missing DFlash2 state")?,
                                *pos + within,
                                0,
                            ))
                        },
                    )?;
                }
                Ok(p)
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
}

impl Scheduling for GraphModel {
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
            GraphBackend::Generic(_) => self.verify_batch_rows,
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
            GraphBackend::Glimmer(exec) => exec.supports_speculation_turns(),
            _ => false,
        }
    }

    fn max_verify_batch_rows(&self, sc: &GraphScratch) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        match (&self.backend, &sc.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic { spec, .. }) => {
                if graph.max_copy_drafts() == 0 {
                    0
                } else {
                    spec.borrow().verify_rows.min(self.verify_batch_rows)
                }
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.max_verify_batch_rows(&b.scratch)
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
            (GraphBackend::Generic(graph), GraphScratchInner::Generic { spec, .. }) => {
                if graph.max_copy_drafts() == 0 {
                    0
                } else {
                    spec.borrow().verify_rows.min(self.verify_batch_rows)
                }
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.verify_rows_at(&b.scratch, end)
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
            GraphBackend::Generic(graph) => graph.max_copy_drafts(),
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
                GraphScratchInner::Generic {
                    batch_tokens,
                    batch_draws,
                    batch_logits,
                    session_samplers,
                    exec,
                    spec,
                    ..
                },
            ) => {
                let slots = self
                    .max_batch_rows()
                    .min(crate::engine::scheduling::DEFAULT_MAX_BATCH);
                let n: usize = blocks.iter().map(|b| 1 + b.drafts.len()).sum();
                let max_rows = if self.gpu_batch && graph.max_copy_drafts() > 0 {
                    spec.borrow().verify_rows.min(self.verify_batch_rows)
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
                    let GraphStateInner::Generic {
                        spec: st_spec, pos, capacity, ..
                    } = &row.state.inner
                    else {
                        bail!("graph_ir verify_batch state backend mismatch");
                    };
                    ensure!(!st_spec.is_pending(), "a verify pass is already pending");
                    ensure!(
                        *pos > 0
                            && capacity.saturating_sub(*pos) > b.drafts.len()
                            && b.drafts.len() <= graph.max_copy_drafts(),
                        "verification block {i} exceeds available rows"
                    );
                    last_slot = last_slot.max(row.slot);
                    depth = depth.max(b.drafts.len());
                    max_cap = max_cap.max(*capacity);
                    ids.push(row.token);
                    ids.extend_from_slice(b.drafts);
                }
                ensure!(
                    ids.iter().all(|&id| (id as usize) < vocab),
                    "invalid verification token"
                );
                crate::engine::scheduling::resize_slots(
                    session_samplers,
                    last_slot + 1,
                    || SamplerScratch::new(ctx, vocab),
                )?;
                for b in blocks.iter_mut() {
                    if let GraphStateInner::Generic {
                        gdn_states, spec: st_spec, ..
                    } = &mut b.row.state.inner
                    {
                        st_spec.clear_last_drafts();
                        if !b.drafts.is_empty() {
                            for st in gdn_states.iter_mut() {
                                st.ensure_rollback_alt(ctx)?;
                            }
                        }
                    }
                }
                exec.get_mut().ensure_splits(ctx, graph, max_cap)?;
                let tokens_view = batch_tokens.view(0, &[n])?;
                tokens_view.write_bytes(bytemuck::cast_slice(&ids))?;
                let runs: Vec<SessionRun<'_>> = blocks
                    .iter()
                    .map(|b| match &b.row.state.inner {
                        GraphStateInner::Generic {
                            kv_caches, gdn_states, pos, ..
                        } => Ok(SessionRun {
                            kv_caches,
                            gdn_states,
                            pos: *pos,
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
                    batch_logits,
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
                                        spec: st_spec,
                                        pos,
                                        ..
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
                                        *pos + cur,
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
                        let Some(s) = session_samplers.get(b.row.slot) else {
                            ok = false;
                            break;
                        };
                        if first.get_or_insert(s).vocab() != s.vocab() {
                            ok = false;
                            break;
                        }
                    }
                    if ok && let Some(s) = first {
                        s.try_argmax_rows(ctx, &pass, batch_logits, batch_draws, n)?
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
                                let sampler = session_samplers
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
                                    &batch_logits.view(idx * vocab, &[vocab])?,
                                    sampler,
                                    row.draw.params,
                                    row.draw.step + local,
                                    &batch_draws.view(idx, &[1])?,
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
                batch_draws.view(0, &[n])?.to_u32()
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
                    GraphStateInner::Generic { gdn_states, spec: st_spec, .. },
                    GraphScratchInner::Generic { spec, .. },
                ) = (&self.backend, &mut block.row.state.inner, &sc.inner)
                else {
                    unreachable!()
                };
                st_spec.clear_last_drafts();
                spec.borrow_mut().clear_copy_drafts();
                graph.finish_verify_block(
                    ctx,
                    gdn_states,
                    &spec.borrow(),
                    offset,
                    draws.len(),
                    kept,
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
                    &mut b.scratch,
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
                        b.resize_session_slots(ctx, exec, last_slot + 1)?;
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
            GraphBackend::Generic(_) => {
                // `GraphState::ensure_capacity` doubles up to `self.max_seq`,
                // and during growth both old and new KV allocations coexist
                // briefly. Reserve for the doubled peak capacity, matching
                // `Qwen36Model::rotation_reserve`.
                let peak_cap =
                    max_seq.saturating_add(2).saturating_mul(2).min(self.max_seq);
                self.session_bytes(peak_cap, checkpoints)
                    .and_then(|b| usize::try_from(b).ok())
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
        let vocab = self.vocab_size();
        match (&self.backend, &mut scratch.inner) {
            (
                GraphBackend::Generic(_),
                GraphScratchInner::Generic { session_samplers, .. },
            ) => {
                crate::engine::scheduling::resize_slots(session_samplers, slots, || {
                    SamplerScratch::new(ctx, vocab)
                })
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                b.resize_session_slots(ctx, exec, slots)
            }
            (GraphBackend::Glimmer(_), GraphScratchInner::Glimmer(batch)) => {
                batch.resize_session_slots(ctx, vocab, slots)
            }
            (GraphBackend::Glm53(exec), GraphScratchInner::Glm53(b)) => {
                b.resize_session_slots(ctx, exec, slots)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                b.resize_session_slots(ctx, exec, slots)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                b.resize_session_slots(ctx, exec, slots)
            }
            (GraphBackend::Inkling2(exec), GraphScratchInner::Inkling2(b)) => {
                b.resize_session_slots(ctx, exec, slots)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                b.resize_session_slots(ctx, exec, slots)
            }
            _ => bail!("graph_ir backend/scratch mismatch during resize_session_slots"),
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
        match (&self.backend, &mut scratch.inner) {
            (
                GraphBackend::Generic(_),
                GraphScratchInner::Generic { sampler, session_samplers, .. },
            ) => crate::engine::scheduling::swap_session_sampler(
                sampler,
                session_samplers,
                from,
                to,
            ),
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                b.move_sampler_counts(ctx, exec, from, to)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                batch.move_sampler_counts(ctx, exec, from, to)
            }
            (GraphBackend::Glm53(exec), GraphScratchInner::Glm53(b)) => {
                b.move_sampler_counts(ctx, exec, from, to)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                b.move_sampler_counts(ctx, exec, from, to)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                b.move_sampler_counts(ctx, exec, from, to)
            }
            (GraphBackend::Inkling2(exec), GraphScratchInner::Inkling2(b)) => {
                b.move_sampler_counts(ctx, exec, from, to)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                b.move_sampler_counts(ctx, exec, from, to)
            }
            _ => bail!("graph_ir backend/scratch mismatch during move_sampler_counts"),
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
                GraphScratchInner::Generic {
                    next_token, logits, sampler, exec, ..
                },
            ) => {
                let next = state.pos() + 1;
                state.ensure_capacity(ctx, next)?;
                let GraphStateInner::Generic {
                    kv_caches,
                    gdn_states,
                    pos,
                    capacity,
                    ..
                } = &mut state.inner
                else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                exec.borrow_mut().ensure_splits(ctx, graph, *capacity)?;
                let exec_ref = exec.borrow();
                let logits_view = logits.view(0, &[1, vocab])?;
                let mut pass = None;
                graph.forward_chunk_pass(
                    ctx,
                    kv_caches,
                    gdn_states,
                    pos,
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
                    logits,
                    sampler,
                    draw.params,
                    draw.step,
                    &next_token.view(slot_out, &[1])?,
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
            (GraphBackend::Qwen4Exp(_), _) => {
                bail!(
                    "qwen4exp graph_ir uses pipelined GPU decode (encode_decode_step)"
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
                let input = b.scratch.inputs.view(0, &[1])?;
                input.write_bytes(bytemuck::cast_slice(&[token]))?;
                st.ensure_capacity(ctx, st.pos + 1)?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &input,
                    &b.scratch.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits,
                    &b.scratch.sampler,
                    draw.params,
                    draw.step,
                    &b.scratch.next_token.view(slot_out, &[1])?,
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
        let gpu_decode = graph.is_fully_gpu_for_rows(ctx, 1);
        let default_batch = crate::engine::scheduling::DEFAULT_MAX_BATCH;
        let gpu_batch = gpu_decode && graph.is_fully_gpu_for_rows(ctx, default_batch);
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
        let gpu_batch = exec.max_batch_rows() > 0;
        Self {
            backend: GraphBackend::Qwen4Exp(exec),
            spec,
            max_seq,
            prefill_chunk,
            gpu_decode: true,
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
        let max_seq = spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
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
                    &graph_load_options(options),
                )?;
                let max_seq = graph
                    .spec
                    .dims
                    .max_position_embeddings
                    .clamp(1, Self::KERNEL_CONTEXT);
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
                let spec = presets::mistral5_nano_spec();
                let max_seq =
                    spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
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
                        let cfg = crate::glm53::config::Config::from_config_json(&val)?;
                        let spec = presets::glm53_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, Self::KERNEL_CONTEXT);
                        let exec = Glm53GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_glm53(exec, spec));
                    }
                    Some("deepseek_v4") => {
                        let cfg =
                            crate::deepseek4::config::Config::from_config_json(&val)?;
                        let spec = presets::deepseek4_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, Self::KERNEL_CONTEXT);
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
                            .clamp(1, Self::KERNEL_CONTEXT);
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
                        let spec = presets::qwen36_mlx_spec_from_dir(dir)?;
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, Self::KERNEL_CONTEXT);
                        let graph = LoadedGraph::load_mlx_with_options(
                            ctx,
                            dir,
                            spec,
                            &graph_load_options(options),
                        )?;
                        return Ok(Self::from_graph(ctx, graph, max_seq));
                    }
                    Some(crate::gemma4::config::ARCH | "gemma4_text")
                        if crate::gemma4::mlx::is_mlx_dir(dir) =>
                    {
                        let cfg = crate::gemma4::config::Config::from_hf_dir(dir)?;
                        let spec = presets::gemma4_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, Self::KERNEL_CONTEXT);
                        let exec = Gemma4GraphExec::load_mlx_with_options(
                            ctx, dir, &spec, max_seq, options,
                        )?;
                        return Ok(Self::from_gemma4(exec, spec));
                    }
                    Some(
                        crate::inkling2::config::ARCH_LOOP
                        | crate::inkling2::config::ARCH_PLAIN,
                    ) => {
                        let cfg = crate::inkling2::config::Config::from_hf_dir(dir)?;
                        let spec = presets::inkling2_spec_from_config(&cfg);
                        let max_seq = spec
                            .dims
                            .max_position_embeddings
                            .clamp(1, Self::KERNEL_CONTEXT);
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
            let max_seq = validated
                .spec
                .dims
                .max_position_embeddings
                .clamp(1, Self::KERNEL_CONTEXT);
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
                    let graph = LoadedGraph::load_gguf_with_options(
                        ctx,
                        &gguf_path,
                        validated.spec,
                        &graph_load_options(options),
                    )?;
                    Ok(Self::from_graph(ctx, graph, max_seq))
                }
            };
        }
        let ckpt = Checkpoint::open(dir)?;
        let validated = validate_spec(&spec, &ckpt).map_err(|report| {
            anyhow::anyhow!(
                "invalid {}: {}",
                graph_path.display(),
                report.to_repair_prompt()
            )
        })?;
        let max_seq =
            validated.spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
        let graph = LoadedGraph::load(ctx, ckpt, &validated.spec)?;
        Ok(Self::from_graph(ctx, graph, max_seq))
    }
}

fn graph_load_options(options: &LoadOptions) -> GraphLoadOptions {
    GraphLoadOptions {
        dflash2: options.dflash2.clone(),
        draft_depth: options.mtp_drafts,
        constrained_memory: options.memory_limit.is_some(),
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
                let kv_caches = graph
                    .kv_shapes
                    .iter()
                    .map(|&(kvh, hd)| AttentionState::new(ctx, cap, kvh, hd))
                    .collect::<Result<Vec<_>>>()?;
                let gdn_states = graph
                    .gdn_shapes
                    .iter()
                    .map(|&(qkv_dim, ck, vh, hd)| {
                        GdnState::new(ctx, qkv_dim, ck, vh, hd)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let spec = GraphSpecState::new(ctx, graph)?;
                GraphStateInner::Generic {
                    kv_caches,
                    gdn_states,
                    spec,
                    pos: 0,
                    capacity: cap,
                    max_seq: self.max_seq,
                }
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
                GraphScratchInner::Generic {
                    next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
                    logits,
                    batch_tokens: Tensor::zeros(ctx, &[MAX_BATCH_ROWS], DType::U32)?,
                    batch_draws: Tensor::zeros(ctx, &[MAX_BATCH_ROWS], DType::U32)?,
                    batch_logits,
                    sampler: SamplerScratch::new(ctx, vocab)?,
                    session_samplers: Vec::new(),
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
        if let GraphBackend::Qwen4Exp(exec) = &self.backend {
            let (GraphStateInner::Qwen4Exp(st), GraphScratchInner::Qwen4Exp(b)) =
                (&mut state.inner, &scratch.inner)
            else {
                bail!("graph_ir backend/state/scratch mismatch in prepare_step_inputs");
            };
            exec.prepare_step_inputs(st, &b.scratch, token)?;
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
                GraphStateInner::Generic {
                    kv_caches,
                    gdn_states,
                    spec: st_spec,
                    pos,
                    capacity,
                    ..
                },
                GraphScratchInner::Generic {
                    next_token,
                    logits,
                    sampler,
                    exec,
                    spec,
                    ..
                },
            ) => {
                exec.borrow_mut().ensure_splits(ctx, graph, *capacity)?;
                let vocab = self.vocab_size();
                let tok_in = next_token.view(slot_in, &[1])?;
                let tok_out = next_token.view(slot_out, &[1])?;
                let logits_view = logits.view(0, &[1, vocab])?;
                let run = SessionRun { kv_caches, gdn_states, pos: *pos, len: 1 };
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
                        ctx, &p, st_spec, &spec_sc, *pos, 1,
                    )?;
                }
                sample_f32(ctx, &p, logits, sampler, draw.params, draw.step, &tok_out)?;
                p.end()
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => {
                let tok_in = b.scratch.next_token.view(slot_in, &[1])?;
                let tok_out = b.scratch.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.scratch.logits_last,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits_last,
                    &b.scratch.sampler,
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
                let tok_in = batch.scratch().next_token().view(slot_in, &[1])?;
                let tok_out = batch.scratch().next_token().view(slot_out, &[1])?;
                let p = exec.encode_decode_step_pass(
                    ctx,
                    st,
                    batch.scratch(),
                    &tok_in,
                    batch.scratch().logits(),
                )?;
                sample_f32(
                    ctx,
                    &p,
                    batch.scratch().logits(),
                    batch.sampler(),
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
                let tok_in = b.scratch.next_token.view(slot_in, &[1])?;
                let tok_out = b.scratch.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.scratch.logits_last,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits_last,
                    &b.scratch.sampler,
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
                let tok_in = b.scratch.next_token.view(slot_in, &[1])?;
                let tok_out = b.scratch.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.scratch.logits_last,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits_last,
                    &b.scratch.sampler,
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
                let tok_in = b.scratch.next_token.view(slot_in, &[1])?;
                let tok_out = b.scratch.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.scratch.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits,
                    &b.scratch.sampler,
                    draw.params,
                    draw.step,
                    &tok_out,
                )?;
                p.end()
            }
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => {
                let tok_in = b.scratch.next_token.view(slot_in, &[1])?;
                let tok_out = b.scratch.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.scratch.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits,
                    &b.scratch.sampler,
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
                let tok_in = b.scratch.next_token.view(slot_in, &[1])?;
                let tok_out = b.scratch.next_token.view(slot_out, &[1])?;
                let p = exec.encode_decode_pass(
                    ctx,
                    st,
                    &b.scratch,
                    &tok_in,
                    &b.scratch.logits,
                )?;
                sample_f32(
                    ctx,
                    &p,
                    &b.scratch.logits,
                    &b.scratch.sampler,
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
