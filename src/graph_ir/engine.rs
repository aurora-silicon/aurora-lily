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

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::{
    BatchRow, CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions,
    MemoryPolicy, ModelState, Persistence, Prefill, PrefixVisitor, RowsInFlight,
    RowsStepTiming, Scheduling, ScratchApi, Segment, SnapshotApi, Speculation,
    checkpoint, expect_layout_end, prefill, rows,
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
    AttentionState, ExecScratch, GdnState, LoadedGraph, LogitsMode, MAX_BATCH_ROWS,
    PREFILL_CHUNK, SessionRun, flush_pass, open_pass,
};
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::validate::{validate_spec, validate_spec_gguf};
use crate::kernels::attention::KvFormat;
use crate::kernels::sample::{SamplerScratch, sample_f32};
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
            Self::Generic(_) => PREFILL_CHUNK,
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
}

#[derive(Clone)]
enum GraphSnapshotInner {
    Generic {
        pos: usize,
        gdn: Vec<(Vec<u8>, Vec<u8>)>,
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
            GraphSnapshotInner::Generic { gdn, .. } => {
                gdn.iter().map(|(s, c)| s.len() + c.len()).sum()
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
            GraphSnapshotInner::Generic { pos, gdn } => {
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

    fn reset(&mut self) -> Result<()> {
        match &mut self.inner {
            GraphStateInner::Generic { pos, gdn_states, .. } => {
                *pos = 0;
                for g in gdn_states {
                    g.reset()?;
                }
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
            GraphStateInner::Generic { kv_caches, pos, capacity, max_seq, .. } => {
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
            GraphStateInner::Generic { kv_caches, gdn_states, .. } => {
                kv_caches.iter().map(AttentionState::bytes).sum::<usize>()
                    + gdn_states.iter().map(GdnState::bytes).sum::<usize>()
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
            GraphStateInner::Generic { pos, gdn_states, .. } => {
                let gdn = gdn_states
                    .iter()
                    .map(GdnState::snapshot_host)
                    .collect::<Result<Vec<_>>>()?;
                GraphSnapshotInner::Generic { pos: *pos, gdn }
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
            GraphStateInner::Generic { pos: cur, gdn_states, .. } => {
                if !gdn_states.is_empty() {
                    return Ok(None);
                }
                Ok((pos >= fed_from && pos <= *cur).then_some(GraphSnapshot {
                    inner: GraphSnapshotInner::Generic { pos, gdn: Vec::new() },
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
            GraphStateInner::Generic { gdn_states, .. } => gdn_states.is_empty(),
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
                GraphStateInner::Generic { pos, capacity, gdn_states, .. },
                GraphSnapshotInner::Generic { pos: snap_pos, gdn },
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
            GraphStateInner::Generic { pos, gdn_states, .. } => {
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
                GraphStateInner::Generic { gdn_states, .. },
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
    },
    Gemma4(Gemma4GraphBatchScratch),
    Glimmer {
        sampler: SamplerScratch,
        batch: GlimmerGraphBatchScratch,
    },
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
            GraphScratchInner::Glimmer { batch, .. } => batch.scratch().next_token(),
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
            GraphScratchInner::Glimmer { batch, .. } => batch.scratch().logits(),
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
            GraphScratchInner::Generic { sampler, .. } => sampler.reset_counts(),
            GraphScratchInner::Gemma4(b) => b.scratch.begin_request(),
            GraphScratchInner::Glimmer { sampler, .. } => sampler.reset_counts(),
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
                let gdn_total =
                    gdn.checked_mul(1u64.saturating_add(checkpoints as u64))?;
                kv.checked_add(gdn_total)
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
            GraphBackend::Generic(graph) => Some(checkpoint::tag(
                "graph_ir",
                graph.checkpoint_id(),
                (
                    graph.spec_hash(),
                    graph.spec.arch_family.as_str(),
                    graph.spec.dims.num_layers,
                    &graph.kv_shapes,
                    &graph.gdn_shapes,
                ),
            )),
            GraphBackend::Gemma4(exec) => Some(exec.persistence_format()),
            GraphBackend::Glimmer(exec) => Some(exec.persistence_format()),
            GraphBackend::Glm53(exec) => Some(exec.persistence_format()),
            GraphBackend::Ds4(exec) => Some(exec.persistence_format()),
            GraphBackend::Qwen4Exp(exec) => Some(exec.persistence_format()),
            GraphBackend::Inkling2(exec) => Some(exec.persistence_format()),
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
                GraphSnapshotInner::Generic { pos, gdn }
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

// Multi-row ContextCopy verification waits on a per-row logits helper in
// `runner.rs`; `forward_chunk_pass` currently computes only the last row's logits.
impl Speculation for GraphModel {}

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
                    kv_caches, gdn_states, pos, capacity, ..
                },
                GraphScratchInner::Generic {
                    next_token, logits, sampler, exec, ..
                },
            ) => {
                let exec = exec.get_mut();
                exec.ensure_splits(ctx, graph, *capacity)?;
                prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                    let need_logits = last && draw.is_some();
                    let logits_view = logits.view(0, &[1, vocab])?;
                    let mut pass = None;
                    let mut pending = std::collections::VecDeque::new();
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
                GraphScratchInner::Glimmer { sampler, batch },
            ) => prefill::chunks(tokens, self.prefill_chunk, stop, |part, last| {
                let need_logits = last && draw.is_some();
                exec.prefill(ctx, st, batch.scratch_mut(), part, need_logits)?;
                if last && let Some(d) = draw {
                    let p = ctx.begin_concurrent()?;
                    sample_f32(
                        ctx,
                        &p,
                        batch.scratch().logits(),
                        sampler,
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

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "graph_ir has no vision path");
        self.prefill_inner(ctx, state, scratch, tokens, None, stop)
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
            GraphScratchInner::Glimmer { batch, .. } => batch.buffers(),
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
            GraphScratchInner::Glimmer { batch, .. } => batch.sampler_at(slot),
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
                GraphScratchInner::Generic { batch_logits, exec, .. },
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
                let mut pass = Some(ctx.begin_concurrent()?);
                graph.forward_layout_pass(
                    ctx,
                    &mut pass,
                    None,
                    &runs,
                    &exec.borrow(),
                    Some(ids),
                    None,
                    batch_logits,
                    LogitsMode::All,
                )?;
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
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer { batch, .. }) => {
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
            GraphBackend::Generic(_) => MAX_BATCH_ROWS,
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

    fn supports_rows_parking(&self) -> bool {
        if self.max_batch_rows() == 0 {
            return false;
        }
        // Qwen4Exp PLE requires host-side n-gram staging for each step's token IDs.
        !matches!(
            &self.backend,
            GraphBackend::Qwen4Exp(exec) if exec.config().ple.is_some()
        )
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
        if matches!(
            &self.backend,
            GraphBackend::Qwen4Exp(exec) if exec.config().ple.is_some()
        ) {
            bail!(
                "qwen4exp graph_ir with PLE cannot park batched decode steps (requires host n-gram staging)"
            );
        }
        rows::park(self, ctx, scratch, rows, after, timed)
    }

    fn release_rows(
        &self,
        _scratch: &GraphScratch,
        step: &mut RowsInFlight<'_>,
        rows: &mut [BatchRow<'_, GraphState>],
    ) -> Result<()> {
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
            (GraphBackend::Glimmer(_), GraphScratchInner::Glimmer { batch, .. }) => {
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
            (
                GraphBackend::Glimmer(_),
                GraphScratchInner::Glimmer { sampler, batch },
            ) => crate::engine::scheduling::swap_session_sampler(
                sampler,
                batch.session_samplers_mut(),
                from,
                to,
            ),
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
            (
                GraphBackend::Glimmer(exec),
                GraphScratchInner::Glimmer { sampler, batch },
            ) => {
                let GraphStateInner::Glimmer(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                exec.decode_step(ctx, st, batch.scratch(), token)?;
                let p = ctx.begin_concurrent()?;
                sample_f32(
                    ctx,
                    &p,
                    batch.scratch().logits(),
                    sampler,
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
        Self::from_gguf_with_spec(ctx, gguf_path, spec)
    }

    /// Loads a GGUF checkpoint using the built-in preset for its
    /// `general.architecture` (`qwen35`, `qwen35moe`, `gemma4`,
    /// `muse-glimmer`, `glm5-next`, `deepseek4`, `qwen4exp`,
    /// `inkling2_loop`, or `inkling2`), taking the machine-wide instance lock.
    pub fn load_gguf_preset(ctx: &MetalContext, gguf_path: &Path) -> Result<Self> {
        crate::instance::acquire()?;
        Self::load_gguf_preset_unlocked(ctx, gguf_path)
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
        let gpu_batch = gpu_decode && graph.is_fully_gpu_for_rows(ctx, MAX_BATCH_ROWS);
        let spec = graph.spec.clone();
        Self {
            backend: GraphBackend::Generic(graph),
            spec,
            max_seq,
            prefill_chunk: PREFILL_CHUNK,
            gpu_decode,
            gpu_batch,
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
        }
    }

    fn from_gguf_with_spec(
        ctx: &MetalContext,
        gguf_path: &Path,
        spec: ModelGraphSpec,
    ) -> Result<Self> {
        let max_seq = spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
        match spec.arch_family.as_str() {
            crate::gemma4::config::ARCH => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Gemma4GraphExec::load_gguf(ctx, &gguf, &spec, max_seq)?;
                Ok(Self::from_gemma4(exec, spec))
            }
            crate::glimmer::ARCH => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = GlimmerGraphExec::load_gguf(ctx, &gguf, &spec, max_seq)?;
                Ok(Self::from_glimmer(exec, spec))
            }
            crate::glm53::config::ARCH | "glm5_next" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Glm53GraphExec::load_gguf(ctx, &gguf, &spec, max_seq)?;
                Ok(Self::from_glm53(exec, spec))
            }
            crate::deepseek4::config::ARCH | "deepseek_v4" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Ds4GraphExec::load_gguf(ctx, &gguf, &spec, max_seq)?;
                Ok(Self::from_deepseek4(exec, spec))
            }
            crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe" => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Qwen4ExpGraphExec::load_gguf(ctx, &gguf, &spec, max_seq)?;
                Ok(Self::from_qwen4exp(exec, spec))
            }
            crate::inkling2::config::ARCH_LOOP
            | crate::inkling2::config::ARCH_PLAIN => {
                let gguf = Gguf::open(gguf_path)?;
                let exec = Inkling2GraphExec::load_gguf(ctx, &gguf, &spec, max_seq)?;
                Ok(Self::from_inkling2(exec, spec))
            }
            _ => {
                let graph = LoadedGraph::load_gguf_with_spec(ctx, gguf_path, spec)?;
                let max_seq = graph
                    .spec
                    .dims
                    .max_position_embeddings
                    .clamp(1, Self::KERNEL_CONTEXT);
                Ok(Self::from_graph(ctx, graph, max_seq))
            }
        }
    }

    fn load_gguf_preset_unlocked(ctx: &MetalContext, gguf_path: &Path) -> Result<Self> {
        let g = Gguf::open(gguf_path)?;
        let arch = g.metadata.get("general.architecture").and_then(|v| v.as_str());
        let spec = Self::gguf_preset_spec(&g)?.with_context(|| {
            format!(
                "no built-in graph_ir preset for GGUF {} (architecture {arch:?})",
                gguf_path.display()
            )
        })?;
        drop(g);
        Self::from_gguf_with_spec(ctx, gguf_path, spec)
    }

    /// Loads a direct GGUF checkpoint (via its built-in preset), a supported
    /// directory checkpoint (`mistral5_nano`, oMLX `glm5_next` /
    /// `deepseek_v4`), or a `lily-graph.json` checkpoint directory using a
    /// caller-supplied instance lock hook. Production callers use
    /// [`LanguageModel::load`] (which takes the machine-wide
    /// [`crate::instance::acquire`] lock); unit tests pass a no-op hook so
    /// they can run alongside a live server.
    pub(crate) fn load_locked(
        ctx: &MetalContext,
        dir: &Path,
        _options: &LoadOptions,
        acquire: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        acquire()?;
        if crate::gguf::is_gguf(dir) {
            return Self::load_gguf_preset_unlocked(ctx, dir);
        }
        let graph_path = dir.join("lily-graph.json");
        if !graph_path.is_file() {
            #[cfg(target_os = "linux")]
            if crate::mistral5::candidate(dir) {
                let spec = presets::mistral5_nano_spec();
                let max_seq =
                    spec.dims.max_position_embeddings.clamp(1, Self::KERNEL_CONTEXT);
                let exec = Mistral5GraphExec::load_dir(ctx, dir, &spec, max_seq)?;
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
                        let exec = Glm53GraphExec::load_mlx(ctx, dir, &spec, max_seq)?;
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
                        let exec = Ds4GraphExec::load_mlx(ctx, dir, &spec, max_seq)?;
                        return Ok(Self::from_deepseek4(exec, spec));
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
                    let exec = Gemma4GraphExec::load_gguf(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                    )?;
                    Ok(Self::from_gemma4(exec, validated.spec))
                }
                crate::glimmer::ARCH => {
                    let exec = GlimmerGraphExec::load_gguf(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                    )?;
                    Ok(Self::from_glimmer(exec, validated.spec))
                }
                crate::glm53::config::ARCH | "glm5_next" => {
                    let exec = Glm53GraphExec::load_gguf(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                    )?;
                    Ok(Self::from_glm53(exec, validated.spec))
                }
                crate::deepseek4::config::ARCH | "deepseek_v4" => {
                    let exec =
                        Ds4GraphExec::load_gguf(ctx, &gguf, &validated.spec, max_seq)?;
                    Ok(Self::from_deepseek4(exec, validated.spec))
                }
                crate::qwen4exp::gguf::ARCH | "qwen4_exp" | "qwen4_moe" => {
                    let exec = Qwen4ExpGraphExec::load_gguf(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                    )?;
                    Ok(Self::from_qwen4exp(exec, validated.spec))
                }
                crate::inkling2::config::ARCH_LOOP
                | crate::inkling2::config::ARCH_PLAIN => {
                    let exec = Inkling2GraphExec::load_gguf(
                        ctx,
                        &gguf,
                        &validated.spec,
                        max_seq,
                    )?;
                    Ok(Self::from_inkling2(exec, validated.spec))
                }
                _ => {
                    let graph = LoadedGraph::load_gguf(ctx, &gguf, &validated.spec)?;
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
                GraphStateInner::Generic {
                    kv_caches,
                    gdn_states,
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
                let batch_logits = if self.gpu_batch {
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
                }
            }
            GraphBackend::Gemma4(exec) => {
                GraphScratchInner::Gemma4(exec.new_batch_scratch(ctx, cap)?)
            }
            GraphBackend::Glimmer(exec) => GraphScratchInner::Glimmer {
                sampler: SamplerScratch::new(ctx, exec.vocab_size())?,
                batch: exec.new_batch_scratch(ctx)?,
            },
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
                    kv_caches, gdn_states, pos, capacity, ..
                },
                GraphScratchInner::Generic {
                    next_token, logits, sampler, exec, ..
                },
            ) => {
                exec.borrow_mut().ensure_splits(ctx, graph, *capacity)?;
                let vocab = self.vocab_size();
                let tok_in = next_token.view(slot_in, &[1])?;
                let tok_out = next_token.view(slot_out, &[1])?;
                let logits_view = logits.view(0, &[1, vocab])?;
                let run = SessionRun { kv_caches, gdn_states, pos: *pos, len: 1 };
                let mut pass = Some(ctx.begin_concurrent()?);
                graph.forward_layout_pass(
                    ctx,
                    &mut pass,
                    None,
                    &[run],
                    &exec.borrow(),
                    Some(&tok_in),
                    None,
                    &logits_view,
                    LogitsMode::Last,
                )?;
                let p = pass.context("GPU decode pass unexpectedly flushed")?;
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
                GraphScratchInner::Glimmer { sampler, batch },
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
                    sampler,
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
