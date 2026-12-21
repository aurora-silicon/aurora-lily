//! Standalone Graph IR execution engine for Muse Glimmer (`muse-glimmer`) GGUF
//! checkpoints, driven directly by a validated [`ModelGraphSpec`].
//!
//! Runs full 52-layer Muse Glimmer 1.5 30B through the exact same fast Vulkan
//! (Borealis) kernels and memory layout as `Glimmer` (`glimmer_qkv`,
//! `glimmer_residual`, `glimmer_logits`, `inkling2::glimmer_attention` with
//! Split-K / GQA-16 Ozaki / prefill-R4, SWA ring + linear global F16 KV cache,
//! optional `Q8_0` / `Q4_K` NAX 16x32 tile repacking, and `ProjectionRows` /
//! `glm53` projections) without depending on `crate::glimmer::Glimmer` or
//! `crate::glimmer::engine::*`.
//!
//! Compact synthetic geometries (such as [`crate::graph_ir::glimmer_spec_from_dims`])
//! execute through the same spec-driven state, scratch, and projection pipeline
//! using a host fallback only for the three shape-specialized Glimmer shaders
//! (`glimmer_qkv`, `glimmer_residual`, and `glimmer_attention`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use half::f16;

use crate::dflash2::{
    DFlash2Config, DFlash2Scratch, DFlash2State, DFlash2TargetInfo, DFlash2Weights,
    Proposals, VerifyCost,
};
#[cfg(target_os = "linux")]
use crate::engine::TreeOutcome;
use crate::engine::cache::{Ring, copy_prefix};
use crate::engine::checkpoint;
use crate::engine::prefill;
use crate::engine::rows::{Layout, Run};
use crate::engine::scheduling::DEFAULT_MAX_BATCH;
use crate::engine::{
    CountsSlot, DraftRequest, LoadOptions, PrefixVisitor, Segment, VerifyBlock,
    VisionMode, VisionTower, expect_layout_end,
};
use crate::experts::expert_cache::plan;
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::glimmer::{ARCH, H, STOPS, VOCAB, vision};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::graph_ir::validate::validate_spec_gguf;
use crate::kernels::dflash2 as df;
use crate::kernels::elementwise::scale_softcap_f32;
use crate::kernels::gemma4;
use crate::kernels::glm53::{self, GemvMode, QWeight};
use crate::kernels::inkling2;
use crate::kernels::projection::{ProjectionRows, projection_i8_available};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    sample_f32, samples,
};
use crate::kernels::{Arg, Pos, u32_bytes};
use crate::metal::{
    Buffer, ComputePass, EncodedPass, GpuBuffer, Grid, MetalContext, MslVersion,
    PendingPass,
};
use crate::spec::accept::{use_spec_sampling, validate_copy_drafts};
use crate::spec::control::kept_rows;
#[cfg(target_os = "linux")]
use crate::spec::tree::{TreePolicy, VerifyBudget, VerifyTree, accept_greedy_tree};
use crate::tensor::{DType, Tensor};

const CANONICAL_FF: usize = 19968;
const CANONICAL_Q: usize = 4096;
const CANONICAL_KV: usize = 256;
const CANONICAL_NQ: usize = 32;
const CANONICAL_NKV: usize = 2;
const CANONICAL_HD: usize = 128;
const CANONICAL_LAYERS: usize = 52;
const CANONICAL_WINDOW: usize = 2048;
const CANONICAL_CONTEXT: usize = 1 << 20;

const PREFILL_CHUNK: usize = 512;
const VERIFY: usize = 16;

const EMBED_NORM_EPS: f32 = 1e-5;
const PRE_NORM_EPS: f32 = 1e-5;
const POST_NORM_EPS: f32 = 1e-8;
const QK_NORM_EPS: f32 = 1e-5;
const DEFAULT_ROPE_THETA: f32 = 500_000.0;
const DEFAULT_LOGIT_SCALE: f32 = 0.19611613;
const DEFAULT_LOGIT_SOFTCAP: f32 = 20.0;

const CANONICAL_PARTIAL_ROW: usize =
    CANONICAL_NQ * inkling2::ATTN_SPLIT_MAX_CHUNKS * (CANONICAL_HD + 2);
const CANONICAL_DRAFT_WIDTH: usize = 1024;
const CANONICAL_DRAFT_LAYERS: usize = 5;
const CANONICAL_TARGET: DFlash2TargetInfo = DFlash2TargetInfo {
    hidden_size: H,
    vocab_size: VOCAB,
    valid_vocab_size: VOCAB,
    num_hidden_layers: CANONICAL_LAYERS,
    allow_final_norm_tap: false,
};

const CANONICAL_PERSIST_FORMAT: &str = "glimmer15-f16-v1";

fn load_dflash2(ctx: &MetalContext, path: &Path) -> Result<DFlash2Weights> {
    let cfg = DFlash2Config::from_dir(path, CANONICAL_TARGET)?;
    ensure!(
        cfg.is_v2
            && cfg.num_hidden_layers == CANONICAL_DRAFT_LAYERS
            && cfg.num_attention_heads == CANONICAL_NQ
            && cfg.num_key_value_heads == 8
            && cfg.intermediate_size == CANONICAL_FF
            && cfg.rope_theta == DEFAULT_ROPE_THETA
            && cfg.selector_rank == 256
            && cfg.target_layer_ids == [1, 13, 25, 37, 49]
            && cfg.layer_sliding_window == [Some(CANONICAL_WINDOW); 5]
            && cfg.layer_is_causal == [false; 5]
            && cfg.block_size == VERIFY
            && cfg.mask_token_id == 201818,
        "expected Muse-Glimmer-1.5-30B-assistant"
    );
    DFlash2Weights::load(ctx, path, CANONICAL_TARGET)
}

struct Verification {
    pos: usize,
    draws: Vec<u32>,
    next: usize,
    params: SamplingParams,
    step: usize,
    queued: usize,
    tree_accepted: Option<usize>,
    #[cfg(target_os = "linux")]
    resume_tree: bool,
}

/// Verification after a turn must use the probabilities that produced the
/// saved proposals, along with the same request's penalty counts.
struct SessionSampler {
    sampler: SamplerScratch,
    dists: DraftDists,
    staged: Vec<u32>,
}

impl SessionSampler {
    fn new(ctx: &MetalContext, vocab_size: usize) -> Result<Self> {
        Ok(Self {
            sampler: SamplerScratch::new(ctx, vocab_size)?,
            dists: DraftDists::new(ctx, VERIFY)?,
            staged: Vec::new(),
        })
    }
}

/// GPU scratch for 16-node SpecInfer tree speculation (~256 KB).
#[cfg(target_os = "linux")]
struct TreeScratch {
    tokens: Tensor,
    parents: Tensor,
    depths: Tensor,
    masks: Tensor,
    meta: Tensor,
    path_nodes: Tensor,
    q_pack: Tensor,
    host: Option<VerifyTree>,
}

#[cfg(target_os = "linux")]
impl TreeScratch {
    fn new(ctx: &MetalContext) -> Result<Self> {
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        Ok(Self {
            tokens: u(VERIFY)?,
            parents: u(VERIFY)?,
            depths: u(VERIFY)?,
            masks: u(VERIFY)?,
            meta: u(2)?,
            path_nodes: u(VERIFY)?,
            q_pack: u(VERIFY * inkling2::GLIMMER_TREE_Q_PACK_U32_PER_ROW)?,
            host: None,
        })
    }
}

/// Exact argmax touches no per-request state. Only share a slot's temporary
/// storage when the entire packed tensor has the same stride and draw rule.
#[cfg(target_os = "linux")]
fn greedy_scratch<'a, 'p>(
    requests: impl Iterator<Item = (usize, &'p SamplingParams)>,
    sampler_at: impl Fn(usize) -> Option<&'a SamplerScratch>,
) -> Option<&'a SamplerScratch> {
    let mut first: Option<&SamplerScratch> = None;
    for (slot, params) in requests {
        if samples(params) {
            return None;
        }
        let sampler = sampler_at(slot)?;
        if first.get_or_insert(sampler).vocab() != sampler.vocab() {
            return None;
        }
    }
    first
}

struct LayerSpec {
    q: String,
    k: String,
    v: String,
    gate: String,
    o: String,
    up: String,
    ff_gate: String,
    down: String,
    pre_attn: String,
    post_attn: String,
    q_norm: String,
    k_norm: String,
    pre_ff: String,
    post_ff: String,
    pre_attn_eps: f32,
    post_attn_eps: f32,
    pre_ff_eps: f32,
    post_ff_eps: f32,
    qk_eps: f32,
    is_local: bool,
    has_rope: bool,
    window: usize,
}

struct LayerWeights {
    q: QWeight,
    k: QWeight,
    v: QWeight,
    gate: QWeight,
    o: QWeight,
    up: QWeight,
    ff_gate: QWeight,
    down: QWeight,
    pre_attn: Tensor,
    post_attn: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    pre_ff: Tensor,
    post_ff: Tensor,
    pre_attn_eps: f32,
    post_attn_eps: f32,
    pre_ff_eps: f32,
    post_ff_eps: f32,
    qk_eps: f32,
    is_local: bool,
    has_rope: bool,
    window: usize,
}

impl LayerWeights {
    fn repackable_names(spec: &LayerSpec) -> [&str; 8] {
        [
            &spec.q,
            &spec.k,
            &spec.v,
            &spec.gate,
            &spec.o,
            &spec.up,
            &spec.ff_gate,
            &spec.down,
        ]
    }
}

/// Snapshot of a [`GlimmerGraphState`]'s local sliding-window rings in
/// chronological order. Global KV layers are append-only and prefix-reused.
#[derive(Clone)]
pub(crate) struct GlimmerGraphSnapshot {
    pos: usize,
    rings: Vec<Tensor>,
}

impl GlimmerGraphSnapshot {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn bytes(&self) -> usize {
        self.rings.iter().map(Tensor::byte_len).sum()
    }

    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(snapshot_layout(self.pos, self.rings.iter().cloned()))
    }
}

fn snapshot_layout(
    pos: usize,
    tensors: impl IntoIterator<Item = Tensor>,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec())];
    out.extend(tensors.into_iter().map(|t| Segment::tensor(&t)));
    out
}

/// Per-session F16 KV state for [`GlimmerGraphExec`]. Local layers use a ring
/// of `window + PREFILL_CHUNK` slots; global layers grow linearly up to `max`.
pub(crate) struct GlimmerGraphState {
    pos: usize,
    kv: Vec<[Tensor; 2]>,
    draft: Option<DFlash2State>,
    pending: Option<Verification>,
    local_mask: Vec<bool>,
    window: usize,
    ring_slots: usize,
    kv_dim: usize,
    capacity: usize,
    max: usize,
}

fn alloc_kv_pair(
    ctx: &MetalContext,
    slots: usize,
    kv_dim: usize,
) -> Result<[Tensor; 2]> {
    let alloc = || Tensor::zeros(ctx, &[slots, kv_dim], DType::F16);
    Ok([alloc()?, alloc()?])
}

impl GlimmerGraphState {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.pending = None;
        if let Some(d) = &self.draft {
            d.reset_rng();
        }
        Ok(())
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    pub(crate) fn rollback(&mut self, n: usize) {
        self.pos = self.pos.saturating_sub(n);
    }

    pub(crate) fn bytes(&self) -> usize {
        self.kv.iter().flatten().map(Tensor::byte_len).sum::<usize>()
            + self.draft.as_ref().map_or(0, DFlash2State::bytes)
    }

    #[allow(dead_code)]
    pub(crate) fn has_pending_verification(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn can_snapshot_at(&self) -> bool {
        true
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(tokens <= self.max, "Glimmer context exceeds {} tokens", self.max);
        let cap = tokens.max(self.capacity.saturating_mul(2)).min(self.max);
        for (i, old) in self.kv.iter_mut().enumerate() {
            if self.local_mask[i] {
                continue;
            }
            let new = alloc_kv_pair(ctx, cap, self.kv_dim)?;
            for (dst, src) in new.iter().zip(old.iter()) {
                copy_prefix(src, dst, self.pos * self.kv_dim)?;
            }
            *old = new;
        }
        self.capacity = cap;
        Ok(())
    }

    fn local_ring(&self) -> Ring {
        Ring { window: self.window, slots: self.ring_slots }
    }

    fn window_views(&self, pos: usize) -> Result<Vec<Tensor>> {
        let mut out = Vec::new();
        let plan = self.local_ring();
        for (i, pair) in self.kv.iter().enumerate() {
            if !self.local_mask[i] {
                continue;
            }
            for t in pair {
                for (start, count) in plan.runs(pos) {
                    out.push(t.view(start * self.kv_dim, &[count * self.kv_dim])?);
                }
            }
        }
        for t in self.draft.iter().flat_map(|d| d.k_rings.iter().chain(&d.v_rings)) {
            let slots = t.shape()[0];
            let width = t.numel() / slots;
            let plan = Ring { window: self.window, slots };
            for (start, count) in plan.runs(pos) {
                out.push(t.view(start * width, &[count * width])?);
            }
        }
        Ok(out)
    }

    fn take_snapshot(
        &self,
        ctx: &MetalContext,
        pos: usize,
    ) -> Result<GlimmerGraphSnapshot> {
        let rings = self
            .window_views(pos)?
            .into_iter()
            .map(|t| Tensor::from_bytes(ctx, t.raw_bytes(), t.shape(), t.dtype()))
            .collect::<Result<_>>()?;
        Ok(GlimmerGraphSnapshot { pos, rings })
    }

    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<GlimmerGraphSnapshot> {
        self.take_snapshot(ctx, self.pos)
    }

    pub(crate) fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<GlimmerGraphSnapshot>> {
        if !self.local_ring().holds(self.pos, fed_from, pos, VERIFY) {
            return Ok(None);
        }
        self.take_snapshot(ctx, pos).map(Some)
    }

    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &GlimmerGraphSnapshot,
    ) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot exceeds context");
        let dst = self.window_views(snapshot.pos)?;
        ensure!(dst.len() == snapshot.rings.len(), "incompatible Glimmer snapshot");
        for (a, b) in dst.iter().zip(&snapshot.rings) {
            ensure!(
                a.byte_len() == b.byte_len(),
                "Glimmer snapshot ring length mismatch ({} != {})",
                b.byte_len(),
                a.byte_len()
            );
            a.write_bytes(b.raw_bytes())?;
        }
        self.pos = snapshot.pos;
        self.pending = None;
        Ok(())
    }

    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(snapshot_layout(self.pos, self.window_views(self.pos)?))
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix exceeds source");
        ensure!(
            self.local_mask == from.local_mask && self.kv_dim == from.kv_dim,
            "incompatible Glimmer state geometry"
        );
        self.ensure_capacity(ctx, tokens)?;
        for (i, dst_pair) in self.kv.iter().enumerate() {
            if self.local_mask[i] {
                continue;
            }
            for (dst, src) in dst_pair.iter().zip(&from.kv[i]) {
                copy_prefix(src, dst, tokens * self.kv_dim)?;
            }
        }
        Ok(())
    }

    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "Glimmer prefix {tokens} exceeds written {written}");
        for (i, pair) in self.kv.iter().enumerate() {
            if !self.local_mask[i] {
                for t in pair {
                    visitor.rows(t, 0, tokens, written - tokens, self.kv_dim)?;
                }
            }
        }
        Ok(())
    }
}

/// Reusable activation and attention scratch buffers for [`GlimmerGraphExec`].
pub(crate) struct GlimmerGraphScratch {
    tokens: Tensor,
    next: Tensor,
    verify_logits: Tensor,
    logits: Tensor,
    x: Tensor,
    h: Tensor,
    y: Tensor,
    xb: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    heads: Tensor,
    partial: Tensor,
    q_pack: Tensor,
    up: Tensor,
    ff_gate: Tensor,
    draft: Option<DFlash2Scratch>,
    dequant: Tensor,
    draft_ctrl: Tensor,
    proposals: Tensor,
    probs: Tensor,
    #[cfg(target_os = "linux")]
    tree: TreeScratch,
    soft_buf: Option<Tensor>,
    soft_rows: Option<Tensor>,
}

impl GlimmerGraphScratch {
    pub(crate) fn new(ctx: &MetalContext, exec: &GlimmerGraphExec) -> Result<Self> {
        let f = |n| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let draft = exec
            .draft
            .as_ref()
            .map(|d| {
                DFlash2Scratch::new_with_batch(
                    ctx,
                    &d.config,
                    PREFILL_CHUNK,
                    VERIFY,
                    DEFAULT_MAX_BATCH,
                    None,
                )
            })
            .transpose()?;
        let dq = exec
            .draft
            .as_ref()
            .map_or(1, |d| d.config.dequant_scratch_elems(PREFILL_CHUNK));
        let logits_buf = f(VERIFY * exec.vocab_size)?;
        let partial_len = if exec.canonical {
            let partial_rows = if ctx.matrix_units() { VERIFY } else { PREFILL_CHUNK };
            partial_rows * CANONICAL_PARTIAL_ROW
        } else {
            1
        };
        let q_pack_len = if exec.canonical {
            VERIFY * inkling2::GLIMMER_Q_PACK_U32_PER_ROW
        } else {
            1
        };
        let xb_cols =
            if exec.canonical { exec.ff } else { exec.ff.max(exec.h).max(exec.q_dim) };
        Ok(Self {
            tokens: u(PREFILL_CHUNK)?,
            next: u(2)?,
            logits: logits_buf.view(0, &[exec.vocab_size])?,
            verify_logits: logits_buf,
            x: f(PREFILL_CHUNK * exec.h)?,
            h: f(PREFILL_CHUNK * exec.h)?,
            y: f(PREFILL_CHUNK * exec.h)?,
            xb: Tensor::zeros(ctx, &[PREFILL_CHUNK * xb_cols], DType::BF16)?,
            q: f(PREFILL_CHUNK * exec.q_dim)?,
            k: f(PREFILL_CHUNK * exec.kv_dim)?,
            v: f(PREFILL_CHUNK * exec.kv_dim)?,
            gate: f(PREFILL_CHUNK * exec.q_dim)?,
            heads: f(PREFILL_CHUNK * exec.q_dim)?,
            partial: f(partial_len)?,
            q_pack: u(q_pack_len)?,
            up: f(PREFILL_CHUNK * exec.ff)?,
            ff_gate: f(PREFILL_CHUNK * exec.ff)?,
            draft,
            dequant: Tensor::zeros(ctx, &[dq], DType::BF16)?,
            draft_ctrl: u(crate::kernels::spec::ctrl_words(1))?,
            proposals: u(VERIFY)?,
            probs: f(VERIFY)?,
            #[cfg(target_os = "linux")]
            tree: TreeScratch::new(ctx)?,
            soft_buf: None,
            soft_rows: None,
        })
    }

    pub(crate) fn next_token(&self) -> &Tensor {
        &self.next
    }

    pub(crate) fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn stage_tokens(&self, ids: &[u32], vocab_size: usize) -> Result<()> {
        ensure!(
            ids.iter().all(|&tok| (tok as usize) < vocab_size),
            "invalid Glimmer token id for vocab size {vocab_size}"
        );
        self.tokens.view(0, &[ids.len()])?.write_bytes(bytemuck::cast_slice(ids))
    }

    fn stage_soft(
        &mut self,
        ctx: &MetalContext,
        embs: &[f32],
        rows: &[u32],
        h: usize,
    ) -> Result<()> {
        let n = rows.len();
        ensure!(
            n <= PREFILL_CHUNK,
            "soft token count {n} exceeds prefill chunk {PREFILL_CHUNK}"
        );
        ensure!(
            embs.len() == n * h,
            "soft embeddings len {} != {} * {h}",
            embs.len(),
            n
        );
        if n == 0 {
            return Ok(());
        }
        let need_f32 = PREFILL_CHUNK * h;
        if self.soft_buf.as_ref().is_none_or(|t| t.numel() < need_f32) {
            self.soft_buf = Some(Tensor::uninit(ctx, &[need_f32], DType::F32)?);
        }
        if self.soft_rows.as_ref().is_none_or(|t| t.numel() < PREFILL_CHUNK) {
            self.soft_rows = Some(Tensor::uninit(ctx, &[PREFILL_CHUNK], DType::U32)?);
        }
        if let Some(buf) = self.soft_buf.as_ref() {
            buf.view(0, &[n * h])?.write_bytes(bytemuck::cast_slice(embs))?;
        }
        if let Some(buf) = self.soft_rows.as_ref() {
            buf.view(0, &[n])?.write_bytes(bytemuck::cast_slice(rows))?;
        }
        Ok(())
    }

    fn soft_tensors(&self, n: usize) -> Option<(&Tensor, &Tensor, usize)> {
        if n == 0 {
            return None;
        }
        Some((self.soft_buf.as_ref()?, self.soft_rows.as_ref()?, n))
    }
}

/// Scratch buffers and per-session samplers for batched decode and speculative
/// verification through [`GlimmerGraphExec`].
pub(crate) struct GlimmerGraphBatchScratch {
    scratch: GlimmerGraphScratch,
    draws: Tensor,
    sampling: SessionSampler,
    sessions: Vec<SessionSampler>,
}

impl GlimmerGraphBatchScratch {
    pub(crate) fn new(ctx: &MetalContext, exec: &GlimmerGraphExec) -> Result<Self> {
        Ok(Self {
            scratch: GlimmerGraphScratch::new(ctx, exec)?,
            draws: Tensor::zeros(ctx, &[VERIFY], DType::U32)?,
            sampling: SessionSampler::new(ctx, exec.vocab_size)?,
            sessions: Vec::new(),
        })
    }

    pub(crate) fn scratch(&self) -> &GlimmerGraphScratch {
        &self.scratch
    }

    pub(crate) fn scratch_mut(&mut self) -> &mut GlimmerGraphScratch {
        &mut self.scratch
    }

    pub(crate) fn buffers(&self) -> crate::engine::rows::Buffers<'_> {
        crate::engine::rows::Buffers {
            tokens: &self.scratch.tokens,
            logits: &self.scratch.verify_logits,
            draws: &self.draws,
        }
    }

    pub(crate) fn begin_request(&self) {
        self.sampling.sampler.reset_counts();
    }

    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.sampling.sampler
    }

    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.sessions.get(slot).map(|s| &s.sampler)
    }

    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        vocab_size: usize,
        count: usize,
    ) -> Result<()> {
        crate::engine::scheduling::resize_slots(&mut self.sessions, count, || {
            SessionSampler::new(ctx, vocab_size)
        })
    }

    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        exec: &GlimmerGraphExec,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        if let CountsSlot::Batch(i) = to
            && self.sampler_at(i).is_none()
            && i < exec.max_batch_rows()
        {
            self.resize_session_slots(ctx, exec.vocab_size, i + 1)?;
        }
        crate::engine::scheduling::swap_session_sampler(
            &mut self.sampling,
            &mut self.sessions,
            from,
            to,
        )
    }
}

/// Standalone Graph IR executor for Muse Glimmer GGUF checkpoints.
pub(crate) struct GlimmerGraphExec {
    layers: Vec<LayerWeights>,
    embed: QWeight,
    output: QWeight,
    norm: Tensor,
    buffers: Vec<Buffer>,
    vision: Option<vision::GlimmerVision>,
    draft: Option<DFlash2Weights>,
    draft_gate: bool,
    queue_draft: bool,
    vocab_size: usize,
    h: usize,
    ff: usize,
    q_dim: usize,
    kv_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    window: usize,
    ring_slots: usize,
    max_seq: usize,
    eos_token_ids: Vec<u32>,
    logit_scale: f32,
    logit_softcap: Option<f32>,
    final_norm_eps: f32,
    num_local: usize,
    num_global: usize,
    local_mask: Vec<bool>,
    /// True when the spec matches the canonical Muse Glimmer Vulkan ABI
    /// (`H = 6656`, `nq = 32`, `nkv = 2`, `head_dim = 128`, `window = 2048` on
    /// local layers, `rope_theta = 500_000.0`, pre-norms `1e-5`, post-norms
    /// `1e-8`, QK-norms `1e-5`).
    canonical: bool,
    /// True when `canonical` holds and final logits match `glimmer_logits`
    /// (`scale = 0.19611613`, `softcap = 20.0`).
    canonical_logits: bool,
    /// Original GGUF embedding bytes if `embed` cannot run on `gemma4::embed`
    /// (only populated for non-canonical compact tests using F32 or unaligned H).
    embed_host: Option<(GgmlType, usize, Vec<u8>)>,
    /// True when all projection weights can run through `glm53` GPU kernels.
    gpu_projections: bool,
    limit: Option<u64>,
    reserve: Option<u64>,
}

/// Fits Glimmer's context length and session reserve under `limit`,
/// accounting for both Vulkan allocations (`vulkan_bytes`) and non-Vulkan
/// resident allocations (`extra_resident_bytes`), matching
/// `crate::glimmer::engine::fit_context_for_limit`.
#[allow(clippy::too_many_arguments)]
fn fit_context_for_limit(
    limit: u64,
    vulkan_bytes: usize,
    extra_resident_bytes: usize,
    scratch: u64,
    base_session: u64,
    bytes_per_token: usize,
    kv_dim: usize,
    max_seq: usize,
) -> Result<(usize, u64)> {
    let fixed = (vulkan_bytes as u64)
        .saturating_add(extra_resident_bytes as u64)
        .saturating_add(scratch)
        .saturating_add(base_session);
    // Grow one global K/V pair at a time. Reserve its old allocation
    // until the copy finishes as well as the verifier's lookahead.
    let peak = (bytes_per_token + 4 * kv_dim) as u64;
    ensure!(peak > 0, "Glimmer fit_context requires at least one global KV layer");
    let capacity = (limit.saturating_sub(fixed) / peak) as usize;
    let context = capacity.saturating_sub(VERIFY).min(max_seq);
    ensure!(
        context >= 512,
        "Glimmer weights, scratch and one session exceed the memory limit"
    );
    let reserve = base_session + (context + VERIFY).min(max_seq) as u64 * peak;
    Ok((context, reserve))
}

/// Selects projection weights to repack at load time and computes the net
/// steady-state byte increase (`repacked_bytes - raw_bytes`) over the raw GGUF.
///
/// `Q4_K` repacking is gated per projection group: a group is repacked only if
/// every member is an eligible `Q4_K` tensor (same `cols`, `cols >= 256`,
/// `cols % 256 == 0`, fits signed 32-bit `uvec2` indices). Mixed-quant groups
/// (e.g. `Q4_K_M` where `attn_v` is `Q6_K`) are left raw so prefill never
/// falls through `can_use_i8_q4_k_repacked` into `glm53::gemm` with a
/// partially-repacked group.
fn select_repack_tensors(
    lookup: impl Fn(&str) -> Option<(GgmlType, usize, usize, u64)>,
    layer_specs: &[LayerSpec],
    lm_head_name: &str,
    embed_name: &str,
    repack_q8: bool,
    repack_q4k: bool,
) -> (HashSet<String>, u64) {
    let mut repack_names = HashSet::new();
    let mut extra_bytes: u64 = 0;
    let mut consider_group = |names: &[&str]| {
        if repack_q4k {
            let mut group_cols: Option<usize> = None;
            let mut entries = Vec::with_capacity(names.len());
            let mut all_q4k = !names.is_empty();
            for &name in names {
                if name == embed_name {
                    all_q4k = false;
                    break;
                }
                let Some((ty, rows, cols, raw_bytes)) = lookup(name) else {
                    all_q4k = false;
                    break;
                };
                if ty != GgmlType::Q4K
                    || cols < 256
                    || !cols.is_multiple_of(256)
                    || group_cols.is_some_and(|c| c != cols)
                    || !crate::kernels::linear::repacked_q4_k_fits_i32(rows, cols)
                {
                    all_q4k = false;
                    break;
                }
                let Ok(rep_bytes) = glm53::repack_q4_k_nax_tile_bytes(cols, rows)
                else {
                    all_q4k = false;
                    break;
                };
                group_cols = Some(cols);
                entries.push((name, rep_bytes as u64, raw_bytes));
            }
            if all_q4k {
                for (name, rep_bytes, raw_bytes) in entries {
                    if repack_names.insert(name.to_owned()) {
                        extra_bytes = extra_bytes
                            .saturating_add(rep_bytes.saturating_sub(raw_bytes));
                    }
                }
                return;
            }
        }
        if repack_q8 {
            for &name in names {
                if name == embed_name {
                    continue;
                }
                let Some((ty, rows, cols, raw_bytes)) = lookup(name) else {
                    continue;
                };
                if ty == GgmlType::Q8_0
                    && cols >= 32
                    && cols.is_multiple_of(32)
                    && let Ok(rep_bytes) = glm53::repack_q8_0_nax_tile_bytes(cols, rows)
                    && repack_names.insert(name.to_owned())
                {
                    extra_bytes = extra_bytes
                        .saturating_add((rep_bytes as u64).saturating_sub(raw_bytes));
                }
            }
        }
    };
    for ls in layer_specs {
        consider_group(&[&ls.q, &ls.k, &ls.v, &ls.gate]);
        consider_group(&[&ls.o]);
        consider_group(&[&ls.ff_gate, &ls.up]);
        consider_group(&[&ls.down]);
    }
    consider_group(&[lm_head_name]);
    (repack_names, extra_bytes)
}

fn supported_canonical_weight(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Bf16
    )
}

fn resolve_weight_name(gguf: &Gguf, raw: &str) -> Result<String> {
    if gguf.require(raw).is_ok() {
        return Ok(raw.to_owned());
    }
    let with_suffix = format!("{}.weight", strip_weight_suffix(raw));
    ensure!(
        gguf.require(&with_suffix).is_ok(),
        "GGUF is missing tensor {raw:?} (also tried {with_suffix:?})"
    );
    Ok(with_suffix)
}

fn parse_layer_spec(
    spec: &ModelGraphSpec,
    gguf: &Gguf,
    layer_idx: usize,
) -> Result<LayerSpec> {
    let tpl_name = spec.layer_schedule.get(layer_idx).with_context(|| {
        format!("missing layer_schedule entry for layer {layer_idx}")
    })?;
    let ops = spec
        .layer_templates
        .get(tpl_name)
        .with_context(|| format!("unknown layer template {tpl_name:?}"))?;

    let expand =
        |name: &str| resolve_weight_name(gguf, &expand_layer_template(name, layer_idx));
    let is_glimmer_arch = spec.arch_family == ARCH;
    let norm_post_eps = |eps: f32| {
        if is_glimmer_arch && (eps - PRE_NORM_EPS).abs() < 1e-9 {
            POST_NORM_EPS
        } else {
            eps
        }
    };

    let mut pre_attn = None;
    let mut pre_attn_eps = spec.dims.rms_norm_eps;
    let mut post_attn = None;
    let mut post_attn_eps = POST_NORM_EPS;
    let mut pre_ff = None;
    let mut pre_ff_eps = spec.dims.rms_norm_eps;
    let mut post_ff = None;
    let mut post_ff_eps = POST_NORM_EPS;
    let mut q_norm = None;
    let mut k_norm = None;
    let mut qk_eps = spec.dims.rms_norm_eps;

    let mut linears_by_out: HashMap<&str, &str> = HashMap::new();
    let mut attn_q = None;
    let mut attn_k = None;
    let mut attn_v = None;
    let mut attn_gate_name = None;
    let mut attn_out_name = None;
    let mut attn_gate = None;
    let mut attn_o = None;
    let mut is_local = false;
    let mut window = 0usize;
    let mut has_rope = false;

    let mut silu_gate_name = None;
    let mut silu_up_name = None;
    let mut silu_out_name = None;
    let mut ffn_down = None;

    let mut seen_attn = false;
    let mut seen_attn_add = false;
    let mut seen_silu = false;

    for op in ops {
        match op {
            GraphOp::RmsNorm { input, output, weight, eps, zero_centered } => {
                ensure!(
                    !zero_centered,
                    "GlimmerGraphExec does not support zero-centered RMSNorm on layer {layer_idx}"
                );
                let w = expand(weight)?;
                if !seen_attn && input == "x" {
                    pre_attn = Some(w);
                    pre_attn_eps = *eps;
                } else if seen_attn
                    && !seen_attn_add
                    && Some(input.as_str()) == attn_out_name
                {
                    post_attn = Some(w);
                    post_attn_eps = norm_post_eps(*eps);
                } else if seen_attn_add && !seen_silu && input == "x" {
                    pre_ff = Some(w);
                    pre_ff_eps = *eps;
                } else if seen_silu && output != "h" {
                    post_ff = Some(w);
                    post_ff_eps = norm_post_eps(*eps);
                }
            }
            GraphOp::Linear { input, output, weight, bias, .. } => {
                ensure!(
                    bias.is_none(),
                    "GlimmerGraphExec does not support biased linear op {weight:?} on layer {layer_idx}"
                );
                linears_by_out.insert(output.as_str(), weight.as_str());
                if seen_attn && !seen_attn_add && attn_o.is_none() {
                    attn_o = Some(expand(weight)?);
                    attn_out_name = Some(output.as_str());
                } else if seen_silu
                    && silu_out_name == Some(input.as_str())
                    && ffn_down.is_none()
                {
                    ffn_down = Some(expand(weight)?);
                }
            }
            GraphOp::QkNorm { q_weight, k_weight, eps, zero_centered, .. } => {
                ensure!(
                    !zero_centered,
                    "GlimmerGraphExec does not support zero-centered QK-norm on layer {layer_idx}"
                );
                q_norm = Some(expand(q_weight)?);
                k_norm = Some(expand(k_weight)?);
                qk_eps = *eps;
            }
            GraphOp::Rope { .. } => {
                has_rope = true;
            }
            GraphOp::GqaAttention {
                q,
                k,
                v,
                gate,
                sliding_window,
                logit_softcap,
                kv_source_layer,
                ..
            } => {
                ensure!(
                    kv_source_layer.is_none(),
                    "GlimmerGraphExec does not support shared KV layers on layer {layer_idx}"
                );
                ensure!(
                    logit_softcap.is_none(),
                    "GlimmerGraphExec does not support attention logit softcap on layer {layer_idx}"
                );
                seen_attn = true;
                attn_q =
                    linears_by_out.get(q.as_str()).map(|w| expand(w)).transpose()?;
                attn_k =
                    linears_by_out.get(k.as_str()).map(|w| expand(w)).transpose()?;
                attn_v =
                    linears_by_out.get(v.as_str()).map(|w| expand(w)).transpose()?;
                if let Some(g) = gate.as_deref() {
                    attn_gate_name = Some(g);
                    attn_gate = linears_by_out.get(g).map(|w| expand(w)).transpose()?;
                }
                if let Some(win) = sliding_window {
                    is_local = true;
                    window = *win;
                }
            }
            GraphOp::SiluMul { gate, up, output } => {
                seen_silu = true;
                silu_gate_name = Some(gate.as_str());
                silu_up_name = Some(up.as_str());
                silu_out_name = Some(output.as_str());
            }
            GraphOp::Add { .. } => {
                if seen_attn && !seen_attn_add {
                    seen_attn_add = true;
                }
            }
            other => {
                bail!("unsupported op {other:?} in GlimmerGraphExec layer {layer_idx}");
            }
        }
    }

    ensure!(
        attn_gate_name.is_some(),
        "GlimmerGraphExec layer {layer_idx} requires output-gated GqaAttention"
    );
    let ff_gate = silu_gate_name
        .and_then(|n| linears_by_out.get(n))
        .map(|w| expand(w))
        .transpose()?
        .with_context(|| format!("layer {layer_idx} missing ffn_gate projection"))?;
    let up = silu_up_name
        .and_then(|n| linears_by_out.get(n))
        .map(|w| expand(w))
        .transpose()?
        .with_context(|| format!("layer {layer_idx} missing ffn_up projection"))?;

    Ok(LayerSpec {
        q: attn_q.with_context(|| format!("layer {layer_idx} missing attn_q"))?,
        k: attn_k.with_context(|| format!("layer {layer_idx} missing attn_k"))?,
        v: attn_v.with_context(|| format!("layer {layer_idx} missing attn_v"))?,
        gate: attn_gate
            .with_context(|| format!("layer {layer_idx} missing attn_gate"))?,
        o: attn_o.with_context(|| format!("layer {layer_idx} missing attn_output"))?,
        up,
        ff_gate,
        down: ffn_down
            .with_context(|| format!("layer {layer_idx} missing ffn_down"))?,
        pre_attn: pre_attn
            .with_context(|| format!("layer {layer_idx} missing attn_norm"))?,
        post_attn: post_attn.with_context(|| {
            format!("layer {layer_idx} missing post_attention_norm")
        })?,
        q_norm: q_norm
            .with_context(|| format!("layer {layer_idx} missing attn_q_norm"))?,
        k_norm: k_norm
            .with_context(|| format!("layer {layer_idx} missing attn_k_norm"))?,
        pre_ff: pre_ff
            .with_context(|| format!("layer {layer_idx} missing ffn_norm"))?,
        post_ff: post_ff
            .with_context(|| format!("layer {layer_idx} missing post_ffw_norm"))?,
        pre_attn_eps,
        post_attn_eps,
        pre_ff_eps,
        post_ff_eps,
        qk_eps,
        is_local,
        has_rope,
        window,
    })
}

impl GlimmerGraphExec {
    /// Loads a validated Muse Glimmer [`ModelGraphSpec`] from an open GGUF,
    /// enabling `Q8_0` / `Q4_K` NAX 16x32 tile repacking when `LILY_REPACK_Q8=1`
    /// or `LILY_REPACK_Q4K=1`.
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// Loads a validated Muse Glimmer [`ModelGraphSpec`] from an open GGUF
    /// with explicit `repack_q8` control (also honoring `LILY_REPACK_Q8=1`).
    #[allow(dead_code)]
    pub(crate) fn load_gguf_with_repack(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        repack_q8: bool,
    ) -> Result<Self> {
        let options = LoadOptions { repack_q8, ..LoadOptions::default() };
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &options)
    }

    /// Loads a validated Muse Glimmer [`ModelGraphSpec`] from an open GGUF
    /// using full [`LoadOptions`] (including `repack_q8`, `repack_q4k`, and
    /// optional DFlash2 assistant loading when `options.mtp_drafts > 0`).
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            options.mmproj.is_none() || options.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        let validated = validate_spec_gguf(spec, gguf).map_err(|report| {
            anyhow::anyhow!(
                "invalid Muse Glimmer graph spec: {}",
                report.to_repair_prompt()
            )
        })?;
        let spec = &validated.spec;
        let d = &spec.dims;
        ensure!(d.num_layers > 0, "GlimmerGraphExec requires at least 1 layer");
        ensure!(
            d.num_key_value_heads > 0
                && d.num_attention_heads.is_multiple_of(d.num_key_value_heads),
            "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
            d.num_attention_heads,
            d.num_key_value_heads
        );

        let embed_name = resolve_weight_name(gguf, &spec.embeddings.embed_tokens)?;
        let norm_name = resolve_weight_name(gguf, &spec.embeddings.final_norm)?;
        let lm_head_name = if d.tie_word_embeddings || spec.embeddings.lm_head.is_none()
        {
            embed_name.clone()
        } else {
            resolve_weight_name(
                gguf,
                spec.embeddings.lm_head.as_deref().expect("checked is_some"),
            )?
        };
        ensure!(
            !spec.embeddings.final_norm_zero_centered,
            "GlimmerGraphExec does not support zero-centered final norm"
        );

        let mut layer_specs = Vec::with_capacity(d.num_layers);
        for i in 0..d.num_layers {
            layer_specs.push(parse_layer_spec(spec, gguf, i)?);
        }

        let window = layer_specs
            .iter()
            .filter(|l| l.is_local)
            .map(|l| l.window)
            .max()
            .unwrap_or(0);
        ensure!(
            layer_specs.iter().filter(|l| l.is_local).all(|l| l.window == window),
            "GlimmerGraphExec requires a uniform sliding window across local layers"
        );

        let q_dim = d.num_attention_heads * d.head_dim;
        let kv_dim = d.num_key_value_heads * d.head_dim;
        let logit_scale = spec.embeddings.logit_scale.unwrap_or(DEFAULT_LOGIT_SCALE);
        let logit_softcap = spec.embeddings.logit_softcap;

        let canonical = d.hidden_size == H
            && d.intermediate_size == CANONICAL_FF
            && q_dim == CANONICAL_Q
            && kv_dim == CANONICAL_KV
            && d.num_attention_heads == CANONICAL_NQ
            && d.num_key_value_heads == CANONICAL_NKV
            && d.head_dim == CANONICAL_HD
            && (spec.rope.theta - DEFAULT_ROPE_THETA).abs() < 1e-2
            && layer_specs.iter().all(|l| {
                l.has_rope == l.is_local
                    && (!l.is_local || l.window == CANONICAL_WINDOW)
                    && (l.pre_attn_eps - PRE_NORM_EPS).abs() < 1e-9
                    && (l.pre_ff_eps - PRE_NORM_EPS).abs() < 1e-9
                    && (l.qk_eps - QK_NORM_EPS).abs() < 1e-9
                    && (l.post_attn_eps - POST_NORM_EPS).abs() < 1e-12
                    && (l.post_ff_eps - POST_NORM_EPS).abs() < 1e-12
            });
        let canonical_logits = canonical
            && (logit_scale - DEFAULT_LOGIT_SCALE).abs() < 1e-6
            && logit_softcap.is_some_and(|c| (c - DEFAULT_LOGIT_SOFTCAP).abs() < 1e-6);

        if canonical {
            for name in [&embed_name, &lm_head_name] {
                let t = gguf.require(name)?;
                ensure!(
                    supported_canonical_weight(t.ty),
                    "expected {name} in {{Q4K, Q5K, Q6K, Q8_0, Bf16}}, got {:?}",
                    t.ty
                );
            }
            for ls in &layer_specs {
                for name in LayerWeights::repackable_names(ls) {
                    let t = gguf.require(name)?;
                    ensure!(
                        supported_canonical_weight(t.ty),
                        "expected {name} in {{Q4K, Q5K, Q6K, Q8_0, Bf16}}, got {:?}",
                        t.ty
                    );
                }
            }
        }

        let (repack_names, repack_extra_bytes) =
            if cfg!(target_os = "linux") && ctx.matrix_units() {
                let repack_q8 = glm53::repack_q8_enabled(options.repack_q8);
                let repack_q4k = glm53::repack_q4k_enabled(options.repack_q4k)
                    && projection_i8_available(ctx);
                if repack_q8 || repack_q4k {
                    select_repack_tensors(
                        |name| {
                            gguf.require(name)
                                .ok()
                                .map(|t| (t.ty, t.rows(), t.row_len(), t.bytes))
                        },
                        &layer_specs,
                        &lm_head_name,
                        &embed_name,
                        repack_q8,
                        repack_q4k,
                    )
                } else {
                    (HashSet::new(), 0)
                }
            } else {
                (HashSet::new(), 0)
            };

        let mmproj_path = if options.vision != VisionMode::Off {
            match options.mmproj.as_ref() {
                Some(p) => Some(p.clone()),
                None => vision::find_mmproj_beside(&gguf.path, d.hidden_size)?,
            }
        } else {
            None
        };
        let limit = plan::memory_limit_with_extra(
            ctx,
            &gguf.path,
            options.memory_limit,
            mmproj_path.as_deref(),
            repack_extra_bytes,
        );
        let mmproj_len = mmproj_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .unwrap_or(0);
        ensure!(
            limit.is_none_or(|n| {
                n >= gguf
                    .file_len
                    .saturating_add(mmproj_len)
                    .saturating_add(repack_extra_bytes)
            }),
            "Glimmer weights alone exceed memory limit"
        );

        let mapped = if repack_names.is_empty() {
            Mapped::map(ctx, gguf)?
        } else {
            Mapped::map_only(ctx, gguf, |t| !repack_names.contains(t.name.as_str()))?
        };
        let mut buffers = mapped.buffers();
        let mut repacked: HashMap<String, QWeight> =
            HashMap::with_capacity(repack_names.len());
        if !repack_names.is_empty() {
            let t0 = std::time::Instant::now();
            let mut total_bytes: u64 = 0;
            // Repack in 4-layer chunks (~2 GiB temporary mapping peak) into
            // 512-byte-aligned contiguous slabs (steady-state memory matches
            // raw Q8_0 for Q8_0 tiles, and adds ~11% per repacked Q4_K tensor).
            let mut batches: Vec<Vec<String>> = Vec::new();
            for chunk in layer_specs.chunks(4) {
                let mut names = Vec::new();
                for ls in chunk {
                    for name in LayerWeights::repackable_names(ls) {
                        if repack_names.contains(name) {
                            names.push(name.to_owned());
                        }
                    }
                }
                if !names.is_empty() {
                    batches.push(names);
                }
            }
            if repack_names.contains(&lm_head_name) {
                batches.push(vec![lm_head_name.clone()]);
            }
            for batch in batches {
                let batch_set: HashSet<&str> =
                    batch.iter().map(String::as_str).collect();
                let tmp = Mapped::map_only(ctx, gguf, |t| {
                    batch_set.contains(t.name.as_str())
                })?;
                let mut plan = Vec::with_capacity(batch.len());
                let mut slab_bytes = 0usize;
                for name in &batch {
                    let src = tmp.q(name)?;
                    let bytes = match src.ty {
                        GgmlType::Q8_0 => {
                            glm53::repack_q8_0_nax_tile_bytes(src.cols, src.rows)?
                        }
                        GgmlType::Q4K => {
                            glm53::repack_q4_k_nax_tile_bytes(src.cols, src.rows)?
                        }
                        other => {
                            bail!("repack selected non-quantized type {other:?}")
                        }
                    };
                    let off = slab_bytes.next_multiple_of(512);
                    slab_bytes = off + bytes;
                    plan.push((name.clone(), src, off, bytes));
                }
                let slab_buf = ctx.new_buffer_uninit(slab_bytes)?;
                let slab_t =
                    Tensor::from_buffer(slab_buf.clone(), &[slab_bytes], DType::I8)?;
                let pass = ctx.begin_concurrent()?;
                let mut out_batch = Vec::with_capacity(plan.len());
                for (name, src, off, bytes) in plan {
                    let view = slab_t.view(off, &[bytes])?;
                    let dst = match src.ty {
                        GgmlType::Q8_0 => {
                            glm53::repack_q8_0_nax_tile_into(ctx, &pass, &src, view)?
                        }
                        GgmlType::Q4K => {
                            glm53::repack_q4_k_nax_tile_into(ctx, &pass, &src, view)?
                        }
                        other => {
                            bail!("repack selected non-quantized type {other:?}")
                        }
                    };
                    total_bytes += bytes as u64;
                    out_batch.push((name, dst));
                }
                pass.commit_wait()?;
                drop(tmp);
                buffers.push(slab_buf);
                for (name, dst) in out_batch {
                    repacked.insert(name, dst);
                }
            }
            eprintln!(
                "glimmer_exec: repacked {} tensors ({:.2} GiB) into NAX 16x32 tiles in {:.2}s",
                repacked.len(),
                total_bytes as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }

        let mut take_q = |name: &str| -> Result<QWeight> {
            if let Some(w) = repacked.remove(name) { Ok(w) } else { mapped.q(name) }
        };

        let mut layers = Vec::with_capacity(layer_specs.len());
        let mut local_mask = Vec::with_capacity(layer_specs.len());
        for ls in &layer_specs {
            local_mask.push(ls.is_local);
            layers.push(LayerWeights {
                q: take_q(&ls.q)?,
                k: take_q(&ls.k)?,
                v: take_q(&ls.v)?,
                gate: take_q(&ls.gate)?,
                o: take_q(&ls.o)?,
                up: take_q(&ls.up)?,
                ff_gate: take_q(&ls.ff_gate)?,
                down: take_q(&ls.down)?,
                pre_attn: mapped.f32(&ls.pre_attn)?,
                post_attn: mapped.f32(&ls.post_attn)?,
                q_norm: mapped.f32(&ls.q_norm)?,
                k_norm: mapped.f32(&ls.k_norm)?,
                pre_ff: mapped.f32(&ls.pre_ff)?,
                post_ff: mapped.f32(&ls.post_ff)?,
                pre_attn_eps: ls.pre_attn_eps,
                post_attn_eps: ls.post_attn_eps,
                pre_ff_eps: ls.pre_ff_eps,
                post_ff_eps: ls.post_ff_eps,
                qk_eps: ls.qk_eps,
                is_local: ls.is_local,
                has_rope: ls.has_rope,
                window: ls.window,
            });
        }

        let embed = mapped.q(&embed_name)?;
        let output = if lm_head_name == embed_name {
            embed.clone()
        } else {
            take_q(&lm_head_name)?
        };
        let norm = mapped.f32(&norm_name)?;

        let embed_gpu_ok = d.hidden_size.is_multiple_of(32)
            && matches!(
                embed.ty,
                GgmlType::Q8_0
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Q4K
                    | GgmlType::Bf16
            );
        let embed_host = if embed_gpu_ok {
            None
        } else {
            let info = gguf.require(&embed_name)?;
            let raw = gguf.read_bytes(info.offset, info.bytes as usize)?;
            Some((info.ty, info.row_len(), raw))
        };

        let gpu_projections = layers.iter().all(|l| {
            [&l.q, &l.k, &l.v, &l.gate, &l.o, &l.up, &l.ff_gate, &l.down]
                .into_iter()
                .all(|w| w.cols.is_multiple_of(32) && supported_canonical_weight(w.ty))
        }) && output.cols.is_multiple_of(32)
            && supported_canonical_weight(output.ty);

        let num_local = local_mask.iter().filter(|&&l| l).count();
        let num_global = local_mask.len() - num_local;
        let ring_slots = if window > 0 { window + PREFILL_CHUNK } else { 0 };
        let spec_max = d.max_position_embeddings.max(1);
        let clamped_max = if canonical {
            max_seq.clamp(1, spec_max.min(CANONICAL_CONTEXT))
        } else {
            max_seq.clamp(1, spec_max)
        };
        let eos_token_ids = if d.eos_token_ids.is_empty() {
            STOPS.to_vec()
        } else {
            d.eos_token_ids.clone()
        };

        let vision = mmproj_path
            .as_deref()
            .map(|p| {
                vision::GlimmerVision::load(ctx, p, d.hidden_size)
                    .with_context(|| format!("loading Glimmer mmproj {}", p.display()))
            })
            .transpose()?;

        let draft = if options.mtp_drafts > 0 {
            let explicit = options.dflash2.clone();
            let path = explicit.or_else(|| {
                (canonical && layers.len() == CANONICAL_LAYERS && d.vocab_size == VOCAB)
                    .then(crate::dflash2::dflash2_dir_from_env)
                    .flatten()
            });
            if let Some(path) = path {
                ensure!(
                    canonical
                        && layers.len() == CANONICAL_LAYERS
                        && d.vocab_size == VOCAB,
                    "DFlash2 assistant requires canonical Muse Glimmer 1.5 30B geometry"
                );
                Some(load_dflash2(ctx, &path)?)
            } else {
                None
            }
        } else {
            None
        };

        let mut model = Self {
            layers,
            embed,
            output,
            norm,
            buffers,
            vision,
            draft,
            draft_gate: crate::dflash2::draft_gate_env(),
            queue_draft: std::env::var("LILY_GLIMMER_QUEUE_DRAFT").as_deref()
                == Ok("1"),
            vocab_size: d.vocab_size,
            h: d.hidden_size,
            ff: d.intermediate_size,
            q_dim,
            kv_dim,
            num_q_heads: d.num_attention_heads,
            num_kv_heads: d.num_key_value_heads,
            head_dim: d.head_dim,
            rope_theta: spec.rope.theta,
            window,
            ring_slots,
            max_seq: clamped_max,
            eos_token_ids,
            logit_scale,
            logit_softcap,
            final_norm_eps: d.rms_norm_eps,
            num_local,
            num_global,
            local_mask,
            canonical,
            canonical_logits,
            embed_host,
            gpu_projections,
            limit: None,
            reserve: None,
        };
        if let Some(limit) = limit {
            let checkpoints = options.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let base_session =
                model.session_cost(0, checkpoints.saturating_mul(model.window));
            let fit_for_model = |m: &Self| -> Result<(usize, u64)> {
                let before = ctx.current_allocated();
                ensure!(
                    (before as u64) < limit,
                    "Glimmer weights alone exceed memory limit"
                );
                let scratch = plan::scratch_bytes(ctx, before, || {
                    GlimmerGraphScratch::new(ctx, m)
                })?;
                fit_context_for_limit(
                    limit,
                    before,
                    m.ane_non_vulkan_bytes(),
                    scratch,
                    base_session,
                    m.bytes_per_token(),
                    m.kv_dim,
                    m.max_seq,
                )
            };
            let (context, reserve) = match fit_for_model(&model) {
                Ok(fit) => fit,
                Err(e)
                    if model
                        .vision
                        .as_ref()
                        .is_some_and(vision::GlimmerVision::has_auto_ane) =>
                {
                    eprintln!(
                        "glimmer_ane_vision: dropping auto-enabled ANE programs ({e:#}) and retrying fit on GPU"
                    );
                    if let Some(v) = model.vision.as_mut() {
                        v.drop_ane();
                    }
                    fit_for_model(&model)?
                }
                Err(e) => return Err(e),
            };
            model.max_seq = context;
            model.limit = Some(limit);
            model.reserve = Some(reserve);
        }
        Ok(model)
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub(crate) fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_ids.clone()
    }

    pub(crate) fn prefill_chunk_tokens(&self) -> usize {
        PREFILL_CHUNK
    }

    pub(crate) fn kv_format_name(&self) -> &'static str {
        "f16"
    }

    pub(crate) fn is_canonical(&self) -> bool {
        self.canonical
    }

    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        self.vision.as_ref().map_or(0, vision::GlimmerVision::ane_non_vulkan_bytes)
    }

    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        let mut out: Vec<&GpuBuffer> =
            self.buffers.iter().map(std::rc::Rc::as_ref).collect();
        if let Some(v) = &self.vision {
            out.extend(v.weight_buffers().iter().map(std::rc::Rc::as_ref));
        }
        if let Some(d) = &self.draft {
            out.extend(d.buffers.iter().map(std::rc::Rc::as_ref));
        }
        out
    }

    pub(crate) fn owned_weight_buffers(&self) -> Vec<Buffer> {
        let mut out = self.buffers.clone();
        if let Some(v) = &self.vision {
            out.extend_from_slice(v.weight_buffers());
        }
        if let Some(d) = &self.draft {
            out.extend_from_slice(&d.buffers);
        }
        out
    }

    #[allow(dead_code)]
    pub(crate) fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    #[allow(dead_code)]
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.limit
    }

    #[allow(dead_code)]
    pub(crate) fn acquire_reserve(&self) -> Option<u64> {
        self.reserve
    }

    pub(crate) fn bytes_per_token(&self) -> usize {
        self.num_global * 4 * self.kv_dim
    }

    fn session_cost(&self, capacity: usize, checkpoint_rows: usize) -> u64 {
        let local = (self.num_local * 4 * self.kv_dim) as u64;
        let draft = if self.draft.is_some() {
            (CANONICAL_DRAFT_LAYERS * 4 * CANONICAL_DRAFT_WIDTH) as u64
        } else {
            0
        };
        let draft_slots = self.draft.as_ref().map_or(0, |d| d.config.ring_slots as u64);
        (capacity as u64)
            .saturating_mul(self.bytes_per_token() as u64)
            .saturating_add(local.saturating_mul(self.ring_slots as u64))
            .saturating_add(draft.saturating_mul(draft_slots))
            .saturating_add((checkpoint_rows as u64).saturating_mul(local + draft))
    }

    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        self.session_cost(
            capacity,
            checkpoints.saturating_mul(capacity.min(self.window)),
        ) as usize
    }

    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(max_seq, 0)
    }

    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        if self.draft.is_some() || self.limit.is_some() {
            return 0;
        }
        let cap_limit = if self.canonical {
            self.max_seq.saturating_add(VERIFY).min(CANONICAL_CONTEXT)
        } else {
            self.max_seq
        };
        let cap = max_seq.saturating_add(VERIFY).saturating_mul(2).min(cap_limit);
        (self.session_cost(cap, checkpoints.saturating_mul(self.window)) as usize)
            .saturating_add(cap.saturating_mul(4 * self.kv_dim))
    }

    pub(crate) fn max_batch_rows(&self) -> usize {
        // A fitted load has reserved just one live session.
        if !self.canonical || self.limit.is_some() || self.reserve.is_some() {
            0
        } else {
            VERIFY.min(DEFAULT_MAX_BATCH)
        }
    }

    pub(crate) fn supports_speculation_turns(&self) -> bool {
        self.draft.is_some() && self.max_batch_rows() > 0
    }

    pub(crate) fn max_verify_batch_rows(
        &self,
        _sc: &GlimmerGraphBatchScratch,
    ) -> usize {
        if self.max_batch_rows() > 0 { VERIFY } else { 0 }
    }

    pub(crate) fn verify_rows_at(
        &self,
        sc: &GlimmerGraphBatchScratch,
        _end: usize,
    ) -> usize {
        self.max_verify_batch_rows(sc)
    }

    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        if self.max_batch_rows() > 0 { VERIFY - 1 } else { 0 }
    }

    pub(crate) fn persistence_format(&self) -> Option<String> {
        if self.draft.is_some() {
            return None;
        }
        if self.canonical
            && self.layers.len() == CANONICAL_LAYERS
            && self.window == CANONICAL_WINDOW
        {
            Some(CANONICAL_PERSIST_FORMAT.to_owned())
        } else {
            Some(format!(
                "glimmer-graph-f16-v1-l{}-k{}-w{}",
                self.layers.len(),
                self.kv_dim,
                self.window
            ))
        }
    }

    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<GlimmerGraphSnapshot> {
        let pos = checkpoint::read_position(r, self.max_seq)?;
        ensure!(self.draft.is_none(), "invalid Glimmer snapshot");
        let mut rings = Vec::new();
        if self.num_local > 0 {
            let plan = Ring { window: self.window, slots: self.ring_slots };
            for _ in 0..(2 * self.num_local) {
                for (_, n) in plan.runs(pos) {
                    let t = Tensor::zeros(ctx, &[n * self.kv_dim], DType::F16)?;
                    t.fill_from(r)?;
                    rings.push(t);
                }
            }
        }
        expect_layout_end(r, "Glimmer snapshot")?;
        Ok(GlimmerGraphSnapshot { pos, rings })
    }

    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<GlimmerGraphState> {
        let capacity = capacity.max(1);
        let max = if self.canonical {
            self.max_seq.saturating_add(VERIFY).min(CANONICAL_CONTEXT)
        } else {
            self.max_seq
        };
        ensure!(capacity <= max, "Glimmer capacity {capacity} exceeds {max}");
        let kv = self
            .local_mask
            .iter()
            .map(|&is_local| {
                alloc_kv_pair(
                    ctx,
                    if is_local { self.ring_slots } else { capacity },
                    self.kv_dim,
                )
            })
            .collect::<Result<_>>()?;
        let draft = self
            .draft
            .as_ref()
            .map(|d| DFlash2State::new(ctx, &d.config))
            .transpose()?;
        Ok(GlimmerGraphState {
            pos: 0,
            kv,
            draft,
            pending: None,
            local_mask: self.local_mask.clone(),
            window: self.window,
            ring_slots: self.ring_slots,
            kv_dim: self.kv_dim,
            capacity,
            max,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
    ) -> Result<GlimmerGraphScratch> {
        GlimmerGraphScratch::new(ctx, self)
    }

    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
    ) -> Result<GlimmerGraphBatchScratch> {
        GlimmerGraphBatchScratch::new(ctx, self)
    }

    /// Reports the loaded Glimmer vision tower metadata, if a companion
    /// `mmproj` GGUF was mapped at load time.
    pub(crate) fn vision_tower(&self) -> Option<VisionTower> {
        let v = self.vision.as_ref()?;
        let bytes = v.weight_buffers().iter().map(|b| b.length()).sum();
        Some(VisionTower::Loaded { bytes, blocks: v.cfg.n_layer })
    }

    /// Encodes prepared multimodal items through the loaded Glimmer vision
    /// tower, returning `(span, f32_embeds)` pairs sorted by `span.start`.
    pub(crate) fn encode_media(
        &self,
        ctx: &MetalContext,
        _scratch: &mut GlimmerGraphBatchScratch,
        media: &[crate::engine::media::PreparedMedia],
    ) -> Result<Vec<(crate::engine::media::MediaSpan, Vec<f32>)>> {
        use crate::engine::media::MediaPayload;
        let vision = self.vision.as_ref().context(
            "Glimmer vision tower is not loaded (provide a companion mmproj GGUF)",
        )?;
        let mut out = Vec::new();
        for item in media {
            match &item.payload {
                MediaPayload::Image(v) => {
                    ensure!(
                        item.spans.len() == 1,
                        "expected 1 span for Glimmer image, got {}",
                        item.spans.len()
                    );
                    let span = item.spans[0];
                    let embs = vision.encode(ctx, v)?;
                    ensure!(
                        embs.len() == span.len * self.h,
                        "Glimmer vision output len {} != {} * {}",
                        embs.len(),
                        span.len,
                        self.h
                    );
                    out.push((span, embs));
                }
                MediaPayload::Audio(_) => {
                    bail!("audio input is not supported by Glimmer");
                }
            }
        }
        out.sort_by_key(|(sp, _)| sp.start);
        Ok(out)
    }

    /// Runs chunked multimodal prefill with soft-token embedding spans
    /// (`media`, in full-prompt coordinates), stopping cleanly between chunks
    /// when `stop()` returns true.
    pub(crate) fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        scratch: &mut GlimmerGraphBatchScratch,
        tokens: &[u32],
        media: &[(crate::engine::media::MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty Glimmer prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let mut soft_f32: Vec<f32> = Vec::new();
        let mut soft_rows: Vec<u32> = Vec::new();
        prefill::chunks(tokens, PREFILL_CHUNK, stop, |part, _last| {
            let cur = state.pos;
            let chunk_end = cur + part.len();
            soft_f32.clear();
            soft_rows.clear();
            for &(sp, embs) in media {
                if sp.len == 0 || sp.end() <= cur || sp.start >= chunk_end {
                    continue;
                }
                ensure!(
                    embs.len() == sp.len * self.h,
                    "media span {:?} embedding len {} != {} * {}",
                    sp,
                    embs.len(),
                    sp.len,
                    self.h
                );
                let ov_lo = sp.start.max(cur);
                let ov_hi = sp.end().min(chunk_end);
                for pos in ov_lo..ov_hi {
                    soft_rows.push((pos - cur) as u32);
                    let src = (pos - sp.start) * self.h;
                    soft_f32.extend_from_slice(&embs[src..src + self.h]);
                }
            }
            scratch.scratch.stage_tokens(part, self.vocab_size)?;
            let n_soft = soft_rows.len();
            if n_soft > 0 {
                scratch.scratch.stage_soft(ctx, &soft_f32, &soft_rows, self.h)?;
            }
            let soft = scratch.scratch.soft_tensors(n_soft);
            let layout = Layout::Sequence { state, len: part.len() };
            self.forward_and_wait_with_soft(
                ctx,
                &layout,
                &scratch.scratch,
                &scratch.scratch.tokens,
                0,
                soft,
            )?;
            state.pos += part.len();
            Ok(())
        })
    }

    /// Runs prefill over `tokens` in chunks of [`PREFILL_CHUNK`], returning the
    /// final token's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        scratch: &mut GlimmerGraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Glimmer prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, PREFILL_CHUNK, &|| false, |part, last| {
            let need_logits = usize::from(last && logits);
            scratch.stage_tokens(part, self.vocab_size)?;
            let layout = Layout::Sequence { state, len: part.len() };
            self.forward_and_wait(ctx, &layout, scratch, &scratch.tokens, need_logits)?;
            state.pos += part.len();
            Ok(())
        })?;
        if logits { Ok(Some(scratch.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single decode step for `token`, advancing `state.pos` by 1 and
    /// returning the resulting `[vocab_size]` F32 logits.
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        scratch: &GlimmerGraphScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        ensure!((token as usize) < self.vocab_size, "invalid Glimmer token {token}");
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.stage_tokens(&[token], self.vocab_size)?;
        let layout = Layout::Sequence { state, len: 1 };
        self.forward_and_wait(ctx, &layout, scratch, &scratch.tokens, 1)?;
        state.pos += 1;
        scratch.logits.to_f32()
    }

    /// Encodes a pipelined single-token decode pass on canonical Muse Glimmer
    /// without waiting for GPU completion, reading the input token from
    /// `token_buf` and writing F32 logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &GlimmerGraphState,
        scratch: &GlimmerGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_step_pass(ctx, state, scratch, token_buf, out_logits)?
            .commit()
    }

    /// Same as [`Self::encode_decode_step`], returning the open [`ComputePass`]
    /// so callers can fuse `sample_f32` into the same GPU submission.
    pub(crate) fn encode_decode_step_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &GlimmerGraphState,
        scratch: &GlimmerGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(
            self.canonical,
            "pipelined GPU decode requires canonical Muse Glimmer geometry"
        );
        ensure!(state.pos < state.capacity(), "Glimmer step exceeds cache capacity");
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= self.vocab_size,
            "out_logits must be F32 with at least {} elements",
            self.vocab_size
        );
        let p = ctx.begin_concurrent()?;
        p.set_short();
        let layout = Layout::Sequence { state, len: 1 };
        self.encode_canonical_rows(
            ctx,
            &p,
            &layout,
            scratch,
            token_buf,
            1,
            Some(out_logits),
        )?;
        Ok(p)
    }

    /// Encodes a continuous-batch decode pass for canonical Muse Glimmer and
    /// commits it as a [`PendingPass`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &GlimmerGraphBatchScratch,
        layout: &Layout<'_, GlimmerGraphState>,
        ids: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_batch_pass(ctx, batch_scratch, layout, ids)?.commit()
    }

    /// Same as [`Self::encode_batch`], returning the open [`ComputePass`] so
    /// [`rows::DeviceGraph`] callers can chain batched sampling in the same pass.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &GlimmerGraphBatchScratch,
        layout: &Layout<'_, GlimmerGraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(
            self.canonical,
            "pipelined GPU batching requires canonical Muse Glimmer geometry"
        );
        let p = ctx.begin_concurrent()?;
        p.set_short();
        p.set_label("decode rows");
        self.encode_canonical_rows(
            ctx,
            &p,
            layout,
            &batch_scratch.scratch,
            ids,
            layout.len(),
            None,
        )?;
        Ok(p)
    }

    /// Encodes a continuous-batch pass from extracted [`Run`]s, allowing
    /// enum-wrapped [`rows::DeviceGraph`] callers to dispatch without
    /// rebuilding a slice of typed `BatchRow`s.
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &GlimmerGraphBatchScratch,
        runs: Vec<Run<'_, GlimmerGraphState>>,
        total_len: usize,
        is_blocks: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(
            self.canonical,
            "pipelined GPU batching requires canonical Muse Glimmer geometry"
        );
        let p = ctx.begin_concurrent()?;
        p.set_short();
        p.set_label("decode rows");
        self.encode_canonical_runs(
            ctx,
            &p,
            &runs,
            total_len,
            is_blocks,
            &batch_scratch.scratch,
            ids,
            total_len,
            None,
        )?;
        Ok(p)
    }

    fn forward_and_wait(
        &self,
        ctx: &MetalContext,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
    ) -> Result<()> {
        self.forward_and_wait_with_soft(ctx, layout, sc, ids, logits, None)
    }

    fn forward_and_wait_with_soft(
        &self,
        ctx: &MetalContext,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        soft: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<()> {
        if self.canonical {
            let p = ctx.begin_concurrent()?;
            if layout.len() <= VERIFY {
                p.set_short();
            }
            self.encode_canonical_rows_with_soft(
                ctx, &p, layout, sc, ids, logits, None, soft,
            )?;
            p.commit_wait()
        } else {
            self.forward_compact(ctx, layout, sc, ids, logits, soft)
        }
    }

    fn gemv_mode(&self) -> GemvMode {
        if self.draft.is_some() { GemvMode::WideVerify } else { GemvMode::Standard }
    }

    fn ensure_batch_slot(
        &self,
        ctx: &MetalContext,
        sc: &mut GlimmerGraphBatchScratch,
        slot: usize,
    ) -> Result<()> {
        if sc.sampler_at(slot).is_none() && slot < self.max_batch_rows() {
            sc.resize_session_slots(ctx, self.vocab_size, slot + 1)?;
        }
        Ok(())
    }

    fn project(
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        xb: &Tensor,
        x: &Tensor,
        sets: &[(&QWeight, &Tensor)],
        rows: usize,
        mode: GemvMode,
    ) -> Result<()> {
        let policy = ProjectionRows { len: rows, gemv_limit: VERIFY };
        policy.project_with_scratch(ctx, p, xb, x, sets, mode)?;
        p.memory_barrier()
    }

    fn apply_logits(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        logits_buf: &Tensor,
        logits_rows: usize,
    ) -> Result<()> {
        if self.canonical_logits {
            let pipeline = ctx.pipeline("glimmer_logits", "", MslVersion::V3_1)?;
            p.dispatch_at(
                &pipeline,
                &[logits_buf.binding()],
                &[],
                Grid::Threads {
                    grid: (logits_rows * self.vocab_size, 1, 1),
                    threadgroup: (256, 1, 1),
                },
            )?;
        } else {
            let n = logits_rows * self.vocab_size;
            let view = if logits_buf.numel() == n {
                Cow::Borrowed(logits_buf)
            } else {
                Cow::Owned(logits_buf.view(0, &[n])?)
            };
            scale_softcap_f32(
                ctx,
                p,
                &view,
                self.logit_scale,
                self.logit_softcap.unwrap_or(0.0),
            )?;
        }
        p.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_canonical_rows(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        self.encode_canonical_rows_with_soft(
            ctx, p, layout, sc, ids, logits, out_logits, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_canonical_rows_with_soft(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        out_logits: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<()> {
        match layout {
            Layout::Sequence { state, len } => self.encode_canonical_runs_with_soft(
                ctx,
                p,
                &[Run { state, offset: 0, len: *len }],
                *len,
                false,
                sc,
                ids,
                logits,
                out_logits,
                soft,
            ),
            Layout::Sessions(rows) if !rows.is_empty() && rows.len() <= VERIFY => {
                let runs = std::array::from_fn::<_, VERIFY, _>(|i| Run {
                    state: &*rows[i.min(rows.len() - 1)].state,
                    offset: i,
                    len: 1,
                });
                self.encode_canonical_runs_with_soft(
                    ctx,
                    p,
                    &runs[..rows.len()],
                    rows.len(),
                    false,
                    sc,
                    ids,
                    logits,
                    out_logits,
                    soft,
                )
            }
            Layout::Blocks(blocks) if !blocks.is_empty() && blocks.len() <= VERIFY => {
                let mut runs = std::array::from_fn::<_, VERIFY, _>(|i| Run {
                    state: &*blocks[i.min(blocks.len() - 1)].row.state,
                    offset: 0,
                    len: 0,
                });
                let mut offset = 0usize;
                for (slot, b) in runs.iter_mut().zip(blocks.iter()) {
                    let len = 1 + b.drafts.len();
                    slot.offset = offset;
                    slot.len = len;
                    offset += len;
                }
                self.encode_canonical_runs_with_soft(
                    ctx,
                    p,
                    &runs[..blocks.len()],
                    offset,
                    true,
                    sc,
                    ids,
                    logits,
                    out_logits,
                    soft,
                )
            }
            _ => {
                let runs: Vec<Run<'_, GlimmerGraphState>> = layout.runs().collect();
                self.encode_canonical_runs_with_soft(
                    ctx,
                    p,
                    &runs,
                    layout.len(),
                    matches!(layout, Layout::Blocks(_)),
                    sc,
                    ids,
                    logits,
                    out_logits,
                    soft,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_canonical_runs(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        runs: &[Run<'_, GlimmerGraphState>],
        m: usize,
        is_blocks: bool,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        self.encode_canonical_runs_with_soft(
            ctx, p, runs, m, is_blocks, sc, ids, logits, out_logits, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_canonical_runs_with_soft(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        runs: &[Run<'_, GlimmerGraphState>],
        m: usize,
        is_blocks: bool,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        out_logits: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<()> {
        ensure!(
            (1..=PREFILL_CHUNK).contains(&m) && logits <= m.min(VERIFY),
            "invalid Glimmer run len={m} logits={logits}"
        );
        for run in runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity(),
                "Glimmer step ({} + {}) exceeds cache capacity {}",
                run.state.pos,
                run.len,
                run.state.capacity()
            );
        }

        let mode = self.gemv_mode();
        gemma4::embed(ctx, p, &self.embed, ids, &sc.y, m, 1.0)?;
        p.memory_barrier()?;
        if let Some((soft_buf, dst_rows, n_soft)) = soft {
            gemma4::scatter_soft(ctx, p, soft_buf, dst_rows, &sc.y, self.h, n_soft)?;
            p.memory_barrier()?;
        }
        inkling2::rms_norm(ctx, p, &sc.y, None, &sc.x, m, self.h, EMBED_NORM_EPS)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            self.h,
            self.layers[0].pre_attn_eps,
        )?;
        p.memory_barrier()?;

        let qkv_pipe = ctx.pipeline("glimmer_qkv", "", MslVersion::V3_1)?;
        let res_pipe = ctx.pipeline("glimmer_residual", "", MslVersion::V3_1)?;

        for (i, l) in self.layers.iter().enumerate() {
            Self::project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
                mode,
            )?;

            for run in runs {
                let [k, v] = &run.state.kv[i];
                p.dispatch_at(
                    &qkv_pipe,
                    &[
                        run.packed(&sc.q, self.q_dim)?.binding(),
                        run.packed(&sc.k, self.kv_dim)?.binding(),
                        run.packed(&sc.v, self.kv_dim)?.binding(),
                        l.q_norm.binding(),
                        l.k_norm.binding(),
                        k.binding(),
                        v.binding(),
                    ],
                    &[
                        &u32_bytes(run.state.pos),
                        &u32_bytes(k.shape()[0]),
                        &u32_bytes(usize::from(l.is_local)),
                    ],
                    Grid::Threadgroups {
                        groups: (9, run.len, 1),
                        threadgroup: (128, 1, 1),
                    },
                )?;
            }
            p.memory_barrier()?;

            for run in runs {
                let [k, v] = &run.state.kv[i];
                let window = if l.is_local { l.window } else { 0 };
                let width = if is_blocks {
                    inkling2::glimmer_run_width(
                        run.state.pos,
                        run.len,
                        window,
                        ctx.matrix_units(),
                    )
                } else {
                    run.len
                };
                for within in (0..run.len).step_by(width) {
                    let sub_len = width.min(run.len - within);
                    let sub = Run {
                        state: run.state,
                        len: sub_len,
                        offset: run.offset + within,
                    };
                    let q_pack = if sub.len <= VERIFY {
                        sub.packed(&sc.q_pack, inkling2::GLIMMER_Q_PACK_U32_PER_ROW)?
                    } else {
                        Cow::Borrowed(&sc.q_pack)
                    };
                    inkling2::glimmer_attention(
                        ctx,
                        p,
                        &*sub.packed(&sc.q, self.q_dim)?,
                        k,
                        v,
                        &*sub.packed(&sc.gate, self.q_dim)?,
                        &*sub.packed(&sc.heads, self.q_dim)?,
                        &*sub.packed(&sc.partial, CANONICAL_PARTIAL_ROW)?,
                        &*q_pack,
                        sub.len,
                        sub.state.pos + within,
                        window,
                        sub.len > VERIFY && ctx.matrix_units(),
                    )?;
                }
            }
            p.memory_barrier()?;

            Self::project(ctx, p, &sc.xb, &sc.heads, &[(&l.o, &sc.y)], m, mode)?;
            p.dispatch_at(
                &res_pipe,
                &[
                    sc.y.binding(),
                    sc.x.binding(),
                    l.post_attn.binding(),
                    l.pre_ff.binding(),
                    sc.h.binding(),
                ],
                &[],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
            )?;
            p.memory_barrier()?;

            Self::project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
                mode,
            )?;
            inkling2::silu_mul(ctx, p, &sc.ff_gate, &sc.up, &sc.up, m * self.ff)?;
            p.memory_barrier()?;

            Self::project(ctx, p, &sc.xb, &sc.up, &[(&l.down, &sc.y)], m, mode)?;
            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            p.dispatch_at(
                &res_pipe,
                &[
                    sc.y.binding(),
                    sc.x.binding(),
                    l.post_ff.binding(),
                    next_norm.binding(),
                    sc.h.binding(),
                ],
                &[],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
            )?;
            p.memory_barrier()?;
            if let (Some(d), Some(ds)) = (&self.draft, &sc.draft)
                && let Some(tap) =
                    d.config.target_layer_ids.iter().position(|&id| id == i)
            {
                df::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    p,
                    &sc.x,
                    &ds.aux_prefill,
                    self.h,
                    1,
                    d.config.target_layer_ids.len(),
                    tap,
                    0,
                    m,
                )?;
            }
        }

        if !is_blocks
            && runs.len() == 1
            && let (Some(d), Some(ds), Some(state)) =
                (&self.draft, &sc.draft, &runs[0].state.draft)
        {
            d.materialize_ctx(
                ctx,
                p,
                state,
                ds,
                &ds.aux_prefill,
                m,
                Arg::Const(m),
                runs[0].state.pos,
                0,
                &sc.dequant,
            )?;
        } else if (is_blocks || runs.len() > 1)
            && let (Some(d), Some(ds)) = (&self.draft, &sc.draft)
        {
            // The taps are packed in run order. Each row advances its own
            // assistant ring even while the target is decoding plainly.
            d.materialize_ctx_rows(
                ctx,
                p,
                ds,
                &ds.aux_prefill,
                m,
                |row| {
                    let mut local = row;
                    for run in runs {
                        if local < run.len {
                            let draft = run
                                .state
                                .draft
                                .as_ref()
                                .context("missing assistant state")?;
                            return Ok((draft, run.state.pos + local, 0));
                        }
                        local -= run.len;
                    }
                    bail!("packed row {row} outside runs")
                },
                &sc.dequant,
            )?;
        }

        if logits != 0 {
            let x = if m == logits {
                Cow::Borrowed(&sc.h)
            } else {
                Cow::Owned(sc.h.view((m - logits) * self.h, &[logits * self.h])?)
            };
            let dst = out_logits.unwrap_or(&sc.verify_logits);
            mode.sets_chunked(ctx, p, &[(&self.output, dst)], &x, logits)?;
            p.memory_barrier()?;
            self.apply_logits(ctx, p, dst, logits)?;
        }
        Ok(())
    }

    fn forward_compact(
        &self,
        ctx: &MetalContext,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        ids: &Tensor,
        logits: usize,
        soft: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<()> {
        let m = layout.len();
        ensure!(
            (1..=PREFILL_CHUNK).contains(&m) && logits <= m.min(VERIFY),
            "invalid Glimmer run len={m} logits={logits}"
        );
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity(),
                "Glimmer step exceeds cache capacity"
            );
        }

        if let Some((ty, row_len, raw)) = &self.embed_host {
            let tok_ids = ids.view(0, &[m])?.to_u32()?;
            let row_bytes = ty.row_bytes(*row_len)?;
            let mut y = vec![0.0f32; m * self.h];
            for (r, &tok) in tok_ids.iter().enumerate() {
                ensure!(
                    (tok as usize) < self.vocab_size,
                    "invalid Glimmer token {tok}"
                );
                let start = (tok as usize) * row_bytes;
                crate::gguf::dequantize(
                    *ty,
                    &raw[start..start + row_bytes],
                    &mut y[r * self.h..(r + 1) * self.h],
                )?;
            }
            sc.y.view(0, &[m * self.h])?.write_bytes(bytemuck::cast_slice(&y))?;
        } else {
            let p = ctx.begin_concurrent()?;
            gemma4::embed(ctx, &p, &self.embed, ids, &sc.y, m, 1.0)?;
            p.commit_wait()?;
        }

        if let Some((soft_buf, dst_rows, n_soft)) = soft {
            if self.h.is_multiple_of(4) {
                let p = ctx.begin_concurrent()?;
                gemma4::scatter_soft(
                    ctx, &p, soft_buf, dst_rows, &sc.y, self.h, n_soft,
                )?;
                p.commit_wait()?;
            } else {
                let rows = dst_rows.view(0, &[n_soft])?.to_u32()?;
                let src = soft_buf.view(0, &[n_soft * self.h])?.to_f32()?;
                for (i, &dst_row) in rows.iter().enumerate() {
                    let row = dst_row as usize;
                    ensure!(
                        row < m,
                        "soft token row {row} out of bounds for chunk len {m}"
                    );
                    sc.y.view(row * self.h, &[self.h])?.write_bytes(
                        bytemuck::cast_slice(&src[i * self.h..(i + 1) * self.h]),
                    )?;
                }
            }
        }

        let p = ctx.begin_concurrent()?;
        inkling2::rms_norm(ctx, &p, &sc.y, None, &sc.x, m, self.h, EMBED_NORM_EPS)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            &p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            self.h,
            self.layers[0].pre_attn_eps,
        )?;
        p.commit_wait()?;

        ensure!(
            self.gpu_projections,
            "compact GlimmerGraphExec requires GPU-compatible projection dtypes and cols % 32 == 0"
        );

        for (i, l) in self.layers.iter().enumerate() {
            let p = ctx.begin_concurrent()?;
            Self::project(
                ctx,
                &p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
                GemvMode::Standard,
            )?;
            p.commit_wait()?;

            self.compact_qkv_and_attn(layout, sc, i, l)?;

            let p = ctx.begin_concurrent()?;
            Self::project(
                ctx,
                &p,
                &sc.xb,
                &sc.heads,
                &[(&l.o, &sc.y)],
                m,
                GemvMode::Standard,
            )?;
            p.commit_wait()?;
            self.compact_residual_norm(
                sc,
                &l.post_attn,
                l.post_attn_eps,
                &l.pre_ff,
                l.pre_ff_eps,
                m,
            )?;

            let p = ctx.begin_concurrent()?;
            Self::project(
                ctx,
                &p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
                GemvMode::Standard,
            )?;
            p.memory_barrier()?;
            inkling2::silu_mul(ctx, &p, &sc.ff_gate, &sc.up, &sc.up, m * self.ff)?;
            p.memory_barrier()?;
            Self::project(
                ctx,
                &p,
                &sc.xb,
                &sc.up,
                &[(&l.down, &sc.y)],
                m,
                GemvMode::Standard,
            )?;
            p.commit_wait()?;

            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            let next_eps =
                self.layers.get(i + 1).map_or(self.final_norm_eps, |n| n.pre_attn_eps);
            self.compact_residual_norm(
                sc,
                &l.post_ff,
                l.post_ff_eps,
                next_norm,
                next_eps,
                m,
            )?;
        }

        if logits != 0 {
            let p = ctx.begin_concurrent()?;
            let x = sc.h.view((m - logits) * self.h, &[logits * self.h])?;
            GemvMode::Standard.sets_chunked(
                ctx,
                &p,
                &[(&self.output, &sc.verify_logits)],
                &x,
                logits,
            )?;
            p.memory_barrier()?;
            self.apply_logits(ctx, &p, &sc.verify_logits, logits)?;
            p.commit_wait()?;
        }
        Ok(())
    }

    fn compact_residual_norm(
        &self,
        sc: &GlimmerGraphScratch,
        post_w: &Tensor,
        post_eps: f32,
        pre_w: &Tensor,
        pre_eps: f32,
        m: usize,
    ) -> Result<()> {
        let h = self.h;
        let y = sc.y.view(0, &[m * h])?.to_f32()?;
        let mut x = sc.x.view(0, &[m * h])?.to_f32()?;
        let pw = post_w.to_f32()?;
        let nw = pre_w.to_f32()?;
        let mut out_h = vec![0.0f32; m * h];
        for r in 0..m {
            let yr = &y[r * h..(r + 1) * h];
            let xr = &mut x[r * h..(r + 1) * h];
            let hr = &mut out_h[r * h..(r + 1) * h];
            let sum_y: f32 = yr.iter().map(|v| v * v).sum();
            let inv_y = 1.0 / (sum_y / h as f32 + post_eps).sqrt();
            let mut sum_x = 0.0f32;
            for j in 0..h {
                xr[j] += yr[j] * inv_y * pw[j];
                sum_x += xr[j] * xr[j];
            }
            let inv_x = 1.0 / (sum_x / h as f32 + pre_eps).sqrt();
            for j in 0..h {
                hr[j] = xr[j] * inv_x * nw[j];
            }
        }
        sc.x.view(0, &[m * h])?.write_bytes(bytemuck::cast_slice(&x))?;
        sc.h.view(0, &[m * h])?.write_bytes(bytemuck::cast_slice(&out_h))
    }

    fn compact_qkv_and_attn(
        &self,
        layout: &Layout<'_, GlimmerGraphState>,
        sc: &GlimmerGraphScratch,
        layer_idx: usize,
        l: &LayerWeights,
    ) -> Result<()> {
        let m = layout.len();
        let nq = self.num_q_heads;
        let nkv = self.num_kv_heads;
        let hd = self.head_dim;
        let group = nq / nkv;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut q = sc.q.view(0, &[m * self.q_dim])?.to_f32()?;
        let mut k = sc.k.view(0, &[m * self.kv_dim])?.to_f32()?;
        let v = sc.v.view(0, &[m * self.kv_dim])?.to_f32()?;
        let gate = sc.gate.view(0, &[m * self.q_dim])?.to_f32()?;
        let qn = l.q_norm.to_f32()?;
        let kn = l.k_norm.to_f32()?;
        let mut out = vec![0.0f32; m * self.q_dim];

        let rms_rope = |vec: &mut [f32], w: &[f32], pos: usize, apply_rope: bool| {
            let sum: f32 = vec.iter().map(|val| val * val).sum();
            let inv = 1.0 / (sum / hd as f32 + l.qk_eps).sqrt();
            for d in 0..hd {
                vec[d] *= inv * w[d];
            }
            if apply_rope {
                for j in 0..(hd / 2) {
                    let freq = self.rope_theta.powf(-(2.0 * j as f32) / hd as f32);
                    let angle = pos as f32 * freq;
                    let (s, c) = angle.sin_cos();
                    let x0 = vec[2 * j];
                    let x1 = vec[2 * j + 1];
                    vec[2 * j] = x0 * c - x1 * s;
                    vec[2 * j + 1] = x0 * s + x1 * c;
                }
            }
        };

        for run in layout.runs() {
            let [k_cache, v_cache] = &run.state.kv[layer_idx];
            let slots = k_cache.shape()[0];
            let k_bytes = k_cache.contents();
            let v_bytes = v_cache.contents();
            let mut k_f16: Vec<u16> = bytemuck::cast_slice(k_bytes).to_vec();
            let mut v_f16: Vec<u16> = bytemuck::cast_slice(v_bytes).to_vec();

            for r in 0..run.len {
                let row = run.offset + r;
                let pos = run.state.pos + r;
                let slot = if l.is_local { pos % slots } else { pos };

                for head in 0..nq {
                    let off = row * self.q_dim + head * hd;
                    rms_rope(&mut q[off..off + hd], &qn, pos, l.has_rope);
                }
                for head in 0..nkv {
                    let off = row * self.kv_dim + head * hd;
                    rms_rope(&mut k[off..off + hd], &kn, pos, l.has_rope);
                    let dst_off = slot * self.kv_dim + head * hd;
                    for d in 0..hd {
                        k_f16[dst_off + d] = f16::from_f32(k[off + d]).to_bits();
                        v_f16[dst_off + d] = f16::from_f32(v[off + d]).to_bits();
                    }
                }
            }

            k_cache.write_bytes(bytemuck::cast_slice(&k_f16))?;
            v_cache.write_bytes(bytemuck::cast_slice(&v_f16))?;

            for r in 0..run.len {
                let row = run.offset + r;
                let pos = run.state.pos + r;
                let k_start =
                    if l.is_local { (pos + 1).saturating_sub(l.window) } else { 0 };
                for head in 0..nq {
                    let kv_h = head / group;
                    let q_off = row * self.q_dim + head * hd;
                    let q_vec = &q[q_off..q_off + hd];
                    let g_vec = &gate[q_off..q_off + hd];
                    let mut scores = Vec::with_capacity(pos + 1 - k_start);
                    let mut max_s = f32::NEG_INFINITY;
                    for key_pos in k_start..=pos {
                        let slot = if l.is_local { key_pos % slots } else { key_pos };
                        let k_off = slot * self.kv_dim + kv_h * hd;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_vec[d] * f16::from_bits(k_f16[k_off + d]).to_f32();
                        }
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push((slot, s));
                    }
                    let mut denom = 0.0f32;
                    let mut acc = vec![0.0f32; hd];
                    for (slot, s) in scores {
                        let p = (s - max_s).exp();
                        denom += p;
                        let v_off = slot * self.kv_dim + kv_h * hd;
                        for d in 0..hd {
                            acc[d] += p * f16::from_bits(v_f16[v_off + d]).to_f32();
                        }
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    for d in 0..hd {
                        let sig = 1.0 / (1.0 + (-g_vec[d]).exp());
                        out[q_off + d] = acc[d] * inv * sig;
                    }
                }
            }
        }

        sc.heads.view(0, &[m * self.q_dim])?.write_bytes(bytemuck::cast_slice(&out))
    }

    // --- Packed verify_batch / finish_verify_block -------------------------

    pub(crate) fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut GlimmerGraphBatchScratch,
        blocks: &mut [VerifyBlock<'_, GlimmerGraphState>],
    ) -> Result<Vec<u32>> {
        ensure!(
            blocks.iter().all(|b| b.row.state.pending.is_none()),
            "Glimmer verification still pending"
        );
        let slots = self.max_batch_rows().min(DEFAULT_MAX_BATCH);
        let n: usize = blocks.iter().map(|b| 1 + b.drafts.len()).sum();
        ensure!(
            (2..=slots).contains(&blocks.len()) && n <= self.max_verify_batch_rows(sc),
            "cannot verify {} requests in {n} rows",
            blocks.len()
        );
        let mut last_slot = 0;
        let mut depth = 0;
        let mut ids = [0u32; VERIFY];
        let mut id_len = 0usize;
        for (i, b) in blocks.iter().enumerate() {
            let row = &b.row;
            ensure!(
                row.slot < slots && blocks[..i].iter().all(|a| a.row.slot != row.slot),
                "invalid or duplicate verification slot {}",
                row.slot
            );
            let state = &*row.state;
            ensure!(
                state.pos() > 0
                    && state.capacity().saturating_sub(state.pos()) > b.drafts.len()
                    && b.drafts.len() <= self.max_verify_block_drafts(),
                "verification block {i} exceeds available rows"
            );
            last_slot = last_slot.max(row.slot);
            depth = depth.max(b.drafts.len());
            ids[id_len] = row.token;
            id_len += 1;
            let end = id_len + b.drafts.len();
            ids[id_len..end].copy_from_slice(b.drafts);
            id_len = end;
        }
        let ids = &ids[..n];
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.vocab_size),
            "invalid verification token"
        );
        self.ensure_batch_slot(ctx, sc, last_slot)?;
        sc.scratch.tokens.view(0, &[n])?.write_bytes(bytemuck::cast_slice(ids))?;
        let mut runs = std::array::from_fn::<_, DEFAULT_MAX_BATCH, _>(|i| Run {
            state: &*blocks[i.min(blocks.len() - 1)].row.state,
            offset: 0,
            len: 0,
        });
        let mut offset = 0usize;
        for (slot, b) in runs.iter_mut().zip(blocks.iter()) {
            let len = 1 + b.drafts.len();
            slot.offset = offset;
            slot.len = len;
            offset += len;
        }
        ensure!(
            self.canonical,
            "pipelined GPU batching requires canonical Muse Glimmer geometry"
        );
        let pass = ctx.begin_concurrent()?;
        pass.set_short();
        pass.set_label("decode rows");
        self.encode_canonical_runs(
            ctx,
            &pass,
            &runs[..blocks.len()],
            n,
            true,
            &sc.scratch,
            &sc.scratch.tokens,
            n,
            None,
        )?;
        #[cfg(target_os = "linux")]
        if let Some(sampler) = greedy_scratch(
            blocks.iter().map(|b| (b.row.slot, b.row.draw.params)),
            |slot| sc.sampler_at(slot),
        ) && sampler.try_argmax_rows(
            ctx,
            &pass,
            &sc.scratch.verify_logits,
            &sc.draws,
            n,
        )? {
            pass.commit_wait()?;
            return sc.draws.view(0, &[n])?.to_u32();
        }
        for local in 0..=depth {
            let mut offset = 0;
            for b in blocks.iter() {
                let row = &b.row;
                if local <= b.drafts.len() {
                    let sampler = sc.sampler_at(row.slot).ok_or_else(|| {
                        anyhow::anyhow!("missing batch sampler {}", row.slot)
                    })?;
                    let vocab = sampler.vocab();
                    let i = offset + local;
                    sample_f32(
                        ctx,
                        &pass,
                        &sc.scratch.verify_logits.view(i * vocab, &[vocab])?,
                        sampler,
                        row.draw.params,
                        row.draw.step + local,
                        &sc.draws.view(i, &[1])?,
                    )?;
                }
                offset += 1 + b.drafts.len();
            }
            if local < depth {
                pass.memory_barrier()?;
            }
        }
        pass.commit_wait()?;
        sc.draws.view(0, &[n])?.to_u32()
    }

    pub(crate) fn finish_verify_block(
        &self,
        _ctx: &MetalContext,
        sc: &mut GlimmerGraphBatchScratch,
        block: &mut VerifyBlock<'_, GlimmerGraphState>,
        _offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        ensure!(
            draws.len() == 1 + block.drafts.len() && (1..=draws.len()).contains(&kept),
            "invalid packed verification prefix"
        );
        let row = &mut block.row;
        if row.draw.params.uses_penalties() && kept < draws.len() {
            sc.sampler_at(row.slot)
                .ok_or_else(|| anyhow::anyhow!("missing batch sampler {}", row.slot))?
                .uncount_rejected(draws, kept);
        }
        row.state.advance(kept);
        Ok(())
    }

    // --- Speculation (DFlash2 + SpecInfer tree + ContextCopy) --------------

    #[cfg(target_os = "linux")]
    pub(crate) fn calibration_head(&mut self) -> Option<&mut DFlash2Weights> {
        self.draft.as_mut()
    }

    pub(crate) fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        if self.draft_gate { 5 } else { 2 }
    }

    pub(crate) fn self_gating_drafts(
        &self,
        _state: &GlimmerGraphState,
        _drafts: usize,
    ) -> bool {
        self.draft.is_some() && self.draft_gate
    }

    pub(crate) fn max_drafts(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.config.max_drafts())
    }

    pub(crate) fn max_copy_drafts(&self) -> usize {
        if self.canonical { VERIFY - 1 } else { 0 }
    }

    pub(crate) fn supports_sampled_copy(&self) -> bool {
        self.canonical
    }

    pub(crate) fn verifies_plain_steps(&self) -> bool {
        self.canonical
    }

    pub(crate) fn reset_draft_rng(&self, state: &mut GlimmerGraphState) {
        if let Some(d) = &state.draft {
            d.reset_rng();
        }
    }

    pub(crate) fn set_copy_draft_dists(
        &self,
        sc: &mut GlimmerGraphBatchScratch,
        ids: &[u32],
    ) -> Result<()> {
        validate_copy_drafts(ids, VERIFY - 1, self.vocab_size)?;
        sc.sampling.dists.write_point_mass(ids)?;
        sc.sampling.staged = ids.to_vec();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        sc: &mut GlimmerGraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        _step: usize,
    ) -> Result<Vec<u32>> {
        sc.sampling.staged.clear();
        #[cfg(target_os = "linux")]
        {
            sc.scratch.tree.host = None;
        }
        let n = drafts
            .min(self.max_drafts())
            .min(self.max_seq.saturating_sub(state.pos + 1));
        if n == 0 {
            return Ok(vec![]);
        }
        ensure!((first as usize) < self.vocab_size, "invalid Glimmer anchor");
        self.encode_assistant(ctx, state, sc, n, params, Some(first), 0)?
            .commit()?
            .wait()?;
        self.collect_assistant(sc, n)
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial_tree(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        sc: &mut GlimmerGraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step: usize,
    ) -> Result<Vec<u32>> {
        sc.sampling.staged.clear();
        sc.scratch.tree.host = None;
        let n = drafts
            .min(self.max_drafts())
            .min(self.max_seq.saturating_sub(state.pos + 1));
        if n == 0 {
            return Ok(vec![]);
        }
        ensure!((first as usize) < self.vocab_size, "invalid Glimmer anchor");
        if self.tree_spec_active(ctx, params) {
            let room = self.max_seq.saturating_sub(state.pos + 1);
            let tp = self.tree_budget().params_for(state.pos, room, self.max_drafts());
            if tp.budget >= 2 && tp.max_depth >= 1 {
                let p = ctx.begin_concurrent()?;
                p.set_short();
                self.encode_assistant_tree_into(
                    ctx,
                    &p,
                    state,
                    &sc.scratch,
                    state.pos,
                    first,
                    tp.budget,
                    tp.max_depth,
                    tp.min_logp,
                )?;
                p.end()?.commit()?.wait()?;
                return self.collect_tree(&mut sc.scratch);
            }
        }
        self.draft_initial(ctx, state, sc, first, drafts, params, step)
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_tree<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GlimmerGraphState,
        sc: &mut GlimmerGraphBatchScratch,
        pending: u32,
        _drafts: &[u32],
        params: &SamplingParams,
        step: usize,
        next: usize,
    ) -> Result<Option<(TreeOutcome, PendingPass<'a>)>> {
        let Some(tree) = sc.scratch.tree.host.take() else {
            return Ok(None);
        };
        if samples(params)
            || state.pending.is_some()
            || !tree.validate_for_verify(pending, state.pos, self.max_seq)
        {
            return Ok(None);
        }
        let m = tree.len();
        let pos0 = state.pos;
        state.ensure_capacity(ctx, pos0 + m)?;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        self.forward_tree(ctx, &p, state, &sc.scratch, m)?;
        VerifySampling {
            logits: &sc.scratch.verify_logits,
            tokens: &sc.scratch.tree.tokens,
            draws: &sc.draws,
            sampler: &sc.sampling.sampler,
            params,
            step0: step,
            rows: m,
            use_spec: false,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &p, |r| sc.sampling.dists.slot(r))?;
        p.commit_wait()?;
        let draws = sc.draws.view(0, &[m])?.to_u32()?;

        let accept = accept_greedy_tree(&tree, &draws)?;
        let keep_len = accept.path_nodes.len();
        let confirmed = accept.confirmed;
        let bonus = accept.bonus;
        let new_pos = pos0 + keep_len;

        let p2 = ctx.begin_concurrent()?;
        p2.set_short();
        self.compact_tree_state(
            ctx,
            &p2,
            state,
            &sc.scratch,
            pos0,
            &accept.path_nodes,
        )?;
        let room = self.max_seq.saturating_sub(new_pos + 1);
        let queued = if next > 0 && room >= 1 && (bonus as usize) < self.vocab_size {
            let tp = self.tree_budget().params_for(new_pos, room, self.max_drafts());
            if tp.budget >= 2 && tp.max_depth >= 1 {
                self.encode_assistant_tree_into(
                    ctx,
                    &p2,
                    state,
                    &sc.scratch,
                    new_pos,
                    bonus,
                    tp.budget,
                    tp.max_depth,
                    tp.min_logp,
                )?;
                tp.budget - 1
            } else {
                0
            }
        } else {
            0
        };
        let done = p2.end()?.commit()?;
        state.pending = Some(Verification {
            pos: pos0,
            draws: accept.out_tokens.clone(),
            next,
            params: *params,
            step,
            queued,
            tree_accepted: Some(confirmed),
            resume_tree: false,
        });
        state.pos = new_pos;
        Ok(Some((accept.into_outcome(m), done)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GlimmerGraphState,
        sc: &mut GlimmerGraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step: usize,
        next: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        ensure!(
            self.canonical && drafts.len() < VERIFY && state.pending.is_none(),
            "invalid Glimmer verification"
        );
        let room = self.max_seq.saturating_sub(state.pos + 1);
        let drafts = &drafts[..drafts.len().min(room)];
        let rows = drafts.len() + 1;
        state.ensure_capacity(ctx, state.pos + rows)?;
        let mut ids = [0u32; VERIFY];
        ids[0] = pending;
        ids[1..rows].copy_from_slice(drafts);
        sc.scratch.stage_tokens(&ids[..rows], self.vocab_size)?;
        let use_spec =
            use_spec_sampling(samples(params), drafts, &[], &sc.sampling.staged);
        sc.sampling.staged.clear();
        #[cfg(target_os = "linux")]
        let resume_tree = sc.scratch.tree.host.take().is_some();
        #[cfg(not(target_os = "linux"))]
        let resume_tree = false;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        let layout = Layout::Sequence { state, len: rows };
        self.encode_canonical_rows(
            ctx,
            &p,
            &layout,
            &sc.scratch,
            &sc.scratch.tokens,
            rows,
            None,
        )?;
        VerifySampling {
            logits: &sc.scratch.verify_logits,
            tokens: &sc.scratch.tokens,
            draws: &sc.draws,
            sampler: &sc.sampling.sampler,
            params,
            step0: step,
            rows,
            use_spec,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &p, |r| sc.sampling.dists.slot(r))?;
        let n = next.min(self.max_drafts());
        let queued = if self.queue_draft
            && !resume_tree
            && n > 0
            && state.pos + rows + n < self.max_seq
            && crate::dflash2::attention_chunks(state.pos + 1)
                == crate::dflash2::attention_chunks(state.pos + rows)
        {
            n
        } else {
            0
        };
        let (draws, done) = if queued > 0 {
            let verify = p.commit()?;
            let draft =
                self.encode_assistant(ctx, state, sc, queued, params, None, rows)?;
            let (_, draws, pending) = crate::engine::proposals::queue_draft(
                verify,
                draft,
                &sc.draws,
                rows,
                || {},
            )?;
            (draws, pending)
        } else {
            p.commit_wait()?;
            crate::generate::completed_verification(ctx, &sc.draws, rows)?
        };
        state.pending = Some(Verification {
            pos: state.pos,
            queued,
            draws: draws.clone(),
            next,
            params: *params,
            step,
            tree_accepted: None,
            #[cfg(target_os = "linux")]
            resume_tree,
        });
        state.pos += rows;
        Ok((draws, done))
    }

    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut GlimmerGraphState,
        sc: &mut GlimmerGraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let v = state.pending.take().context("no Glimmer verification in flight")?;
        let kept = kept_rows(accepted, v.draws.len())?;
        state.pos = v.pos + kept;
        if v.params.uses_penalties() {
            sc.sampling.sampler.uncount_rejected(&v.draws, kept);
        }
        if !propose {
            #[cfg(target_os = "linux")]
            {
                sc.scratch.tree.host = None;
            }
            return Ok(vec![]);
        }
        #[cfg(target_os = "linux")]
        if let Some(expected_acc) = v.tree_accepted {
            if accepted == expected_acc && v.queued > 0 {
                return self.collect_tree(&mut sc.scratch);
            }
            return self.draft_initial_tree(
                ctx,
                state,
                sc,
                v.draws[accepted],
                v.next,
                &v.params,
                v.step + kept,
            );
        }
        #[cfg(target_os = "linux")]
        if v.resume_tree {
            return self.draft_initial_tree(
                ctx,
                state,
                sc,
                v.draws[accepted],
                v.next,
                &v.params,
                v.step + kept,
            );
        }
        if v.queued > 0 {
            return self.collect_assistant(sc, v.queued);
        }
        self.draft_initial(
            ctx,
            state,
            sc,
            v.draws[accepted],
            v.next,
            &v.params,
            v.step + kept,
        )
    }

    /// Run DFlash2 for `2..=DEFAULT_MAX_BATCH` concurrent sessions in one shared
    /// GPU pass: one weight read for all 5 assistant layers (`batch * 16` rows)
    /// and one weight read for `lm_head` (`sum(n_i) <= 15` rows).
    pub(crate) fn draft_initial_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut GlimmerGraphBatchScratch,
        requests: &mut [DraftRequest<'_, GlimmerGraphState>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        self.draft_batch_assistant(ctx, sc, requests)
    }

    #[cfg(target_os = "linux")]
    fn tree_policy() -> TreePolicy {
        static POLICY: std::sync::OnceLock<TreePolicy> = std::sync::OnceLock::new();
        *POLICY.get_or_init(|| TreePolicy::glimmer_from_env(VERIFY))
    }

    #[cfg(target_os = "linux")]
    fn tree_budget(&self) -> VerifyBudget {
        VerifyBudget::from_policy(VERIFY, Self::tree_policy())
    }

    #[cfg(target_os = "linux")]
    fn tree_spec_active(&self, ctx: &MetalContext, params: &SamplingParams) -> bool {
        Self::tree_policy().enabled
            && self.draft.is_some()
            && !samples(params)
            && ctx.matrix_units()
            && ctx.max_workgroup_invocations() >= 256
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn forward_tree(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &GlimmerGraphState,
        sc: &GlimmerGraphScratch,
        m: usize,
    ) -> Result<()> {
        ensure!(
            self.canonical && (1..=VERIFY).contains(&m) && s.pos + m <= s.capacity(),
            "Glimmer tree step exceeds cache capacity"
        );
        let mode = GemvMode::WideVerify;
        gemma4::embed(ctx, p, &self.embed, &sc.tree.tokens, &sc.y, m, 1.0)?;
        p.memory_barrier()?;
        inkling2::rms_norm(ctx, p, &sc.y, None, &sc.x, m, self.h, EMBED_NORM_EPS)?;
        p.memory_barrier()?;
        inkling2::rms_norm(
            ctx,
            p,
            &sc.x,
            Some(&self.layers[0].pre_attn),
            &sc.h,
            m,
            self.h,
            self.layers[0].pre_attn_eps,
        )?;
        p.memory_barrier()?;

        let qkv_tree_pipe = ctx.pipeline("glimmer_qkv_tree", "", MslVersion::V3_1)?;
        let res_pipe = ctx.pipeline("glimmer_residual", "", MslVersion::V3_1)?;

        for (i, l) in self.layers.iter().enumerate() {
            Self::project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.q, &sc.q), (&l.k, &sc.k), (&l.v, &sc.v), (&l.gate, &sc.gate)],
                m,
                mode,
            )?;
            let [k, v] = &s.kv[i];
            p.dispatch_at(
                &qkv_tree_pipe,
                &[
                    sc.q.binding(),
                    sc.k.binding(),
                    sc.v.binding(),
                    l.q_norm.binding(),
                    l.k_norm.binding(),
                    k.binding(),
                    v.binding(),
                    sc.tree.depths.binding(),
                ],
                &[
                    &u32_bytes(s.pos),
                    &u32_bytes(k.shape()[0]),
                    &u32_bytes(usize::from(l.is_local)),
                ],
                Grid::Threadgroups { groups: (9, m, 1), threadgroup: (128, 1, 1) },
            )?;
            p.memory_barrier()?;
            let window = if l.is_local { l.window } else { 0 };
            inkling2::glimmer_attention_tree(
                ctx,
                p,
                &sc.q,
                k,
                v,
                &sc.gate,
                &sc.heads,
                &sc.partial,
                &sc.tree.q_pack,
                &sc.tree.depths,
                &sc.tree.masks,
                m,
                s.pos,
                window,
            )?;
            p.memory_barrier()?;

            Self::project(ctx, p, &sc.xb, &sc.heads, &[(&l.o, &sc.y)], m, mode)?;
            p.dispatch_at(
                &res_pipe,
                &[
                    sc.y.binding(),
                    sc.x.binding(),
                    l.post_attn.binding(),
                    l.pre_ff.binding(),
                    sc.h.binding(),
                ],
                &[],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
            )?;
            p.memory_barrier()?;

            Self::project(
                ctx,
                p,
                &sc.xb,
                &sc.h,
                &[(&l.ff_gate, &sc.ff_gate), (&l.up, &sc.up)],
                m,
                mode,
            )?;
            inkling2::silu_mul(ctx, p, &sc.ff_gate, &sc.up, &sc.up, m * self.ff)?;
            p.memory_barrier()?;

            Self::project(ctx, p, &sc.xb, &sc.up, &[(&l.down, &sc.y)], m, mode)?;
            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.pre_attn);
            p.dispatch_at(
                &res_pipe,
                &[
                    sc.y.binding(),
                    sc.x.binding(),
                    l.post_ff.binding(),
                    next_norm.binding(),
                    sc.h.binding(),
                ],
                &[],
                Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (832, 1, 1) },
            )?;
            p.memory_barrier()?;
            if let (Some(d), Some(ds)) = (&self.draft, &sc.draft)
                && let Some(tap) =
                    d.config.target_layer_ids.iter().position(|&id| id == i)
            {
                df::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    p,
                    &sc.x,
                    &ds.aux_prefill,
                    self.h,
                    1,
                    d.config.target_layer_ids.len(),
                    tap,
                    0,
                    m,
                )?;
            }
        }
        mode.sets_chunked(ctx, p, &[(&self.output, &sc.verify_logits)], &sc.h, m)?;
        p.memory_barrier()?;
        self.apply_logits(ctx, p, &sc.verify_logits, m)
    }

    #[cfg(target_os = "linux")]
    fn compact_tree_state(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &GlimmerGraphState,
        sc: &GlimmerGraphScratch,
        pos0: usize,
        path_nodes: &[u32],
    ) -> Result<()> {
        let keep_len = path_nodes.len();
        ensure!((1..=VERIFY).contains(&keep_len), "invalid tree keep_len={keep_len}");
        let needs_compact =
            path_nodes.iter().enumerate().any(|(j, &n)| n as usize != j);
        if needs_compact {
            sc.tree
                .path_nodes
                .view(0, &[keep_len])?
                .write_bytes(bytemuck::cast_slice(path_nodes))?;
            let kv_pipe =
                ctx.pipeline("glimmer_kv_compact_tree", "", MslVersion::V3_1)?;
            for [k, v] in &s.kv {
                p.dispatch_at(
                    &kv_pipe,
                    &[k.binding(), v.binding(), sc.tree.path_nodes.binding()],
                    &[&u32_bytes(pos0), &u32_bytes(k.shape()[0]), &u32_bytes(keep_len)],
                    Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (128, 1, 1) },
                )?;
            }
            if let (Some(d), Some(ds)) = (&self.draft, &sc.draft) {
                let row_u32s = (d.config.target_layer_ids.len() * self.h) / 2;
                let aux_pipe =
                    ctx.pipeline("glimmer_aux_compact_tree", "", MslVersion::V3_1)?;
                p.dispatch_at(
                    &aux_pipe,
                    &[ds.aux_prefill.binding(), sc.tree.path_nodes.binding()],
                    &[&u32_bytes(row_u32s), &u32_bytes(keep_len)],
                    Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
                )?;
            }
            p.memory_barrier()?;
        }
        if let (Some(d), Some(ds), Some(state)) = (&self.draft, &sc.draft, &s.draft) {
            d.materialize_ctx(
                ctx,
                p,
                state,
                ds,
                &ds.aux_prefill,
                keep_len,
                Arg::Const(keep_len),
                pos0,
                0,
                &sc.dequant,
            )?;
            p.memory_barrier()?;
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_assistant_tree_into(
        &self,
        ctx: &MetalContext,
        p: &ComputePass<'_>,
        s: &GlimmerGraphState,
        sc: &GlimmerGraphScratch,
        base_pos: usize,
        anchor: u32,
        budget: usize,
        depth: usize,
        min_logp: f32,
    ) -> Result<()> {
        let d = self.draft.as_ref().context("missing Glimmer assistant")?;
        let state = s.draft.as_ref().context("missing assistant state")?;
        let ds = sc.draft.as_ref().context("missing assistant scratch")?;
        let mut ids = [d.config.mask_token_id; VERIFY];
        ids[0] = anchor;
        ds.block_ids.view(0, &[VERIFY])?.write_bytes(bytemuck::cast_slice(&ids))?;
        gemma4::embed(ctx, p, &self.embed, &ds.block_ids, &sc.x, VERIFY, 1.0)?;
        p.memory_barrier()?;
        glm53::to_bf16(ctx, p, &sc.x, &ds.x, VERIFY * self.h)?;
        p.memory_barrier()?;
        let pred = d.encode_draft_block_body(
            ctx,
            p,
            state,
            ds,
            Pos::host(base_pos),
            0,
            depth,
            &sc.dequant,
        )?;
        df::cast_bf16_to_f32(ctx, p, &pred, &sc.x, depth * self.h)?;
        p.memory_barrier()?;
        let logits = ds.pred_logits.view(0, &[depth * self.vocab_size])?;
        GemvMode::WideVerify.sets_chunked(
            ctx,
            p,
            &[(&self.output, &logits)],
            &sc.x,
            depth,
        )?;
        d.encode_draft_tree_tail(
            ctx,
            p,
            ds,
            &pred,
            &logits,
            df::TopkLayout::Full,
            &ds.block_ids,
            depth,
            budget,
            min_logp,
            &sc.tree.tokens,
            &sc.tree.parents,
            &sc.tree.depths,
            &sc.tree.masks,
            &sc.tree.meta,
            &sc.dequant,
        )
    }

    #[cfg(target_os = "linux")]
    fn collect_tree(&self, sc: &mut GlimmerGraphScratch) -> Result<Vec<u32>> {
        let meta = sc.tree.meta.view(0, &[2])?.to_u32()?;
        let tree_len = (meta[0] as usize).min(VERIFY);
        if tree_len < 2 {
            sc.tree.host = None;
            return Ok(vec![]);
        }
        let tokens = sc.tree.tokens.view(0, &[tree_len])?.to_u32()?;
        let parents = sc.tree.parents.view(0, &[tree_len])?.to_u32()?;
        let tree = VerifyTree::from_tokens_parents(tokens, parents)?;
        let primary = tree.primary_chain();
        sc.tree.host = Some(tree);
        Ok(primary)
    }

    fn collect_assistant(
        &self,
        sc: &mut GlimmerGraphBatchScratch,
        n: usize,
    ) -> Result<Vec<u32>> {
        let gate = VerifyCost::DEFAULT.gate(self.draft_gate, self.draft.as_ref());
        Proposals::new(&sc.scratch.proposals, &sc.scratch.probs).stage(
            n,
            gate,
            &mut sc.sampling.staged,
        )
    }

    /// For an in-flight verification the GPU selects the anchor and writes
    /// its absolute position. Only the verifier writes the target KV rings.
    #[allow(clippy::too_many_arguments)]
    fn encode_assistant<'a>(
        &self,
        ctx: &'a MetalContext,
        s: &GlimmerGraphState,
        sc: &GlimmerGraphBatchScratch,
        n: usize,
        params: &SamplingParams,
        first: Option<u32>,
        rows: usize,
    ) -> Result<EncodedPass<'a>> {
        use crate::kernels::spec::{SLOT_ACCEPTED, ctrl_word, slot_pos, spec_accept};
        let d = self.draft.as_ref().context("missing Glimmer assistant")?;
        let state = s.draft.as_ref().context("missing assistant state")?;
        let ds = sc.scratch.draft.as_ref().context("missing assistant scratch")?;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        let word;
        let base = if let Some(token) = first {
            let mut ids = [d.config.mask_token_id; VERIFY];
            ids[0] = token;
            ds.block_ids.view(0, &[VERIFY])?.write_bytes(bytemuck::cast_slice(&ids))?;
            Pos::host(s.pos)
        } else {
            let draws = sc.draws.view(0, &[rows])?;
            let ids = sc.scratch.tokens.view(0, &[rows])?;
            let ctrl = &sc.scratch.draft_ctrl;
            spec_accept(ctx, &p, &draws, &ids, ctrl, s.pos, 1, 1)?;
            p.level_barrier(&[ctrl])?;
            let accepted = ctrl_word(ctrl, SLOT_ACCEPTED)?;
            word = ctrl_word(ctrl, slot_pos(0))?;
            df::fill_block_ids_u32(
                ctx,
                &p,
                Some(&draws),
                &ds.block_ids,
                Arg::Gpu(&accepted),
                d.config.mask_token_id,
                VERIFY,
            )?;
            p.level_barrier(&[&ds.block_ids])?;
            Pos::gpu(&word, s.pos + 1, s.pos + rows)
        };
        gemma4::embed(ctx, &p, &self.embed, &ds.block_ids, &sc.scratch.x, VERIFY, 1.0)?;
        p.memory_barrier()?;
        glm53::to_bf16(ctx, &p, &sc.scratch.x, &ds.x, VERIFY * self.h)?;
        p.memory_barrier()?;
        let pred = d.encode_draft_block_body(
            ctx,
            &p,
            state,
            ds,
            base,
            0,
            n,
            &sc.scratch.dequant,
        )?;
        df::cast_bf16_to_f32(ctx, &p, &pred, &sc.scratch.x, n * self.h)?;
        p.memory_barrier()?;
        let logits = ds.pred_logits.view(0, &[n * self.vocab_size])?;
        GemvMode::WideVerify.sets_chunked(
            ctx,
            &p,
            &[(&self.output, &logits)],
            &sc.scratch.x,
            n,
        )?;
        d.encode_draft_block_tail(
            ctx,
            &p,
            ds,
            &pred,
            &logits,
            df::TopkLayout::Full,
            &ds.block_ids,
            n,
            params,
            state.next_rng_step(n),
            &sc.scratch.proposals.view(0, &[n])?,
            &sc.scratch.probs.view(0, &[n])?,
            &sc.sampling.dists,
            &sc.scratch.dequant,
        )?;
        p.end()
    }

    fn batch_dflash2_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var_os("LILY_BATCH_DFLASH2").is_none_or(|v| v != "0")
        })
    }

    /// Run DFlash2 for `2..=DEFAULT_MAX_BATCH` concurrent sessions in one shared
    /// GPU pass: one weight read for all 5 assistant layers (`batch * 16` rows)
    /// and one weight read for `lm_head` (`sum(n_i) <= 15` rows).
    pub(crate) fn draft_batch_assistant(
        &self,
        ctx: &MetalContext,
        sc: &mut GlimmerGraphBatchScratch,
        requests: &mut [DraftRequest<'_, GlimmerGraphState>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        #[cfg(target_os = "linux")]
        {
            sc.scratch.tree.host = None;
        }
        if !Self::batch_dflash2_enabled() || requests.len() < 2 {
            return Ok(None);
        }
        let Some(d) = self.draft.as_ref() else {
            return Ok(None);
        };
        let max_batch = match sc.scratch.draft.as_ref() {
            Some(ds) => ds.max_batch.min(DEFAULT_MAX_BATCH),
            None => return Ok(None),
        };
        if requests.len() > max_batch {
            return Ok(None);
        }
        let max_slots = self.max_batch_rows();
        if requests.iter().any(|r| r.slot >= max_slots) {
            return Ok(None);
        }

        let mut counts = [0usize; DEFAULT_MAX_BATCH];
        let mut active = [0usize; DEFAULT_MAX_BATCH];
        let mut batch = 0usize;
        let mut total_pred = 0usize;
        for (idx, req) in requests.iter().enumerate() {
            let n = req
                .drafts
                .min(self.max_drafts())
                .min(self.max_seq.saturating_sub(req.state.pos + 1));
            if n > 0 {
                ensure!(
                    (req.first as usize) < self.vocab_size,
                    "invalid Glimmer anchor"
                );
                if req.state.draft.is_none() {
                    return Ok(None);
                }
                active[batch] = idx;
                batch += 1;
                total_pred += n;
            }
            counts[idx] = n;
        }
        if batch < 2 || total_pred >= VERIFY {
            return Ok(None);
        }
        let active = &active[..batch];

        for req in requests.iter() {
            self.ensure_batch_slot(ctx, sc, req.slot)?;
            sc.sessions[req.slot].staged.clear();
        }

        let ds = sc.scratch.draft.as_ref().context("missing assistant scratch")?;
        let total_block_rows = batch * VERIFY;

        let mut ids = [d.config.mask_token_id; DEFAULT_MAX_BATCH * VERIFY];
        for (bi, &idx) in active.iter().enumerate() {
            ids[bi * VERIFY] = requests[idx].first;
        }
        let block_ids_view = ds.block_ids.view(0, &[total_block_rows])?;
        block_ids_view.write_bytes(bytemuck::cast_slice(&ids[..total_block_rows]))?;

        let first_draft =
            requests[active[0]].state.draft.as_ref().expect("checked above");
        let mut state_pos = [(first_draft, 0usize); DEFAULT_MAX_BATCH];
        for (bi, &idx) in active.iter().enumerate() {
            let s = &requests[idx].state;
            state_pos[bi] = (s.draft.as_ref().expect("checked above"), s.pos);
        }

        let p = ctx.begin_concurrent()?;
        p.set_short();
        gemma4::embed(
            ctx,
            &p,
            &self.embed,
            &block_ids_view,
            &sc.scratch.x,
            total_block_rows,
            1.0,
        )?;
        p.memory_barrier()?;
        glm53::to_bf16(ctx, &p, &sc.scratch.x, &ds.x, total_block_rows * self.h)?;
        p.memory_barrier()?;

        let all_norm = d.encode_draft_block_body_batch(
            ctx,
            &p,
            &state_pos[..batch],
            ds,
            0,
            &sc.scratch.dequant,
        )?;

        let mut pred_offs = [0usize; DEFAULT_MAX_BATCH];
        let mut pred_views: [Option<Tensor>; DEFAULT_MAX_BATCH] =
            std::array::from_fn(|_| None);
        let mut off = 0usize;
        for (bi, &idx) in active.iter().enumerate() {
            let n = counts[idx];
            pred_offs[bi] = off;
            let pred_bi = all_norm.view((bi * VERIFY + 1) * self.h, &[n, self.h])?;
            let x_dst = sc.scratch.x.view(off * self.h, &[n * self.h])?;
            df::cast_bf16_to_f32(ctx, &p, &pred_bi, &x_dst, n * self.h)?;
            pred_views[bi] = Some(pred_bi);
            off += n;
        }
        p.memory_barrier()?;

        let all_logits = ds.pred_logits.view(0, &[total_pred * self.vocab_size])?;
        GemvMode::WideVerify.sets_chunked(
            ctx,
            &p,
            &[(&self.output, &all_logits)],
            &sc.scratch.x,
            total_pred,
        )?;

        for (bi, &idx) in active.iter().enumerate() {
            let n = counts[idx];
            let pred_off = pred_offs[bi];
            let req = &requests[idx];
            let state = req.state.draft.as_ref().expect("checked above");
            let pred_bi = pred_views[bi].as_ref().expect("populated above");
            let logits_bi = ds
                .pred_logits
                .view(pred_off * self.vocab_size, &[n * self.vocab_size])?;
            let blk_ids_bi = ds.block_ids.view(bi * VERIFY, &[VERIFY])?;
            let out_tok = sc.scratch.proposals.view(pred_off, &[n])?;
            let out_prob = sc.scratch.probs.view(pred_off, &[n])?;
            d.encode_draft_block_tail(
                ctx,
                &p,
                ds,
                pred_bi,
                &logits_bi,
                df::TopkLayout::Full,
                &blk_ids_bi,
                n,
                &req.params,
                state.next_rng_step(n),
                &out_tok,
                &out_prob,
                &sc.sessions[req.slot].dists,
                &sc.scratch.dequant,
            )?;
            if bi + 1 < batch {
                p.memory_barrier()?;
            }
        }
        p.end()?.commit()?.wait()?;

        let gate = VerifyCost::DEFAULT.gate(self.draft_gate, self.draft.as_ref());
        let mut results = vec![Vec::new(); requests.len()];
        for (bi, &idx) in active.iter().enumerate() {
            let n = counts[idx];
            let pred_off = pred_offs[bi];
            let slot = requests[idx].slot;
            let prop_v = sc.scratch.proposals.view(pred_off, &[n])?;
            let prob_v = sc.scratch.probs.view(pred_off, &[n])?;
            results[idx] = Proposals::new(&prop_v, &prob_v).stage(
                n,
                gate,
                &mut sc.sessions[slot].staged,
            )?;
        }
        Ok(Some(results))
    }
}
