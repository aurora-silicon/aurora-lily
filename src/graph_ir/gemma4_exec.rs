//! Standalone Graph IR execution engine for validated Gemma 4
//! [`ModelGraphSpec`]s (dense E2B/E4B + PLE and MoE 26B-A4B, both GGUF and
//! native oMLX/MLX safetensors, plus optional `mmproj` vision/audio towers).
//!
//! This module drives Lily's native Gemma 4 and GLM 5.3 Vulkan kernels directly
//! from the validated [`ModelGraphSpec`] (tensor names, layer schedule,
//! dimensions, sliding-window flags, shared-KV sources, and logit softcap) and
//! [`crate::gemma4::config::Config`] metadata, with zero dependency on
//! `crate::gemma4::Gemma4Model` or `crate::gemma4::engine`.
//!
//! All fast paths from the dedicated Gemma 4 backend are preserved verbatim:
//! - F32 activations, raw RMSNorm weights (`w`, not `1 + w`), `sqrt(hidden)`
//!   embedding scale, weightless V-norm, unit attention scale (`1.0`),
//!   per-layer RoPE base with proportional `rope_freqs`, and final logit
//!   softcapping.
//! - Zero-copy `gguf::Mapped::map` weight loading, including optional
//!   `layer_output_scale.weight`, `rope_freqs.weight`, `k_eq_v` (absent
//!   `attn_v`), shared KV layers (`kv_source_layer`), fused 3D
//!   `ffn_gate_up_exps` / `ffn_down_exps`, and PLE tables.
//! - Native oMLX / MLX safetensors loading via [`Gemma4GraphExec::load_mlx_with_options`]
//!   with affine (`2/3/4/5/6/8`-bit, `group_size ∈ {32, 64, 128}`), MXFP8,
//!   BF16, F16, and F32 weights, expert-by-expert streaming of `switch_glu`
//!   tensors, and chunked MLX MoE dispatch.
//! - Multimodal `mmproj` (`gemma4v` vision + `gemma4a` audio) loading, lazy
//!   encoder scratch, soft-token scatter, PLE token zeroing, and non-causal
//!   sliding-window attention across image spans on 26B-A4B / 31B.
//! - [`PREFILL_CHUNK`] = 1024 with [`ATTN_ROWS`] = 256 inner attention turns
//!   and 1-layer prefill pass pipelining (2 passes in flight).
//! - M5 Max and M4 dispatch paths: `q8x` Q5_K GEMVs on `!ctx.g16()`,
//!   `gemv_g16` on M4, `cmat_q5_k_raw`, shared `xb` scratch with
//!   `glm53::gemm_bx`, `post_attn_q8x` / `ffn_out_q8x` pre-packing,
//!   `moe_gate_up_xh` / `moe_down_xh` (IQ2_XXS/IQ4_NL),
//!   `moe_gate_up_q8x` / `moe_down` (Q5_K/Q8_0/G16), and `moe_grouped_slotted`
//!   for prefill.
//! - Pipelined single-token GPU decode and continuous row batching via
//!   [`crate::engine::rows`].

use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
#[cfg(target_os = "macos")]
use objc2_metal::MTLBuffer;

use crate::embeddinggemma2::mmproj::{AudioConfig, VisionConfig};
use crate::embeddinggemma2::multimodal::MmProj;
use crate::engine::cache::host_copy;
use crate::engine::media::{MediaSpan, PreparedMedia};
use crate::engine::{
    CountsSlot, Draw, PrefixVisitor, Segment, VerifyBlock, VisionTower, checkpoint,
    rows, scheduling,
};
use crate::experts::expert_cache::plan::{self, PrefillPolicy, SlabPlan};
use crate::experts::expert_cache::{
    BorrowBudget, ExpertBorrowStats, ExpertCache, ExpertCacheBuilder,
};
#[cfg(target_os = "linux")]
use crate::gemma4::ane_prefill::{Gemma4AneLayerWeights, Gemma4AnePrefill};
use crate::gemma4::config::{Config, k_rot_of};
use crate::gemma4::draft;
use crate::gemma4::tokenizer;
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::graph_ir::engine::ExecutorMemory;
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::state::{LayerStatePlan, UnifiedSnapshot, UnifiedState};
use crate::graph_ir::vision::MultimodalTower;
use crate::kernels::gemma4::{self as g4, AttnShape};
use crate::kernels::glm53::{self as k, QWeight, QWeightLayout};
use crate::kernels::projection::{ProjectionRows, gemv_chunks, row_chunks};
use crate::kernels::sample::{SamplerScratch, SamplingParams, sample_f32, samples};
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

#[cfg(target_os = "linux")]
mod ane;
mod layer_major;
mod load;
mod speculation;

use self::layer_major::LayerGroupScratch;
use self::speculation::Gemma4GraphDraft;

/// Prompt prefill chunk size. Each routed expert's weights are decoded once
/// per chunk, so 1024-row chunks substantially outperform 256-row chunks on
/// both UD-IQ2_M and UD-Q5_K_M.
pub(crate) const PREFILL_CHUNK: usize = 1024;

/// Maximum rows a single forward pass may take when a non-causal vision span
/// runs as one chunk (`crate::embeddinggemma2::media::MAX_SOFT_TOKENS = 1120`).
pub(crate) const MAX_RUN_ROWS: usize = crate::embeddinggemma2::media::MAX_SOFT_TOKENS;

/// Inner K/V store and attention turn size within a prefill chunk so each
/// sliding-window ring only needs `window + ATTN_ROWS` slots (unless trailing
/// shared-KV layers require `window + PREFILL_CHUNK` or non-causal vision
/// requires `window + MAX_RUN_ROWS`).
pub(crate) const ATTN_ROWS: usize = 256;

/// Default exact-GEMV row cap for decode, verify, and narrow-RAM devices.
pub(crate) const MAX_ROWS: usize = k::GEMV_MAX_ROWS;

/// Maximum verify / packed-row width supported by the exact GEMV scratch path.
pub(crate) const WIDE_VERIFY_ROWS: usize = 16;

/// Maximum sequence length served by Gemma 4 kernels.
pub(crate) const MAX_SEQ: usize = crate::kernels::attention::MAX_SEQ;

/// A draft is proposed only when the draft model's probability of it is at
/// least this; greedy chains stop at the first draft below it.
const DRAFT_MIN_PROB: f32 = 0.3;

/// Reserved GPU bytes for argument arenas of in-flight passes when fitting
/// memory limits and sizing ANE.
const PASS_ARENAS: usize = 4 << 20;

/// On a 16 GB tier 512-row runs prefill a 4K prompt 22% faster than 256-row
/// ones for ~3.6K tokens of its 25K context (UD-IQ2_M, 2026-11-15). Preserve
/// 16K tokens, or the shortest run's context when that is less.
const PROMPT_RUN_POLICY: PrefillPolicy = PrefillPolicy::KeepContext(RUN_CONTEXT);

/// The context [`PROMPT_RUN_POLICY`] keeps before it widens a run.
const RUN_CONTEXT: usize = 16384;

/// Rows a state of `context` tokens may grow to with default narrow lookahead.
fn capacity_cap(context: usize) -> usize {
    context.saturating_add(MAX_ROWS).min(MAX_SEQ)
}

/// Drafts a verify pass from position `pos` may carry within `max_capacity`.
fn drafts_fit(pos: usize, max_capacity: usize, n: usize) -> usize {
    n.min(max_capacity.saturating_sub(pos + 1))
}

/// Returns `(max_external_drafts, verify_max_rows)` for Gemma 4 given whether
/// the device qualifies for wide verify windows (`>= 48 GiB`, no memory limit).
fn draft_caps(wide_ok: bool) -> (usize, usize) {
    if wide_ok {
        (draft::MTP_MAX_DRAFTS, WIDE_VERIFY_ROWS)
    } else {
        (draft::MAX_DRAFTS, MAX_ROWS)
    }
}

/// GPU bytes per token of context added by decode attention partials.
fn partial_bytes_per_token(cfg: &Config) -> u64 {
    let d = cfg.head_dim.max(cfg.head_dim_swa);
    (4 * g4::attn_partial_len(MAX_ROWS, cfg.n_head, d, 1) / g4::ATTN_CHUNK) as u64 + 1
}

/// Fails if any token id is outside the model vocabulary.
fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

/// Writes `words` into the prefix of a U32 GPU tensor.
fn write_u32s(t: &Tensor, words: &[u32]) -> Result<()> {
    ensure!(
        t.dtype() == DType::U32 && t.numel() >= words.len(),
        "word buffer of {} {:?} cannot hold {} u32s",
        t.numel(),
        t.dtype(),
        words.len()
    );
    t.view(0, &[words.len()])?.write_bytes(bytemuck::cast_slice(words))
}

/// Copies `bytes` from a live mapped GPU tensor into a host `Vec<u8>`.
fn copy_gpu_to_host_at(
    src: &Tensor,
    src_off: usize,
    dst: &mut [u8],
    dst_off: usize,
    bytes: usize,
) {
    assert!(src_off <= src.byte_len() && bytes <= src.byte_len() - src_off);
    assert!(dst_off <= dst.len() && bytes <= dst.len() - dst_off);
    // SAFETY: `src` is an idle host-visible GPU allocation and `dst` is an
    // independent owned host slice.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.contents_ptr().add(src_off),
            dst.as_mut_ptr().add(dst_off),
            bytes,
        );
    }
}

/// Slots allocated in each sliding-window layer's ring buffer. Models with
/// trailing shared-KV layers (E4B / E2B) keep `window + PREFILL_CHUNK` so an
/// entire prefill chunk's K/V stays live for later shared-KV layers.
fn ring_slots(cfg: &Config) -> usize {
    if cfg.shared_kv_layers > 0 {
        cfg.window + PREFILL_CHUNK
    } else {
        cfg.window + ATTN_ROWS
    }
}

/// Ring slots accounting for non-causal vision spans (up to [`MAX_RUN_ROWS`]
/// tokens) on models with `cfg.vision_non_causal()`.
fn ring_slots_for(cfg: &Config, has_non_causal_vision: bool) -> usize {
    if has_non_causal_vision && cfg.vision_non_causal() {
        cfg.window + MAX_RUN_ROWS
    } else {
        ring_slots(cfg)
    }
}

/// Longest context (multiple of 256 tokens, at most the model's and `MAX_SEQ`)
/// whose session peak and attention partials fit inside `room` bytes.
fn fit_tokens_with_ring(
    cfg: &Config,
    room: u64,
    checkpoints: usize,
    swa_ring_slots: usize,
) -> usize {
    let peak = |c: usize| session_peak_with_ring(cfg, c, checkpoints, swa_ring_slots);
    let per_token = (peak(256) - peak(0)) / 256 + partial_bytes_per_token(cfg);
    let rows = room.saturating_sub(peak(0)) / per_token.max(1);
    let context = (rows as usize).saturating_sub(MAX_ROWS) / 256 * 256;
    context.min(cfg.context_length).min(MAX_SEQ)
}

/// GPU bytes of one session's caches for `capacity` tokens and `checkpoints`
/// snapshots of the sliding-window rings plus `h_last`.
///
/// Accounts for global `RowMajorKv` storing K at `cfg.k_cache_width(il)` and V
/// at `cfg.kv_width(il)` F16 elements per token (and SWA `RowMajorRingKv`
/// storing both at `cfg.kv_width(il)`, which equals `cfg.k_cache_width(il)`).
fn session_bytes_with_ring(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    swa_ring_slots: usize,
) -> u64 {
    let per_row = |swa: bool| -> usize {
        (0..cfg.n_kv_layers())
            .filter(|&il| cfg.swa[il] == swa)
            .map(|il| {
                cfg.k_cache_width(il).saturating_add(cfg.kv_width(il)).saturating_mul(2)
            })
            .fold(0, usize::saturating_add)
    };
    let global = per_row(false) as u64;
    let ring = per_row(true) as u64;
    let hidden = 4u64.saturating_mul(cfg.hidden as u64);
    let live = global
        .saturating_mul(capacity as u64)
        .saturating_add(ring.saturating_mul(swa_ring_slots as u64))
        .saturating_add(hidden);
    let snapshot = ring.saturating_mul(cfg.window as u64).saturating_add(hidden);
    crate::engine::memory::with_snapshots(live, snapshot, checkpoints)
}

/// Peak GPU bytes of one session on its way to `capacity` tokens, counting the
/// widest global layer held twice while `ensure_capacity` replaces it.
fn session_peak_with_ring(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    swa_ring_slots: usize,
) -> u64 {
    let widest = (0..cfg.n_kv_layers())
        .filter(|&il| !cfg.swa[il])
        .map(|il| cfg.k_cache_width(il).saturating_add(cfg.kv_width(il)))
        .max()
        .unwrap_or(0);
    session_bytes_with_ring(cfg, capacity, checkpoints, swa_ring_slots).saturating_add(
        2u64.saturating_mul(widest as u64).saturating_mul(capacity as u64),
    )
}

/// Widest row width an int8 `q8x` activation buffer must hold.
fn q8_width(cfg: &Config) -> usize {
    cfg.hidden.max(cfg.max_q_width()).max(cfg.max_ff())
}

struct MoeLayerW {
    post_ffw_norm_1: Tensor,
    router: QWeight,
    /// `ffn_gate_inp.scale / sqrt(hidden)`: the router input's norm weight.
    router_w: Tensor,
    pre_ffw_norm_2: Tensor,
    gate_up_exps: QWeight,
    down_exps: QWeight,
    /// Optional slot remapping table (`U32 [n_expert]`) when streaming experts.
    slot_of: Option<Tensor>,
    n_slots: usize,
    down_scale: Tensor,
    post_ffw_norm_2: Tensor,
}

struct PleLayerW {
    inp_gate: QWeight,
    proj: QWeight,
    post_norm: Tensor,
}

struct PleGlobalW {
    tok_embd: QWeight,
    model_proj: QWeight,
    proj_norm: Tensor,
}

struct LayerW {
    attn_norm: Tensor,
    q: QWeight,
    /// `None` when `!cfg.has_kv(il)` (shared KV layer).
    k: Option<QWeight>,
    /// `None` when V reuses K (`k_eq_v`) or on shared KV layers.
    v: Option<QWeight>,
    o: QWeight,
    q_norm: Tensor,
    /// `None` when `!cfg.has_kv(il)`.
    k_norm: Option<Tensor>,
    post_attn_norm: Tensor,
    ffn_norm: Tensor,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    moe: Option<MoeLayerW>,
    post_ffw_norm: Tensor,
    ple: Option<PleLayerW>,
    out_scale: Tensor,
    rope_base: f32,
}

/// Which rows' logits a forward step computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Logits {
    None,
    Last,
    All,
}

/// One contiguous run of rows belonging to a single session inside a packed
/// activation tensor.
#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Gemma4GraphState,
    /// Sequence position of the run's first row. A layer-major prefill runs
    /// chunks ahead of the position the state has committed.
    pos: usize,
    offset: usize,
    len: usize,
}

impl<'a> ExecRun<'a> {
    /// A run that continues `state` at its own position.
    fn new(state: &'a Gemma4GraphState, offset: usize, len: usize) -> Self {
        Self { state, pos: state.core.pos(), offset, len }
    }
}

/// Zero-allocation run container for single-sequence and small batched steps.
#[derive(Clone, Copy)]
enum ExecRuns<'a> {
    Single(ExecRun<'a>),
    Slice(&'a [ExecRun<'a>]),
}

/// Packed run layout decoupled from `crate::engine::rows::Layout` so both
/// `rows::DeviceGraph` and direct `encode_batch` callers share one encoder.
struct ExecLayout<'a> {
    runs: ExecRuns<'a>,
    total_len: usize,
    sessions: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Gemma4GraphState, len: usize) -> Self {
        Self {
            runs: ExecRuns::Single(ExecRun::new(state, 0, len)),
            total_len: len,
            sessions: false,
        }
    }

    /// [`Self::sequence`] for a chunk that starts at `pos`, past chunks the
    /// state does not count yet.
    fn sequence_at(state: &'a Gemma4GraphState, pos: usize, len: usize) -> Self {
        Self {
            runs: ExecRuns::Single(ExecRun { state, pos, offset: 0, len }),
            total_len: len,
            sessions: false,
        }
    }

    fn as_slice(&self) -> &[ExecRun<'a>] {
        match &self.runs {
            ExecRuns::Single(r) => std::slice::from_ref(r),
            ExecRuns::Slice(s) => s,
        }
    }

    fn chunks(&self, limit: usize) -> impl Iterator<Item = (ExecRun<'a>, usize)> + '_ {
        self.as_slice().iter().copied().flat_map(move |run| {
            (0..run.len).step_by(limit).map(move |within| {
                (
                    ExecRun {
                        state: run.state,
                        pos: run.pos + within,
                        offset: run.offset + within,
                        len: (run.len - within).min(limit),
                    },
                    within,
                )
            })
        })
    }
}

/// Standalone Gemma 4 execution engine driven by a validated [`ModelGraphSpec`].
pub(crate) struct Gemma4GraphExec {
    cfg: Config,
    kv_source: Vec<usize>,
    checkpoint_id: String,
    mapped: Option<Mapped>,
    mlx_buffers: Vec<Buffer>,
    stop_ids: Vec<u32>,
    layers: Vec<LayerW>,
    /// Token embedding, also used as the LM head when `lm_head` is `None`.
    embed: QWeight,
    /// Optional untied LM head when `spec.embeddings.lm_head` is present or
    /// an MLX checkpoint sets `tie_word_embeddings: false`.
    lm_head: Option<QWeight>,
    /// Per-layer embedding global weights (dense E2B / E4B).
    ple: Option<PleGlobalW>,
    output_norm: Tensor,
    /// Optional proportional RoPE frequency factors (`rope_freqs.weight`).
    rope_freqs: Option<Tensor>,
    embed_scale: f32,
    softcap: f32,
    swa_ring_slots: usize,
    prefill_rows: usize,
    /// Prompt tokens a layer-major prefill takes together, 0 without one. The
    /// loader sets it where its memory plan has room for the streams.
    layer_group: usize,
    verify_max_rows: usize,
    draft: Option<Gemma4GraphDraft>,
    /// Optional multimodal projector (`gemma4v` vision and/or `gemma4a` audio
    /// tower) wrapped in the unified [`MultimodalTower`] substrate.
    vision: MultimodalTower,
    drafts: usize,
    draft_min_prob: f32,
    memory_limit: Option<u64>,
    acquire_reserve: Option<u64>,
    context_cap: usize,
    /// Optional SSD streaming cache for fused GGUF MoE routed experts.
    expert_cache: Option<ExpertCache>,
    /// Q5_K attention and dense projections over int8 `q8x` activations on
    /// non-G16 GPUs (M5 Max).
    q8x: bool,
    /// Q5_K routed expert gate/up over int8 `q8x` activations on non-G16 GPUs.
    q8x_experts: bool,
    /// IQ2_XXS expert gate/up and IQ4_NL down over f16 `xh` activations on
    /// non-G16 GPUs.
    xh_experts: bool,
    /// Optional H16/H17 ANE prefill accelerator for dense GeGLU and attention
    /// projections on Linux non-matrix-unit Apple Silicon GPUs.
    #[cfg(target_os = "linux")]
    ane: Option<Gemma4AnePrefill>,
}

impl Gemma4GraphExec {
    pub(in crate::graph_ir) fn decode_limits(
        &self,
    ) -> crate::graph_ir::engine::DecodeLimits {
        crate::graph_ir::engine::DecodeLimits {
            max_seq: self.context_cap(),
            gpu_decode: true,
        }
    }
}

impl ExecutorMemory for Gemma4GraphExec {
    /// Global-layer F16 K+V bytes per token (sliding-window rings are fixed size),
    /// matching [`LayerStatePlan::bytes_per_token`] for [`Self::state_plans`].
    fn bytes_per_token(&self) -> usize {
        (0..self.cfg.n_kv_layers())
            .filter(|&il| !self.cfg.swa[il])
            .map(|il| 2 * (self.cfg.k_cache_width(il) + self.cfg.kv_width(il)))
            .sum()
    }

    /// Active `--memory-limit-gb` cap in bytes, if configured.
    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    /// Owned `Rc` handles to every mapped/MLX GPU weight buffer and any loaded
    /// `mmproj` buffers (for `MemoryPolicy::weight_buffers`).
    fn weight_buffer_handles(&self) -> Vec<Buffer> {
        let mut out = match &self.mapped {
            Some(m) => m.buffers(),
            None => self.mlx_buffers.clone(),
        };
        out.extend(self.vision.weight_buffers());
        out
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// snapshots.
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64 {
        session_bytes_with_ring(&self.cfg, capacity, checkpoints, self.swa_ring_slots)
    }

    /// Sliding-window ring bytes for one session (cache-budget floor),
    /// matching the `RowMajorRingKv` allocations from [`Self::state_plans`].
    fn cache_budget_floor(&self) -> usize {
        let slots = self.swa_ring_slots;
        (0..self.cfg.n_kv_layers())
            .filter(|&il| self.cfg.swa[il])
            .map(|il| 4 * slots * self.cfg.kv_width(il))
            .sum()
    }

    fn kv_format_name(&self) -> &'static str {
        "f16"
    }

    /// Resident bytes held outside Vulkan's `current_allocated()` (`mmproj` is
    /// Vulkan-mapped via `Mapped::map`, so it is already counted in
    /// `ctx.current_allocated()` and [`Self::weight_buffer_handles`]).
    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    /// Peak reserve kept free for one session under a fitted memory limit.
    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn expert_cache(&self) -> Option<&ExpertCache> {
        self.expert_cache.as_ref()
    }
}

impl Gemma4GraphExec {
    /// Fits `context_cap` and `acquire_reserve` so one session's peak plus
    /// `allocated` (weights, scratch, arenas, and non-Vulkan ANE) fits `limit`.
    pub(crate) fn fit_context(
        &mut self,
        limit: u64,
        allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let room = limit.saturating_sub(allocated);
        let context =
            fit_tokens_with_ring(&self.cfg, room, checkpoints, self.swa_ring_slots);
        ensure!(
            context >= 4096,
            "--memory-limit-gb {:.1} leaves {:.2} GB after {:.1} GB of weights and scratch: a context \
             of {context} tokens (lily wants at least 4096)",
            limit as f64 / (1u64 << 30) as f64,
            room as f64 / 1e9,
            allocated as f64 / 1e9
        );
        self.context_cap = context;
        self.acquire_reserve =
            Some(self.session_peak(capacity_cap(context), checkpoints) as u64);
        Ok(context)
    }

    /// Attaches a running GGUF [`ExpertCache`] and binds every MoE layer's
    /// `gate_up_exps` / `down_exps` views and `slot_of` tables to its bucket
    /// slabs.
    pub(crate) fn attach_expert_cache(&mut self, cache: ExpertCache) -> Result<()> {
        for (il, l) in self.layers.iter_mut().enumerate() {
            let Some(mw) = l.moe.as_mut() else {
                continue;
            };
            let (gu, dn, slot_of, n_slots) = cache.gguf_fused_layer_weights(il)?;
            mw.gate_up_exps = gu;
            mw.down_exps = dn;
            mw.slot_of = Some(slot_of);
            mw.n_slots = n_slots;
        }
        self.expert_cache = Some(cache);
        Ok(())
    }

    /// Dynamic KV/vision borrow stats when the SSD expert cache is active.
    #[allow(dead_code)]
    pub(crate) fn expert_borrow_stats(&self) -> Option<ExpertBorrowStats> {
        self.expert_cache.as_ref().and_then(ExpertCache::borrow_stats)
    }

    /// Notifies the active [`ExpertCache`] borrow manager BEFORE committing a
    /// KV allocation for `capacity` tokens (zero cost when `expert_cache` is
    /// Grows `state` capacity to at least `tokens`, deterministically
    /// reclaiming any conflicting borrowed expert slots BEFORE KV growth on
    /// low-RAM streaming loads.
    fn ensure_state_capacity(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= state.core.capacity() {
            return Ok(());
        }
        if let Some(cache) = &self.expert_cache {
            let state_id = state.borrow_state_id;
            return state.core.ensure_capacity_accounted(
                ctx,
                tokens,
                &mut state.accounted_kv_bytes,
                |bytes| cache.set_state_kv_bytes(state_id, bytes).map(drop),
            );
        }
        state.core.ensure_capacity(ctx, tokens)
    }

    /// Whether a vision tower is loaded on a model that runs non-causal SWA
    /// attention across image spans (26B-A4B / 31B).
    pub(crate) fn has_non_causal_vision(&self) -> bool {
        self.cfg.vision_non_causal() && self.vision.has_non_causal_vision()
    }

    /// Loaded vision tower hyperparameters, if any.
    #[allow(dead_code)]
    pub(crate) fn vision_config(&self) -> Option<&VisionConfig> {
        match &self.vision {
            MultimodalTower::Gemma4 { mmproj } => mmproj.cfg.vision.as_ref(),
            _ => None,
        }
    }

    /// Loaded audio tower hyperparameters, if any.
    #[allow(dead_code)]
    pub(crate) fn audio_config(&self) -> Option<&AudioConfig> {
        match &self.vision {
            MultimodalTower::Gemma4 { mmproj } => mmproj.cfg.audio.as_ref(),
            _ => None,
        }
    }

    /// Loaded vision tower summary for `Prefill::vision_tower`.
    pub(crate) fn vision_tower(&self) -> Option<VisionTower> {
        self.vision.vision_tower()
    }

    /// Loaded audio tower summary for `Prefill::audio_tower`.
    #[allow(dead_code)]
    pub(crate) fn audio_tower(&self) -> Option<VisionTower> {
        self.vision.audio_tower()
    }

    /// Maximum rows a single forward pass needs in scratch.
    pub(crate) fn max_run_rows(&self) -> usize {
        if self.has_non_causal_vision() {
            self.prefill_rows.max(MAX_RUN_ROWS)
        } else {
            self.prefill_rows.max(self.verify_max_rows)
        }
    }

    /// Model configuration parsed from the GGUF.
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Maximum sequence length served by this executor.
    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    /// Vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Sliding-window ring capacity in slots.
    #[allow(dead_code)]
    pub(crate) fn swa_ring_slots(&self) -> usize {
        self.swa_ring_slots
    }

    /// Maximum exact-GEMV verify rows.
    #[allow(dead_code)]
    pub(crate) fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    /// Emits the flat [`LayerStatePlan`] blueprint consumed by
    /// [`UnifiedState`]: one KV slot per transformer layer (`RowMajorKv` for
    /// global layers, `RowMajorRingKv` for sliding-window layers, `SharedKv`
    /// for shared-KV layers) plus one trailing `AuxTensor` slot for the F32
    /// `[hidden]` post-norm `h_last` vector.
    ///
    /// Global layers emit `k_dim = cfg.k_cache_width(il)` and
    /// `v_dim = cfg.kv_width(il)` F16 elements per row, matching
    /// `origin/main:src/gemma4/model.rs` and the Gemma 4 kernels' K cache
    /// stride byte-for-byte.
    pub(crate) fn state_plans(&self) -> Vec<LayerStatePlan> {
        let mut plans = Vec::with_capacity(self.cfg.n_layer + 1);
        for il in 0..self.cfg.n_layer {
            let plan = if !self.cfg.has_kv(il) {
                LayerStatePlan::SharedKv { source_layer: self.kv_source[il] }
            } else if self.cfg.swa[il] {
                LayerStatePlan::RowMajorRingKv {
                    kv_dim: self.cfg.kv_width(il),
                    dtype: DType::F16,
                    window: self.cfg.window,
                    ring_slots: self.swa_ring_slots,
                }
            } else {
                LayerStatePlan::RowMajorKv {
                    k_dim: self.cfg.k_cache_width(il),
                    v_dim: self.cfg.kv_width(il),
                    dtype: DType::F16,
                }
            };
            plans.push(plan);
        }
        plans.push(LayerStatePlan::AuxTensor {
            elems: self.cfg.hidden,
            dtype: DType::F32,
            snapshot: true,
        });
        plans
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Gemma4GraphState> {
        let max_capacity =
            self.context_cap.saturating_add(self.verify_max_rows).min(MAX_SEQ);
        let cap = capacity.max(1).min(max_capacity);
        let plans = self.state_plans();
        if let Some(cache) = &self.expert_cache {
            let state_id = cache.next_borrow_state_id();
            let init_bytes =
                session_bytes_with_ring(&self.cfg, cap, 0, self.swa_ring_slots);
            cache.set_state_kv_bytes(state_id, init_bytes)?;
            let mut state = match Gemma4GraphState::new_from_plans(
                ctx,
                &plans,
                cap,
                max_capacity,
                state_id,
                init_bytes,
            ) {
                Ok(state) => state,
                Err(err) => {
                    let _ = cache.set_state_kv_bytes(state_id, 0);
                    return Err(err);
                }
            };
            let actual_bytes = state.core.bytes() as u64;
            if actual_bytes != init_bytes {
                cache.set_state_kv_bytes(state_id, actual_bytes)?;
                state.accounted_kv_bytes = actual_bytes;
            }
            return Ok(state);
        }
        Gemma4GraphState::new_from_plans(ctx, &plans, cap, max_capacity, 0, 0)
    }

    /// Allocates reusable scratch buffers sized for `capacity` tokens.
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Gemma4GraphScratch> {
        let rows = self.max_run_rows();
        #[cfg(target_os = "linux")]
        let separate_m2 = self.ane.is_some();
        #[cfg(not(target_os = "linux"))]
        let separate_m2 = false;
        Gemma4GraphScratch::new_with_verify_and_m2(
            ctx,
            &self.cfg,
            capacity.max(1),
            rows,
            self.verify_max_rows,
            separate_m2,
        )
    }

    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    #[allow(dead_code)]
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane.as_ref().map_or(0, Gemma4AnePrefill::non_vulkan_resident_bytes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Gemma4GraphBatchScratch> {
        Gemma4GraphBatchScratch::new(ctx, self, capacity)
    }

    /// Borrowed references to the mapped text-weight or MLX GPU buffers.
    /// Prefer [`Self::weight_buffer_handles`] when `mmproj` buffers are also needed.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        match &self.mapped {
            Some(m) => m.buffers.iter().map(Rc::as_ref).collect(),
            None => self.mlx_buffers.iter().map(Rc::as_ref).collect(),
        }
    }

    /// Peak GPU bytes while a session grows to `capacity` tokens with
    /// `checkpoints` snapshots.
    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        session_peak_with_ring(&self.cfg, capacity, checkpoints, self.swa_ring_slots)
            as usize
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`.
    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    /// Peak memory reserve for session rotation with an explicit checkpoint count.
    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let cap_limit =
            self.context_cap.saturating_add(self.verify_max_rows).min(MAX_SEQ);
        let capacity = capacity_cap(max_seq).saturating_mul(2).max(64).min(cap_limit);
        self.session_peak(capacity, checkpoints)
    }

    /// Maximum rows allowed in a continuous-batching pass.
    pub(crate) fn max_batch_rows(&self) -> usize {
        // The expert cache and fitted loads reserve one live session.
        if self.memory_limit.is_some() || self.expert_cache.is_some() {
            0
        } else {
            self.verify_max_rows.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    /// Total activation rows that can verify independent requests in one pass.
    pub(crate) fn max_verify_batch_rows(&self, sc: &Gemma4GraphBatchScratch) -> usize {
        if self.max_batch_rows() == 0 {
            return 0;
        }
        sc.core.batch_draws.numel()
    }

    /// Maximum packed verify rows fitting attention partials at key end `end`.
    pub(crate) fn verify_rows_at(
        &self,
        sc: &Gemma4GraphBatchScratch,
        end: usize,
    ) -> usize {
        self.max_verify_batch_rows(sc)
            .min(sc.scratch.packed_rows_at(&self.cfg, &sc.core, end))
    }

    /// Maximum draft tokens allowed inside one packed verify block.
    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        self.verify_max_rows.saturating_sub(1)
    }

    /// Verifies multiple independent requests in one packed pass.
    #[allow(dead_code)]
    pub(crate) fn verify_batch(
        &self,
        ctx: &MetalContext,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        blocks: &mut [VerifyBlock<'_, Gemma4GraphState>],
    ) -> Result<Vec<u32>> {
        ensure!(
            blocks.iter().all(|b| b.row.state.spec.is_none()),
            "a verify pass is already pending"
        );
        let slots = self.max_batch_rows().min(scheduling::DEFAULT_MAX_BATCH);
        let end = blocks
            .iter()
            .map(|b| b.row.state.core.pos().saturating_add(1 + b.drafts.len()))
            .max()
            .unwrap_or(0);
        let width = self.verify_rows_at(batch_scratch, end);
        let n: usize = blocks.iter().map(|b| 1 + b.drafts.len()).sum();
        ensure!(
            (2..=slots).contains(&blocks.len()) && n <= width,
            "cannot verify {} requests in {n} rows (width {width})",
            blocks.len()
        );
        let mut last_slot = 0usize;
        let mut depth = 0usize;
        let mut ids = Vec::with_capacity(n);
        for (i, b) in blocks.iter().enumerate() {
            let row = &b.row;
            ensure!(
                row.slot < slots && blocks[..i].iter().all(|a| a.row.slot != row.slot),
                "invalid or duplicate verification slot {}",
                row.slot
            );
            let st = &*row.state;
            ensure!(
                st.core.pos() > 0
                    && st.core.capacity().saturating_sub(st.core.pos())
                        > b.drafts.len()
                    && b.drafts.len() <= self.max_verify_block_drafts(),
                "verification block {i} exceeds available rows"
            );
            last_slot = last_slot.max(row.slot);
            depth = depth.max(b.drafts.len());
            ids.push(row.token);
            ids.extend_from_slice(b.drafts);
        }
        check_tokens(&ids, self.cfg.vocab)?;
        if batch_scratch.sampler_at(last_slot).is_none() {
            batch_scratch.resize_session_slots(ctx, last_slot + 1)?;
        }
        let solo = batch_scratch.scratch.set_verify_rows(width);
        let res = (|| -> Result<Vec<u32>> {
            let core = &batch_scratch.core;
            let sc = &batch_scratch.scratch;
            sc.stage_tokens(core, &ids)?;
            let mut offset = 0usize;
            let mut run_buf = [ExecRun::new(&*blocks[0].row.state, 0, 0);
                scheduling::DEFAULT_MAX_BATCH];
            for (i, b) in blocks.iter().enumerate() {
                let len = 1 + b.drafts.len();
                run_buf[i] = ExecRun::new(&*b.row.state, offset, len);
                offset += len;
            }
            let exec_layout = ExecLayout {
                runs: ExecRuns::Slice(&run_buf[..blocks.len()]),
                total_len: n,
                sessions: true,
            };
            let pass = self.encode_exec_layout(
                ctx,
                batch_scratch,
                &exec_layout,
                &core.batch_tokens,
            )?;
            #[cfg(target_os = "linux")]
            let greedy_done = {
                let mut first: Option<&SamplerScratch> = None;
                let mut ok = true;
                for b in blocks.iter() {
                    if samples(b.row.draw.params) {
                        ok = false;
                        break;
                    }
                    let Some(s) = batch_scratch.sampler_at(b.row.slot) else {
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
                    let mut off = 0usize;
                    for b in blocks.iter() {
                        let row = &b.row;
                        if local <= b.drafts.len() {
                            let sampler =
                                batch_scratch.sampler_at(row.slot).with_context(
                                    || format!("missing batch sampler {}", row.slot),
                                )?;
                            let vocab = sampler.vocab();
                            let idx = off + local;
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
                        off += 1 + b.drafts.len();
                    }
                    if local < depth {
                        pass.memory_barrier()?;
                    }
                }
            }
            pass.commit_wait()?;
            core.batch_draws.view(0, &[n])?.to_u32()
        })();
        batch_scratch.scratch.set_verify_rows(solo);
        res
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// ring geometry, or `None` when ANE prefill, `mmproj`, or a draft model is active.
    pub(crate) fn persistence_format(&self) -> Option<String> {
        #[cfg(target_os = "linux")]
        if self.ane.is_some() {
            return None;
        }
        (!self.vision.disables_persistence() && self.draft.is_none()).then(|| {
            checkpoint::tag(
                "gemma4",
                &self.checkpoint_id,
                (self.prefill_rows, self.swa_ring_slots, self.expert_cache.is_some()),
            )
        })
    }

    /// Reads a serialized [`Gemma4GraphSnapshot`] from `r` using
    /// [`UnifiedState::read_snapshot`], validating position bounds and trailing
    /// EOF against this model's geometry.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Gemma4GraphSnapshot> {
        Ok(Gemma4GraphSnapshot {
            core: UnifiedState::read_snapshot(
                ctx,
                &self.state_plans(),
                self.cfg.context_length,
                r,
            )?,
        })
    }

    /// Begins a concurrent compute pass (or serial pass when
    /// `LILY_GEMMA4_SERIAL` is set).
    fn begin<'c>(&self, ctx: &'c MetalContext) -> Result<ComputePass<'c>> {
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var_os("LILY_GEMMA4_SERIAL").is_some()) {
            ctx.begin()
        } else {
            ctx.begin_concurrent()
        }
    }

    /// Feeds prompt `tokens` in chunks of [`PREFILL_CHUNK`] (using 1-layer
    /// prefill pass pipelining with 2 passes in flight), layer by layer over
    /// groups of chunks when experts stream from the SSD
    /// ([`Self::prefill_layer_major`]). Returns the last row's logits when
    /// `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Gemma 4 graph prefill");
        check_tokens(tokens, self.cfg.vocab)?;
        self.ensure_state_capacity(ctx, state, state.core.pos() + tokens.len())?;
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
        let mut tokens = tokens;
        if let Some(group) = &batch_scratch.layer_group {
            while tokens.len() > self.prefill_rows {
                let (now, later) = tokens.split_at(tokens.len().min(group.rows));
                let want = if logits && later.is_empty() {
                    Logits::Last
                } else {
                    Logits::None
                };
                self.prefill_layer_major(ctx, state, core, sc, group, now, want)?;
                state.core.advance(now.len());
                tokens = later;
            }
        }
        let n_chunks = tokens.len().div_ceil(self.prefill_rows);
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            sc.stage_tokens(core, chunk)?;
            let want =
                if logits && i + 1 == n_chunks { Logits::Last } else { Logits::None };
            self.run_rows(ctx, state, core, sc, chunk.len(), want, None, |_| Ok(()))?;
            state.core.advance(chunk.len());
        }
        if logits { Ok(Some(core.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        check_tokens(&[token], self.cfg.vocab)?;
        self.ensure_state_capacity(ctx, state, state.core.pos() + 1)?;
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(core, &[token])?;
        self.run_rows(ctx, state, core, sc, 1, Logits::Last, None, |_| Ok(()))?;
        state.core.advance(1);
        core.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from GPU
    /// buffer `token_buf` and writing vocab-sized F32 logits into `out_logits`,
    /// returning the open [`ComputePass`] so callers (e.g.
    /// `LanguageModel::encode_decode_step`) can append GPU sampling before
    /// ending/committing.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Gemma4GraphState,
        batch_scratch: &Gemma4GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(
            state.core.pos() < state.core.capacity(),
            "decode step past state capacity"
        );
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= self.cfg.vocab,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab
        );
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.core.pos()));
        }
        let pass = self.begin(ctx)?;
        pass.set_short();
        let layout = ExecLayout::sequence(state, 1);
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            &batch_scratch.core,
            &batch_scratch.scratch,
            token_buf,
            None,
            None,
            Logits::Last,
            Some(out_logits),
            0..self.cfg.n_layer,
            0,
        )?;
        Ok(pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Gemma4GraphState,
        batch_scratch: &Gemma4GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, batch_scratch, token_buf, out_logits)?
            .commit()
    }

    /// Encodes a continuous batch matching [`rows::DeviceGraph::encode_batch`]
    /// and returns the open [`ComputePass`] so [`rows`] can append sampling.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Gemma4GraphBatchScratch,
        layout: rows::Layout<'_, Gemma4GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sessions =
            matches!(layout, rows::Layout::Sessions(_) | rows::Layout::Blocks(_));
        let total_len = layout.len();
        let mut iter = layout.runs();
        if let Some(first) = iter.next() {
            let mut stack = [ExecRun::new(first.state, first.offset, first.len);
                scheduling::DEFAULT_MAX_BATCH];
            let mut count = 1usize;
            let mut overflow: Option<Vec<ExecRun<'_>>> = None;
            for r in iter {
                let er = ExecRun::new(r.state, r.offset, r.len);
                if let Some(v) = &mut overflow {
                    v.push(er);
                } else if count < stack.len() {
                    stack[count] = er;
                    count += 1;
                } else {
                    let mut v = Vec::with_capacity(count + 1);
                    v.extend_from_slice(&stack[..count]);
                    v.push(er);
                    overflow = Some(v);
                }
            }
            let exec_layout = ExecLayout {
                runs: match &overflow {
                    Some(v) => ExecRuns::Slice(v.as_slice()),
                    None => ExecRuns::Slice(&stack[..count]),
                },
                total_len,
                sessions,
            };
            self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
        } else {
            let exec_layout =
                ExecLayout { runs: ExecRuns::Slice(&[]), total_len, sessions };
            self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
        }
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs,
    /// allowing enum-wrapped [`rows::DeviceGraph`] callers to dispatch without
    /// rebuilding a slice of typed `BatchRow`s.
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Gemma4GraphBatchScratch,
        runs: Vec<(&Gemma4GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        if runs.is_empty() {
            let exec_layout =
                ExecLayout { runs: ExecRuns::Slice(&[]), total_len, sessions };
            return self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids);
        }
        if runs.len() <= scheduling::DEFAULT_MAX_BATCH {
            let (s0, o0, l0) = runs[0];
            let mut stack = [ExecRun::new(s0, o0, l0); scheduling::DEFAULT_MAX_BATCH];
            for (i, &(state, offset, len)) in runs.iter().enumerate().skip(1) {
                stack[i] = ExecRun::new(state, offset, len);
            }
            let exec_layout = ExecLayout {
                runs: ExecRuns::Slice(&stack[..runs.len()]),
                total_len,
                sessions,
            };
            return self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids);
        }
        let heap: Vec<ExecRun<'_>> = runs
            .into_iter()
            .map(|(state, offset, len)| ExecRun::new(state, offset, len))
            .collect();
        let exec_layout =
            ExecLayout { runs: ExecRuns::Slice(&heap), total_len, sessions };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Gemma4GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
        for run in exec_layout.as_slice() {
            ensure!(
                run.state.core.pos() + run.len <= run.state.core.capacity(),
                "batched Gemma step exceeds session cache capacity"
            );
        }
        let pass = self.begin(ctx)?;
        pass.set_label("gemma4 graph batch");
        if exec_layout.total_len <= MAX_ROWS {
            pass.set_short();
        }
        self.encode_rows(
            ctx,
            &pass,
            exec_layout,
            core,
            sc,
            ids,
            None,
            None,
            Logits::All,
            None,
            0..self.cfg.n_layer,
            0,
        )?;
        Ok(pass)
    }

    /// Encodes and commits a continuous batch of 1-token decode rows across
    /// `states` with the corresponding host `tokens`, returning the in-flight
    /// [`PendingPass`]. Logits are written to `batch_scratch.buffers().logits`.
    ///
    /// Note: callers using [`crate::engine::rows::DeviceGraph`] should call
    /// [`Self::encode_batch_layout`] directly so `rows` can append sampling
    /// before committing.
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Gemma4GraphBatchScratch,
        states: &mut [&mut Gemma4GraphState],
        tokens: &[u32],
    ) -> Result<PendingPass<'c>> {
        let n = states.len();
        ensure!(n == tokens.len(), "batch states ({n}) != tokens ({})", tokens.len());
        ensure!(
            (1..=self.max_batch_rows()).contains(&n),
            "batch of {n} rows exceeds max_batch_rows {}",
            self.max_batch_rows()
        );
        check_tokens(tokens, self.cfg.vocab)?;
        for st in states.iter_mut() {
            self.ensure_state_capacity(ctx, st, st.core.pos() + 1)?;
        }
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(core, tokens)?;
        let mut stack =
            [ExecRun::new(&*states[0], 0, 1); scheduling::DEFAULT_MAX_BATCH];
        for (i, st) in states.iter().enumerate().skip(1) {
            stack[i] = ExecRun::new(st, i, 1);
        }
        let exec_layout = ExecLayout {
            runs: ExecRuns::Slice(&stack[..n]),
            total_len: n,
            sessions: true,
        };
        let pass = self.begin(ctx)?;
        pass.set_label("gemma4 graph batch");
        if n <= MAX_ROWS {
            pass.set_short();
        }
        self.encode_rows(
            ctx,
            &pass,
            &exec_layout,
            core,
            sc,
            &core.batch_tokens,
            None,
            None,
            Logits::All,
            None,
            0..self.cfg.n_layer,
            0,
        )?;
        pass.commit()
    }

    /// Projection dispatch over `x` (without pre-packed int8 input).
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Gemma4GraphScratch,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
    ) -> Result<()> {
        self.proj_q8(ctx, pass, sc, sets, x, m, false)
    }

    /// Projection dispatch over `x`; when `pre` is true, the producer already
    /// wrote the int8 `q8x` form of `x` into `sc.xq8` / `sc.xds`.
    #[allow(clippy::too_many_arguments)]
    fn proj_q8(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Gemma4GraphScratch,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
        pre: bool,
    ) -> Result<()> {
        let policy = ProjectionRows { len: m, gemv_limit: sc.verify_rows };
        let cols = sets[0].0.cols;
        let cmat_q5k_raw = k::cmat_q5_k_raw_takes(ctx, sets, x, m);
        if m <= sc.verify_rows
            && self.q8x
            && !cmat_q5k_raw
            && cols.is_multiple_of(256)
            && cols >= 1024
            && cols <= sc.q8_width
            && sets.iter().all(|(w, _)| w.ty == GgmlType::Q5K && w.cols == cols)
        {
            if !pre {
                g4::quant_q8x(ctx, pass, x, &sc.xq8, &sc.xds, m, cols)?;
                pass.memory_barrier()?;
            }
            let ds_stride = cols / 16;
            gemv_chunks(
                sets,
                &sc.xq8,
                m,
                k::GEMV_MAX_ROWS_WIDE,
                |outputs, xq8, off, rows| {
                    let xds = sc.xds.view(off * ds_stride, &[rows * ds_stride])?;
                    for group in outputs.chunks(4) {
                        g4::gemv_q5_k_q8x(ctx, pass, group, xq8, &xds, rows)?;
                    }
                    Ok(())
                },
            )?;
            return crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m);
        }
        if m > sc.verify_rows
            && sets.iter().all(|(w, _)| w.cols == cols && k::gemm_bx_takes(w))
        {
            return policy.project_with_scratch(
                ctx,
                pass,
                &sc.xb,
                x,
                sets,
                k::GemvMode::Standard,
            );
        }
        policy.project(ctx, pass, sets, x, None, k::GemvMode::Standard)
    }

    /// Runs `m` rows staged in `core.batch_tokens` without advancing `st`.
    /// Small steps (`m <= sc.verify_rows`) execute in one pass; prompt runs
    /// pipeline one layer per pass with 2 passes in flight.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Gemma4GraphState,
        core: &UnifiedScratch,
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        self.run_rows_ext(ctx, st, core, sc, m, logits, out_logits, None, None, 0, tail)
    }

    /// Extended [`Self::run_rows`] with optional PLE token overrides,
    /// multimodal soft-token scatter, and non-causal SWA `non_causal_k_max`.
    #[allow(clippy::too_many_arguments)]
    fn run_rows_ext(
        &self,
        ctx: &MetalContext,
        st: &Gemma4GraphState,
        core: &UnifiedScratch,
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        non_causal_k_max: usize,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            st.core.pos() + m <= st.core.capacity(),
            "Gemma step exceeds cache capacity"
        );
        let n = self.cfg.n_layer;
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position((m <= sc.verify_rows).then_some(st.core.pos()));
        }
        let layout = ExecLayout::sequence(st, m);
        if m <= sc.verify_rows {
            let pass = self.begin(ctx)?;
            if m <= MAX_ROWS {
                pass.set_short();
            }
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                core,
                sc,
                &core.batch_tokens,
                ple_tokens,
                soft,
                logits,
                out_logits,
                0..n,
                non_causal_k_max,
            )?;
            tail(&pass)?;
            return pass.commit()?.wait();
        }
        #[cfg(target_os = "linux")]
        if let Some(ane) = &self.ane
            && m >= ane.min_rows
            && logits != Logits::All
        {
            return self.run_rows_ext_ane(
                ctx,
                ane,
                st,
                core,
                sc,
                m,
                logits,
                out_logits,
                ple_tokens,
                soft,
                non_causal_k_max,
                tail,
            );
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = self.begin(ctx)?;
            if self.expert_cache.is_some() {
                pass.gate_host_waits();
            }
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                core,
                sc,
                &core.batch_tokens,
                ple_tokens,
                soft,
                logits,
                out_logits,
                il..il + 1,
                non_causal_k_max,
            )?;
            while pending.len() >= 2 {
                if let Some(p) = pending.pop_front() {
                    p.wait()?;
                }
            }
            if il + 1 == n {
                if let Some(f) = tail.take() {
                    f(&pass)?;
                }
                pass.commit()?.wait()?;
            } else {
                pending.push_back(pass.commit()?);
            }
        }
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        core: &UnifiedScratch,
        sc: &Gemma4GraphScratch,
        tokens: &Tensor,
        ple_tokens: Option<&Tensor>,
        soft: Option<(&Tensor, &Tensor, usize)>,
        logits: Logits,
        out_logits: Option<&Tensor>,
        layers: std::ops::Range<usize>,
        non_causal_k_max: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        ensure!((1..=sc.rows).contains(&m), "step of {m} rows exceeds {}", sc.rows);
        ensure!(
            logits != Logits::All || m <= sc.verify_rows,
            "logits of {m} rows exceeds verify_rows {}",
            sc.verify_rows
        );
        ensure!(layers.end <= cfg.n_layer, "layers {layers:?} past {}", cfg.n_layer);

        if layers.start == 0 {
            g4::embed(ctx, pass, &self.embed, tokens, &sc.x, m, self.embed_scale)?;
            if let Some((soft_f32, dst_rows, n_soft)) = soft
                && n_soft > 0
            {
                pass.memory_barrier()?;
                g4::scatter_soft(
                    ctx, pass, soft_f32, dst_rows, &sc.x, cfg.hidden, n_soft,
                )?;
            }
            pass.memory_barrier()?;
            if let (Some(ple_w), Some(ple_sc)) = (&self.ple, &sc.ple) {
                let pt = ple_tokens.unwrap_or(tokens);
                let tok_scale = (cfg.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
                g4::embed(ctx, pass, &ple_w.tok_embd, pt, &ple_sc.tok, m, tok_scale)?;
                self.proj(
                    ctx,
                    pass,
                    sc,
                    &[(&ple_w.model_proj, &ple_sc.proj)],
                    &sc.x,
                    m,
                )?;
                pass.memory_barrier()?;
                g4::ple_combine(
                    ctx,
                    pass,
                    &ple_sc.proj,
                    &ple_sc.tok,
                    &ple_w.proj_norm,
                    &ple_sc.ple,
                    cfg.n_layer,
                    cfg.ple_dim,
                    m,
                    cfg.rms_eps * cfg.hidden as f32,
                )?;
                pass.memory_barrier()?;
            }
            let w = &self.layers[0].attn_norm;
            let q8 = (self.q8x && m <= sc.verify_rows).then_some((&sc.xq8, &sc.xds));
            g4::rmsnorm_q8x(
                ctx,
                pass,
                &sc.x,
                w,
                &sc.h,
                m,
                cfg.hidden,
                cfg.rms_eps,
                q8,
            )?;
            pass.memory_barrier()?;
        }

        for il in layers.clone() {
            self.encode_layer(ctx, pass, layout, sc, il, non_causal_k_max)?;
        }

        if layers.end == cfg.n_layer {
            for run in layout.as_slice() {
                let last = sc.h_row(run.offset + run.len - 1, cfg.hidden)?;
                let h_last = run.state.core.aux_tensor(cfg.n_layer)?;
                g4::copy(ctx, pass, &last, h_last, cfg.hidden)?;
            }
            self.encode_head(ctx, pass, core, sc, m, logits, out_logits)?;
        }
        Ok(())
    }

    fn encode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Gemma4GraphScratch,
        il: usize,
        non_causal_k_max: usize,
    ) -> Result<()> {
        let m = layout.total_len;
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let kv_il = self.kv_source[il];
        let k_norm = self.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let kw = cfg.kv_width(il);
        let (qw, d) = (cfg.q_width(il), cfg.head_dim_of(il));

        let q8 = (self.q8x && m <= sc.verify_rows).then_some((&sc.xq8, &sc.xds));
        let q8e =
            (self.q8x_experts && m <= sc.verify_rows).then_some((&sc.eq8, &sc.eds));
        let xh = self.xh_experts
            && m <= sc.verify_rows
            && l.moe.as_ref().is_some_and(|mw| {
                mw.gate_up_exps.mlx.is_none()
                    && mw.down_exps.mlx.is_none()
                    && mw.gate_up_exps.ty == GgmlType::Iq2Xxs
                    && mw.down_exps.ty == GgmlType::Iq4Nl
            });
        let pre = q8.is_some();

        if cfg.has_kv(il) {
            let k_w =
                l.k.as_ref()
                    .with_context(|| format!("KV layer {il} missing attn_k"))?;
            match &l.v {
                Some(v) => self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.q, &sc.q), (k_w, &sc.kv), (v, &sc.vraw)],
                    &sc.h,
                    m,
                    pre,
                )?,
                None => self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.q, &sc.q), (k_w, &sc.kv)],
                    &sc.h,
                    m,
                    pre,
                )?,
            }
        } else {
            self.proj_q8(ctx, pass, sc, &[(&l.q, &sc.q)], &sc.h, m, pre)?;
        }
        pass.memory_barrier()?;

        let sessions = layout.sessions;
        let swa = cfg.swa[kv_il];
        let turn = if m > sc.verify_rows { ATTN_ROWS } else { m };
        for (run, within) in layout.chunks(turn) {
            let (k_cache, v_cache) = run.state.core.row_major_kv(kv_il)?;
            let slots =
                if swa { self.swa_ring_slots } else { run.state.core.capacity() };
            let a = AttnShape {
                head_dim: d,
                heads: cfg.n_head,
                kv_heads: cfg.n_head_kv[il],
                ring: slots,
                window: if swa { cfg.window } else { 0 },
                k_cache,
                v_cache,
                k_rot: cfg.k_rot[il],
                k_norm,
            };
            let layer_k_max = if swa { non_causal_k_max } else { 0 };
            let pos = run.pos;
            let off = run.offset;
            let n = run.len;
            let qo = sc.qo.view(off * qw, &[n * qw])?;
            let freqs = (!swa).then_some(self.rope_freqs.as_ref()).flatten();
            if cfg.has_kv(il) {
                if layer_k_max == 0 || within == 0 {
                    let count = if layer_k_max == 0 { n } else { m };
                    let q = sc.q.view(off * qw, &[count * qw])?;
                    let k_raw = sc.kv.view(off * kw, &[count * kw])?;
                    let v_raw = if l.v.is_some() {
                        sc.vraw.view(off * kw, &[count * kw])?
                    } else {
                        k_raw.clone()
                    };
                    g4::qkv(
                        ctx,
                        pass,
                        &a,
                        &q,
                        &k_raw,
                        &v_raw,
                        kw,
                        0,
                        &l.q_norm,
                        k_norm,
                        freqs,
                        if layer_k_max == 0 { &qo } else { &sc.qo },
                        pos,
                        count,
                        l.rope_base,
                        eps,
                    )?;
                    if !sessions {
                        pass.memory_barrier()?;
                    }
                }
            } else if within == 0 {
                let count = if sessions { n } else { m };
                g4::qkv_queries_batch(
                    ctx,
                    pass,
                    &a,
                    &sc.q.view(off * qw, &[count * qw])?,
                    &l.q_norm,
                    freqs,
                    &sc.qo.view(off * qw, &[count * qw])?,
                    pos,
                    count,
                    l.rope_base,
                    eps,
                )?;
                if !sessions {
                    pass.memory_barrier()?;
                }
            }
            ensure!(
                n > sc.verify_rows
                    || g4::attn_chunks_kmax(&a, pos, n, layer_k_max) <= sc.chunks,
                "attention past the scratch's {} chunks",
                sc.chunks
            );
            if sessions {
                continue;
            }
            let heads = sc.heads.view(off * qw, &[n * qw])?;
            g4::attention_q8x_kmax(
                ctx,
                pass,
                &a,
                &qo,
                &sc.partial,
                &heads,
                pos,
                n,
                sc.verify_rows,
                q8,
                layer_k_max,
            )?;
            pass.memory_barrier()?;
        }
        if sessions {
            pass.memory_barrier()?;
            let session_runs = layout.as_slice();
            if !session_runs.is_empty() {
                let (k0, v0) = session_runs[0].state.core.row_major_kv(kv_il)?;
                let mut stack_kv = [(k0, v0); scheduling::DEFAULT_MAX_BATCH];
                let mut heap_kv: Vec<(&Tensor, &Tensor)> = Vec::new();
                let kv_slice: &[(&Tensor, &Tensor)] =
                    if session_runs.len() <= stack_kv.len() {
                        for (i, r) in session_runs.iter().enumerate().skip(1) {
                            stack_kv[i] = r.state.core.row_major_kv(kv_il)?;
                        }
                        &stack_kv[..session_runs.len()]
                    } else {
                        heap_kv.reserve(session_runs.len());
                        heap_kv.push((k0, v0));
                        for r in &session_runs[1..] {
                            heap_kv.push(r.state.core.row_major_kv(kv_il)?);
                        }
                        heap_kv.as_slice()
                    };
                g4::attention_sessions(
                    ctx,
                    pass,
                    session_runs.iter().zip(kv_slice).map(
                        |(r, &(k_cache, v_cache))| {
                            let slots = if swa {
                                self.swa_ring_slots
                            } else {
                                r.state.core.capacity()
                            };
                            (
                                AttnShape {
                                    head_dim: d,
                                    heads: cfg.n_head,
                                    kv_heads: cfg.n_head_kv[il],
                                    ring: slots,
                                    window: if swa { cfg.window } else { 0 },
                                    k_cache,
                                    v_cache,
                                    k_rot: cfg.k_rot[il],
                                    k_norm,
                                },
                                r.pos,
                                r.len,
                            )
                        },
                    ),
                    &sc.qo,
                    &sc.partial,
                    &sc.heads,
                    q8,
                )?;
            }
            pass.memory_barrier()?;
        }

        self.proj_q8(ctx, pass, sc, &[(&l.o, &sc.attn)], &sc.heads, m, pre)?;
        pass.memory_barrier()?;

        let next = self.layers.get(il + 1).map_or(&self.output_norm, |n| &n.attn_norm);
        if let (Some(mw), Some(ms)) = (&l.moe, &sc.moe) {
            g4::post_attn_q8x(
                ctx,
                pass,
                &sc.attn,
                &l.post_attn_norm,
                &sc.x,
                &sc.r,
                [&l.ffn_norm, &mw.pre_ffw_norm_2, &mw.router_w],
                [&sc.n1, &sc.n2, &sc.t],
                m,
                h,
                eps,
                [q8, q8e],
                xh.then_some(&ms.n2h),
            )?;
            pass.memory_barrier()?;
            // When streaming experts from SSD, run the tiny router projection
            // first and post the request immediately so the host SSD read threads
            // fetch missed experts in parallel while the GPU executes the dense
            // GeGLU MLP (`gate`, `up`, `geglu`, `down`).
            let requested = if let Some(cache) = &self.expert_cache
                && mw.slot_of.is_some()
            {
                self.proj(ctx, pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::router(
                    ctx,
                    pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                pass.memory_barrier()?;
                let link = cache.link();
                let request =
                    link.encode_request(pass, il, &ms.sel, m * cfg.n_expert_used)?;
                self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                    pre,
                )?;
                pass.memory_barrier()?;
                g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                Some((link, request))
            } else {
                self.proj_q8(
                    ctx,
                    pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                    pre,
                )?;
                // Prompt runs share `sc.xb` across `proj_q8` / `proj` when
                // `gemm_bx_takes` converts the input to bfloat16; finish reading
                // `sc.xb` in gate/up before the router projection overwrites it.
                if m > MAX_ROWS || (self.q8x && mw.router.ty == GgmlType::Q5K) {
                    pass.memory_barrier()?;
                }
                self.proj(ctx, pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                g4::router(
                    ctx,
                    pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                None
            };
            if let Some((link, request)) = requested {
                link.encode_request_wait(pass, request)?;
            }

            let is_mlx_moe =
                mw.gate_up_exps.mlx.is_some() || mw.down_exps.mlx.is_some();
            if m > sc.verify_rows && !is_mlx_moe {
                let slot_arg = mw.slot_of.as_ref().map(|t| (t, mw.n_slots));
                g4::moe_grouped_slotted(
                    ctx,
                    pass,
                    &mw.gate_up_exps,
                    &mw.down_exps,
                    cfg.ff_expert,
                    &sc.n2,
                    &ms.sel,
                    &ms.rw,
                    &sc.m2,
                    &ms.moe_group,
                    slot_arg,
                    m,
                    cfg.n_expert_used,
                    cfg.n_expert,
                )?;
            } else if is_mlx_moe {
                // Native MLX F32 MoE path: chunk into `sc.verify_rows` so
                // `ms.emid` stays bounded across prefill, verify, and decode.
                ensure!(
                    mw.slot_of.is_none(),
                    "MLX MoE does not support GGUF expert cache slots"
                );
                for (r0, nr) in row_chunks(m, sc.verify_rows) {
                    let n2 = sc.n2.view(r0 * h, &[nr * h])?;
                    let sel = ms
                        .sel
                        .view(r0 * cfg.n_expert_used, &[nr * cfg.n_expert_used])?;
                    let rw = ms
                        .rw
                        .view(r0 * cfg.n_expert_used, &[nr * cfg.n_expert_used])?;
                    let m2 = sc.m2.view(r0 * h, &[nr * h])?;
                    g4::moe_gate_up_q8x(
                        ctx,
                        pass,
                        &mw.gate_up_exps,
                        cfg.ff_expert,
                        &n2,
                        &sel,
                        &ms.emid,
                        nr,
                        cfg.n_expert_used,
                        None,
                    )?;
                    pass.memory_barrier()?;
                    g4::moe_down(
                        ctx,
                        pass,
                        &mw.down_exps,
                        h,
                        &ms.emid,
                        &sel,
                        &rw,
                        &m2,
                        nr,
                        cfg.n_expert_used,
                    )?;
                    if r0 + nr < m {
                        pass.memory_barrier()?;
                    }
                }
            } else {
                let sel_eff = if let Some(slot_of) = &mw.slot_of {
                    crate::kernels::moe::moe_remap_slots(
                        ctx,
                        pass,
                        &ms.sel,
                        slot_of,
                        &ms.slots,
                        m * cfg.n_expert_used,
                    )?;
                    pass.memory_barrier()?;
                    &ms.slots
                } else {
                    &ms.sel
                };
                if xh {
                    g4::moe_gate_up_xh(
                        ctx,
                        pass,
                        &mw.gate_up_exps,
                        cfg.ff_expert,
                        &ms.n2h,
                        sel_eff,
                        &ms.emid,
                        &ms.emid_h,
                        m,
                        cfg.n_expert_used,
                    )?;
                    pass.memory_barrier()?;
                    g4::moe_down_xh(
                        ctx,
                        pass,
                        &mw.down_exps,
                        h,
                        &ms.emid_h,
                        sel_eff,
                        &ms.rw,
                        &sc.m2,
                        m,
                        cfg.n_expert_used,
                    )?;
                } else {
                    g4::moe_gate_up_q8x(
                        ctx,
                        pass,
                        &mw.gate_up_exps,
                        cfg.ff_expert,
                        &sc.n2,
                        sel_eff,
                        &ms.emid,
                        m,
                        cfg.n_expert_used,
                        q8e,
                    )?;
                    pass.memory_barrier()?;
                    g4::moe_down(
                        ctx,
                        pass,
                        &mw.down_exps,
                        h,
                        &ms.emid,
                        sel_eff,
                        &ms.rw,
                        &sc.m2,
                        m,
                        cfg.n_expert_used,
                    )?;
                }
            }
            pass.memory_barrier()?;
            g4::ffn_out_q8x(
                ctx,
                pass,
                &sc.m1,
                &sc.m2,
                [&mw.post_ffw_norm_1, &mw.post_ffw_norm_2, &l.post_ffw_norm],
                &sc.r,
                &l.out_scale,
                &sc.x,
                Some((next, &sc.h)),
                m,
                h,
                eps,
                q8,
            )?;
            pass.memory_barrier()
        } else {
            g4::post_attn_dense(
                ctx,
                pass,
                &sc.attn,
                &l.post_attn_norm,
                &sc.x,
                &sc.r,
                &l.ffn_norm,
                &sc.n1,
                m,
                h,
                eps,
            )?;
            pass.memory_barrier()?;
            self.proj(ctx, pass, sc, &[(&l.gate, &sc.g), (&l.up, &sc.u)], &sc.n1, m)?;
            pass.memory_barrier()?;
            g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
            pass.memory_barrier()?;
            self.proj(ctx, pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
            pass.memory_barrier()?;
            if let (Some(ple_l), Some(ple_sc)) = (&l.ple, &sc.ple) {
                g4::ffn_residual(
                    ctx,
                    pass,
                    &sc.m1,
                    &l.post_ffw_norm,
                    &sc.r,
                    &sc.n2,
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&ple_l.inp_gate, &ple_sc.g)], &sc.n2, m)?;
                pass.memory_barrier()?;
                let ple_il =
                    ple_sc.ple.view(il * m * cfg.ple_dim, &[m * cfg.ple_dim])?;
                g4::ple_gate_mul(ctx, pass, &ple_sc.g, &ple_il, m * cfg.ple_dim)?;
                pass.memory_barrier()?;
                self.proj(ctx, pass, sc, &[(&ple_l.proj, &ple_sc.p)], &ple_sc.g, m)?;
                pass.memory_barrier()?;
                g4::ffn_out1(
                    ctx,
                    pass,
                    &ple_sc.p,
                    &ple_l.post_norm,
                    &sc.n2,
                    &l.out_scale,
                    &sc.x,
                    Some((next, &sc.h)),
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()
            } else {
                g4::ffn_out1(
                    ctx,
                    pass,
                    &sc.m1,
                    &l.post_ffw_norm,
                    &sc.r,
                    &l.out_scale,
                    &sc.x,
                    Some((next, &sc.h)),
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        core: &UnifiedScratch,
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if logits == Logits::None {
            return Ok(());
        }
        let target = out_logits.unwrap_or(&core.batch_logits);
        let (first, rows) = if logits == Logits::All { (0, m) } else { (m - 1, 1) };
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let chunk = k::gemv_max_rows(head.ty);
        for (c0, n) in row_chunks(rows, chunk) {
            let hn = sc.h.view((first + c0) * cfg.hidden, &[n * cfg.hidden])?;
            let lo = target.view(c0 * cfg.vocab, &[n * cfg.vocab])?;
            k::gemv(ctx, pass, head, &hn, &lo, n)?;
            crate::lora::apply_lora_qweight_sets(ctx, pass, &[(head, &lo)], &hn, n)?;
        }
        pass.memory_barrier()?;
        if self.softcap > 0.0 {
            g4::softcap(ctx, pass, target, rows * cfg.vocab, self.softcap)?;
            pass.memory_barrier()?;
        }
        Ok(())
    }

    /// Encodes uncached multimodal items (images and/or audio clips) whose
    /// prompt spans extend past `reused` into `(span, f32_embeds)` pairs
    /// sorted by prompt position, ready for [`Self::prefill_until_media`].
    pub(crate) fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut Gemma4GraphBatchScratch,
        media: &[PreparedMedia],
        reused: usize,
    ) -> Result<Vec<(MediaSpan, Vec<f32>)>> {
        struct VisionBorrowGuard<'a>(Option<&'a ExpertCache>);
        impl Drop for VisionBorrowGuard<'_> {
            fn drop(&mut self) {
                if let Some(cache) = self.0 {
                    let _ = cache.prepare_vision_bytes(0);
                }
            }
        }
        let _vision_guard = if let Some(cache) = &self.expert_cache
            && !media.is_empty()
            && let Some(VisionTower::Loaded { bytes, .. }) = self.vision_tower()
        {
            let vision_bytes = (bytes as u64).clamp(64 << 20, 256 << 20);
            cache.prepare_vision_bytes(vision_bytes)?;
            VisionBorrowGuard(Some(cache))
        } else {
            VisionBorrowGuard(None)
        };
        // The memory fit counts no encoder scratch, so under a limit none stays.
        let keep_scratch = self.memory_limit.is_none();
        self.vision.encode_media(
            ctx,
            &mut scratch.core.vision,
            media,
            reused,
            keep_scratch,
        )
    }

    /// Feeds `tokens` starting at `st.core.pos()`, scattering overlapping
    /// multimodal soft-token embeddings (`media`, in full-prompt coordinates)
    /// into layer 0's residual, zeroing PLE token IDs on soft-token rows, and
    /// running each non-causal image span (`span.non_causal &&
    /// cfg.vision_non_causal()`) as its own chunk with non-causal SWA
    /// attention.
    ///
    /// Stops before the next chunk if `stop()` returns true; returns the number
    /// of tokens fed.
    #[allow(clippy::too_many_arguments)]
    fn prefill_with_media(
        &self,
        ctx: &MetalContext,
        st: &mut Gemma4GraphState,
        core: &UnifiedScratch,
        sc: &mut Gemma4GraphScratch,
        tokens: &[u32],
        media: &[(MediaSpan, &[f32])],
        want_last_logits: bool,
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        let pos0 = st.core.pos();
        let end = pos0 + tokens.len();
        let h = self.cfg.hidden;

        let mut active: Vec<(MediaSpan, &[f32])> = media
            .iter()
            .copied()
            .filter(|(sp, _)| sp.len > 0 && sp.end() > pos0 && sp.start < end)
            .collect();
        active.sort_by_key(|(sp, _)| sp.start);
        for pair in active.windows(2) {
            ensure!(
                pair[0].0.end() <= pair[1].0.start,
                "overlapping media spans {:?} and {:?}",
                pair[0].0,
                pair[1].0
            );
        }
        for &(sp, embs) in &active {
            ensure!(
                embs.len() == sp.len * h,
                "media span {:?} embeddings len {} != {} * {h}",
                sp,
                embs.len(),
                sp.len
            );
        }

        let use_non_causal = self.cfg.vision_non_causal();
        let mut fed = 0usize;
        let mut chunk_soft_f32: Vec<f32> = Vec::new();
        let mut chunk_soft_rows: Vec<u32> = Vec::new();
        let mut ple_toks: Vec<u32> = Vec::new();

        while fed < tokens.len() {
            if stop() {
                return Ok(fed);
            }
            let cur = pos0 + fed;
            let next_nc = if use_non_causal {
                active
                    .iter()
                    .map(|(sp, _)| *sp)
                    .find(|sp| sp.non_causal && sp.end() > cur)
            } else {
                None
            };
            let (m, non_causal_k_max) = match next_nc {
                Some(nc) if cur < nc.start => {
                    (self.prefill_rows.min(nc.start - cur), 0usize)
                }
                Some(nc) => {
                    ensure!(
                        cur == nc.start && nc.end() <= end,
                        "non-causal media span {:?} cannot be split across prefill range {pos0}..{end} (at {cur})",
                        nc
                    );
                    ensure!(
                        nc.len <= sc.rows,
                        "non-causal media span of {} tokens exceeds scratch rows {}",
                        nc.len,
                        sc.rows
                    );
                    (nc.len, nc.end())
                }
                None => (self.prefill_rows.min(end - cur), 0usize),
            };

            let chunk = &tokens[fed..fed + m];
            let chunk_end = cur + m;
            let last = fed + m == tokens.len();

            chunk_soft_f32.clear();
            chunk_soft_rows.clear();
            for &(sp, embs) in &active {
                if sp.end() <= cur || sp.start >= chunk_end {
                    continue;
                }
                let ov_lo = sp.start.max(cur);
                let ov_hi = sp.end().min(chunk_end);
                for p in ov_lo..ov_hi {
                    chunk_soft_rows.push((p - cur) as u32);
                    let src = (p - sp.start) * h;
                    chunk_soft_f32.extend_from_slice(&embs[src..src + h]);
                }
            }

            sc.stage_tokens(core, chunk)?;
            let n_soft = chunk_soft_rows.len();
            if n_soft > 0 {
                sc.stage_soft(ctx, &chunk_soft_f32, &chunk_soft_rows)?;
            }
            let use_ple_override = self.cfg.has_ple() && n_soft > 0;
            if use_ple_override {
                ple_toks.clear();
                ple_toks.extend_from_slice(chunk);
                for &r in &chunk_soft_rows {
                    ple_toks[r as usize] = 0;
                }
                sc.stage_ple_tokens(&ple_toks, core.vocab)?;
            }

            let logits = if last && (want_last_logits || draw.is_some()) {
                Logits::Last
            } else {
                Logits::None
            };
            let sc_ref: &Gemma4GraphScratch = sc;
            let ple_override = if use_ple_override {
                sc_ref.ple.as_ref().map(|p| &p.tokens)
            } else {
                None
            };
            let soft_arg = if n_soft > 0 {
                Some((
                    sc_ref.soft_buf.as_ref().context("soft_buf not staged")?,
                    sc_ref.soft_rows.as_ref().context("soft_rows not staged")?,
                    n_soft,
                ))
            } else {
                None
            };

            self.run_rows_ext(
                ctx,
                st,
                core,
                sc_ref,
                m,
                logits,
                None,
                ple_override,
                soft_arg,
                non_causal_k_max,
                |pass| {
                    if let (true, Some(d)) = (last, draw) {
                        let out = core.next_token.view(0, &[1])?;
                        sample_f32(
                            ctx,
                            pass,
                            &core.logits,
                            &core.sampler,
                            d.params,
                            d.step,
                            &out,
                        )?;
                    }
                    Ok(())
                },
            )?;
            st.core.advance(m);
            fed += m;
        }
        Ok(fed)
    }

    /// Prefills a multimodal prompt carrying soft-token embedding spans
    /// (`media`, in full-prompt coordinates), stopping before the next chunk if
    /// `stop()` returns true. Returns the number of tokens fed.
    pub(crate) fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        scratch: &mut Gemma4GraphBatchScratch,
        tokens: &[u32],
        media: &[(MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        self.ensure_state_capacity(ctx, state, state.core.pos() + tokens.len())?;
        self.prefill_with_media(
            ctx,
            state,
            &scratch.core,
            &mut scratch.scratch,
            tokens,
            media,
            false,
            None,
            stop,
        )
    }
}

/// Snapshot of Gemma 4 sliding-window rings and `h_last`, backed by
/// [`UnifiedSnapshot`].
#[derive(Clone)]
pub(crate) struct Gemma4GraphSnapshot {
    pub(crate) core: UnifiedSnapshot,
}

impl Gemma4GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.core.pos()
    }

    /// Snapshot payload size in bytes across all snapshotted slots.
    pub(crate) fn bytes(&self) -> usize {
        self.core.bytes()
    }

    /// Disk serialization segment layout matching [`Gemma4GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        self.core.layout()
    }
}

/// Per-session KV caches, `h_last`, and position state for [`Gemma4GraphExec`],
/// backed by [`UnifiedState`].
pub(crate) struct Gemma4GraphState {
    pub(crate) core: UnifiedState,
    /// Index of the trailing `AuxTensor` slot holding F32 `[hidden]` `h_last`.
    h_last_idx: usize,
    /// Per-state borrow-accounting ID (`0` on resident loads without an
    /// `ExpertCache`).
    borrow_state_id: u64,
    /// Last KV byte footprint reported to `ExpertCache` for `borrow_state_id`.
    accounted_kv_bytes: u64,
    /// Pending single-session verification pass, until `finish_speculation`.
    pub(crate) spec: Option<(usize, usize, Vec<u32>, usize, SamplingParams, usize)>,
    /// Last proposals whose kept distributions live in `Gemma4GraphDraft`.
    pub(crate) last_drafts: Vec<u32>,
}

impl Gemma4GraphState {
    fn new_from_plans(
        ctx: &MetalContext,
        plans: &[LayerStatePlan],
        capacity: usize,
        max_capacity: usize,
        borrow_state_id: u64,
        accounted_kv_bytes: u64,
    ) -> Result<Self> {
        ensure!(
            capacity <= max_capacity && max_capacity <= MAX_SEQ,
            "a session of {capacity} tokens exceeds max_capacity {max_capacity}"
        );
        let h_last_idx = plans
            .len()
            .checked_sub(1)
            .context("Gemma 4 state plans must include trailing h_last AuxTensor")?;
        let core = UnifiedState::new(ctx, plans, capacity, max_capacity, false)?;
        Ok(Self {
            core,
            h_last_idx,
            borrow_state_id,
            accounted_kv_bytes,
            spec: None,
            last_drafts: Vec::new(),
        })
    }

    /// Returns the F32 `[hidden]` post-norm hidden state tensor for the last
    /// fed position.
    #[allow(dead_code)]
    pub(crate) fn h_last(&self) -> Result<&Tensor> {
        self.core.aux_tensor(self.h_last_idx)
    }

    /// Preserves the furthest speculative ring write for `snapshot_at` while
    /// rewinding `h_last` to the last kept row and clearing pending proposals.
    pub(crate) fn keep_verified(
        &mut self,
        scratch: &mut Gemma4GraphScratch,
        pos0: usize,
        offset: usize,
        rows: usize,
        kept: usize,
    ) -> Result<()> {
        if kept < rows {
            let h_last = self.core.aux_tensor(self.h_last_idx)?;
            let h = scratch.h_row(offset + kept - 1, h_last.numel())?;
            host_copy(&h, h_last, h_last.byte_len());
        }
        self.core.set_verified_end(self.core.verified_end().max(pos0 + rows));
        self.last_drafts.clear();
        scratch.copy_drafts.clear();
        Ok(())
    }

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.core.pos()
    }

    /// Current per-token cache capacity.
    #[allow(dead_code)]
    pub(crate) fn capacity(&self) -> usize {
        self.core.capacity()
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.core.advance(n);
    }

    /// Resets the state to position 0 and clears pending speculation state.
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.core.reset()?;
        self.spec = None;
        self.last_drafts.clear();
        Ok(())
    }

    /// Clamps the state back to `pos`. Sliding-window rings only retain the
    /// most recent `window` positions, so callers rewinding past evicted rows
    /// should use [`Self::snapshot`] / [`Self::restore`] instead.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.core.truncate(pos);
    }

    /// Rewinds the state to `pos` (failing if `pos > self.position()`).
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        self.core.rollback(pos)
    }

    /// Grows global KV caches (following `next_kv_capacity` up to `max_seq`)
    /// so at least `tokens` positions fit.
    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
        if tokens <= self.core.capacity() {
            return Ok(());
        }
        if self.borrow_state_id != 0
            && crate::experts::expert_cache::has_active_borrow()
        {
            let state_id = self.borrow_state_id;
            return self.core.ensure_capacity_accounted(
                ctx,
                tokens,
                &mut self.accounted_kv_bytes,
                |bytes| {
                    crate::experts::expert_cache::set_active_state_kv_bytes(
                        state_id, bytes,
                    )
                    .map(drop)
                },
            );
        }
        self.core.ensure_capacity(ctx, tokens)
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.core.bytes()
    }

    /// Captures a snapshot of all sliding-window rings and `h_last` at the
    /// current position.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Gemma4GraphSnapshot> {
        Ok(Gemma4GraphSnapshot { core: self.core.snapshot(ctx)? })
    }

    /// Captures a snapshot at an earlier `pos` if all sliding-window rings
    /// still retain its full window.
    pub(crate) fn snapshot_at(
        &self,
        ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Gemma4GraphSnapshot>> {
        Ok(self
            .core
            .snapshot_at(ctx, pos, fed_from)?
            .map(|core| Gemma4GraphSnapshot { core }))
    }

    /// Whether [`Self::snapshot_at`] can reconstruct historical windows.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        self.core.can_snapshot_at()
    }

    /// Restores the sliding-window rings, `h_last`, and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Gemma4GraphSnapshot,
    ) -> Result<()> {
        self.core.restore(ctx, &snapshot.core)?;
        self.spec = None;
        self.last_drafts.clear();
        Ok(())
    }

    /// Disk serialization layout of the live sliding-window rings and `h_last`.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        self.core.live_layout()
    }

    /// Visits global-layer KV prefix rows for disk session tier persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        self.core.visit_prefix(tokens, written, visitor)
    }

    /// Copies the first `tokens` global KV rows from `from` into `self`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        self.core.copy_prefix_from(ctx, &from.core, tokens)
    }
}

#[derive(Clone)]
struct MoeScratch {
    rlogits: Tensor,
    sel: Tensor,
    slots: Tensor,
    rw: Tensor,
    emid: Tensor,
    n2h: Tensor,
    emid_h: Tensor,
    moe_group: g4::MoeGroupScratch,
}

impl Drop for Gemma4GraphState {
    fn drop(&mut self) {
        if self.borrow_state_id != 0
            && self.accounted_kv_bytes > 0
            && crate::experts::expert_cache::has_active_borrow()
        {
            let _ = crate::experts::expert_cache::set_active_state_kv_bytes(
                self.borrow_state_id,
                0,
            );
        }
    }
}

#[derive(Clone)]
struct PleScratch {
    /// U32[m]: per-row token IDs for `per_layer_token_embd` (0 on soft-token rows).
    tokens: Tensor,
    tok: Tensor,
    proj: Tensor,
    ple: Tensor,
    g: Tensor,
    p: Tensor,
}

/// Gemma 4-specific per-step intermediates for up to `rows` prefill rows and
/// `verify_rows` exact-GEMV rows. Common token, logit, draw, sampler, and
/// multimodal encoder scratch lives on [`UnifiedScratch`]. A clone shares the
/// tensors.
#[derive(Clone)]
pub(crate) struct Gemma4GraphScratch {
    rows: usize,
    verify_rows: usize,
    x: Tensor,
    h: Tensor,
    xb: Tensor,
    xq8: Tensor,
    xds: Tensor,
    q8_width: usize,
    eq8: Tensor,
    eds: Tensor,
    q: Tensor,
    kv: Tensor,
    vraw: Tensor,
    qo: Tensor,
    heads: Tensor,
    attn: Tensor,
    r: Tensor,
    n1: Tensor,
    n2: Tensor,
    t: Tensor,
    g: Tensor,
    u: Tensor,
    mid: Tensor,
    m1: Tensor,
    m2: Tensor,
    moe: Option<MoeScratch>,
    ple: Option<PleScratch>,
    partial: Tensor,
    chunks: usize,
    /// External `ContextCopy` drafts staged by `set_copy_draft_dists`.
    pub(crate) copy_drafts: Vec<u32>,
    /// Lazy soft-token staging buffers (allocated only when multimodal inputs
    /// are processed).
    soft_buf: Option<Tensor>,
    soft_rows: Option<Tensor>,
    hidden: usize,
}

impl Gemma4GraphScratch {
    /// Allocates scratch sized for `exec` and states up to `capacity` tokens.
    #[allow(dead_code)]
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Gemma4GraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let rows = exec.max_run_rows();
        #[cfg(target_os = "linux")]
        let separate_m2 = exec.ane.is_some();
        #[cfg(not(target_os = "linux"))]
        let separate_m2 = false;
        Self::new_with_verify_and_m2(
            ctx,
            &exec.cfg,
            capacity.max(1),
            rows,
            exec.verify_max_rows,
            separate_m2,
        )
    }

    /// Allocates scratch with explicit prompt `rows` and exact-GEMV `verify_rows`.
    #[allow(dead_code)]
    pub(crate) fn new_with_verify(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        rows: usize,
        verify_rows: usize,
    ) -> Result<Self> {
        Self::new_with_verify_and_m2(ctx, cfg, capacity, rows, verify_rows, false)
    }

    /// Allocates scratch with explicit prompt `rows`, exact-GEMV `verify_rows`,
    /// and optionally disjoint `m2` (required when Linux ANE dense FFN tails
    /// read `n1` after `moe_grouped_slotted` writes `m2`).
    pub(crate) fn new_with_verify_and_m2(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        rows: usize,
        verify_rows: usize,
        separate_m2: bool,
    ) -> Result<Self> {
        ensure!(
            (MAX_ROWS..=WIDE_VERIFY_ROWS).contains(&verify_rows),
            "verify scratch of {verify_rows} rows out of {MAX_ROWS}..={WIDE_VERIFY_ROWS}"
        );
        ensure!(rows >= verify_rows, "scratch rows {rows} < verify_rows {verify_rows}");
        let m = rows;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let h = cfg.hidden;
        let chunks = capacity.max(1).div_ceil(g4::ATTN_CHUNK);
        let partial = g4::attn_partial_len(
            verify_rows,
            cfg.n_head,
            cfg.head_dim.max(cfg.head_dim_swa),
            chunks,
        );
        let (qw, kvw) = (cfg.max_q_width(), cfg.max_kv_width());
        let moe_pool = if cfg.is_moe() {
            g4::MoeGroupScratch::pool_len(m, cfg.n_expert_used, cfg.ff_expert, h)
        } else {
            0
        };
        let pool = f((3 * m * qw + 2 * m * kvw).max(moe_pool))?;
        let (hb, n1, t, g) = (f(m * h)?, f(m * h)?, f(m * h)?, f(m * cfg.max_ff())?);
        let moe = if cfg.is_moe() {
            Some(MoeScratch {
                rlogits: f(m * cfg.n_expert)?,
                sel: Tensor::zeros(ctx, &[m * cfg.n_expert_used], DType::U32)?,
                slots: Tensor::zeros(
                    ctx,
                    &[verify_rows * cfg.n_expert_used],
                    DType::U32,
                )?,
                rw: f(m * cfg.n_expert_used)?,
                emid: f(verify_rows * cfg.n_expert_used * cfg.ff_expert)?,
                n2h: Tensor::zeros(ctx, &[verify_rows * h], DType::F16)?,
                emid_h: Tensor::zeros(
                    ctx,
                    &[verify_rows * cfg.n_expert_used * cfg.ff_expert],
                    DType::F16,
                )?,
                moe_group: g4::MoeGroupScratch::in_pool(
                    ctx,
                    m,
                    cfg.n_expert_used,
                    cfg.n_expert,
                    cfg.ff_expert,
                    h,
                    &pool,
                )?,
            })
        } else {
            None
        };
        let ple = if cfg.has_ple() {
            let total = m * cfg.n_layer * cfg.ple_dim;
            Some(PleScratch {
                tokens: Tensor::zeros(ctx, &[m], DType::U32)?,
                tok: f(total)?,
                proj: f(total)?,
                ple: f(total)?,
                g: f(m * cfg.ple_dim)?,
                p: f(m * h)?,
            })
        } else {
            None
        };
        let q8w = q8_width(cfg);
        Ok(Self {
            rows: m,
            verify_rows,
            x: f(m * h)?,
            h: hb.clone(),
            xb: Tensor::zeros(
                ctx,
                &[if ctx.matrix_units() {
                    m * cfg.max_q_width().max(cfg.max_ff()).max(h)
                } else {
                    2
                }],
                DType::BF16,
            )?,
            xq8: Tensor::zeros(ctx, &[verify_rows * q8w], DType::I8)?,
            xds: f(verify_rows * q8w.div_ceil(32) * 2)?,
            q8_width: q8w,
            eq8: Tensor::zeros(ctx, &[verify_rows * h], DType::I8)?,
            eds: f(verify_rows * h.div_ceil(32) * 2)?,
            q: pool.view(0, &[m * qw])?,
            kv: pool.view(3 * m * qw, &[m * kvw])?,
            vraw: pool.view(3 * m * qw + m * kvw, &[m * kvw])?,
            qo: pool.view(m * qw, &[m * qw])?,
            heads: pool.view(2 * m * qw, &[m * qw])?,
            attn: hb,
            r: f(m * h)?,
            n2: f(m * h)?,
            u: f(m * cfg.max_ff())?,
            mid: g.clone(),
            g,
            m1: t.clone(),
            m2: if separate_m2 { f(m * h)? } else { n1.clone() },
            n1,
            t,
            moe,
            ple,
            partial: f(partial)?,
            chunks,
            copy_drafts: Vec::new(),
            soft_buf: None,
            soft_rows: None,
            hidden: cfg.hidden,
        })
    }

    /// Grows exact-GEMV and shared readback buffers to
    /// [`k::GEMV_MAX_ROWS_WIDE`] for multi-session packed batches.
    pub(crate) fn reserve_packed_rows(
        &mut self,
        ctx: &MetalContext,
        core: &mut UnifiedScratch,
    ) -> Result<()> {
        let width = k::GEMV_MAX_ROWS_WIDE;
        let old = core.batch_draws.numel();
        if old >= width || self.rows < width {
            return Ok(());
        }
        let grow = |t: &mut Tensor| -> Result<()> {
            *t = Tensor::zeros(ctx, &[t.numel() / old * width], t.dtype())?;
            Ok(())
        };
        for t in [&mut self.xq8, &mut self.xds, &mut self.eq8, &mut self.eds] {
            grow(t)?;
        }
        if let Some(ms) = &mut self.moe {
            grow(&mut ms.emid)?;
            grow(&mut ms.n2h)?;
            grow(&mut ms.emid_h)?;
        }
        if self.chunks == 1 {
            grow(&mut self.partial)?;
        }
        core.batch_logits = Tensor::zeros(ctx, &[width, core.vocab], DType::F32)?;
        core.logits = core.batch_logits.view(0, &[core.vocab])?;
        core.batch_draws = Tensor::zeros(ctx, &[width], DType::U32)?;
        Ok(())
    }

    /// Exact-GEMV width currently active for single-sequence steps.
    pub(crate) fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    /// Temporarily overrides the exact-GEMV row cutoff (used around packed
    /// `verify_batch` passes); returns the previous cutoff to restore.
    pub(crate) fn set_verify_rows(&mut self, rows: usize) -> usize {
        std::mem::replace(&mut self.verify_rows, rows)
    }

    /// Maximum packed verify rows that fit preallocated attention partials at
    /// key end `end`.
    pub(crate) fn packed_rows_at(
        &self,
        cfg: &Config,
        core: &UnifiedScratch,
        end: usize,
    ) -> usize {
        let chunks = end.max(1).div_ceil(g4::ATTN_CHUNK);
        if chunks > self.chunks {
            return 0;
        }
        let stride = g4::attn_partial_len(
            1,
            cfg.n_head,
            cfg.head_dim.max(cfg.head_dim_swa),
            chunks,
        );
        core.batch_draws.numel().min(self.partial.numel() / stride)
    }

    /// Stages token IDs into `core.batch_tokens`.
    pub(crate) fn stage_tokens(
        &self,
        core: &UnifiedScratch,
        tokens: &[u32],
    ) -> Result<()> {
        ensure!(
            tokens.len() <= self.rows,
            "run of {} tokens exceeds scratch rows {}",
            tokens.len(),
            self.rows
        );
        check_tokens(tokens, core.vocab)?;
        write_u32s(&core.batch_tokens, tokens)
    }

    /// Stages per-row PLE token overrides (`0` on multimodal soft-token rows).
    pub(crate) fn stage_ple_tokens(
        &self,
        tokens: &[u32],
        vocab: usize,
    ) -> Result<Option<&Tensor>> {
        let Some(ple) = &self.ple else {
            return Ok(None);
        };
        ensure!(
            tokens.len() <= self.rows,
            "PLE tokens of {} rows exceed scratch rows {}",
            tokens.len(),
            self.rows
        );
        check_tokens(tokens, vocab)?;
        write_u32s(&ple.tokens, tokens)?;
        Ok(Some(&ple.tokens))
    }

    /// Stages chunk-local multimodal soft-token embeddings (`[n_soft * hidden]`
    /// F32) and destination row indices (`[n_soft]` U32), growing lazy buffers
    /// as needed.
    pub(crate) fn stage_soft(
        &mut self,
        ctx: &MetalContext,
        soft_f32: &[f32],
        rows: &[u32],
    ) -> Result<()> {
        let n_soft = rows.len();
        ensure!(
            soft_f32.len() == n_soft * self.hidden,
            "soft_f32 len {} != {} * {}",
            soft_f32.len(),
            n_soft,
            self.hidden
        );
        if n_soft == 0 {
            return Ok(());
        }
        let need_f32 = soft_f32.len();
        if self.soft_buf.as_ref().is_none_or(|t| t.numel() < need_f32) {
            self.soft_buf = Some(Tensor::uninit(ctx, &[need_f32], DType::F32)?);
        }
        if self.soft_rows.as_ref().is_none_or(|t| t.numel() < n_soft) {
            self.soft_rows = Some(Tensor::uninit(ctx, &[n_soft], DType::U32)?);
        }
        let sb = self.soft_buf.as_ref().context("soft_buf missing")?;
        let sr = self.soft_rows.as_ref().context("soft_rows missing")?;
        sb.view(0, &[need_f32])?.write_bytes(bytemuck::cast_slice(soft_f32))?;
        sr.view(0, &[n_soft])?.write_bytes(bytemuck::cast_slice(rows))?;
        Ok(())
    }

    /// View of row `row` in `h` (`[hidden]` F32).
    pub(crate) fn h_row(&self, row: usize, hidden: usize) -> Result<Tensor> {
        self.h.view(row * hidden, &[hidden])
    }
}

/// Scratch wrapper composing the shared [`UnifiedScratch`] core with Gemma 4's
/// op-specific [`Gemma4GraphScratch`] for continuous batching through
/// [`rows::DeviceGraph`].
pub(crate) struct Gemma4GraphBatchScratch {
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Gemma4GraphScratch,
    /// The streams of a layer-major prefill, when `exec` runs one.
    layer_group: Option<LayerGroupScratch>,
}

impl Gemma4GraphBatchScratch {
    /// Allocates shared scratch and Gemma 4 op scratch sized for `exec` and
    /// states up to `capacity` tokens.
    ///
    /// Allocates a 2-slot `next_token` buffer for pipelined GPU decode and a
    /// `max_run_rows()`-length `batch_tokens` buffer shared by prefill chunks
    /// and batched decode/verify passes.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Gemma4GraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let vocab = exec.cfg.vocab;
        let verify_rows = exec.verify_max_rows;
        let rows = exec.max_run_rows();
        let max_batch = exec.max_batch_rows();
        let next_token = Tensor::zeros(ctx, &[2], DType::U32)?;
        let batch_tokens = Tensor::zeros(ctx, &[rows], DType::U32)?;
        let batch_logits = Tensor::zeros(ctx, &[verify_rows, vocab], DType::F32)?;
        let batch_draws = Tensor::zeros(ctx, &[verify_rows], DType::U32)?;
        let logits = batch_logits.view(0, &[vocab])?;
        let sampler = SamplerScratch::new(ctx, vocab)?;
        let core = UnifiedScratch::from_parts(
            vocab,
            max_batch,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
        );
        let scratch = exec.new_scratch(ctx, capacity)?;
        let layer_group = exec
            .layer_group_rows()
            .map(|rows| LayerGroupScratch::new(ctx, rows, exec.cfg.hidden))
            .transpose()?;
        Ok(Self { core, scratch, layer_group })
    }

    /// Returns the persistent sampler for batch slot `slot`, if allocated.
    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }

    /// Ensures `slots` persistent session samplers exist (and reserves packed
    /// GEMV buffers when batching more than one slot).
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        slots: usize,
    ) -> Result<()> {
        if slots > 1 && self.core.max_batch > 1 {
            self.scratch.reserve_packed_rows(ctx, &mut self.core)?;
        }
        self.core.resize_session_slots(ctx, slots)
    }

    /// Moves sampler penalty counts between the engine slot and a batch slot,
    /// reserving packed GEMV buffers first when growing past one batch slot.
    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        if let CountsSlot::Batch(i) = to
            && i >= self.core.session_samplers.len()
            && i < self.core.max_batch
        {
            self.resize_session_slots(ctx, i + 1)?;
        }
        self.core.move_sampler_counts(ctx, from, to)
    }
}

impl rows::BatchScratch for Gemma4GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        self.core.buffers()
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.core.sampler_at(slot)
    }
}
