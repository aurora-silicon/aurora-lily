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

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
#[cfg(target_os = "macos")]
use objc2_metal::MTLBuffer;

use crate::embeddinggemma2::mmproj::{AudioConfig, VisionConfig, find_mmproj_beside};
use crate::embeddinggemma2::multimodal::MmProj;
use crate::engine::cache::host_copy;
use crate::engine::media::{MediaSpan, PreparedMedia};
use crate::engine::{
    CountsSlot, Draw, LoadOptions, PrefixVisitor, Segment, VerifyBlock, VisionMode,
    VisionTower, checkpoint, rows, scheduling,
};
use crate::experts::expert_cache::plan::{self, PrefillPolicy, SlabPlan};
use crate::experts::expert_cache::{
    BorrowBudget, ExpertBorrowStats, ExpertCache, ExpertCacheBuilder, ExpertCacheStats,
};
use crate::experts::expert_store::GgufExpertStore;
#[cfg(target_os = "linux")]
use crate::gemma4::ane_prefill::{Gemma4AneLayerWeights, Gemma4AnePrefill};
use crate::gemma4::config::{ARCH as GEMMA4_ARCH, Config, k_rot_of};
use crate::gemma4::draft;
use crate::gemma4::mlx::parse_hf_dir;
use crate::gemma4::tokenizer;
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::graph_ir::fit::fit_with_ane_fallback;
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::graph_ir::state::{LayerStatePlan, UnifiedSnapshot, UnifiedState};
use crate::graph_ir::vision::MultimodalTower;
use crate::kernels::gemma4::{self as g4, AttnShape};
use crate::kernels::glm53::{self as k, QWeight, QWeightLayout};
use crate::kernels::projection::{ProjectionRows, gemv_chunks, row_chunks};
use crate::kernels::sample::{
    DraftDist, DraftDists, SamplerScratch, SamplingParams, VerifyBarriers,
    VerifySampling, draft_params, draft_step, sample_draft_f32, sample_draft_prob_f32,
    sample_f32, samples,
};
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::safetensors::{Checkpoint, SafetensorsDType, TensorMeta};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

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
const PROMPT_RUN_POLICY: PrefillPolicy = PrefillPolicy::KeepContext(16384);

/// Tensor name prefixes skipped cleanly when loading text-only MLX weights.
const SKIP_PREFIXES: &[&str] = &[
    "vision_tower.",
    "model.vision_tower.",
    "embed_vision.",
    "model.embed_vision.",
    "audio_tower.",
    "model.audio_tower.",
    "embed_audio.",
    "model.embed_audio.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "language_model.mtp.",
    "model.language_model.mtp.",
    "mtp.",
];

/// Returns true for routed expert weight tensors that can be streamed from SSD
/// through an [`ExpertCache`].
fn is_routed_expert_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

/// Rows a state of `context` tokens may grow to with default narrow lookahead.
fn capacity_cap(context: usize) -> usize {
    (context + MAX_ROWS).min(MAX_SEQ)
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

/// Resolves a spec tensor reference (with or without trailing `.weight`) to an
/// exact GGUF tensor name.
fn resolve_optional_name(gguf: &Gguf, raw: &str) -> Option<String> {
    if gguf.tensor(raw).is_some() {
        return Some(raw.to_string());
    }
    let base = strip_weight_suffix(raw);
    if base != raw && gguf.tensor(base).is_some() {
        return Some(base.to_string());
    }
    let with_weight = format!("{base}.weight");
    if gguf.tensor(&with_weight).is_some() {
        return Some(with_weight);
    }
    None
}

/// Resolves a required spec tensor reference to an exact GGUF tensor name.
fn resolve_tensor_name(gguf: &Gguf, raw: &str, role: &str) -> Result<String> {
    resolve_optional_name(gguf, raw)
        .with_context(|| format!("GGUF has no tensor for {role} (spec name {raw:?})"))
}

/// Loads a required `QWeight` and checks its `(cols, rows)` shape.
fn load_q_checked(
    mapped: &Mapped,
    name: &str,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<QWeight> {
    let w = mapped.q(name)?;
    ensure!(
        w.cols == expected_cols && w.rows == expected_rows,
        "{name} has shape [cols={}, rows={}], expected [cols={expected_cols}, rows={expected_rows}]",
        w.cols,
        w.rows
    );
    Ok(w)
}

/// Loads a required F32 tensor and checks its element count.
fn load_f32_checked(
    mapped: &Mapped,
    name: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let t = mapped.f32(name)?;
    ensure!(
        t.numel() == expected_len,
        "{name} has {} elements, expected {expected_len}",
        t.numel()
    );
    Ok(t)
}

/// Tensor names resolved from one layer's [`ModelGraphSpec`] template (falling
/// back to canonical `blk.{il}.*` names for Gemma-specific optional or MoE/PLE
/// tensors that base `GraphOp` variants do not represent).
struct LayerNames {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
    q_norm: String,
    k_norm: String,
    post_attn_norm: String,
    ffn_norm: String,
    gate: String,
    up: String,
    down: String,
    post_ffw_norm: String,
    router: String,
    router_scale: String,
    post_ffw_norm_1: String,
    pre_ffw_norm_2: String,
    gate_up_exps: String,
    down_exps: String,
    down_scale: String,
    post_ffw_norm_2: String,
    ple_inp_gate: String,
    ple_proj: String,
    ple_post_norm: String,
    out_scale: String,
    rope_freqs: Option<String>,
    rope_base_override: Option<f32>,
    kv_source_override: Option<usize>,
}

/// Extracts expanded tensor names and KV-sharing metadata for layer `il` from
/// `spec`.
fn extract_layer_names(spec: &ModelGraphSpec, il: usize) -> Result<LayerNames> {
    let tpl_name = spec
        .layer_schedule
        .get(il)
        .with_context(|| format!("spec.layer_schedule missing entry for layer {il}"))?;
    let ops = spec.layer_templates.get(tpl_name).with_context(|| {
        format!("spec.layer_templates missing template {tpl_name:?} for layer {il}")
    })?;
    let d = |suffix: &str| format!("blk.{il}.{suffix}");
    let mut names = LayerNames {
        attn_norm: d("attn_norm.weight"),
        q: d("attn_q.weight"),
        k: d("attn_k.weight"),
        v: d("attn_v.weight"),
        o: d("attn_output.weight"),
        q_norm: d("attn_q_norm.weight"),
        k_norm: d("attn_k_norm.weight"),
        post_attn_norm: d("post_attention_norm.weight"),
        ffn_norm: d("ffn_norm.weight"),
        gate: d("ffn_gate.weight"),
        up: d("ffn_up.weight"),
        down: d("ffn_down.weight"),
        post_ffw_norm: d("post_ffw_norm.weight"),
        router: d("ffn_gate_inp.weight"),
        router_scale: d("ffn_gate_inp.scale"),
        post_ffw_norm_1: d("post_ffw_norm_1.weight"),
        pre_ffw_norm_2: d("pre_ffw_norm_2.weight"),
        gate_up_exps: d("ffn_gate_up_exps.weight"),
        down_exps: d("ffn_down_exps.weight"),
        down_scale: d("ffn_down_exps.scale"),
        post_ffw_norm_2: d("post_ffw_norm_2.weight"),
        ple_inp_gate: d("inp_gate.weight"),
        ple_proj: d("proj.weight"),
        ple_post_norm: d("post_norm.weight"),
        out_scale: d("layer_output_scale.weight"),
        rope_freqs: None,
        rope_base_override: None,
        kv_source_override: None,
    };

    let exp = |s: &str| expand_layer_template(s, il);
    let mut seen_attn = false;
    for op in ops {
        match op {
            GraphOp::RmsNorm { input, output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "h" if input == "x" && !seen_attn => names.attn_norm = w,
                    "h" if input == "x" => names.ffn_norm = w,
                    "o" => names.post_attn_norm = w,
                    "m1" => names.post_ffw_norm_1 = w,
                    "n2" => names.pre_ffw_norm_2 = w,
                    "m2" => names.post_ffw_norm_2 = w,
                    "ffn_out" => names.post_ffw_norm = w,
                    _ => {}
                }
            }
            GraphOp::Linear { input, output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "q" => names.q = w,
                    "k" => names.k = w,
                    "v" => names.v = w,
                    "o" => names.o = w,
                    "gate" => names.gate = w,
                    "up" => names.up = w,
                    "m1" | "ffn_out" => names.down = w,
                    _ if input == "attn" => names.o = w,
                    _ if input == "act" => names.down = w,
                    _ => {}
                }
            }
            GraphOp::QkNorm { q_weight, k_weight, .. } => {
                if !q_weight.is_empty() {
                    names.q_norm = exp(q_weight);
                }
                if !k_weight.is_empty() {
                    names.k_norm = exp(k_weight);
                }
            }
            GraphOp::Rope { theta, freqs_weight, .. } => {
                names.rope_base_override = *theta;
                if let Some(fw) = freqs_weight {
                    names.rope_freqs = Some(exp(fw));
                }
            }
            GraphOp::GqaAttention { kv_source_layer, .. } => {
                seen_attn = true;
                names.kv_source_override = *kv_source_layer;
            }
            GraphOp::MoeBlock {
                router_weight,
                gate_up_weight,
                down_weight,
                router_scale_weight,
                expert_scale_weight,
                ..
            } => {
                if !router_weight.is_empty() {
                    names.router = exp(router_weight);
                }
                if let Some(gu) = gate_up_weight {
                    names.gate_up_exps = exp(gu);
                }
                if !down_weight.is_empty() {
                    names.down_exps = exp(down_weight);
                }
                if let Some(rs) = router_scale_weight {
                    names.router_scale = exp(rs);
                }
                if let Some(es) = expert_scale_weight {
                    names.down_scale = exp(es);
                }
            }
            GraphOp::Scale { weight: Some(w), .. } => {
                names.out_scale = exp(w);
            }
            _ => {}
        }
    }
    Ok(names)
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
            .map(|il| 2 * (cfg.k_cache_width(il) + cfg.kv_width(il)))
            .sum()
    };
    (per_row(false) * capacity
        + per_row(true) * (swa_ring_slots + checkpoints * cfg.window)
        + 4 * cfg.hidden * (1 + checkpoints)) as u64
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
        .map(|il| cfg.k_cache_width(il) + cfg.kv_width(il))
        .max()
        .unwrap_or(0);
    session_bytes_with_ring(cfg, capacity, checkpoints, swa_ring_slots)
        + (2 * widest * capacity) as u64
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
    offset: usize,
    len: usize,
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
            runs: ExecRuns::Single(ExecRun { state, offset: 0, len }),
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
                        offset: run.offset + within,
                        len: (run.len - within).min(limit),
                    },
                    within,
                )
            })
        })
    }
}

struct DraftLayerW {
    attn_norm: Tensor,
    q: QWeight,
    q_norm: Tensor,
    o: QWeight,
    post_attn_norm: Tensor,
    ffn_norm: Tensor,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    post_ffw_norm: Tensor,
    out_scale: Tensor,
    swa: bool,
    head_dim: usize,
    kv_il: usize,
}

struct DraftScratch {
    xh: Tensor,
    x: Tensor,
    hn: Tensor,
    q: Tensor,
    qo: Tensor,
    heads: Tensor,
    attn: Tensor,
    r: Tensor,
    n: Tensor,
    g: Tensor,
    u: Tensor,
    mid: Tensor,
    f: Tensor,
    h_next: Tensor,
    logits: Tensor,
    io: Tensor,
    probs: Tensor,
    draft_dists: DraftDists,
    argmax_sums: Tensor,
}

/// Standalone `gemma4-assistant` draft executor reusing
/// [`draft::DraftConfig`] and [`crate::gemma4::schema::draft`] without
/// depending on `Gemma4Model`.
struct Gemma4GraphDraft {
    _gguf: Gguf,
    mapped: Mapped,
    hidden: usize,
    ff: usize,
    heads: usize,
    eps: f32,
    rope_base: f32,
    rope_base_swa: f32,
    layers: Vec<DraftLayerW>,
    pre_proj: QWeight,
    post_proj: QWeight,
    embed: QWeight,
    output_norm: Tensor,
    rope_freqs: Tensor,
    max_drafts: usize,
    sc: DraftScratch,
}

impl Gemma4GraphDraft {
    fn load_with_capacity(
        ctx: &MetalContext,
        path: &Path,
        target: &Config,
        kv_source: &[usize],
        max_drafts: usize,
        verify_max_drafts: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=draft::MTP_MAX_DRAFTS).contains(&max_drafts),
            "draft scratch for {max_drafts} chained drafts (max {})",
            draft::MTP_MAX_DRAFTS
        );
        ensure!(
            verify_max_drafts >= max_drafts
                && verify_max_drafts <= draft::WIDE_MAX_DRAFTS,
            "draft distributions for {verify_max_drafts} proposals (range {max_drafts}..={})",
            draft::WIDE_MAX_DRAFTS
        );
        let gguf = Gguf::open(path)?;
        let draft::DraftConfig {
            n_layer,
            hidden,
            ff,
            heads,
            swa,
            head_dim: dh,
            head_dim_swa: dh_swa,
            eps,
            rope_base,
            rope_base_swa,
        } = draft::DraftConfig::from_metadata(&gguf.metadata, target)?;
        crate::gemma4::schema::validate_gguf(
            &crate::gemma4::schema::draft(target, hidden, ff, heads, &swa),
            &gguf,
        )?;
        let mapped = Mapped::map(ctx, &gguf)?;
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &swa) in swa.iter().enumerate() {
            let n = |s: &str| format!("blk.{il}.{s}");
            let d = if swa { dh_swa } else { dh };
            let tl = target
                .last_kv_layer(swa)
                .context("the target has no layer of the kind the draft model reads")?;
            let kv_il = kv_source[tl];
            layers.push(DraftLayerW {
                attn_norm: mapped.f32(&n("attn_norm.weight"))?,
                q: mapped.q(&n("attn_q.weight"))?,
                q_norm: mapped.f32(&n("attn_q_norm.weight"))?,
                o: mapped.q(&n("attn_output.weight"))?,
                post_attn_norm: mapped.f32(&n("post_attention_norm.weight"))?,
                ffn_norm: mapped.f32(&n("ffn_norm.weight"))?,
                gate: mapped.q(&n("ffn_gate.weight"))?,
                up: mapped.q(&n("ffn_up.weight"))?,
                down: mapped.q(&n("ffn_down.weight"))?,
                post_ffw_norm: mapped.f32(&n("post_ffw_norm.weight"))?,
                out_scale: mapped.f32(&n("layer_output_scale.weight"))?,
                swa,
                head_dim: d,
                kv_il,
            });
        }
        let pre_proj = mapped.q("nextn.pre_projection.weight")?;
        let post_proj = mapped.q("nextn.post_projection.weight")?;
        let embed = mapped.q("token_embd.weight")?;
        let output_norm = mapped.f32("output_norm.weight")?;
        let rope_freqs = mapped.f32("rope_freqs.weight")?;
        let z = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let qw = heads * dh.max(dh_swa);
        let sc = DraftScratch {
            xh: z(2 * target.hidden)?,
            x: z(hidden)?,
            hn: z(hidden)?,
            q: z(qw)?,
            qo: z(qw)?,
            heads: z(qw)?,
            attn: z(hidden)?,
            r: z(hidden)?,
            n: z(hidden)?,
            g: z(ff)?,
            u: z(ff)?,
            mid: z(ff)?,
            f: z(hidden)?,
            h_next: z(target.hidden)?,
            logits: z(target.vocab)?,
            io: Tensor::zeros(ctx, &[max_drafts + 1], DType::U32)?,
            probs: z(max_drafts)?,
            draft_dists: DraftDists::new(ctx, verify_max_drafts)?,
            argmax_sums: z(crate::kernels::elementwise::ARGMAX_GROUPS)?,
        };
        Ok(Self {
            _gguf: gguf,
            mapped,
            hidden,
            ff,
            heads,
            eps,
            rope_base,
            rope_base_swa,
            layers,
            pre_proj,
            post_proj,
            embed,
            output_norm,
            rope_freqs,
            max_drafts,
            sc,
        })
    }

    fn bytes(&self) -> usize {
        self.mapped.buffers.iter().map(|b| b.length()).sum()
    }

    fn draft_dist(&self, slot: usize) -> Result<DraftDist> {
        self.sc.draft_dists.slot(slot)
    }

    fn write_point_mass_dists(&self, drafts: &[u32]) -> Result<()> {
        self.sc.draft_dists.write_point_mass(drafts)
    }

    fn stage_token(&self, token: u32) -> Result<()> {
        write_u32s(&self.sc.io, &[token])
    }

    fn read_kept(&self, n: usize, min_prob: Option<f32>) -> Result<Vec<u32>> {
        ensure!(n <= self.max_drafts, "{n} drafts exceed {}", self.max_drafts);
        let mut tokens = [0u32; draft::MTP_MAX_DRAFTS];
        copy_gpu_to_host_at(
            &self.sc.io,
            4,
            bytemuck::cast_slice_mut(&mut tokens[..n]),
            0,
            n * 4,
        );
        let keep = if let Some(floor) = min_prob {
            let mut probs = [0.0f32; draft::MTP_MAX_DRAFTS];
            copy_gpu_to_host_at(
                &self.sc.probs,
                0,
                bytemuck::cast_slice_mut(&mut probs[..n]),
                0,
                n * 4,
            );
            probs[..n].iter().take_while(|&&p| p >= floor).count()
        } else {
            n
        };
        Ok(tokens[..keep].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_with_params(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        target: &Gemma4GraphExec,
        st: &Gemma4GraphState,
        core: &UnifiedScratch,
        tsc: &Gemma4GraphScratch,
        h: &Tensor,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        ensure!((1..=self.max_drafts).contains(&n), "{n} drafts");
        ensure!(st.core.pos() > 0, "drafting before any token was fed");
        let th = target.cfg.hidden;
        let sc = &self.sc;
        let p = st.core.pos();
        let e_part = sc.xh.view(0, &[th])?;
        let h_part = sc.xh.view(th, &[th])?;
        g4::copy(ctx, pass, h, &h_part, th)?;
        let head_params = draft_params(params);
        for d in 0..n {
            let token = sc.io.view(d, &[1])?;
            g4::embed(
                ctx,
                pass,
                &target.embed,
                &token,
                &e_part,
                1,
                target.embed_scale,
            )?;
            pass.memory_barrier()?;
            k::gemv(ctx, pass, &self.pre_proj, &sc.xh, &sc.x, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                pass,
                &[(&self.pre_proj, &sc.x)],
                &sc.xh,
                1,
            )?;
            pass.memory_barrier()?;
            for (il, l) in self.layers.iter().enumerate() {
                self.encode_layer(ctx, pass, target, st, tsc, l, il, p)?;
            }
            k::gemv(ctx, pass, &self.embed, &sc.hn, &sc.logits, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                pass,
                &[(&self.embed, &sc.logits)],
                &sc.hn,
                1,
            )?;
            if d + 1 < n {
                k::gemv(ctx, pass, &self.post_proj, &sc.hn, &sc.h_next, 1)?;
                crate::lora::apply_lora_qweight_sets(
                    ctx,
                    pass,
                    &[(&self.post_proj, &sc.h_next)],
                    &sc.hn,
                    1,
                )?;
            }
            pass.memory_barrier()?;
            let out = sc.io.view(d + 1, &[1])?;
            let dist = sc.draft_dists.slot(d)?;
            if samples(params) {
                sample_draft_f32(
                    ctx,
                    pass,
                    &sc.logits,
                    &core.sampler,
                    &head_params,
                    draft_step(step0 + d),
                    &out,
                    &dist,
                )?;
            } else {
                let prob = sc.probs.view(d, &[1])?;
                sample_draft_prob_f32(
                    ctx,
                    pass,
                    &sc.logits,
                    &core.sampler,
                    &head_params,
                    draft_step(step0 + d),
                    &out,
                    &dist,
                    &prob,
                    &sc.argmax_sums,
                )?;
            }
            if d + 1 < n {
                g4::copy(ctx, pass, &sc.h_next, &h_part, th)?;
                pass.memory_barrier()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        target: &Gemma4GraphExec,
        st: &Gemma4GraphState,
        tsc: &Gemma4GraphScratch,
        l: &DraftLayerW,
        il: usize,
        p: usize,
    ) -> Result<()> {
        let sc = &self.sc;
        let (hd, eps) = (self.hidden, self.eps);
        g4::rmsnorm(ctx, pass, &sc.x, &l.attn_norm, &sc.hn, 1, hd, eps)?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.q, &sc.hn, &sc.q, 1)?;
        crate::lora::apply_lora_qweight_sets(ctx, pass, &[(&l.q, &sc.q)], &sc.hn, 1)?;
        pass.memory_barrier()?;
        let kv_il = l.kv_il;
        let k_norm = target.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let (k_cache, v_cache) = st.core.row_major_kv(kv_il)?;
        let tc = &target.cfg;
        let swa = tc.swa[kv_il];
        let slots = if swa { target.swa_ring_slots } else { st.core.capacity() };
        let qshape = AttnShape {
            head_dim: l.head_dim,
            heads: self.heads,
            kv_heads: 0,
            ring: slots,
            window: 0,
            k_cache,
            v_cache,
            k_rot: tc.k_rot[kv_il],
            k_norm,
        };
        g4::qkv_queries(
            ctx,
            pass,
            &qshape,
            &sc.q,
            &l.q_norm,
            (!l.swa).then_some(&self.rope_freqs),
            &sc.qo,
            p,
            if l.swa { self.rope_base_swa } else { self.rope_base },
            eps,
        )?;
        pass.memory_barrier()?;
        let a = AttnShape {
            head_dim: l.head_dim,
            heads: self.heads,
            kv_heads: tc.n_head_kv[kv_il],
            ring: slots,
            window: if swa { tc.window - 1 } else { 0 },
            k_cache,
            v_cache,
            k_rot: tc.k_rot[kv_il],
            k_norm,
        };
        g4::attention(
            ctx,
            pass,
            &a,
            &sc.qo,
            &tsc.partial,
            &sc.heads,
            p - 1,
            1,
            tsc.verify_rows,
        )?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.o, &sc.heads, &sc.attn, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&l.o, &sc.attn)],
            &sc.heads,
            1,
        )?;
        pass.memory_barrier()?;
        g4::post_attn(
            ctx,
            pass,
            &sc.attn,
            &l.post_attn_norm,
            &sc.x,
            &sc.r,
            [&l.ffn_norm, &l.ffn_norm, &l.ffn_norm],
            [&sc.n, &sc.n, &sc.n],
            1,
            hd,
            eps,
        )?;
        pass.memory_barrier()?;
        k::gemv_sets(ctx, pass, &[(&l.gate, &sc.g), (&l.up, &sc.u)], &sc.n, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&l.gate, &sc.g), (&l.up, &sc.u)],
            &sc.n,
            1,
        )?;
        pass.memory_barrier()?;
        g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, self.ff)?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.down, &sc.mid, &sc.f, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&l.down, &sc.f)],
            &sc.mid,
            1,
        )?;
        pass.memory_barrier()?;
        let next = self.layers.get(il + 1).map_or(&self.output_norm, |n| &n.attn_norm);
        g4::ffn_out1(
            ctx,
            pass,
            &sc.f,
            &l.post_ffw_norm,
            &sc.r,
            &l.out_scale,
            &sc.x,
            Some((next, &sc.hn)),
            1,
            hd,
            eps,
        )?;
        pass.memory_barrier()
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
    /// Opens and zero-copy maps a Gemma 4 GGUF using the validated
    /// [`ModelGraphSpec`]'s tensor names, layer schedule, and dimensions with
    /// default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and zero-copy maps a Gemma 4 GGUF with full [`LoadOptions`]
    /// (optional `mmproj` vision/audio tower, `gemma4-assistant` draft model,
    /// memory limit, and Linux H16/H17 ANE prefill accelerator).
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
        ensure!(
            spec.arch_family == GEMMA4_ARCH,
            "Gemma4GraphExec expected arch_family {GEMMA4_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let cfg = Config::from_gguf(gguf)?;
        ensure!(
            spec.dims.num_layers == cfg.n_layer
                && spec.layer_schedule.len() == cfg.n_layer,
            "spec layer count ({} / schedule {}) does not match GGUF block_count {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.n_layer
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
            "spec dims (hidden={}, vocab={}) do not match GGUF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden,
            cfg.vocab
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.n_head,
            "spec num_attention_heads {} does not match GGUF {}",
            spec.dims.num_attention_heads,
            cfg.n_head
        );
        if spec.dims.tie_word_embeddings {
            ensure!(
                gguf.tensor("output.weight").is_none(),
                "spec ties embeddings, but GGUF contains untied output.weight"
            );
        }

        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let explicit_slots = plan::explicit_slots(options);
        let mut effective_limit = plan::memory_limit(
            ctx,
            &gguf.path,
            options.memory_limit,
            options.mmproj.as_deref(),
        );

        // Decide before mapping whether a MoE checkpoint needs SSD expert
        // streaming (`--expert-slots` / `LILY_EXPERT_SLOTS`, or an explicit or
        // auto-derived memory limit too tight to hold all routed experts
        // resident alongside non-expert weights, scratch, and a minimum
        // 4096-token session). Dense checkpoints cannot stream experts, so an
        // auto-derived limit is dropped for them (explicit `--memory-limit-gb`
        // still applies).
        let stream_store = if explicit_slots.is_some() || effective_limit.is_some() {
            if cfg.is_moe() {
                let store = GgufExpertStore::open_fused_gate_up(
                    gguf,
                    cfg.n_layer,
                    cfg.n_expert,
                    cfg.ff_expert,
                    cfg.hidden,
                )?;
                let non_expert_bytes: u64 = gguf
                    .tensors
                    .iter()
                    .filter(|t| !is_routed_expert_tensor(&t.name))
                    .map(|t| t.bytes)
                    .sum();
                let swa_est = ring_slots(&cfg);
                let min_session = session_peak_with_ring(
                    &cfg,
                    capacity_cap(4096),
                    checkpoints,
                    swa_est,
                )
                .saturating_add(4096u64.saturating_mul(partial_bytes_per_token(&cfg)));
                let min_scratch = (256u64 << 20).saturating_add(PASS_ARENAS as u64);
                let need_streaming = explicit_slots.is_some()
                    || effective_limit.is_some_and(|limit| {
                        non_expert_bytes
                            .saturating_add(store.total_expert_bytes())
                            .saturating_add(min_scratch)
                            .saturating_add(min_session)
                            > limit
                    });
                if need_streaming { Some(store) } else { None }
            } else {
                if options.memory_limit.is_none() {
                    effective_limit = None;
                }
                None
            }
        } else {
            None
        };
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "gemma4: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        let skip_routed_experts = stream_store.is_some() && cfg.is_moe();
        let generation = checkpoint::file_generation(&gguf.path)?;
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        let mapped = if skip_routed_experts {
            Mapped::map_only(ctx, gguf, |t| !is_routed_expert_tensor(&t.name))?
        } else {
            Mapped::map(ctx, gguf)?
        }
        .with_lora(lora_set.clone());
        // Placeholder tiny 1-byte tensor used only when `skip_routed_experts` is
        // true; replaced with the ExpertCache slab views before any pass runs.
        let placeholder_q = |ty: GgmlType, cols: usize| -> Result<QWeight> {
            let t = Tensor::zeros(ctx, &[1], DType::I8)?;
            Ok(QWeight {
                t,
                ty,
                cols,
                rows: 0,
                row_bytes: 0,
                layout: QWeightLayout::RowMajor,
                mlx: None,
                lora: None,
            })
        };
        let h = cfg.hidden;
        let ones_scale = Tensor::from_f32(ctx, &[1.0], &[1])?;

        let embed_name =
            resolve_tensor_name(gguf, &spec.embeddings.embed_tokens, "embed_tokens")?;
        let embed = load_q_checked(&mapped, &embed_name, h, cfg.vocab)?;

        let lm_head = if !spec.dims.tie_word_embeddings {
            match &spec.embeddings.lm_head {
                Some(raw) => {
                    let name = resolve_tensor_name(gguf, raw, "lm_head")?;
                    Some(load_q_checked(&mapped, &name, h, cfg.vocab)?)
                }
                None => None,
            }
        } else {
            None
        };

        let output_norm_name =
            resolve_tensor_name(gguf, &spec.embeddings.final_norm, "final_norm")?;
        let output_norm = load_f32_checked(&mapped, &output_norm_name, h)?;

        let rope_freqs =
            if let Some(name) = resolve_optional_name(gguf, "rope_freqs.weight") {
                Some(load_f32_checked(&mapped, &name, cfg.head_dim / 2)?)
            } else {
                None
            };

        let ple = if cfg.has_ple() {
            let total_ple = cfg.ple_dim * cfg.n_layer;
            Some(PleGlobalW {
                tok_embd: load_q_checked(
                    &mapped,
                    "per_layer_token_embd.weight",
                    total_ple,
                    cfg.vocab,
                )?,
                model_proj: load_q_checked(
                    &mapped,
                    "per_layer_model_proj.weight",
                    h,
                    total_ple,
                )?,
                proj_norm: load_f32_checked(
                    &mapped,
                    "per_layer_proj_norm.weight",
                    cfg.ple_dim,
                )?,
            })
        } else {
            None
        };

        let mut kv_source = Vec::with_capacity(cfg.n_layer);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut spec_rope_freqs: Option<String> = None;
        for il in 0..cfg.n_layer {
            let names = extract_layer_names(spec, il)?;
            if spec_rope_freqs.is_none() {
                spec_rope_freqs = names.rope_freqs.clone();
            }
            let src_il = names.kv_source_override.unwrap_or(cfg.kv_source[il]);
            ensure!(
                src_il == cfg.kv_source[il],
                "layer {il}: spec kv_source_layer {src_il} != GGUF kv_source {}",
                cfg.kv_source[il]
            );
            kv_source.push(src_il);

            let d = cfg.head_dim_of(il);
            let qw = cfg.q_width(il);
            let kw = cfg.kv_width(il);
            let ff = cfg.ff_of(il);
            let rope_base =
                names.rope_base_override.unwrap_or_else(|| cfg.rope_base_of(il));

            let attn_norm_name =
                resolve_tensor_name(gguf, &names.attn_norm, "attn_norm")?;
            let q_name = resolve_tensor_name(gguf, &names.q, "attn_q")?;
            let o_name = resolve_tensor_name(gguf, &names.o, "attn_output")?;
            let q_norm_name = resolve_tensor_name(gguf, &names.q_norm, "attn_q_norm")?;
            let post_attn_norm_name = resolve_tensor_name(
                gguf,
                &names.post_attn_norm,
                "post_attention_norm",
            )?;
            let ffn_norm_name = resolve_tensor_name(gguf, &names.ffn_norm, "ffn_norm")?;
            let gate_name = resolve_tensor_name(gguf, &names.gate, "ffn_gate")?;
            let up_name = resolve_tensor_name(gguf, &names.up, "ffn_up")?;
            let down_name = resolve_tensor_name(gguf, &names.down, "ffn_down")?;
            let post_ffw_norm_name =
                resolve_tensor_name(gguf, &names.post_ffw_norm, "post_ffw_norm")?;

            let (k_w, v_w, k_norm) = if cfg.has_kv(il) {
                let k_name = resolve_tensor_name(gguf, &names.k, "attn_k")?;
                let k_norm_name =
                    resolve_tensor_name(gguf, &names.k_norm, "attn_k_norm")?;
                let v_w = if let Some(v_name) = resolve_optional_name(gguf, &names.v) {
                    Some(load_q_checked(&mapped, &v_name, h, kw)?)
                } else {
                    ensure!(
                        !cfg.swa[il],
                        "layer {il}: sliding-window layer missing attn_v.weight"
                    );
                    None
                };
                (
                    Some(load_q_checked(&mapped, &k_name, h, kw)?),
                    v_w,
                    Some(load_f32_checked(&mapped, &k_norm_name, d)?),
                )
            } else {
                (None, None, None)
            };

            let moe = if cfg.is_moe() {
                let e = cfg.n_expert;
                let router_name =
                    resolve_tensor_name(gguf, &names.router, "ffn_gate_inp")?;
                let router_scale_name =
                    resolve_optional_name(gguf, &names.router_scale)
                        .or_else(|| {
                            resolve_optional_name(
                                gguf,
                                &format!("blk.{il}.ffn_gate_inp.scale.weight"),
                            )
                        })
                        .with_context(|| {
                            format!(
                                "GGUF has no tensor for layer {il} ffn_gate_inp.scale"
                            )
                        })?;
                let down_scale_name = resolve_optional_name(gguf, &names.down_scale)
                    .or_else(|| {
                        resolve_optional_name(
                            gguf,
                            &format!("blk.{il}.ffn_down_exps.scale.weight"),
                        )
                    })
                    .with_context(|| {
                        format!("GGUF has no tensor for layer {il} ffn_down_exps.scale")
                    })?;
                let gate_up_name =
                    resolve_tensor_name(gguf, &names.gate_up_exps, "ffn_gate_up_exps")?;
                let down_exps_name =
                    resolve_tensor_name(gguf, &names.down_exps, "ffn_down_exps")?;
                let post_ffw_norm_1_name = resolve_tensor_name(
                    gguf,
                    &names.post_ffw_norm_1,
                    "post_ffw_norm_1",
                )?;
                let pre_ffw_norm_2_name =
                    resolve_tensor_name(gguf, &names.pre_ffw_norm_2, "pre_ffw_norm_2")?;
                let post_ffw_norm_2_name = resolve_tensor_name(
                    gguf,
                    &names.post_ffw_norm_2,
                    "post_ffw_norm_2",
                )?;

                let scale_vals =
                    load_f32_checked(&mapped, &router_scale_name, h)?.to_f32()?;
                let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                let router_w_vals: Vec<f32> =
                    scale_vals.iter().map(|&v| v * inv_sqrt_h).collect();

                let (gate_up_exps, down_exps) = if skip_routed_experts {
                    ensure!(
                        is_routed_expert_tensor(&gate_up_name)
                            && is_routed_expert_tensor(&down_exps_name),
                        "layer {il}: streaming routed experts requires canonical names, got {gate_up_name:?} and {down_exps_name:?}"
                    );
                    let gu_info = gguf.require(&gate_up_name)?;
                    let dn_info = gguf.require(&down_exps_name)?;
                    (
                        placeholder_q(gu_info.ty, gu_info.row_len())?,
                        placeholder_q(dn_info.ty, dn_info.row_len())?,
                    )
                } else {
                    (
                        load_q_checked(
                            &mapped,
                            &gate_up_name,
                            h,
                            2 * cfg.ff_expert * e,
                        )?,
                        load_q_checked(&mapped, &down_exps_name, cfg.ff_expert, h * e)?,
                    )
                };

                Some(MoeLayerW {
                    post_ffw_norm_1: load_f32_checked(
                        &mapped,
                        &post_ffw_norm_1_name,
                        h,
                    )?,
                    router: load_q_checked(&mapped, &router_name, h, e)?,
                    router_w: Tensor::from_f32(ctx, &router_w_vals, &[h])?,
                    pre_ffw_norm_2: load_f32_checked(&mapped, &pre_ffw_norm_2_name, h)?,
                    gate_up_exps,
                    down_exps,
                    slot_of: None,
                    n_slots: e,
                    down_scale: load_f32_checked(&mapped, &down_scale_name, e)?,
                    post_ffw_norm_2: load_f32_checked(
                        &mapped,
                        &post_ffw_norm_2_name,
                        h,
                    )?,
                })
            } else {
                None
            };

            let ple_layer = if cfg.has_ple() {
                let inp_gate_name =
                    resolve_tensor_name(gguf, &names.ple_inp_gate, "inp_gate")?;
                let proj_name = resolve_tensor_name(gguf, &names.ple_proj, "proj")?;
                let post_norm_name =
                    resolve_tensor_name(gguf, &names.ple_post_norm, "post_norm")?;
                Some(PleLayerW {
                    inp_gate: load_q_checked(&mapped, &inp_gate_name, h, cfg.ple_dim)?,
                    proj: load_q_checked(&mapped, &proj_name, cfg.ple_dim, h)?,
                    post_norm: load_f32_checked(&mapped, &post_norm_name, h)?,
                })
            } else {
                None
            };

            let out_scale = if let Some(scale_name) =
                resolve_optional_name(gguf, &names.out_scale)
            {
                load_f32_checked(&mapped, &scale_name, 1)?
            } else {
                ones_scale.clone()
            };

            layers.push(LayerW {
                attn_norm: load_f32_checked(&mapped, &attn_norm_name, h)?,
                q: load_q_checked(&mapped, &q_name, h, qw)?,
                k: k_w,
                v: v_w,
                o: load_q_checked(&mapped, &o_name, qw, h)?,
                q_norm: load_f32_checked(&mapped, &q_norm_name, d)?,
                k_norm,
                post_attn_norm: load_f32_checked(&mapped, &post_attn_norm_name, h)?,
                ffn_norm: load_f32_checked(&mapped, &ffn_norm_name, h)?,
                gate: load_q_checked(&mapped, &gate_name, h, ff)?,
                up: load_q_checked(&mapped, &up_name, h, ff)?,
                down: load_q_checked(&mapped, &down_name, ff, h)?,
                moe,
                post_ffw_norm: load_f32_checked(&mapped, &post_ffw_norm_name, h)?,
                ple: ple_layer,
                out_scale,
                rope_base,
            });
        }

        let rope_freqs = match spec_rope_freqs.as_deref() {
            Some(raw) => {
                let name = resolve_tensor_name(gguf, raw, "rope_freqs")?;
                Some(load_f32_checked(&mapped, &name, cfg.head_dim / 2)?)
            }
            None => rope_freqs,
        };

        // G16 GPUs (M4) keep their own Q5_K GEMVs (`gemv_g16.comp`); non-G16
        // GPUs (M5 Max) use the int8 `q8x` activation fast path for Q5_K MoE
        // projections and f16 `xh` activations for IQ2_XXS/IQ4_NL experts.
        let q8x = cfg.is_moe()
            && !ctx.g16()
            && layers
                .first()
                .is_some_and(|l| l.q.mlx.is_none() && l.q.ty == GgmlType::Q5K);
        let q8x_experts = !ctx.g16()
            && layers.first().and_then(|l| l.moe.as_ref()).is_some_and(|m| {
                m.gate_up_exps.mlx.is_none() && m.gate_up_exps.ty == GgmlType::Q5K
            });

        // Load companion `mmproj` (vision + audio) before sizing ANE, the SSD
        // expert slab, or fitting `--memory-limit-gb` so its Vulkan-mapped
        // buffers are counted in `ctx.current_allocated()`.
        let (vision, _mmproj_path) =
            Self::load_mmproj_if_enabled(ctx, &gguf.path, cfg.hidden, options)?;
        let has_nc_vision = cfg.vision_non_causal() && vision.has_non_causal_vision();
        let swa_ring_slots = ring_slots_for(&cfg, has_nc_vision);
        let embed_scale =
            spec.embeddings.embed_scale.unwrap_or((cfg.hidden as f32).sqrt());
        let softcap = spec.embeddings.logit_softcap.unwrap_or(cfg.softcap);
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let checkpoint_id = if let Some(ref lora) = lora_set {
            lora.finish()?;
            format!("{checkpoint_id};lora={}", lora.identity())
        } else {
            checkpoint_id
        };
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        let (loaded_draft, max_drafts, verify_max_rows, draft_min_prob) =
            Self::load_optional_draft(
                ctx,
                &gguf.path,
                &cfg,
                &kv_source,
                options,
                effective_limit,
                stream_store.is_some(),
            )?;

        // Load optional H16/H17 ANE prefill accelerator before sizing the SSD
        // expert slab so total ANE resident RAM (Vulkan surfaces + non-Vulkan
        // kernel HWX/snapshot memory) is accounted cleanly against
        // `--memory-limit-gb`.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        let ane = if options.lora.is_some() {
            None
        } else {
            let skip_auto_ane = ane_auto
                && stream_store.as_ref().is_some_and(|store| {
                    let Some(limit) = effective_limit else {
                        return false;
                    };
                    let used = ctx.current_allocated() as u64;
                    let min_session = session_peak_with_ring(
                        &cfg,
                        capacity_cap(4096),
                        checkpoints,
                        swa_ring_slots,
                    )
                    .saturating_add(
                        4096u64.saturating_mul(partial_bytes_per_token(&cfg)),
                    );
                    let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
                    let avail = limit.saturating_sub(
                        used.saturating_add(min_scratch).saturating_add(min_session),
                    );
                    // Under tight SSD expert streaming (< 75% of routed experts
                    // fit resident), stealing RAM from the GPU expert slab for
                    // ANE increases SSD misses on both prefill and decode while
                    // Borealis already hides the dense GeGLU MLP behind SSD
                    // expert reads. Keep the full headroom for resident experts
                    // unless the user explicitly sets `LILY_ANE_PREFILL`.
                    avail.saturating_mul(4)
                        < store.total_expert_bytes().saturating_mul(3)
                });
            if skip_auto_ane {
                eprintln!(
                    "gemma4 ane: skipped under tight SSD expert streaming (<75% resident); set LILY_ANE_PREFILL to force"
                );
                None
            } else {
                Self::maybe_load_ane(
                    ctx,
                    &cfg,
                    &layers,
                    effective_limit,
                    checkpoints,
                    swa_ring_slots,
                    verify_max_rows,
                    stream_store.as_ref().map(|s| s.min_slab_bytes()),
                )
            }
        };

        let mut model = Self {
            cfg,
            kv_source,
            checkpoint_id,
            mapped: Some(mapped),
            mlx_buffers: Vec::new(),
            stop_ids,
            layers,
            embed,
            lm_head,
            ple,
            output_norm,
            rope_freqs,
            embed_scale,
            softcap,
            swa_ring_slots,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows,
            draft: loaded_draft,
            vision,
            drafts: max_drafts,
            draft_min_prob,
            memory_limit: effective_limit,
            acquire_reserve: None,
            context_cap,
            expert_cache: None,
            q8x,
            q8x_experts,
            xh_experts: !ctx.g16(),
            #[cfg(target_os = "linux")]
            ane,
        };
        if let Some(store) = stream_store {
            let resident =
                (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
            // On M4 Air (2026-12-09), 1024 rows cut SSD sweeps per 1.6K
            // prompt by 33-50% for ~180 MiB of extra scratch. Prefer that
            // width while the minimum slab still fits.
            let slab = SlabPlan {
                explicit_slots,
                limit: model.memory_limit,
                resident: resident.saturating_add(PASS_ARENAS as u64),
                full_rows: PREFILL_CHUNK,
                max_seq: options.session_context.map(|s| s.max_seq),
            };
            let slots = slab.slots(
                &store,
                &mut model,
                |m, rows| {
                    m.prefill_rows = rows;
                    let scratch =
                        plan::scratch_bytes(ctx, ctx.current_allocated(), || {
                            m.new_batch_scratch(ctx, 1)
                        });
                    m.prefill_rows = PREFILL_CHUNK;
                    scratch
                },
                |m, tokens| {
                    (m.session_peak(capacity_cap(tokens), checkpoints) as u64)
                        .saturating_add(
                            (tokens as u64)
                                .saturating_mul(partial_bytes_per_token(&m.cfg)),
                        )
                },
            )?;
            let target_ctx = options
                .session_context
                .map(|s| s.max_seq)
                .unwrap_or(model.context_cap)
                .min(model.context_cap)
                .max(4096.min(model.context_cap));
            let kv_reserved =
                model.session_peak(capacity_cap(target_ctx), checkpoints) as u64;
            let vision_reserved = match model.vision_tower() {
                Some(VisionTower::Loaded { bytes, .. }) => {
                    (bytes as u64).clamp(64 << 20, 256 << 20)
                }
                _ => 0,
            };
            let borrow_budget = BorrowBudget {
                total_budget_bytes: model
                    .memory_limit
                    .unwrap_or(ctx.recommended_working_set() as u64),
                fixed_resident_bytes: resident.saturating_add(PASS_ARENAS as u64),
                kv_reserved_bytes: kv_reserved,
                vision_reserved_bytes: vision_reserved,
                safety_margin_bytes: 0,
            };
            let cache = ExpertCacheBuilder::from_options(&gguf.path, options)
                .with_borrow_budget(borrow_budget)
                .build_fused(
                    ctx,
                    store,
                    model.memory_limit,
                    model.cfg.n_expert_used,
                    &slots,
                    "gemma4",
                )?;
            model.attach_expert_cache(cache)?;
        }
        if let Some(limit) = model.memory_limit {
            fit_with_ane_fallback(
                &mut model,
                "gemma4 ane",
                |m| Self::fit_memory_limit(m, ctx, limit, checkpoints, "gemma4"),
                |m, _| {
                    #[cfg(target_os = "linux")]
                    if ane_auto && m.ane.is_some() {
                        m.ane = None;
                        return true;
                    }
                    let _ = m;
                    false
                },
            )?;
        }
        Ok(model)
    }

    /// Loads a native oMLX / MLX safetensors Gemma 4 checkpoint directory with
    /// full [`LoadOptions`] (affine 2/3/4/5/6/8-bit, MXFP8, BF16/F16/F32, PLE,
    /// MoE `switch_glu`, dense, shared KV, optional `gemma4-assistant` draft,
    /// ANE for unquantized dense layers, and `--memory-limit-gb` fitting).
    ///
    /// Matches `src/gemma4/mlx.rs` and `src/gemma4/engine.rs`, rejecting
    /// `--mmproj` on native MLX directories.
    pub(crate) fn load_mlx_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            options.mmproj.is_none() || options.vision != VisionMode::Off,
            "--mmproj cannot be combined with --vision off"
        );
        ensure!(
            options.mmproj.is_none(),
            "--mmproj is not supported for native MLX Gemma 4 directories"
        );
        ensure!(
            options.lora.is_none(),
            "--lora is currently supported for GGUF Gemma 4 checkpoints (not native MLX Gemma 4 directories yet)"
        );
        ensure!(
            spec.arch_family == GEMMA4_ARCH,
            "Gemma4GraphExec expected arch_family {GEMMA4_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let hf = parse_hf_dir(dir)?;
        let mut cfg = hf.cfg;
        ensure!(
            spec.dims.num_layers == cfg.n_layer
                && spec.layer_schedule.len() == cfg.n_layer,
            "spec layer count ({} / schedule {}) does not match HF num_hidden_layers {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.n_layer
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
            "spec dims (hidden={}, vocab={}) do not match HF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden,
            cfg.vocab
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.n_head,
            "spec num_attention_heads {} does not match HF {}",
            spec.dims.num_attention_heads,
            cfg.n_head
        );

        let ckpt = Checkpoint::open(dir)?;
        ensure!(
            !ckpt.names().any(|n| n.contains(".experts.gate_up_proj")),
            "Gemma 4 MLX directory {} uses raw-HF experts.gate_up_proj layout, expected switch_glu",
            dir.display()
        );
        let (pfx, head_pfx) = detect_prefixes(&ckpt)?;
        let checkpoint_id = dir_checkpoint_id(ctx, dir)?;
        let loader = MlxLoader::new(ctx, ckpt);

        let h = cfg.hidden;
        let embed = loader.qweight(&format!("{pfx}embed_tokens"), cfg.vocab, h)?;
        let lm_head = if hf.tie_word_embeddings {
            None
        } else {
            let base = format!("{head_pfx}lm_head");
            let alt = format!("{pfx}lm_head");
            let chosen = if loader.has_weight(&base) { base } else { alt };
            Some(loader.qweight(&chosen, cfg.vocab, h)?)
        };
        let output_norm = loader.f32(&format!("{pfx}norm.weight"), h)?;
        let rope_freqs = Tensor::from_f32(ctx, &hf.rope_freqs, &[hf.rope_freqs.len()])?;
        loader.track_buffer(&rope_freqs);
        let ones_scale = Tensor::from_f32(ctx, &[1.0], &[1])?;
        loader.track_buffer(&ones_scale);

        let ple = if cfg.has_ple() {
            Some(PleGlobalW {
                tok_embd: loader.qweight(
                    &format!("{pfx}embed_tokens_per_layer"),
                    cfg.vocab,
                    cfg.n_layer * cfg.ple_dim,
                )?,
                model_proj: loader.qweight(
                    &format!("{pfx}per_layer_model_projection"),
                    cfg.n_layer * cfg.ple_dim,
                    h,
                )?,
                proj_norm: loader.f32(
                    &format!("{pfx}per_layer_projection_norm.weight"),
                    cfg.ple_dim,
                )?,
            })
        } else {
            None
        };

        let mut kv_source = Vec::with_capacity(cfg.n_layer);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let names = extract_layer_names(spec, il)?;
            let src_il = names.kv_source_override.unwrap_or(cfg.kv_source[il]);
            ensure!(
                src_il == cfg.kv_source[il],
                "layer {il}: spec kv_source_layer {src_il} != HF kv_source {}",
                cfg.kv_source[il]
            );
            kv_source.push(src_il);

            let lp = format!("{pfx}layers.{il}");
            let d = cfg.head_dim_of(il);
            let qw = cfg.q_width(il);
            let kw = cfg.kv_width(il);
            let attn = format!("{lp}.self_attn");

            let q = loader.qweight(&format!("{attn}.q_proj"), qw, h)?;
            let q_norm = loader.f32(&format!("{attn}.q_norm.weight"), d)?;
            let (k, v, k_norm) = if cfg.has_kv(il) {
                let k_w = loader.qweight(&format!("{attn}.k_proj"), kw, h)?;
                let v_base = format!("{attn}.v_proj");
                let v_w = if loader.has_weight(&v_base) {
                    Some(loader.qweight(&v_base, kw, h)?)
                } else if !cfg.swa[il] && hf.attention_k_eq_v {
                    None
                } else {
                    bail!(
                        "layer {il}: missing {v_base}.weight (attention_k_eq_v={}, swa={})",
                        hf.attention_k_eq_v,
                        cfg.swa[il]
                    );
                };
                let kn = loader.f32(&format!("{attn}.k_norm.weight"), d)?;
                let k_ff =
                    (!cfg.swa[il] && v_w.is_none()).then_some(hf.rope_freqs.as_slice());
                cfg.k_rot[il] = k_rot_of(d, k_ff);
                (Some(k_w), v_w, Some(kn))
            } else {
                cfg.k_rot[il] = cfg.k_rot[cfg.kv_source[il]];
                (None, None, None)
            };
            let o = loader.qweight(&format!("{attn}.o_proj"), h, qw)?;

            let ff = cfg.ff_of(il);
            let mlp = format!("{lp}.mlp");
            let gate = loader.qweight(&format!("{mlp}.gate_proj"), ff, h)?;
            let up = loader.qweight(&format!("{mlp}.up_proj"), ff, h)?;
            let down = loader.qweight(&format!("{mlp}.down_proj"), h, ff)?;

            let moe = if cfg.is_moe() {
                let router =
                    loader.qweight(&format!("{lp}.router.proj"), cfg.n_expert, h)?;
                let r_scale = loader.read_f32_vec(&format!("{lp}.router.scale"), h)?;
                let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                let rw_vec: Vec<f32> =
                    r_scale.iter().map(|&v| v * inv_sqrt_h).collect();
                let router_w = Tensor::from_f32(ctx, &rw_vec, &[h])?;
                loader.track_buffer(&router_w);
                let down_scale = loader
                    .f32(&format!("{lp}.router.per_expert_scale"), cfg.n_expert)?;
                let (gate_up_exps, down_exps) = loader.switch_glu_experts(
                    &format!("{lp}.experts.switch_glu"),
                    cfg.n_expert,
                    cfg.ff_expert,
                    h,
                )?;
                Some(MoeLayerW {
                    post_ffw_norm_1: loader
                        .f32(&format!("{lp}.post_feedforward_layernorm_1.weight"), h)?,
                    router,
                    router_w,
                    pre_ffw_norm_2: loader
                        .f32(&format!("{lp}.pre_feedforward_layernorm_2.weight"), h)?,
                    gate_up_exps,
                    down_exps,
                    slot_of: None,
                    n_slots: cfg.n_expert,
                    down_scale,
                    post_ffw_norm_2: loader
                        .f32(&format!("{lp}.post_feedforward_layernorm_2.weight"), h)?,
                })
            } else {
                None
            };

            let ple_layer = if cfg.has_ple() {
                Some(PleLayerW {
                    inp_gate: loader.qweight(
                        &format!("{lp}.per_layer_input_gate"),
                        cfg.ple_dim,
                        h,
                    )?,
                    proj: loader.qweight(
                        &format!("{lp}.per_layer_projection"),
                        h,
                        cfg.ple_dim,
                    )?,
                    post_norm: loader
                        .f32(&format!("{lp}.post_per_layer_input_norm.weight"), h)?,
                })
            } else {
                None
            };

            let out_scale_name = format!("{lp}.layer_scalar");
            let out_scale = if loader.ckpt.meta(&out_scale_name).is_some() {
                loader.f32_scalar(&out_scale_name)?
            } else {
                ones_scale.clone()
            };

            let rope_base =
                names.rope_base_override.unwrap_or_else(|| cfg.rope_base_of(il));
            layers.push(LayerW {
                attn_norm: loader.f32(&format!("{lp}.input_layernorm.weight"), h)?,
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                post_attn_norm: loader
                    .f32(&format!("{lp}.post_attention_layernorm.weight"), h)?,
                ffn_norm: loader
                    .f32(&format!("{lp}.pre_feedforward_layernorm.weight"), h)?,
                gate,
                up,
                down,
                moe,
                post_ffw_norm: loader
                    .f32(&format!("{lp}.post_feedforward_layernorm.weight"), h)?,
                ple: ple_layer,
                out_scale,
                rope_base,
            });
        }

        loader.finish()?;
        let stop_ids = tokenizer::stop_ids_from_dir(dir, &hf.eos_ids);
        let swa_ring_slots = ring_slots(&cfg);
        let embed_scale =
            spec.embeddings.embed_scale.unwrap_or((cfg.hidden as f32).sqrt());
        let softcap = spec.embeddings.logit_softcap.unwrap_or(cfg.softcap);
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let mlx_buffers = loader.into_buffers();
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let effective_limit = options.memory_limit.map(|limit| {
            #[cfg(target_os = "linux")]
            let limit = crate::engine::memory::cap_limit_to_working_set(
                limit,
                ctx.recommended_working_set() as u64,
            );
            limit
        });

        let (loaded_draft, max_drafts, verify_max_rows, draft_min_prob) =
            Self::load_optional_draft(
                ctx,
                dir,
                &cfg,
                &kv_source,
                options,
                effective_limit,
                false,
            )?;

        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        let ane = {
            // `dequant_qweight_f32` only supports unquantized/GGUF weights;
            // enable ANE on MLX directories only when all dense projections
            // are unquantized BF16/F32.
            let dense_unquant = layers.iter().all(|l| {
                l.q.mlx.is_none()
                    && l.k.as_ref().is_none_or(|k| k.mlx.is_none())
                    && l.v.as_ref().is_none_or(|v| v.mlx.is_none())
                    && l.o.mlx.is_none()
                    && l.gate.mlx.is_none()
                    && l.up.mlx.is_none()
                    && l.down.mlx.is_none()
            });
            if dense_unquant {
                Self::maybe_load_ane(
                    ctx,
                    &cfg,
                    &layers,
                    effective_limit,
                    checkpoints,
                    swa_ring_slots,
                    verify_max_rows,
                    None,
                )
            } else {
                None
            }
        };

        let mut model = Self {
            cfg,
            kv_source,
            checkpoint_id,
            mapped: None,
            mlx_buffers,
            stop_ids,
            layers,
            embed,
            lm_head,
            ple,
            output_norm,
            rope_freqs: Some(rope_freqs),
            embed_scale,
            softcap,
            swa_ring_slots,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows,
            draft: loaded_draft,
            vision: MultimodalTower::None,
            drafts: max_drafts,
            draft_min_prob,
            memory_limit: effective_limit,
            acquire_reserve: None,
            context_cap,
            expert_cache: None,
            q8x: false,
            q8x_experts: false,
            xh_experts: !ctx.g16(),
            #[cfg(target_os = "linux")]
            ane,
        };
        if let Some(limit) = model.memory_limit {
            fit_with_ane_fallback(
                &mut model,
                "gemma4 ane",
                |m| Self::fit_memory_limit(m, ctx, limit, checkpoints, "gemma4 mlx"),
                |m, _| {
                    #[cfg(target_os = "linux")]
                    if ane_auto && m.ane.is_some() {
                        m.ane = None;
                        return true;
                    }
                    let _ = m;
                    false
                },
            )?;
        }
        Ok(model)
    }

    fn load_mmproj_if_enabled(
        ctx: &MetalContext,
        path: &Path,
        hidden: usize,
        options: &LoadOptions,
    ) -> Result<(MultimodalTower, Option<std::path::PathBuf>)> {
        if options.vision == VisionMode::Off {
            return Ok((MultimodalTower::None, None));
        }
        let mp = match options.mmproj.as_deref() {
            Some(p) => Some(p.to_path_buf()),
            None => find_mmproj_beside(path, hidden)?,
        };
        let Some(mp_path) = mp else {
            return Ok((MultimodalTower::None, None));
        };
        let mm = MmProj::load(ctx, &mp_path, hidden)
            .with_context(|| format!("loading mmproj {}", mp_path.display()))?;
        mm.prewarm(ctx)?;
        Ok((MultimodalTower::Gemma4 { mmproj: Box::new(mm) }, Some(mp_path)))
    }

    fn load_optional_draft(
        ctx: &MetalContext,
        path: &Path,
        cfg: &Config,
        kv_source: &[usize],
        options: &LoadOptions,
        effective_limit: Option<u64>,
        streaming: bool,
    ) -> Result<(Option<Gemma4GraphDraft>, usize, usize, f32)> {
        let draft_path = if let Some(dp) = options.dflash2.as_deref() {
            Some(dp.to_path_buf())
        } else if options.mtp_drafts > 0 {
            draft::find_beside(path, cfg.hidden)?
        } else {
            None
        };
        let Some(dp) = draft_path else {
            if options.mtp_drafts > 0 {
                eprintln!(
                    "draft model: none beside {} (a gemma4-assistant GGUF); no speculative decoding",
                    path.display()
                );
            }
            return Ok((None, 0, MAX_ROWS, 0.0));
        };
        let wide_ok = !streaming
            && crate::engine::calibration::wide_verify_ok(
                effective_limit,
                ctx.recommended_working_set() as u64,
            );
        let (draft_cap, verify_rows) = draft_caps(wide_ok);
        let cap_drafts = if options.mtp_drafts > 0 {
            options.mtp_drafts.min(draft_cap)
        } else {
            draft_cap
        };
        let verify_max_drafts = verify_rows - 1;
        let d = Gemma4GraphDraft::load_with_capacity(
            ctx,
            &dp,
            cfg,
            kv_source,
            cap_drafts,
            verify_max_drafts,
        )?;
        eprintln!("draft model: {} ({:.2} GB)", dp.display(), d.bytes() as f64 / 1e9);
        Ok((Some(d), cap_drafts, verify_rows, DRAFT_MIN_PROB))
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn maybe_load_ane(
        ctx: &MetalContext,
        cfg: &Config,
        layers: &[LayerW],
        memory_limit: Option<u64>,
        checkpoints: usize,
        swa_ring_slots: usize,
        verify_max_rows: usize,
        stream_min_slab: Option<u64>,
    ) -> Option<Gemma4AnePrefill> {
        let max_ane_bytes = memory_limit.map(|limit| {
            let used = ctx.current_allocated() as u64;
            let min_session = session_peak_with_ring(
                cfg,
                (4096 + verify_max_rows).min(MAX_SEQ),
                checkpoints,
                swa_ring_slots,
            )
            .saturating_add(4096u64.saturating_mul(partial_bytes_per_token(cfg)));
            let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
            let min_slab = stream_min_slab.unwrap_or(0);
            let spare = limit.saturating_sub(
                used.saturating_add(min_scratch)
                    .saturating_add(min_session)
                    .saturating_add(min_slab),
            );
            if stream_min_slab.is_some() {
                // Streaming experts with explicit ANE or high residency:
                // cap ANE at 1/3 of spare headroom (up to 1.5 GiB).
                (spare / 3).min(1536 << 20)
            } else {
                (spare / 2).min(2560 << 20)
            }
        });
        let layer_refs: Vec<Gemma4AneLayerWeights<'_>> = layers
            .iter()
            .map(|l| Gemma4AneLayerWeights {
                q: &l.q,
                k: l.k.as_ref(),
                v: l.v.as_ref(),
                o: &l.o,
                gate: &l.gate,
                up: &l.up,
                down: &l.down,
            })
            .collect();
        match Gemma4AnePrefill::maybe_load_from(ctx, cfg, &layer_refs, max_ane_bytes) {
            Ok(a) => a,
            Err(e) => {
                eprintln!(
                    "gemma4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                );
                None
            }
        }
    }

    fn fit_memory_limit(
        model: &mut Self,
        ctx: &MetalContext,
        limit: u64,
        checkpoints: usize,
        label: &str,
    ) -> Result<(usize, u64, usize)> {
        let before = ctx.current_allocated();
        let resident = (before + PASS_ARENAS + model.ane_non_vulkan_bytes()) as u64;
        let shortest = PREFILL_CHUNK / 4;
        let fit = PROMPT_RUN_POLICY
            .select([PREFILL_CHUNK, PREFILL_CHUNK / 2, shortest], |rows| {
                model.prefill_rows = rows;
                let scratch = plan::scratch_bytes(ctx, before, || {
                    model.new_batch_scratch(ctx, 1)
                })?;
                let allocated = resident + scratch;
                match model.fit_context(limit, allocated, checkpoints) {
                    Ok(context) => Ok(Some((allocated, context))),
                    Err(e) if rows == shortest => Err(e),
                    Err(_) => Ok(None),
                }
            })?
            .context("no Gemma prompt width fits")?;
        // Restore the selected width's session reserve after probing narrower runs.
        model.prefill_rows = fit.rows;
        let context = model.fit_context(limit, fit.allocated, checkpoints)?;
        let ane = model.ane_non_vulkan_bytes();
        let ane_note = if ane > 0 {
            format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
        } else {
            String::new()
        };
        eprintln!(
            "{label}: --memory-limit-gb {:.1} ({:.1} GB) leaves {:.2} GB after {:.1} GB of weights and \
             scratch{ane_note}: contexts of up to {context} tokens (one session of at most {:.2} GB with \
             {checkpoints} snapshots), prompt runs of {} rows; --max-seq is capped there",
            limit as f64 / (1u64 << 30) as f64,
            limit as f64 / 1e9,
            limit.saturating_sub(fit.allocated) as f64 / 1e9,
            fit.allocated as f64 / 1e9,
            model.session_peak(capacity_cap(context), checkpoints) as f64 / 1e9,
            fit.rows,
        );
        Ok((fit.rows, fit.allocated, context))
    }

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

    /// Live SSD expert cache statistics when streaming routed experts.
    pub(crate) fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_ref().map(|cache| cache.link().stats())
    }

    /// Total GPU slab slots held by the SSD expert cache when active.
    pub(crate) fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache.as_ref().map(ExpertCache::n_slots)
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
            let (_new_cap, new_bytes) =
                crate::experts::expert_cache::planned_kv_growth_bytes(
                    state.core.capacity(),
                    state.core.max_seq(),
                    state.core.fixed_bytes(),
                    state.core.bytes_per_token(),
                    tokens,
                );
            let prev_bytes = state.accounted_kv_bytes;
            cache.set_state_kv_bytes(state.borrow_state_id, new_bytes)?;
            if let Err(err) = state.core.ensure_capacity(ctx, tokens) {
                let _ = cache.set_state_kv_bytes(state.borrow_state_id, prev_bytes);
                return Err(err);
            }
            state.accounted_kv_bytes = state.core.bytes() as u64;
            return Ok(());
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

    /// Active `--memory-limit-gb` cap in bytes, if configured.
    #[allow(dead_code)]
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    /// Peak reserve kept free for one session under a fitted memory limit.
    #[allow(dead_code)]
    pub(crate) fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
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
        let max_capacity = (self.context_cap + self.verify_max_rows).min(MAX_SEQ);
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

    /// Resident bytes held outside Vulkan's `current_allocated()` (`mmproj` is
    /// Vulkan-mapped via `Mapped::map`, so it is already counted in
    /// `ctx.current_allocated()` and [`Self::weight_buffer_handles`]).
    #[allow(dead_code)]
    pub(crate) fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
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

    /// Owned `Rc` handles to every mapped/MLX GPU weight buffer and any loaded
    /// `mmproj` buffers (for `MemoryPolicy::weight_buffers`).
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        let mut out = match &self.mapped {
            Some(m) => m.buffers(),
            None => self.mlx_buffers.clone(),
        };
        out.extend(self.vision.weight_buffers());
        out
    }

    /// Global-layer F16 K+V bytes per token (sliding-window rings are fixed size),
    /// matching [`LayerStatePlan::bytes_per_token`] for [`Self::state_plans`].
    pub(crate) fn bytes_per_token(&self) -> usize {
        (0..self.cfg.n_kv_layers())
            .filter(|&il| !self.cfg.swa[il])
            .map(|il| 2 * (self.cfg.k_cache_width(il) + self.cfg.kv_width(il)))
            .sum()
    }

    /// Sliding-window ring bytes for one session (cache-budget floor),
    /// matching the `RowMajorRingKv` allocations from [`Self::state_plans`].
    pub(crate) fn cache_budget_floor(&self) -> usize {
        let slots = self.swa_ring_slots;
        (0..self.cfg.n_kv_layers())
            .filter(|&il| self.cfg.swa[il])
            .map(|il| 4 * slots * self.cfg.kv_width(il))
            .sum()
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// snapshots.
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        session_bytes_with_ring(&self.cfg, capacity, checkpoints, self.swa_ring_slots)
            as usize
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
        let cap_limit = (self.context_cap + self.verify_max_rows).min(MAX_SEQ);
        let capacity =
            (max_seq + MAX_ROWS).min(MAX_SEQ).saturating_mul(2).max(64).min(cap_limit);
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
            let mut run_buf =
                [ExecRun { state: &*blocks[0].row.state, offset: 0, len: 0 };
                    scheduling::DEFAULT_MAX_BATCH];
            for (i, b) in blocks.iter().enumerate() {
                let len = 1 + b.drafts.len();
                run_buf[i] = ExecRun { state: &*b.row.state, offset, len };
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

    /// Maximum neural drafts per speculative step (`0` when no draft is loaded).
    pub(crate) fn max_drafts(&self) -> usize {
        if self.draft.is_some() { self.drafts } else { 0 }
    }

    /// Maximum verbatim `ContextCopy` drafts accepted in one `verify` pass.
    pub(crate) fn max_copy_drafts(&self) -> usize {
        if self.draft.is_some() { self.verify_max_rows.saturating_sub(1) } else { 0 }
    }

    /// Whether a greedy neural chain can be trimmed mid-step (matches `Gemma4Model`).
    pub(crate) fn can_trim_drafts(&self, _drafts: usize) -> bool {
        false
    }

    /// Whether [`Self::set_copy_draft_dists`] supports exact sampled `ContextCopy`.
    pub(crate) fn supports_sampled_copy(&self) -> bool {
        self.draft.is_some()
    }

    /// Writes point-mass (`q(d) = 1.0`) distributions for external `ContextCopy`
    /// drafts prior to [`Self::verify`].
    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Gemma4GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        let draft = self.draft.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without a draft model")
        })?;
        let limit = self.verify_max_rows.min(scratch.verify_rows()).saturating_sub(1);
        ensure!(
            drafts.len() <= limit,
            "{} copy drafts exceed verify window {limit}",
            drafts.len()
        );
        draft.write_point_mass_dists(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn propose(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        core: &UnifiedScratch,
        scratch: &Gemma4GraphScratch,
        token: u32,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        state.last_drafts.clear();
        let Some(draft) = &self.draft else { return Ok(Vec::new()) };
        check_tokens(&[token], self.cfg.vocab)?;
        let n = drafts_fit(state.core.pos(), state.core.max_seq(), n.min(self.drafts));
        if n == 0 {
            return Ok(Vec::new());
        }
        draft.stage_token(token)?;
        let pass = self.begin(ctx)?;
        pass.set_short();
        let h_last = state.core.aux_tensor(self.cfg.n_layer)?;
        draft.encode_with_params(
            ctx, &pass, self, state, core, scratch, h_last, n, params, step0,
        )?;
        pass.commit_wait()?;
        let min_prob = (!samples(params)).then_some(self.draft_min_prob);
        let out = draft.read_kept(n, min_prob)?;
        state.last_drafts.extend_from_slice(&out);
        Ok(out)
    }

    /// Generates the initial speculative proposals following `first`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        batch_scratch.scratch.copy_drafts.clear();
        self.propose(
            ctx,
            state,
            &batch_scratch.core,
            &batch_scratch.scratch,
            first,
            drafts,
            params,
            step0,
        )
    }

    /// Verifies `pending` followed by `drafts` in a single exact-GEMV target pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let copy_drafts = std::mem::take(&mut batch_scratch.scratch.copy_drafts);
        let rows = 1 + drafts.len();
        let max_rows = self.verify_max_rows.min(batch_scratch.scratch.verify_rows());
        ensure!(rows <= max_rows, "verify of {rows} rows exceeds {max_rows}");
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        let pos0 = state.core.pos();
        self.ensure_state_capacity(ctx, state, pos0 + rows)?;
        check_tokens(&[pending], self.cfg.vocab)?;
        check_tokens(drafts, self.cfg.vocab)?;
        let mut tok_buf = [0u32; WIDE_VERIFY_ROWS];
        tok_buf[0] = pending;
        tok_buf[1..rows].copy_from_slice(drafts);
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(core, &tok_buf[..rows])?;
        let copy_matches = !drafts.is_empty() && drafts == copy_drafts.as_slice();
        let neural_matches = !drafts.is_empty()
            && drafts.len() <= state.last_drafts.len()
            && drafts == &state.last_drafts[..drafts.len()];
        let use_spec =
            samples(params) && self.draft.is_some() && (copy_matches || neural_matches);
        self.run_rows(ctx, state, core, sc, rows, Logits::All, None, |pass| {
            VerifySampling {
                logits: &core.batch_logits,
                tokens: &core.batch_tokens,
                draws: &core.batch_draws,
                sampler: &core.sampler,
                params,
                step0,
                rows,
                use_spec,
                barriers: VerifyBarriers::AfterEachRow,
            }
            .encode(ctx, pass, |r| {
                self.draft.as_ref().expect("draft checked above").draft_dist(r)
            })
        })?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &core.batch_draws, rows)?;
        state.spec = Some((pos0, rows, draws.clone(), next_drafts, *params, step0));
        state.core.advance(rows);
        Ok((draws, done))
    }

    /// Commits the accepted prefix of a pending verification and optionally
    /// proposes the next draft chain.
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let (pos0, rows, draws, next_drafts, params, step0) = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        // Roll back before `keep_verified` so `set_verified_end(pos0 + rows)`
        // is not overwritten by `rollback`'s `verified_end = pos0 + kept`.
        state.core.rollback(pos0 + kept)?;
        state.keep_verified(&mut batch_scratch.scratch, pos0, 0, rows, kept)?;
        if params.uses_penalties() {
            batch_scratch.core.sampler.uncount_rejected(&draws, kept);
        }
        if !propose {
            return Ok(Vec::new());
        }
        self.propose(
            ctx,
            state,
            &batch_scratch.core,
            &batch_scratch.scratch,
            draws[accepted],
            next_drafts,
            &params,
            step0 + kept,
        )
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
    /// prefill pass pipelining with 2 passes in flight). Returns the last
    /// row's logits when `logits` is true.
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
        let n_chunks = tokens.len().div_ceil(self.prefill_rows);
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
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
            let mut stack =
                [ExecRun { state: first.state, offset: first.offset, len: first.len };
                    scheduling::DEFAULT_MAX_BATCH];
            let mut count = 1usize;
            let mut overflow: Option<Vec<ExecRun<'_>>> = None;
            for r in iter {
                let er = ExecRun { state: r.state, offset: r.offset, len: r.len };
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
            let mut stack = [ExecRun { state: s0, offset: o0, len: l0 };
                scheduling::DEFAULT_MAX_BATCH];
            for (i, &(state, offset, len)) in runs.iter().enumerate().skip(1) {
                stack[i] = ExecRun { state, offset, len };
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
            .map(|(state, offset, len)| ExecRun { state, offset, len })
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
        let mut stack = [ExecRun { state: &*states[0], offset: 0, len: 1 };
            scheduling::DEFAULT_MAX_BATCH];
        for (i, st) in states.iter().enumerate().skip(1) {
            stack[i] = ExecRun { state: st, offset: i, len: 1 };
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
            let pos = run.state.core.pos() + within;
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
                                r.state.core.pos(),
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
            // first and signal `routed` immediately so the host SSD read threads
            // fetch missed experts in parallel while the GPU executes the dense
            // GeGLU MLP (`gate`, `up`, `geglu`, `down`).
            let cached_seq = if let Some(cache) = &self.expert_cache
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
                let link = cache.link();
                let seq = link.enqueue(il, &ms.sel, m * cfg.n_expert_used);
                pass.on_abandon(link.canceller(seq));
                pass.signal_event(&link.routed, seq)?;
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
                Some((link, seq))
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
            if let Some((link, seq)) = cached_seq {
                pass.wait_event(&link.ready, seq)?;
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

    /// Runs a prompt prefill chunk (`m > sc.verify_rows && m >= ane.min_rows`)
    /// with Linux H16/H17 ANE offloading of dense GeGLU MLPs and attention
    /// Q/K/O projections.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_rows_ext_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        ane: &Gemma4AnePrefill,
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
        let cfg = &self.cfg;
        let n = cfg.n_layer;
        let pos0 = st.core.pos();
        ensure!((1..=sc.rows).contains(&m), "step of {m} rows exceeds {}", sc.rows);
        ensure!(logits != Logits::All || m <= sc.verify_rows, "logits of {m} rows");
        ensure!(
            pos0 + m <= st.core.capacity(),
            "state capacity {} for position {}",
            st.core.capacity(),
            pos0 + m
        );

        let gated = self.expert_cache.is_some();
        let begin_pass = |c: &'a MetalContext| -> Result<ComputePass<'a>> {
            let p = self.begin(c)?;
            if gated {
                p.gate_host_waits();
            }
            Ok(p)
        };
        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_pass(ctx)?;

        g4::embed(
            ctx,
            &pass,
            &self.embed,
            &core.batch_tokens,
            &sc.x,
            m,
            self.embed_scale,
        )?;
        if let Some((soft_f32, dst_rows, n_soft)) = soft
            && n_soft > 0
        {
            pass.memory_barrier()?;
            g4::scatter_soft(
                ctx, &pass, soft_f32, dst_rows, &sc.x, cfg.hidden, n_soft,
            )?;
        }
        pass.memory_barrier()?;
        if let (Some(ple_w), Some(ple_sc)) = (&self.ple, &sc.ple) {
            let pt = ple_tokens.unwrap_or(&core.batch_tokens);
            let tok_scale = (cfg.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            g4::embed(ctx, &pass, &ple_w.tok_embd, pt, &ple_sc.tok, m, tok_scale)?;
            self.proj(ctx, &pass, sc, &[(&ple_w.model_proj, &ple_sc.proj)], &sc.x, m)?;
            pass.memory_barrier()?;
            g4::ple_combine(
                ctx,
                &pass,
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
        g4::rmsnorm_q8x(
            ctx,
            &pass,
            &sc.x,
            &self.layers[0].attn_norm,
            &sc.h,
            m,
            cfg.hidden,
            cfg.rms_eps,
            None,
        )?;
        pass.memory_barrier()?;

        for il in 0..n {
            pass = self.encode_layer_ane(
                ctx,
                ane,
                pass,
                &mut ring,
                &begin_pass,
                st,
                sc,
                il,
                m,
                non_causal_k_max,
            )?;
            if il + 1 < n {
                ring.push(pass.commit()?)?;
                pass = begin_pass(ctx)?;
            } else {
                let h_last = st.core.aux_tensor(cfg.n_layer)?;
                g4::copy(
                    ctx,
                    &pass,
                    &sc.h_row(m - 1, cfg.hidden)?,
                    h_last,
                    cfg.hidden,
                )?;
                self.encode_head(ctx, &pass, core, sc, m, logits, out_logits)?;
                tail(&pass)?;
                ring.push(pass.commit()?)?;
                return ring.wait_all();
            }
        }
        ring.wait_all()
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_layer_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        ane: &Gemma4AnePrefill,
        mut pass: ComputePass<'a>,
        ring: &mut crate::ane_ffn::PendingRing<'a>,
        begin_pass: &impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        st: &Gemma4GraphState,
        sc: &Gemma4GraphScratch,
        il: usize,
        m: usize,
        non_causal_k_max: usize,
    ) -> Result<ComputePass<'a>> {
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let kv_il = self.kv_source[il];
        let (k_cache, v_cache) = st.core.row_major_kv(kv_il)?;
        let swa = cfg.swa[kv_il];
        let slots = if swa { self.swa_ring_slots } else { st.core.capacity() };
        let k_norm = self.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let pos0 = st.core.pos();
        let kw = cfg.kv_width(il);
        let (qw, d) = (cfg.q_width(il), cfg.head_dim_of(il));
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
        let freqs = (!swa).then_some(self.rope_freqs.as_ref()).flatten();
        let layer_k_max = if swa { non_causal_k_max } else { 0 };
        let turn = ATTN_ROWS;

        // 1. Attention Q/K/V projections (ANE + concurrent GPU V or K overlap).
        if cfg.has_kv(il) {
            let k_w =
                l.k.as_ref()
                    .with_context(|| format!("KV layer {il} missing attn_k"))?;
            if ane.has_qk(il) {
                let fused_k = ane.qk_is_fused_k(il) && l.v.is_some();
                if fused_k {
                    let v_w = l.v.as_ref().expect("fused_k implies v");
                    pass = ane.run_qk(
                        ctx,
                        pass,
                        ring,
                        begin_pass,
                        il,
                        &sc.h,
                        &sc.q,
                        Some(&sc.kv),
                        qw,
                        kw,
                        m,
                        |p, sub, _| {
                            if sub == 0 {
                                self.proj(ctx, p, sc, &[(v_w, &sc.vraw)], &sc.h, m)?;
                            }
                            Ok(())
                        },
                    )?;
                } else {
                    pass = ane.run_qk(
                        ctx,
                        pass,
                        ring,
                        begin_pass,
                        il,
                        &sc.h,
                        &sc.q,
                        None,
                        qw,
                        kw,
                        m,
                        |p, sub, _| {
                            if sub == 0 {
                                match &l.v {
                                    Some(v_w) => self.proj(
                                        ctx,
                                        p,
                                        sc,
                                        &[(k_w, &sc.kv), (v_w, &sc.vraw)],
                                        &sc.h,
                                        m,
                                    )?,
                                    None => self.proj(
                                        ctx,
                                        p,
                                        sc,
                                        &[(k_w, &sc.kv)],
                                        &sc.h,
                                        m,
                                    )?,
                                }
                            }
                            Ok(())
                        },
                    )?;
                }
            } else {
                match &l.v {
                    Some(v) => self.proj(
                        ctx,
                        &pass,
                        sc,
                        &[(&l.q, &sc.q), (k_w, &sc.kv), (v, &sc.vraw)],
                        &sc.h,
                        m,
                    )?,
                    None => self.proj(
                        ctx,
                        &pass,
                        sc,
                        &[(&l.q, &sc.q), (k_w, &sc.kv)],
                        &sc.h,
                        m,
                    )?,
                }
                pass.memory_barrier()?;
            }

            if layer_k_max > 0 {
                let q_all = sc.q.view(0, &[m * qw])?;
                let qo_all = sc.qo.view(0, &[m * qw])?;
                let k_all = sc.kv.view(0, &[m * kw])?;
                let v_all = if l.v.is_some() {
                    sc.vraw.view(0, &[m * kw])?
                } else {
                    k_all.clone()
                };
                g4::qkv(
                    ctx,
                    &pass,
                    &a,
                    &q_all,
                    &k_all,
                    &v_all,
                    kw,
                    0,
                    &l.q_norm,
                    k_norm,
                    freqs,
                    &qo_all,
                    pos0,
                    m,
                    l.rope_base,
                    eps,
                )?;
                pass.memory_barrier()?;
                for off in (0..m).step_by(turn) {
                    let n = turn.min(m - off);
                    let qo = sc.qo.view(off * qw, &[n * qw])?;
                    let heads = sc.heads.view(off * qw, &[n * qw])?;
                    ensure!(
                        n > sc.verify_rows
                            || g4::attn_chunks_kmax(&a, pos0 + off, n, layer_k_max)
                                <= sc.chunks,
                        "attention past the scratch's {} chunks",
                        sc.chunks
                    );
                    g4::attention_q8x_kmax(
                        ctx,
                        &pass,
                        &a,
                        &qo,
                        &sc.partial,
                        &heads,
                        pos0 + off,
                        n,
                        sc.verify_rows,
                        None,
                        layer_k_max,
                    )?;
                    pass.memory_barrier()?;
                }
            } else {
                for off in (0..m).step_by(turn) {
                    let n = turn.min(m - off);
                    let rows = |t: &Tensor, w: usize| t.view(off * w, &[n * w]);
                    let (q, qo, heads) =
                        (rows(&sc.q, qw)?, rows(&sc.qo, qw)?, rows(&sc.heads, qw)?);
                    let k_raw = rows(&sc.kv, kw)?;
                    let v_raw =
                        if l.v.is_some() { rows(&sc.vraw, kw)? } else { k_raw.clone() };
                    g4::qkv(
                        ctx,
                        &pass,
                        &a,
                        &q,
                        &k_raw,
                        &v_raw,
                        kw,
                        0,
                        &l.q_norm,
                        k_norm,
                        freqs,
                        &qo,
                        pos0 + off,
                        n,
                        l.rope_base,
                        eps,
                    )?;
                    pass.memory_barrier()?;
                    ensure!(
                        n > sc.verify_rows
                            || g4::attn_chunks_kmax(&a, pos0 + off, n, 0) <= sc.chunks,
                        "attention past the scratch's {} chunks",
                        sc.chunks
                    );
                    g4::attention_q8x_kmax(
                        ctx,
                        &pass,
                        &a,
                        &qo,
                        &sc.partial,
                        &heads,
                        pos0 + off,
                        n,
                        sc.verify_rows,
                        None,
                        0,
                    )?;
                    pass.memory_barrier()?;
                }
            }
        } else {
            if ane.has_qk(il) {
                pass = ane.run_qk(
                    ctx,
                    pass,
                    ring,
                    begin_pass,
                    il,
                    &sc.h,
                    &sc.q,
                    None,
                    qw,
                    kw,
                    m,
                    |_, _, _| Ok(()),
                )?;
            } else {
                self.proj(ctx, &pass, sc, &[(&l.q, &sc.q)], &sc.h, m)?;
                pass.memory_barrier()?;
            }
            let q_all = sc.q.view(0, &[m * qw])?;
            let qo_all = sc.qo.view(0, &[m * qw])?;
            g4::qkv_queries_batch(
                ctx,
                &pass,
                &a,
                &q_all,
                &l.q_norm,
                freqs,
                &qo_all,
                pos0,
                m,
                l.rope_base,
                eps,
            )?;
            pass.memory_barrier()?;
            for off in (0..m).step_by(turn) {
                let n = turn.min(m - off);
                let qo = sc.qo.view(off * qw, &[n * qw])?;
                let heads = sc.heads.view(off * qw, &[n * qw])?;
                ensure!(
                    n > sc.verify_rows
                        || g4::attn_chunks_kmax(&a, pos0 + off, n, layer_k_max)
                            <= sc.chunks,
                    "attention past the scratch's {} chunks",
                    sc.chunks
                );
                g4::attention_q8x_kmax(
                    ctx,
                    &pass,
                    &a,
                    &qo,
                    &sc.partial,
                    &heads,
                    pos0 + off,
                    n,
                    sc.verify_rows,
                    None,
                    layer_k_max,
                )?;
                pass.memory_barrier()?;
            }
        }

        // 2. Attention output projection (ANE / GPU row split).
        if ane.has_o(il) {
            pass = ane.run_o(
                ctx,
                pass,
                ring,
                begin_pass,
                il,
                &sc.heads,
                &sc.attn,
                m,
                |p, start, srows| {
                    let x_sub = sc.heads.view(start * qw, &[srows * qw])?;
                    let y_sub = sc.attn.view(start * h, &[srows * h])?;
                    self.proj(ctx, p, sc, &[(&l.o, &y_sub)], &x_sub, srows)
                },
            )?;
        } else {
            self.proj(ctx, &pass, sc, &[(&l.o, &sc.attn)], &sc.heads, m)?;
            pass.memory_barrier()?;
        }

        // 3. FFN sublayer: MoE (overlapped ANE dense GeGLU + GPU routed MoE) or dense.
        let next = self.layers.get(il + 1).map_or(&self.output_norm, |n| &n.attn_norm);
        if let (Some(mw), Some(ms)) = (&l.moe, &sc.moe) {
            let is_mlx_moe =
                mw.gate_up_exps.mlx.is_some() || mw.down_exps.mlx.is_some();
            g4::post_attn_q8x(
                ctx,
                &pass,
                &sc.attn,
                &l.post_attn_norm,
                &sc.x,
                &sc.r,
                [&l.ffn_norm, &mw.pre_ffw_norm_2, &mw.router_w],
                [&sc.n1, &sc.n2, &sc.t],
                m,
                h,
                eps,
                [None, None],
                None,
            )?;
            pass.memory_barrier()?;

            if ane.has_dense_ffn(il) {
                let (p_moe, ffn_state) =
                    ane.kick_dense_ffn(ctx, pass, ring, begin_pass, il, &sc.n1, m)?;
                pass = p_moe;

                self.proj(ctx, &pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::router(
                    ctx,
                    &pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                pass.memory_barrier()?;
                if let Some(cache) = &self.expert_cache
                    && mw.slot_of.is_some()
                {
                    let link = cache.link();
                    let seq = link.enqueue(il, &ms.sel, m * cfg.n_expert_used);
                    pass.on_abandon(link.canceller(seq));
                    pass.signal_event(&link.routed, seq)?;
                    pass.wait_event(&link.ready, seq)?;
                }
                if is_mlx_moe {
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
                            &pass,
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
                            &pass,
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
                    let slot_arg = mw.slot_of.as_ref().map(|t| (t, mw.n_slots));
                    g4::moe_grouped_slotted(
                        ctx,
                        &pass,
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
                }
                let (first_cm, total_m) =
                    ane.unpack_dense_ffn(ctx, &pass, il, &sc.m1, ffn_state)?;
                // Commit the pass carrying `signal_event(routed)` /
                // `wait_event(ready)` before `run_dense_ffn_tail` starts
                // new sub-chunk passes (`on_abandon` disarms on commit).
                if first_cm < total_m {
                    ring.push(pass.commit()?)?;
                    pass = begin_pass(ctx)?;
                    pass = ane.run_dense_ffn_tail(
                        ctx, pass, ring, begin_pass, il, &sc.n1, &sc.m1, first_cm,
                        total_m,
                    )?;
                }
            } else {
                // Fallback for layers whose dense_ffn stayed on GPU.
                self.proj(ctx, &pass, sc, &[(&mw.router, &ms.rlogits)], &sc.t, m)?;
                pass.memory_barrier()?;
                g4::router(
                    ctx,
                    &pass,
                    &ms.rlogits,
                    &mw.down_scale,
                    &ms.sel,
                    &ms.rw,
                    m,
                    cfg.n_expert,
                    cfg.n_expert_used,
                )?;
                let cached_seq = if let Some(cache) = &self.expert_cache
                    && mw.slot_of.is_some()
                {
                    let link = cache.link();
                    let seq = link.enqueue(il, &ms.sel, m * cfg.n_expert_used);
                    pass.on_abandon(link.canceller(seq));
                    pass.signal_event(&link.routed, seq)?;
                    Some((link, seq))
                } else {
                    pass.memory_barrier()?;
                    None
                };
                self.proj(
                    ctx,
                    &pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                )?;
                pass.memory_barrier()?;
                g4::geglu(ctx, &pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                if let Some((link, seq)) = cached_seq {
                    pass.wait_event(&link.ready, seq)?;
                }
                if is_mlx_moe {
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
                            &pass,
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
                            &pass,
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
                    let slot_arg = mw.slot_of.as_ref().map(|t| (t, mw.n_slots));
                    g4::moe_grouped_slotted(
                        ctx,
                        &pass,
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
                }
                pass.memory_barrier()?;
            }

            g4::ffn_out_q8x(
                ctx,
                &pass,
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
                None,
            )?;
            pass.memory_barrier()?;
            Ok(pass)
        } else {
            g4::post_attn_dense(
                ctx,
                &pass,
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
            if ane.has_dense_ffn(il) {
                pass = ane.run_dense_ffn(
                    ctx, pass, ring, begin_pass, il, &sc.n1, &sc.m1, m,
                )?;
            } else {
                self.proj(
                    ctx,
                    &pass,
                    sc,
                    &[(&l.gate, &sc.g), (&l.up, &sc.u)],
                    &sc.n1,
                    m,
                )?;
                pass.memory_barrier()?;
                g4::geglu(ctx, &pass, &sc.g, &sc.u, &sc.mid, m * cfg.ff_of(il))?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&l.down, &sc.m1)], &sc.mid, m)?;
                pass.memory_barrier()?;
            }
            if let (Some(ple_l), Some(ple_sc)) = (&l.ple, &sc.ple) {
                g4::ffn_residual(
                    ctx,
                    &pass,
                    &sc.m1,
                    &l.post_ffw_norm,
                    &sc.r,
                    &sc.n2,
                    m,
                    h,
                    eps,
                )?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&ple_l.inp_gate, &ple_sc.g)], &sc.n2, m)?;
                pass.memory_barrier()?;
                let ple_il =
                    ple_sc.ple.view(il * m * cfg.ple_dim, &[m * cfg.ple_dim])?;
                g4::ple_gate_mul(ctx, &pass, &ple_sc.g, &ple_il, m * cfg.ple_dim)?;
                pass.memory_barrier()?;
                self.proj(ctx, &pass, sc, &[(&ple_l.proj, &ple_sc.p)], &ple_sc.g, m)?;
                pass.memory_barrier()?;
                g4::ffn_out1(
                    ctx,
                    &pass,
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
                pass.memory_barrier()?;
            } else {
                g4::ffn_out1(
                    ctx,
                    &pass,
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
                pass.memory_barrier()?;
            }
            Ok(pass)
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
        self.vision.encode_media(ctx, &mut scratch.core.vision, media, reused)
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

    /// Grows global KV caches (doubling up to `max_seq`) so at least `tokens`
    /// positions fit.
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
            let (_new_cap, new_bytes) =
                crate::experts::expert_cache::planned_kv_growth_bytes(
                    self.core.capacity(),
                    self.core.max_seq(),
                    self.core.fixed_bytes(),
                    self.core.bytes_per_token(),
                    tokens,
                );
            let prev_bytes = self.accounted_kv_bytes;
            let _ = crate::experts::expert_cache::set_active_state_kv_bytes(
                self.borrow_state_id,
                new_bytes,
            )?;
            if let Err(err) = self.core.ensure_capacity(ctx, tokens) {
                let _ = crate::experts::expert_cache::set_active_state_kv_bytes(
                    self.borrow_state_id,
                    prev_bytes,
                );
                return Err(err);
            }
            self.accounted_kv_bytes = self.core.bytes() as u64;
            return Ok(());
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
/// multimodal encoder scratch lives on [`UnifiedScratch`].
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
        Ok(Self { core, scratch })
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

/// Detects the text-model prefix (`"language_model.model."`,
/// `"model.language_model."`, or `"model."`) and matching `lm_head` prefix.
fn detect_prefixes(ckpt: &Checkpoint) -> Result<(&'static str, &'static str)> {
    if ckpt.meta("language_model.model.embed_tokens.weight").is_some() {
        Ok(("language_model.model.", "language_model."))
    } else if ckpt.meta("model.language_model.embed_tokens.weight").is_some() {
        Ok(("model.language_model.", "model.language_model."))
    } else if ckpt.meta("model.embed_tokens.weight").is_some() {
        Ok(("model.", ""))
    } else {
        bail!(
            "Gemma 4 MLX checkpoint has neither language_model.model.embed_tokens.weight, \
             model.language_model.embed_tokens.weight, nor model.embed_tokens.weight"
        )
    }
}

/// Computes a stable identity tag from `config.json` and shard generations
/// (dev, inode, ctime, size) so in-place re-conversions invalidate disk cache.
fn dir_checkpoint_id(ctx: &MetalContext, dir: &Path) -> Result<String> {
    let mut key = Vec::new();
    key.extend_from_slice(b"gemma4-mlx-v1:");
    let cfg_bytes = std::fs::read(dir.join("config.json"))
        .with_context(|| format!("reading {}/config.json", dir.display()))?;
    key.extend_from_slice(&crate::sha256::sha256(&cfg_bytes));
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name();
            let s = n.to_string_lossy();
            s.ends_with(".safetensors") || s == "model.safetensors.index.json"
        })
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let meta = entry.metadata()?;
        key.extend_from_slice(entry.file_name().to_string_lossy().as_bytes());
        key.extend_from_slice(&meta.len().to_le_bytes());
        key.extend_from_slice(checkpoint::file_generation(&path)?.as_bytes());
    }
    let hash = crate::sha256::hex(&crate::sha256::sha256(&key));
    let id = format!("gemma4-mlx-{hash}");
    #[cfg(target_os = "linux")]
    let id = format!("{id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
    #[cfg(not(target_os = "linux"))]
    let _ = ctx;
    Ok(id)
}

/// Infers MLX affine `(bits, group_size)` from packed `U32` width and
/// `[rows, groups]` scale/bias shapes, enforcing `mlx_f32`'s supported domain.
fn infer_affine_spec(
    name: &str,
    packed_words: usize,
    scale_shape: &[usize],
    bias_shape: &[usize],
    rows: usize,
    cols: usize,
) -> Result<(usize, usize)> {
    ensure!(
        cols > 0 && cols.is_multiple_of(32),
        "{name}: affine in_features {cols} must be a positive multiple of 32"
    );
    let num = packed_words
        .checked_mul(32)
        .with_context(|| format!("{name}: packed_words {packed_words} overflow"))?;
    ensure!(
        num.is_multiple_of(cols),
        "{name}: packed width {packed_words} U32 words does not match in_features={cols}"
    );
    let bits = num / cols;
    ensure!(
        matches!(bits, 2 | 3 | 4 | 5 | 6 | 8),
        "{name}: inferred affine bits={bits} not supported (expected 2, 3, 4, 5, 6, or 8)"
    );
    ensure!(
        scale_shape == bias_shape && scale_shape.len() == 2 && scale_shape[0] == rows,
        "{name}: scales {scale_shape:?} / biases {bias_shape:?} must both be [{rows}, groups]"
    );
    let groups = scale_shape[1];
    ensure!(
        groups > 0 && cols.is_multiple_of(groups),
        "{name}: in_features {cols} not divisible by groups={groups}"
    );
    let gs = cols / groups;
    ensure!(
        matches!(gs, 32 | 64 | 128),
        "{name}: inferred affine group_size={gs} not supported (expected 32, 64, or 128)"
    );
    Ok((bits, gs))
}

struct MlxLoader<'a> {
    ctx: &'a MetalContext,
    ckpt: Checkpoint,
    consumed: RefCell<HashSet<String>>,
    buffers: RefCell<Vec<Buffer>>,
}

impl<'a> MlxLoader<'a> {
    fn new(ctx: &'a MetalContext, ckpt: Checkpoint) -> Self {
        Self {
            ctx,
            ckpt,
            consumed: RefCell::new(HashSet::new()),
            buffers: RefCell::new(Vec::new()),
        }
    }

    fn has_weight(&self, base: &str) -> bool {
        self.ckpt.meta(&format!("{base}.weight")).is_some()
    }

    fn track_buffer(&self, t: &Tensor) {
        self.buffers.borrow_mut().push(t.shared_buffer());
    }

    fn into_buffers(self) -> Vec<Buffer> {
        self.buffers.into_inner()
    }

    fn require(&self, name: &str) -> Result<&TensorMeta> {
        self.ckpt
            .meta(name)
            .with_context(|| format!("missing tensor {name} in Gemma 4 MLX checkpoint"))
    }

    fn mark(&self, name: &str) {
        self.consumed.borrow_mut().insert(name.to_string());
    }

    fn read_to_buffer(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        self.mark(name);
        let meta = self.require(name)?;
        let buf = self.ctx.new_buffer(meta.byte_len())?;
        self.ckpt.read_with(name, |m| {
            // SAFETY: freshly allocated shared buffer of exactly `m.byte_len()` bytes.
            Ok(unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>(),
                    m.byte_len(),
                )
            })
        })?;
        self.buffers.borrow_mut().push(buf.clone());
        Tensor::from_buffer(buf, shape, dtype)
    }

    fn read_bf16_to_buffer(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.mark(name);
        let meta = self.require(name)?;
        match meta.dtype {
            SafetensorsDType::BF16 => self.read_to_buffer(name, shape, DType::BF16),
            SafetensorsDType::F16 => {
                let buf = self.ctx.new_buffer(meta.byte_len())?;
                self.ckpt.read_with(name, |m| {
                    // SAFETY: freshly allocated shared buffer of exactly `m.byte_len()` bytes.
                    Ok(unsafe {
                        core::slice::from_raw_parts_mut(
                            buf.contents().as_ptr().cast::<u8>(),
                            m.byte_len(),
                        )
                    })
                })?;
                // SAFETY: freshly allocated buffer not yet shared with the GPU.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        buf.contents().as_ptr().cast::<u8>(),
                        meta.byte_len(),
                    )
                };
                crate::weights::f16_bytes_to_bf16_in_place(dst);
                self.buffers.borrow_mut().push(buf.clone());
                Tensor::from_buffer(buf, shape, DType::BF16)
            }
            ref other => bail!("{name} has dtype {other:?}, expected BF16 or F16"),
        }
    }

    fn read_f32_vec(&self, name: &str, expected_numel: usize) -> Result<Vec<f32>> {
        self.mark(name);
        let meta = self.require(name)?;
        let numel: usize = meta.shape.iter().product();
        ensure!(
            numel == expected_numel,
            "{name} has shape {:?} ({numel} elems), expected {expected_numel}",
            meta.shape
        );
        let raw = self.ckpt.read(name)?;
        match meta.dtype {
            SafetensorsDType::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            SafetensorsDType::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            SafetensorsDType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            ref other => {
                bail!("{name} has dtype {other:?}, expected F32, BF16, or F16")
            }
        }
    }

    fn f32(&self, name: &str, expected_len: usize) -> Result<Tensor> {
        let meta = self.require(name)?;
        ensure!(
            meta.shape == [expected_len],
            "{name} has shape {:?}, expected [{expected_len}]",
            meta.shape
        );
        let vals = self.read_f32_vec(name, expected_len)?;
        let t = Tensor::from_f32(self.ctx, &vals, &[expected_len])?;
        self.track_buffer(&t);
        Ok(t)
    }

    fn f32_scalar(&self, name: &str) -> Result<Tensor> {
        let meta = self.require(name)?;
        ensure!(
            meta.shape.is_empty() || meta.shape == [1],
            "{name} has shape {:?}, expected scalar [] or [1]",
            meta.shape
        );
        let vals = self.read_f32_vec(name, 1)?;
        let t = Tensor::from_f32(self.ctx, &vals, &[1])?;
        self.track_buffer(&t);
        Ok(t)
    }

    /// Loads one 2D linear matrix (`[rows, cols]`): MLX affine, OCP MXFP8, or
    /// unquantized BF16/F16/F32.
    fn qweight(&self, base: &str, rows: usize, cols: usize) -> Result<QWeight> {
        let w_name = format!("{base}.weight");
        let s_name = format!("{base}.scales");
        let b_name = format!("{base}.biases");
        if let Some(sm) = self.ckpt.meta(&s_name) {
            if self.ckpt.meta(&b_name).is_none() && sm.dtype == SafetensorsDType::U8 {
                let qw = self.load_mxfp8_2d(&w_name, &s_name, rows, cols)?;
                return QWeight::from_mlx(qw);
            }
            let qw = self.load_affine_2d(&w_name, &s_name, &b_name, rows, cols)?;
            return QWeight::from_mlx(qw);
        }
        let wm = self.require(&w_name)?;
        ensure!(
            wm.shape == [rows, cols],
            "{w_name} has shape {:?}, expected [{rows}, {cols}]",
            wm.shape
        );
        let (t, ty) = match wm.dtype {
            SafetensorsDType::BF16 => (
                self.read_to_buffer(&w_name, &[rows, cols], DType::BF16)?,
                GgmlType::Bf16,
            ),
            SafetensorsDType::F16 => {
                (self.read_bf16_to_buffer(&w_name, &[rows, cols])?, GgmlType::Bf16)
            }
            SafetensorsDType::F32 => (
                self.read_to_buffer(&w_name, &[rows, cols], DType::F32)?,
                GgmlType::F32,
            ),
            ref other => bail!("{w_name} has unsupported unquantized dtype {other:?}"),
        };
        QWeight::new(t, ty, cols, rows)
    }

    fn load_affine_2d(
        &self,
        w_name: &str,
        s_name: &str,
        b_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<QuantWeights> {
        let wm = self.require(w_name)?;
        let sm = self.require(s_name)?;
        let bm = self.require(b_name)?;
        ensure!(
            wm.dtype == SafetensorsDType::U32,
            "{w_name} must be U32, got {:?}",
            wm.dtype
        );
        ensure!(
            matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                && matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16),
            "{s_name}/{b_name} must be BF16 or F16, got {:?}/{:?}",
            sm.dtype,
            bm.dtype
        );
        ensure!(
            wm.shape.len() == 2 && wm.shape[0] == rows,
            "{w_name} shape {:?}, expected [{rows}, packed]",
            wm.shape
        );
        let (bits, gs) = infer_affine_spec(
            w_name,
            wm.shape[1],
            sm.shape.as_slice(),
            bm.shape.as_slice(),
            rows,
            cols,
        )?;
        let codes = self.read_to_buffer(w_name, &[rows, wm.shape[1]], DType::U32)?;
        let scales = self.read_bf16_to_buffer(s_name, &[rows, cols / gs])?;
        let biases = self.read_bf16_to_buffer(b_name, &[rows, cols / gs])?;
        Ok(QuantWeights { codes, scales, biases, group_size: gs, bits, lora: None })
    }

    fn load_mxfp8_2d(
        &self,
        w_name: &str,
        s_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<QuantWeights> {
        let wm = self.require(w_name)?;
        let sm = self.require(s_name)?;
        ensure!(
            cols.is_multiple_of(32),
            "{w_name}: MXFP8 cols {cols} not divisible by 32"
        );
        let w_words = cols / 4;
        let s_cols = cols / 32;
        ensure!(
            wm.shape.len() == 2 && wm.shape[0] == rows,
            "{w_name} shape {:?}, expected [{rows}, {w_words}|{cols}]",
            wm.shape
        );
        match wm.dtype {
            SafetensorsDType::U32 => ensure!(
                wm.shape[1] == w_words,
                "{w_name} U32 cols {} != expected {w_words}",
                wm.shape[1]
            ),
            SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => ensure!(
                wm.shape[1] == cols,
                "{w_name} byte cols {} != expected {cols}",
                wm.shape[1]
            ),
            ref other => {
                bail!("{w_name}: MXFP8 codes must be U32/U8/F8E4M3, got {other:?}")
            }
        }
        ensure!(
            sm.dtype == SafetensorsDType::U8 && sm.shape == [rows, s_cols],
            "{s_name}: MXFP8 scales must be U8 [{rows}, {s_cols}], got {:?} {:?}",
            sm.dtype,
            sm.shape
        );
        let codes = self.read_to_buffer(w_name, &[rows, w_words], DType::U32)?;
        let scales = self.read_to_buffer(s_name, &[rows, s_cols], DType::I8)?;
        let biases = Tensor::zeros(self.ctx, &[rows, 0], DType::BF16)?;
        self.track_buffer(&biases);
        Ok(QuantWeights { codes, scales, biases, group_size: 32, bits: 8, lora: None })
    }

    /// Streams two 3D `[E, ff, cols]` expert tensors (`gate_proj`, `up_proj`)
    /// directly into a single interleaved `[E * 2 * ff, cols]` GPU buffer
    /// (for each expert `e`: its `ff` gate rows followed by its `ff` up rows).
    #[allow(clippy::too_many_arguments)]
    fn interleave_3d_to_buffer(
        &self,
        g_name: &str,
        u_name: &str,
        n_expert: usize,
        ff: usize,
        cols: usize,
        elem_size: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        self.mark(g_name);
        self.mark(u_name);
        let gm = self.require(g_name)?;
        let um = self.require(u_name)?;
        let expert_bytes = ff
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(elem_size))
            .context("expert byte size overflow")?;
        let total_bytes = n_expert
            .checked_mul(2)
            .and_then(|v| v.checked_mul(expert_bytes))
            .context("interleaved gate_up byte size overflow")?;
        ensure!(
            gm.byte_len() == n_expert * expert_bytes
                && um.byte_len() == n_expert * expert_bytes,
            "{g_name}/{u_name} byte size mismatch ({}/{}, expected {})",
            gm.byte_len(),
            um.byte_len(),
            n_expert * expert_bytes
        );

        let buf = self.ctx.new_buffer(total_bytes)?;
        let mut g_file = File::open(gm.shard())
            .with_context(|| format!("opening {}", gm.shard().display()))?;
        let mut u_file = File::open(um.shard())
            .with_context(|| format!("opening {}", um.shard().display()))?;
        g_file.seek(SeekFrom::Start(gm.start()))?;
        u_file.seek(SeekFrom::Start(um.start()))?;

        let g_is_f16 = dtype == DType::BF16 && gm.dtype == SafetensorsDType::F16;
        let u_is_f16 = dtype == DType::BF16 && um.dtype == SafetensorsDType::F16;
        let base = buf.contents().as_ptr().cast::<u8>();
        for e in 0..n_expert {
            let g_off = (2 * e) * expert_bytes;
            let u_off = (2 * e + 1) * expert_bytes;
            // SAFETY: freshly allocated buffer of `total_bytes`; each expert's
            // gate and up slices are strictly disjoint.
            let g_dst = unsafe {
                core::slice::from_raw_parts_mut(base.add(g_off), expert_bytes)
            };
            g_file
                .read_exact(g_dst)
                .with_context(|| format!("reading {g_name} expert {e}"))?;
            if g_is_f16 {
                crate::weights::f16_bytes_to_bf16_in_place(g_dst);
            }
            let u_dst = unsafe {
                core::slice::from_raw_parts_mut(base.add(u_off), expert_bytes)
            };
            u_file
                .read_exact(u_dst)
                .with_context(|| format!("reading {u_name} expert {e}"))?;
            if u_is_f16 {
                crate::weights::f16_bytes_to_bf16_in_place(u_dst);
            }
        }
        self.buffers.borrow_mut().push(buf.clone());
        Tensor::from_buffer(buf, &[n_expert * 2 * ff, cols], dtype)
    }

    /// Loads `experts.switch_glu.{gate_proj, up_proj, down_proj}` as fused
    /// `gate_up: [E * 2 * ff, H]` and `down: [E * H, ff]` [`QWeight`]s.
    fn switch_glu_experts(
        &self,
        base: &str,
        n_expert: usize,
        ff: usize,
        hidden: usize,
    ) -> Result<(QWeight, QWeight)> {
        let g_base = format!("{base}.gate_proj");
        let u_base = format!("{base}.up_proj");
        let d_base = format!("{base}.down_proj");

        let gate_up = {
            let gw = format!("{g_base}.weight");
            let uw = format!("{u_base}.weight");
            let gs = format!("{g_base}.scales");
            let us = format!("{u_base}.scales");
            let gb = format!("{g_base}.biases");
            let ub = format!("{u_base}.biases");
            if let Some(gsm) = self.ckpt.meta(&gs) {
                let usm = self.require(&us)?;
                let gwm = self.require(&gw)?;
                let uwm = self.require(&uw)?;
                ensure!(
                    gwm.shape.len() == 3
                        && gwm.shape[0] == n_expert
                        && gwm.shape[1] == ff
                        && uwm.shape == gwm.shape
                        && gwm.dtype == uwm.dtype
                        && gsm.dtype == usm.dtype
                        && gsm.shape == usm.shape,
                    "{g_base}/{u_base} 3D shapes/dtypes do not match"
                );
                if self.ckpt.meta(&gb).is_none() && gsm.dtype == SafetensorsDType::U8 {
                    ensure!(
                        self.ckpt.meta(&ub).is_none(),
                        "{g_base} is MXFP8 but {ub} exists"
                    );
                    ensure!(
                        hidden.is_multiple_of(32),
                        "MXFP8 hidden {hidden} not multiple of 32"
                    );
                    let w_words = hidden / 4;
                    let s_cols = hidden / 32;
                    match gwm.dtype {
                        SafetensorsDType::U32 => ensure!(gwm.shape[2] == w_words),
                        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => {
                            ensure!(gwm.shape[2] == hidden)
                        }
                        ref other => bail!(
                            "{gw}: MXFP8 codes must be U32/U8/F8E4M3, got {other:?}"
                        ),
                    }
                    ensure!(
                        gsm.shape == [n_expert, ff, s_cols],
                        "{gs} shape {:?}, expected [{n_expert}, {ff}, {s_cols}]",
                        gsm.shape
                    );
                    let codes = self.interleave_3d_to_buffer(
                        &gw,
                        &uw,
                        n_expert,
                        ff,
                        w_words,
                        4,
                        DType::U32,
                    )?;
                    let scales = self.interleave_3d_to_buffer(
                        &gs,
                        &us,
                        n_expert,
                        ff,
                        s_cols,
                        1,
                        DType::I8,
                    )?;
                    let biases =
                        Tensor::zeros(self.ctx, &[n_expert * 2 * ff, 0], DType::BF16)?;
                    self.track_buffer(&biases);
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size: 32,
                        bits: 8,
                        lora: None,
                    })?
                } else {
                    let gbm = self.require(&gb)?;
                    let ubm = self.require(&ub)?;
                    ensure!(
                        gwm.dtype == SafetensorsDType::U32
                            && matches!(
                                gsm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && matches!(
                                gbm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && matches!(
                                ubm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && gbm.shape == gsm.shape
                            && ubm.shape == usm.shape,
                        "{g_base}/{u_base}: affine scales/biases must be matching BF16/F16"
                    );
                    let (bits, group_size) = infer_affine_spec(
                        &gw,
                        gwm.shape[2],
                        &[n_expert * ff, gsm.shape[2]],
                        &[n_expert * ff, gbm.shape[2]],
                        n_expert * ff,
                        hidden,
                    )?;
                    let s_cols = hidden / group_size;
                    let codes = self.interleave_3d_to_buffer(
                        &gw,
                        &uw,
                        n_expert,
                        ff,
                        gwm.shape[2],
                        4,
                        DType::U32,
                    )?;
                    let scales = self.interleave_3d_to_buffer(
                        &gs,
                        &us,
                        n_expert,
                        ff,
                        s_cols,
                        2,
                        DType::BF16,
                    )?;
                    let biases = self.interleave_3d_to_buffer(
                        &gb,
                        &ub,
                        n_expert,
                        ff,
                        s_cols,
                        2,
                        DType::BF16,
                    )?;
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size,
                        bits,
                        lora: None,
                    })?
                }
            } else {
                let gwm = self.require(&gw)?;
                let uwm = self.require(&uw)?;
                ensure!(
                    gwm.shape == [n_expert, ff, hidden]
                        && uwm.shape == [n_expert, ff, hidden]
                        && gwm.dtype == uwm.dtype,
                    "{gw}/{uw} shapes {:?}/{:?}, expected [{n_expert}, {ff}, {hidden}]",
                    gwm.shape,
                    uwm.shape
                );
                let (dt, ty, elem) = match gwm.dtype {
                    SafetensorsDType::BF16 | SafetensorsDType::F16 => {
                        (DType::BF16, GgmlType::Bf16, 2)
                    }
                    SafetensorsDType::F32 => (DType::F32, GgmlType::F32, 4),
                    ref other => bail!("{gw} unsupported dtype {other:?}"),
                };
                let t = self.interleave_3d_to_buffer(
                    &gw, &uw, n_expert, ff, hidden, elem, dt,
                )?;
                QWeight::new(t, ty, hidden, n_expert * 2 * ff)?
            }
        };

        let down = {
            let dw = format!("{d_base}.weight");
            let ds = format!("{d_base}.scales");
            let db = format!("{d_base}.biases");
            let dwm = self.require(&dw)?;
            ensure!(
                dwm.shape.len() == 3
                    && dwm.shape[0] == n_expert
                    && dwm.shape[1] == hidden,
                "{dw} shape {:?}, expected [{n_expert}, {hidden}, packed]",
                dwm.shape
            );
            let flat_rows = n_expert * hidden;
            if let Some(dsm) = self.ckpt.meta(&ds) {
                ensure!(
                    dsm.shape.len() == 3
                        && dsm.shape[0] == n_expert
                        && dsm.shape[1] == hidden,
                    "{ds} shape {:?}, expected [{n_expert}, {hidden}, groups]",
                    dsm.shape
                );
                if self.ckpt.meta(&db).is_none() && dsm.dtype == SafetensorsDType::U8 {
                    ensure!(ff.is_multiple_of(32), "MXFP8 ff {ff} not multiple of 32");
                    let w_words = ff / 4;
                    let s_cols = ff / 32;
                    match dwm.dtype {
                        SafetensorsDType::U32 => ensure!(dwm.shape[2] == w_words),
                        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => {
                            ensure!(dwm.shape[2] == ff)
                        }
                        ref other => bail!(
                            "{dw}: MXFP8 codes must be U32/U8/F8E4M3, got {other:?}"
                        ),
                    }
                    ensure!(
                        dsm.shape[2] == s_cols,
                        "{ds} cols {} != {s_cols}",
                        dsm.shape[2]
                    );
                    let codes =
                        self.read_to_buffer(&dw, &[flat_rows, w_words], DType::U32)?;
                    let scales =
                        self.read_to_buffer(&ds, &[flat_rows, s_cols], DType::I8)?;
                    let biases = Tensor::zeros(self.ctx, &[flat_rows, 0], DType::BF16)?;
                    self.track_buffer(&biases);
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size: 32,
                        bits: 8,
                        lora: None,
                    })?
                } else {
                    let dbm = self.require(&db)?;
                    ensure!(
                        dwm.dtype == SafetensorsDType::U32
                            && matches!(
                                dsm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && matches!(
                                dbm.dtype,
                                SafetensorsDType::BF16 | SafetensorsDType::F16
                            )
                            && dbm.shape == dsm.shape,
                        "{d_base}: affine scales/biases must be matching BF16/F16"
                    );
                    let (bits, group_size) = infer_affine_spec(
                        &dw,
                        dwm.shape[2],
                        &[flat_rows, dsm.shape[2]],
                        &[flat_rows, dbm.shape[2]],
                        flat_rows,
                        ff,
                    )?;
                    let s_cols = ff / group_size;
                    let codes = self.read_to_buffer(
                        &dw,
                        &[flat_rows, dwm.shape[2]],
                        DType::U32,
                    )?;
                    let scales = self.read_bf16_to_buffer(&ds, &[flat_rows, s_cols])?;
                    let biases = self.read_bf16_to_buffer(&db, &[flat_rows, s_cols])?;
                    QWeight::from_mlx(QuantWeights {
                        codes,
                        scales,
                        biases,
                        group_size,
                        bits,
                        lora: None,
                    })?
                }
            } else {
                ensure!(
                    dwm.shape[2] == ff,
                    "{dw} shape {:?}, expected [{n_expert}, {hidden}, {ff}]",
                    dwm.shape
                );
                let (t, ty) = match dwm.dtype {
                    SafetensorsDType::BF16 => (
                        self.read_to_buffer(&dw, &[flat_rows, ff], DType::BF16)?,
                        GgmlType::Bf16,
                    ),
                    SafetensorsDType::F16 => (
                        self.read_bf16_to_buffer(&dw, &[flat_rows, ff])?,
                        GgmlType::Bf16,
                    ),
                    SafetensorsDType::F32 => (
                        self.read_to_buffer(&dw, &[flat_rows, ff], DType::F32)?,
                        GgmlType::F32,
                    ),
                    ref other => bail!("{dw} unsupported dtype {other:?}"),
                };
                QWeight::new(t, ty, ff, flat_rows)?
            }
        };

        ensure!(
            gate_up.mlx.is_some() == down.mlx.is_some(),
            "{base}: gate_up and down must both be MLX-quantized or both unquantized"
        );
        Ok((gate_up, down))
    }

    fn finish(&self) -> Result<()> {
        let consumed = self.consumed.borrow();
        let mut unexpected: Vec<&str> = self
            .ckpt
            .names()
            .filter(|n| {
                !consumed.contains(*n)
                    && !SKIP_PREFIXES.iter().any(|p| n.starts_with(p))
            })
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            let sample: Vec<&str> = unexpected.iter().take(12).copied().collect();
            bail!(
                "Gemma 4 MLX checkpoint has {} unconsumed tensor(s), starting with {sample:?}",
                unexpected.len()
            );
        }
        Ok(())
    }
}
