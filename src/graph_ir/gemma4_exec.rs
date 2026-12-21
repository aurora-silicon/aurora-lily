//! Standalone Graph IR execution engine for validated Gemma 4
//! [`ModelGraphSpec`]s (both dense E2B/E4B + PLE and MoE 26B-A4B GGUF).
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

use crate::engine::cache::{Ring, host_copy};
use crate::engine::{
    CountsSlot, LoadOptions, PrefixVisitor, Segment, VerifyBlock, checkpoint,
    expect_layout_end, rows, scheduling,
};
#[cfg(target_os = "linux")]
use crate::gemma4::ane_prefill::{Gemma4AneLayerWeights, Gemma4AnePrefill};
use crate::gemma4::config::{ARCH as GEMMA4_ARCH, Config};
use crate::gemma4::draft;
use crate::gemma4::tokenizer;
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::kernels::gemma4::{self as g4, AttnShape};
use crate::kernels::glm53::{self as k, QWeight};
use crate::kernels::projection::{ProjectionRows, gemv_chunks, row_chunks};
use crate::kernels::sample::{
    DraftDist, DraftDists, SamplerScratch, SamplingParams, VerifyBarriers,
    VerifySampling, draft_params, draft_step, sample_draft_f32, sample_draft_prob_f32,
    sample_f32, samples,
};
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// Prompt prefill chunk size. Each routed expert's weights are decoded once
/// per chunk, so 1024-row chunks substantially outperform 256-row chunks on
/// both UD-IQ2_M and UD-Q5_K_M.
pub(crate) const PREFILL_CHUNK: usize = 1024;

/// Inner K/V store and attention turn size within a prefill chunk so each
/// sliding-window ring only needs `window + ATTN_ROWS` slots (unless trailing
/// shared-KV layers require `window + PREFILL_CHUNK`).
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

/// Reserved GPU bytes for argument arenas of in-flight passes when sizing ANE.
#[cfg(target_os = "linux")]
const PASS_ARENAS: usize = 4 << 20;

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
#[cfg(target_os = "linux")]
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

/// Copies `bytes` from a host slice into a live mapped GPU tensor.
fn copy_host_to_gpu_at(
    src: &[u8],
    src_off: usize,
    dst: &Tensor,
    dst_off: usize,
    bytes: usize,
) {
    assert!(src_off <= src.len() && bytes <= src.len() - src_off);
    assert!(dst_off <= dst.byte_len() && bytes <= dst.byte_len() - dst_off);
    // SAFETY: `src` is an independent owned host slice and `dst` is an idle
    // host-visible GPU allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.as_ptr().add(src_off),
            dst.contents_ptr().add(dst_off),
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

/// GPU bytes of one session's caches for `capacity` tokens and `checkpoints`
/// snapshots of the sliding-window rings plus `h_last`.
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
        tsc: &Gemma4GraphScratch,
        h: &Tensor,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        ensure!((1..=self.max_drafts).contains(&n), "{n} drafts");
        ensure!(st.pos > 0, "drafting before any token was fed");
        let th = target.cfg.hidden;
        let sc = &self.sc;
        let p = st.pos;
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
            pass.memory_barrier()?;
            for (il, l) in self.layers.iter().enumerate() {
                self.encode_layer(ctx, pass, target, st, tsc, l, il, p)?;
            }
            k::gemv(ctx, pass, &self.embed, &sc.hn, &sc.logits, 1)?;
            if d + 1 < n {
                k::gemv(ctx, pass, &self.post_proj, &sc.hn, &sc.h_next, 1)?;
            }
            pass.memory_barrier()?;
            let out = sc.io.view(d + 1, &[1])?;
            let dist = sc.draft_dists.slot(d)?;
            if samples(params) {
                sample_draft_f32(
                    ctx,
                    pass,
                    &sc.logits,
                    tsc.sampler(),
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
                    tsc.sampler(),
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
        pass.memory_barrier()?;
        let kv_il = l.kv_il;
        let k_norm = target.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let c = &st.layers[kv_il];
        let tc = &target.cfg;
        let qshape = AttnShape {
            head_dim: l.head_dim,
            heads: self.heads,
            kv_heads: 0,
            ring: c.slots,
            window: 0,
            k_cache: &c.k,
            v_cache: &c.v,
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
            ring: c.slots,
            window: if c.swa { tc.window - 1 } else { 0 },
            k_cache: &c.k,
            v_cache: &c.v,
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
        pass.memory_barrier()?;
        g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, self.ff)?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.down, &sc.mid, &sc.f, 1)?;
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
    mapped: Mapped,
    stop_ids: Vec<u32>,
    layers: Vec<LayerW>,
    /// Token embedding, also used as the LM head when `lm_head` is `None`.
    embed: QWeight,
    /// Optional untied LM head when `spec.embeddings.lm_head` is present.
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
    drafts: usize,
    draft_min_prob: f32,
    memory_limit: Option<u64>,
    context_cap: usize,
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
    /// (optional `gemma4-assistant` draft model, memory limit, and Linux
    /// H16/H17 ANE prefill accelerator).
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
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

        let generation = checkpoint::file_generation(&gguf.path)?;
        let mapped = Mapped::map(ctx, gguf)?;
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

                Some(MoeLayerW {
                    post_ffw_norm_1: load_f32_checked(
                        &mapped,
                        &post_ffw_norm_1_name,
                        h,
                    )?,
                    router: load_q_checked(&mapped, &router_name, h, e)?,
                    router_w: Tensor::from_f32(ctx, &router_w_vals, &[h])?,
                    pre_ffw_norm_2: load_f32_checked(&mapped, &pre_ffw_norm_2_name, h)?,
                    gate_up_exps: load_q_checked(
                        &mapped,
                        &gate_up_name,
                        h,
                        2 * cfg.ff_expert * e,
                    )?,
                    down_exps: load_q_checked(
                        &mapped,
                        &down_exps_name,
                        cfg.ff_expert,
                        h * e,
                    )?,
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

        let swa_ring_slots = ring_slots(&cfg);
        let embed_scale =
            spec.embeddings.embed_scale.unwrap_or((cfg.hidden as f32).sqrt());
        let softcap = spec.embeddings.logit_softcap.unwrap_or(cfg.softcap);
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        let draft_path = if let Some(dp) = options.dflash2.as_deref() {
            Some(dp.to_path_buf())
        } else if options.mtp_drafts > 0 {
            draft::find_beside(&gguf.path, cfg.hidden)?
        } else {
            None
        };
        let mut loaded_draft = None;
        let mut max_drafts = 0usize;
        let mut verify_max_rows = MAX_ROWS;
        let mut draft_min_prob = 0.0f32;
        if let Some(dp) = draft_path {
            let wide_ok = crate::engine::calibration::wide_verify_ok(
                options.memory_limit,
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
                &cfg,
                &kv_source,
                cap_drafts,
                verify_max_drafts,
            )?;
            eprintln!(
                "draft model: {} ({:.2} GB)",
                dp.display(),
                d.bytes() as f64 / 1e9
            );
            loaded_draft = Some(d);
            max_drafts = cap_drafts;
            verify_max_rows = verify_rows;
            draft_min_prob = DRAFT_MIN_PROB;
        } else if options.mtp_drafts > 0 {
            eprintln!(
                "draft model: none beside {} (a gemma4-assistant GGUF); no speculative decoding",
                gguf.path.display()
            );
        }

        #[cfg(target_os = "linux")]
        let ane = {
            let checkpoints = options.session_checkpoints.unwrap_or(
                crate::serve::CHECKPOINTS_PER_SESSION
                    + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
            );
            let max_ane_bytes = options.memory_limit.map(|limit| {
                let used = ctx.current_allocated() as u64;
                let min_session = session_peak_with_ring(
                    &cfg,
                    (4096 + verify_max_rows).min(MAX_SEQ),
                    checkpoints,
                    swa_ring_slots,
                )
                .saturating_add(4096u64.saturating_mul(partial_bytes_per_token(&cfg)));
                let min_scratch = (384u64 << 20).saturating_add(PASS_ARENAS as u64);
                let spare = limit.saturating_sub(
                    used.saturating_add(min_scratch).saturating_add(min_session),
                );
                (spare / 2).min(2560 << 20)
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
            match Gemma4AnePrefill::maybe_load_from(
                ctx,
                &cfg,
                &layer_refs,
                max_ane_bytes,
            ) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!(
                        "gemma4 ane: initialization failed ({e:#}); falling back to GPU prefill"
                    );
                    None
                }
            }
        };

        Ok(Self {
            cfg,
            kv_source,
            checkpoint_id,
            mapped,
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
            drafts: max_drafts,
            draft_min_prob,
            memory_limit: options.memory_limit,
            context_cap,
            q8x,
            q8x_experts,
            xh_experts: !ctx.g16(),
            #[cfg(target_os = "linux")]
            ane,
        })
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

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Gemma4GraphState> {
        let max_capacity = (self.context_cap + self.verify_max_rows).min(MAX_SEQ);
        Gemma4GraphState::new_with_ring(
            ctx,
            &self.cfg,
            capacity.max(1).min(max_capacity),
            max_capacity,
            self.swa_ring_slots,
        )
    }

    /// Allocates reusable scratch buffers sized for `capacity` tokens.
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Gemma4GraphScratch> {
        let rows = self.prefill_rows.max(self.verify_max_rows);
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

    /// Borrowed references to every mapped GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.mapped.buffers.iter().map(Rc::as_ref).collect()
    }

    /// Owned `Rc` handles to every mapped GPU weight buffer (for
    /// `MemoryPolicy::weight_buffers`).
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.mapped.buffers()
    }

    /// Global-layer F16 K+V bytes per token (sliding-window rings are fixed size).
    pub(crate) fn bytes_per_token(&self) -> usize {
        (0..self.cfg.n_kv_layers())
            .filter(|&il| !self.cfg.swa[il])
            .map(|il| 2 * (self.cfg.k_cache_width(il) + self.cfg.kv_width(il)))
            .sum()
    }

    /// Sliding-window ring bytes for one session (cache-budget floor).
    pub(crate) fn cache_budget_floor(&self) -> usize {
        let slots = self.swa_ring_slots;
        (0..self.cfg.n_kv_layers())
            .filter(|&il| self.cfg.swa[il])
            .map(|il| 2 * slots * (self.cfg.k_cache_width(il) + self.cfg.kv_width(il)))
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
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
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
        if self.memory_limit.is_some() {
            0
        } else {
            self.verify_max_rows.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    /// Total activation rows that can verify independent requests in one pass.
    pub(crate) fn max_verify_batch_rows(&self, sc: &Gemma4GraphScratch) -> usize {
        if self.max_batch_rows() == 0 {
            return 0;
        }
        sc.draws.numel()
    }

    /// Maximum packed verify rows fitting attention partials at key end `end`.
    pub(crate) fn verify_rows_at(&self, sc: &Gemma4GraphScratch, end: usize) -> usize {
        self.max_verify_batch_rows(sc).min(sc.packed_rows_at(&self.cfg, end))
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
            .map(|b| b.row.state.pos.saturating_add(1 + b.drafts.len()))
            .max()
            .unwrap_or(0);
        let width = self.verify_rows_at(&batch_scratch.scratch, end);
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
                st.pos > 0
                    && st.capacity.saturating_sub(st.pos) > b.drafts.len()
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
            batch_scratch.resize_session_slots(ctx, self, last_slot + 1)?;
        }
        let solo = batch_scratch.scratch.set_verify_rows(width);
        let res = (|| -> Result<Vec<u32>> {
            let sc = &batch_scratch.scratch;
            sc.stage_tokens(&ids)?;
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
            let pass =
                self.encode_exec_layout(ctx, batch_scratch, &exec_layout, &sc.tokens)?;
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
                    s.try_argmax_rows(ctx, &pass, &sc.logits, &sc.draws, n)?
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
                                &sc.logits.view(idx * vocab, &[vocab])?,
                                sampler,
                                row.draw.params,
                                row.draw.step + local,
                                &sc.draws.view(idx, &[1])?,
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
            sc.draws.view(0, &[n])?.to_u32()
        })();
        batch_scratch.scratch.set_verify_rows(solo);
        res
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// ring geometry, or `None` when ANE prefill or a draft model is active.
    pub(crate) fn persistence_format(&self) -> Option<String> {
        #[cfg(target_os = "linux")]
        if self.ane.is_some() {
            return None;
        }
        self.draft.is_none().then(|| {
            checkpoint::tag(
                "gemma4",
                &self.checkpoint_id,
                (self.prefill_rows, self.swa_ring_slots, false),
            )
        })
    }

    /// Reads a serialized [`Gemma4GraphSnapshot`] from `r`, validating position
    /// bounds and trailing EOF against this model's geometry.
    pub(crate) fn read_snapshot(
        &self,
        r: &mut dyn Read,
    ) -> Result<Gemma4GraphSnapshot> {
        let pos = checkpoint::read_position(r, self.cfg.context_length)?;
        let window = self.cfg.window;
        let mut tensors = Vec::new();
        for il in (0..self.cfg.n_kv_layers()).filter(|&il| self.cfg.swa[il]) {
            for width in [self.cfg.k_cache_width(il), self.cfg.kv_width(il)] {
                let total_bytes = window * width * 2;
                let live_bytes = pos.min(window) * width * 2;
                let mut buf = vec![0u8; total_bytes];
                r.read_exact(&mut buf[..live_bytes])?;
                tensors.push(buf);
            }
        }
        let mut h_last = vec![0u8; self.cfg.hidden * 4];
        r.read_exact(&mut h_last)?;
        expect_layout_end(r, "Gemma4 graph snapshot")?;
        Ok(Gemma4GraphSnapshot { window, pos, tensors, h_last })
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
        scratch: &Gemma4GraphScratch,
        token: u32,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        state.last_drafts.clear();
        let Some(draft) = &self.draft else { return Ok(Vec::new()) };
        check_tokens(&[token], self.cfg.vocab)?;
        let n = drafts_fit(state.pos, state.max_capacity, n.min(self.drafts));
        if n == 0 {
            return Ok(Vec::new());
        }
        draft.stage_token(token)?;
        let pass = self.begin(ctx)?;
        pass.set_short();
        draft.encode_with_params(
            ctx,
            &pass,
            self,
            state,
            scratch,
            &state.h_last,
            n,
            params,
            step0,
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
        scratch: &mut Gemma4GraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        scratch.copy_drafts.clear();
        self.propose(ctx, state, scratch, first, drafts, params, step0)
    }

    /// Verifies `pending` followed by `drafts` in a single exact-GEMV target pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Gemma4GraphState,
        scratch: &mut Gemma4GraphScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let copy_drafts = std::mem::take(&mut scratch.copy_drafts);
        let rows = 1 + drafts.len();
        let max_rows = self.verify_max_rows.min(scratch.verify_rows());
        ensure!(rows <= max_rows, "verify of {rows} rows exceeds {max_rows}");
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        state.ensure_capacity(ctx, state.pos + rows)?;
        check_tokens(&[pending], self.cfg.vocab)?;
        check_tokens(drafts, self.cfg.vocab)?;
        let mut tok_buf = [0u32; WIDE_VERIFY_ROWS];
        tok_buf[0] = pending;
        tok_buf[1..rows].copy_from_slice(drafts);
        scratch.stage_tokens(&tok_buf[..rows])?;
        let copy_matches = !drafts.is_empty() && drafts == copy_drafts.as_slice();
        let neural_matches = !drafts.is_empty()
            && drafts.len() <= state.last_drafts.len()
            && drafts == &state.last_drafts[..drafts.len()];
        let use_spec =
            samples(params) && self.draft.is_some() && (copy_matches || neural_matches);
        let sc: &Gemma4GraphScratch = scratch;
        self.run_rows(ctx, state, sc, rows, Logits::All, None, |pass| {
            VerifySampling {
                logits: &sc.logits,
                tokens: &sc.tokens,
                draws: &sc.draws,
                sampler: sc.sampler(),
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
            crate::generate::completed_verification(ctx, &scratch.draws, rows)?;
        state.spec =
            Some((state.pos, rows, draws.clone(), next_drafts, *params, step0));
        state.pos += rows;
        Ok((draws, done))
    }

    /// Commits the accepted prefix of a pending verification and optionally
    /// proposes the next draft chain.
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        scratch: &mut Gemma4GraphScratch,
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
        state.keep_verified(scratch, pos0, 0, rows, kept)?;
        state.pos = pos0 + kept;
        if params.uses_penalties() {
            scratch.sampler().uncount_rejected(&draws, kept);
        }
        if !propose {
            return Ok(Vec::new());
        }
        self.propose(
            ctx,
            state,
            scratch,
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
        scratch: &mut Gemma4GraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Gemma 4 graph prefill");
        check_tokens(tokens, self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let n_chunks = tokens.len().div_ceil(self.prefill_rows);
        for (i, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            scratch.stage_tokens(chunk)?;
            let want =
                if logits && i + 1 == n_chunks { Logits::Last } else { Logits::None };
            self.run_rows(ctx, state, scratch, chunk.len(), want, None, |_| Ok(()))?;
            state.pos += chunk.len();
        }
        if logits { Ok(Some(scratch.logits_last.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        scratch: &mut Gemma4GraphScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        check_tokens(&[token], self.cfg.vocab)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch.stage_tokens(&[token])?;
        self.run_rows(ctx, state, scratch, 1, Logits::Last, None, |_| Ok(()))?;
        state.pos += 1;
        scratch.logits_last.to_f32()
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
        scratch: &Gemma4GraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= self.cfg.vocab,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab
        );
        let pass = self.begin(ctx)?;
        pass.set_short();
        let layout = ExecLayout::sequence(state, 1);
        self.encode_rows(
            ctx,
            &pass,
            &layout,
            scratch,
            token_buf,
            Logits::Last,
            Some(out_logits),
            0..self.cfg.n_layer,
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
        scratch: &Gemma4GraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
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
        let sc = &batch_scratch.scratch;
        for run in exec_layout.as_slice() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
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
            sc,
            ids,
            Logits::All,
            None,
            0..self.cfg.n_layer,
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
            st.ensure_capacity(ctx, st.pos + 1)?;
        }
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(tokens)?;
        let mut stack = [ExecRun { state: &*states[0], offset: 0, len: 1 };
            scheduling::DEFAULT_MAX_BATCH];
        for (i, st) in states.iter().enumerate().skip(1) {
            stack[i] = ExecRun { state: &**st, offset: i, len: 1 };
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
            sc,
            &sc.tokens,
            Logits::All,
            None,
            0..self.cfg.n_layer,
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
            return gemv_chunks(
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
            );
        }
        let xb = if m > sc.verify_rows
            && sets.iter().all(|(w, _)| w.cols == cols && k::gemm_bx_takes(w))
        {
            policy.prepare(ctx, pass, x, cols, &sc.xb)?
        } else {
            None
        };
        policy.project(ctx, pass, sets, x, xb, k::GemvMode::Standard)
    }

    /// Runs `m` rows staged in `sc.tokens` without advancing `st.pos`.
    /// Small steps (`m <= sc.verify_rows`) execute in one pass; prompt runs
    /// pipeline one layer per pass with 2 passes in flight.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Gemma4GraphState,
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "Gemma step exceeds cache capacity");
        let n = self.cfg.n_layer;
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
                sc,
                &sc.tokens,
                logits,
                out_logits,
                0..n,
            )?;
            tail(&pass)?;
            return pass.commit()?.wait();
        }
        #[cfg(target_os = "linux")]
        if let Some(ane) = &self.ane
            && m >= ane.min_rows
            && logits != Logits::All
        {
            return self
                .run_rows_ext_ane(ctx, ane, st, sc, m, logits, out_logits, tail);
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = self.begin(ctx)?;
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                sc,
                &sc.tokens,
                logits,
                out_logits,
                il..il + 1,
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
        sc: &Gemma4GraphScratch,
        tokens: &Tensor,
        logits: Logits,
        out_logits: Option<&Tensor>,
        layers: std::ops::Range<usize>,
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
            pass.memory_barrier()?;
            if let (Some(ple_w), Some(ple_sc)) = (&self.ple, &sc.ple) {
                let tok_scale = (cfg.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
                g4::embed(
                    ctx,
                    pass,
                    &ple_w.tok_embd,
                    tokens,
                    &ple_sc.tok,
                    m,
                    tok_scale,
                )?;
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
            self.encode_layer(ctx, pass, layout, sc, il)?;
        }

        if layers.end == cfg.n_layer {
            for run in layout.as_slice() {
                let last = sc.h_row(run.offset + run.len - 1, cfg.hidden)?;
                g4::copy(ctx, pass, &last, &run.state.h_last, cfg.hidden)?;
            }
            self.encode_head(ctx, pass, sc, m, logits, out_logits)?;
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
        let turn = if m > sc.verify_rows { ATTN_ROWS } else { m };
        for (run, within) in layout.chunks(turn) {
            let c = &run.state.layers[kv_il];
            let a = AttnShape {
                head_dim: d,
                heads: cfg.n_head,
                kv_heads: cfg.n_head_kv[il],
                ring: c.slots,
                window: if c.swa { cfg.window } else { 0 },
                k_cache: &c.k,
                v_cache: &c.v,
                k_rot: cfg.k_rot[il],
                k_norm,
            };
            let pos = run.state.pos + within;
            let off = run.offset;
            let n = run.len;
            let qo = sc.qo.view(off * qw, &[n * qw])?;
            let freqs = (!c.swa).then_some(self.rope_freqs.as_ref()).flatten();
            if cfg.has_kv(il) {
                let q = sc.q.view(off * qw, &[n * qw])?;
                let k_raw = sc.kv.view(off * kw, &[n * kw])?;
                let v_raw = if l.v.is_some() {
                    sc.vraw.view(off * kw, &[n * kw])?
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
                    &qo,
                    pos,
                    n,
                    l.rope_base,
                    eps,
                )?;
                if !sessions {
                    pass.memory_barrier()?;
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
                n > sc.verify_rows || g4::attn_chunks_kmax(&a, pos, n, 0) <= sc.chunks,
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
                0,
            )?;
            pass.memory_barrier()?;
        }
        if sessions {
            pass.memory_barrier()?;
            g4::attention_sessions(
                ctx,
                pass,
                layout.as_slice().iter().map(|r| {
                    let c = &r.state.layers[kv_il];
                    (
                        AttnShape {
                            head_dim: d,
                            heads: cfg.n_head,
                            kv_heads: cfg.n_head_kv[il],
                            ring: c.slots,
                            window: if c.swa { cfg.window } else { 0 },
                            k_cache: &c.k,
                            v_cache: &c.v,
                            k_rot: cfg.k_rot[il],
                            k_norm,
                        },
                        r.state.pos,
                        r.len,
                    )
                }),
                &sc.qo,
                &sc.partial,
                &sc.heads,
                q8,
            )?;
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

            if m > sc.verify_rows {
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
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n = cfg.n_layer;
        let pos0 = st.pos;
        ensure!((1..=sc.rows).contains(&m), "step of {m} rows exceeds {}", sc.rows);
        ensure!(logits != Logits::All || m <= sc.verify_rows, "logits of {m} rows");
        ensure!(
            pos0 + m <= st.capacity,
            "state capacity {} for position {}",
            st.capacity,
            pos0 + m
        );

        let begin_pass =
            |c: &'a MetalContext| -> Result<ComputePass<'a>> { self.begin(c) };
        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_pass(ctx)?;

        g4::embed(ctx, &pass, &self.embed, &sc.tokens, &sc.x, m, self.embed_scale)?;
        pass.memory_barrier()?;
        if let (Some(ple_w), Some(ple_sc)) = (&self.ple, &sc.ple) {
            let tok_scale = (cfg.ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            g4::embed(
                ctx,
                &pass,
                &ple_w.tok_embd,
                &sc.tokens,
                &ple_sc.tok,
                m,
                tok_scale,
            )?;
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
            )?;
            if il + 1 < n {
                ring.push(pass.commit()?)?;
                pass = begin_pass(ctx)?;
            } else {
                g4::copy(
                    ctx,
                    &pass,
                    &sc.h_row(m - 1, cfg.hidden)?,
                    &st.h_last,
                    cfg.hidden,
                )?;
                self.encode_head(ctx, &pass, sc, m, logits, out_logits)?;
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
    ) -> Result<ComputePass<'a>> {
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let kv_il = self.kv_source[il];
        let c = &st.layers[kv_il];
        let k_norm = self.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let pos0 = st.pos;
        let kw = cfg.kv_width(il);
        let (qw, d) = (cfg.q_width(il), cfg.head_dim_of(il));
        let a = AttnShape {
            head_dim: d,
            heads: cfg.n_head,
            kv_heads: cfg.n_head_kv[il],
            ring: c.slots,
            window: if c.swa { cfg.window } else { 0 },
            k_cache: &c.k,
            v_cache: &c.v,
            k_rot: cfg.k_rot[il],
            k_norm,
        };
        let freqs = (!c.swa).then_some(self.rope_freqs.as_ref()).flatten();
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
                let (first_cm, total_m) =
                    ane.unpack_dense_ffn(ctx, &pass, il, &sc.m1, ffn_state)?;
                if first_cm < total_m {
                    ring.push(pass.commit()?)?;
                    pass = begin_pass(ctx)?;
                    pass = ane.run_dense_ffn_tail(
                        ctx, pass, ring, begin_pass, il, &sc.n1, &sc.m1, first_cm,
                        total_m,
                    )?;
                }
            } else {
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

    fn encode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Gemma4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        if logits == Logits::None {
            return Ok(());
        }
        let target = out_logits.unwrap_or(&sc.logits);
        let (first, rows) = if logits == Logits::All { (0, m) } else { (m - 1, 1) };
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let chunk = k::gemv_max_rows(head.ty);
        for (c0, n) in row_chunks(rows, chunk) {
            let hn = sc.h.view((first + c0) * cfg.hidden, &[n * cfg.hidden])?;
            let lo = target.view(c0 * cfg.vocab, &[n * cfg.vocab])?;
            k::gemv(ctx, pass, head, &hn, &lo, n)?;
        }
        pass.memory_barrier()?;
        if self.softcap > 0.0 {
            g4::softcap(ctx, pass, target, rows * cfg.vocab, self.softcap)?;
            pass.memory_barrier()?;
        }
        Ok(())
    }
}

/// One layer's F16 K and V caches (`[slots][kv_heads][head_dim]`; K stores
/// `k_rot` rotating pairs per head).
pub(crate) struct LayerCache {
    k: Tensor,
    v: Tensor,
    slots: usize,
    swa: bool,
}

/// Host-resident snapshot of each sliding-window ring's last `window` rows (in
/// chronological position order, fixed window-sized buffers) plus `h_last`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4GraphSnapshot {
    window: usize,
    pos: usize,
    tensors: Vec<Vec<u8>>,
    h_last: Vec<u8>,
}

impl Gemma4GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Fixed snapshot payload size in bytes (independent of `pos`).
    pub(crate) fn bytes(&self) -> usize {
        self.tensors.iter().map(Vec::len).sum::<usize>() + self.h_last.len()
    }

    /// Disk serialization segment layout matching [`Gemma4GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        for buf in &self.tensors {
            let per_slot = buf.len() / self.window;
            let bytes = self.pos.min(self.window) * per_slot;
            out.push(Segment::host(&buf[..bytes]));
        }
        out.push(Segment::host(&self.h_last));
        Ok(out)
    }
}

/// Per-session KV caches and position state for [`Gemma4GraphExec`].
pub(crate) struct Gemma4GraphState {
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    verified_end: usize,
    layers: Vec<LayerCache>,
    /// F32 `[hidden]`: post-norm hidden state of the last fed position.
    h_last: Tensor,
    window: usize,
    /// Pending single-session verification pass, until `finish_speculation`.
    pub(crate) spec: Option<(usize, usize, Vec<u32>, usize, SamplingParams, usize)>,
    /// Last proposals whose kept distributions live in `Gemma4GraphDraft`.
    pub(crate) last_drafts: Vec<u32>,
}

impl Gemma4GraphState {
    fn new_with_ring(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
        swa_ring_slots: usize,
    ) -> Result<Self> {
        ensure!(
            capacity <= max_capacity && max_capacity <= MAX_SEQ,
            "a session of {capacity} tokens exceeds max_capacity {max_capacity}"
        );
        let layers = (0..cfg.n_kv_layers())
            .map(|il| -> Result<LayerCache> {
                let swa = cfg.swa[il];
                let slots = if swa { swa_ring_slots } else { capacity };
                Ok(LayerCache {
                    k: Tensor::zeros(
                        ctx,
                        &[slots * cfg.k_cache_width(il)],
                        DType::F16,
                    )?,
                    v: Tensor::zeros(ctx, &[slots * cfg.kv_width(il)], DType::F16)?,
                    slots,
                    swa,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            pos: 0,
            capacity,
            max_capacity,
            verified_end: 0,
            layers,
            h_last: Tensor::zeros(ctx, &[cfg.hidden], DType::F32)?,
            window: cfg.window,
            spec: None,
            last_drafts: Vec::new(),
        })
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
            let h = scratch.h_row(offset + kept - 1, self.h_last.numel())?;
            host_copy(&h, &self.h_last, self.h_last.byte_len());
        }
        self.verified_end = self.verified_end.max(pos0 + rows);
        self.last_drafts.clear();
        scratch.copy_drafts.clear();
        Ok(())
    }

    fn rings(&self) -> impl Iterator<Item = (&Tensor, usize, usize)> {
        self.layers
            .iter()
            .filter(|l| l.swa)
            .flat_map(|l| [&l.k, &l.v].map(|t| (t, l.slots, t.byte_len() / l.slots)))
    }

    fn ring_snapshot(&self, pos: usize) -> Gemma4GraphSnapshot {
        let mut tensors = Vec::new();
        for (ring, slots, per_slot) in self.rings() {
            let mut buf = vec![0u8; self.window * per_slot];
            let plan = Ring { window: self.window, slots };
            for (live, packed, bytes) in plan.transfers(pos, per_slot) {
                copy_gpu_to_host_at(ring, live, &mut buf, packed, bytes);
            }
            tensors.push(buf);
        }
        let h_last_len = self.h_last.byte_len();
        let mut h_last = vec![0u8; h_last_len];
        copy_gpu_to_host_at(&self.h_last, 0, &mut h_last, 0, h_last_len);
        Gemma4GraphSnapshot { window: self.window, pos, tensors, h_last }
    }

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    /// Resets the state to position 0.
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.verified_end = 0;
        self.spec = None;
        self.last_drafts.clear();
        Ok(())
    }

    /// Clamps the state back to `pos`. Sliding-window rings only retain the
    /// most recent `window` positions, so callers rewinding past evicted rows
    /// should use [`Self::snapshot`] / [`Self::restore`] instead.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
        self.verified_end = self.verified_end.min(self.pos);
    }

    /// Rewinds the state to `pos` (failing if `pos > self.pos`).
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        self.verified_end = pos;
        Ok(())
    }

    /// Grows global KV caches (doubling up to `max_capacity`) so at least
    /// `tokens` positions fit.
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
            "a session of {tokens} tokens exceeds the {} rows this model serves",
            self.max_capacity
        );
        let capacity =
            tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        for l in &mut self.layers {
            if l.swa {
                continue;
            }
            let per_tok_k = l.k.numel() / l.slots;
            let nk = Tensor::zeros(ctx, &[capacity * per_tok_k], DType::F16)?;
            host_copy(&l.k, &nk, self.pos * per_tok_k * 2);
            let per_tok_v = l.v.numel() / l.slots;
            let nv = Tensor::zeros(ctx, &[capacity * per_tok_v], DType::F16)?;
            host_copy(&l.v, &nv, self.pos * per_tok_v * 2);
            *l = LayerCache { k: nk, v: nv, slots: capacity, swa: false };
        }
        self.capacity = capacity;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.k.byte_len() + l.v.byte_len()).sum::<usize>()
            + self.h_last.byte_len()
    }

    /// Captures a snapshot of all sliding-window rings and `h_last` at `self.pos`.
    pub(crate) fn snapshot(&self, _ctx: &MetalContext) -> Result<Gemma4GraphSnapshot> {
        Ok(self.ring_snapshot(self.pos))
    }

    /// Captures a snapshot at an earlier `pos` if all sliding-window rings
    /// still retain its full window.
    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        pos: usize,
        fed_from: usize,
    ) -> Result<Option<Gemma4GraphSnapshot>> {
        let held = self.rings().all(|(_, slots, _)| {
            Ring { window: self.window, slots }.holds(
                self.pos,
                fed_from,
                pos,
                self.verified_end.saturating_sub(self.pos),
            )
        });
        Ok(held.then(|| self.ring_snapshot(pos)))
    }

    /// Whether [`Self::snapshot_at`] can reconstruct historical windows.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        true
    }

    /// Restores the sliding-window rings, `h_last`, and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &Gemma4GraphSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot pos {} past state capacity {}",
            snapshot.pos,
            self.capacity
        );
        ensure!(
            snapshot.h_last.len() == self.h_last.byte_len(),
            "snapshot h_last len {} != expected {}",
            snapshot.h_last.len(),
            self.h_last.byte_len()
        );
        let rings: Vec<_> = self.rings().collect();
        ensure!(
            rings.len() == snapshot.tensors.len(),
            "snapshot ring count {} != expected {}",
            snapshot.tensors.len(),
            rings.len()
        );
        for ((ring, slots, per_slot), src) in rings.into_iter().zip(&snapshot.tensors) {
            ensure!(
                src.len() == self.window * per_slot,
                "snapshot ring len {} != expected {}",
                src.len(),
                self.window * per_slot
            );
            let plan = Ring { window: self.window, slots };
            for (live, packed, bytes) in plan.transfers(snapshot.pos, per_slot) {
                copy_host_to_gpu_at(src, packed, ring, live, bytes);
            }
        }
        copy_host_to_gpu_at(
            &snapshot.h_last,
            0,
            &self.h_last,
            0,
            self.h_last.byte_len(),
        );
        self.pos = snapshot.pos;
        self.verified_end = snapshot.pos;
        self.spec = None;
        self.last_drafts.clear();
        Ok(())
    }

    /// Disk serialization layout of the live sliding-window rings and `h_last`.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        let mut out = checkpoint::layout(self.pos, []);
        for (t, slots, _) in self.rings() {
            checkpoint::push_ring(
                &mut out,
                t,
                self.pos,
                Ring { window: self.window, slots },
            );
        }
        out.push(Segment::tensor(&self.h_last));
        Ok(out)
    }

    /// Visits global-layer KV prefix rows for disk session tier persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        for l in self.layers.iter().filter(|l| !l.swa) {
            for t in [&l.k, &l.v] {
                visitor.rows(t, 0, tokens, written - tokens, t.numel() / l.slots)?;
            }
        }
        Ok(())
    }

    /// Copies the first `tokens` global KV rows from `from` into `self`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if src.swa {
                continue;
            }
            host_copy(&src.k, &dst.k, tokens * (src.k.numel() / src.slots) * 2);
            host_copy(&src.v, &dst.v, tokens * (src.v.numel() / src.slots) * 2);
        }
        Ok(())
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

struct PleScratch {
    tok: Tensor,
    proj: Tensor,
    ple: Tensor,
    g: Tensor,
    p: Tensor,
}

/// Reusable per-step intermediates for up to `rows` prefill rows and
/// `verify_rows` exact-GEMV rows.
pub(crate) struct Gemma4GraphScratch {
    rows: usize,
    verify_rows: usize,
    pub(crate) tokens: Tensor,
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
    pub(crate) logits: Tensor,
    pub(crate) logits_last: Tensor,
    pub(crate) sampler: SamplerScratch,
    pub(crate) session_samplers: Vec<SamplerScratch>,
    pub(crate) next_token: Tensor,
    pub(crate) draws: Tensor,
    /// External `ContextCopy` drafts staged by `set_copy_draft_dists`.
    pub(crate) copy_drafts: Vec<u32>,
    vocab: usize,
}

impl Gemma4GraphScratch {
    /// Allocates scratch sized for `exec` and states up to `capacity` tokens.
    #[allow(dead_code)]
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Gemma4GraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let rows = exec.prefill_rows.max(exec.verify_max_rows);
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
        let logits = f(verify_rows * cfg.vocab)?;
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
            logits_last: logits.view(0, &[cfg.vocab])?,
            tokens: Tensor::zeros(ctx, &[m], DType::U32)?,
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
            logits,
            sampler: SamplerScratch::new(ctx, cfg.vocab)?,
            session_samplers: Vec::new(),
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            draws: Tensor::zeros(ctx, &[verify_rows], DType::U32)?,
            copy_drafts: Vec::new(),
            vocab: cfg.vocab,
        })
    }

    /// Grows exact-GEMV and readback buffers to [`k::GEMV_MAX_ROWS_WIDE`] for
    /// multi-session packed batches.
    pub(crate) fn reserve_packed_rows(&mut self, ctx: &MetalContext) -> Result<()> {
        let width = k::GEMV_MAX_ROWS_WIDE;
        let old = self.draws.numel();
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
        grow(&mut self.logits)?;
        self.logits_last = self.logits.view(0, &[self.vocab])?;
        grow(&mut self.draws)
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
    pub(crate) fn packed_rows_at(&self, cfg: &Config, end: usize) -> usize {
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
        self.draws.numel().min(self.partial.numel() / stride)
    }

    /// Stages token IDs into `self.tokens`.
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        ensure!(
            tokens.len() <= self.rows,
            "run of {} tokens exceeds scratch rows {}",
            tokens.len(),
            self.rows
        );
        check_tokens(tokens, self.vocab)?;
        write_u32s(&self.tokens, tokens)
    }

    /// View of row `row` in `h` (`[hidden]` F32).
    pub(crate) fn h_row(&self, row: usize, hidden: usize) -> Result<Tensor> {
        self.h.view(row * hidden, &[hidden])
    }

    /// The active sampler scratch.
    #[allow(dead_code)]
    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.sampler
    }

    /// Resets penalty counts on the active sampler.
    pub(crate) fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}

/// Scratch wrapper implementing [`rows::BatchScratch`] for continuous batching
/// through [`rows::DeviceGraph`].
pub(crate) struct Gemma4GraphBatchScratch {
    pub(crate) scratch: Gemma4GraphScratch,
}

impl Gemma4GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Gemma4GraphExec,
        capacity: usize,
    ) -> Result<Self> {
        Ok(Self { scratch: exec.new_scratch(ctx, capacity)? })
    }

    /// Shared I/O buffers used by [`rows::DeviceGraph`].
    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.scratch.tokens,
            logits: &self.scratch.logits,
            draws: &self.scratch.draws,
        }
    }

    /// Returns the persistent sampler for batch slot `slot`, if allocated.
    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.scratch.session_samplers.get(slot)
    }

    /// Ensures `slots` persistent session samplers exist (and reserves packed
    /// GEMV buffers when batching more than one slot).
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        exec: &Gemma4GraphExec,
        slots: usize,
    ) -> Result<()> {
        if slots > 1 && exec.max_batch_rows() > 1 {
            self.scratch.reserve_packed_rows(ctx)?;
        }
        scheduling::resize_slots(&mut self.scratch.session_samplers, slots, || {
            SamplerScratch::new(ctx, exec.cfg.vocab)
        })
    }

    /// Moves sampler penalty counts between the engine slot and a batch slot.
    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        exec: &Gemma4GraphExec,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        if let CountsSlot::Batch(i) = to
            && self.scratch.session_samplers.get(i).is_none()
            && i < exec.max_batch_rows()
        {
            self.resize_session_slots(ctx, exec, i + 1)?;
        }
        scheduling::swap_session_sampler(
            &mut self.scratch.sampler,
            &mut self.scratch.session_samplers,
            from,
            to,
        )
    }
}

impl rows::BatchScratch for Gemma4GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        Gemma4GraphBatchScratch::buffers(self)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        Gemma4GraphBatchScratch::sampler_at(self, slot)
    }
}
