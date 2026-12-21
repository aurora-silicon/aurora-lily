//! Standalone Graph IR execution engine for DeepSeek V4 Flash
//! (`deepseek4` / `deepseek_v4`, GGUF and oMLX).
//!
//! This module drives Lily's native DeepSeek V4, GLM 5.3, and Inkling 2
//! Vulkan/Metal kernels directly from a validated [`ModelGraphSpec`] and
//! [`crate::deepseek4::config::Config`] metadata, with zero dependency on
//! `crate::deepseek4::Ds4Model` or `crate::deepseek4::engine`.
//!
//! All fast paths from the dedicated DeepSeek V4 backend are preserved verbatim
//! for both M5 Max and M4:
//! - F32 activations and 4-stream manifold-constrained hyper-connections
//!   (`glm53::hc_post_mix`, `glm53::hc_pre2`, `deepseek4::out_collapse`).
//! - MLA attention with compressed KV and indexer rings (`comp_pool`,
//!   `comp_ring`, `kv_store`, `indexer_q`, `indexer_scores`, `topk`,
//!   `attend_fused_with`, overlapped `ring_store`) and the separate 8-call
//!   `glm53::gemm_bx_with` loop for `out_a` during prefill.
//! - Routed MoE (`deepseek4::router`, `x_f16_iq2` + `glm53::moe_gate_up_xh`,
//!   `glm53::moe_grouped_tiles(..., MoeTiles::R64)` prefill, `glm53::moe_down`,
//!   and OCP MXFP4 via `inkling2::moe_proj` + `inkling2::moe_down_sum`), plus
//!   `glm53::GemvMode::R2` (`sets_chunked`) and `glm53::gemm_bx`.
//! - [`PREFILL_CHUNK`] = 4096 with 1-layer-per-pass pipelining (at most 2
//!   passes in flight) and a 4-cut pass schedule for synchronous decode/verify.
//! - Continuous batching via [`crate::engine::rows::{BatchScratch, Layout}`],
//!   ring persistence matching `deepseek4` checkpoints (with `-mu{}-m8{}`
//!   identity gating on Linux), and memory accounting helpers.

use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
use rayon::prelude::*;

use crate::deepseek4::config::Config;
use crate::deepseek4::tokenizer;
use crate::engine::cache::{Ring, clone_tensor, host_copy};
use crate::engine::{
    CountsSlot, PrefixVisitor, Segment, checkpoint, expect_layout_end, rows, scheduling,
};
use crate::gguf::{GgmlType, Gguf, Mapped};
use crate::glm53::mlx::{MlxReader, dir_checkpoint_id, quant_spec, read_raw_bytes};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::kernels::deepseek4::{self as d, CompRows, CompressorGpu};
use crate::kernels::glm53::{
    self as k, GemmLayout, GemvLayout, GemvMode, MoeGroupScratch, MoeTiles, QWeight,
};
use crate::kernels::inkling2;
use crate::kernels::projection::{gemv_with_chunked, row_chunks};
use crate::kernels::sample::SamplerScratch;
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};

/// GGUF architecture name for DeepSeek V4 Flash.
const DS4_ARCH: &str = crate::deepseek4::config::ARCH;

/// HuggingFace / oMLX `model_type` name for DeepSeek V4 Flash.
const DS4_MLX_ARCH: &str = "deepseek_v4";

/// Prompt prefill chunk size. 4096 rows amortize routed-expert weight decoding
/// across twice as many tokens per layer as 2048.
pub(crate) const PREFILL_CHUNK: usize = 4096;

/// Exact f32 GEMV / attention row ceiling for decode, verification, and packed
/// batches.
pub(crate) const EXACT_ROWS: usize = 8;

/// Maximum verify row ceiling supported by exact scratch allocations.
pub(crate) const WIDE_VERIFY_ROWS: usize = 16;

/// Indexer top-k selection width (`indexer_top_k`).
pub(crate) const TOP_K: usize = 512;

/// Bytes per GGML `block_mxfp4` (1 UE8M0 scale byte + 16 nibble bytes for 32
/// elements).
const MXFP4_BLOCK_BYTES: usize = 17;

/// Fails if any token id is outside the model vocabulary.
fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

/// Writes `words` to the prefix of a U32 GPU tensor and zeroes the tail.
fn write_words(t: &Tensor, words: &[u32]) -> Result<()> {
    ensure!(t.dtype() == DType::U32, "staging words into a {:?} tensor", t.dtype());
    ensure!(
        words.len() <= t.numel(),
        "{} words do not fit a tensor of {}",
        words.len(),
        t.numel()
    );
    let mut all = vec![0u32; t.numel()];
    all[..words.len()].copy_from_slice(words);
    t.write_bytes(bytemuck::cast_slice(&all))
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

/// Loads an F16 tensor view of a mapped F16 weight (compressor position bias).
fn f16_view_checked(
    mapped: &Mapped,
    name: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let (buf, at, t) = mapped.get(name)?;
    ensure!(t.ty == GgmlType::F16, "{name} is {:?}, expected F16", t.ty);
    ensure!(at % 2 == 0, "{name} is not 2-byte aligned in its mapping");
    let n = t.row_len() * t.rows();
    ensure!(n == expected_len, "{name} has {n} elements, expected {expected_len}");
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 2], DType::F16)?;
    whole.view(at / 2, &[n])
}

/// Checks that every hash layer's `tid2eid` row indexes valid experts
/// `0..cfg.n_expert`.
fn validate_hash_table(gguf: &Gguf, name: &str, cfg: &Config) -> Result<()> {
    let info = gguf.require(name)?;
    let ids = gguf.read_rows_i32(info, 0..cfg.vocab)?;
    if let Some((i, &e)) = ids
        .iter()
        .enumerate()
        .find(|&(_, &e)| usize::try_from(e).map_or(true, |idx| idx >= cfg.n_expert))
    {
        bail!(
            "{name}: token {} names expert {e}, outside 0..{}",
            i / cfg.n_expert_used,
            cfg.n_expert
        );
    }
    Ok(())
}

/// Whether layers whose routed gate weights are of these types need the
/// grouped MoE's separate gate and up route (anything other than IQ2_XXS,
/// which uses the fused GEMM).
fn separate_gate_up(gate_types: impl IntoIterator<Item = GgmlType>) -> bool {
    gate_types.into_iter().any(|t| t != GgmlType::Iq2Xxs)
}

/// Allocates grouped routed-expert scratch: compact fused layout for IQ2_XXS,
/// or separate gate/up buffers for Q2_K / MXFP4.
fn moe_group_scratch(
    ctx: &MetalContext,
    rows: usize,
    (used, e, ff, h): (usize, usize, usize, usize),
    separate: bool,
) -> Result<MoeGroupScratch> {
    if separate {
        MoeGroupScratch::new(ctx, rows * used, e, ff, h)
    } else {
        MoeGroupScratch::fused(ctx, rows, used, e, ff, h)
    }
}

/// Builds the plain and YaRN RoPE tables for positions `0..n`.
fn rope_tables(ctx: &MetalContext, cfg: &Config, n: usize) -> Result<(Tensor, Tensor)> {
    let plain = d::rope_table(&cfg.rope(0), 0, n);
    let yarn = d::rope_table(&cfg.rope(2), 0, n);
    Ok((
        Tensor::from_f32(ctx, &plain, &[plain.len()])?,
        Tensor::from_f32(ctx, &yarn, &[yarn.len()])?,
    ))
}

/// Compressor dimensions on layer `il`: attention compressor (when `ratio != 0`)
/// followed by indexer compressor (when `has_indexer`).
fn compressors(cfg: &Config, il: usize) -> impl Iterator<Item = usize> {
    (cfg.ratio(il) != 0)
        .then_some(cfg.head_dim)
        .into_iter()
        .chain(cfg.has_indexer(il).then_some(cfg.indexer_dim))
}

/// Shapes `(slots, width, dtype)` of all snapshot ring tensors in fixed order:
/// raw sliding window followed by each compressor's KV and score rings.
fn ring_shapes(cfg: &Config) -> impl Iterator<Item = (usize, usize, DType)> + '_ {
    (0..cfg.n_layer).flat_map(|il| {
        let lanes = cfg.compress_lanes(il);
        let rows = lanes * cfg.ratio(il);
        std::iter::once((d::WINDOW, d::KV_DIM, DType::F16)).chain(
            compressors(cfg, il)
                .flat_map(move |width| [(rows, lanes * width, DType::F32); 2]),
        )
    })
}

/// Builds disk serialization segments for `pos` and the ordered ring tensors.
fn ring_layout<'a>(
    pos: usize,
    tensors: impl IntoIterator<Item = &'a Tensor>,
) -> Vec<Segment> {
    let mut out = checkpoint::layout(pos, []);
    for t in tensors {
        let slots = t.shape()[0];
        checkpoint::push_ring(&mut out, t, pos, Ring { slots, window: slots });
    }
    out
}

/// Computes the GPU bytes of one session at `capacity` tokens with
/// `checkpoints` snapshots (excluding optional DSpark support bytes).
fn session_size(cfg: &Config, capacity: usize, checkpoints: usize) -> Option<u64> {
    let c = capacity.max(4) as u128;
    let rings: usize =
        ring_shapes(cfg).map(|(rows, width, dtype)| rows * width * dtype.size()).sum();
    let mut bytes = (checkpoints as u128 + 1) * rings as u128;
    bytes += 4 * (PREFILL_CHUNK as u128 * (c / 4 + 1) + 2 * c * cfg.n_rot as u128);
    for il in 0..cfg.n_layer {
        for dim in compressors(cfg, il) {
            bytes += 2 * (c / cfg.ratio(il) as u128 + 1) * dim as u128;
        }
    }
    u64::try_from(bytes).ok()
}

/// Computes the peak GPU bytes of one session growing to `capacity` tokens,
/// adding the temporary score matrix held during `ensure_capacity` (matching
/// `crate::engine::memory::compressed_peak`).
fn session_peak_bytes(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
) -> Option<u64> {
    let live = session_size(cfg, capacity, checkpoints)?;
    let scores = (capacity as u64 / 4 + 1).checked_mul(4 * PREFILL_CHUNK as u64)?;
    live.checked_add(scores)
}

/// Builds the monotonic 4-cut layer ranges covering `0..n_layers` (for
/// `n_layers == 43`: `[0..2, 2..14, 14..28, 28..43]`).
fn four_cut_ranges(n_layers: usize) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::with_capacity(4);
    let mut start = 0usize;
    for end in [2.min(n_layers), n_layers / 3, 2 * n_layers / 3] {
        if end > start && end < n_layers {
            ranges.push(start..end);
            start = end;
        }
    }
    ranges.push(start..n_layers);
    ranges
}

/// Tensor names resolved from one layer's [`ModelGraphSpec`] template, falling
/// back to canonical `blk.{il}.*` names for DeepSeek-specific mHC, MLA,
/// compressor, indexer, and hash-routing tensors not modeled by base `GraphOp`.
struct LayerNames {
    attn_norm: String,
    ffn_norm: String,
    q_a: String,
    q_b: String,
    kv: String,
    out_a: String,
    out_b: String,
    router: String,
    gate_exps: String,
    up_exps: String,
    down_exps: String,
    sh_gate: String,
    sh_up: String,
    sh_down: String,
}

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
        ffn_norm: d("ffn_norm.weight"),
        q_a: d("attn_q_a.weight"),
        q_b: d("attn_q_b.weight"),
        kv: d("attn_kv.weight"),
        out_a: d("attn_output_a.weight"),
        out_b: d("attn_output_b.weight"),
        router: d("ffn_gate_inp.weight"),
        gate_exps: d("ffn_gate_exps.weight"),
        up_exps: d("ffn_up_exps.weight"),
        down_exps: d("ffn_down_exps.weight"),
        sh_gate: d("ffn_gate_shexp.weight"),
        sh_up: d("ffn_up_shexp.weight"),
        sh_down: d("ffn_down_shexp.weight"),
    };

    let exp = |s: &str| expand_layer_template(s, il);
    let mut seen_norm = 0usize;
    for op in ops {
        match op {
            GraphOp::RmsNorm { output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "attn_norm" => names.attn_norm = w,
                    "ffn_norm" => names.ffn_norm = w,
                    _ if seen_norm == 0 => names.attn_norm = w,
                    _ if seen_norm == 1 => names.ffn_norm = w,
                    _ => {}
                }
                seen_norm += 1;
            }
            GraphOp::Linear { output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "q_a" | "qr" => names.q_a = w,
                    "q_b" | "q" => names.q_b = w,
                    "kv" => names.kv = w,
                    "out_a" | "low" => names.out_a = w,
                    "out_b" | "o" | "attn_out" => names.out_b = w,
                    _ => {}
                }
            }
            GraphOp::MoeBlock {
                router_weight,
                gate_weight,
                up_weight,
                down_weight,
                shared_gate_weight,
                shared_up_weight,
                shared_down_weight,
                ..
            } => {
                if !router_weight.is_empty() {
                    names.router = exp(router_weight);
                }
                if !gate_weight.is_empty() {
                    names.gate_exps = exp(gate_weight);
                }
                if !up_weight.is_empty() {
                    names.up_exps = exp(up_weight);
                }
                if !down_weight.is_empty() {
                    names.down_exps = exp(down_weight);
                }
                if let Some(sg) = shared_gate_weight {
                    names.sh_gate = exp(sg);
                }
                if let Some(su) = shared_up_weight {
                    names.sh_up = exp(su);
                }
                if let Some(sd) = shared_down_weight {
                    names.sh_down = exp(sd);
                }
            }
            _ => {}
        }
    }
    Ok(names)
}

/// Repacks MLX MXFP4 sequential-nibble words + UE8M0 scales into GGML
/// `block_mxfp4` split-half layout.
fn repack_mlx_mxfp4_to_ggml(
    words: &[u32],
    scales: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    let blocks = scales.len();
    ensure!(
        words.len() == blocks * 4,
        "MXFP4 words length {} != {} blocks * 4",
        words.len(),
        blocks
    );
    ensure!(
        dst.len() == blocks * MXFP4_BLOCK_BYTES,
        "MXFP4 destination length {} != {} blocks * {MXFP4_BLOCK_BYTES}",
        dst.len(),
        blocks
    );
    dst.par_chunks_exact_mut(MXFP4_BLOCK_BYTES)
        .zip(scales.par_iter())
        .enumerate()
        .for_each(|(b, (out, &e))| {
            let w0 = words[b * 4];
            let w1 = words[b * 4 + 1];
            let w2 = words[b * 4 + 2];
            let w3 = words[b * 4 + 3];
            out[0] = e;
            for j in 0..8 {
                let lo = (w0 >> (j * 4)) & 0xf;
                let hi = (w2 >> (j * 4)) & 0xf;
                out[1 + j] = (lo | (hi << 4)) as u8;
            }
            for j in 0..8 {
                let lo = (w1 >> (j * 4)) & 0xf;
                let hi = (w3 >> (j * 4)) & 0xf;
                out[9 + j] = (lo | (hi << 4)) as u8;
            }
        });
    Ok(())
}

/// Picks the first tensor key prefix in `r` that has `{prefix}{check}`.
fn first_existing(
    r: &MlxReader<'_>,
    candidates: &[String],
    check: &str,
) -> Option<String> {
    candidates.iter().find(|p| r.has(&format!("{p}{check}"))).cloned()
}

/// Reads an optional-`.weight` F32 vector from an MLX checkpoint.
fn tensor_f32_opt_weight(
    r: &mut MlxReader<'_>,
    base: &str,
    expected_len: usize,
) -> Result<Tensor> {
    let w = format!("{base}.weight");
    let name = if r.has(&w) { w } else { base.to_string() };
    r.tensor_f32(&name, Some(expected_len))
}

/// Loads a DeepSeek V4 compressor's weights from an MLX checkpoint.
fn load_mlx_comp(
    r: &mut MlxReader<'_>,
    candidates: &[String],
    hidden: usize,
    lanes: usize,
    dim: usize,
    ratio: usize,
) -> Result<CompW> {
    let w = lanes * dim;
    let check_candidates = [".wkv.weight", ".kv.weight", "_kv.weight"];
    for prefix in candidates {
        if let Some(style) =
            check_candidates.iter().find(|s| r.has(&format!("{prefix}{s}")))
        {
            let (kv_name, gate_name, ape_name, norm_name) = match *style {
                ".wkv.weight" => (
                    format!("{prefix}.wkv"),
                    format!("{prefix}.wgate"),
                    format!("{prefix}.ape"),
                    format!("{prefix}.norm.weight"),
                ),
                ".kv.weight" => (
                    format!("{prefix}.kv"),
                    format!("{prefix}.gate"),
                    format!("{prefix}.ape"),
                    format!("{prefix}.norm.weight"),
                ),
                _ => (
                    format!("{prefix}_kv"),
                    format!("{prefix}_gate"),
                    format!("{prefix}_ape"),
                    format!("{prefix}_norm.weight"),
                ),
            };
            let ape_key = if r.has(&format!("{ape_name}.weight")) {
                format!("{ape_name}.weight")
            } else {
                ape_name
            };
            let norm_key = if r.has(&norm_name) {
                norm_name
            } else {
                norm_name.trim_end_matches(".weight").to_string()
            };
            return Ok(CompW {
                kv: r.qweight(&kv_name, hidden, w)?,
                gate: r.qweight(&gate_name, hidden, w)?,
                ape: r.tensor_f16(&ape_key, ratio * w)?,
                norm: r.tensor_f32(&norm_key, Some(dim))?,
            });
        }
    }
    bail!("cannot find compressor tensors under any of {candidates:?}")
}

/// Loads a routed MoE stack from MLX, repacking OCP MXFP4 into GGML
/// `block_mxfp4` when scale-only U32/U8 tensors are detected.
fn load_mlx_switch_mlp(
    r: &mut MlxReader<'_>,
    base: &str,
    expected_cols: usize,
    expected_rows: usize,
) -> Result<QWeight> {
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.scales");
    let b_name = format!("{base}.biases");
    if r.has(&s_name) && !r.has(&b_name) {
        let wm = r.meta(&w_name)?;
        let sm = r.meta(&s_name)?;
        let w_last = *wm.shape.last().context("empty weight shape")?;
        let s_last = *sm.shape.last().context("empty scales shape")?;
        let is_mxfp4 = quant_spec(r.cfg_val, base).map(|(_, _, m)| m) == Some("mxfp4")
            || (expected_cols.is_multiple_of(32)
                && w_last == expected_cols / 8
                && s_last == expected_cols / 32);
        if is_mxfp4 {
            ensure!(
                wm.dtype == SafetensorsDType::U32,
                "{w_name}: MXFP4 weight must be U32, got {:?}",
                wm.dtype
            );
            ensure!(
                sm.dtype == SafetensorsDType::U8,
                "{s_name}: MXFP4 scales must be U8, got {:?}",
                sm.dtype
            );
            ensure!(
                expected_cols.is_multiple_of(32),
                "{base}: MXFP4 cols {expected_cols} must be a multiple of 32"
            );
            let w_rows: usize = wm.shape[..wm.shape.len() - 1].iter().product();
            let s_rows: usize = sm.shape[..sm.shape.len() - 1].iter().product();
            ensure!(
                w_rows == expected_rows && s_rows == expected_rows,
                "{base}: MXFP4 rows {w_rows}/{s_rows}, expected {expected_rows}"
            );
            ensure!(
                w_last == expected_cols / 8 && s_last == expected_cols / 32,
                "{base}: MXFP4 shapes {:?} / {:?} do not match cols={expected_cols}",
                wm.shape,
                sm.shape
            );
            let w_raw = r.ckpt.read(&w_name)?;
            let s_raw = r.ckpt.read(&s_name)?;
            let words: Vec<u32> = w_raw
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let total_bytes = expected_rows * (expected_cols / 32) * MXFP4_BLOCK_BYTES;
            let buf = r.ctx.new_buffer(total_bytes)?;
            // SAFETY: freshly allocated shared buffer of exact `total_bytes`.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<u8>(),
                    total_bytes,
                )
            };
            repack_mlx_mxfp4_to_ggml(&words, &s_raw, dst)?;
            r.buffers.push(buf.clone());
            let t = Tensor::from_buffer(buf, &[total_bytes], DType::I8)?;
            return QWeight::new(t, GgmlType::Mxfp4, expected_cols, expected_rows);
        }
    }
    r.qweight(base, expected_cols, expected_rows)
}

/// Loads and validates a hash layer's `tid2eid` table (`I32 [vocab, k]`) from MLX.
fn load_mlx_tid2eid(
    r: &mut MlxReader<'_>,
    base: &str,
    vocab: usize,
    k: usize,
    n_expert: usize,
) -> Result<QWeight> {
    let name = if r.has(&format!("{base}.weight")) {
        format!("{base}.weight")
    } else {
        base.to_string()
    };
    let meta = r.meta(&name)?;
    let numel: usize = meta.shape.iter().product();
    ensure!(numel == vocab * k, "{name}: has {numel} elems, expected {vocab} * {k}");
    let raw = if matches!(meta.dtype, SafetensorsDType::Other(_)) {
        read_raw_bytes(meta)?
    } else {
        r.ckpt.read(&name)?
    };
    let ids: Vec<i32> = match &meta.dtype {
        SafetensorsDType::Other(s) if s == "I32" => raw
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        SafetensorsDType::U32 => raw
            .chunks_exact(4)
            .map(|b| {
                i32::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .context("tid2eid entry exceeds i32")
            })
            .collect::<Result<_>>()?,
        SafetensorsDType::I64 => raw
            .chunks_exact(8)
            .map(|b| {
                i32::try_from(i64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
                .context("tid2eid entry exceeds i32")
            })
            .collect::<Result<_>>()?,
        other => bail!("{name}: unsupported tid2eid dtype {other:?}"),
    };
    if let Some((pos, &e)) = ids
        .iter()
        .enumerate()
        .find(|&(_, &e)| usize::try_from(e).map_or(true, |idx| idx >= n_expert))
    {
        bail!("{name}: token {} names expert {e}, outside 0..{n_expert}", pos / k);
    }
    let t = r.alloc_bytes(bytemuck::cast_slice(&ids), &[vocab * k], DType::U32)?;
    QWeight::new(t, GgmlType::I32, k, vocab)
}

struct HcW {
    fn_w: QWeight,
    scale: Tensor,
    base: Tensor,
}

struct CompW {
    kv: QWeight,
    gate: QWeight,
    ape: Tensor,
    norm: Tensor,
}

struct IndexerW {
    comp: CompW,
    q_b: QWeight,
    proj: QWeight,
}

struct LayerW {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    hc: [HcW; 2],
    q_a: QWeight,
    q_a_norm: Tensor,
    q_b: QWeight,
    kv: QWeight,
    kv_norm: Tensor,
    sinks: Tensor,
    out_a: QWeight,
    out_b: QWeight,
    comp: Option<CompW>,
    indexer: Option<IndexerW>,
    router: QWeight,
    bias: Option<Tensor>,
    hash: Option<QWeight>,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    sh_gate: QWeight,
    sh_up: QWeight,
    sh_down: QWeight,
}

impl LayerW {
    /// Binds each compressor to the session owning its cache. Pooling reads
    /// the old ring before the next dependency level updates it.
    fn compressors<'a>(
        &'a self,
        ls: &'a LayerState,
        b: &Bufs<'a>,
        cfg: &Config,
        il: usize,
    ) -> impl Iterator<Item = (CompressorGpu<'a>, &'a Tensor, &'a Tensor, &'a Tensor)>
    {
        let bind = |c: &'a CompW, s: &'a CompState, indexer| CompressorGpu {
            ape: &c.ape,
            norm: &c.norm,
            ring_kv: &s.ring_kv,
            ring_sc: &s.ring_sc,
            dim: if indexer { cfg.indexer_dim } else { cfg.head_dim },
            ratio: cfg.ratio(il),
            indexer,
        };
        let main = self.comp.as_ref().map(|c| {
            let s = ls.comp.as_ref().expect("compressed layer state");
            (bind(c, s, false), &s.cache, b.ckv, b.csc)
        });
        let index = self.indexer.as_ref().map(|ix| {
            let s = ls.index.as_ref().expect("indexer state");
            (bind(&ix.comp, s, true), &s.cache, b.ikv, b.isc)
        });
        main.into_iter().chain(index)
    }
}

/// Which rows' logits a forward pass computes.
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
    state: &'a Ds4GraphState,
    offset: usize,
    len: usize,
}

impl<'a> ExecRun<'a> {
    fn to_rows_run(&self) -> rows::Run<'a, Ds4GraphState> {
        rows::Run { state: self.state, offset: self.offset, len: self.len }
    }
}

/// Packed run layout shared by `rows::DeviceGraph` and direct encode helpers.
struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
    defer: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Ds4GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            defer: false,
        }
    }

    fn from_rows_layout(layout: &rows::Layout<'a, Ds4GraphState>) -> Self {
        let defer = matches!(layout, rows::Layout::Blocks(_));
        let runs: Vec<ExecRun<'a>> = layout
            .runs()
            .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
            .collect();
        let total_len = layout.len();
        Self { runs, total_len, defer }
    }
}

/// Standalone DeepSeek V4 Flash execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Ds4GraphExec {
    cfg: Config,
    checkpoint_id: String,
    mapped: Option<Mapped>,
    extra_buffers: Vec<Buffer>,
    stop_ids: Vec<u32>,
    layers: Vec<LayerW>,
    embed: QWeight,
    output: QWeight,
    output_norm: Tensor,
    out_hc: HcW,
    prefill_rows: usize,
    verify_max_rows: usize,
    max_seq: usize,
}

impl Ds4GraphExec {
    /// Opens and zero-copy maps a DeepSeek V4 Flash GGUF using the validated
    /// [`ModelGraphSpec`]'s tensor names and dimensions.
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        ensure!(
            spec.arch_family == DS4_ARCH || spec.arch_family == DS4_MLX_ARCH,
            "Ds4GraphExec expected arch_family {DS4_ARCH:?} or {DS4_MLX_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let cfg = Config::from_gguf(gguf)?;
        Self::check_spec_dims(spec, &cfg)?;

        let generation = checkpoint::file_generation(&gguf.path)?;
        let mapped = Mapped::map(ctx, gguf)?;
        let h = cfg.hidden;
        let group_in = cfg.o_group_heads() * cfg.head_dim;

        let embed_name =
            resolve_tensor_name(gguf, &spec.embeddings.embed_tokens, "embed_tokens")?;
        let embed = load_q_checked(&mapped, &embed_name, h, cfg.vocab)?;
        ensure!(
            embed.ty == GgmlType::F16,
            "{embed_name} is {:?}, expected F16",
            embed.ty
        );

        let output_raw = spec.embeddings.lm_head.as_deref().unwrap_or("output.weight");
        let output_name = resolve_tensor_name(gguf, output_raw, "lm_head")?;
        let output = load_q_checked(&mapped, &output_name, h, cfg.vocab)?;

        let output_norm_name =
            resolve_tensor_name(gguf, &spec.embeddings.final_norm, "final_norm")?;
        let output_norm = load_f32_checked(&mapped, &output_norm_name, h)?;

        let out_hc = HcW {
            fn_w: load_q_checked(
                &mapped,
                "output_hc_fn.weight",
                cfg.hc_dim(),
                cfg.n_hc,
            )?,
            scale: load_f32_checked(&mapped, "output_hc_scale.weight", 1)?,
            base: load_f32_checked(&mapped, "output_hc_base.weight", cfg.n_hc)?,
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let names = extract_layer_names(spec, il)?;
            let p = |s: &str| format!("blk.{il}.{s}");
            let load_hc = |kind: &str| -> Result<HcW> {
                Ok(HcW {
                    fn_w: load_q_checked(
                        &mapped,
                        &p(&format!("hc_{kind}_fn.weight")),
                        cfg.hc_dim(),
                        cfg.hc_mix(),
                    )?,
                    scale: load_f32_checked(
                        &mapped,
                        &p(&format!("hc_{kind}_scale.weight")),
                        3,
                    )?,
                    base: load_f32_checked(
                        &mapped,
                        &p(&format!("hc_{kind}_base.weight")),
                        cfg.hc_mix(),
                    )?,
                })
            };
            let load_comp = |prefix: &str, dim: usize| -> Result<CompW> {
                let ratio = cfg.ratio(il);
                let lanes = cfg.compress_lanes(il);
                let w = lanes * dim;
                Ok(CompW {
                    kv: load_q_checked(
                        &mapped,
                        &p(&format!("{prefix}_kv.weight")),
                        h,
                        w,
                    )?,
                    gate: load_q_checked(
                        &mapped,
                        &p(&format!("{prefix}_gate.weight")),
                        h,
                        w,
                    )?,
                    ape: f16_view_checked(
                        &mapped,
                        &p(&format!("{prefix}_ape.weight")),
                        w * ratio,
                    )?,
                    norm: load_f32_checked(
                        &mapped,
                        &p(&format!("{prefix}_norm.weight")),
                        dim,
                    )?,
                })
            };

            let attn_norm_name =
                resolve_tensor_name(gguf, &names.attn_norm, "attn_norm")?;
            let ffn_norm_name = resolve_tensor_name(gguf, &names.ffn_norm, "ffn_norm")?;
            let q_a_name = resolve_tensor_name(gguf, &names.q_a, "attn_q_a")?;
            let q_b_name = resolve_tensor_name(gguf, &names.q_b, "attn_q_b")?;
            let kv_name = resolve_tensor_name(gguf, &names.kv, "attn_kv")?;
            let out_a_name = resolve_tensor_name(gguf, &names.out_a, "attn_output_a")?;
            let out_b_name = resolve_tensor_name(gguf, &names.out_b, "attn_output_b")?;
            let router_name = resolve_tensor_name(gguf, &names.router, "ffn_gate_inp")?;
            let gate_name =
                resolve_tensor_name(gguf, &names.gate_exps, "ffn_gate_exps")?;
            let up_name = resolve_tensor_name(gguf, &names.up_exps, "ffn_up_exps")?;
            let down_name =
                resolve_tensor_name(gguf, &names.down_exps, "ffn_down_exps")?;
            let sh_gate_name =
                resolve_tensor_name(gguf, &names.sh_gate, "ffn_gate_shexp")?;
            let sh_up_name = resolve_tensor_name(gguf, &names.sh_up, "ffn_up_shexp")?;
            let sh_down_name =
                resolve_tensor_name(gguf, &names.sh_down, "ffn_down_shexp")?;

            let is_hash = cfg.is_hash_layer(il);
            let (bias, hash) = if is_hash {
                let hash_name = p("ffn_gate_tid2eid.weight");
                validate_hash_table(gguf, &hash_name, &cfg)?;
                let hw =
                    load_q_checked(&mapped, &hash_name, cfg.n_expert_used, cfg.vocab)?;
                ensure!(
                    hw.ty == GgmlType::I32,
                    "{hash_name} is {:?}, expected I32",
                    hw.ty
                );
                (None, Some(hw))
            } else {
                (
                    Some(load_f32_checked(
                        &mapped,
                        &p("exp_probs_b.bias"),
                        cfg.n_expert,
                    )?),
                    None,
                )
            };

            let gate =
                load_q_checked(&mapped, &gate_name, h, cfg.ff_expert * cfg.n_expert)?;
            let up =
                load_q_checked(&mapped, &up_name, h, cfg.ff_expert * cfg.n_expert)?;
            let down =
                load_q_checked(&mapped, &down_name, cfg.ff_expert, h * cfg.n_expert)?;
            ensure!(
                gate.ty == up.ty,
                "layer {il}: {gate_name} ({:?}) and {up_name} ({:?}) must share type",
                gate.ty,
                up.ty
            );
            ensure!(
                matches!(gate.ty, GgmlType::Iq2Xxs | GgmlType::Q2K),
                "layer {il}: unsupported routed expert type {:?}",
                gate.ty
            );
            ensure!(
                matches!(down.ty, GgmlType::Iq2Xxs | GgmlType::Q2K),
                "layer {il}: unsupported routed down expert type {:?}",
                down.ty
            );

            let comp = (cfg.ratio(il) != 0)
                .then(|| load_comp("attn_compressor", cfg.head_dim))
                .transpose()?;
            let indexer = if cfg.has_indexer(il) {
                Some(IndexerW {
                    comp: load_comp("indexer_compressor", cfg.indexer_dim)?,
                    q_b: load_q_checked(
                        &mapped,
                        &p("indexer.attn_q_b.weight"),
                        cfg.q_lora,
                        cfg.indexer_heads * cfg.indexer_dim,
                    )?,
                    proj: load_q_checked(
                        &mapped,
                        &p("indexer.proj.weight"),
                        h,
                        cfg.indexer_heads,
                    )?,
                })
            } else {
                None
            };

            layers.push(LayerW {
                attn_norm: load_f32_checked(&mapped, &attn_norm_name, h)?,
                ffn_norm: load_f32_checked(&mapped, &ffn_norm_name, h)?,
                hc: [load_hc("attn")?, load_hc("ffn")?],
                q_a: load_q_checked(&mapped, &q_a_name, h, cfg.q_lora)?,
                q_a_norm: load_f32_checked(
                    &mapped,
                    &p("attn_q_a_norm.weight"),
                    cfg.q_lora,
                )?,
                q_b: load_q_checked(&mapped, &q_b_name, cfg.q_lora, cfg.q_dim())?,
                kv: load_q_checked(&mapped, &kv_name, h, cfg.head_dim)?,
                kv_norm: load_f32_checked(
                    &mapped,
                    &p("attn_kv_a_norm.weight"),
                    cfg.head_dim,
                )?,
                sinks: load_f32_checked(&mapped, &p("attn_sinks.weight"), cfg.n_head)?,
                out_a: load_q_checked(
                    &mapped,
                    &out_a_name,
                    group_in,
                    cfg.o_groups * cfg.o_lora,
                )?,
                out_b: load_q_checked(
                    &mapped,
                    &out_b_name,
                    cfg.o_groups * cfg.o_lora,
                    h,
                )?,
                comp,
                indexer,
                router: load_q_checked(&mapped, &router_name, h, cfg.n_expert)?,
                bias,
                hash,
                gate,
                up,
                down,
                sh_gate: load_q_checked(&mapped, &sh_gate_name, h, cfg.ff_expert)?,
                sh_up: load_q_checked(&mapped, &sh_up_name, h, cfg.ff_expert)?,
                sh_down: load_q_checked(&mapped, &sh_down_name, cfg.ff_expert, h)?,
            });
        }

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
        let max_seq = max_seq.max(4).min(cfg.context_length);

        Ok(Self {
            cfg,
            checkpoint_id,
            mapped: Some(mapped),
            extra_buffers: Vec::new(),
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            out_hc,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: EXACT_ROWS,
            max_seq,
        })
    }

    /// Loads an oMLX / MLX safetensors DeepSeek V4 Flash checkpoint directory
    /// using `MlxReader`, repacking OCP MXFP4 routed experts into GGML
    /// `block_mxfp4` at load time.
    pub(crate) fn load_mlx(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        ensure!(
            spec.arch_family == DS4_ARCH || spec.arch_family == DS4_MLX_ARCH,
            "Ds4GraphExec expected arch_family {DS4_ARCH:?} or {DS4_MLX_ARCH:?}, got {:?}",
            spec.arch_family
        );
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let cfg = Config::from_config_json(&cfg_val)?;
        Self::check_spec_dims(spec, &cfg)?;

        let ckpt = Checkpoint::open(dir)?;
        let mut r = MlxReader::new(ctx, &ckpt, &cfg_val);
        let model_prefix = if r.has("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else if r.has("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if r.has("model.embed_tokens.weight") {
            "model."
        } else {
            bail!("cannot find embed_tokens.weight in {}", dir.display());
        };
        let lm_head_base = if r.has("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else if r.has("model.language_model.lm_head.weight") {
            "model.language_model.lm_head"
        } else if r.has("lm_head.weight") {
            "lm_head"
        } else {
            bail!("cannot find lm_head.weight in {}", dir.display());
        };

        let h = cfg.hidden;
        let embed = r.qweight(&format!("{model_prefix}embed_tokens"), h, cfg.vocab)?;
        ensure!(
            embed.mlx.is_some() || embed.ty == GgmlType::F16,
            "DeepSeek V4 MLX checkpoint embed_tokens must be MLX-quantized or F16 (got {:?})",
            embed.ty
        );
        let output = r.qweight(lm_head_base, h, cfg.vocab)?;
        let output_norm =
            r.tensor_f32(&format!("{model_prefix}norm.weight"), Some(h))?;
        let hc_head_prefix = format!("{model_prefix}hc_head");
        let out_hc = HcW {
            fn_w: r.hc_fn(&format!("{hc_head_prefix}.fn"), cfg.hc_dim(), cfg.n_hc)?,
            scale: r.hc_vec(&format!("{hc_head_prefix}.scale"), 1)?,
            base: r.hc_vec(&format!("{hc_head_prefix}.base"), cfg.n_hc)?,
        };

        let group_in = cfg.o_group_heads() * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("{model_prefix}layers.{il}.");
            let attn_norm_name = if r.has(&format!("{p}attn_norm.weight")) {
                format!("{p}attn_norm.weight")
            } else {
                format!("{p}input_layernorm.weight")
            };
            let ffn_norm_name = if r.has(&format!("{p}ffn_norm.weight")) {
                format!("{p}ffn_norm.weight")
            } else {
                format!("{p}post_attention_layernorm.weight")
            };
            let attn_norm = r.tensor_f32(&attn_norm_name, Some(h))?;
            let ffn_norm = r.tensor_f32(&ffn_norm_name, Some(h))?;

            let side = |r: &mut MlxReader<'_>, kind: &str| -> Result<HcW> {
                let hp = format!("{p}{kind}_hc");
                Ok(HcW {
                    fn_w: r.hc_fn(&format!("{hp}.fn"), cfg.hc_dim(), cfg.hc_mix())?,
                    scale: r.hc_vec(&format!("{hp}.scale"), 3)?,
                    base: r.hc_vec(&format!("{hp}.base"), cfg.hc_mix())?,
                })
            };
            let hc = [side(&mut r, "attn")?, side(&mut r, "ffn")?];

            let ap = format!("{p}attn");
            let q_a_norm_name = first_existing(
                &r,
                &[
                    format!("{ap}.q_norm"),
                    format!("{ap}.q_a_norm"),
                    format!("{ap}.q_a_layernorm"),
                ],
                ".weight",
            )
            .with_context(|| format!("layer {il}: missing q_norm"))?;
            let kv_norm_name = first_existing(
                &r,
                &[
                    format!("{ap}.kv_norm"),
                    format!("{ap}.kv_a_norm"),
                    format!("{ap}.kv_a_layernorm"),
                ],
                ".weight",
            )
            .with_context(|| format!("layer {il}: missing kv_norm"))?;
            let sinks_base = if r.has(&format!("{ap}.sinks"))
                || r.has(&format!("{ap}.sinks.weight"))
            {
                format!("{ap}.sinks")
            } else {
                format!("{ap}.attn_sinks")
            };

            let comp = if cfg.ratio(il) != 0 {
                Some(load_mlx_comp(
                    &mut r,
                    &[
                        format!("{ap}.compressor"),
                        format!("{ap}.attn_compressor"),
                        format!("{ap}.kv_compressor"),
                    ],
                    h,
                    cfg.compress_lanes(il),
                    cfg.head_dim,
                    cfg.ratio(il),
                )?)
            } else {
                None
            };
            let indexer = if cfg.has_indexer(il) {
                let ix = format!("{ap}.indexer");
                let proj_base = if r.has(&format!("{ix}.weights_proj.weight")) {
                    format!("{ix}.weights_proj")
                } else {
                    format!("{ix}.proj")
                };
                Some(IndexerW {
                    comp: load_mlx_comp(
                        &mut r,
                        &[
                            format!("{ix}.compressor"),
                            format!("{ap}.indexer_compressor"),
                        ],
                        h,
                        cfg.compress_lanes(il),
                        cfg.indexer_dim,
                        cfg.ratio(il),
                    )?,
                    q_b: r.qweight(
                        &format!("{ix}.wq_b"),
                        cfg.q_lora,
                        cfg.indexer_heads * cfg.indexer_dim,
                    )?,
                    proj: r.qweight(&proj_base, h, cfg.indexer_heads)?,
                })
            } else {
                None
            };

            let fp = format!("{p}ffn");
            let is_hash = cfg.is_hash_layer(il);
            let bias = if !is_hash {
                Some(r.tensor_f32(
                    &format!("{fp}.gate.e_score_correction_bias"),
                    Some(cfg.n_expert),
                )?)
            } else {
                None
            };
            let hash = if is_hash {
                Some(load_mlx_tid2eid(
                    &mut r,
                    &format!("{fp}.gate.tid2eid"),
                    cfg.vocab,
                    cfg.n_expert_used,
                    cfg.n_expert,
                )?)
            } else {
                None
            };

            let gate = load_mlx_switch_mlp(
                &mut r,
                &format!("{fp}.switch_mlp.gate_proj"),
                h,
                cfg.n_expert * cfg.ff_expert,
            )?;
            let up = load_mlx_switch_mlp(
                &mut r,
                &format!("{fp}.switch_mlp.up_proj"),
                h,
                cfg.n_expert * cfg.ff_expert,
            )?;
            let down = load_mlx_switch_mlp(
                &mut r,
                &format!("{fp}.switch_mlp.down_proj"),
                cfg.ff_expert,
                cfg.n_expert * h,
            )?;
            let all_mlx = gate.mlx.is_some() && up.mlx.is_some() && down.mlx.is_some();
            let all_mxfp4 = gate.mlx.is_none()
                && up.mlx.is_none()
                && down.mlx.is_none()
                && gate.ty == GgmlType::Mxfp4
                && up.ty == GgmlType::Mxfp4
                && down.ty == GgmlType::Mxfp4;
            ensure!(
                all_mlx || all_mxfp4,
                "layer {il}: switch_mlp gate/up/down must all be MLX-quantized or all MXFP4"
            );

            layers.push(LayerW {
                attn_norm,
                ffn_norm,
                hc,
                q_a: r.qweight(&format!("{ap}.wq_a"), h, cfg.q_lora)?,
                q_a_norm: r
                    .tensor_f32(&format!("{q_a_norm_name}.weight"), Some(cfg.q_lora))?,
                q_b: r.qweight(&format!("{ap}.wq_b"), cfg.q_lora, cfg.q_dim())?,
                kv: r.qweight(&format!("{ap}.wkv"), h, cfg.head_dim)?,
                kv_norm: r.tensor_f32(
                    &format!("{kv_norm_name}.weight"),
                    Some(cfg.head_dim),
                )?,
                sinks: tensor_f32_opt_weight(&mut r, &sinks_base, cfg.n_head)?,
                out_a: r.qweight(
                    &format!("{ap}.wo_a"),
                    group_in,
                    cfg.o_groups * cfg.o_lora,
                )?,
                out_b: r.qweight(
                    &format!("{ap}.wo_b"),
                    cfg.o_groups * cfg.o_lora,
                    h,
                )?,
                comp,
                indexer,
                router: r.qweight(&format!("{fp}.gate"), h, cfg.n_expert)?,
                bias,
                hash,
                gate,
                up,
                down,
                sh_gate: r.qweight(
                    &format!("{fp}.shared_experts.gate_proj"),
                    h,
                    cfg.ff_expert,
                )?,
                sh_up: r.qweight(
                    &format!("{fp}.shared_experts.up_proj"),
                    h,
                    cfg.ff_expert,
                )?,
                sh_down: r.qweight(
                    &format!("{fp}.shared_experts.down_proj"),
                    cfg.ff_expert,
                    h,
                )?,
            });
        }

        let checkpoint_id = dir_checkpoint_id(dir, &cfg_bytes)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());

        let stop_ids = tokenizer::stop_ids_from_dir(dir, &cfg);
        let max_seq = max_seq.max(4).min(cfg.context_length);

        Ok(Self {
            cfg,
            checkpoint_id,
            mapped: None,
            extra_buffers: r.buffers,
            stop_ids,
            layers,
            embed,
            output,
            output_norm,
            out_hc,
            prefill_rows: PREFILL_CHUNK,
            verify_max_rows: EXACT_ROWS,
            max_seq,
        })
    }

    fn check_spec_dims(spec: &ModelGraphSpec, cfg: &Config) -> Result<()> {
        ensure!(
            spec.dims.num_layers == cfg.n_layer
                && spec.layer_schedule.len() == cfg.n_layer,
            "spec layer count ({} / schedule {}) does not match config {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.n_layer
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden && spec.dims.vocab_size == cfg.vocab,
            "spec dims (hidden={}, vocab={}) do not match config (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden,
            cfg.vocab
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.n_head,
            "spec num_attention_heads {} does not match config {}",
            spec.dims.num_attention_heads,
            cfg.n_head
        );
        Ok(())
    }

    /// Model configuration parsed from the checkpoint.
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// Maximum sequence length served by this executor.
    pub(crate) fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Maximum exact-GEMV / verify row count.
    #[allow(dead_code)]
    pub(crate) fn verify_max_rows(&self) -> usize {
        self.verify_max_rows
    }

    /// Maximum rows allowed in a continuous-batching pass.
    pub(crate) fn max_batch_rows(&self) -> usize {
        self.verify_max_rows.min(scheduling::DEFAULT_MAX_BATCH)
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Ds4GraphState> {
        let max_capacity = self.max_seq;
        let cap = capacity.max(4).min(max_capacity);
        Ds4GraphState::new(ctx, &self.cfg, cap, max_capacity)
    }

    /// Allocates reusable scratch buffers for up to [`PREFILL_CHUNK`] prompt
    /// rows and [`EXACT_ROWS`] exact-GEMV / verify rows.
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        _capacity: usize,
    ) -> Result<Ds4GraphScratch> {
        Ds4GraphScratch::new(ctx, self)
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Ds4GraphBatchScratch> {
        Ds4GraphBatchScratch::new(ctx, self, capacity)
    }

    /// Borrowed references to every mapped or uploaded GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        match &self.mapped {
            Some(m) => m.buffers.iter().map(Rc::as_ref).collect(),
            None => self.extra_buffers.iter().map(Rc::as_ref).collect(),
        }
    }

    /// Owned `Rc` handles to every mapped or uploaded GPU weight buffer (for
    /// `MemoryPolicy::weight_buffers`).
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        match &self.mapped {
            Some(m) => m.buffers(),
            None => self.extra_buffers.clone(),
        }
    }

    /// Compressed F16 KV and indexer cache bytes added per token.
    pub(crate) fn bytes_per_token(&self) -> usize {
        (0..self.cfg.n_layer)
            .map(|il| match self.cfg.ratio(il) {
                0 => 0,
                r => {
                    self.cfg.head_dim * 2 / r
                        + if self.cfg.has_indexer(il) {
                            self.cfg.indexer_dim * 2 / r
                        } else {
                            0
                        }
                }
            })
            .sum()
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// snapshots.
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        session_size(&self.cfg, capacity, checkpoints).unwrap_or(0) as usize
    }

    /// Peak GPU bytes while a session grows to `capacity` tokens with
    /// `checkpoints` snapshots.
    #[allow(dead_code)]
    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        session_peak_bytes(&self.cfg, capacity, checkpoints).unwrap_or(0) as usize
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
        let Some(capacity) =
            max_seq.max(64).checked_next_multiple_of(4).and_then(|c| c.checked_mul(2))
        else {
            return 0;
        };
        session_peak_bytes(&self.cfg, capacity, checkpoints)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(0)
    }

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// execution policy (matching `deepseek4::engine`).
    pub(crate) fn persistence_format(&self) -> String {
        checkpoint::tag(
            "deepseek4",
            &self.checkpoint_id,
            (self.prefill_rows, self.verify_max_rows),
        )
    }

    /// Reads a serialized [`Ds4GraphSnapshot`] from `r`, validating position
    /// bounds and trailing EOF against this model's ring geometry.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Ds4GraphSnapshot> {
        let pos = checkpoint::read_position(r, self.cfg.context_length)?;
        let tensors = ring_shapes(&self.cfg)
            .map(|(slots, width, dtype)| {
                checkpoint::read_ring(
                    ctx,
                    r,
                    pos,
                    Ring { slots, window: slots },
                    width,
                    dtype,
                )
            })
            .collect::<Result<_>>()?;
        expect_layout_end(r, "DeepSeek4 graph snapshot")?;
        Ok(Ds4GraphSnapshot { pos, tensors })
    }

    /// Feeds prompt `tokens` in chunks of [`PREFILL_CHUNK`] (using 1-layer
    /// prefill pass pipelining with at most 2 passes in flight). Returns the
    /// last row's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty DeepSeek 4 graph prefill");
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
        state: &mut Ds4GraphState,
        scratch: &mut Ds4GraphScratch,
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
    /// returning the open [`ComputePass`] so callers can append GPU sampling
    /// before ending/committing.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Ds4GraphState,
        scratch: &Ds4GraphScratch,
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
        let pass = ctx.begin_concurrent()?;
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
        state: &Ds4GraphState,
        scratch: &Ds4GraphScratch,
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
        batch_scratch: &Ds4GraphBatchScratch,
        layout: rows::Layout<'_, Ds4GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs,
    /// allowing enum-wrapped [`rows::DeviceGraph`] callers to dispatch without
    /// rebuilding a slice of typed `BatchRow`s.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Ds4GraphBatchScratch,
        runs: Vec<(&Ds4GraphState, usize, usize)>,
        total_len: usize,
        defer: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            defer,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Commits a deferred verify run's accepted prefix from `scratch.verify`
    /// into `state`'s raw and compressor rings at `pos0`.
    #[allow(dead_code)]
    pub(crate) fn commit_rows(
        &self,
        ctx: &MetalContext,
        state: &mut Ds4GraphState,
        scratch: &Ds4GraphScratch,
        pos0: usize,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let run = rows::Run { state: &*state, offset, len: rows };
        let pass = ctx.begin_concurrent()?;
        for (il, l) in self.layers.iter().enumerate() {
            let ls = &state.layers[il];
            let b = scratch.verify[il].bufs();
            let kv = run.packed(b.kv_run, cfg.head_dim)?;
            d::ring_store(ctx, &pass, &kv, &ls.ring, pos0, rows)?;
            for (cg, _, ckv, gate) in l.compressors(ls, &b, cfg, il) {
                let ckv = run.packed(ckv, cg.width())?;
                let gate = run.packed(gate, cg.width())?;
                d::comp_ring(ctx, &pass, &cg, &ckv, &gate, pos0, rows)?;
            }
        }
        pass.commit_wait()
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Ds4GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        for run in &exec_layout.runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched DeepSeek step exceeds session cache capacity"
            );
        }
        let pass = ctx.begin_concurrent()?;
        pass.set_label("deepseek4 graph batch");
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

    /// Runs `m` rows staged in `sc.tokens` without advancing `st.pos`.
    /// Small decode/verify runs (`m <= sc.verify_rows`) use a 4-cut pass
    /// schedule; prompt runs (`m > sc.verify_rows`) pipeline 1 layer per pass
    /// with at most 2 passes in flight.
    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &self,
        ctx: &MetalContext,
        st: &Ds4GraphState,
        sc: &Ds4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
        tail: impl FnOnce(&ComputePass<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(st.pos + m <= st.capacity, "DeepSeek step exceeds cache capacity");
        let n = self.cfg.n_layer;
        let layout = ExecLayout::sequence(st, m);
        if m <= sc.verify_rows {
            let ranges = four_cut_ranges(n);
            let mut pending: Vec<PendingPass<'_>> =
                Vec::with_capacity(ranges.len().saturating_sub(1));
            let last_idx = ranges.len() - 1;
            let mut tail = Some(tail);
            for (idx, range) in ranges.into_iter().enumerate() {
                let pass = ctx.begin_concurrent()?;
                self.encode_rows(
                    ctx, &pass, &layout, sc, &sc.tokens, logits, out_logits, range,
                )?;
                if idx == last_idx {
                    if let Some(f) = tail.take() {
                        f(&pass)?;
                    }
                    let res = pass.commit_wait();
                    for p in pending {
                        p.wait()?;
                    }
                    return res;
                }
                pending.push(pass.commit()?);
            }
            return Ok(());
        }
        let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
        let mut tail = Some(tail);
        for il in 0..n {
            let pass = ctx.begin_concurrent()?;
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
                pass.commit_wait()?;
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
        sc: &Ds4GraphScratch,
        tokens: &Tensor,
        logits: Logits,
        out_logits: Option<&Tensor>,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        ensure!((1..=PREFILL_CHUNK).contains(&m), "run of {m} rows");
        ensure!(layers.end <= cfg.n_layer, "layers {layers:?} past {}", cfg.n_layer);
        ensure!(
            !layout.defer || m <= sc.verify_rows,
            "deferred verify pass of {m} rows exceeds {}",
            sc.verify_rows
        );
        if layers.start == 0 {
            d::embed(ctx, pass, &self.embed, tokens, &sc.h, m)?;
            pass.memory_barrier()?;
        }
        for il in layers.clone() {
            let l = &self.layers[il];
            // Each HC pre fuses the HC post of the preceding sublayer.
            let prev = (il > 0).then_some(&sc.ffn_out);
            self.hc_pre(ctx, pass, sc, &l.hc[0], &l.attn_norm, m, prev)?;
            self.attention(ctx, pass, layout, sc, l, il, layout.defer)?;
            self.hc_pre(ctx, pass, sc, &l.hc[1], &l.ffn_norm, m, Some(&sc.attn_out))?;
            self.ffn(ctx, pass, sc, l, tokens, m)?;
        }
        if layers.end < cfg.n_layer {
            return Ok(());
        }
        k::hc_post(ctx, pass, &sc.h, &sc.ffn_out, &sc.split, &sc.h, m, cfg.hidden)?;
        pass.memory_barrier()?;
        self.head(ctx, pass, sc, m, logits, out_logits)
    }

    /// `y_s = w_s x` for `m` rows: exact `GemvMode::R2` chunks up to
    /// `exact_rows`, matrix units beyond.
    fn proj(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
        exact_rows: usize,
    ) -> Result<()> {
        self.proj_b(ctx, pass, sets, x, None, m, exact_rows)
    }

    /// [`Self::proj`]; a prompt run takes bfloat operand `xb` when `w` is
    /// accepted by [`k::gemm_bx_with_takes`].
    #[allow(clippy::too_many_arguments)]
    fn proj_b(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        xb: Option<&Tensor>,
        m: usize,
        exact_rows: usize,
    ) -> Result<()> {
        if m > exact_rows {
            for &(w, y) in sets {
                match xb {
                    Some(xb) if k::gemm_bx_with_takes(w) => {
                        k::gemm_bx(ctx, pass, w, xb, y, m)?
                    }
                    _ => k::gemm(ctx, pass, w, x, y, m)?,
                }
            }
            return Ok(());
        }
        // Keep the two-weight-row Q8_0 kernel for 1024-wide q_b in every
        // chunk, including the final partial one. Never mix MLX and non-MLX
        // weights in a single dispatch call.
        if sets.iter().any(|(w, _)| w.mlx.is_some()) {
            for &(w, y) in sets {
                GemvMode::R2.sets_chunked(ctx, pass, &[(w, y)], x, m)?;
            }
            return Ok(());
        }
        GemvMode::R2.sets_chunked(ctx, pass, sets, x, m)
    }

    /// Fused HC post (of the preceding sublayer when `post` is `Some`) +
    /// control projection partial sums, then Sinkhorn split and RMSNorm into
    /// `sc.xn`.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        hc: &HcW,
        norm: &Tensor,
        m: usize,
        post: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let post = post.map(|block| (block, &sc.split));
        k::hc_post_mix(
            ctx,
            pass,
            &sc.h,
            post,
            &hc.fn_w,
            &sc.hc_partial,
            m,
            cfg.hidden,
        )?;
        pass.memory_barrier()?;
        k::hc_pre2(
            ctx,
            pass,
            &sc.hc_partial,
            &hc.scale,
            &hc.base,
            &sc.h,
            norm,
            &sc.split,
            &sc.xn,
            m,
            cfg.hidden,
            cfg.sinkhorn_iters,
            cfg.hc_eps,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()
    }

    /// Converts `m * width` F32 values in `x` to BF16 in `xb` for prompt runs.
    #[allow(clippy::too_many_arguments)]
    fn bf16_copy<'a>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        xb: &'a Tensor,
        m: usize,
        width: usize,
        exact_rows: usize,
    ) -> Result<Option<&'a Tensor>> {
        if m <= exact_rows {
            return Ok(None);
        }
        k::to_bf16(ctx, pass, x, xb, m * width)?;
        pass.memory_barrier()?;
        Ok(Some(xb))
    }

    /// MLA attention sublayer from `sc.xn` to `sc.attn_out`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layout: &ExecLayout<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        il: usize,
        defer: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let m = layout.total_len;
        let b = if defer { sc.verify[il].bufs() } else { sc.shared_bufs() };
        let yarn = cfg.ratio(il) != 0;
        let exact = sc.verify_rows;

        // Level 1: projections of xn.
        let xb = self.bf16_copy(ctx, pass, &sc.xn, &sc.xb, m, cfg.hidden, exact)?;
        self.proj_b(
            ctx,
            pass,
            &[(&l.q_a, &sc.qr), (&l.kv, &sc.kv)],
            &sc.xn,
            xb,
            m,
            exact,
        )?;
        match (&l.comp, &l.indexer) {
            (Some(c), Some(ix)) => self.proj_b(
                ctx,
                pass,
                &[
                    (&c.kv, b.ckv),
                    (&c.gate, b.csc),
                    (&ix.comp.kv, b.ikv),
                    (&ix.comp.gate, b.isc),
                ],
                &sc.xn,
                xb,
                m,
                exact,
            )?,
            (Some(c), None) => self.proj_b(
                ctx,
                pass,
                &[(&c.kv, b.ckv), (&c.gate, b.csc)],
                &sc.xn,
                xb,
                m,
                exact,
            )?,
            _ => {}
        }
        if let Some(ix) = &l.indexer {
            self.proj_b(ctx, pass, &[(&ix.proj, &sc.iw)], &sc.xn, xb, m, exact)?;
        }
        pass.memory_barrier()?;

        // Level 2: norms and compressor pools.
        k::rmsnorm(
            ctx,
            pass,
            &sc.qr,
            Some(&l.q_a_norm),
            &sc.qr,
            m,
            cfg.q_lora,
            cfg.rms_eps,
        )?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.kv,
            Some(&l.kv_norm),
            &sc.kv,
            m,
            cfg.head_dim,
            cfg.rms_eps,
        )?;
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            for (cg, cache, kv, gate) in l.compressors(&st.layers[il], &b, cfg, il) {
                d::comp_pool(
                    ctx,
                    pass,
                    &cg,
                    run.packed(kv, cg.width())?.as_ref(),
                    run.packed(gate, cg.width())?.as_ref(),
                    cache,
                    &st.rope_yarn,
                    0,
                    st.pos,
                    run.len,
                    cfg.rms_eps,
                )?;
            }
        }
        pass.memory_barrier()?;

        // Level 3: queries, KV store, compressor rings.
        let qrb = self.bf16_copy(ctx, pass, &sc.qr, &sc.qrb, m, cfg.q_lora, exact)?;
        self.proj_b(ctx, pass, &[(&l.q_b, &sc.q)], &sc.qr, qrb, m, exact)?;
        let selected = |erun: &ExecRun<'_>| {
            l.indexer.is_some() && (erun.state.pos + erun.len) / 4 > TOP_K
        };
        let sparse = layout.runs.iter().any(selected);
        if let (true, Some(ix)) = (sparse, &l.indexer) {
            self.proj_b(ctx, pass, &[(&ix.q_b, &sc.iq)], &sc.qr, qrb, m, exact)?;
        }
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            d::kv_store(
                ctx,
                pass,
                run.packed(&sc.kv, cfg.head_dim)?.as_ref(),
                run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                table,
                st.pos,
                run.len,
            )?;
            if !defer {
                for (cg, _, kv, gate) in l.compressors(&st.layers[il], &b, cfg, il) {
                    d::comp_ring(
                        ctx,
                        pass,
                        &cg,
                        run.packed(kv, cg.width())?.as_ref(),
                        run.packed(gate, cg.width())?.as_ref(),
                        st.pos,
                        run.len,
                    )?;
                }
            }
        }
        pass.memory_barrier()?;

        // Level 4: indexer queries, scoring, top-k selection, fused attention.
        let iq_width = cfg.indexer_heads * cfg.indexer_dim;
        if sparse {
            for erun in layout.runs.iter().filter(|r| selected(r)) {
                let run = erun.to_rows_run();
                d::indexer_q(
                    ctx,
                    pass,
                    run.packed(&sc.iq, iq_width)?.as_ref(),
                    &run.state.rope_yarn,
                    run.state.pos,
                    run.len,
                    cfg.indexer_heads,
                )?;
            }
            pass.memory_barrier()?;
            for erun in layout.runs.iter().filter(|r| selected(r)) {
                let run = erun.to_rows_run();
                let st = run.state;
                let pos0 = st.pos;
                let rm = run.len;
                let index = st.layers[il].index.as_ref().expect("indexer state");
                let scale = 1.0 / ((cfg.indexer_dim * cfg.indexer_heads) as f32).sqrt();
                ensure!(rm <= PREFILL_CHUNK, "indexer scores of {rm} rows");
                if rm <= exact && rm > d::ATTEND_MU_ABOVE {
                    let run_iq = run.packed(&sc.iq, iq_width)?;
                    let run_iw = run.packed(&sc.iw, cfg.indexer_heads)?;
                    for (c0, chunk) in row_chunks(rm, d::ATTEND_MU_ABOVE) {
                        let iq = run_iq.view(c0 * iq_width, &[chunk * iq_width])?;
                        let iw = run_iw.view(
                            c0 * cfg.indexer_heads,
                            &[chunk * cfg.indexer_heads],
                        )?;
                        let scores = st
                            .scores
                            .view(c0 * st.score_cap, &[chunk * st.score_cap])?;
                        d::indexer_scores(
                            ctx,
                            pass,
                            &iq,
                            &iw,
                            &index.cache,
                            &scores,
                            chunk,
                            cfg.indexer_heads,
                            st.score_cap,
                            pos0 + c0,
                            scale,
                        )?;
                    }
                } else {
                    d::indexer_scores(
                        ctx,
                        pass,
                        run.packed(&sc.iq, iq_width)?.as_ref(),
                        run.packed(&sc.iw, cfg.indexer_heads)?.as_ref(),
                        &index.cache,
                        &st.scores,
                        rm,
                        cfg.indexer_heads,
                        st.score_cap,
                        pos0,
                        scale,
                    )?;
                }
            }
            pass.memory_barrier()?;
            for erun in layout.runs.iter().filter(|r| selected(r)) {
                let run = erun.to_rows_run();
                let st = run.state;
                d::topk(
                    ctx,
                    pass,
                    &st.scores,
                    run.packed(&sc.isel, TOP_K)?.as_ref(),
                    run.packed(&sc.icount, 1)?.as_ref(),
                    run.len,
                    st.score_cap,
                    st.pos,
                    TOP_K,
                )?;
            }
            pass.memory_barrier()?;
        }

        let matrix =
            m > exact && cfg.n_head.is_multiple_of(16) && l.out_a.mlx.is_none();
        for erun in &layout.runs {
            let run = erun.to_rows_run();
            let st = run.state;
            let ls = &st.layers[il];
            let pos0 = st.pos;
            let rm = run.len;
            let sel;
            let count;
            let rows = if selected(erun) {
                sel = run.packed(&sc.isel, TOP_K)?;
                count = run.packed(&sc.icount, 1)?;
                CompRows::Selected {
                    cache: &ls.comp.as_ref().expect("compressed state").cache,
                    sel: &sel,
                    count: &count,
                    k: TOP_K,
                }
            } else if let Some(s) = &ls.comp {
                CompRows::All { cache: &s.cache, ratio: cfg.ratio(il) }
            } else {
                CompRows::None
            };
            let table = if yarn { &st.rope_yarn } else { &st.rope_plain };
            let fuse = d::PromptFuse { table, t0: pos0, eps: cfg.rms_eps };
            let out = if matrix { &sc.headsb } else { &sc.heads };
            d::attend_fused_with(
                ctx,
                pass,
                run.packed(&sc.q, cfg.q_dim())?.as_ref(),
                run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                &ls.ring,
                rows,
                &l.sinks,
                run.packed(out, cfg.q_dim())?.as_ref(),
                rm,
                cfg.n_head,
                pos0,
                fuse,
                matrix,
            )?;
        }
        pass.memory_barrier()?;

        // Overlap ring_store with grouped_out: ring_store writes only the ring
        // from kv_run while grouped_out reads only heads/headsb.
        if !defer {
            for erun in &layout.runs {
                let run = erun.to_rows_run();
                d::ring_store(
                    ctx,
                    pass,
                    run.packed(b.kv_run, cfg.head_dim)?.as_ref(),
                    &run.state.layers[il].ring,
                    run.state.pos,
                    run.len,
                )?;
            }
        }
        self.grouped_out(ctx, pass, sc, l, m, matrix)
    }

    /// Grouped output projection from `sc.heads` (or `sc.headsb` when
    /// `bf16_heads`) to `sc.attn_out`, using the separate 8-call
    /// `gemm_bx_with` loop for prefill parity with `Ds4Model`.
    fn grouped_out(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        m: usize,
        bf16_heads: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let group_in = cfg.o_group_heads() * cfg.head_dim;
        debug_assert_eq!(l.out_a.cols, group_in);
        if m > exact && l.out_a.mlx.is_none() {
            let gl = GemmLayout {
                ldx: cfg.q_dim(),
                ldy: l.out_a.rows,
                batches: 1,
                x_batch: 0,
                w_batch: 0,
                y_batch: 0,
            };
            if !bf16_heads {
                k::to_bf16(ctx, pass, &sc.heads, &sc.headsb, m * cfg.q_dim())?;
                pass.memory_barrier()?;
            }
            let (n, rb) = (cfg.o_lora, l.out_a.row_bytes);
            for g in 0..cfg.o_groups {
                let wt = l.out_a.t.view(g * n * rb, &[n * rb])?;
                let w = QWeight::new(wt, l.out_a.ty, group_in, n)?;
                let x = sc
                    .headsb
                    .view(g * group_in, &[sc.headsb.numel() - g * group_in])?;
                let y = sc.low.view(g * n, &[sc.low.numel() - g * n])?;
                k::gemm_bx_with(ctx, pass, &w, &x, &y, m, n, gl)?;
            }
        } else {
            gemv_with_chunked(
                ctx,
                pass,
                &l.out_a,
                &sc.heads,
                &sc.low,
                m,
                GemvLayout {
                    x_group: cfg.o_lora,
                    x_row_stride: cfg.q_dim(),
                    y_row_stride: l.out_a.rows,
                },
            )?;
        }
        pass.memory_barrier()?;
        let lb = self.bf16_copy(
            ctx,
            pass,
            &sc.low,
            &sc.lowb,
            m,
            cfg.o_groups * cfg.o_lora,
            exact,
        )?;
        self.proj_b(ctx, pass, &[(&l.out_b, &sc.attn_out)], &sc.low, lb, m, exact)?;
        pass.memory_barrier()
    }

    /// MoE FFN sublayer (shared + routed experts) from `sc.xn` to `sc.ffn_out`.
    #[allow(clippy::too_many_arguments)]
    fn ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        l: &LayerW,
        tokens: &Tensor,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let lim = cfg.swiglu_limit;
        let used = cfg.n_expert_used;
        let xb = self.bf16_copy(ctx, pass, &sc.xn, &sc.xb, m, cfg.hidden, exact)?;
        let xh = m <= exact && l.gate.mlx.is_none() && l.gate.ty == GgmlType::Iq2Xxs;
        if xh {
            d::x_f16_iq2(ctx, pass, &sc.xn, &sc.xh, m, cfg.hidden)?;
        }
        self.proj_b(ctx, pass, &[(&l.router, &sc.rlogits)], &sc.xn, xb, m, exact)?;
        self.proj_b(
            ctx,
            pass,
            &[(&l.sh_gate, &sc.fg), (&l.sh_up, &sc.fu)],
            &sc.xn,
            xb,
            m,
            exact,
        )?;
        pass.memory_barrier()?;
        d::router(
            ctx,
            pass,
            &sc.rlogits,
            l.bias.as_ref(),
            l.hash.as_ref(),
            tokens,
            &sc.rsel,
            &sc.rw,
            m,
            cfg.n_expert,
            used,
            cfg.expert_weight_scale,
        )?;
        k::swiglu(ctx, pass, &sc.fg, &sc.fu, &sc.fmid, m * cfg.ff_expert, lim)?;
        pass.memory_barrier()?;

        let is_mxfp4_moe = l.gate.mlx.is_none()
            && l.up.mlx.is_none()
            && l.down.mlx.is_none()
            && l.gate.ty == GgmlType::Mxfp4
            && l.up.ty == GgmlType::Mxfp4
            && l.down.ty == GgmlType::Mxfp4;
        if is_mxfp4_moe {
            let fb = if m > exact {
                self.bf16_copy(ctx, pass, &sc.fmid, &sc.fmidb, m, cfg.ff_expert, exact)?
            } else {
                None
            };
            self.proj_b(
                ctx,
                pass,
                &[(&l.sh_down, &sc.ffn_out)],
                &sc.fmid,
                fb,
                m,
                exact,
            )?;
            pass.memory_barrier()?;
            for (off, chunk) in row_chunks(m, exact) {
                let xn_v = sc.xn.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                let rsel_v = sc.rsel.view(off * used, &[chunk * used])?;
                let rw_v = sc.rw.view(off * used, &[chunk * used])?;
                let out_v = sc.ffn_out.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                let g_v = sc.moe_group.g.view(0, &[chunk * used * cfg.ff_expert])?;
                let u_v = sc.moe_group.u.view(0, &[chunk * used * cfg.ff_expert])?;
                let mid_v = sc.moe_mid.view(0, &[chunk * used * cfg.ff_expert])?;
                let tmp_v = sc.moe_group.down.view(0, &[chunk * cfg.hidden])?;
                inkling2::moe_proj(
                    ctx,
                    pass,
                    &xn_v,
                    &l.gate,
                    &rsel_v,
                    &g_v,
                    chunk * used,
                    cfg.ff_expert,
                    used,
                )?;
                inkling2::moe_proj(
                    ctx,
                    pass,
                    &xn_v,
                    &l.up,
                    &rsel_v,
                    &u_v,
                    chunk * used,
                    cfg.ff_expert,
                    used,
                )?;
                pass.memory_barrier()?;
                k::swiglu(
                    ctx,
                    pass,
                    &g_v,
                    &u_v,
                    &mid_v,
                    chunk * used * cfg.ff_expert,
                    lim,
                )?;
                pass.memory_barrier()?;
                inkling2::moe_down_sum(
                    ctx, pass, &mid_v, &l.down, &rsel_v, &rw_v, None, &tmp_v, chunk,
                    used, cfg.hidden,
                )?;
                pass.memory_barrier()?;
                k::add(ctx, pass, &out_v, &tmp_v, &out_v, chunk * cfg.hidden)?;
                pass.memory_barrier()?;
            }
            return Ok(());
        }

        if m > exact {
            let fb = self.bf16_copy(
                ctx,
                pass,
                &sc.fmid,
                &sc.fmidb,
                m,
                cfg.ff_expert,
                exact,
            )?;
            self.proj_b(
                ctx,
                pass,
                &[(&l.sh_down, &sc.ffn_out)],
                &sc.fmid,
                fb,
                m,
                exact,
            )?;
            pass.memory_barrier()?;
            if l.gate.mlx.is_some() || l.up.mlx.is_some() || l.down.mlx.is_some() {
                for (off, chunk) in row_chunks(m, exact) {
                    let xn_v = sc.xn.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                    let rsel_v = sc.rsel.view(off * used, &[chunk * used])?;
                    let rw_v = sc.rw.view(off * used, &[chunk * used])?;
                    let out_v =
                        sc.ffn_out.view(off * cfg.hidden, &[chunk * cfg.hidden])?;
                    k::moe_gate_up(
                        ctx,
                        pass,
                        &l.gate,
                        &l.up,
                        cfg.ff_expert,
                        &xn_v,
                        &rsel_v,
                        &rw_v,
                        &sc.moe_mid,
                        chunk,
                        used,
                        lim,
                    )?;
                    pass.memory_barrier()?;
                    k::moe_down(
                        ctx,
                        pass,
                        &l.down,
                        cfg.hidden,
                        &sc.moe_mid,
                        &rsel_v,
                        Some(&out_v),
                        &out_v,
                        chunk,
                        used,
                    )?;
                    pass.memory_barrier()?;
                }
                return Ok(());
            }
            k::moe_grouped_tiles(
                ctx,
                pass,
                &l.gate,
                &l.up,
                &l.down,
                cfg.ff_expert,
                cfg.hidden,
                &sc.xn,
                &sc.rsel,
                &sc.rw,
                &sc.ffn_out,
                &sc.moe_group,
                m,
                used,
                cfg.n_expert,
                lim,
                MoeTiles::R64,
            )?;
            return pass.memory_barrier();
        }

        if xh {
            k::moe_gate_up_xh(
                ctx,
                pass,
                &l.gate,
                &l.up,
                cfg.ff_expert,
                &sc.xh,
                &sc.rsel,
                &sc.rw,
                &sc.moe_mid,
                m,
                used,
                lim,
            )?;
        } else {
            k::moe_gate_up(
                ctx,
                pass,
                &l.gate,
                &l.up,
                cfg.ff_expert,
                &sc.xn,
                &sc.rsel,
                &sc.rw,
                &sc.moe_mid,
                m,
                used,
                lim,
            )?;
        }
        self.proj(ctx, pass, &[(&l.sh_down, &sc.ffn_out)], &sc.fmid, m, exact)?;
        pass.memory_barrier()?;
        k::moe_down(
            ctx,
            pass,
            &l.down,
            cfg.hidden,
            &sc.moe_mid,
            &sc.rsel,
            Some(&sc.ffn_out),
            &sc.ffn_out,
            m,
            used,
        )?;
        pass.memory_barrier()
    }

    /// Output head: HC collapse, RMSNorm, and vocabulary projection of the
    /// rows selected by `logits`.
    fn head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &Ds4GraphScratch,
        m: usize,
        logits: Logits,
        out_logits: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let exact = sc.verify_rows;
        let (first, rows) = match logits {
            Logits::None => return Ok(()),
            Logits::Last => (m - 1, 1),
            Logits::All => (0, m),
        };
        ensure!(rows <= exact, "logits of {rows} rows exceeds {exact}");
        let target = out_logits.unwrap_or(&sc.logits);
        let h = sc.h.view(first * cfg.hc_dim(), &[rows * cfg.hc_dim()])?;
        k::rmsnorm(ctx, pass, &h, None, &sc.flat, rows, cfg.hc_dim(), cfg.rms_eps)?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&self.out_hc.fn_w, &sc.opre)], &sc.flat, rows, exact)?;
        pass.memory_barrier()?;
        d::out_collapse(
            ctx,
            pass,
            &sc.opre,
            &self.out_hc.scale,
            &self.out_hc.base,
            &h,
            &sc.hidden,
            rows,
            cfg.hidden,
            cfg.hc_eps,
        )?;
        pass.memory_barrier()?;
        k::rmsnorm(
            ctx,
            pass,
            &sc.hidden,
            Some(&self.output_norm),
            &sc.hidden_norm,
            rows,
            cfg.hidden,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        self.proj(ctx, pass, &[(&self.output, target)], &sc.hidden_norm, rows, exact)?;
        pass.memory_barrier()
    }
}

/// One compressor's append-only F16 cache and F32 sliding rings.
struct CompState {
    cache: Tensor,
    ring_kv: Tensor,
    ring_sc: Tensor,
}

impl CompState {
    fn new(
        ctx: &MetalContext,
        dim: usize,
        ratio: usize,
        capacity: usize,
    ) -> Result<Self> {
        let lanes = if ratio == 4 { 2 } else { 1 };
        let ring = [lanes * ratio, lanes * dim];
        Ok(Self {
            cache: Tensor::zeros(ctx, &[(capacity / ratio + 1) * dim], DType::F16)?,
            ring_kv: Tensor::zeros(ctx, &ring, DType::F32)?,
            ring_sc: Tensor::zeros(ctx, &ring, DType::F32)?,
        })
    }
}

/// One layer's raw sliding-window ring and optional compressor/indexer states.
struct LayerState {
    ring: Tensor,
    comp: Option<CompState>,
    index: Option<CompState>,
}

/// Snapshot of the non-append-only rings (raw attention windows and compressor
/// KV/score rings) matching `deepseek4::engine::Ds4Snapshot`.
#[derive(Clone)]
pub(crate) struct Ds4GraphSnapshot {
    pos: usize,
    tensors: Vec<Tensor>,
}

impl Ds4GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Total GPU bytes held by this snapshot's ring tensors.
    pub(crate) fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum()
    }

    /// Disk serialization segment layout matching [`Ds4GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(ring_layout(self.pos, &self.tensors))
    }
}

/// Per-session caches, RoPE tables, and position cursor for [`Ds4GraphExec`].
pub(crate) struct Ds4GraphState {
    cfg: Config,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    layers: Vec<LayerState>,
    scores: Tensor,
    score_cap: usize,
    rope_plain: Tensor,
    rope_yarn: Tensor,
}

impl Ds4GraphState {
    fn new(
        ctx: &MetalContext,
        cfg: &Config,
        capacity: usize,
        max_capacity: usize,
    ) -> Result<Self> {
        ensure!(
            capacity <= max_capacity,
            "a session of {capacity} tokens exceeds max_capacity {max_capacity}"
        );
        let layers = (0..cfg.n_layer)
            .map(|il| -> Result<LayerState> {
                let r = cfg.ratio(il);
                Ok(LayerState {
                    ring: Tensor::zeros(ctx, &[d::WINDOW, d::KV_DIM], DType::F16)?,
                    comp: (r != 0)
                        .then(|| CompState::new(ctx, cfg.head_dim, r, capacity))
                        .transpose()?,
                    index: cfg
                        .has_indexer(il)
                        .then(|| CompState::new(ctx, cfg.indexer_dim, r, capacity))
                        .transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let score_cap = capacity / 4 + 1;
        let (rope_plain, rope_yarn) = rope_tables(ctx, cfg, capacity)?;
        Ok(Self {
            cfg: cfg.clone(),
            pos: 0,
            capacity,
            max_capacity,
            layers,
            scores: Tensor::zeros(ctx, &[PREFILL_CHUNK * score_cap], DType::F32)?,
            score_cap,
            rope_plain,
            rope_yarn,
        })
    }

    fn rings(&self) -> Vec<&Tensor> {
        self.layers
            .iter()
            .flat_map(|l| {
                std::iter::once(&l.ring).chain(
                    l.comp
                        .iter()
                        .chain(l.index.iter())
                        .flat_map(|c| [&c.ring_kv, &c.ring_sc]),
                )
            })
            .collect()
    }

    fn caches_mut(&mut self) -> Vec<(&mut CompState, usize, usize)> {
        let cfg = &self.cfg;
        self.layers
            .iter_mut()
            .enumerate()
            .flat_map(|(il, l)| {
                let r = cfg.ratio(il);
                let mut v = Vec::new();
                if let Some(c) = l.comp.as_mut() {
                    v.push((c, r, cfg.head_dim));
                }
                if let Some(c) = l.index.as_mut() {
                    v.push((c, r, cfg.indexer_dim));
                }
                v
            })
            .collect()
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
        Ok(())
    }

    /// Clamps the position cursor back to `pos`.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Rewinds the position cursor to `pos` (failing if `pos > self.pos`).
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    /// Grows compressed caches, score matrix, and RoPE tables (doubling up to
    /// `max_capacity`) so at least `tokens` positions fit.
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
            "session exceeds fitted capacity {}",
            self.max_capacity
        );
        let capacity =
            tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        let pos = self.pos;
        for (c, r, dim) in self.caches_mut() {
            let grown = Tensor::zeros(ctx, &[(capacity / r + 1) * dim], DType::F16)?;
            host_copy(&c.cache, &grown, (pos / r) * dim * 2);
            c.cache = grown;
        }
        self.score_cap = capacity / 4 + 1;
        self.scores =
            Tensor::zeros(ctx, &[PREFILL_CHUNK * self.score_cap], DType::F32)?;
        let (plain, yarn) = rope_tables(ctx, &self.cfg, capacity)?;
        self.rope_plain = plain;
        self.rope_yarn = yarn;
        self.capacity = capacity;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.ring.byte_len()
                    + l.comp
                        .iter()
                        .chain(l.index.iter())
                        .map(|c| {
                            c.cache.byte_len()
                                + c.ring_kv.byte_len()
                                + c.ring_sc.byte_len()
                        })
                        .sum::<usize>()
            })
            .sum::<usize>()
            + self.scores.byte_len()
            + self.rope_plain.byte_len()
            + self.rope_yarn.byte_len()
    }

    /// Clones all raw and compressor rings at `self.pos`.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Ds4GraphSnapshot> {
        let tensors = self
            .rings()
            .into_iter()
            .map(|t| clone_tensor(ctx, t))
            .collect::<Result<_>>()?;
        Ok(Ds4GraphSnapshot { pos: self.pos, tensors })
    }

    /// Restores all raw and compressor rings and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        snapshot: &Ds4GraphSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot pos {} past state capacity {}",
            snapshot.pos,
            self.capacity
        );
        let dsts = self.rings();
        ensure!(
            dsts.len() == snapshot.tensors.len(),
            "snapshot ring count {} != state {}",
            snapshot.tensors.len(),
            dsts.len()
        );
        for (dst, src) in dsts.into_iter().zip(&snapshot.tensors) {
            ensure!(
                src.byte_len() == dst.byte_len(),
                "snapshot ring len {} != expected {}",
                src.byte_len(),
                dst.byte_len()
            );
            host_copy(src, dst, src.byte_len());
        }
        self.pos = snapshot.pos;
        Ok(())
    }

    /// Disk serialization layout of the live raw and compressor rings.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(ring_layout(self.pos, self.rings()))
    }

    /// Visits append-only compressed cache rows for disk session tier
    /// persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        ensure!(
            written <= self.capacity,
            "prefix written {written} exceeds capacity {}",
            self.capacity
        );
        for (il, l) in self.layers.iter().enumerate() {
            let r = self.cfg.ratio(il);
            for c in l.comp.iter().chain(l.index.iter()) {
                let width = c.cache.numel() / (self.capacity / r + 1);
                visitor.rows(
                    &c.cache,
                    0,
                    tokens / r,
                    written / r - tokens / r,
                    width,
                )?;
            }
        }
        Ok(())
    }

    /// Copies the first `tokens` compressed rows from `from` into `self`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        let mut from_caches: Vec<&Tensor> = Vec::new();
        for l in &from.layers {
            for c in l.comp.iter().chain(l.index.iter()) {
                from_caches.push(&c.cache);
            }
        }
        for ((c, r, dim), src) in self.caches_mut().into_iter().zip(from_caches) {
            host_copy(src, &c.cache, (tokens / r) * dim * 2);
        }
        Ok(())
    }
}

/// Per-layer deferred KV and compressor projections for verify passes.
struct VerifyBufs {
    kv_run: Tensor,
    ckv: Tensor,
    csc: Tensor,
    ikv: Tensor,
    isc: Tensor,
}

impl VerifyBufs {
    fn new(ctx: &MetalContext, cfg: &Config, verify_rows: usize) -> Result<Self> {
        let m = verify_rows;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        Ok(Self {
            kv_run: Tensor::zeros(ctx, &[m * cfg.head_dim], DType::F16)?,
            ckv: f(m * 2 * cfg.head_dim)?,
            csc: f(m * 2 * cfg.head_dim)?,
            ikv: f(m * 2 * cfg.indexer_dim)?,
            isc: f(m * 2 * cfg.indexer_dim)?,
        })
    }

    fn bufs(&self) -> Bufs<'_> {
        Bufs {
            kv_run: &self.kv_run,
            ckv: &self.ckv,
            csc: &self.csc,
            ikv: &self.ikv,
            isc: &self.isc,
        }
    }
}

struct Bufs<'a> {
    kv_run: &'a Tensor,
    ckv: &'a Tensor,
    csc: &'a Tensor,
    ikv: &'a Tensor,
    isc: &'a Tensor,
}

/// Reusable per-run intermediates for up to [`PREFILL_CHUNK`] prompt rows and
/// `verify_rows` exact-path verify/batch rows.
pub(crate) struct Ds4GraphScratch {
    verify_rows: usize,
    pub(crate) tokens: Tensor,
    h: Tensor,
    flat: Tensor,
    hc_partial: Tensor,
    split: Tensor,
    xn: Tensor,
    attn_out: Tensor,
    ffn_out: Tensor,
    qr: Tensor,
    q: Tensor,
    kv: Tensor,
    kv_run: Tensor,
    heads: Tensor,
    low: Tensor,
    ckv: Tensor,
    csc: Tensor,
    ikv: Tensor,
    isc: Tensor,
    iq: Tensor,
    iw: Tensor,
    isel: Tensor,
    icount: Tensor,
    fg: Tensor,
    fu: Tensor,
    fmid: Tensor,
    rlogits: Tensor,
    rsel: Tensor,
    rw: Tensor,
    moe_mid: Tensor,
    moe_group: MoeGroupScratch,
    opre: Tensor,
    hidden: Tensor,
    hidden_norm: Tensor,
    pub(crate) logits: Tensor,
    pub(crate) logits_last: Tensor,
    pub(crate) sampler: SamplerScratch,
    pub(crate) session_samplers: Vec<SamplerScratch>,
    pub(crate) next_token: Tensor,
    pub(crate) draws: Tensor,
    verify: Vec<VerifyBufs>,
    xb: Tensor,
    qrb: Tensor,
    headsb: Tensor,
    lowb: Tensor,
    fmidb: Tensor,
    xh: Tensor,
    vocab: usize,
}

impl Ds4GraphScratch {
    /// Allocates reusable scratch sized for `exec`.
    pub(crate) fn new(ctx: &MetalContext, exec: &Ds4GraphExec) -> Result<Self> {
        let separate = separate_gate_up(exec.layers.iter().map(|l| l.gate.ty));
        Self::new_with_verify(ctx, &exec.cfg, separate, exec.verify_max_rows)
    }

    fn new_with_verify(
        ctx: &MetalContext,
        cfg: &Config,
        separate: bool,
        verify_rows: usize,
    ) -> Result<Self> {
        ensure!(
            (EXACT_ROWS..=WIDE_VERIFY_ROWS).contains(&verify_rows),
            "verify scratch of {verify_rows} rows out of {EXACT_ROWS}..={WIDE_VERIFY_ROWS}"
        );
        let m = PREFILL_CHUNK;
        let f = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let u = |n: usize| Tensor::zeros(ctx, &[n], DType::U32);
        let b = |n: usize| Tensor::zeros(ctx, &[n], DType::BF16);
        let hd = cfg.head_dim;
        let logits = f(verify_rows * cfg.vocab)?;
        Ok(Self {
            verify_rows,
            tokens: u(m)?,
            h: f(m * cfg.hc_dim())?,
            flat: f(verify_rows * cfg.hc_dim())?,
            hc_partial: f(m * k::hc_mix_groups(cfg.hidden) * 25)?,
            split: f(m * cfg.hc_mix())?,
            xn: f(m * cfg.hidden)?,
            attn_out: f(m * cfg.hidden)?,
            ffn_out: f(m * cfg.hidden)?,
            qr: f(m * cfg.q_lora)?,
            q: f(m * cfg.q_dim())?,
            kv: f(m * hd)?,
            kv_run: Tensor::zeros(ctx, &[m * hd], DType::F16)?,
            heads: f(m * cfg.q_dim())?,
            low: f(m * cfg.o_groups * cfg.o_lora)?,
            ckv: f(m * 2 * hd)?,
            csc: f(m * 2 * hd)?,
            ikv: f(m * 2 * cfg.indexer_dim)?,
            isc: f(m * 2 * cfg.indexer_dim)?,
            iq: f(m * cfg.indexer_heads * cfg.indexer_dim)?,
            iw: f(m * cfg.indexer_heads)?,
            isel: u(m * TOP_K)?,
            icount: u(m)?,
            fg: f(m * cfg.ff_expert)?,
            fu: f(m * cfg.ff_expert)?,
            fmid: f(m * cfg.ff_expert)?,
            rlogits: f(m * cfg.n_expert)?,
            rsel: u(m * cfg.n_expert_used)?,
            rw: f(m * cfg.n_expert_used)?,
            moe_mid: f(verify_rows * cfg.n_expert_used * cfg.ff_expert)?,
            moe_group: moe_group_scratch(
                ctx,
                m,
                (cfg.n_expert_used, cfg.n_expert, cfg.ff_expert, cfg.hidden),
                separate,
            )?,
            opre: f(m * cfg.n_hc)?,
            hidden: f(m * cfg.hidden)?,
            hidden_norm: f(m * cfg.hidden)?,
            logits_last: logits.view(0, &[cfg.vocab])?,
            logits,
            sampler: SamplerScratch::new(ctx, cfg.vocab)?,
            session_samplers: Vec::new(),
            next_token: u(2)?,
            draws: u(verify_rows)?,
            verify: (0..cfg.n_layer)
                .map(|_| VerifyBufs::new(ctx, cfg, verify_rows))
                .collect::<Result<_>>()?,
            xb: b(m * cfg.hidden)?,
            qrb: b(m * cfg.q_lora)?,
            headsb: b(m * cfg.q_dim())?,
            lowb: b(m * cfg.o_groups * cfg.o_lora)?,
            fmidb: b(m * cfg.ff_expert)?,
            xh: Tensor::zeros(ctx, &[verify_rows * cfg.hidden], DType::F16)?,
            vocab: cfg.vocab,
        })
    }

    fn shared_bufs(&self) -> Bufs<'_> {
        Bufs {
            kv_run: &self.kv_run,
            ckv: &self.ckv,
            csc: &self.csc,
            ikv: &self.ikv,
            isc: &self.isc,
        }
    }

    /// Maximum exact-path / verify rows sized by this scratch.
    #[allow(dead_code)]
    pub(crate) fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    /// Stages token IDs into `self.tokens`.
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        check_tokens(tokens, self.vocab)?;
        write_words(&self.tokens, tokens)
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
pub(crate) struct Ds4GraphBatchScratch {
    pub(crate) scratch: Ds4GraphScratch,
}

impl Ds4GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Ds4GraphExec,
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

    /// Ensures `slots` persistent session samplers exist.
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        exec: &Ds4GraphExec,
        slots: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut self.scratch.session_samplers, slots, || {
            SamplerScratch::new(ctx, exec.cfg.vocab)
        })
    }

    /// Moves sampler penalty counts between the engine slot and a batch slot.
    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        exec: &Ds4GraphExec,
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

impl rows::BatchScratch for Ds4GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        Ds4GraphBatchScratch::buffers(self)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        Ds4GraphBatchScratch::sampler_at(self, slot)
    }
}
