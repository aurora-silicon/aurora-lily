//! Standalone Graph IR execution engine for Qwen3.8-Flash-Next (`qwen4_exp`)
//! and Qwen4-35B-A3B (`qwen4_moe`) checkpoints.
//!
//! This module drives Lily's native Qwen4 Vulkan kernels directly from a
//! validated [`ModelGraphSpec`] and [`Qwen4ExpConfig`] metadata, with zero
//! dependency on `crate::qwen4exp::Qwen4ExpModel` or
//! `crate::qwen4exp::weights`.
//!
//! All trunk fast paths from the dedicated Qwen4 backend are preserved:
//! - Both `qwen4_exp` (Qwen3.8-Flash-Next) and `qwen4_moe` (Qwen4-35B-A3B),
//!   honoring `cfg.gdn_gate` (`GdnGate::Silu` or `GdnGate::Sigmoid`).
//! - Zero-copy [`Mapped::map_only`] GGUF loading (skipping the paged n-gram
//!   table, unused MTP blocks, and rearranged tensors), with exact reversal of
//!   llama.cpp's tiled GDN value-head layout, folded `1 + w` norms, `ssm_a` →
//!   `A_log`, channel-major → tap-major conv weights, and parallel K-quant
//!   `ssm_out` → `Q8_0` repacking.
//! - M5 Max and M4 fast paths: 4-stream hyper-connections with fused
//!   `hc_read_fast_q8_0` / `hc_read_gguf` / affine `hc_read_*_q8`, prefill
//!   `hc_inject_rmsnorm_inj_q8_0` + `hc_down_silu_prefill_m8` /
//!   `hc_up_mix_prefill_m8` / `hc_up_mix_prefill_bf16`, deferred branch inject
//!   across layers, fused `ple_decode_fused_step`, fused
//!   `gdn_step_conv_gated_fused` / `gdn_verify_conv_gated_fused` / chunked WY
//!   GDN scan, fused `attn_qkv_qsa_prep_q8`, `sdpa_decode_split64_bf16_gated`,
//!   QSA sparse attention (`qsa_scores` / `qsa_select_blocks` /
//!   `qsa_attention_bf16_gated` / `qsa_attention_query`), and MoE via
//!   `crate::moe_ffn::{decode_moe, prefill_moe}` with fused HC inject
//!   epilogues.
//! - Continuous batching via [`crate::engine::rows::{BatchScratch, Layout}`],
//!   disk session persistence matching `Qwen4ExpModel`'s binary layout, and
//!   memory accounting helpers.

use std::io::Read;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

use crate::engine::cache::blit_tensors;
use crate::engine::ngram::{self, NgramHasher, NgramTable, PagedTable, StagedRows};
use crate::engine::{
    BatchRow, CountsSlot, PrefixVisitor, Segment, checkpoint, expect_layout_end, rows,
    scheduling,
};
use crate::gguf::{GgmlType, Gguf, Mapped, TensorInfo};
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::kernels::attention::{
    Kv, KvCache, KvFormat, k_norm_rope_scatter_decode, kv_dequant_nvfp4, kv_dequant_q8,
    q_norm_rope_split_decode, rope_neox, scatter_kv, sdpa_decode,
    sdpa_decode_split64_bf16_gated, sdpa_prefill, sdpa_split64_scratch_splits,
    split_q_gate,
};
#[cfg(target_os = "linux")]
use crate::kernels::attention::{
    SDPA_ROWS_SPLIT_MAX_ROWS, k_norm_rope_scatter_rows, q_norm_rope_split_rows,
    sdpa_rows_split, sdpa_rows_split_nvfp4, sdpa_rows_split_q8,
    sdpa_rows_split_q8_scratch_numel, sdpa_rows_split_scratch_numel,
};
use crate::kernels::elementwise::{gather_row_bf16, sigmoid_mul_bf16};
use crate::kernels::gdn::{
    GDN_HEAD_DIM, GDN_STATE_DTYPE, GdnChunkStaging, GdnGate, GdnRegscanStaging,
    conv1d_prefill, conv1d_step, gated_rmsnorm, gdn_chunk_staging_shapes,
    gdn_prefill_mid, gdn_step_gated_fused,
};
use crate::kernels::hc::{
    HC_FUSED_MAX_ROWS, fused_read_supported, hc_broadcast_bf16, hc_inject_bf16,
    hc_mix_bf16, hc_read_down_q8, hc_read_down_q8_rows, hc_read_up_mix_q8,
    hc_read_up_mix_q8_rows, rmsnorm_grouped_bf16, silu_scaled_bf16,
};
use crate::kernels::norm::rmsnorm_bf16;
use crate::kernels::ple;
use crate::kernels::qsa::{self, INDEXER_D, SparseAttnRoute, SparseSplitScratch};
use crate::kernels::qwen_gguf::{
    GEMV_MAX_ROWS, GEMV_MAX_ROWS_WIDE, HcInjectTarget, QWeight, dequant_bf16,
    hc_read_gguf, use_g16_kernels,
};
use crate::kernels::sample::SamplerScratch;
use crate::kernels::skinny;
use crate::kernels::{Pos, Rope};
use crate::metal::{
    BlitCopy, Buffer, ComputePass, GpuBuffer, MetalContext, PendingPass,
};
use crate::moe_ffn::{
    DecodeMoeIo, MoeDims, MoeScratch, PrefillMoeIo, PrefillMoeScratch, decode_moe,
    embed_rows, gguf_project_sets, linear_gemv, linear_gemv_sets, prefill_moe,
    prefix_rows, project_mat, project_stack_or_slices,
};
use crate::qwen4exp::config::{GateAct, LayerType, PleConfig, Qwen4ExpConfig};
use crate::qwen4exp::gguf::{
    ARCH as QWEN4EXP_GGUF_ARCH, config_from_gguf, gguf_identity, resolve_ngram_source,
    validate_schema,
};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{GgufLinear, LinearWeights, MlpWeights, MoeWeights, QuantWeights};

/// Every RMSNorm in Qwen4 is zero-centered: gain = 1 + weight. (The GDN
/// GatedNorm is the exception and uses a plain gain.)
const NORM_WEIGHT_BIAS: f32 = 1.0;

/// Maximum sequence length served by Qwen4 attention kernels.
pub(crate) const MAX_SEQ: usize = crate::kernels::attention::MAX_SEQ;

/// Per-token caches grow in steps of this many tokens.
pub(crate) const CAPACITY_STEP: usize = 8192;

/// Default prompt tokens processed by one prefill command buffer.
pub(crate) const PREFILL_CHUNK: usize = 4096;

/// Queries per sparse-attention sub-batch during prefill.
pub(crate) const QSA_QUERY_BATCH: usize = 256;

/// Row count up to which batched passes use the concurrent encoder.
const CONCURRENT_ROWS_MAX: usize = 16;

/// Canonical GGUF tensor name of the paged n-gram table (never mapped).
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// GGUF tensor suffixes read and rearranged into owned buffers instead of mapped.
const COPIED_SUFFIXES: &[&str] = &[
    "attn_qkv.weight",
    "attn_gate.weight",
    "attn_qkv_gate.weight",
    "ssm_out.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_beta_alpha.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
];

// --- small helpers ---------------------------------------------------------

fn configured_prefill_chunk() -> usize {
    std::env::var("LILY_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|c| c.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(c))
        .unwrap_or(PREFILL_CHUNK)
}

fn use_concurrent_encoder(rows: usize) -> bool {
    if let Some(forced) = std::env::var_os("LILY_BATCHED_ENCODER") {
        return forced != "serial";
    }
    rows <= CONCURRENT_ROWS_MAX
}

fn begin_batched<'c>(ctx: &'c MetalContext, rows: usize) -> Result<ComputePass<'c>> {
    if use_concurrent_encoder(rows) { ctx.begin_concurrent() } else { ctx.begin() }
}

fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside the vocabulary of {vocab}");
    }
    Ok(())
}

fn round_capacity(tokens: usize) -> Result<usize> {
    ensure!(tokens <= MAX_SEQ, "capacity {tokens} exceeds kernel limit {MAX_SEQ}");
    Ok(tokens.max(1).div_ceil(CAPACITY_STEP).saturating_mul(CAPACITY_STEP).min(MAX_SEQ))
}

fn block_key_rows(capacity: usize, ratio: usize) -> usize {
    (capacity / ratio).max(1)
}

fn attn_layer_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
) -> usize {
    let per_token =
        2 * cfg.num_key_value_heads * kv_format.row_bytes(cfg.head_dim) + INDEXER_D * 2;
    capacity * per_token
        + block_key_rows(capacity, cfg.indexer.compress_ratio) * INDEXER_D * 2
}

fn compute_session_bytes(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    let capacity = round_capacity(capacity)?;
    let count =
        |kind: LayerType| cfg.layer_types.iter().filter(|t| **t == kind).count();
    let attn_layers = count(LayerType::FullAttention);
    let caches = attn_layers * attn_layer_bytes(cfg, kv_format, capacity);
    let state = cfg.linear_num_value_heads
        * GDN_HEAD_DIM
        * GDN_HEAD_DIM
        * GDN_STATE_DTYPE.size();
    let conv =
        cfg.gdn_conv_channels() * (cfg.linear_conv_kernel_dim - 1) * DType::BF16.size();
    let ple = cfg
        .ple
        .as_ref()
        .map_or(0, |p| cfg.hc_width() * p.conv_state_len() * DType::BF16.size());
    let gdn_layers = count(LayerType::LinearAttention);
    let live = caches + gdn_layers * (state + 2 * conv) + 2 * ple;
    let snapshot = gdn_layers * (state + conv) + ple;
    Ok((live + checkpoints * snapshot) as u64)
}

fn compute_session_peak(
    cfg: &Qwen4ExpConfig,
    kv_format: KvFormat,
    capacity: usize,
    checkpoints: usize,
) -> Result<u64> {
    Ok(compute_session_bytes(cfg, kv_format, capacity, checkpoints)?
        + attn_layer_bytes(cfg, kv_format, round_capacity(capacity)?) as u64)
}

fn moe_dims(cfg: &Qwen4ExpConfig) -> MoeDims {
    MoeDims {
        num_experts: cfg.num_experts,
        top_k: cfg.num_experts_per_tok,
        moe_intermediate: cfg.moe_intermediate_size,
        hidden: cfg.hidden_size,
        norm_topk_prob: cfg.norm_topk_prob,
        gguf_down_cols: cfg.gguf_down_cols,
    }
}

fn block_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse::<usize>().ok()
}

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

fn resolve_name_or_default(gguf: &Gguf, spec_name: &str, canonical: &str) -> String {
    resolve_optional_name(gguf, spec_name)
        .or_else(|| resolve_optional_name(gguf, canonical))
        .unwrap_or_else(|| canonical.to_string())
}

// --- spec tensor-name resolution -------------------------------------------

struct LayerNames {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
    q_norm: String,
    k_norm: String,
    ffn_norm: String,
    router: String,
    gate_exps: String,
    up_exps: String,
    down_exps: String,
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
        attn_norm: d("hc_attn_norm.weight"),
        q: d("attn_q.weight"),
        k: d("attn_k.weight"),
        v: d("attn_v.weight"),
        o: d("attn_output.weight"),
        q_norm: d("attn_q_norm.weight"),
        k_norm: d("attn_k_norm.weight"),
        ffn_norm: d("hc_ffn_norm.weight"),
        router: d("ffn_gate_inp.weight"),
        gate_exps: d("ffn_gate_exps.weight"),
        up_exps: d("ffn_up_exps.weight"),
        down_exps: d("ffn_down_exps.weight"),
    };
    let exp = |s: &str| expand_layer_template(s, il);
    let mut seen_mixer = false;
    for op in ops {
        match op {
            GraphOp::RmsNorm { input, output, weight, .. } => {
                let w = exp(weight);
                if output == "h" && input == "x" {
                    if !seen_mixer {
                        names.attn_norm = w;
                    } else {
                        names.ffn_norm = w;
                    }
                }
            }
            GraphOp::Linear { input, output, weight, .. } => {
                let w = exp(weight);
                match output.as_str() {
                    "q" => names.q = w,
                    "k" => names.k = w,
                    "v" => names.v = w,
                    "o" => names.o = w,
                    _ if input == "attn" => names.o = w,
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
            GraphOp::GqaAttention { .. } => {
                seen_mixer = true;
            }
            GraphOp::MoeBlock {
                router_weight,
                gate_weight,
                up_weight,
                down_weight,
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
            }
            _ => {}
        }
    }
    Ok(names)
}

// --- self-contained weight structs (no Qwen4ExpModel dependency) -----------

struct HcW {
    norm: Tensor,
    down: LinearWeights,
    up: LinearWeights,
    inject: Option<LinearWeights>,
}

impl HcW {
    fn gguf_parts(&self) -> Option<(&QWeight, &QWeight, Option<&QWeight>)> {
        fn one(w: &LinearWeights) -> Option<&QWeight> {
            match w.gguf() {
                Some(g) if g.parts.len() == 1 => Some(&g.parts[0]),
                _ => None,
            }
        }
        let down = one(&self.down)?;
        if !matches!(
            down.ty,
            GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q5K
        ) {
            return None;
        }
        let up = one(&self.up)?;
        if !matches!(
            up.ty,
            GgmlType::F16
                | GgmlType::Bf16
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
        ) {
            return None;
        }
        let inject = match &self.inject {
            None => None,
            Some(w) => {
                let i = one(w)?;
                if i.ty != down.ty {
                    return None;
                }
                Some(i)
            }
        };
        Some((down, up, inject))
    }

    fn affine(&self) -> Option<(&QuantWeights, &QuantWeights, Option<&QuantWeights>)> {
        let (LinearWeights::Affine(d), LinearWeights::Affine(u)) =
            (&self.down, &self.up)
        else {
            return None;
        };
        match &self.inject {
            None => Some((d, u, None)),
            Some(LinearWeights::Affine(i)) => Some((d, u, Some(i))),
            Some(LinearWeights::Gguf(_)) => None,
        }
    }
}

struct PleW {
    table: NgramTable,
    key_proj: LinearWeights,
    value_proj: LinearWeights,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv_w: Tensor,
}

struct IndexerW {
    qk_proj: LinearWeights,
    q_norm: Tensor,
    k_norm: Tensor,
}

struct AttnW {
    qkv_proj: LinearWeights,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    q_norm: Tensor,
    k_norm: Tensor,
    o_proj: LinearWeights,
    indexer: IndexerW,
}

struct GdnW {
    in_proj: LinearWeights,
    in_proj_qkv: LinearWeights,
    in_proj_z: LinearWeights,
    in_proj_a: LinearWeights,
    in_proj_b: LinearWeights,
    conv_w: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm_w: Tensor,
    out_proj: LinearWeights,
}

enum MixerW {
    Gdn(Box<GdnW>),
    Attn(Box<AttnW>),
}

struct LayerW {
    ple: Option<Box<PleW>>,
    attn_hc: HcW,
    mixer: MixerW,
    mlp_hc: HcW,
    ffn: Box<MoeWeights>,
}

// --- GGUF loading helpers (reversing llama.cpp qwen4exp layout) ------------

fn f32s(g: &Gguf, name: &str) -> Result<(Vec<f32>, TensorInfo)> {
    let t = g.require(name)?.clone();
    ensure!(t.ty == GgmlType::F32, "{name} is {:?}, expected F32", t.ty);
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let vals = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((vals, t))
}

fn exact_bf16(
    ctx: &MetalContext,
    v: &[f32],
    shape: &[usize],
    name: &str,
) -> Result<Tensor> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if let Some(i) = b.iter().zip(v).position(|(b, &x)| b.to_f32() != x) {
        bail!("{name}[{i}] = {} is not an exact bfloat16 value", v[i]);
    }
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&b), shape, DType::BF16)
}

fn exact_bf16_weight(
    ctx: &MetalContext,
    v: &[f32],
    cols: usize,
    rows: usize,
) -> Result<QWeight> {
    let b: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    if b.iter().zip(v).all(|(b, &x)| b.to_f32() == x) {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(&b), GgmlType::Bf16, cols, rows)
    } else {
        QWeight::from_bytes(ctx, bytemuck::cast_slice(v), GgmlType::F32, cols, rows)
    }
}

fn small_weight(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<LinearWeights> {
    let (v, t) = f32s(g, name)?;
    Ok(LinearWeights::Gguf(GgufLinear {
        parts: vec![exact_bf16_weight(ctx, &v, t.row_len(), t.rows())?],
    }))
}

fn unfold_norm(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<Tensor> {
    let (v, _) = f32s(g, name)?;
    let w: Vec<f32> = v.iter().map(|&x| x - 1.0).collect();
    if let Some(i) = w.iter().zip(&v).position(|(&w, &x)| w + 1.0 != x) {
        bail!("{name}[{i}] does not unfold from 1 + w exactly");
    }
    exact_bf16(ctx, &w, &[w.len()], name)
}

fn tiled_of_grouped(h: usize, n_k: usize, r: usize) -> usize {
    (h % r) * n_k + h / r
}

fn regroup(src: &[u8], unit: usize, n_k: usize, r: usize, dst: &mut [u8]) {
    for h in 0..n_k * r {
        let s = tiled_of_grouped(h, n_k, r);
        dst[h * unit..(h + 1) * unit].copy_from_slice(&src[s * unit..(s + 1) * unit]);
    }
}

fn quantize_q8_0_row(src: &[f32], dst: &mut [u8]) {
    for (vals, blk) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = vals.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = f16::from_f32(amax / 127.0);
        let id = if d.to_f32() != 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for (i, &x) in vals.iter().enumerate() {
            blk[2 + i] = (x * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn regrouped(
    ctx: &MetalContext,
    g: &Gguf,
    name: &str,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    columns: bool,
) -> Result<QWeight> {
    let t = g.require(name)?.clone();
    let raw = g.read_bytes(t.offset, t.bytes as usize)?;
    let rb = t.row_bytes();
    if columns {
        let cols = t.row_len();
        ensure!(head_rows * n_k * r == cols, "{name}: rows are not {} heads", n_k * r);
        if head_rows.is_multiple_of(t.ty.block_values()) {
            let unit = t.ty.row_bytes(head_rows)?;
            let mut out = vec![0u8; raw.len()];
            for (s, d) in raw.chunks_exact(rb).zip(out.chunks_exact_mut(rb)) {
                regroup(s, unit, n_k, r, d);
            }
            let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
            return QWeight::new(buf, t.ty, cols, t.rows());
        }
        ensure!(
            cols.is_multiple_of(GgmlType::Q8_0.block_values()),
            "{name}: column count {cols} is not a multiple of 32"
        );
        let q8_rb = GgmlType::Q8_0.row_bytes(cols)?;
        let mut out = vec![0u8; t.rows() * q8_rb];
        out.par_chunks_exact_mut(q8_rb).zip(raw.par_chunks_exact(rb)).try_for_each(
            |(dst_row, src_row)| -> Result<()> {
                let mut f = vec![0f32; cols];
                crate::gguf::dequantize(t.ty, src_row, &mut f)?;
                let mut grouped = vec![0f32; cols];
                regroup(
                    bytemuck::cast_slice(&f),
                    4 * head_rows,
                    n_k,
                    r,
                    bytemuck::cast_slice_mut(&mut grouped),
                );
                quantize_q8_0_row(&grouped, dst_row);
                Ok(())
            },
        )?;
        let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
        return QWeight::new(buf, GgmlType::Q8_0, cols, t.rows());
    }
    let mut out = raw.clone();
    let at = first_v_row * rb;
    ensure!(
        t.rows() == first_v_row + n_k * r * head_rows,
        "{name}: {} rows are not {first_v_row} + {} heads",
        t.rows(),
        n_k * r
    );
    regroup(&raw[at..], head_rows * rb, n_k, r, &mut out[at..]);
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, t.ty, t.row_len(), t.rows())
}

#[allow(clippy::too_many_arguments)]
fn regrouped_raw(
    ctx: &MetalContext,
    raw: &[u8],
    ty: GgmlType,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    first_v_row: usize,
    head_rows: usize,
    n_k: usize,
    r: usize,
    name: &str,
) -> Result<QWeight> {
    ensure!(
        rows == first_v_row + n_k * r * head_rows,
        "{name}: {rows} rows are not {first_v_row} + {} heads",
        n_k * r
    );
    ensure!(raw.len() == rows * row_bytes, "{name}: byte length mismatch");
    let mut out = raw.to_vec();
    let at = first_v_row * row_bytes;
    regroup(&raw[at..], head_rows * row_bytes, n_k, r, &mut out[at..]);
    if ty == GgmlType::F32 {
        let vals: Vec<f32> = out
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        return exact_bf16_weight(ctx, &vals, cols, rows);
    }
    let buf = Tensor::from_bytes(ctx, &out, &[out.len()], DType::I8)?;
    QWeight::new(buf, ty, cols, rows)
}

fn regrouped_f32(
    g: &Gguf,
    name: &str,
    head: usize,
    n_k: usize,
    r: usize,
) -> Result<Vec<f32>> {
    let (v, _) = f32s(g, name)?;
    ensure!(v.len() == n_k * r * head, "{name} has {} values", v.len());
    let mut out = v.clone();
    regroup(
        bytemuck::cast_slice(&v),
        4 * head,
        n_k,
        r,
        bytemuck::cast_slice_mut(&mut out),
    );
    Ok(out)
}

fn conv_tap_major(
    ctx: &MetalContext,
    v: &[f32],
    channels: usize,
    taps: usize,
    name: &str,
    exact: bool,
) -> Result<Tensor> {
    ensure!(v.len() == channels * taps, "{name} has {} values", v.len());
    let mut t = vec![0f32; v.len()];
    for c in 0..channels {
        for k in 0..taps {
            t[k * channels + c] = v[c * taps + k];
        }
    }
    if exact {
        exact_bf16(ctx, &t, &[taps, channels], name)
    } else {
        let b: Vec<bf16> = t.iter().map(|&x| bf16::from_f32(x)).collect();
        Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&b),
            &[taps, channels],
            DType::BF16,
        )
    }
}

fn qweight_row_view(w: &QWeight, start_row: usize, rows: usize) -> Result<QWeight> {
    ensure!(
        start_row + rows <= w.rows,
        "row view {start_row}..{} past {}",
        start_row + rows,
        w.rows
    );
    let view = w.t.view(start_row * w.row_bytes, &[rows * w.row_bytes])?;
    QWeight::new(view, w.ty, w.cols, rows)
}

fn mapped_linear(m: &Mapped, names: &[&str]) -> Result<LinearWeights> {
    Ok(LinearWeights::Gguf(GgufLinear {
        parts: names.iter().map(|n| m.q(n)).collect::<Result<_>>()?,
    }))
}

fn open_ngram_table(source: &Path, ple: &PleConfig) -> Result<NgramTable> {
    if source.is_file() {
        let table = PagedTable::open_gguf(source, NGRAM_TABLE)?;
        ensure!(
            table.rows() >= ple.padded_vocab_size && table.width() == ple.head_dim(),
            "the n-gram table in {} is [{}, {}], expected [>={}, {}]",
            source.display(),
            table.rows(),
            table.width(),
            ple.padded_vocab_size,
            ple.head_dim()
        );
        return Ok(NgramTable::Paged(Arc::new(table)));
    }
    let theirs = Qwen4ExpConfig::from_model_dir(source)
        .with_context(|| format!("n-gram table checkpoint {}", source.display()))?;
    let t = theirs.ple.context("the n-gram table checkpoint has no PLE")?;
    ensure!(
        t.layer_multipliers == ple.layer_multipliers
            && t.head_vocab_sizes == ple.head_vocab_sizes
            && t.head_offsets == ple.head_offsets
            && t.padded_vocab_size == ple.padded_vocab_size
            && t.embed_dim == ple.embed_dim
            && t.heads_per_ngram == ple.heads_per_ngram,
        "the n-gram table at {} hashes differently from the GGUF",
        source.display()
    );
    ensure!(
        t.quantization.bits == PagedTable::BITS,
        "the n-gram table at {} is not {}-bit",
        source.display(),
        PagedTable::BITS
    );
    let ckpt = Checkpoint::open(source)?;
    let bases = ngram::shard_bases(
        &format!("model.language_model.layers.{}.ple.", t.layer),
        t.table_shards,
    );
    let table = PagedTable::open(&ckpt, &bases, t.quantization.group_size)?;
    ensure!(
        table.rows() == ple.padded_vocab_size && table.width() == ple.head_dim(),
        "the n-gram table is [{}, {}]",
        table.rows(),
        table.width()
    );
    Ok(NgramTable::Paged(Arc::new(table)))
}

struct GgufLoader<'a> {
    ctx: &'a MetalContext,
    g: &'a Gguf,
    m: &'a Mapped,
    cfg: &'a Qwen4ExpConfig,
}

impl GgufLoader<'_> {
    fn hc(&self, prefix: &str, side: &str, inject: bool) -> Result<HcW> {
        let merged = format!("{prefix}{side}_down_inject.weight");
        let (down, inj) = if inject && self.g.tensor(&merged).is_some() {
            let di = self.m.q(&merged)?;
            let lr = self.cfg.hc_lowrank;
            let g = self.cfg.hc_count;
            let d = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, 0, lr)?],
            });
            let i = LinearWeights::Gguf(GgufLinear {
                parts: vec![qweight_row_view(&di, lr, g)?],
            });
            (d, Some(i))
        } else {
            let d = mapped_linear(self.m, &[&format!("{prefix}{side}_down.weight")])?;
            let i = if inject {
                Some(mapped_linear(
                    self.m,
                    &[&format!("{prefix}{side}_inject.weight")],
                )?)
            } else {
                None
            };
            (d, i)
        };
        Ok(HcW {
            norm: unfold_norm(
                self.ctx,
                self.g,
                &format!("{prefix}{side}_norm.weight"),
            )?,
            down,
            up: mapped_linear(self.m, &[&format!("{prefix}{side}_up.weight")])?,
            inject: inj,
        })
    }

    fn hc_with_norm(
        &self,
        prefix: &str,
        side: &str,
        norm_name: &str,
        inject: bool,
    ) -> Result<HcW> {
        let mut hc = self.hc(prefix, side, inject)?;
        if norm_name != format!("{prefix}{side}_norm.weight")
            && self.g.tensor(norm_name).is_some()
        {
            hc.norm = unfold_norm(self.ctx, self.g, norm_name)?;
        }
        Ok(hc)
    }

    fn gdn(&self, b: &str) -> Result<GdnW> {
        let c = self.cfg;
        let (n_k, n_v) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let r = n_v / n_k;
        let dv = c.linear_value_head_dim;
        let qk = 2 * n_k * c.linear_key_head_dim;
        let conv_c = c.gdn_conv_channels();
        let merged_qkvz = format!("{b}attn_qkv_gate.weight");
        let (qkv, z) = if let Some(t) = self.g.tensor(&merged_qkvz).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let qkv_bytes = conv_c * rb;
            let qkv = regrouped_raw(
                self.ctx,
                &raw[..qkv_bytes],
                t.ty,
                t.row_len(),
                conv_c,
                rb,
                qk,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            let z = regrouped_raw(
                self.ctx,
                &raw[qkv_bytes..],
                t.ty,
                t.row_len(),
                n_v * dv,
                rb,
                0,
                dv,
                n_k,
                r,
                &merged_qkvz,
            )?;
            (qkv, z)
        } else {
            let qkv = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_qkv.weight"),
                qk,
                dv,
                n_k,
                r,
                false,
            )?;
            let z = regrouped(
                self.ctx,
                self.g,
                &format!("{b}attn_gate.weight"),
                0,
                dv,
                n_k,
                r,
                false,
            )?;
            (qkv, z)
        };
        let out = regrouped(
            self.ctx,
            self.g,
            &format!("{b}ssm_out.weight"),
            0,
            dv,
            n_k,
            r,
            true,
        )?;
        let merged_ba = format!("{b}ssm_beta_alpha.weight");
        let (alpha, beta) = if let Some(t) = self.g.tensor(&merged_ba).cloned() {
            let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
            let rb = t.row_bytes();
            let half = n_v * rb;
            let beta = regrouped_raw(
                self.ctx,
                &raw[..half],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            let alpha = regrouped_raw(
                self.ctx,
                &raw[half..],
                t.ty,
                t.row_len(),
                n_v,
                rb,
                0,
                1,
                n_k,
                r,
                &merged_ba,
            )?;
            (alpha, beta)
        } else {
            let ab = |name: &str| -> Result<QWeight> {
                let full = format!("{b}{name}.weight");
                let t = self.g.require(&full)?.clone();
                let raw = self.g.read_bytes(t.offset, t.bytes as usize)?;
                regrouped_raw(
                    self.ctx,
                    &raw,
                    t.ty,
                    t.row_len(),
                    n_v,
                    t.row_bytes(),
                    0,
                    1,
                    n_k,
                    r,
                    &full,
                )
            };
            (ab("ssm_alpha")?, ab("ssm_beta")?)
        };
        let in_proj =
            LinearWeights::Gguf(GgufLinear { parts: vec![qkv, z, alpha, beta] });
        let (conv, _) = f32s(self.g, &format!("{b}ssm_conv1d.weight"))?;
        let taps = c.linear_conv_kernel_dim;
        let mut conv_g = conv.clone();
        regroup(
            bytemuck::cast_slice(&conv[qk * taps..]),
            4 * dv * taps,
            n_k,
            r,
            bytemuck::cast_slice_mut(&mut conv_g[qk * taps..]),
        );
        let a = regrouped_f32(self.g, &format!("{b}ssm_a"), 1, n_k, r)?;
        let a_log: Vec<f32> = a
            .iter()
            .map(|&a| {
                ensure!(a < 0.0, "{b}ssm_a holds {a}, not -exp(A_log)");
                Ok((-f64::from(a)).ln() as f32)
            })
            .collect::<Result<_>>()?;
        let dt = regrouped_f32(self.g, &format!("{b}ssm_dt.bias"), 1, n_k, r)?;
        let (norm_w, _) = f32s(self.g, &format!("{b}ssm_norm.weight"))?;
        Ok(GdnW {
            in_proj_qkv: in_proj.view_rows(0, conv_c)?,
            in_proj_z: in_proj.view_rows(conv_c, n_v * dv)?,
            in_proj_a: in_proj.view_rows(conv_c + n_v * dv, n_v)?,
            in_proj_b: in_proj.view_rows(conv_c + n_v * dv + n_v, n_v)?,
            in_proj,
            conv_w: conv_tap_major(
                self.ctx,
                &conv_g,
                conv_c,
                taps,
                "ssm_conv1d",
                true,
            )?,
            a_log: Tensor::from_f32(self.ctx, &a_log, &[n_v])?,
            dt_bias: exact_bf16(self.ctx, &dt, &[n_v], "ssm_dt.bias")?,
            norm_w: Tensor::from_f32(self.ctx, &norm_w, &[norm_w.len()])?,
            out_proj: LinearWeights::Gguf(GgufLinear { parts: vec![out] }),
        })
    }

    fn attn(&self, b: &str, names: &LayerNames) -> Result<AttnW> {
        let q_name =
            resolve_name_or_default(self.g, &names.q, &format!("{b}attn_q.weight"));
        let k_name =
            resolve_name_or_default(self.g, &names.k, &format!("{b}attn_k.weight"));
        let v_name =
            resolve_name_or_default(self.g, &names.v, &format!("{b}attn_v.weight"));
        let o_name = resolve_name_or_default(
            self.g,
            &names.o,
            &format!("{b}attn_output.weight"),
        );
        let qn_name = resolve_name_or_default(
            self.g,
            &names.q_norm,
            &format!("{b}attn_q_norm.weight"),
        );
        let kn_name = resolve_name_or_default(
            self.g,
            &names.k_norm,
            &format!("{b}attn_k_norm.weight"),
        );
        let qkv_proj = mapped_linear(self.m, &[&q_name, &k_name, &v_name])?;
        let c = self.cfg;
        let q_rows = 2 * c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let iq_name = format!("{b}indexer.q_proj.weight");
        let ik_name = format!("{b}indexer.k_proj.weight");
        let tq = self.g.require(&iq_name)?;
        let tk = self.g.require(&ik_name)?;
        let qk_proj = if tq.ty == tk.ty && tq.row_len() == tk.row_len() {
            let mut raw = Vec::with_capacity(usize::try_from(tq.bytes + tk.bytes)?);
            raw.extend_from_slice(&self.g.read_bytes(tq.offset, tq.bytes as usize)?);
            raw.extend_from_slice(&self.g.read_bytes(tk.offset, tk.bytes as usize)?);
            LinearWeights::Gguf(GgufLinear {
                parts: vec![QWeight::from_bytes(
                    self.ctx,
                    &raw,
                    tq.ty,
                    tq.row_len(),
                    tq.rows() + tk.rows(),
                )?],
            })
        } else {
            mapped_linear(self.m, &[&iq_name, &ik_name])?
        };
        Ok(AttnW {
            q_proj: qkv_proj.view_rows(0, q_rows)?,
            k_proj: qkv_proj.view_rows(q_rows, kv)?,
            v_proj: qkv_proj.view_rows(q_rows + kv, kv)?,
            qkv_proj,
            q_norm: unfold_norm(self.ctx, self.g, &qn_name)?,
            k_norm: unfold_norm(self.ctx, self.g, &kn_name)?,
            o_proj: mapped_linear(self.m, &[&o_name])?,
            indexer: IndexerW {
                qk_proj,
                q_norm: unfold_norm(
                    self.ctx,
                    self.g,
                    &format!("{b}indexer.q_norm.weight"),
                )?,
                k_norm: unfold_norm(
                    self.ctx,
                    self.g,
                    &format!("{b}indexer.k_norm.weight"),
                )?,
            },
        })
    }

    fn ffn(&self, b: &str, names: &LayerNames) -> Result<Box<MoeWeights>> {
        let n = |s: &str| format!("{b}{s}.weight");
        let gate_up_proj =
            mapped_linear(self.m, &[&n("ffn_gate_shexp"), &n("ffn_up_shexp")])?;
        let i = self.cfg.shared_expert_intermediate_size;
        let router_name =
            resolve_name_or_default(self.g, &names.router, &n("ffn_gate_inp"));
        let ge_name =
            resolve_name_or_default(self.g, &names.gate_exps, &n("ffn_gate_exps"));
        let ue_name =
            resolve_name_or_default(self.g, &names.up_exps, &n("ffn_up_exps"));
        let de_name =
            resolve_name_or_default(self.g, &names.down_exps, &n("ffn_down_exps"));
        let w = Box::new(MoeWeights {
            gate: small_weight(self.ctx, self.g, &router_name)?,
            expert_gate: mapped_linear(self.m, &[&ge_name])?,
            expert_up: mapped_linear(self.m, &[&ue_name])?,
            expert_down: mapped_linear(self.m, &[&de_name])?,
            slot_of: None,
            cache: None,
            shared: MlpWeights {
                gate_proj: gate_up_proj.view_rows(0, i)?,
                up_proj: gate_up_proj.view_rows(i, i)?,
                gate_up_proj,
                down_proj: mapped_linear(self.m, &[&n("ffn_down_shexp")])?,
            },
            shared_gate: small_weight(self.ctx, self.g, &n("ffn_gate_inp_shexp"))?,
        });
        let (e, f, h) = (
            self.cfg.num_experts,
            self.cfg.moe_intermediate_size,
            self.cfg.hidden_size,
        );
        w.gate.expect_features(e, h, "router")?;
        w.expert_gate.expect_features(e * f, h, "expert gate")?;
        w.expert_up.expect_features(e * f, h, "expert up")?;
        ensure!(
            w.expert_down.out_features() == e * h && w.expert_down.in_features() >= f,
            "expert down is [{}, {}]",
            w.expert_down.out_features(),
            w.expert_down.in_features()
        );
        w.shared_gate.expect_features(1, h, "shared expert gate")?;
        Ok(w)
    }

    fn ple(&self, b: &str, table: NgramTable) -> Result<PleW> {
        let n = |s: &str| format!("{b}{s}.weight");
        let conv_name = n("ple_conv1d");
        let conv_t = self.g.require(&conv_name)?.clone();
        let conv = self.g.read_rows_f32(&conv_t, 0..conv_t.rows())?;
        let ple = self.cfg.ple.as_ref().context("PLE layer without PLE config")?;
        Ok(PleW {
            table,
            key_proj: mapped_linear(self.m, &[&n("ple_key")])?,
            value_proj: mapped_linear(self.m, &[&n("ple_value")])?,
            norm_key: unfold_norm(self.ctx, self.g, &n("ple_norm_key"))?,
            norm_query: unfold_norm(self.ctx, self.g, &n("ple_norm_query"))?,
            norm_conv: unfold_norm(self.ctx, self.g, &n("ple_norm_conv"))?,
            conv_w: conv_tap_major(
                self.ctx,
                &conv,
                self.cfg.hc_width(),
                ple.conv_kernel_size,
                "ple_conv1d",
                conv_t.ty == GgmlType::F32,
            )?,
        })
    }
}

// --- session state & snapshots ---------------------------------------------

enum LayerState {
    Gdn { state: Tensor, conv_windows: [Tensor; 2] },
    Attn { k_cache: KvCache, v_cache: KvCache, idx_keys: Tensor, blk_keys: Tensor },
}

struct PleState {
    hist: [u32; 2],
    conv_windows: [Tensor; 2],
    eos: u32,
}

impl PleState {
    fn reset(&mut self) {
        self.hist = [self.eos, self.eos];
        for w in &self.conv_windows {
            w.zero_fill();
        }
    }
}

fn alloc_attn_caches(
    ctx: &MetalContext,
    kv_format: KvFormat,
    kv_heads: usize,
    head_dim: usize,
    ratio: usize,
    capacity: usize,
) -> Result<LayerState> {
    Ok(LayerState::Attn {
        k_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
        v_cache: KvCache::zeros(ctx, kv_format, kv_heads, capacity, head_dim)?,
        idx_keys: Tensor::zeros(ctx, &[capacity, INDEXER_D], DType::BF16)?,
        blk_keys: Tensor::zeros(
            ctx,
            &[block_key_rows(capacity, ratio), INDEXER_D],
            DType::BF16,
        )?,
    })
}

fn head_block_copies<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    let (heads, src_cap, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
    let dst_cap = dst.shape()[1];
    ensure!(
        rows <= src_cap
            && rows <= dst_cap
            && dst.shape()[0] == heads
            && dst.shape()[2] == d,
        "cache copy shape mismatch"
    );
    ensure!(src.dtype() == dst.dtype(), "cache copy between dtypes");
    let row_bytes = d * src.dtype().size();
    for h in 0..heads {
        out.push(BlitCopy {
            src,
            src_offset: h * src_cap * row_bytes,
            dst,
            dst_offset: h * dst_cap * row_bytes,
            len: rows * row_bytes,
        });
    }
    Ok(())
}

fn kv_copies<'t>(
    src: &'t KvCache,
    dst: &'t KvCache,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(src.kv().format()? == dst.kv().format()?, "cache copy between K/V formats");
    head_block_copies(&src.values, &dst.values, rows, out)?;
    if let (Some(s), Some(d)) = (&src.scales, &dst.scales) {
        head_block_copies(s, d, rows, out)?;
    }
    Ok(())
}

fn row_copy<'t>(
    src: &'t Tensor,
    dst: &'t Tensor,
    rows: usize,
    out: &mut Vec<BlitCopy<'t>>,
) -> Result<()> {
    ensure!(
        rows <= src.shape()[0]
            && rows <= dst.shape()[0]
            && dst.shape()[1] == src.shape()[1],
        "row copy of {rows} rows between stores of {} and {}",
        src.shape()[0],
        dst.shape()[0]
    );
    let row_bytes = src.shape()[1] * src.dtype().size();
    out.push(BlitCopy {
        src,
        src_offset: 0,
        dst,
        dst_offset: 0,
        len: rows * row_bytes,
    });
    Ok(())
}

fn clone_tensors(ctx: &MetalContext, sources: &[&Tensor]) -> Result<Vec<Tensor>> {
    let copies = sources
        .iter()
        .map(|t| Tensor::zeros(ctx, t.shape(), t.dtype()))
        .collect::<Result<Vec<_>>>()?;
    blit_tensors(ctx, sources.iter().copied().zip(&copies))?;
    Ok(copies)
}

fn recurrent_layout<'t>(
    pos: usize,
    gdn: impl Iterator<Item = (&'t Tensor, &'t Tensor)>,
    ple: Option<([u32; 2], &'t Tensor)>,
) -> Vec<Segment> {
    let mut out = vec![Segment::Bytes((pos as u64).to_le_bytes().to_vec())];
    for (state, window) in gdn {
        out.push(Segment::tensor(state));
        out.push(Segment::tensor(window));
    }
    if let Some((hist, window)) = ple {
        let mut bytes = hist[0].to_le_bytes().to_vec();
        bytes.extend_from_slice(&hist[1].to_le_bytes());
        out.push(Segment::Bytes(bytes));
        out.push(Segment::tensor(window));
    }
    out
}

/// Recurrent snapshot of a [`Qwen4ExpGraphState`]: GDN states, GDN conv
/// windows, and optional PLE hash history + conv window.
#[derive(Clone)]
pub(crate) struct Qwen4ExpGraphSnapshot {
    pos: usize,
    gdn_states: Vec<Tensor>,
    gdn_windows: Vec<Tensor>,
    ple: Option<([u32; 2], Tensor)>,
}

impl Qwen4ExpGraphSnapshot {
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn bytes(&self) -> usize {
        self.gdn_states.iter().map(Tensor::byte_len).sum::<usize>()
            + self.gdn_windows.iter().map(Tensor::byte_len).sum::<usize>()
            + self.ple.as_ref().map_or(0, |(_, w)| w.byte_len())
    }

    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(recurrent_layout(
            self.pos,
            self.gdn_states.iter().zip(&self.gdn_windows),
            self.ple.as_ref().map(|(h, w)| (*h, w)),
        ))
    }
}

/// Per-session KV caches, indexer keys, GDN recurrent states, and PLE state
/// for [`Qwen4ExpGraphExec`].
pub(crate) struct Qwen4ExpGraphState {
    #[allow(dead_code)]
    id: u64,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    rope_delta: i64,
    layers: Vec<LayerState>,
    conv_slot: usize,
    ple: Option<PleState>,
    kv_format: KvFormat,
    kv_heads: usize,
    head_dim: usize,
    ratio: usize,
}

impl Qwen4ExpGraphState {
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        for lstate in &self.layers {
            if let LayerState::Gdn { state, conv_windows } = lstate {
                state.zero_fill();
                conv_windows[0].zero_fill();
                conv_windows[1].zero_fill();
            }
        }
        if let Some(ple) = &mut self.ple {
            ple.reset();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.conv_slot = 0;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Qwen4ExpGraphSnapshot>> {
        Ok(None)
    }

    fn cache_bytes(&self, capacity: usize) -> usize {
        let attn_layers =
            self.layers.iter().filter(|l| matches!(l, LayerState::Attn { .. })).count();
        let per_token =
            2 * self.kv_heads * self.kv_format.row_bytes(self.head_dim) + INDEXER_D * 2;
        let blocks = block_key_rows(capacity, self.ratio) * INDEXER_D * 2;
        attn_layers * (capacity * per_token + blocks)
    }

    pub(crate) fn bytes(&self) -> usize {
        let recurrent: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Gdn { state, conv_windows } => {
                    state.byte_len()
                        + conv_windows[0].byte_len()
                        + conv_windows[1].byte_len()
                }
                LayerState::Attn { .. } => 0,
            })
            .sum();
        let ple = self.ple.as_ref().map_or(0, |p| 2 * p.conv_windows[0].byte_len());
        recurrent + ple + self.cache_bytes(self.capacity)
    }

    fn grow_attn(
        &self,
        ctx: &MetalContext,
        lstate: &mut LayerState,
        capacity: usize,
    ) -> Result<()> {
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate else {
            return Ok(());
        };
        let LayerState::Attn { k_cache: k2, v_cache: v2, idx_keys: i2, blk_keys: b2 } =
            alloc_attn_caches(
                ctx,
                self.kv_format,
                self.kv_heads,
                self.head_dim,
                self.ratio,
                capacity,
            )?
        else {
            unreachable!()
        };
        let mut copies = Vec::new();
        kv_copies(k_cache, &k2, self.pos, &mut copies)?;
        kv_copies(v_cache, &v2, self.pos, &mut copies)?;
        row_copy(idx_keys, &i2, self.pos, &mut copies)?;
        row_copy(blk_keys, &b2, self.pos.div_ceil(self.ratio), &mut copies)?;
        ctx.blit_copy(&copies)?;
        drop(copies);
        *k_cache = k2;
        *v_cache = v2;
        *idx_keys = i2;
        *blk_keys = b2;
        Ok(())
    }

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
            "a session of {tokens} tokens exceeds max_capacity {}",
            self.max_capacity
        );
        let capacity = round_capacity(tokens)?.min(self.max_capacity);
        let mut layers = std::mem::take(&mut self.layers);
        for lstate in &mut layers {
            self.grow_attn(ctx, lstate, capacity)?;
        }
        self.layers = layers;
        self.capacity = capacity;
        Ok(())
    }

    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Qwen4ExpGraphSnapshot> {
        let slot = self.conv_slot;
        let gdn_state_refs: Vec<&Tensor> = self
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdn { state, .. } => Some(state),
                LayerState::Attn { .. } => None,
            })
            .collect();
        let mut aux_sources = Vec::new();
        for l in &self.layers {
            if let LayerState::Gdn { conv_windows, .. } = l {
                aux_sources.push(&conv_windows[slot]);
            }
        }
        aux_sources.extend(self.ple.as_ref().map(|p| &p.conv_windows[slot]));

        let gdn_states = clone_tensors(ctx, &gdn_state_refs)?;
        let mut copies = clone_tensors(ctx, &aux_sources)?.into_iter();
        let mut next = || copies.next().expect("one copy per source");
        let gdn_windows = self
            .layers
            .iter()
            .filter_map(|l| matches!(l, LayerState::Gdn { .. }).then(&mut next))
            .collect();
        let ple = self.ple.as_ref().map(|p| (p.hist, next()));
        Ok(Qwen4ExpGraphSnapshot { pos: self.pos, gdn_states, gdn_windows, ple })
    }

    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Qwen4ExpGraphSnapshot,
    ) -> Result<()> {
        ensure!(
            snapshot.pos <= self.capacity,
            "snapshot position {} exceeds capacity {}",
            snapshot.pos,
            self.capacity
        );
        let live_gdn: Vec<(&Tensor, &Tensor)> = self
            .layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Gdn { state, conv_windows } => {
                    Some((state, &conv_windows[0]))
                }
                LayerState::Attn { .. } => None,
            })
            .collect();
        ensure!(
            live_gdn.len() == snapshot.gdn_states.len()
                && live_gdn.len() == snapshot.gdn_windows.len(),
            "snapshot GDN layer count mismatch"
        );
        let mut copies = Vec::new();
        for ((state, window), (src_s, src_w)) in
            live_gdn.iter().zip(snapshot.gdn_states.iter().zip(&snapshot.gdn_windows))
        {
            copies.push(BlitCopy {
                src: src_s,
                src_offset: 0,
                dst: state,
                dst_offset: 0,
                len: state.byte_len(),
            });
            copies.push(BlitCopy {
                src: src_w,
                src_offset: 0,
                dst: window,
                dst_offset: 0,
                len: src_w.byte_len(),
            });
        }
        match (&mut self.ple, &snapshot.ple) {
            (Some(p), Some((hist, w))) => {
                p.hist = *hist;
                copies.push(BlitCopy {
                    src: w,
                    src_offset: 0,
                    dst: &p.conv_windows[0],
                    dst_offset: 0,
                    len: w.byte_len(),
                });
            }
            (None, None) => {}
            _ => bail!("snapshot PLE state mismatch"),
        }
        ctx.blit_copy(&copies)?;
        self.pos = snapshot.pos;
        self.conv_slot = 0;
        Ok(())
    }

    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        let slot = self.conv_slot;
        Ok(recurrent_layout(
            self.pos,
            self.layers.iter().filter_map(|l| match l {
                LayerState::Gdn { state, conv_windows } => {
                    Some((state, &conv_windows[slot]))
                }
                LayerState::Attn { .. } => None,
            }),
            self.ple.as_ref().map(|p| (p.hist, &p.conv_windows[slot])),
        ))
    }

    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        ensure!(written <= MAX_SEQ, "invalid Qwen4 prefix length {written}");
        for lstate in &self.layers {
            let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = lstate
            else {
                continue;
            };
            let format = Kv::pair_format(&k_cache.kv(), &v_cache.kv())?;
            let (heads, capacity, _) = k_cache.kv().shape();
            ensure!(tokens <= capacity, "prefix {tokens} exceeds capacity {capacity}");
            ensure!(
                idx_keys.shape()[0] == capacity,
                "attention caches of mismatched capacity"
            );
            let (blocks, written_blocks) =
                (tokens.div_ceil(self.ratio), written.div_ceil(self.ratio));
            ensure!(
                blocks <= blk_keys.shape()[0],
                "prefix needs {blocks} block keys, state holds {}",
                blk_keys.shape()[0]
            );
            let skip = written - tokens;
            let k_w = k_cache.values.shape()[2];
            let v_w = v_cache.values.shape()[2];
            for h in 0..heads {
                visitor.rows(&k_cache.values, h * capacity, tokens, skip, k_w)?;
            }
            for h in 0..heads {
                visitor.rows(&v_cache.values, h * capacity, tokens, skip, v_w)?;
            }
            if format != KvFormat::Bf16 {
                let ks = k_cache.scales.as_ref().context("missing K scales")?;
                let vs = v_cache.scales.as_ref().context("missing V scales")?;
                for h in 0..heads {
                    visitor.rows(ks, h * capacity, tokens, skip, ks.shape()[2])?;
                }
                for h in 0..heads {
                    visitor.rows(vs, h * capacity, tokens, skip, vs.shape()[2])?;
                }
            }
            visitor.rows(idx_keys, 0, tokens, skip, idx_keys.shape()[1])?;
            visitor.rows(
                blk_keys,
                0,
                blocks,
                written_blocks - blocks,
                blk_keys.shape()[1],
            )?;
        }
        Ok(())
    }

    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        let mut copies = Vec::new();
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if let (
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                LayerState::Attn {
                    k_cache: k0,
                    v_cache: v0,
                    idx_keys: i0,
                    blk_keys: b0,
                },
            ) = (dst, src)
            {
                kv_copies(k0, k_cache, tokens, &mut copies)?;
                kv_copies(v0, v_cache, tokens, &mut copies)?;
                row_copy(i0, idx_keys, tokens, &mut copies)?;
                row_copy(b0, blk_keys, tokens.div_ceil(self.ratio), &mut copies)?;
            }
        }
        ctx.blit_copy(&copies)
    }
}

// --- scratch structs -------------------------------------------------------

struct QsaScratch {
    scores: Tensor,
    sel: Tensor,
    n_sel: Tensor,
    partials: Tensor,
    stats: Tensor,
    route: SparseAttnRoute,
}

impl QsaScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        max_seq: usize,
        qb: usize,
    ) -> Result<Self> {
        let idx = &cfg.indexer;
        let max_blocks = (max_seq / idx.compress_ratio).max(1);
        let k_max = idx.block_topk();
        let slots = qsa::split_scratch_slots(qb, k_max, idx.compress_ratio);
        let nq = cfg.num_attention_heads;
        Ok(Self {
            scores: Tensor::zeros(ctx, &[qb, max_blocks], DType::F32)?,
            sel: Tensor::zeros(ctx, &[qb, k_max], DType::U32)?,
            n_sel: Tensor::zeros(ctx, &[qb], DType::U32)?,
            partials: Tensor::zeros(ctx, &[slots * nq, cfg.head_dim], DType::F32)?,
            stats: Tensor::zeros(ctx, &[slots * nq, 2], DType::F32)?,
            route: if ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx) {
                SparseAttnRoute::from_env()
            } else {
                SparseAttnRoute::Split
            },
        })
    }

    fn split_scratch(&self) -> SparseSplitScratch<'_> {
        SparseSplitScratch { partials: &self.partials, stats: &self.stats }
    }
}

struct PleScratch {
    ids: Tensor,
    stage: Option<Rc<StagedRows>>,
    emb: Tensor,
    key: Tensor,
    key_n: Tensor,
    query_n: Tensor,
    value: Tensor,
    gated: Tensor,
    gated_n: Tensor,
}

impl PleScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        rows: usize,
        table: &NgramTable,
    ) -> Result<Self> {
        let ple = cfg.ple.as_ref().expect("PLE scratch without PLE config");
        let (h, wide) = (cfg.hidden_size, cfg.hc_width());
        let bf = DType::BF16;
        let heads = ple.ngram_heads();
        let (ids, stage) = match table {
            NgramTable::Resident(_) => {
                (Tensor::zeros(ctx, &[rows, heads], DType::U32)?, None)
            }
            NgramTable::Paged(paged) => {
                let seq: Vec<u32> = (0..(rows * heads) as u32).collect();
                let ids = Tensor::from_bytes(
                    ctx,
                    bytemuck::cast_slice(&seq),
                    &[rows, heads],
                    DType::U32,
                )?;
                (ids, Some(Rc::new(StagedRows::new(ctx, paged, rows * heads)?)))
            }
        };
        Ok(Self {
            ids,
            stage,
            emb: Tensor::zeros(ctx, &[rows, ple.embed_dim], bf)?,
            key: Tensor::zeros(ctx, &[rows, wide], bf)?,
            key_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            query_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
            value: Tensor::zeros(ctx, &[rows, h], bf)?,
            gated: Tensor::zeros(ctx, &[rows, wide], bf)?,
            gated_n: Tensor::zeros(ctx, &[rows, wide], bf)?,
        })
    }

    fn rows(&self, m: usize) -> Result<Self> {
        Ok(Self {
            ids: prefix_rows(&self.ids, m)?,
            stage: self.stage.clone(),
            emb: prefix_rows(&self.emb, m)?,
            key: prefix_rows(&self.key, m)?,
            key_n: prefix_rows(&self.key_n, m)?,
            query_n: prefix_rows(&self.query_n, m)?,
            value: prefix_rows(&self.value, m)?,
            gated: prefix_rows(&self.gated, m)?,
            gated_n: prefix_rows(&self.gated_n, m)?,
        })
    }
}

struct HcScratch {
    hn: Tensor,
    down: Tensor,
    act: Tensor,
    up: Tensor,
    mixed: Tensor,
    inj: Tensor,
    inv_rms: Tensor,
}

impl HcScratch {
    fn new(ctx: &MetalContext, cfg: &Qwen4ExpConfig, rows: usize) -> Result<Self> {
        let (h, wide, g) = (cfg.hidden_size, cfg.hc_width(), cfg.hc_count);
        let bf = DType::BF16;
        Ok(Self {
            hn: Tensor::zeros(ctx, &[rows, wide], bf)?,
            down: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            act: Tensor::zeros(ctx, &[rows, cfg.hc_lowrank], bf)?,
            up: Tensor::zeros(ctx, &[rows, wide], bf)?,
            mixed: Tensor::zeros(ctx, &[rows, h], bf)?,
            inj: Tensor::zeros(ctx, &[rows, g], bf)?,
            inv_rms: Tensor::zeros(ctx, &[rows, g], DType::F32)?,
        })
    }

    fn rows(&self, m: usize) -> Result<Self> {
        Ok(Self {
            hn: prefix_rows(&self.hn, m)?,
            down: prefix_rows(&self.down, m)?,
            act: prefix_rows(&self.act, m)?,
            up: prefix_rows(&self.up, m)?,
            mixed: prefix_rows(&self.mixed, m)?,
            inj: prefix_rows(&self.inj, m)?,
            inv_rms: prefix_rows(&self.inv_rms, m)?,
        })
    }
}

struct GdnStageScratch {
    qk_norm: Tensor,
    decay: Tensor,
    beta: Tensor,
    chunk: Option<[Tensor; 4]>,
}

impl GdnStageScratch {
    fn new(ctx: &MetalContext, m: usize, hk: usize, heads: usize) -> Result<Self> {
        let chunk = if ctx.matrix_units() {
            let [w, u, p, g] = gdn_chunk_staging_shapes(m, heads);
            Some([
                Tensor::zeros(ctx, &w.0, w.1)?,
                Tensor::zeros(ctx, &u.0, u.1)?,
                Tensor::zeros(ctx, &p.0, p.1)?,
                Tensor::zeros(ctx, &g.0, g.1)?,
            ])
        } else {
            None
        };
        Ok(Self {
            qk_norm: Tensor::zeros(ctx, &[m, 2 * hk * GDN_HEAD_DIM], DType::BF16)?,
            decay: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            beta: Tensor::zeros(ctx, &[m, heads], DType::F32)?,
            chunk,
        })
    }

    fn prefix(&self, m: usize) -> Result<Self> {
        let chunk = match &self.chunk {
            Some([w, u, p, g]) => Some([
                prefix_rows(w, m)?,
                prefix_rows(u, m)?,
                prefix_rows(p, m)?,
                prefix_rows(g, m)?,
            ]),
            None => None,
        };
        Ok(Self {
            qk_norm: prefix_rows(&self.qk_norm, m)?,
            decay: prefix_rows(&self.decay, m)?,
            beta: prefix_rows(&self.beta, m)?,
            chunk,
        })
    }

    fn staging(&self) -> GdnRegscanStaging<'_> {
        GdnRegscanStaging {
            qk_norm: &self.qk_norm,
            decay: &self.decay,
            beta: &self.beta,
            chunk: self.chunk.as_ref().map(|[w, u, p, g]| GdnChunkStaging {
                w,
                u,
                p,
                g,
            }),
        }
    }
}

struct PrefillScratch {
    m: usize,
    ids: Tensor,
    x: Tensor,
    hyper: Tensor,
    hc: HcScratch,
    branch_out: Tensor,
    mlp_gate: Tensor,
    mlp_up: Tensor,
    mlp_act: Tensor,
    qkv: Tensor,
    qkv_conv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    gdn_out: Tensor,
    gdn_gated: Tensor,
    gdn_stage: GdnStageScratch,
    qg: Tensor,
    q: Tensor,
    gate: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    attn_o: Tensor,
    attn_gated: Tensor,
    idx_qk: Tensor,
    idx_q: Tensor,
    stack: Tensor,
    moe: PrefillMoeScratch,
    qsa: QsaScratch,
    ple: Option<PleScratch>,
    kv_staging: Option<[Tensor; 2]>,
    #[cfg(target_os = "linux")]
    attn_rows_split: Tensor,
}

impl PrefillScratch {
    fn new(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        capacity: usize,
        max_seq: usize,
        table: Option<&NgramTable>,
        kv_format: KvFormat,
    ) -> Result<Self> {
        ensure!(capacity > 0, "prefill scratch capacity must be nonzero");
        let m = capacity;
        let h = cfg.hidden_size;
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        Ok(Self {
            m,
            ids: Tensor::zeros(ctx, &[m], DType::U32)?,
            x: Tensor::zeros(ctx, &[m, h], bf)?,
            hyper: Tensor::zeros(ctx, &[m, cfg.hc_width()], bf)?,
            hc: HcScratch::new(ctx, cfg, m)?,
            branch_out: Tensor::zeros(ctx, &[m, h], bf)?,
            mlp_gate: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_up: Tensor::zeros(ctx, &[m, inter], bf)?,
            mlp_act: Tensor::zeros(ctx, &[m, inter], bf)?,
            qkv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            qkv_conv: Tensor::zeros(ctx, &[m, conv_c], bf)?,
            z: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            a: Tensor::zeros(ctx, &[m, heads], bf)?,
            b: Tensor::zeros(ctx, &[m, heads], bf)?,
            gdn_out: Tensor::zeros(ctx, &[m, heads, GDN_HEAD_DIM], bf)?,
            gdn_gated: Tensor::zeros(ctx, &[m, dim_v], bf)?,
            gdn_stage: GdnStageScratch::new(ctx, m, hk, heads)?,
            qg: Tensor::zeros(ctx, &[m, nq * 2 * hd], bf)?,
            q: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            k_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            v_new: Tensor::zeros(ctx, &[m, nkv, hd], bf)?,
            attn_o: Tensor::zeros(ctx, &[m, nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[m, nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[m, (nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[m, nh, INDEXER_D], bf)?,
            stack: {
                let rows = m.min(skinny::DENSE_SMALLM_THRESHOLD);
                let width = (conv_c + dim_v + 2 * heads)
                    .max((nq * 2 + 2 * nkv) * hd)
                    .max(2 * inter);
                Tensor::zeros(ctx, &[rows, width], bf)?
            },
            moe: PrefillMoeScratch::new(ctx, &moe_dims(cfg), m)?,
            qsa: QsaScratch::new(ctx, cfg, max_seq, QSA_QUERY_BATCH.min(m))?,
            ple: table.map(|t| PleScratch::new(ctx, cfg, m, t)).transpose()?,
            kv_staging: match kv_format {
                KvFormat::Bf16 => None,
                KvFormat::Q8 | KvFormat::Nvfp4 => {
                    let cap = if cfg!(target_os = "linux")
                        && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                    {
                        max_seq.min(16384).max(cfg.indexer.dense_limit())
                    } else {
                        cfg.indexer.dense_limit()
                    };
                    let shape = [nkv, cap, hd];
                    Some([
                        Tensor::zeros(ctx, &shape, bf)?,
                        Tensor::zeros(ctx, &shape, bf)?,
                    ])
                }
            },
            #[cfg(target_os = "linux")]
            attn_rows_split: Tensor::zeros(
                ctx,
                &[if matches!(kv_format, KvFormat::Q8 | KvFormat::Nvfp4) {
                    sdpa_rows_split_q8_scratch_numel(
                        m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                        nq,
                        hd,
                        cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                    )
                } else if ctx.matrix_units() {
                    sdpa_rows_split_scratch_numel(
                        m.min(SDPA_ROWS_SPLIT_MAX_ROWS),
                        nq,
                        hd,
                        cfg.indexer.dense_limit() + SDPA_ROWS_SPLIT_MAX_ROWS,
                    )
                } else {
                    1
                }],
                DType::F32,
            )?,
        })
    }

    fn rows(&self, m: usize) -> Result<Self> {
        ensure!(m <= self.m, "chunk of {m} tokens exceeds scratch capacity {}", self.m);
        Ok(Self {
            m,
            ids: prefix_rows(&self.ids, m)?,
            x: prefix_rows(&self.x, m)?,
            hyper: prefix_rows(&self.hyper, m)?,
            hc: self.hc.rows(m)?,
            branch_out: prefix_rows(&self.branch_out, m)?,
            mlp_gate: prefix_rows(&self.mlp_gate, m)?,
            mlp_up: prefix_rows(&self.mlp_up, m)?,
            mlp_act: prefix_rows(&self.mlp_act, m)?,
            qkv: prefix_rows(&self.qkv, m)?,
            qkv_conv: prefix_rows(&self.qkv_conv, m)?,
            z: prefix_rows(&self.z, m)?,
            a: prefix_rows(&self.a, m)?,
            b: prefix_rows(&self.b, m)?,
            gdn_out: prefix_rows(&self.gdn_out, m)?,
            gdn_gated: prefix_rows(&self.gdn_gated, m)?,
            gdn_stage: self.gdn_stage.prefix(m)?,
            qg: prefix_rows(&self.qg, m)?,
            q: prefix_rows(&self.q, m)?,
            gate: prefix_rows(&self.gate, m)?,
            k_new: prefix_rows(&self.k_new, m)?,
            v_new: prefix_rows(&self.v_new, m)?,
            attn_o: prefix_rows(&self.attn_o, m)?,
            attn_gated: prefix_rows(&self.attn_gated, m)?,
            idx_qk: prefix_rows(&self.idx_qk, m)?,
            idx_q: prefix_rows(&self.idx_q, m)?,
            stack: self.stack.view(0, self.stack.shape())?,
            moe: self.moe.chunk(m)?,
            qsa: QsaScratch {
                scores: self.qsa.scores.view(0, self.qsa.scores.shape())?,
                sel: self.qsa.sel.view(0, self.qsa.sel.shape())?,
                n_sel: self.qsa.n_sel.view(0, self.qsa.n_sel.shape())?,
                partials: self.qsa.partials.view(0, self.qsa.partials.shape())?,
                stats: self.qsa.stats.view(0, self.qsa.stats.shape())?,
                route: self.qsa.route,
            },
            ple: self.ple.as_ref().map(|p| p.rows(m)).transpose()?,
            kv_staging: self
                .kv_staging
                .as_ref()
                .map(|[k, v]| {
                    Ok::<_, anyhow::Error>([
                        k.view(0, k.shape())?,
                        v.view(0, v.shape())?,
                    ])
                })
                .transpose()?,
            #[cfg(target_os = "linux")]
            attn_rows_split: self
                .attn_rows_split
                .view(0, self.attn_rows_split.shape())?,
        })
    }

    fn chunk(&self, tokens: &[u32]) -> Result<Self> {
        let view = self.rows(tokens.len())?;
        view.ids.write_bytes(bytemuck::cast_slice(tokens))?;
        Ok(view)
    }
}

/// Reusable per-step decode and prefill intermediates for [`Qwen4ExpGraphExec`].
pub(crate) struct Qwen4ExpGraphScratch {
    x: Tensor,
    hyper: Tensor,
    hc: HcScratch,
    branch_out: Tensor,
    #[allow(dead_code)]
    gdn_in: Tensor,
    attn_qkv: Tensor,
    mlp_gu: Tensor,
    mlp_gate: Tensor,
    mlp_up: Tensor,
    mlp_act: Tensor,
    qkv: Tensor,
    qkv_conv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    gdn_gated: Tensor,
    qg: Tensor,
    q: Tensor,
    gate: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    attn_o: Tensor,
    attn_gated: Tensor,
    idx_qk: Tensor,
    idx_q: Tensor,
    qsa: QsaScratch,
    ple: Option<PleScratch>,
    sdpa_partials: Tensor,
    sdpa_stats: Tensor,
    dequant: Tensor,
    moe: MoeScratch,
    prefill: Option<PrefillScratch>,
    pub(crate) logits: Tensor,
    pub(crate) next_token: Tensor,
    pub(crate) sampler: SamplerScratch,
}

impl Qwen4ExpGraphScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let capacity = capacity.max(1).min(MAX_SEQ);
        let splits =
            sdpa_split64_scratch_splits(capacity.min(cfg.indexer.dense_limit()));
        let h = cfg.hidden_size;
        let wide = cfg.hc_width();
        let inter = cfg.shared_expert_intermediate_size;
        let dim_v = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = cfg.indexer.n_heads;
        let bf = DType::BF16;
        let gdn_in = Tensor::zeros(ctx, &[conv_c + dim_v + 2 * heads], bf)?;
        let attn_qkv = Tensor::zeros(ctx, &[(nq * 2 + 2 * nkv) * hd], bf)?;
        let mlp_gu = Tensor::zeros(ctx, &[2 * inter], bf)?;
        let ple_embed = cfg.ple.as_ref().map_or(0, |p| p.embed_dim);
        let dequant_numel = if exec.lm_head.gguf().is_some() && use_g16_kernels(ctx) {
            1
        } else {
            [
                conv_c * h,
                dim_v * h,
                heads * h,
                h * dim_v,
                nq * 2 * hd * h,
                nkv * hd * h,
                h * nq * hd,
                cfg.num_experts * h,
                cfg.moe_intermediate_size * h,
                h * cfg.moe_intermediate_size,
                inter * h,
                h * inter,
                cfg.hc_lowrank * wide,
                cfg.hc_count * wide,
                (nh + 1) * INDEXER_D * h,
                wide * ple_embed,
                h * ple_embed,
            ]
            .into_iter()
            .max()
            .unwrap_or(0)
        };
        Ok(Self {
            x: Tensor::zeros(ctx, &[h], bf)?,
            hyper: Tensor::zeros(ctx, &[wide], bf)?,
            hc: HcScratch::new(ctx, cfg, 1)?,
            branch_out: Tensor::zeros(ctx, &[h], bf)?,
            mlp_gate: mlp_gu.view(0, &[inter])?,
            mlp_up: mlp_gu.view(inter, &[inter])?,
            mlp_act: Tensor::zeros(ctx, &[inter], bf)?,
            qkv: gdn_in.view(0, &[conv_c])?,
            qkv_conv: Tensor::zeros(ctx, &[conv_c], bf)?,
            z: gdn_in.view(conv_c, &[dim_v])?,
            a: gdn_in.view(conv_c + dim_v, &[heads])?,
            b: gdn_in.view(conv_c + dim_v + heads, &[heads])?,
            gdn_gated: Tensor::zeros(ctx, &[dim_v], bf)?,
            qg: attn_qkv.view(0, &[nq, 2 * hd])?,
            q: Tensor::zeros(ctx, &[nq, hd], bf)?,
            gate: Tensor::zeros(ctx, &[nq, hd], bf)?,
            k_new: attn_qkv.view(nq * 2 * hd, &[nkv, hd])?,
            v_new: attn_qkv.view((nq * 2 + nkv) * hd, &[nkv, hd])?,
            attn_o: Tensor::zeros(ctx, &[nq, hd], bf)?,
            attn_gated: Tensor::zeros(ctx, &[nq * hd], bf)?,
            idx_qk: Tensor::zeros(ctx, &[(nh + 1) * INDEXER_D], bf)?,
            idx_q: Tensor::zeros(ctx, &[nh, INDEXER_D], bf)?,
            qsa: QsaScratch::new(ctx, cfg, capacity, 1)?,
            ple: exec
                .ple_table()
                .map(|t| PleScratch::new(ctx, cfg, 1, t))
                .transpose()?,
            gdn_in,
            attn_qkv,
            mlp_gu,
            sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
            sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
            dequant: Tensor::zeros(ctx, &[dequant_numel], bf)?,
            moe: MoeScratch::new(ctx, &moe_dims(cfg))?,
            prefill: None,
            logits: Tensor::zeros(ctx, &[cfg.vocab_size], DType::F32)?,
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            sampler: SamplerScratch::new(ctx, cfg.vocab_size)?,
        })
    }

    pub(crate) fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    pub(crate) fn logits(&self) -> &Tensor {
        &self.logits
    }

    pub(crate) fn begin_request(&self) {
        self.sampler.reset_counts();
    }

    fn ensure_prefill(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        needed: usize,
    ) -> Result<()> {
        let needed = needed.min(exec.prefill_chunk);
        let have = self.prefill.as_ref().map_or(0, |p| p.m);
        if have < needed {
            let target = needed.next_power_of_two().min(exec.prefill_chunk);
            self.prefill = None;
            self.prefill = Some(PrefillScratch::new(
                ctx,
                &exec.cfg,
                target,
                MAX_SEQ,
                exec.ple_table(),
                exec.kv_format,
            )?);
        }
        Ok(())
    }
}

struct RowAttnScratch {
    qsa: QsaScratch,
    sdpa_partials: Tensor,
    sdpa_stats: Tensor,
}

/// Continuous-batching scratch implementing [`rows::BatchScratch`] for
/// [`Qwen4ExpGraphExec`]. Pre-allocates the small-batch `PrefillScratch` so
/// [`Qwen4ExpGraphExec::encode_batch_layout`] never allocates.
pub(crate) struct Qwen4ExpGraphBatchScratch {
    pub(crate) scratch: Qwen4ExpGraphScratch,
    prefill: PrefillScratch,
    row_attn: Vec<RowAttnScratch>,
    session_samplers: Vec<SamplerScratch>,
    logits: Tensor,
    draws: Tensor,
    tokens: Tensor,
}

impl Qwen4ExpGraphBatchScratch {
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        capacity: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let slots = exec.max_batch_rows().max(1);
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let splits = sdpa_split64_scratch_splits(cfg.indexer.dense_limit());
        let row_attn = (0..slots)
            .map(|_| {
                Ok(RowAttnScratch {
                    qsa: QsaScratch::new(ctx, cfg, MAX_SEQ, 1)?,
                    sdpa_partials: Tensor::zeros(ctx, &[nq, splits, hd], DType::F32)?,
                    sdpa_stats: Tensor::zeros(ctx, &[nq, splits, 2], DType::F32)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let prefill = PrefillScratch::new(
            ctx,
            cfg,
            slots,
            MAX_SEQ,
            exec.ple_table(),
            exec.kv_format,
        )?;
        let mut session_samplers = Vec::new();
        scheduling::resize_slots(&mut session_samplers, slots, || {
            SamplerScratch::new(ctx, cfg.vocab_size)
        })?;
        Ok(Self {
            scratch: exec.new_scratch(ctx, capacity)?,
            prefill,
            row_attn,
            session_samplers,
            logits: Tensor::zeros(ctx, &[slots, cfg.vocab_size], DType::F32)?,
            draws: Tensor::zeros(ctx, &[slots], DType::U32)?,
            tokens: Tensor::zeros(ctx, &[slots], DType::U32)?,
        })
    }

    pub(crate) fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers { tokens: &self.tokens, logits: &self.logits, draws: &self.draws }
    }

    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.session_samplers.get(slot)
    }

    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        slots: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut self.session_samplers, slots, || {
            SamplerScratch::new(ctx, exec.cfg.vocab_size)
        })
    }

    pub(crate) fn move_sampler_counts(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        if let CountsSlot::Batch(i) = to
            && self.session_samplers.get(i).is_none()
            && i < exec.max_batch_rows()
        {
            self.resize_session_slots(ctx, exec, i + 1)?;
        }
        scheduling::swap_session_sampler(
            &mut self.scratch.sampler,
            &mut self.session_samplers,
            from,
            to,
        )
    }
}

impl rows::BatchScratch for Qwen4ExpGraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        Qwen4ExpGraphBatchScratch::buffers(self)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        Qwen4ExpGraphBatchScratch::sampler_at(self, slot)
    }
}

// --- main executor ---------------------------------------------------------

#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Qwen4ExpGraphState,
    offset: usize,
    len: usize,
}

struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
}

impl<'a> ExecLayout<'a> {
    fn len(&self) -> usize {
        self.total_len
    }

    fn runs(&self) -> impl Iterator<Item = ExecRun<'a>> + Clone + '_ {
        self.runs.iter().copied()
    }
}

/// Standalone Qwen3.8-Flash-Next / Qwen4-35B-A3B execution engine driven by a
/// validated [`ModelGraphSpec`].
pub(crate) struct Qwen4ExpGraphExec {
    cfg: Qwen4ExpConfig,
    checkpoint_id: String,
    #[allow(dead_code)]
    mapped: Mapped,
    weight_buffers: Vec<Buffer>,
    embed_tokens: LinearWeights,
    lm_head: LinearWeights,
    final_mixer: HcW,
    layers: Vec<LayerW>,
    hasher: Option<NgramHasher>,
    attn_scale: f32,
    gdn_scale: f32,
    gdn_gate: GdnGate,
    kv_format: KvFormat,
    prefill_chunk: usize,
    context_cap: usize,
}

impl Qwen4ExpGraphExec {
    /// Opens and zero-copy maps a Qwen4 GGUF (`qwen4exp` / `qwen4_exp` /
    /// `qwen4_moe`) using the validated [`ModelGraphSpec`].
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        let kv_format = std::env::var("LILY_KV_CACHE")
            .ok()
            .map(|v| v.parse::<KvFormat>())
            .transpose()?
            .unwrap_or_default();
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, kv_format, None)
    }

    /// [`Self::load_gguf`] with explicit K/V cache format and optional n-gram
    /// table checkpoint path.
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        kv_format: KvFormat,
        ngram_checkpoint: Option<&Path>,
    ) -> Result<Self> {
        ensure!(
            matches!(
                spec.arch_family.as_str(),
                QWEN4EXP_GGUF_ARCH | "qwen4_exp" | "qwen4_moe"
            ),
            "Qwen4ExpGraphExec expected arch_family qwen4exp/qwen4_exp/qwen4_moe, got {:?}",
            spec.arch_family
        );
        let cfg = config_from_gguf(gguf)?;
        ensure!(
            spec.dims.num_layers == cfg.num_hidden_layers
                && spec.layer_schedule.len() == cfg.num_hidden_layers,
            "spec layer count ({} / schedule {}) does not match GGUF block_count {}",
            spec.dims.num_layers,
            spec.layer_schedule.len(),
            cfg.num_hidden_layers
        );
        ensure!(
            spec.dims.hidden_size == cfg.hidden_size
                && spec.dims.vocab_size == cfg.vocab_size,
            "spec dims (hidden={}, vocab={}) do not match GGUF (hidden={}, vocab={})",
            spec.dims.hidden_size,
            spec.dims.vocab_size,
            cfg.hidden_size,
            cfg.vocab_size
        );
        ensure!(
            spec.dims.num_attention_heads == cfg.num_attention_heads,
            "spec num_attention_heads {} does not match GGUF {}",
            spec.dims.num_attention_heads,
            cfg.num_attention_heads
        );
        ensure!(
            cfg.linear_key_head_dim == GDN_HEAD_DIM
                && cfg.linear_value_head_dim == GDN_HEAD_DIM,
            "GDN head dim {} unsupported (kernel expects {GDN_HEAD_DIM})",
            cfg.linear_key_head_dim
        );
        ensure!(
            cfg.indexer.head_dim == INDEXER_D,
            "indexer head dim {} unsupported (kernel expects {INDEXER_D})",
            cfg.indexer.head_dim
        );
        validate_schema(gguf, &cfg, false)?;

        let generation = checkpoint::file_generation(&gguf.path)?;
        let ngram_path = match &cfg.ple {
            Some(_) => Some(resolve_ngram_source(&gguf.path, gguf, ngram_checkpoint)?),
            None => None,
        };
        let table = match (&cfg.ple, ngram_path.as_deref()) {
            (Some(p), Some(src)) => Some(open_ngram_table(src, p)?),
            _ => None,
        };
        let id = gguf_identity(gguf, ngram_path.as_deref(), None)?;
        ensure!(
            checkpoint::file_generation(&gguf.path)? == generation,
            "checkpoint {} changed during load",
            gguf.path.display()
        );
        let checkpoint_id = format!("gguf-{id}-{generation}");

        let trunk_layers = cfg.num_hidden_layers;
        let recording = ctx.record_buffers()?;
        let mapped = Mapped::map_only(ctx, gguf, |t| {
            t.name != NGRAM_TABLE
                && !COPIED_SUFFIXES.iter().any(|c| t.name.ends_with(c))
                && !block_index(&t.name).is_some_and(|il| il >= trunk_layers)
        })?;

        let loader = GgufLoader { ctx, g: gguf, m: &mapped, cfg: &cfg };
        let embed_name = resolve_name_or_default(
            gguf,
            &spec.embeddings.embed_tokens,
            "token_embd.weight",
        );
        let head_spec = spec.embeddings.lm_head.as_deref().unwrap_or("output.weight");
        let head_name = resolve_name_or_default(gguf, head_spec, "output.weight");
        let embed_tokens = mapped_linear(&mapped, &[&embed_name])?;
        let lm_head = mapped_linear(&mapped, &[&head_name])?;
        embed_tokens.expect_features(cfg.vocab_size, cfg.hidden_size, "token_embd")?;
        lm_head.expect_features(cfg.vocab_size, cfg.hidden_size, "lm_head")?;
        let final_mixer = loader.hc_with_norm(
            "output_",
            "hc",
            &resolve_name_or_default(
                gguf,
                &spec.embeddings.final_norm,
                "output_hc_norm.weight",
            ),
            false,
        )?;

        let mut table_slot = table;
        let mut layers = Vec::with_capacity(trunk_layers);
        for (il, &kind) in cfg.layer_types.iter().enumerate() {
            let b = format!("blk.{il}.");
            let names = extract_layer_names(spec, il)?;
            let ple_tbl = if cfg.ple.as_ref().is_some_and(|p| p.layer == il) {
                table_slot.take()
            } else {
                None
            };
            let ple = ple_tbl.map(|t| loader.ple(&b, t).map(Box::new)).transpose()?;
            let attn_hc = loader.hc_with_norm(&b, "hc_attn", &names.attn_norm, true)?;
            let mixer = match kind {
                LayerType::LinearAttention => MixerW::Gdn(Box::new(loader.gdn(&b)?)),
                LayerType::FullAttention => {
                    MixerW::Attn(Box::new(loader.attn(&b, &names)?))
                }
            };
            let mlp_hc = loader.hc_with_norm(&b, "hc_ffn", &names.ffn_norm, true)?;
            let ffn = loader.ffn(&b, &names)?;
            layers.push(LayerW { ple, attn_hc, mixer, mlp_hc, ffn });
        }

        let mut weight_buffers = mapped.buffers();
        for buf in recording.finish() {
            if !weight_buffers.iter().any(|existing| Rc::ptr_eq(existing, &buf)) {
                weight_buffers.push(buf);
            }
        }

        let hasher = match &cfg.ple {
            Some(p) => Some(NgramHasher::new(
                &p.layer_multipliers,
                &p.head_vocab_sizes,
                &p.head_offsets,
                p.heads_per_ngram,
                p.eos_token_id,
            )?),
            None => None,
        };
        let gdn_gate = match cfg.gdn_gate {
            GateAct::Silu => GdnGate::Silu,
            GateAct::Sigmoid => GdnGate::Sigmoid,
        };
        let attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let gdn_scale = 1.0 / (cfg.linear_key_head_dim as f32).sqrt();
        let context_cap = max_seq.max(1).min(cfg.max_position_embeddings).min(MAX_SEQ);
        Ok(Self {
            cfg,
            checkpoint_id,
            mapped,
            weight_buffers,
            embed_tokens,
            lm_head,
            final_mixer,
            layers,
            hasher,
            attn_scale,
            gdn_scale,
            gdn_gate,
            kv_format,
            prefill_chunk: configured_prefill_chunk(),
            context_cap,
        })
    }

    pub(crate) fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    #[allow(dead_code)]
    pub(crate) fn max_seq(&self) -> usize {
        self.context_cap
    }

    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.cfg.eos_token_id.as_vec()
    }

    pub(crate) fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    #[allow(dead_code)]
    pub(crate) fn set_kv_format(&mut self, format: KvFormat) {
        self.kv_format = format;
    }

    pub(crate) fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    #[allow(dead_code)]
    pub(crate) fn set_prefill_chunk(&mut self, chunk: usize) -> Result<()> {
        ensure!(
            chunk.is_power_of_two() && (256..=PREFILL_CHUNK * 2).contains(&chunk),
            "prefill chunk {chunk}: must be a power of two in 256..={}",
            PREFILL_CHUNK * 2
        );
        self.prefill_chunk = chunk;
        Ok(())
    }

    fn ple_table(&self) -> Option<&NgramTable> {
        self.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| &p.table)
    }

    #[allow(dead_code)]
    pub(crate) fn ngram_table_bytes(&self) -> Option<u64> {
        Some(match self.ple_table()? {
            NgramTable::Paged(table) => table.bytes(),
            NgramTable::Resident(t) => {
                (t.codes.byte_len() + t.scales.byte_len() + t.biases.byte_len()) as u64
            }
        })
    }

    #[allow(dead_code)]
    pub(crate) fn paged_table(&self) -> Option<Arc<PagedTable>> {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => Some(table.clone()),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn paged_storage_bytes(&self) -> usize {
        match self.ple_table() {
            Some(NgramTable::Paged(table)) => table.bytes() as usize,
            _ => 0,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.weight_buffers.iter().map(Rc::as_ref).collect()
    }

    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.weight_buffers.clone()
    }

    pub(crate) fn bytes_per_token(&self) -> usize {
        let cfg = &self.cfg;
        let attn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::FullAttention))
            .count();
        attn_layers
            * (2 * cfg.num_key_value_heads * self.kv_format.row_bytes(cfg.head_dim)
                + INDEXER_D * 2
                + INDEXER_D * 2 / cfg.indexer.compress_ratio)
    }

    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        compute_session_bytes(&self.cfg, self.kv_format, capacity, checkpoints)
            .unwrap_or(usize::MAX as u64) as usize
    }

    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        compute_session_peak(&self.cfg, self.kv_format, capacity, checkpoints)
            .unwrap_or(usize::MAX as u64) as usize
    }

    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let capacity = max_seq.max(1).min(self.context_cap).min(MAX_SEQ);
        self.session_peak(capacity, checkpoints)
    }

    pub(crate) fn max_batch_rows(&self) -> usize {
        HC_FUSED_MAX_ROWS.min(scheduling::DEFAULT_MAX_BATCH)
    }

    pub(crate) fn persistence_format(&self) -> String {
        let cfg = &self.cfg;
        let kv_format = match self.kv_format {
            KvFormat::Bf16 => String::new(),
            other => format!(";kv_format={}", other.name()),
        };
        format!(
            "{};layers={};kv={}x{};indexer={}/{};mtp=false{kv_format};checkpoint={}",
            crate::qwen4exp::config::FORMAT,
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            INDEXER_D,
            cfg.indexer.compress_ratio,
            self.checkpoint_id
        )
    }

    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Qwen4ExpGraphSnapshot> {
        let cfg = &self.cfg;
        let pos = checkpoint::read_position(r, MAX_SEQ)?;
        let heads = cfg.linear_num_value_heads;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let gdn_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::LinearAttention))
            .count();
        let mut gdn_states = Vec::with_capacity(gdn_layers);
        let mut gdn_windows = Vec::with_capacity(gdn_layers);
        for _ in 0..gdn_layers {
            let state = Tensor::zeros(
                ctx,
                &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                GDN_STATE_DTYPE,
            )?;
            state.fill_from(r)?;
            let window = Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?;
            window.fill_from(r)?;
            gdn_states.push(state);
            gdn_windows.push(window);
        }
        let ple = match &cfg.ple {
            Some(p) => {
                let mut hist = [0u8; 8];
                r.read_exact(&mut hist)?;
                let h = [
                    u32::from_le_bytes(hist[..4].try_into()?),
                    u32::from_le_bytes(hist[4..].try_into()?),
                ];
                let window = Tensor::zeros(
                    ctx,
                    &[cfg.hc_width(), p.conv_state_len()],
                    DType::BF16,
                )?;
                window.fill_from(r)?;
                Some((h, window))
            }
            None => None,
        };
        expect_layout_end(r, "Qwen4Exp graph snapshot")?;
        Ok(Qwen4ExpGraphSnapshot { pos, gdn_states, gdn_windows, ple })
    }

    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphState> {
        let max_capacity = self.context_cap.min(MAX_SEQ);
        let capacity = round_capacity(capacity.max(1).min(max_capacity))?;
        let cfg = &self.cfg;
        let c = cfg.gdn_conv_channels();
        let kd = cfg.linear_conv_kernel_dim;
        let heads = cfg.linear_num_value_heads;
        let ratio = cfg.indexer.compress_ratio;
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                MixerW::Gdn(_) => Ok(LayerState::Gdn {
                    state: Tensor::zeros(
                        ctx,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                        GDN_STATE_DTYPE,
                    )?,
                    conv_windows: [
                        Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?,
                        Tensor::zeros(ctx, &[c, kd - 1], DType::BF16)?,
                    ],
                }),
                MixerW::Attn(_) => alloc_attn_caches(
                    ctx,
                    self.kv_format,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    ratio,
                    capacity,
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple = cfg
            .ple
            .as_ref()
            .map(|p| {
                let s = p.conv_state_len();
                Ok::<_, anyhow::Error>(PleState {
                    hist: [p.eos_token_id, p.eos_token_id],
                    conv_windows: [
                        Tensor::zeros(ctx, &[cfg.hc_width(), s], DType::BF16)?,
                        Tensor::zeros(ctx, &[cfg.hc_width(), s], DType::BF16)?,
                    ],
                    eos: p.eos_token_id,
                })
            })
            .transpose()?;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Ok(Qwen4ExpGraphState {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            pos: 0,
            capacity,
            max_capacity,
            rope_delta: 0,
            layers,
            conv_slot: 0,
            ple,
            kv_format: self.kv_format,
            kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            ratio,
        })
    }

    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphScratch> {
        Qwen4ExpGraphScratch::new(ctx, self, capacity)
    }

    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Qwen4ExpGraphBatchScratch> {
        Qwen4ExpGraphBatchScratch::new(ctx, self, capacity)
    }

    // --- n-gram staging / gather -------------------------------------------

    fn stage_ngram(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hist: [u32; 2],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        hasher.ids(tokens, hist, &mut ids);
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    fn stage_ngram_rows(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hists: &[[u32; 2]],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().expect("PLE weights without hasher");
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        for (&token, &hist) in tokens.iter().zip(hists) {
            hasher.ids(&[token], hist, &mut ids);
        }
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                stage.fill(table, &ids)
            }
        }
    }

    fn gather_ngram(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        rows: usize,
    ) -> Result<()> {
        let heads = self.cfg.ple.as_ref().expect("PLE config").ngram_heads();
        match &w.table {
            NgramTable::Resident(table) => {
                ple::ple_gather_quant(ctx, pass, table, &p.ids, heads, &p.emb)
            }
            NgramTable::Paged(_) => {
                let stage = p.stage.as_ref().expect("paged table without staging");
                if stage.is_gguf() {
                    let q = stage.as_qweight(rows * heads)?;
                    dequant_bf16(ctx, pass, &q, &p.emb)
                } else {
                    let staged = stage.as_table(rows * heads)?;
                    ple::ple_gather_quant(ctx, pass, &staged, &p.ids, heads, &p.emb)
                }
            }
        }
    }

    /// Host-side preparation for the single-token decode step consuming
    /// `token` (stages PLE n-gram rows and advances the hash history).
    pub(crate) fn prepare_step_inputs(
        &self,
        state: &mut Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab_size)?;
        if let (Some(pst), Some(p)) = (&mut state.ple, &scratch.ple) {
            let w = self
                .layers
                .iter()
                .find_map(|l| l.ple.as_deref())
                .expect("PLE state without weights");
            self.stage_ngram(w, p, &[token], pst.hist)?;
            pst.hist = NgramHasher::advance(pst.hist, &[token]);
        }
        Ok(())
    }

    /// Host-side PLE staging for a continuous batch of single-token rows.
    #[allow(dead_code)]
    pub(crate) fn stage_batch_inputs(
        &self,
        batch_scratch: &Qwen4ExpGraphBatchScratch,
        rows: &mut [BatchRow<'_, Qwen4ExpGraphState>],
    ) -> Result<()> {
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p)) = (ple_w, &batch_scratch.prefill.ple) {
            let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
            let hists = rows
                .iter()
                .map(|r| r.state.ple.as_ref().map(|pst| pst.hist))
                .collect::<Option<Vec<_>>>()
                .context("PLE weights without PLE state")?;
            let p_view = p.rows(rows.len())?;
            self.stage_ngram_rows(w, &p_view, &tokens, &hists)?;
        }
        for row in rows.iter_mut() {
            if let Some(pst) = &mut row.state.ple {
                pst.hist = NgramHasher::advance(pst.hist, &[row.token]);
            }
        }
        Ok(())
    }

    /// Host-side PLE staging for extracted `(state, token)` batch rows.
    pub(crate) fn stage_batch_runs(
        &self,
        batch_scratch: &Qwen4ExpGraphBatchScratch,
        rows: &mut [(&mut Qwen4ExpGraphState, u32)],
    ) -> Result<()> {
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p)) = (ple_w, &batch_scratch.prefill.ple) {
            let tokens: Vec<u32> = rows.iter().map(|&(_, tok)| tok).collect();
            let hists = rows
                .iter()
                .map(|(st, _)| st.ple.as_ref().map(|pst| pst.hist))
                .collect::<Option<Vec<_>>>()
                .context("PLE weights without PLE state")?;
            let p_view = p.rows(rows.len())?;
            self.stage_ngram_rows(w, &p_view, &tokens, &hists)?;
        }
        for (st, tok) in rows.iter_mut() {
            if let Some(pst) = &mut st.ple {
                pst.hist = NgramHasher::advance(pst.hist, &[*tok]);
            }
        }
        Ok(())
    }

    // --- HC helpers --------------------------------------------------------

    fn hc_read_fast_supported(
        &self,
        ctx: &MetalContext,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        prev_branch: Option<&Tensor>,
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
            if let Some((down, up, inject)) = hc.gguf_parts()
                && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            {
                return crate::kernels::qwen_gguf::hc_read_fast_supports(
                    ctx, down, up, inject, h, g,
                ) && hyper.binding().1.is_multiple_of(16)
                    && hc.norm.binding().1.is_multiple_of(16)
                    && out.hn.binding().1.is_multiple_of(16)
                    && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16));
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (ctx, hc, hyper, out, prev_branch);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_decode_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        s: &Qwen4ExpGraphScratch,
        inject_branch: bool,
    ) -> Result<()> {
        let prev = if inject_branch { Some(&s.branch_out) } else { None };
        #[cfg(target_os = "linux")]
        if self.hc_read_fast_supported(ctx, hc, &s.hyper, &s.hc, prev)
            && let Some((down, up, inject)) = hc.gguf_parts()
        {
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                &s.hyper,
                prev,
                &hc.norm,
                down,
                inject,
                up,
                &s.hc.hn,
                &s.hc.act,
                &s.hc.inj,
                &s.hc.mixed,
                self.cfg.hidden_size,
                self.cfg.hc_count,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                1,
            )?;
            return pass.level_barrier(&[&s.hc.mixed]);
        }
        if let Some(branch) = prev {
            hc_inject_bf16(
                ctx,
                pass,
                &s.hyper,
                branch,
                &s.hc.inj,
                self.cfg.hidden_size,
                self.cfg.hc_count,
            )?;
            pass.level_barrier(&[&s.hyper])?;
        }
        self.hc_read_one(ctx, pass, hc, &s.hyper, &s.hc)
    }

    fn hc_read_one(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
    ) -> Result<()> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let Some((down, up, inject)) = hc.affine() else {
            if let Some((down, up, inject)) = hc.gguf_parts()
                && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && {
                    let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                    let up_align = match up.ty {
                        GgmlType::F16 | GgmlType::Bf16 => 8,
                        GgmlType::Q8_0 => 32,
                        _ => 256,
                    };
                    g <= 4
                        && h.is_multiple_of(down_align)
                        && down.rows.is_multiple_of(up_align)
                }
            {
                hc_read_gguf(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    down,
                    inject,
                    up,
                    &out.down,
                    &out.inj,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    g,
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    1,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            return self
                .hc_read_rows_with_inject(ctx, pass, hc, hyper, out, 1, hyper, None);
        };
        hc_read_down_q8(
            ctx,
            pass,
            hyper,
            &hc.norm,
            down,
            inject,
            &out.down,
            &out.inj,
            &out.inv_rms,
            h,
            g,
            self.cfg.rms_norm_eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms])?;
        hc_read_up_mix_q8(
            ctx,
            pass,
            up,
            &out.down,
            hyper,
            &hc.norm,
            &out.inv_rms,
            &out.mixed,
            h,
            g,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_rows_with_inject(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
        prev_branch: Option<&Tensor>,
    ) -> Result<()> {
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        #[cfg(target_os = "linux")]
        if let Some((down, up, inject)) = hc.gguf_parts()
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && crate::kernels::qwen_gguf::hc_read_fast_supports(
                ctx, down, up, inject, h, g,
            )
            && (1..=crate::kernels::qwen_gguf::hc_read_fast_max_rows(
                ctx, down, up, inject, &out.hn, &out.act, h, g,
            ))
                .contains(&m)
            && hyper.binding().1.is_multiple_of(16)
            && hc.norm.binding().1.is_multiple_of(16)
            && out.hn.binding().1.is_multiple_of(16)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16))
        {
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                hyper,
                prev_branch,
                &hc.norm,
                down,
                inject,
                up,
                &out.hn,
                &out.act,
                &out.inj,
                &out.mixed,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        if let Some((down, up, inject)) = hc.gguf_parts()
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && {
                let max_m = if down.ty == GgmlType::Q8_0
                    && matches!(
                        up.ty,
                        GgmlType::Bf16
                            | GgmlType::Q8_0
                            | GgmlType::Q4K
                            | GgmlType::Q5K
                            | GgmlType::Q6K
                    )
                    && ctx.shader_int8()
                {
                    GEMV_MAX_ROWS_WIDE
                } else {
                    GEMV_MAX_ROWS
                };
                let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                let up_align = match up.ty {
                    GgmlType::F16 | GgmlType::Bf16 => 8,
                    GgmlType::Q8_0 => 32,
                    _ => 256,
                };
                m <= max_m
                    && g <= 4
                    && h.is_multiple_of(down_align)
                    && down.rows.is_multiple_of(up_align)
            }
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            hc_read_gguf(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                up,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        if let Some((down, up, inject)) = hc.affine()
            && m <= HC_FUSED_MAX_ROWS
            && fused_read_supported(down, up, inject, h, g)
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            hc_read_down_q8_rows(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.act,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms, &out.act])?;
            #[cfg(target_os = "linux")]
            if std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && crate::kernels::hc::hc_read_up_mix_fast_supported(
                    up, &out.act, h, g, m,
                )
            {
                crate::kernels::hc::hc_read_up_mix_fast_q8_g4(
                    ctx,
                    pass,
                    up,
                    &out.act,
                    hyper,
                    &hc.norm,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    m,
                    NORM_WEIGHT_BIAS,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            hc_read_up_mix_q8_rows(
                ctx,
                pass,
                up,
                &out.act,
                hyper,
                &hc.norm,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                NORM_WEIGHT_BIAS,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        let inv_g = 1.0 / g as f32;
        #[cfg(target_os = "linux")]
        let fused_inj_q8 = if m > GEMV_MAX_ROWS
            && ctx.max_workgroup_invocations() >= 256
            && std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0")
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && hyper.binding().1.is_multiple_of(4)
            && hc.norm.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(4))
            && let Some((_, _, Some(inject))) = hc.gguf_parts()
            && inject.ty == GgmlType::Q8_0
            && inject.rows == g
            && inject.cols == g * h
        {
            Some(inject)
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        if let Some(inject) = fused_inj_q8 {
            if let Some(branch) = prev_branch {
                crate::kernels::qwen_gguf::hc_inject_rmsnorm_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    branch,
                    &out.inj,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[hyper, &out.hn, &out.inj])?;
            } else {
                crate::kernels::qwen_gguf::rmsnorm_grouped_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    self.cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[&out.hn, &out.inj])?;
            }
            if let Some((down, _, _)) = hc.gguf_parts()
                && m > GEMV_MAX_ROWS
                && !ctx.matrix_units()
                && ctx.matrix8_bf16()
                && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
                && matches!(down.ty, GgmlType::Q8_0 | GgmlType::Bf16)
                && down.cols.is_multiple_of(32)
                && out.hn.binding().1.is_multiple_of(4)
                && out.act.binding().1.is_multiple_of(4)
            {
                crate::kernels::qwen_gguf::hc_down_silu_prefill_m8(
                    ctx, pass, &out.hn, down, &out.act, m, inv_g,
                )?;
                pass.level_barrier(&[&out.act])?;
            } else {
                project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
                pass.level_barrier(&[&out.down])?;
                silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
                pass.level_barrier(&[&out.act])?;
            }
        } else {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(not(target_os = "linux"))]
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                self.cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(target_os = "linux")]
        if m > GEMV_MAX_ROWS
            && !ctx.matrix_units()
            && ctx.matrix8_bf16()
            && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
            && let Some((_, up, _)) = hc.gguf_parts()
            && matches!(up.ty, GgmlType::Q8_0 | GgmlType::Bf16)
            && g <= 4
            && h.is_multiple_of(32)
            && up.cols.is_multiple_of(32)
            && out.act.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && out.mixed.binding().1.is_multiple_of(4)
        {
            crate::kernels::qwen_gguf::hc_up_mix_prefill_m8(
                ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        #[cfg(target_os = "linux")]
        if m > GEMV_MAX_ROWS
            && ctx.matrix_units()
            && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
            && let Some((_, up, _)) = hc.gguf_parts()
            && g <= 4
            && h.is_multiple_of(64)
            && up.cols.is_multiple_of(16)
        {
            if up.ty == GgmlType::Bf16 && up.row_bytes == up.cols * 2 {
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            let elems = up.rows.saturating_mul(up.cols);
            if dequant.dtype() == DType::BF16 && dequant.numel() >= elems {
                let staged = dequant.view(0, &[up.rows, up.cols])?;
                dequant_bf16(ctx, pass, up, &staged)?;
                pass.level_barrier(&[&staged])?;
                let staged_w = QWeight::new(staged, GgmlType::Bf16, up.cols, up.rows)?;
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, &staged_w, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
        }
        project_mat(ctx, pass, &out.act, &hc.up, &out.up, dequant)?;
        pass.level_barrier(&[&out.up])?;
        hc_mix_bf16(ctx, pass, &out.up, &out.hn, &out.mixed, h, g)?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    fn project_branch_out(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &LinearWeights,
        branch_out: &Tensor,
        dequant: Option<&Tensor>,
        m: usize,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(hc) = hc_inject {
            if let Some(g) = w.gguf()
                && g.parts.len() == 1
                && crate::kernels::qwen_gguf::gemv_q8_0_hc_inject_supported(
                    ctx,
                    &g.parts[0],
                    x,
                    m,
                    hc.g,
                )
            {
                crate::kernels::qwen_gguf::gemv_q8_0_hc_inject(
                    ctx,
                    pass,
                    x,
                    &g.parts[0],
                    hc,
                    m,
                )?;
                return Ok(true);
            }
            if std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && let Ok(aw) = w.affine()
                && skinny::gemm_skinny_quant_hc_inject_supported(aw, x, m, hc.g)
            {
                skinny::gemm_skinny_quant_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = hc_inject;
        match dequant {
            Some(dq) => project_mat(ctx, pass, x, w, branch_out, dq)?,
            None => linear_gemv(ctx, pass, w, x, branch_out)?,
        }
        Ok(false)
    }

    // --- single-token decode -----------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn ple_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        s: &Qwen4ExpGraphScratch,
    ) -> Result<()> {
        let ple = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, 1)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &s.hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        linear_gemv_sets(
            ctx,
            pass,
            &p.emb,
            &[(&w.key_proj, &p.key), (&w.value_proj, &p.value)],
        )?;
        pass.level_barrier(&[&p.key, &p.value])?;
        if ple::ple_decode_fused_step(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.query_n,
            &p.value,
            &w.norm_conv,
            &pst.conv_windows[conv_slot],
            &w.conv_w,
            &s.hyper,
            h,
            g,
            ple.ngram_size,
            eps,
            NORM_WEIGHT_BIAS,
        )? {
            return pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]]);
        }
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        ple::ple_conv1d_step(
            ctx,
            pass,
            &pst.conv_windows[conv_slot],
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            &s.hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]])
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        s: &Qwen4ExpGraphScratch,
        gdn_state: &Tensor,
        conv_window: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        linear_gemv(ctx, pass, &w.in_proj, &s.hc.mixed, &s.gdn_in)?;
        pass.level_barrier(&[&s.gdn_in])?;
        #[cfg(target_os = "linux")]
        let did_fused_step = crate::kernels::gdn::gdn_step_conv_gated_fused(
            ctx,
            pass,
            &s.qkv,
            conv_window,
            &w.conv_w,
            &s.a,
            &s.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &s.z,
            &w.norm_w,
            &s.gdn_gated,
            self.gdn_scale,
            self.cfg.linear_num_key_heads,
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;
        if did_fused_step {
            pass.level_barrier(&[&s.gdn_gated, gdn_state, conv_window])?;
        } else {
            conv1d_step(ctx, pass, conv_window, &s.qkv, &w.conv_w, &s.qkv_conv)?;
            pass.level_barrier(&[&s.qkv_conv, conv_window])?;
            gdn_step_gated_fused(
                ctx,
                pass,
                &s.qkv_conv,
                &s.a,
                &s.b,
                &w.a_log,
                &w.dt_bias,
                gdn_state,
                &s.z,
                &w.norm_w,
                &s.gdn_gated,
                self.gdn_scale,
                self.cfg.linear_num_key_heads,
                self.cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            pass.level_barrier(&[&s.gdn_gated, gdn_state])?;
        }
        Self::project_branch_out(
            ctx,
            pass,
            &s.gdn_gated,
            &w.out_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        s: &Qwen4ExpGraphScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope_delta: i64,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let len = pos + 1;
        ensure!(
            pos as i64 + rope_delta >= 0,
            "rotary position {pos} + {rope_delta} is negative"
        );
        linear_gemv_sets(
            ctx,
            pass,
            &s.hc.mixed,
            &[(&w.qkv_proj, &s.attn_qkv), (&w.indexer.qk_proj, &s.idx_qk)],
        )?;
        pass.level_barrier(&[&s.attn_qkv, &s.idx_qk])?;
        #[cfg(target_os = "linux")]
        let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
            ctx,
            pass,
            &s.qg,
            &w.q_norm,
            &s.q,
            &s.gate,
            &s.k_new,
            &w.k_norm,
            k_cache,
            &s.v_new,
            v_cache,
            &s.idx_qk,
            &w.indexer.q_norm,
            &s.idx_q,
            idx_keys,
            cfg.num_attention_heads,
            idx.n_heads,
            rot,
            pos,
            1,
            theta,
            eps,
            rope_delta,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_prep = false;
        if !did_fused_prep {
            q_norm_rope_split_decode(
                ctx, pass, &s.qg, &w.q_norm, &s.q, &s.gate, rot, pos, theta, eps,
                rope_delta,
            )?;
            k_norm_rope_scatter_decode(
                ctx, pass, &s.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                rope_delta,
            )?;
            scatter_kv(ctx, pass, v_cache, &s.v_new, pos)?;
            qsa::qsa_prep_q(
                ctx,
                pass,
                &s.idx_qk,
                &w.indexer.q_norm,
                &s.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &s.idx_qk, idx_keys, idx.n_heads, pos)?;
        }
        pass.level_barrier(&[
            &s.q,
            &s.gate,
            &k_cache.values,
            &v_cache.values,
            &s.idx_q,
            idx_keys,
        ])?;
        if len.is_multiple_of(idx.compress_ratio) {
            let block = len / idx.compress_ratio - 1;
            qsa::qsa_block_keys(
                ctx,
                pass,
                idx_keys,
                &w.indexer.k_norm,
                blk_keys,
                idx.compress_ratio,
                block,
                1,
                rot,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            pass.level_barrier(&[blk_keys])?;
        }
        if len <= idx.dense_limit() {
            sdpa_decode_split64_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                len,
                self.attn_scale,
                (&s.sdpa_partials, &s.sdpa_stats),
            )?;
        } else {
            let nb = qsa::visible_blocks(pos, idx.compress_ratio);
            qsa::qsa_scores(
                ctx,
                pass,
                &s.idx_q,
                blk_keys,
                &s.qsa.scores,
                idx.n_heads,
                nb,
                pos,
                idx.compress_ratio,
            )?;
            pass.level_barrier(&[&s.qsa.scores])?;
            qsa::qsa_select_blocks(
                ctx,
                pass,
                &s.qsa.scores,
                &s.qsa.sel,
                &s.qsa.n_sel,
                1,
                nb,
                pos,
                idx.compress_ratio,
                idx.block_topk(),
            )?;
            pass.level_barrier(&[&s.qsa.sel, &s.qsa.n_sel])?;
            qsa::qsa_attention_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.qsa.sel,
                &s.qsa.n_sel,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                &s.qsa.split_scratch(),
                1,
                idx.block_topk(),
                idx.compress_ratio,
                pos,
                self.attn_scale,
            )?;
        }
        pass.level_barrier(&[&s.attn_gated])?;
        Self::project_branch_out(
            ctx,
            pass,
            &s.attn_gated,
            &w.o_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }

    /// Encodes a single-token decode step reading the token id from GPU buffer
    /// `token_buf` and writing vocab-sized F32 logits into `out_logits`.
    /// Callers with a PLE layer must call [`Self::prepare_step_inputs`] first.
    /// Returns the open [`ComputePass`] so callers can append GPU sampling.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32
                && out_logits.numel() >= self.cfg.vocab_size,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab_size
        );
        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph decode");
        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let conv_slot = state.conv_slot;

        let ids = token_buf.view(0, &[1])?;
        embed_rows(ctx, &pass, &self.embed_tokens, &ids, &scratch.x)?;
        pass.level_barrier(&[&scratch.x])?;
        hc_broadcast_bf16(ctx, &pass, &scratch.x, &scratch.hyper, h, g)?;
        pass.level_barrier(&[&scratch.hyper])?;

        let mut pending_inject = false;
        let num_layers = self.layers.len();
        for (li, (layer, lstate)) in self.layers.iter().zip(&state.layers).enumerate() {
            if let (Some(ple_w), Some(ple_s), Some(pst)) =
                (&layer.ple, &scratch.ple, &state.ple)
            {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &scratch.hyper,
                        &scratch.branch_out,
                        &scratch.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&scratch.hyper])?;
                    pending_inject = false;
                }
                self.ple_decode(ctx, &pass, ple_w, ple_s, pst, conv_slot, scratch)?;
            }

            self.hc_read_decode_after(
                ctx,
                &pass,
                &layer.attn_hc,
                scratch,
                pending_inject,
            )?;
            pending_inject = false;
            let decode_hc =
                Some(HcInjectTarget { hyper: &scratch.hyper, inj: &scratch.hc.inj, g });
            let mixer_injected = match (&layer.mixer, lstate) {
                (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => self
                    .gdn_decode_branch(
                    ctx,
                    &pass,
                    w,
                    scratch,
                    gs,
                    &conv_windows[conv_slot],
                    decode_hc,
                )?,
                (
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => self.attn_decode_branch(
                    ctx,
                    &pass,
                    w,
                    scratch,
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    state.pos,
                    state.rope_delta,
                    decode_hc,
                )?,
                _ => bail!("layer/state kind mismatch at layer {li}"),
            };
            let defer_attn_inject = if mixer_injected {
                pass.level_barrier(&[&scratch.hyper])?;
                false
            } else {
                pass.level_barrier(&[&scratch.branch_out])?;
                let defer = self.hc_read_fast_supported(
                    ctx,
                    &layer.mlp_hc,
                    &scratch.hyper,
                    &scratch.hc,
                    Some(&scratch.branch_out),
                );
                if !defer {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &scratch.hyper,
                        &scratch.branch_out,
                        &scratch.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&scratch.hyper])?;
                }
                defer
            };

            self.hc_read_decode_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                scratch,
                defer_attn_inject,
            )?;
            let moe_injected = decode_moe(
                ctx,
                &pass,
                &moe_dims(&self.cfg),
                &layer.ffn,
                &DecodeMoeIo {
                    x: &scratch.hc.mixed,
                    out: &scratch.branch_out,
                    mlp_gu: &scratch.mlp_gu,
                    mlp_gate: &scratch.mlp_gate,
                    mlp_up: &scratch.mlp_up,
                    mlp_act: &scratch.mlp_act,
                    hc_inject: decode_hc,
                },
                &scratch.moe,
            )?;
            if moe_injected {
                pass.level_barrier(&[&scratch.hyper])?;
            } else {
                pass.level_barrier(&[&scratch.branch_out])?;
                let next_hc = if li + 1 < num_layers {
                    self.layers[li + 1]
                        .ple
                        .is_none()
                        .then_some(&self.layers[li + 1].attn_hc)
                } else {
                    Some(&self.final_mixer)
                };
                let defer_mlp = next_hc.is_some_and(|hc| {
                    self.hc_read_fast_supported(
                        ctx,
                        hc,
                        &scratch.hyper,
                        &scratch.hc,
                        Some(&scratch.branch_out),
                    )
                });
                if defer_mlp {
                    pending_inject = true;
                } else {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &scratch.hyper,
                        &scratch.branch_out,
                        &scratch.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&scratch.hyper])?;
                }
            }
        }

        self.hc_read_decode_after(
            ctx,
            &pass,
            &self.final_mixer,
            scratch,
            pending_inject,
        )?;
        let out_view = out_logits.view(0, &[self.cfg.vocab_size])?;
        linear_gemv(ctx, &pass, &self.lm_head, &scratch.hc.mixed, &out_view)?;
        pass.level_barrier(&[out_logits])?;
        Ok(pass)
    }

    /// Encodes and commits a single-token decode step reading from `token_buf`
    /// and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Qwen4ExpGraphState,
        scratch: &Qwen4ExpGraphScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
    }

    /// Synchronous single-token decode step for `token`, advancing `state.pos`
    /// and returning vocab-sized F32 logits.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        check_tokens(&[token], self.cfg.vocab_size)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        scratch
            .next_token
            .view(0, &[1])?
            .write_bytes(bytemuck::cast_slice(&[token]))?;
        self.prepare_step_inputs(state, scratch, token)?;
        let token_buf = scratch.next_token.view(0, &[1])?;
        let pending =
            self.encode_decode_step(ctx, state, scratch, &token_buf, &scratch.logits)?;
        pending.wait_polled()?;
        state.pos += 1;
        scratch.logits.to_f32()
    }

    // --- prefill -----------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn ple_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        conv_in: &Tensor,
        conv_out: &Tensor,
        hyper: &Tensor,
        dequant: &Tensor,
        m: usize,
    ) -> Result<()> {
        let ple = self.cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) =
            (self.cfg.hidden_size, self.cfg.hc_count, self.cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, m)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        project_mat(ctx, pass, &p.emb, &w.key_proj, &p.key, dequant)?;
        project_mat(ctx, pass, &p.emb, &w.value_proj, &p.value, dequant)?;
        pass.level_barrier(&[&p.key, &p.value])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        ple::ple_conv1d_prefill(
            ctx,
            pass,
            conv_in,
            conv_out,
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[hyper, conv_out])
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prefill_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        ps: &PrefillScratch,
        dequant: &Tensor,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        project_stack_or_slices(
            ctx,
            pass,
            &ps.hc.mixed,
            &w.in_proj,
            &ps.stack,
            [
                (&w.in_proj_qkv, &ps.qkv),
                (&w.in_proj_z, &ps.z),
                (&w.in_proj_a, &ps.a),
                (&w.in_proj_b, &ps.b),
            ],
            dequant,
        )?;
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
        #[cfg(target_os = "linux")]
        let did_fused_verify = crate::kernels::gdn::gdn_verify_conv_gated_fused(
            ctx,
            pass,
            &ps.qkv,
            conv_in,
            conv_out,
            &w.conv_w,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            self.gdn_scale,
            self.cfg.linear_num_key_heads,
            crate::kernels::gdn::GdnVerifyRollback::None,
            None,
            false,
            self.cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_verify = false;
        if did_fused_verify {
            pass.level_barrier(&[&ps.gdn_gated, gdn_state, conv_out])?;
        } else {
            conv1d_prefill(
                ctx,
                pass,
                conv_in,
                conv_out,
                &ps.qkv,
                &w.conv_w,
                &ps.qkv_conv,
            )?;
            pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
            let staging = ps.gdn_stage.staging();
            gdn_prefill_mid(
                ctx,
                pass,
                &ps.qkv_conv,
                &ps.a,
                &ps.b,
                &w.a_log,
                &w.dt_bias,
                &staging,
                gdn_state,
                &ps.gdn_out,
                self.gdn_scale,
                self.cfg.linear_num_key_heads,
                None,
            )?;
            pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
            gated_rmsnorm(
                ctx,
                pass,
                &ps.gdn_out,
                &ps.z,
                &w.norm_w,
                &ps.gdn_gated,
                self.cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            pass.level_barrier(&[&ps.gdn_gated])?;
        }
        Self::project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        ps: &PrefillScratch,
        dequant: &Tensor,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos_val: usize,
        rope_delta: i64,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let m = ps.m;
        let idx = &cfg.indexer;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let ratio = idx.compress_ratio;
        let pos = Pos::host(pos_val);
        let rope = Rope::Delta(rope_delta);

        let grouped = gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.q_proj, &ps.qg),
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_stack_or_slices(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.qkv_proj,
                &ps.stack,
                [(&w.q_proj, &ps.qg), (&w.k_proj, &ps.k_new), (&w.v_proj, &ps.v_new)],
                dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;

        #[cfg(target_os = "linux")]
        let fused_qk = hd == 256
            && m <= 65535
            && ctx.max_workgroup_invocations() >= 256
            && std::env::var_os("LILY_FUSED_QK_ROWS").is_none_or(|v| v != "0");
        #[cfg(not(target_os = "linux"))]
        let fused_qk = false;
        if fused_qk {
            #[cfg(target_os = "linux")]
            let did_fused_all = crate::kernels::attention::attn_qkv_qsa_prep_q8(
                ctx,
                pass,
                &ps.qg,
                &w.q_norm,
                &ps.q,
                &ps.gate,
                &ps.k_new,
                &w.k_norm,
                k_cache,
                &ps.v_new,
                v_cache,
                &ps.idx_qk,
                &w.indexer.q_norm,
                &ps.idx_q,
                idx_keys,
                nq,
                idx.n_heads,
                rot,
                pos,
                m,
                theta,
                eps,
                rope_delta,
            )?;
            #[cfg(not(target_os = "linux"))]
            let did_fused_all = false;
            if !did_fused_all {
                #[cfg(target_os = "linux")]
                {
                    q_norm_rope_split_rows(
                        ctx, pass, &ps.qg, &w.q_norm, &ps.q, &ps.gate, rot, pos, theta,
                        eps, rope_delta,
                    )?;
                    k_norm_rope_scatter_rows(
                        ctx, pass, &ps.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                        rope_delta,
                    )?;
                }
                scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx.n_heads,
                    rot,
                    pos,
                    theta,
                    eps,
                    rope,
                )?;
                qsa::qsa_scatter_keys(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    idx_keys,
                    idx.n_heads,
                    pos,
                )?;
            }
            pass.level_barrier(&[
                &ps.q,
                &ps.gate,
                &k_cache.values,
                &v_cache.values,
                &ps.idx_q,
                idx_keys,
            ])?;
            let first_block = pos_val / ratio;
            let complete = (pos_val + m) / ratio;
            if complete > first_block {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    first_block,
                    complete - first_block,
                    rot,
                    theta,
                    eps,
                    rope,
                )?;
                pass.level_barrier(&[blk_keys])?;
            }
        } else {
            split_q_gate(ctx, pass, &ps.qg, &ps.q, &ps.gate)?;
            rmsnorm_bf16(
                ctx,
                pass,
                &ps.k_new,
                &w.k_norm,
                &ps.k_new,
                eps,
                NORM_WEIGHT_BIAS,
            )?;
            qsa::qsa_prep_q(
                ctx,
                pass,
                &ps.idx_qk,
                &w.indexer.q_norm,
                &ps.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                rope,
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &ps.idx_qk, idx_keys, idx.n_heads, pos)?;
            pass.level_barrier(&[&ps.q, &ps.gate, &ps.k_new, &ps.idx_q, idx_keys])?;
            rmsnorm_bf16(ctx, pass, &ps.q, &w.q_norm, &ps.q, eps, NORM_WEIGHT_BIAS)?;
            rope_neox(
                ctx,
                pass,
                &ps.k_new,
                cfg.num_key_value_heads,
                rot,
                pos,
                theta,
                rope,
            )?;
            let first_block = pos_val / ratio;
            let complete = (pos_val + m) / ratio;
            if complete > first_block {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    first_block,
                    complete - first_block,
                    rot,
                    theta,
                    eps,
                    rope,
                )?;
            }
            pass.level_barrier(&[&ps.q, &ps.k_new, blk_keys])?;
            rope_neox(ctx, pass, &ps.q, nq, rot, pos, theta, rope)?;
            scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
            scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
            pass.level_barrier(&[&ps.q, &k_cache.values, &v_cache.values])?;
        }

        let dense_kv = |len: usize| -> Result<(&Tensor, &Tensor)> {
            match &ps.kv_staging {
                None => Ok((&k_cache.values, &v_cache.values)),
                Some([ks, vs]) => {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            kv_dequant_q8(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_q8(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Nvfp4 => {
                            kv_dequant_nvfp4(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_nvfp4(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Bf16 => unreachable!("bf16 has no kv_staging"),
                    }
                    pass.level_barrier(&[ks, vs])?;
                    Ok((ks, vs))
                }
            }
        };
        let dense_attn =
            |q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor| -> Result<()> {
                #[cfg(target_os = "linux")]
                if ctx.matrix_units()
                    && q.shape()[0] <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_scratch_numel(
                            q.shape()[0],
                            nq,
                            hd,
                            pos.max + q.shape()[0],
                        )
                {
                    return sdpa_rows_split(
                        ctx,
                        pass,
                        q,
                        k,
                        v,
                        out,
                        pos,
                        self.attn_scale,
                        &ps.attn_rows_split,
                    );
                }
                sdpa_prefill(ctx, pass, q, k, v, out, pos, self.attn_scale)
            };
        let try_dense_split_q8 = |q: &Tensor, out: &Tensor| -> Result<bool> {
            #[cfg(target_os = "linux")]
            {
                let q_rows = q.shape()[0];
                if !ctx.matrix_units()
                    && m <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && k_cache.scales.is_some()
                    && q_rows <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && 32 * (nq / cfg.num_key_value_heads)
                        <= ctx.max_workgroup_invocations()
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_q8_scratch_numel(
                            q_rows,
                            nq,
                            hd,
                            pos.max + q_rows,
                        )
                {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            sdpa_rows_split_q8(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        KvFormat::Nvfp4 => {
                            sdpa_rows_split_nvfp4(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        KvFormat::Bf16 => {}
                    }
                }
            }
            let _ = (q, out);
            Ok(false)
        };

        let dense_rows = idx.dense_limit().saturating_sub(pos.max).min(m);
        if pos.max + m <= idx.dense_limit() {
            if !try_dense_split_q8(&ps.q, &ps.attn_o)? {
                let (k_dense, v_dense) = dense_kv(pos.max + m)?;
                dense_attn(&ps.q, k_dense, v_dense, &ps.attn_o)?;
            }
        } else {
            let sparse_rows = m.saturating_sub(dense_rows);
            let will_use_query = sparse_rows > 0
                && matches!(
                    ps.qsa.route.for_rows(sparse_rows.min(ps.qsa.n_sel.numel())),
                    SparseAttnRoute::Query
                );
            let stage_sparse_bf16 = cfg!(target_os = "linux")
                && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                && will_use_query
                && ps
                    .kv_staging
                    .as_ref()
                    .is_some_and(|[ks, _]| pos.max + m <= ks.shape()[1])
                && std::env::var_os("LILY_QSA_STAGE_BF16").is_none_or(|v| v != "0");
            let staged_kv =
                if stage_sparse_bf16 { Some(dense_kv(pos.max + m)?) } else { None };
            if dense_rows > 0 {
                let q = ps.q.view(0, &[dense_rows, nq, hd])?;
                let out = ps.attn_o.view(0, &[dense_rows, nq, hd])?;
                if staged_kv.is_some() || !try_dense_split_q8(&q, &out)? {
                    let (k_dense, v_dense) = match staged_kv {
                        Some(kv) => kv,
                        None => dense_kv(pos.max + dense_rows)?,
                    };
                    dense_attn(&q, k_dense, v_dense, &out)?;
                }
            }
            let mut gated_in_place = false;
            let qb_cap = ps.qsa.n_sel.numel();
            for q0 in (dense_rows..m).step_by(qb_cap) {
                let qb = qb_cap.min(m - q0);
                let base = pos.offset(q0)?;
                let nb_max = qsa::visible_blocks(base.max + qb - 1, idx.compress_ratio);
                let idx_q = ps.idx_q.view(
                    q0 * idx.n_heads * INDEXER_D,
                    &[qb, idx.n_heads, INDEXER_D],
                )?;
                let q = ps.q.view(q0 * nq * hd, &[qb, nq, hd])?;
                let out = ps.attn_o.view(q0 * nq * hd, &[qb, nq, hd])?;
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q,
                    blk_keys,
                    &ps.qsa.scores,
                    idx.n_heads,
                    nb_max,
                    base,
                    idx.compress_ratio,
                )?;
                pass.level_barrier(&[&ps.qsa.scores])?;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &ps.qsa.scores,
                    &ps.qsa.sel,
                    &ps.qsa.n_sel,
                    qb,
                    nb_max,
                    base,
                    idx.compress_ratio,
                    idx.block_topk(),
                )?;
                pass.level_barrier(&[&ps.qsa.sel, &ps.qsa.n_sel])?;
                match ps.qsa.route.for_rows(qb) {
                    SparseAttnRoute::Split if dense_rows == 0 && qb == m => {
                        qsa::qsa_attention_bf16_gated(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &ps.gate.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &ps.attn_gated.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &out,
                            &ps.qsa.split_scratch(),
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?;
                        gated_in_place = true;
                    }
                    SparseAttnRoute::Split => qsa::qsa_attention(
                        ctx,
                        pass,
                        &q,
                        k_cache,
                        v_cache,
                        &ps.qsa.sel,
                        &ps.qsa.n_sel,
                        &out,
                        &ps.qsa.split_scratch(),
                        qb,
                        idx.block_topk(),
                        idx.compress_ratio,
                        base,
                        self.attn_scale,
                    )?,
                    SparseAttnRoute::Query => match staged_kv {
                        Some((ks, vs)) => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            ks,
                            vs,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                        None if k_cache.kv().format()? == KvFormat::Nvfp4
                            || (!ctx.matrix_units()
                                && k_cache.scales.is_some()
                                && !ctx.shader_int8()) =>
                        {
                            qsa::qsa_attention(
                                ctx,
                                pass,
                                &q,
                                k_cache,
                                v_cache,
                                &ps.qsa.sel,
                                &ps.qsa.n_sel,
                                &out,
                                &ps.qsa.split_scratch(),
                                qb,
                                idx.block_topk(),
                                idx.compress_ratio,
                                base,
                                self.attn_scale,
                            )?
                        }
                        None => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                    },
                }
                if q0 + qb < m {
                    pass.level_barrier(&[&out])?;
                }
            }
            if gated_in_place {
                pass.level_barrier(&[&ps.attn_gated])?;
                return Self::project_branch_out(
                    ctx,
                    pass,
                    &ps.attn_gated,
                    &w.o_proj,
                    &ps.branch_out,
                    Some(dequant),
                    m,
                    hc_inject,
                );
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(dequant),
            m,
            hc_inject,
        )
    }

    /// Feeds prompt `tokens` in chunks of up to `prefill_chunk`. When `logits`
    /// is true, returns the final row's vocab-sized F32 logits.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Qwen4Exp graph prefill");
        check_tokens(tokens, self.cfg.vocab_size)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        scratch.ensure_prefill(ctx, self, tokens.len())?;

        let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        let num_layers = self.layers.len();
        let n_chunks = tokens.len().div_ceil(self.prefill_chunk);

        for (ci, chunk) in tokens.chunks(self.prefill_chunk).enumerate() {
            let is_last = ci + 1 == n_chunks;
            let cap = scratch.prefill.as_ref().expect("allocated above");
            let ps = cap.chunk(chunk)?;
            if let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple) {
                self.stage_ngram(w, p, chunk, pst.hist)?;
            }
            let m = ps.m;
            let pos = state.pos;
            let conv_slot = state.conv_slot;
            let pass = begin_batched(ctx, m)?;
            pass.set_label("qwen4exp graph prefill");

            embed_rows(ctx, &pass, &self.embed_tokens, &ps.ids, &ps.x)?;
            pass.level_barrier(&[&ps.x])?;
            hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
            pass.level_barrier(&[&ps.hyper])?;

            let fuse_epilogue = m <= GEMV_MAX_ROWS_WIDE;
            let mut pending_inject = false;
            for (li, (layer, lstate)) in
                self.layers.iter().zip(&state.layers).enumerate()
            {
                if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple)
                {
                    if pending_inject {
                        hc_inject_bf16(
                            ctx,
                            &pass,
                            &ps.hyper,
                            &ps.branch_out,
                            &ps.hc.inj,
                            h,
                            g,
                        )?;
                        pass.level_barrier(&[&ps.hyper])?;
                        pending_inject = false;
                    }
                    self.ple_batched(
                        ctx,
                        &pass,
                        w,
                        p,
                        &pst.conv_windows[conv_slot],
                        &pst.conv_windows[1 - conv_slot],
                        &ps.hyper,
                        &scratch.dequant,
                        m,
                    )?;
                }

                let prev = if pending_inject { Some(&ps.branch_out) } else { None };
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.attn_hc,
                    &ps.hyper,
                    &ps.hc,
                    m,
                    &scratch.dequant,
                    prev,
                )?;
                let mixer_hc = fuse_epilogue.then_some(HcInjectTarget {
                    hyper: &ps.hyper,
                    inj: &ps.hc.inj,
                    g,
                });
                let mixer_injected = match (&layer.mixer, lstate) {
                    (MixerW::Gdn(w), LayerState::Gdn { state: gs, conv_windows }) => {
                        self.gdn_prefill_branch(
                            ctx,
                            &pass,
                            w,
                            &ps,
                            &scratch.dequant,
                            gs,
                            &conv_windows[conv_slot],
                            &conv_windows[1 - conv_slot],
                            mixer_hc,
                        )?
                    }
                    (
                        MixerW::Attn(w),
                        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                    ) => self.attn_prefill_branch(
                        ctx,
                        &pass,
                        w,
                        &ps,
                        &scratch.dequant,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        pos,
                        state.rope_delta,
                        mixer_hc,
                    )?,
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                };
                if mixer_injected {
                    pass.level_barrier(&[&ps.hyper])?;
                    self.hc_read_rows_with_inject(
                        ctx,
                        &pass,
                        &layer.mlp_hc,
                        &ps.hyper,
                        &ps.hc,
                        m,
                        &scratch.dequant,
                        None,
                    )?;
                } else {
                    pass.level_barrier(&[&ps.branch_out])?;
                    self.hc_read_rows_with_inject(
                        ctx,
                        &pass,
                        &layer.mlp_hc,
                        &ps.hyper,
                        &ps.hc,
                        m,
                        &scratch.dequant,
                        Some(&ps.branch_out),
                    )?;
                }

                let moe_hc = fuse_epilogue.then_some(HcInjectTarget {
                    hyper: &ps.hyper,
                    inj: &ps.hc.inj,
                    g,
                });
                let moe_injected = prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(&self.cfg),
                    &layer.ffn,
                    &PrefillMoeIo {
                        x: &ps.hc.mixed,
                        out: &ps.branch_out,
                        stack: &ps.stack,
                        mlp_gate: &ps.mlp_gate,
                        mlp_up: &ps.mlp_up,
                        mlp_act: &ps.mlp_act,
                        dequant: &scratch.dequant,
                        hc_inject: moe_hc,
                    },
                    &ps.moe,
                )?;
                if moe_injected {
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                } else {
                    pass.level_barrier(&[&ps.branch_out])?;
                    let defer =
                        li + 1 < num_layers && self.layers[li + 1].ple.is_none();
                    if !defer {
                        hc_inject_bf16(
                            ctx,
                            &pass,
                            &ps.hyper,
                            &ps.branch_out,
                            &ps.hc.inj,
                            h,
                            g,
                        )?;
                        pass.level_barrier(&[&ps.hyper])?;
                    }
                    pending_inject = defer;
                }
            }

            if logits && is_last {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                }
                gather_row_bf16(ctx, &pass, &ps.hyper, &scratch.hyper, m - 1)?;
                pass.level_barrier(&[&scratch.hyper])?;
                self.hc_read_decode_after(
                    ctx,
                    &pass,
                    &self.final_mixer,
                    scratch,
                    false,
                )?;
                linear_gemv(
                    ctx,
                    &pass,
                    &self.lm_head,
                    &scratch.hc.mixed,
                    &scratch.logits,
                )?;
                pass.level_barrier(&[&scratch.logits])?;
            }

            pass.end()?.commit()?.wait_polled()?;
            state.pos += m;
            if let Some(pst) = &mut state.ple {
                pst.hist = NgramHasher::advance(pst.hist, chunk);
            }
            state.conv_slot = 1 - state.conv_slot;
        }

        if logits { Ok(Some(scratch.logits.to_f32()?)) } else { Ok(None) }
    }

    // --- continuous batching (rows::DeviceGraph) ---------------------------

    /// Encodes a continuous batch over [`rows::Layout`] into an open
    /// [`ComputePass`], writing vocab-sized F32 logits for all `layout.len()`
    /// rows into `batch_scratch.buffers().logits`. Callers with a PLE layer
    /// must stage the batch's n-gram inputs first via
    /// [`Self::stage_batch_inputs`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        layout: rows::Layout<'_, Qwen4ExpGraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let runs: Vec<(&Qwen4ExpGraphState, usize, usize)> =
            layout.runs().map(|r| (r.state, r.offset, r.len)).collect();
        self.encode_batch_runs(ctx, bs, runs, layout.len(), ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    /// Callers with a PLE layer must stage the batch's n-gram inputs first via
    /// [`Self::stage_batch_runs`].
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        runs: Vec<(&Qwen4ExpGraphState, usize, usize)>,
        total_len: usize,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
        };
        let m = layout.len();
        ensure!(m > 0, "empty batch layout");
        ensure!(
            m <= bs.prefill.m,
            "batch of {m} rows exceeds batch scratch capacity {}",
            bs.prefill.m
        );
        ensure!(
            ids.dtype() == DType::U32 && ids.shape() == [m],
            "batch ids {:?} {:?} do not match {m} rows",
            ids.dtype(),
            ids.shape()
        );
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batch run {}..{} exceeds session capacity {}",
                run.state.pos,
                run.state.pos + run.len,
                run.state.capacity
            );
            ensure!(
                run.state.pos as i64 + run.state.rope_delta >= 0,
                "batch rotary position {} + {} is negative",
                run.state.pos,
                run.state.rope_delta
            );
        }

        let ps = bs.prefill.rows(m)?;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pass = begin_batched(ctx, m)?;
        pass.set_label("qwen4exp graph batch");

        embed_rows(ctx, &pass, &self.embed_tokens, ids, &ps.x)?;
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let dequant = &bs.scratch.dequant;
        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(w), Some(p)) = (&layer.ple, &ps.ple) {
                let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
                let wide = cfg.hc_width();
                let eps = cfg.rms_norm_eps;
                self.gather_ngram(ctx, &pass, w, p, m)?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &w.norm_query,
                    &p.query_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.emb, &p.query_n])?;
                project_mat(ctx, &pass, &p.emb, &w.key_proj, &p.key, dequant)?;
                project_mat(ctx, &pass, &p.emb, &w.value_proj, &p.value, dequant)?;
                pass.level_barrier(&[&p.key, &p.value])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.key,
                    &w.norm_key,
                    &p.key_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.key_n])?;
                ple::ple_gate_value_bf16(
                    ctx, &pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
                )?;
                pass.level_barrier(&[&p.gated])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.gated,
                    &w.norm_conv,
                    &p.gated_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.gated_n])?;
                for run in layout.runs() {
                    let pst = run
                        .state
                        .ple
                        .as_ref()
                        .context("PLE weights without PLE state")?;
                    for within in 0..run.len {
                        let r = run.offset + within;
                        ple::ple_conv1d_step(
                            ctx,
                            &pass,
                            &pst.conv_windows[run.state.conv_slot],
                            &p.gated_n.view(r * wide, &[wide])?,
                            &w.conv_w,
                            &p.gated.view(r * wide, &[wide])?,
                            &ps.hyper.view(r * wide, &[wide])?,
                            ple.ngram_size,
                        )?;
                        if within + 1 < run.len {
                            pass.level_barrier(&[
                                &ps.hyper,
                                &pst.conv_windows[run.state.conv_slot],
                            ])?;
                        }
                    }
                }
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
            )?;
            let hc_target =
                Some(HcInjectTarget { hyper: &ps.hyper, inj: &ps.hc.inj, g });
            let mixer_injected = match &layer.mixer {
                MixerW::Gdn(w) => self.gdn_batch_rows(
                    ctx, &pass, w, li, &layout, &ps, dequant, hc_target,
                )?,
                MixerW::Attn(w) => self.attn_batch_rows(
                    ctx, &pass, w, li, &layout, &ps, bs, dequant, hc_target,
                )?,
            };
            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                hc_inject_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &ps.branch_out,
                    &ps.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
            )?;
            let moe_injected = prefill_moe(
                ctx,
                &pass,
                &moe_dims(cfg),
                &layer.ffn,
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant,
                    hc_inject: hc_target,
                },
                &ps.moe,
            )?;
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                hc_inject_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &ps.branch_out,
                    &ps.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&ps.hyper])?;
            }
        }

        self.hc_read_rows_with_inject(
            ctx,
            &pass,
            &self.final_mixer,
            &ps.hyper,
            &ps.hc,
            m,
            dequant,
            None,
        )?;
        let logits = bs.logits.view(0, &[m, cfg.vocab_size])?;
        project_mat(ctx, &pass, &ps.hc.mixed, &self.lm_head, &logits, dequant)?;
        pass.level_barrier(&[&logits])?;
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_batch_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnW,
        layer: usize,
        layout: &ExecLayout<'_>,
        ps: &PrefillScratch,
        dequant: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let c = cfg.gdn_conv_channels();
        let heads = cfg.linear_num_value_heads;
        let dim_v = heads * cfg.linear_value_head_dim;
        project_stack_or_slices(
            ctx,
            pass,
            &ps.hc.mixed,
            &w.in_proj,
            &ps.stack,
            [
                (&w.in_proj_qkv, &ps.qkv),
                (&w.in_proj_z, &ps.z),
                (&w.in_proj_a, &ps.a),
                (&w.in_proj_b, &ps.b),
            ],
            dequant,
        )?;
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;

        // Collect per-row state/window bindings; runs with multiple tokens
        // execute sequentially on their own state to preserve token order.
        let run_states: Vec<(&Tensor, &Tensor, usize, usize)> = layout
            .runs()
            .map(|run| match &run.state.layers[layer] {
                LayerState::Gdn { state, conv_windows } => {
                    Ok((state, &conv_windows[run.state.conv_slot], run.offset, run.len))
                }
                LayerState::Attn { .. } => {
                    bail!("row {}: layer {layer} state is not recurrent", run.offset)
                }
            })
            .collect::<Result<_>>()?;

        let all_single = run_states.iter().all(|&(_, _, _, len)| len == 1);
        #[cfg(target_os = "linux")]
        let did_fused_step = if all_single
            && let Some((st0, win0, off0, _)) = run_states.first()
        {
            let ok = crate::kernels::gdn::gdn_step_conv_gated_fused(
                ctx,
                pass,
                &ps.qkv.view(*off0 * c, &[c])?,
                win0,
                &w.conv_w,
                &ps.a.view(*off0 * heads, &[heads])?,
                &ps.b.view(*off0 * heads, &[heads])?,
                &w.a_log,
                &w.dt_bias,
                st0,
                &ps.z.view(*off0 * dim_v, &[dim_v])?,
                &w.norm_w,
                &ps.gdn_gated.view(*off0 * dim_v, &[dim_v])?,
                self.gdn_scale,
                cfg.linear_num_key_heads,
                cfg.rms_norm_eps,
                self.gdn_gate,
            )?;
            if ok {
                for &(st, win, off, _) in run_states.iter().skip(1) {
                    let row_ok = crate::kernels::gdn::gdn_step_conv_gated_fused(
                        ctx,
                        pass,
                        &ps.qkv.view(off * c, &[c])?,
                        win,
                        &w.conv_w,
                        &ps.a.view(off * heads, &[heads])?,
                        &ps.b.view(off * heads, &[heads])?,
                        &w.a_log,
                        &w.dt_bias,
                        st,
                        &ps.z.view(off * dim_v, &[dim_v])?,
                        &w.norm_w,
                        &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                        self.gdn_scale,
                        cfg.linear_num_key_heads,
                        cfg.rms_norm_eps,
                        self.gdn_gate,
                    )?;
                    ensure!(row_ok, "gdn_step_conv_gated_fused disagreed on row {off}");
                }
            }
            ok
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;

        if !did_fused_step {
            let max_within =
                run_states.iter().map(|&(_, _, _, l)| l).max().unwrap_or(0);
            for within in 0..max_within {
                for &(st, win, off, len) in &run_states {
                    if within >= len {
                        continue;
                    }
                    let r = off + within;
                    conv1d_step(
                        ctx,
                        pass,
                        win,
                        &ps.qkv.view(r * c, &[c])?,
                        &w.conv_w,
                        &ps.qkv_conv.view(r * c, &[c])?,
                    )?;
                    if !all_single {
                        pass.level_barrier(&[&ps.qkv_conv, win])?;
                        gdn_step_gated_fused(
                            ctx,
                            pass,
                            &ps.qkv_conv.view(r * c, &[c])?,
                            &ps.a.view(r * heads, &[heads])?,
                            &ps.b.view(r * heads, &[heads])?,
                            &w.a_log,
                            &w.dt_bias,
                            st,
                            &ps.z.view(r * dim_v, &[dim_v])?,
                            &w.norm_w,
                            &ps.gdn_gated.view(r * dim_v, &[dim_v])?,
                            self.gdn_scale,
                            cfg.linear_num_key_heads,
                            cfg.rms_norm_eps,
                            self.gdn_gate,
                        )?;
                        pass.level_barrier(&[&ps.gdn_gated, st])?;
                    }
                }
                if all_single {
                    pass.level_barrier(&[&ps.qkv_conv])?;
                    for &(st, _, off, _) in &run_states {
                        gdn_step_gated_fused(
                            ctx,
                            pass,
                            &ps.qkv_conv.view(off * c, &[c])?,
                            &ps.a.view(off * heads, &[heads])?,
                            &ps.b.view(off * heads, &[heads])?,
                            &w.a_log,
                            &w.dt_bias,
                            st,
                            &ps.z.view(off * dim_v, &[dim_v])?,
                            &w.norm_w,
                            &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                            self.gdn_scale,
                            cfg.linear_num_key_heads,
                            cfg.rms_norm_eps,
                            self.gdn_gate,
                        )?;
                    }
                }
            }
        }
        pass.level_barrier(&[&ps.gdn_gated])?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(dequant),
            layout.len(),
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_batch_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        layer: usize,
        layout: &ExecLayout<'_>,
        ps: &PrefillScratch,
        bs: &Qwen4ExpGraphBatchScratch,
        dequant: &Tensor,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let ratio = idx.compress_ratio;
        let (nq, nkv, hd) =
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let nh = idx.n_heads;
        let qk_width = (nh + 1) * INDEXER_D;

        let mut attn_rows: Vec<(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)> =
            Vec::with_capacity(layout.len());
        for run in layout.runs() {
            let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                &run.state.layers[layer]
            else {
                bail!("attention row over a recurrent layer's state at layer {layer}");
            };
            for within in 0..run.len {
                attn_rows.push((
                    k_cache,
                    v_cache,
                    idx_keys,
                    blk_keys,
                    run.state.pos + within,
                    run.state.rope_delta,
                ));
            }
        }
        ensure!(
            attn_rows.len() <= bs.row_attn.len(),
            "more attention rows ({}) than batch scratch ({})",
            attn_rows.len(),
            bs.row_attn.len()
        );

        let grouped = gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.q_proj, &ps.qg),
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_stack_or_slices(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.qkv_proj,
                &ps.stack,
                [(&w.q_proj, &ps.qg), (&w.k_proj, &ps.k_new), (&w.v_proj, &ps.v_new)],
                dequant,
            )?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                dequant,
            )?;
        }
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;

        let q = |r: usize| ps.q.view(r * nq * hd, &[nq, hd]);
        let idx_q = |r: usize| ps.idx_q.view(r * nh * INDEXER_D, &[nh, INDEXER_D]);
        let idx_qk = |r: usize| ps.idx_qk.view(r * qk_width, &[qk_width]);
        let attn_o = |r: usize| ps.attn_o.view(r * nq * hd, &[nq, hd]);

        for (r, &(k_cache, v_cache, idx_keys, _, pos, rope_delta)) in
            attn_rows.iter().enumerate()
        {
            let qg_r = ps.qg.view(r * nq * 2 * hd, &[nq, 2 * hd])?;
            let q_r = q(r)?;
            let gate_r = ps.gate.view(r * nq * hd, &[nq, hd])?;
            let k_r = ps.k_new.view(r * nkv * hd, &[nkv, hd])?;
            let v_r = ps.v_new.view(r * nkv * hd, &[nkv, hd])?;
            let idx_qk_r = idx_qk(r)?;
            let idx_q_r = idx_q(r)?;
            #[cfg(target_os = "linux")]
            let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
                ctx,
                pass,
                &qg_r,
                &w.q_norm,
                &q_r,
                &gate_r,
                &k_r,
                &w.k_norm,
                k_cache,
                &v_r,
                v_cache,
                &idx_qk_r,
                &w.indexer.q_norm,
                &idx_q_r,
                idx_keys,
                nq,
                nh,
                rot,
                pos,
                1,
                theta,
                eps,
                rope_delta,
            )?;
            #[cfg(not(target_os = "linux"))]
            let did_fused_prep = false;
            if !did_fused_prep {
                q_norm_rope_split_decode(
                    ctx, pass, &qg_r, &w.q_norm, &q_r, &gate_r, rot, pos, theta, eps,
                    rope_delta,
                )?;
                k_norm_rope_scatter_decode(
                    ctx, pass, &k_r, &w.k_norm, k_cache, rot, pos, theta, eps,
                    rope_delta,
                )?;
                scatter_kv(ctx, pass, v_cache, &v_r, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &idx_qk_r,
                    &w.indexer.q_norm,
                    &idx_q_r,
                    nh,
                    rot,
                    pos,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                qsa::qsa_scatter_keys(ctx, pass, &idx_qk_r, idx_keys, nh, pos)?;
            }
        }
        pass.level_barrier(&[&ps.q, &ps.gate, &ps.idx_q])?;

        let mut completes = false;
        for &(_, _, idx_keys, blk_keys, pos, rope_delta) in &attn_rows {
            let len = pos + 1;
            if len.is_multiple_of(ratio) {
                qsa::qsa_block_keys(
                    ctx,
                    pass,
                    idx_keys,
                    &w.indexer.k_norm,
                    blk_keys,
                    ratio,
                    len / ratio - 1,
                    1,
                    rot,
                    theta,
                    eps,
                    Rope::Delta(rope_delta),
                )?;
                completes = true;
            }
        }
        if completes {
            pass.level_barrier(&[])?;
        }

        let is_sparse = |row: &(&KvCache, &KvCache, &Tensor, &Tensor, usize, i64)| {
            row.4 + 1 > idx.dense_limit()
        };
        for (r, &(k_cache, v_cache, _, blk_keys, pos, _)) in
            attn_rows.iter().enumerate()
        {
            let rs = &bs.row_attn[r];
            if pos + 1 > idx.dense_limit() {
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q(r)?,
                    blk_keys,
                    &rs.qsa.scores,
                    nh,
                    qsa::visible_blocks(pos, ratio),
                    pos,
                    ratio,
                )?;
            } else {
                sdpa_decode(
                    ctx,
                    pass,
                    &q(r)?,
                    k_cache,
                    v_cache,
                    &attn_o(r)?,
                    pos + 1,
                    self.attn_scale,
                    Some((&rs.sdpa_partials, &rs.sdpa_stats)),
                )?;
            }
        }
        if attn_rows.iter().any(is_sparse) {
            pass.level_barrier(&[])?;
            for (r, row) in
                attn_rows.iter().enumerate().filter(|(_, row)| is_sparse(row))
            {
                let rs = &bs.row_attn[r];
                let pos = row.4;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &rs.qsa.scores,
                    &rs.qsa.sel,
                    &rs.qsa.n_sel,
                    1,
                    qsa::visible_blocks(pos, ratio),
                    pos,
                    ratio,
                    idx.block_topk(),
                )?;
            }
            pass.level_barrier(&[])?;
            for (r, &(k_cache, v_cache, _, _, pos, _)) in
                attn_rows.iter().enumerate().filter(|(_, row)| is_sparse(row))
            {
                let rs = &bs.row_attn[r];
                qsa::qsa_attention(
                    ctx,
                    pass,
                    &q(r)?,
                    k_cache,
                    v_cache,
                    &rs.qsa.sel,
                    &rs.qsa.n_sel,
                    &attn_o(r)?,
                    &rs.qsa.split_scratch(),
                    1,
                    idx.block_topk(),
                    ratio,
                    pos,
                    self.attn_scale,
                )?;
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(dequant),
            attn_rows.len(),
            hc_inject,
        )
    }
}
