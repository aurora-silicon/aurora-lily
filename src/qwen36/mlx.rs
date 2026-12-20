//! Native oMLX / MLX safetensors checkpoint loader for Qwen3.5 and Qwen3.6
//! dense and MoE models (including `mlx-works/Qwen3.5-9B-oQ4e-mtp`).
//!
//! Weights stay in their native packed MLX layout (`2/3/4/5/6/8`-bit affine
//! with `group_size ∈ {32, 64, 128}`, or OCP MXFP8 with `group_size = 32`) via
//! [`QWeight::from_mlx`], executing directly through `src/kernels/mlx_f32.rs`
//! with zero GGUF repacking.
//!
//! Format conversions applied to match `qwen36.comp` (llama.cpp's GGUF math):
//! - Zero-centered RMSNorm weights (`input_layernorm`, `post_attention_layernorm`,
//!   final `norm`, `q_norm`, `k_norm`) are widened to F32 and shifted by `+1.0`;
//!   `linear_attn.norm.weight` (gated RMSNorm) is plain and stays unshifted.
//! - `A_log` is converted to `ssm_a = -exp(A_log)` in F32.
//! - `conv1d.weight` accepts HF `[C, 1, K]`, MLX `[C, K, 1]`, or `[C, K]`
//!   (all share the same contiguous `[C][K]` memory layout) and is widened to F32.
//! - GDN value heads are reordered losslessly from HF/MLX grouped order
//!   (`h / (Hv / Hk)`) to `qwen36.comp`'s tiled order (`h % Hk`) directly on
//!   packed row/column slices (bit-exact across all affine bit widths, group
//!   sizes, and MXFP8).

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};

use super::config::{Config, is_mlx_model_type};
use super::model::{AttnW, FfnW, GdnW, LayerW, Mixer, MoeW, Qwen36Model};
use crate::config::QuantizationConfig;
use crate::gguf::GgmlType;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};
use crate::weights::{LinearWeights, Loader, QuantWeights};

/// Non-trunk tensor prefixes ignored when verifying every checkpoint tensor
/// was consumed (MTP drafter and vision/multimodal towers).
const SKIP_PREFIXES: &[&str] = &[
    "language_model.mtp.",
    "model.language_model.mtp.",
    "mtp.",
    "vision_tower.",
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.visual.",
    "visual.",
    "multi_modal_projector.",
    "mm_projector.",
    "language_model.vision_tower.",
    "model.multi_modal_projector.",
];

/// Returns `true` when `dir` looks like a Qwen3.5/3.6 MLX / oMLX safetensors
/// directory (`config.json` with a supported `model_type` plus an index or
/// single `model.safetensors`).
pub fn is_mlx_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let has_weights = dir.join("model.safetensors.index.json").is_file()
        || dir.join("model.safetensors").is_file();
    if !has_weights {
        return false;
    }
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    val.get("model_type")
        .or_else(|| val.get("text_config").and_then(|t| t.get("model_type")))
        .and_then(|v| v.as_str())
        .is_some_and(is_mlx_model_type)
}

/// Reads and validates an MLX / oMLX Qwen3.5/3.6 checkpoint's `config.json`.
pub fn mlx_config(dir: &Path) -> Result<serde_json::Value> {
    let path = dir.join("config.json");
    let bytes =
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let val: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing {}", path.display()))?;
    Config::from_mlx_json(&val)?;
    Ok(val)
}

/// Derives the served model id for an MLX / oMLX Qwen3.5/3.6 directory.
pub fn served_id(dir: &Path) -> &'static str {
    let is_moe = Config::from_mlx_dir(dir).is_ok_and(|c| c.is_moe());
    if is_moe {
        return "qwen3.6-35b-a3b";
    }
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("qwen3.5");
    let mut id = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() || c == '.' {
            id.push(c);
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
    }
    let id = id.trim_end_matches('-');
    if id.is_empty() { "qwen3.5" } else { Box::leak(id.to_string().into_boxed_str()) }
}

/// Maps a destination tiled value-head index `dst_h` (key head `dst_h % k_heads`)
/// back to its source grouped HF/MLX index (key head `src_h / (v_heads / k_heads)`).
pub(crate) fn v_head_src(dst_h: usize, k_heads: usize, v_heads: usize) -> usize {
    let v_per_k = v_heads / k_heads;
    let k = dst_h % k_heads;
    let v = dst_h / k_heads;
    k * v_per_k + v
}

/// Reorders `[prefix | v_heads * head_dim]` rows of `row_bytes` each from
/// grouped HF/MLX order to tiled `qwen36.comp` order.
pub(crate) fn permute_head_rows_bytes(
    src: &[u8],
    total_rows: usize,
    row_bytes: usize,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<Vec<u8>> {
    let v_rows = v_heads * head_dim;
    ensure!(
        start_row + v_rows == total_rows,
        "head row permute: start_row ({start_row}) + {v_rows} != total_rows ({total_rows})"
    );
    ensure!(
        src.len() == total_rows * row_bytes,
        "head row permute: buffer length {} != expected {}",
        src.len(),
        total_rows * row_bytes
    );
    if v_heads == k_heads {
        return Ok(src.to_vec());
    }
    ensure!(
        k_heads > 0 && v_heads.is_multiple_of(k_heads),
        "head row permute: {v_heads} value heads not divisible by {k_heads} key heads"
    );
    let mut dst = vec![0u8; src.len()];
    let prefix_bytes = start_row * row_bytes;
    dst[..prefix_bytes].copy_from_slice(&src[..prefix_bytes]);
    let head_bytes = head_dim * row_bytes;
    for t in 0..v_heads {
        let g = v_head_src(t, k_heads, v_heads);
        let s_off = prefix_bytes + g * head_bytes;
        let d_off = prefix_bytes + t * head_bytes;
        dst[d_off..d_off + head_bytes].copy_from_slice(&src[s_off..s_off + head_bytes]);
    }
    Ok(dst)
}

/// Reorders `v_heads` contiguous column blocks of `head_bytes` bytes each
/// within every row of length `v_heads * head_bytes` from grouped HF/MLX order
/// to tiled `qwen36.comp` order.
pub(crate) fn permute_head_cols_bytes(
    src: &[u8],
    rows: usize,
    k_heads: usize,
    v_heads: usize,
    head_bytes: usize,
) -> Result<Vec<u8>> {
    let row_bytes = v_heads * head_bytes;
    ensure!(
        src.len() == rows * row_bytes,
        "head col permute: buffer length {} != expected {}",
        src.len(),
        rows * row_bytes
    );
    if v_heads == k_heads {
        return Ok(src.to_vec());
    }
    ensure!(
        k_heads > 0 && v_heads.is_multiple_of(k_heads),
        "head col permute: {v_heads} value heads not divisible by {k_heads} key heads"
    );
    let mut dst = vec![0u8; src.len()];
    for r in 0..rows {
        let base = r * row_bytes;
        for t in 0..v_heads {
            let g = v_head_src(t, k_heads, v_heads);
            let s_off = base + g * head_bytes;
            let d_off = base + t * head_bytes;
            dst[d_off..d_off + head_bytes]
                .copy_from_slice(&src[s_off..s_off + head_bytes]);
        }
    }
    Ok(dst)
}

fn permute_rows_tensor(
    ctx: &MetalContext,
    src: &Tensor,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    if v_heads == k_heads {
        return Ok(src.clone());
    }
    let shape = src.shape();
    let total_rows = shape[0];
    ensure!(total_rows > 0, "cannot permute 0 rows");
    let row_bytes = src.byte_len() / total_rows;
    let out = permute_head_rows_bytes(
        src.contents(),
        total_rows,
        row_bytes,
        start_row,
        k_heads,
        v_heads,
        head_dim,
    )?;
    Tensor::from_bytes(ctx, &out, shape, src.dtype())
}

fn permute_cols_tensor(
    ctx: &MetalContext,
    src: &Tensor,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
    logical_cols: usize,
) -> Result<Tensor> {
    if v_heads == k_heads {
        return Ok(src.clone());
    }
    ensure!(
        src.shape().len() == 2,
        "column permute expects 2D tensor, got {:?}",
        src.shape()
    );
    ensure!(
        logical_cols == v_heads * head_dim,
        "column permute logical_cols {logical_cols} != {v_heads} * {head_dim}"
    );
    let rows = src.shape()[0];
    let stored_cols = src.shape()[1];
    ensure!(
        stored_cols.is_multiple_of(v_heads),
        "stored column count {stored_cols} not divisible by v_heads={v_heads}"
    );
    let head_bytes = (stored_cols / v_heads) * src.dtype().size();
    let out =
        permute_head_cols_bytes(src.contents(), rows, k_heads, v_heads, head_bytes)?;
    Tensor::from_bytes(ctx, &out, src.shape(), src.dtype())
}

fn permute_v_head_rows_quant(
    ctx: &MetalContext,
    qw: QuantWeights,
    start_row: usize,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<QuantWeights> {
    if v_heads == k_heads {
        return Ok(qw);
    }
    let codes =
        permute_rows_tensor(ctx, &qw.codes, start_row, k_heads, v_heads, head_dim)?;
    let scales =
        permute_rows_tensor(ctx, &qw.scales, start_row, k_heads, v_heads, head_dim)?;
    let biases = if qw.biases.numel() > 0 {
        permute_rows_tensor(ctx, &qw.biases, start_row, k_heads, v_heads, head_dim)?
    } else {
        qw.biases
    };
    Ok(QuantWeights { codes, scales, biases, group_size: qw.group_size, bits: qw.bits })
}

fn permute_v_head_cols_quant(
    ctx: &MetalContext,
    qw: QuantWeights,
    k_heads: usize,
    v_heads: usize,
    head_dim: usize,
) -> Result<QuantWeights> {
    if v_heads == k_heads {
        return Ok(qw);
    }
    ensure!(
        head_dim.is_multiple_of(32) && head_dim.is_multiple_of(qw.group_size),
        "GDN head_dim {head_dim} must be divisible by 32 and group_size {}",
        qw.group_size
    );
    let logical_cols = v_heads * head_dim;
    let codes =
        permute_cols_tensor(ctx, &qw.codes, k_heads, v_heads, head_dim, logical_cols)?;
    let scales =
        permute_cols_tensor(ctx, &qw.scales, k_heads, v_heads, head_dim, logical_cols)?;
    let biases = if qw.biases.numel() > 0 {
        permute_cols_tensor(ctx, &qw.biases, k_heads, v_heads, head_dim, logical_cols)?
    } else {
        qw.biases
    };
    Ok(QuantWeights { codes, scales, biases, group_size: qw.group_size, bits: qw.bits })
}

#[derive(Clone, Copy)]
enum VHeadPerm {
    Rows { start_row: usize, k_heads: usize, v_heads: usize, head_dim: usize },
    Cols { k_heads: usize, v_heads: usize, head_dim: usize },
}

/// Detects the trunk prefix (`"language_model.model."`, `"model.language_model."`,
/// or `"model."`) and the `lm_head` base name.
fn detect_prefixes(ckpt: &Checkpoint) -> Result<(&'static str, Option<&'static str>)> {
    let has = |base: &str| {
        ckpt.meta(&format!("{base}.weight")).is_some()
            || ckpt.meta(&format!("{base}.scales")).is_some()
    };
    let model_prefix = if has("language_model.model.embed_tokens") {
        "language_model.model."
    } else if has("model.language_model.embed_tokens") {
        "model.language_model."
    } else if has("model.embed_tokens") {
        "model."
    } else {
        bail!(
            "cannot detect Qwen3.5/3.6 tensor prefix: neither \
             language_model.model.embed_tokens, model.language_model.embed_tokens, \
             nor model.embed_tokens found"
        );
    };
    let lm_head = if has("language_model.lm_head") {
        Some("language_model.lm_head")
    } else if has("model.language_model.lm_head") {
        Some("model.language_model.lm_head")
    } else if has("lm_head") {
        Some("lm_head")
    } else {
        None
    };
    Ok((model_prefix, lm_head))
}

/// Detects whether zero-centered RMSNorm weights need `+1.0` applied, matching
/// `mlx-lm`'s `qwen3_5/checkpoint.py` convention: raw HuggingFace checkpoints
/// store `conv1d.weight` as `[C, 1, K]` (`shape[-1] != 1`) and zero-centered
/// norms, whereas `mlx-lm`-converted checkpoints transpose `conv1d.weight` to
/// `[C, K, 1]` (`shape[-1] == 1`) and already have `+1.0` baked into norms.
fn detect_shift_norm_one(ckpt: &Checkpoint, cfg: &Config, prefix: &str) -> bool {
    for il in 0..cfg.n_layer {
        if !cfg.recurrent[il] {
            continue;
        }
        let name = format!("{prefix}layers.{il}.linear_attn.conv1d.weight");
        if let Some(meta) = ckpt.meta(&name) {
            return meta.shape.last().copied() != Some(1);
        }
    }
    true
}

/// Reads a BF16, F16, or F32 safetensors tensor straight into a host `Vec<f32>`.
fn read_as_f32(loader: &Loader<'_>, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    loader.mark_consumed(name);
    let ckpt = loader.checkpoint();
    let meta =
        ckpt.meta(name).with_context(|| format!("tensor {name} not in checkpoint"))?;
    let shape = meta.shape.clone();
    let bytes = ckpt.read(name)?;
    let vals = match meta.dtype {
        SafetensorsDType::F32 => bytemuck::cast_slice::<u8, f32>(&bytes).to_vec(),
        SafetensorsDType::BF16 => bytemuck::cast_slice::<u8, bf16>(&bytes)
            .iter()
            .map(|v| v.to_f32())
            .collect(),
        SafetensorsDType::F16 => {
            bytemuck::cast_slice::<u8, f16>(&bytes).iter().map(|v| v.to_f32()).collect()
        }
        ref other => bail!("{name} has dtype {other:?}, expected BF16, F16, or F32"),
    };
    Ok((vals, shape))
}

fn load_norm_f32(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    name: &str,
    len: usize,
    add_one: bool,
) -> Result<Tensor> {
    let (mut vals, shape) = read_as_f32(loader, name)?;
    ensure!(shape == [len], "{name} shape {shape:?} != expected [{len}]");
    if add_one {
        for v in &mut vals {
            *v += 1.0;
        }
    }
    Tensor::from_f32(ctx, &vals, &[len])
}

fn load_ssm_a(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    name: &str,
    k_heads: usize,
    v_heads: usize,
) -> Result<Tensor> {
    let (vals, shape) = read_as_f32(loader, name)?;
    ensure!(shape == [v_heads], "{name} shape {shape:?} != expected [{v_heads}]");
    let mut out = vec![0.0f32; v_heads];
    for (t, dst) in out.iter_mut().enumerate() {
        let g = v_head_src(t, k_heads, v_heads);
        *dst = -vals[g].exp();
    }
    Tensor::from_f32(ctx, &out, &[v_heads])
}

fn load_dt_bias(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    name: &str,
    k_heads: usize,
    v_heads: usize,
) -> Result<Tensor> {
    let (vals, shape) = read_as_f32(loader, name)?;
    ensure!(shape == [v_heads], "{name} shape {shape:?} != expected [{v_heads}]");
    let mut out = vec![0.0f32; v_heads];
    for (t, dst) in out.iter_mut().enumerate() {
        let g = v_head_src(t, k_heads, v_heads);
        *dst = vals[g];
    }
    Tensor::from_f32(ctx, &out, &[v_heads])
}

fn load_conv1d(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    name: &str,
    k_heads: usize,
    v_heads: usize,
    gdn_dim: usize,
    gdn_conv: usize,
) -> Result<Tensor> {
    let ch = (2 * k_heads + v_heads) * gdn_dim;
    let (vals, shape) = read_as_f32(loader, name)?;
    let valid_shape = shape == [ch, 1, gdn_conv]
        || shape == [ch, gdn_conv, 1]
        || shape == [ch, gdn_conv];
    ensure!(
        valid_shape,
        "{name} shape {shape:?} != [{ch}, 1, {gdn_conv}], [{ch}, {gdn_conv}, 1], or [{ch}, {gdn_conv}]"
    );
    let raw = bytemuck::cast_slice::<f32, u8>(&vals);
    let permuted = permute_head_rows_bytes(
        raw,
        ch,
        gdn_conv * 4,
        2 * k_heads * gdn_dim,
        k_heads,
        v_heads,
        gdn_dim,
    )?;
    Tensor::from_bytes(ctx, &permuted, &[ch, gdn_conv], DType::F32)
}

fn load_linear_qweight(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    base: &str,
    out: usize,
    inp: usize,
    perm: Option<VHeadPerm>,
    force_f32: bool,
) -> Result<QWeight> {
    let ckpt = loader.checkpoint();
    let scales_name = format!("{base}.scales");
    if ckpt.meta(&scales_name).is_some() {
        let LinearWeights::Affine(qw) = loader.linear(&[base], inp)? else {
            bail!("{base}: expected MLX quantized linear weight");
        };
        ensure!(
            qw.out_features() == out && qw.in_features() == inp,
            "{base} is [{}, {}], expected [{out}, {inp}]",
            qw.out_features(),
            qw.in_features()
        );
        let qw = match perm {
            Some(VHeadPerm::Rows { start_row, k_heads, v_heads, head_dim }) => {
                permute_v_head_rows_quant(
                    ctx, qw, start_row, k_heads, v_heads, head_dim,
                )?
            }
            Some(VHeadPerm::Cols { k_heads, v_heads, head_dim }) => {
                permute_v_head_cols_quant(ctx, qw, k_heads, v_heads, head_dim)?
            }
            None => qw,
        };
        return QWeight::from_mlx(qw);
    }

    let w_name = format!("{base}.weight");
    let meta = ckpt
        .meta(&w_name)
        .with_context(|| format!("tensor {w_name} not in checkpoint"))?;
    ensure!(
        meta.shape.len() >= 2,
        "{w_name} shape {:?} must have rank >= 2",
        meta.shape
    );
    let rows: usize = meta.shape[..meta.shape.len() - 1].iter().product();
    let cols = *meta.shape.last().expect("rank >= 2");
    ensure!(
        rows == out && cols == inp,
        "{w_name} is [{rows}, {cols}], expected [{out}, {inp}]"
    );

    let (t, ty) = if force_f32 {
        let (vals, _) = read_as_f32(loader, &w_name)?;
        let t = Tensor::from_f32(ctx, &vals, &[out, inp])?;
        (t, GgmlType::F32)
    } else if meta.dtype == SafetensorsDType::F16 {
        (loader.tensor_bf16(&w_name)?, GgmlType::Bf16)
    } else {
        let t = loader.tensor(&w_name)?;
        let ty = match t.dtype() {
            DType::BF16 => GgmlType::Bf16,
            DType::F32 => GgmlType::F32,
            other => bail!("{w_name} has dtype {other:?}, expected BF16, F16, or F32"),
        };
        (t, ty)
    };
    let t = match perm {
        Some(VHeadPerm::Rows { start_row, k_heads, v_heads, head_dim }) => {
            permute_rows_tensor(ctx, &t, start_row, k_heads, v_heads, head_dim)?
        }
        Some(VHeadPerm::Cols { k_heads, v_heads, head_dim }) => {
            permute_cols_tensor(ctx, &t, k_heads, v_heads, head_dim, inp)?
        }
        None => t,
    };
    QWeight::new(t, ty, inp, out)
}

fn load_layer(
    ctx: &MetalContext,
    loader: &Loader<'_>,
    cfg: &Config,
    prefix: &str,
    il: usize,
    shift_norm_one: bool,
) -> Result<LayerW> {
    let p = format!("{prefix}layers.{il}.");
    let h = cfg.hidden;
    let attn_norm = load_norm_f32(
        ctx,
        loader,
        &format!("{p}input_layernorm.weight"),
        h,
        shift_norm_one,
    )?;
    let post_norm = load_norm_f32(
        ctx,
        loader,
        &format!("{p}post_attention_layernorm.weight"),
        h,
        shift_norm_one,
    )?;

    let mixer = if cfg.recurrent[il] {
        let la = format!("{p}linear_attn.");
        let hk = cfg.gdn_k_heads;
        let hv = cfg.gdn_v_heads;
        let hd = cfg.gdn_dim;
        let kd = hk * hd;
        let vd = hv * hd;
        let qkv_w = cfg.gdn_qkv();
        let qkv = load_linear_qweight(
            ctx,
            loader,
            &format!("{la}in_proj_qkv"),
            qkv_w,
            h,
            Some(VHeadPerm::Rows {
                start_row: 2 * kd,
                k_heads: hk,
                v_heads: hv,
                head_dim: hd,
            }),
            false,
        )?;
        let gate = load_linear_qweight(
            ctx,
            loader,
            &format!("{la}in_proj_z"),
            vd,
            h,
            Some(VHeadPerm::Rows {
                start_row: 0,
                k_heads: hk,
                v_heads: hv,
                head_dim: hd,
            }),
            false,
        )?;
        let alpha = load_linear_qweight(
            ctx,
            loader,
            &format!("{la}in_proj_a"),
            hv,
            h,
            Some(VHeadPerm::Rows {
                start_row: 0,
                k_heads: hk,
                v_heads: hv,
                head_dim: 1,
            }),
            false,
        )?;
        let beta = load_linear_qweight(
            ctx,
            loader,
            &format!("{la}in_proj_b"),
            hv,
            h,
            Some(VHeadPerm::Rows {
                start_row: 0,
                k_heads: hk,
                v_heads: hv,
                head_dim: 1,
            }),
            false,
        )?;
        let out = load_linear_qweight(
            ctx,
            loader,
            &format!("{la}out_proj"),
            h,
            vd,
            Some(VHeadPerm::Cols { k_heads: hk, v_heads: hv, head_dim: hd }),
            false,
        )?;
        let conv = load_conv1d(
            ctx,
            loader,
            &format!("{la}conv1d.weight"),
            hk,
            hv,
            hd,
            cfg.gdn_conv,
        )?;
        let ssm_a = load_ssm_a(ctx, loader, &format!("{la}A_log"), hk, hv)?;
        let dt_bias = load_dt_bias(ctx, loader, &format!("{la}dt_bias"), hk, hv)?;
        // GDN's gated RMSNorm is plain (NOT zero-centered `1 + w`).
        let norm = load_norm_f32(ctx, loader, &format!("{la}norm.weight"), hd, false)?;
        Mixer::Gdn(GdnW { qkv, gate, alpha, beta, out, conv, ssm_a, dt_bias, norm })
    } else {
        let sa = format!("{p}self_attn.");
        let q_gate = cfg.q_gate();
        let kv_w = cfg.kv_width();
        let q = load_linear_qweight(
            ctx,
            loader,
            &format!("{sa}q_proj"),
            q_gate,
            h,
            None,
            false,
        )?;
        let k = load_linear_qweight(
            ctx,
            loader,
            &format!("{sa}k_proj"),
            kv_w,
            h,
            None,
            false,
        )?;
        let v = load_linear_qweight(
            ctx,
            loader,
            &format!("{sa}v_proj"),
            kv_w,
            h,
            None,
            false,
        )?;
        let o = load_linear_qweight(
            ctx,
            loader,
            &format!("{sa}o_proj"),
            h,
            cfg.n_head * cfg.head_dim,
            None,
            false,
        )?;
        let q_norm = load_norm_f32(
            ctx,
            loader,
            &format!("{sa}q_norm.weight"),
            cfg.head_dim,
            shift_norm_one,
        )?;
        let k_norm = load_norm_f32(
            ctx,
            loader,
            &format!("{sa}k_norm.weight"),
            cfg.head_dim,
            shift_norm_one,
        )?;
        Mixer::Attn(AttnW { q, k, v, o, q_norm, k_norm })
    };

    let ffn = if cfg.is_moe() {
        let ckpt = loader.checkpoint();
        let experts_dir =
            if ckpt.meta(&format!("{p}mlp.switch_mlp.gate_proj.weight")).is_some()
                || ckpt.meta(&format!("{p}mlp.switch_mlp.gate_proj.scales")).is_some()
            {
                "switch_mlp"
            } else {
                "experts"
            };
        let e = cfg.n_expert;
        let ff_e = cfg.ff_expert;
        let ff_s = cfg.ff_shared;
        let router = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.gate"),
            e,
            h,
            None,
            true,
        )?;
        let sh_gate_inp = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.shared_expert_gate"),
            1,
            h,
            None,
            true,
        )?;
        let gate = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.{experts_dir}.gate_proj"),
            e * ff_e,
            h,
            None,
            false,
        )?;
        let up = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.{experts_dir}.up_proj"),
            e * ff_e,
            h,
            None,
            false,
        )?;
        let down = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.{experts_dir}.down_proj"),
            e * h,
            ff_e,
            None,
            false,
        )?;
        let sh_gate = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.shared_expert.gate_proj"),
            ff_s,
            h,
            None,
            false,
        )?;
        let sh_up = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.shared_expert.up_proj"),
            ff_s,
            h,
            None,
            false,
        )?;
        let sh_down = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.shared_expert.down_proj"),
            h,
            ff_s,
            None,
            false,
        )?;
        FfnW::Moe(MoeW { router, sh_gate_inp, gate, up, down, sh_gate, sh_up, sh_down })
    } else {
        let ff = cfg.ff_dense;
        let gate = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.gate_proj"),
            ff,
            h,
            None,
            false,
        )?;
        let up = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.up_proj"),
            ff,
            h,
            None,
            false,
        )?;
        let down = load_linear_qweight(
            ctx,
            loader,
            &format!("{p}mlp.down_proj"),
            h,
            ff,
            None,
            false,
        )?;
        FfnW::Dense { gate, up, down }
    };

    Ok(LayerW { attn_norm, post_norm, mixer, ffn })
}

fn push_unique_buf(out: &mut Vec<Buffer>, seen: &mut HashSet<u64>, t: &Tensor) {
    let buf = t.shared_buffer();
    if seen.insert(buf.address()) {
        out.push(buf);
    }
}

fn push_qweight_bufs(out: &mut Vec<Buffer>, seen: &mut HashSet<u64>, w: &QWeight) {
    if let Some(ref qw) = w.mlx {
        push_unique_buf(out, seen, &qw.codes);
        push_unique_buf(out, seen, &qw.scales);
        if qw.biases.numel() > 0 {
            push_unique_buf(out, seen, &qw.biases);
        }
    } else {
        push_unique_buf(out, seen, &w.t);
    }
}

fn collect_weight_buffers(
    layers: &[LayerW],
    embed: &QWeight,
    output: &QWeight,
    output_norm: &Tensor,
) -> Vec<Buffer> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    push_qweight_bufs(&mut out, &mut seen, embed);
    push_qweight_bufs(&mut out, &mut seen, output);
    push_unique_buf(&mut out, &mut seen, output_norm);
    for l in layers {
        push_unique_buf(&mut out, &mut seen, &l.attn_norm);
        push_unique_buf(&mut out, &mut seen, &l.post_norm);
        match &l.mixer {
            Mixer::Gdn(g) => {
                push_qweight_bufs(&mut out, &mut seen, &g.qkv);
                push_qweight_bufs(&mut out, &mut seen, &g.gate);
                push_qweight_bufs(&mut out, &mut seen, &g.alpha);
                push_qweight_bufs(&mut out, &mut seen, &g.beta);
                push_qweight_bufs(&mut out, &mut seen, &g.out);
                push_unique_buf(&mut out, &mut seen, &g.conv);
                push_unique_buf(&mut out, &mut seen, &g.ssm_a);
                push_unique_buf(&mut out, &mut seen, &g.dt_bias);
                push_unique_buf(&mut out, &mut seen, &g.norm);
            }
            Mixer::Attn(a) => {
                push_qweight_bufs(&mut out, &mut seen, &a.q);
                push_qweight_bufs(&mut out, &mut seen, &a.k);
                push_qweight_bufs(&mut out, &mut seen, &a.v);
                push_qweight_bufs(&mut out, &mut seen, &a.o);
                push_unique_buf(&mut out, &mut seen, &a.q_norm);
                push_unique_buf(&mut out, &mut seen, &a.k_norm);
            }
        }
        match &l.ffn {
            FfnW::Moe(m) => {
                push_qweight_bufs(&mut out, &mut seen, &m.router);
                push_qweight_bufs(&mut out, &mut seen, &m.sh_gate_inp);
                push_qweight_bufs(&mut out, &mut seen, &m.gate);
                push_qweight_bufs(&mut out, &mut seen, &m.up);
                push_qweight_bufs(&mut out, &mut seen, &m.down);
                push_qweight_bufs(&mut out, &mut seen, &m.sh_gate);
                push_qweight_bufs(&mut out, &mut seen, &m.sh_up);
                push_qweight_bufs(&mut out, &mut seen, &m.sh_down);
            }
            FfnW::Dense { gate, up, down } => {
                push_qweight_bufs(&mut out, &mut seen, gate);
                push_qweight_bufs(&mut out, &mut seen, up);
                push_qweight_bufs(&mut out, &mut seen, down);
            }
        }
    }
    out
}

fn checkpoint_identity_mlx(dir: &Path, cfg_bytes: &[u8]) -> Result<String> {
    let mut material = Vec::with_capacity(cfg_bytes.len() + 256);
    material.extend_from_slice(cfg_bytes);
    material.extend_from_slice(b";mlx-f32;");
    let mut entries = Vec::new();
    for entry in
        std::fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))?
    {
        let e = entry?;
        let name = e.file_name();
        let s = name.to_string_lossy();
        if s.ends_with(".safetensors") || s == "model.safetensors.index.json" {
            let generation = super::engine::file_generation(&e.path())?;
            entries.push(format!("{s}:{generation}"));
        }
    }
    entries.sort();
    for e in entries {
        material.extend_from_slice(e.as_bytes());
        material.push(b';');
    }
    let hash = crate::sha256::hex(&crate::sha256::sha256(&material));
    Ok(format!("mlx-{hash}"))
}

/// Loads a Qwen3.5/3.6 MLX / oMLX safetensors checkpoint directory, taking the
/// machine-wide instance lock first.
pub fn load_model(ctx: &MetalContext, dir: &Path) -> Result<Qwen36Model> {
    load_model_locked(ctx, dir, crate::instance::acquire)
}

/// [`load_model`] with a caller-provided lock closure (used by unit tests).
pub(crate) fn load_model_locked(
    ctx: &MetalContext,
    dir: &Path,
    lock: impl FnOnce() -> Result<()>,
) -> Result<Qwen36Model> {
    lock()?;
    let cfg_path = dir.join("config.json");
    let cfg_bytes = std::fs::read(&cfg_path)
        .with_context(|| format!("reading {}", cfg_path.display()))?;
    let raw_cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes)
        .with_context(|| format!("parsing {}", cfg_path.display()))?;
    let cfg = Config::from_mlx_json(&raw_cfg)?;
    let tied = Config::mlx_tie_word_embeddings(&raw_cfg);
    let ckpt = Checkpoint::open(dir)?;
    let (model_prefix, lm_head_base) = detect_prefixes(&ckpt)?;

    let loader = Loader::new(
        ctx,
        ckpt,
        QuantizationConfig { group_size: 64, bits: 4 },
        SKIP_PREFIXES,
        Box::new(|_| 4),
    )
    .with_inferred_bits()
    .with_native_ext_bits();

    let embed_base = format!("{model_prefix}embed_tokens");
    let embed = load_linear_qweight(
        ctx,
        &loader,
        &embed_base,
        cfg.vocab,
        cfg.hidden,
        None,
        false,
    )?;
    ensure!(
        embed.mlx.is_some(),
        "MLX checkpoint {embed_base} is unquantized; qwen36::embed requires quantized MLX weights"
    );
    let output = match lm_head_base {
        Some(base) => {
            load_linear_qweight(ctx, &loader, base, cfg.vocab, cfg.hidden, None, false)?
        }
        None => {
            ensure!(
                tied,
                "MLX checkpoint {} has no lm_head and tie_word_embeddings is false",
                dir.display()
            );
            embed.clone()
        }
    };
    let shift_norm_one = detect_shift_norm_one(loader.checkpoint(), &cfg, model_prefix);
    let output_norm = load_norm_f32(
        ctx,
        &loader,
        &format!("{model_prefix}norm.weight"),
        cfg.hidden,
        shift_norm_one,
    )?;
    let layers: Vec<LayerW> = (0..cfg.n_layer)
        .map(|il| load_layer(ctx, &loader, &cfg, model_prefix, il, shift_norm_one))
        .collect::<Result<_>>()?;
    loader.finish()?;

    let mlx_buffers = collect_weight_buffers(&layers, &embed, &output, &output_norm);
    let mut checkpoint_id = checkpoint_identity_mlx(dir, &cfg_bytes)?;
    checkpoint_id.push_str(if ctx.matrix_units() { "-matrix" } else { "-gpu" });
    Qwen36Model::from_mlx(
        cfg,
        checkpoint_id,
        layers,
        embed,
        output,
        output_norm,
        mlx_buffers,
    )
}

#[cfg(test)]
#[path = "../../tests/unit/qwen36/mlx.rs"]
mod tests;
