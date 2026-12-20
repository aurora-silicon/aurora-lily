//! Muse Glimmer 1.5 vision encoder (`mmproj` GGUF):
//! - Host preprocessing: PNG/JPEG (and ffmpeg fallback) decode, aspect-ratio-preserving
//!   28 px grid sizing (`muse_glimmer_grid_size`), PIL-exact Lanczos resampling, RGB
//!   normalization, and `(c, ky, kx)` patch extraction.
//! - GPU ViT encoder: `pt=2` still-image patch projection (`W0 + W1`), bilinear 2D learned
//!   position embedding, 32x32 sparse-window grouping, Pre-LN, 50-layer ViT with 1-indexed
//!   2D interleaved RoPE + block-diagonal sparse / global bidirectional attention + exact
//!   erf-GELU FFN, Post-LN, channel-outer 2x2 pixel-shuffle, and 3-layer erf-GELU MLP
//!   projector (`6144 -> 4096 -> 4096 -> 6656`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::embeddinggemma2::media::{VisionInput, decode_image_rgb};
use crate::gguf::{GgmlType, Gguf, Mapped, Value};
use crate::kernels::glm53::{GemvMode, QWeight};
use crate::kernels::projection::ProjectionRows;
use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{Buffer, ComputePass, Grid, MetalContext, MslVersion};
use crate::qwen4exp::image::{DEFAULT_MAX_PIXELS, ImageLimits, RgbImage};
use crate::tensor::{DType, Tensor};

/// Default visual token budget per still image (`32 * 32 = 1024`, matching `image_size = 896`
/// and `llama.cpp`'s `set_default_max_tokens(32*32)`).
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 1024;
/// Hard upper bound on visual tokens per still image (`llama.cpp`'s `set_limit_image_tokens(1, 4096)`).
pub const MAX_IMAGE_TOKENS: usize = 4096;

/// Token chunk size for FFN projections so peak scratch stays bounded even at 16,384 patches.
const FFN_CHUNK: usize = 2048;
/// Commit GPU command buffers every N ViT layers to keep per-submit latency bounded.
const COMMIT_STRIDE: usize = 10;

/// Vision tower hyperparameters read from a Muse Glimmer `mmproj` GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct GlimmerVisionConfig {
    pub n_layer: usize,
    pub hidden: usize,
    pub ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub proj_dim: usize,
    pub pgrid: usize,
    pub ln_eps: f32,
    pub rope_theta: f32,
    pub sparse_factor: usize,
    pub swap_pos_wh: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub mm_hidden_0: usize,
    pub mm_hidden_1: usize,
}

fn read_rgb_triple(g: &Gguf, key: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    let Some(v) = g.get(key) else {
        return Ok(default);
    };
    let Value::Array(arr) = v else {
        anyhow::bail!("{key} is not an array");
    };
    ensure!(arr.len() == 3, "{key} has {} elements, expected 3", arr.len());
    let mut out = [0.0f32; 3];
    for (dst, elem) in out.iter_mut().zip(arr) {
        match *elem {
            Value::F32(f) => *dst = f,
            Value::F64(f) => *dst = f as f32,
            _ => anyhow::bail!("{key} element is not a float"),
        }
    }
    Ok(out)
}

fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    (s * s == n).then_some(s)
}

impl GlimmerVisionConfig {
    pub fn from_gguf(g: &Gguf, text_hidden: usize) -> Result<Self> {
        let arch = g.architecture()?;
        ensure!(arch == "clip", "mmproj architecture {arch:?}, expected \"clip\"");
        ensure!(
            matches!(g.get("clip.has_vision_encoder"), Some(Value::Bool(true))),
            "mmproj does not carry a vision encoder"
        );
        let ptype = g.str("clip.vision.projector_type")?;
        ensure!(
            matches!(ptype, "muse-glimmer-1.5" | "muse-glimmer"),
            "unsupported Glimmer vision projector_type {ptype:?}"
        );
        let swap_pos_wh = ptype == "muse-glimmer";
        let n_layer = g.u64("clip.vision.block_count")? as usize;
        let hidden = g.u64("clip.vision.embedding_length")? as usize;
        let ff = g.u64("clip.vision.feed_forward_length")? as usize;
        let n_head = g.u64("clip.vision.attention.head_count")? as usize;
        let patch_size = g.u64("clip.vision.patch_size")? as usize;
        let merge_size = g
            .get("clip.vision.spatial_merge_size")
            .and_then(|v| match v {
                Value::U32(x) => Some(*x as usize),
                Value::U64(x) => Some(*x as usize),
                Value::I32(x) if *x > 0 => Some(*x as usize),
                _ => None,
            })
            .unwrap_or(2);
        let proj_dim = g.u64("clip.vision.projection_dim")? as usize;
        let ln_eps = g
            .f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);
        let rope_theta = g.f32("clip.vision.rope.freq_base").unwrap_or(10000.0);
        let sparse_factor = g
            .get("clip.vision.muse_glimmer.sparse_factor")
            .and_then(|v| match v {
                Value::U32(x) => Some(*x as usize),
                Value::U64(x) => Some(*x as usize),
                _ => None,
            })
            .unwrap_or(4);
        let image_mean = read_rgb_triple(g, "clip.vision.image_mean", [0.5, 0.5, 0.5])?;
        let image_std = read_rgb_triple(g, "clip.vision.image_std", [0.5, 0.5, 0.5])?;

        ensure!(n_layer > 0 && n_head > 0 && hidden > 0 && ff > 0);
        ensure!(
            hidden.is_multiple_of(n_head),
            "vision hidden {hidden} is not divisible by head_count {n_head}"
        );
        let head_dim = hidden / n_head;
        ensure!(
            head_dim > 0 && head_dim <= 96 && head_dim.is_multiple_of(4),
            "unsupported Glimmer vision head_dim {head_dim} (expected multiple of 4, <= 96)"
        );
        ensure!(
            hidden.is_multiple_of(4) && ff.is_multiple_of(4),
            "vision hidden/ff ({hidden}/{ff}) must be multiples of 4"
        );
        ensure!(patch_size > 0 && merge_size > 0 && sparse_factor > 0);
        ensure!(
            proj_dim == text_hidden,
            "mmproj projection_dim {proj_dim} does not match Glimmer hidden size {text_hidden}"
        );

        let pos = g.require("v.position_embd.weight")?;
        ensure!(
            pos.dims.len() == 2 && pos.dims[0] as usize == hidden,
            "v.position_embd.weight shape {:?} incompatible with hidden {hidden}",
            pos.dims
        );
        let pgrid = isqrt_exact(pos.dims[1] as usize).with_context(|| {
            format!("v.position_embd.weight count {} is not a square", pos.dims[1])
        })?;
        ensure!(pgrid > 0);

        let mm0 = g.require("mm.0.weight")?;
        let mm1 = g.require("mm.1.weight")?;
        let mm2 = g.require("mm.2.weight")?;
        let shuffled_dim = hidden * merge_size * merge_size;
        ensure!(
            mm0.dims.len() == 2 && mm0.dims[0] as usize == shuffled_dim,
            "mm.0.weight shape {:?}, expected [{shuffled_dim}, *]",
            mm0.dims
        );
        let mm_hidden_0 = mm0.dims[1] as usize;
        ensure!(
            mm1.dims.len() == 2 && mm1.dims[0] as usize == mm_hidden_0,
            "mm.1.weight shape {:?}, expected [{mm_hidden_0}, *]",
            mm1.dims
        );
        let mm_hidden_1 = mm1.dims[1] as usize;
        ensure!(
            mm2.dims.len() == 2
                && mm2.dims[0] as usize == mm_hidden_1
                && mm2.dims[1] as usize == proj_dim,
            "mm.2.weight shape {:?}, expected [{mm_hidden_1}, {proj_dim}]",
            mm2.dims
        );
        ensure!(
            mm_hidden_0.is_multiple_of(4) && mm_hidden_1.is_multiple_of(4),
            "projector hidden dims ({mm_hidden_0}, {mm_hidden_1}) must be multiples of 4"
        );

        Ok(Self {
            n_layer,
            hidden,
            ff,
            n_head,
            head_dim,
            patch_size,
            merge_size,
            proj_dim,
            pgrid,
            ln_eps,
            rope_theta,
            sparse_factor,
            swap_pos_wh,
            image_mean,
            image_std,
            mm_hidden_0,
            mm_hidden_1,
        })
    }

    pub fn validate_gguf(&self, g: &Gguf) -> Result<()> {
        let p = self.patch_size as u64;
        let h = self.hidden as u64;
        let ff = self.ff as u64;
        let patch0 = g.require("v.patch_embd.weight")?;
        ensure!(
            patch0.dims == [p, p, 3, h],
            "v.patch_embd.weight shape {:?}, expected [{p}, {p}, 3, {h}]",
            patch0.dims
        );
        if let Some(patch1) = g.tensor("v.patch_embd.weight.1") {
            ensure!(
                patch1.dims == [p, p, 3, h],
                "v.patch_embd.weight.1 shape {:?}, expected [{p}, {p}, 3, {h}]",
                patch1.dims
            );
        }
        let check_f32_1d = |name: &str, len: u64| -> Result<()> {
            let t = g.require(name)?;
            ensure!(
                t.dims == [len] && t.ty == GgmlType::F32,
                "expected {name} F32 [{len}], got {:?} {:?}",
                t.ty,
                t.dims
            );
            Ok(())
        };
        let check_proj = |name: &str, cols: u64, rows: u64| -> Result<()> {
            let t = g.require(name)?;
            ensure!(
                t.dims == [cols, rows],
                "expected {name} [{cols}, {rows}], got {:?}",
                t.dims
            );
            ensure!(
                matches!(
                    t.ty,
                    GgmlType::Q8_0
                        | GgmlType::Q4K
                        | GgmlType::Q5K
                        | GgmlType::Q6K
                        | GgmlType::Bf16
                        | GgmlType::F16
                        | GgmlType::F32
                ),
                "unsupported weight type {:?} for {name}",
                t.ty
            );
            Ok(())
        };

        check_f32_1d("v.pre_ln.weight", h)?;
        check_f32_1d("v.pre_ln.bias", h)?;
        check_f32_1d("v.post_ln.weight", h)?;
        check_f32_1d("v.post_ln.bias", h)?;

        for il in 0..self.n_layer {
            check_f32_1d(&format!("v.blk.{il}.ln1.weight"), h)?;
            check_f32_1d(&format!("v.blk.{il}.ln1.bias"), h)?;
            check_f32_1d(&format!("v.blk.{il}.ln2.weight"), h)?;
            check_f32_1d(&format!("v.blk.{il}.ln2.bias"), h)?;
            for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                check_proj(&format!("v.blk.{il}.{name}.weight"), h, h)?;
                check_f32_1d(&format!("v.blk.{il}.{name}.bias"), h)?;
            }
            check_proj(&format!("v.blk.{il}.ffn_up.weight"), h, ff)?;
            check_f32_1d(&format!("v.blk.{il}.ffn_up.bias"), ff)?;
            check_proj(&format!("v.blk.{il}.ffn_down.weight"), ff, h)?;
            check_f32_1d(&format!("v.blk.{il}.ffn_down.bias"), h)?;
        }
        let shuffled = (self.hidden * self.merge_size * self.merge_size) as u64;
        check_proj("mm.0.weight", shuffled, self.mm_hidden_0 as u64)?;
        check_proj("mm.1.weight", self.mm_hidden_0 as u64, self.mm_hidden_1 as u64)?;
        check_proj("mm.2.weight", self.mm_hidden_1 as u64, self.proj_dim as u64)?;
        Ok(())
    }

    pub fn is_global_layer(&self, il: usize) -> bool {
        il + 1 == self.n_layer || (il + 1).is_multiple_of(self.sparse_factor)
    }

    pub fn max_image_tokens(&self, limits: &ImageLimits) -> usize {
        if limits.max_pixels == DEFAULT_MAX_PIXELS {
            DEFAULT_MAX_IMAGE_TOKENS
        } else {
            let side = self.patch_size * self.merge_size;
            let px_per_tok = (side * side).max(1);
            (limits.max_pixels / px_per_tok).clamp(1, MAX_IMAGE_TOKENS)
        }
    }
}

/// Discovers a companion Muse Glimmer `mmproj` GGUF in the same directory as `model_path`.
pub fn find_mmproj_beside(model_path: &Path, text_hidden: usize) -> Result<Option<PathBuf>> {
    let dir = if model_path.is_dir() {
        model_path
    } else {
        match model_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        }
    };
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => return Ok(None),
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            paths.push(p);
        }
    }
    paths.sort();
    for p in paths {
        if p == model_path {
            continue;
        }
        let Ok(g) = Gguf::open(&p) else {
            continue;
        };
        if g.architecture().ok() != Some("clip") {
            continue;
        }
        if !matches!(g.get("clip.has_vision_encoder"), Some(Value::Bool(true))) {
            continue;
        }
        if !matches!(
            g.str("clip.vision.projector_type").ok(),
            Some("muse-glimmer-1.5" | "muse-glimmer")
        ) {
            continue;
        }
        if g.u64("clip.vision.projection_dim").ok() != Some(text_hidden as u64) {
            continue;
        }
        return Ok(Some(p));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Image preprocessing (muse_glimmer_grid_size + PIL-exact Lanczos + patchify)

/// Computes aspect-ratio-preserving `(target_w, target_h)` in multiples of `patch_hw`
/// (`patch_size * merge_size = 28`), matching `muse_glimmer_grid_size` in `llama.cpp`.
pub fn muse_glimmer_grid_size(
    img_w: usize,
    img_h: usize,
    patch_hw: usize,
    max_tokens: usize,
) -> Result<(usize, usize)> {
    ensure!(img_w > 0 && img_h > 0, "image {img_w} x {img_h} is zero-sized");
    ensure!(patch_hw > 0 && max_tokens > 0);
    let mut i_nph = img_h as f64 / patch_hw as f64;
    let mut i_npw = img_w as f64 / patch_hw as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as isize, i_nph.ceil() as isize];
    let ws = [i_npw.floor() as isize, i_npw.ceil() as isize];
    let target_ar = img_h as f64 / img_w as f64;
    let mut best_nph: isize = -1;
    let mut best_npw: isize = -1;
    let mut best_d: f64 = 0.0;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || (nph * npw) as usize > max_tokens {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let n_tokens = nph * npw;
            let best_n_tokens = best_nph * best_npw;
            if best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if best_nph < 0 {
        best_nph = (i_nph.round() as isize).max(1);
        best_npw = (i_npw.round() as isize).max(1);
    }
    Ok((best_npw as usize * patch_hw, best_nph as usize * patch_hw))
}

// PIL-exact Lanczos resampler (libImaging/Resample.c, support = 3.0, 22-bit fixed point).
const LANCZOS_SUPPORT: f64 = 3.0;
const PRECISION_BITS: u32 = 22;
const HALF: i32 = 1 << (PRECISION_BITS - 1);
const CHANNELS: usize = 3;

#[inline]
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < LANCZOS_SUPPORT {
        sinc(x) * sinc(x / LANCZOS_SUPPORT)
    } else {
        0.0
    }
}

struct AxisPlan {
    ksize: usize,
    starts: Vec<usize>,
    counts: Vec<usize>,
    coeffs: Vec<i32>,
}

fn lanczos_axis_plan(in_size: usize, out_size: usize) -> AxisPlan {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = LANCZOS_SUPPORT * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let inv_filterscale = 1.0 / filterscale;
    let mut starts = Vec::with_capacity(out_size);
    let mut counts = Vec::with_capacity(out_size);
    let mut coeffs = vec![0i32; out_size * ksize];
    let mut k = vec![0.0f64; ksize];
    let one = f64::from(1u32 << PRECISION_BITS);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = (((center + support + 0.5) as i64).max(0) as usize).min(in_size);
        let count = xmax.saturating_sub(xmin);
        let mut ww = 0.0;
        for (x, slot) in k.iter_mut().take(count).enumerate() {
            let w = lanczos_filter(((x + xmin) as f64 - center + 0.5) * inv_filterscale);
            *slot = w;
            ww += w;
        }
        if ww != 0.0 {
            for slot in k.iter_mut().take(count) {
                *slot /= ww;
            }
        }
        for (x, &w) in k.iter().take(count).enumerate() {
            coeffs[xx * ksize + x] =
                if w < 0.0 { (-0.5 + w * one) as i32 } else { (0.5 + w * one) as i32 };
        }
        starts.push(xmin);
        counts.push(count);
    }
    AxisPlan { ksize, starts, counts, coeffs }
}

#[inline]
fn clip8(acc: i32) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

pub fn resize_lanczos(src: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    if src.width == out_w && src.height == out_h {
        return Ok(src.clone());
    }
    let tmp = if src.width != out_w {
        let plan = lanczos_axis_plan(src.width, out_w);
        let mut data = vec![0u8; out_w * src.height * CHANNELS];
        let in_stride = src.width * CHANNELS;
        let out_stride = out_w * CHANNELS;
        data.par_chunks_exact_mut(out_stride)
            .zip(src.data.par_chunks_exact(in_stride))
            .for_each(|(row_out, row_in)| {
                for xx in 0..out_w {
                    let (xmin, count) = (plan.starts[xx], plan.counts[xx]);
                    let k = &plan.coeffs[xx * plan.ksize..][..count];
                    let taps = &row_in[xmin * CHANNELS..][..count * CHANNELS];
                    let (mut a0, mut a1, mut a2) = (HALF, HALF, HALF);
                    for (px, &w) in taps.chunks_exact(CHANNELS).zip(k) {
                        a0 += i32::from(px[0]) * w;
                        a1 += i32::from(px[1]) * w;
                        a2 += i32::from(px[2]) * w;
                    }
                    let dst = &mut row_out[xx * CHANNELS..][..CHANNELS];
                    dst[0] = clip8(a0);
                    dst[1] = clip8(a1);
                    dst[2] = clip8(a2);
                }
            });
        RgbImage::new(out_w, src.height, data)?
    } else {
        src.clone()
    };
    if tmp.height == out_h {
        return Ok(tmp);
    }
    let plan = lanczos_axis_plan(tmp.height, out_h);
    let mut data = vec![0u8; out_w * out_h * CHANNELS];
    let stride = out_w * CHANNELS;
    data.par_chunks_exact_mut(stride).enumerate().for_each(|(yy, row_out)| {
        let (ymin, count) = (plan.starts[yy], plan.counts[yy]);
        let k = &plan.coeffs[yy * plan.ksize..][..count];
        for (xx, dst) in row_out.chunks_exact_mut(CHANNELS).enumerate() {
            let (mut a0, mut a1, mut a2) = (HALF, HALF, HALF);
            let x_off = xx * CHANNELS;
            for (dy, &w) in k.iter().enumerate() {
                let off = (ymin + dy) * stride + x_off;
                a0 += i32::from(tmp.data[off]) * w;
                a1 += i32::from(tmp.data[off + 1]) * w;
                a2 += i32::from(tmp.data[off + 2]) * w;
            }
            dst[0] = clip8(a0);
            dst[1] = clip8(a1);
            dst[2] = clip8(a2);
        }
    });
    RgbImage::new(out_w, out_h, data)
}

/// Decodes, resizes, normalizes, and patchifies one image for Muse Glimmer vision.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    limits: &ImageLimits,
    cfg: &GlimmerVisionConfig,
) -> Result<VisionInput> {
    let rgb = decode_image_rgb(bytes, limits)?;
    preprocess_rgb(&rgb, limits, cfg)
}

pub fn preprocess_rgb(
    rgb: &RgbImage,
    limits: &ImageLimits,
    cfg: &GlimmerVisionConfig,
) -> Result<VisionInput> {
    let patch_hw = cfg.patch_size * cfg.merge_size;
    let max_tokens = cfg.max_image_tokens(limits);
    let (target_w, target_h) =
        muse_glimmer_grid_size(rgb.width, rgb.height, patch_hw, max_tokens)?;
    let resized = resize_lanczos(rgb, target_w, target_h)?;
    let ps = cfg.patch_size;
    let grid_w = target_w / ps;
    let grid_h = target_h / ps;
    let n_patches = grid_w * grid_h;
    let soft_tokens = (grid_w / cfg.merge_size) * (grid_h / cfg.merge_size);
    let patch_area = ps * ps;
    let patch_dim = 3 * patch_area;

    let mut patches = vec![0.0f32; n_patches * patch_dim];
    let inv_std = [1.0 / cfg.image_std[0], 1.0 / cfg.image_std[1], 1.0 / cfg.image_std[2]];
    let mean = cfg.image_mean;

    patches.par_chunks_exact_mut(patch_dim).enumerate().for_each(|(p_idx, dst)| {
        let py = p_idx / grid_w;
        let px = p_idx % grid_w;
        for ky in 0..ps {
            let y = py * ps + ky;
            let row_base = (y * target_w + px * ps) * CHANNELS;
            for kx in 0..ps {
                let off = row_base + kx * CHANNELS;
                let inner = ky * ps + kx;
                for c in 0..3 {
                    let v = f32::from(resized.data[off + c]) / 255.0;
                    dst[c * patch_area + inner] = (v - mean[c]) * inv_std[c];
                }
            }
        }
    });

    let mut pos_x = Vec::with_capacity(n_patches);
    let mut pos_y = Vec::with_capacity(n_patches);
    for py in 0..grid_h {
        for px in 0..grid_w {
            pos_x.push(px as u32);
            pos_y.push(py as u32);
        }
    }

    Ok(VisionInput {
        patches,
        pos_x,
        pos_y,
        grid_w,
        grid_h,
        n_patches,
        soft_tokens,
    })
}

// ---------------------------------------------------------------------------
// Host geometry helpers (bilinear pos-embd, sparse windows, pixel shuffle)

/// Bilinearly interpolates `[pgrid * pgrid, hidden]` learned position embeddings to
/// `[grid_h * grid_w, hidden]` matching `GGML_SCALE_MODE_BILINEAR` (align_corners=false).
pub fn interpolate_pos_embd(
    pos_table: &[f32],
    pgrid: usize,
    hidden: usize,
    grid_h: usize,
    grid_w: usize,
    swap_wh: bool,
) -> Vec<f32> {
    let dst_w = if swap_wh { grid_h } else { grid_w };
    let dst_h = if swap_wh { grid_w } else { grid_h };
    let n_tok = dst_w * dst_h;
    if dst_w == pgrid && dst_h == pgrid {
        return pos_table[..n_tok * hidden].to_vec();
    }
    let sf_w = dst_w as f32 / pgrid as f32;
    let sf_h = dst_h as f32 / pgrid as f32;
    let mut out = vec![0.0f32; n_tok * hidden];
    let p_max = (pgrid - 1) as isize;
    for y in 0..dst_h {
        let fy = (y as f32 + 0.5) / sf_h - 0.5;
        let y0_raw = fy.floor() as isize;
        let y0 = y0_raw.clamp(0, p_max) as usize;
        let y1 = (y0_raw + 1).clamp(0, p_max) as usize;
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - dy;
        let wy1 = dy;
        for x in 0..dst_w {
            let fx = (x as f32 + 0.5) / sf_w - 0.5;
            let x0_raw = fx.floor() as isize;
            let x0 = x0_raw.clamp(0, p_max) as usize;
            let x1 = (x0_raw + 1).clamp(0, p_max) as usize;
            let dx = (fx - x0 as f32).clamp(0.0, 1.0);
            let wx0 = 1.0 - dx;
            let wx1 = dx;

            let p00 = &pos_table[(y0 * pgrid + x0) * hidden..][..hidden];
            let p01 = &pos_table[(y0 * pgrid + x1) * hidden..][..hidden];
            let p10 = &pos_table[(y1 * pgrid + x0) * hidden..][..hidden];
            let p11 = &pos_table[(y1 * pgrid + x1) * hidden..][..hidden];
            let dst = &mut out[(y * dst_w + x) * hidden..][..hidden];
            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;
            for c in 0..hidden {
                dst[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
            }
        }
    }
    out
}

pub struct WindowPlan {
    pub sp_perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
    pub pos_w: Vec<u32>,
    pub pos_h: Vec<u32>,
    pub sparse_bounds: Vec<u32>,
}

/// Groups a `grid_h x grid_w` patch grid into `win x win` contiguous sparse-attention
/// windows and computes 1-indexed 2D RoPE coordinates in permuted order.
pub fn sparse_window_plan(grid_h: usize, grid_w: usize, win: usize) -> WindowPlan {
    let n_tok = grid_h * grid_w;
    let mut sp_perm = Vec::with_capacity(n_tok);
    let mut sparse_bounds = vec![0u32; 2 * n_tok];
    let nwy = grid_h.div_ceil(win);
    let nwx = grid_w.div_ceil(win);
    for wy in 0..nwy {
        for wx in 0..nwx {
            let start = sp_perm.len();
            for dy in 0..win {
                let y = wy * win + dy;
                if y >= grid_h {
                    break;
                }
                for dx in 0..win {
                    let x = wx * win + dx;
                    if x >= grid_w {
                        break;
                    }
                    sp_perm.push(y * grid_w + x);
                }
            }
            let end = sp_perm.len();
            for i in start..end {
                sparse_bounds[2 * i] = start as u32;
                sparse_bounds[2 * i + 1] = end as u32;
            }
        }
    }
    debug_assert_eq!(sp_perm.len(), n_tok);
    let mut inv_perm = vec![0usize; n_tok];
    let mut pos_w = Vec::with_capacity(n_tok);
    let mut pos_h = Vec::with_capacity(n_tok);
    for (i, &orig) in sp_perm.iter().enumerate() {
        inv_perm[orig] = i;
        pos_w.push((orig % grid_w + 1) as u32);
        pos_h.push((orig / grid_w + 1) as u32);
    }
    WindowPlan { sp_perm, inv_perm, pos_w, pos_h, sparse_bounds }
}

/// Un-permutes ViT output via `inv_perm` and applies channel-outer `ds x ds` pixel-shuffle:
/// `out[o, c * (ds*ds) + s] = x_perm[inv_perm[raster_idx], c]`.
pub fn unpermute_and_pixel_shuffle(
    x_perm: &[f32],
    inv_perm: &[usize],
    grid_h: usize,
    grid_w: usize,
    hidden: usize,
    ds: usize,
) -> Vec<f32> {
    let out_h = grid_h / ds;
    let out_w = grid_w / ds;
    let n_out = out_h * out_w;
    let ds2 = ds * ds;
    let out_dim = hidden * ds2;
    let mut out = vec![0.0f32; n_out * out_dim];
    out.par_chunks_exact_mut(out_dim).enumerate().for_each(|(o, dst)| {
        let oy = o / out_w;
        let ox = o % out_w;
        for ry in 0..ds {
            for rx in 0..ds {
                let s = ry * ds + rx;
                let raster = (oy * ds + ry) * grid_w + (ox * ds + rx);
                let src_row = inv_perm[raster];
                let src = &x_perm[src_row * hidden..][..hidden];
                for c in 0..hidden {
                    dst[c * ds2 + s] = src[c];
                }
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// GPU vision encoder & projector

struct VisionLayer {
    ln1_w: Tensor,
    ln1_b: Tensor,
    q: QWeight,
    q_b: Tensor,
    k: QWeight,
    k_b: Tensor,
    v: QWeight,
    v_b: Tensor,
    o: QWeight,
    o_b: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    ff_up: QWeight,
    ff_up_b: Tensor,
    ff_down: QWeight,
    ff_down_b: Tensor,
}

pub struct GlimmerVision {
    pub cfg: GlimmerVisionConfig,
    patch_proj: QWeight,
    patch_dim_padded: usize,
    pos_table: Vec<f32>,
    inv_freq: Tensor,
    zeros_h: Tensor,
    pre_ln_w: Tensor,
    pre_ln_b: Tensor,
    post_ln_w: Tensor,
    post_ln_b: Tensor,
    layers: Vec<VisionLayer>,
    mm0: QWeight,
    mm1: QWeight,
    mm2: QWeight,
    buffers: Vec<Buffer>,
    #[cfg(target_os = "linux")]
    ane: Option<super::vision_ane::AneGlimmerVision>,
}

pub(super) fn tensor_from_u32(ctx: &MetalContext, data: &[u32]) -> Result<Tensor> {
    let t = Tensor::uninit(ctx, &[data.len()], DType::U32)?;
    t.write_bytes(bytemuck::cast_slice(data))?;
    Ok(t)
}

pub(super) fn inv_freq_2d(
    ctx: &MetalContext,
    head_dim: usize,
    rope_theta: f32,
) -> Result<Tensor> {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / half as f32))
        .collect();
    Tensor::from_f32(ctx, &freqs, &[quarter])
}

fn project_rows(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    x: &Tensor,
    xb: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    rows: usize,
) -> Result<()> {
    let policy = ProjectionRows { len: rows, gemv_limit: 8 };
    policy.project_with_scratch(ctx, p, xb, x, sets, GemvMode::Standard)?;
    p.memory_barrier()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_layernorm(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    dst: &Tensor,
    m: usize,
    d: usize,
    eps: f32,
) -> Result<()> {
    let pipe = ctx.pipeline("glimmer_v_layernorm", "", MslVersion::V3_1)?;
    p.dispatch_at(
        &pipe,
        &[x.binding(), w.binding(), b.binding(), dst.binding()],
        &[&u32_bytes(d), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (m, 1, 1), threadgroup: (128, 1, 1) },
    )?;
    p.memory_barrier()
}

pub(super) fn dispatch_bias_add(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    y: &Tensor,
    b: &Tensor,
    m: usize,
    d: usize,
) -> Result<()> {
    let pipe = ctx.pipeline("glimmer_v_bias_add", "", MslVersion::V3_1)?;
    p.dispatch_at(
        &pipe,
        &[y.binding(), b.binding()],
        &[&u32_bytes(m), &u32_bytes(d)],
        Grid::Threads { grid: (m * (d / 4), 1, 1), threadgroup: (256, 1, 1) },
    )?;
    p.memory_barrier()
}

pub(super) fn dispatch_bias_gelu_erf(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    y: &Tensor,
    b: &Tensor,
    m: usize,
    d: usize,
    has_bias: bool,
) -> Result<()> {
    let pipe = ctx.pipeline("glimmer_v_bias_gelu_erf", "", MslVersion::V3_1)?;
    p.dispatch_at(
        &pipe,
        &[y.binding(), b.binding()],
        &[&u32_bytes(m), &u32_bytes(d), &u32_bytes(usize::from(has_bias))],
        Grid::Threads { grid: (m * (d / 4), 1, 1), threadgroup: (256, 1, 1) },
    )?;
    p.memory_barrier()
}

pub(super) fn dispatch_bias_residual(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    x: &Tensor,
    y: &Tensor,
    b: &Tensor,
    m: usize,
    d: usize,
) -> Result<()> {
    let pipe = ctx.pipeline("glimmer_v_bias_residual", "", MslVersion::V3_1)?;
    p.dispatch_at(
        &pipe,
        &[x.binding(), y.binding(), b.binding()],
        &[&u32_bytes(m), &u32_bytes(d)],
        Grid::Threads { grid: (m * (d / 4), 1, 1), threadgroup: (256, 1, 1) },
    )?;
    p.memory_barrier()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_rope2d(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    pos_w: &Tensor,
    pos_h: &Tensor,
    inv_freq: &Tensor,
    m: usize,
    n_head: usize,
    head_dim: usize,
) -> Result<()> {
    let pipe = ctx.pipeline("glimmer_v_rope2d", "", MslVersion::V3_1)?;
    p.dispatch_at(
        &pipe,
        &[q.binding(), k.binding(), pos_w.binding(), pos_h.binding(), inv_freq.binding()],
        &[&u32_bytes(m), &u32_bytes(n_head), &u32_bytes(head_dim)],
        Grid::Threads {
            grid: (m * n_head * (head_dim / 2), 1, 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    p.memory_barrier()
}

fn vision_attn_mu_enabled(ctx: &MetalContext, head_dim: usize) -> bool {
    if !ctx.matrix_units() || head_dim != 96 {
        return false;
    }
    !std::env::var("LILY_GLIMMER_VISION_ATTN_MU")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_attn(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bounds: &Tensor,
    out: &Tensor,
    m: usize,
    n_head: usize,
    head_dim: usize,
) -> Result<()> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    if vision_attn_mu_enabled(ctx, head_dim) {
        let pipe = ctx.pipeline("glimmer_v_attn_mu", "", MslVersion::V4_0)?;
        p.dispatch_at(
            &pipe,
            &[q.binding(), k.binding(), v.binding(), bounds.binding(), out.binding()],
            &[&u32_bytes(m), &u32_bytes(n_head), &u32_bytes(head_dim), &f32_bytes(scale)],
            Grid::Threadgroups {
                groups: (n_head, m.div_ceil(32), 1),
                threadgroup: (128, 1, 1),
            },
        )?;
        return p.memory_barrier();
    }
    let pipe = ctx.pipeline("glimmer_v_attn", "", MslVersion::V3_1)?;
    p.dispatch_at(
        &pipe,
        &[q.binding(), k.binding(), v.binding(), bounds.binding(), out.binding()],
        &[&u32_bytes(m), &u32_bytes(n_head), &u32_bytes(head_dim), &f32_bytes(scale)],
        Grid::Threadgroups {
            groups: (n_head, m.div_ceil(8), 1),
            threadgroup: (256, 1, 1),
        },
    )?;
    p.memory_barrier()
}

impl GlimmerVision {
    pub fn load(ctx: &MetalContext, path: &Path, text_hidden: usize) -> Result<Self> {
        let g = Gguf::open(path)
            .with_context(|| format!("opening Glimmer mmproj {}", path.display()))?;
        let cfg = GlimmerVisionConfig::from_gguf(&g, text_hidden)?;
        cfg.validate_gguf(&g)?;
        let mapped = Mapped::map(ctx, &g)?;

        // Still-image Conv3d(pt=2) = conv2d(W0) + conv2d(W1) = linear(W0 + W1).
        // Pad input dim from 3*14*14=588 to a multiple of 64 (640) for fast GEMM alignment.
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let patch_dim_padded = patch_dim.next_multiple_of(64);
        let p0_info = g.require("v.patch_embd.weight")?;
        let mut w_sum = g.read_rows_f32(p0_info, 0..p0_info.rows())?;
        ensure!(w_sum.len() == cfg.hidden * patch_dim);
        if let Some(p1_info) = g.tensor("v.patch_embd.weight.1") {
            let w1 = g.read_rows_f32(p1_info, 0..p1_info.rows())?;
            ensure!(w1.len() == w_sum.len());
            for (a, b) in w_sum.iter_mut().zip(&w1) {
                *a += *b;
            }
        }
        let mut w_padded = vec![0.0f32; cfg.hidden * patch_dim_padded];
        for r in 0..cfg.hidden {
            w_padded[r * patch_dim_padded..r * patch_dim_padded + patch_dim]
                .copy_from_slice(&w_sum[r * patch_dim..(r + 1) * patch_dim]);
        }
        let patch_proj = QWeight::from_bytes(
            ctx,
            bytemuck::cast_slice(&w_padded),
            GgmlType::F32,
            patch_dim_padded,
            cfg.hidden,
        )?;

        let pos_info = g.require("v.position_embd.weight")?;
        let pos_table = g.read_rows_f32(pos_info, 0..pos_info.rows())?;
        ensure!(pos_table.len() == cfg.pgrid * cfg.pgrid * cfg.hidden);

        let inv_freq = inv_freq_2d(ctx, cfg.head_dim, cfg.rope_theta)?;
        let zeros_h = Tensor::zeros(ctx, &[cfg.hidden], DType::F32)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let f = |s: &str| mapped.f32(&format!("v.blk.{il}.{s}"));
            let q = |s: &str| mapped.q(&format!("v.blk.{il}.{s}"));
            layers.push(VisionLayer {
                ln1_w: f("ln1.weight")?,
                ln1_b: f("ln1.bias")?,
                q: q("attn_q.weight")?,
                q_b: f("attn_q.bias")?,
                k: q("attn_k.weight")?,
                k_b: f("attn_k.bias")?,
                v: q("attn_v.weight")?,
                v_b: f("attn_v.bias")?,
                o: q("attn_out.weight")?,
                o_b: f("attn_out.bias")?,
                ln2_w: f("ln2.weight")?,
                ln2_b: f("ln2.bias")?,
                ff_up: q("ffn_up.weight")?,
                ff_up_b: f("ffn_up.bias")?,
                ff_down: q("ffn_down.weight")?,
                ff_down_b: f("ffn_down.bias")?,
            });
        }

        #[cfg(target_os = "linux")]
        let ane = super::vision_ane::AneGlimmerVision::maybe_load(ctx, &g, &cfg)?;

        let mut buffers = mapped.buffers();
        buffers.push(patch_proj.t.shared_buffer());
        buffers.push(inv_freq.shared_buffer());
        buffers.push(zeros_h.shared_buffer());

        Ok(Self {
            cfg,
            patch_proj,
            patch_dim_padded,
            pos_table,
            inv_freq,
            zeros_h,
            pre_ln_w: mapped.f32("v.pre_ln.weight")?,
            pre_ln_b: mapped.f32("v.pre_ln.bias")?,
            post_ln_w: mapped.f32("v.post_ln.weight")?,
            post_ln_b: mapped.f32("v.post_ln.bias")?,
            layers,
            mm0: mapped.q("mm.0.weight")?,
            mm1: mapped.q("mm.1.weight")?,
            mm2: mapped.q("mm.2.weight")?,
            buffers,
            #[cfg(target_os = "linux")]
            ane,
        })
    }

    pub fn weight_buffers(&self) -> &[Buffer] {
        &self.buffers
    }

    /// Encodes one preprocessed image into `[soft_tokens, proj_dim]` F32 embeddings.
    pub fn encode(&self, ctx: &MetalContext, input: &VisionInput) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let ff_dim = cfg.ff;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let n_tok = input.n_patches;
        ensure!(
            n_tok > 0
                && n_tok == input.grid_h * input.grid_w
                && input.grid_h.is_multiple_of(cfg.merge_size)
                && input.grid_w.is_multiple_of(cfg.merge_size)
                && input.patches.len() == n_tok * patch_dim,
            "invalid Glimmer VisionInput ({}x{}, {} patches)",
            input.grid_w,
            input.grid_h,
            n_tok
        );

        let plan = sparse_window_plan(input.grid_h, input.grid_w, cfg.pgrid);
        let pos_raster = interpolate_pos_embd(
            &self.pos_table,
            cfg.pgrid,
            h,
            input.grid_h,
            input.grid_w,
            cfg.swap_pos_wh,
        );

        // Permute patches (with trailing zero-pad to patch_dim_padded) and pos_embd
        // into sparse-window order before upload so ViT runs directly in window order.
        let mut patches_perm = vec![0.0f32; n_tok * self.patch_dim_padded];
        let mut pos_perm = vec![0.0f32; n_tok * h];
        for (i, &orig) in plan.sp_perm.iter().enumerate() {
            patches_perm[i * self.patch_dim_padded..i * self.patch_dim_padded + patch_dim]
                .copy_from_slice(&input.patches[orig * patch_dim..(orig + 1) * patch_dim]);
            pos_perm[i * h..(i + 1) * h]
                .copy_from_slice(&pos_raster[orig * h..(orig + 1) * h]);
        }

        let mut global_bounds = vec![0u32; 2 * n_tok];
        for i in 0..n_tok {
            global_bounds[2 * i] = 0;
            global_bounds[2 * i + 1] = n_tok as u32;
        }

        let ffn_chunk = n_tok.min(FFN_CHUNK);
        let xb_len = (n_tok * self.patch_dim_padded)
            .max(n_tok * h)
            .max(ffn_chunk * ff_dim);

        let h_perm = {
            let patches_t =
                Tensor::from_f32(ctx, &patches_perm, &[n_tok * self.patch_dim_padded])?;
            let pos_t = Tensor::from_f32(ctx, &pos_perm, &[n_tok * h])?;
            let pos_w_t = tensor_from_u32(ctx, &plan.pos_w)?;
            let pos_h_t = tensor_from_u32(ctx, &plan.pos_h)?;
            let sparse_b_t = tensor_from_u32(ctx, &plan.sparse_bounds)?;
            let global_b_t = tensor_from_u32(ctx, &global_bounds)?;

            let x = Tensor::uninit(ctx, &[n_tok * h], DType::F32)?;
            let h_buf = Tensor::uninit(ctx, &[n_tok * h], DType::F32)?;
            let q = Tensor::uninit(ctx, &[n_tok * h], DType::F32)?;
            let k = Tensor::uninit(ctx, &[n_tok * h], DType::F32)?;
            let v = Tensor::uninit(ctx, &[n_tok * h], DType::F32)?;
            let ff = Tensor::uninit(ctx, &[ffn_chunk * ff_dim], DType::F32)?;
            let xb = Tensor::uninit(ctx, &[xb_len], DType::BF16)?;

            // Patch projection + 2D learned position embedding + pre-LN -> x.
            let p = ctx.begin_concurrent()?;
            project_rows(ctx, &p, &patches_t, &xb, &[(&self.patch_proj, &h_buf)], n_tok)?;
            dispatch_bias_add(ctx, &p, &h_buf, &pos_t, 1, n_tok * h)?;
            dispatch_layernorm(
                ctx,
                &p,
                &h_buf,
                &self.pre_ln_w,
                &self.pre_ln_b,
                &x,
                n_tok,
                h,
                cfg.ln_eps,
            )?;
            p.commit_wait()?;
            drop(patches_t);
            drop(pos_t);

            let run_gpu_ffn = |p: &ComputePass<'_>, l: &VisionLayer, rows: usize| -> Result<()> {
                for off in (0..rows).step_by(ffn_chunk) {
                    let m = (rows - off).min(ffn_chunk);
                    let h_s = h_buf.view(off * h, &[m * h])?;
                    let q_s = q.view(off * h, &[m * h])?;
                    let x_s = x.view(off * h, &[m * h])?;
                    let ff_s = ff.view(0, &[m * ff_dim])?;
                    project_rows(ctx, p, &h_s, &xb, &[(&l.ff_up, &ff_s)], m)?;
                    dispatch_bias_gelu_erf(ctx, p, &ff_s, &l.ff_up_b, m, ff_dim, true)?;
                    project_rows(ctx, p, &ff_s, &xb, &[(&l.ff_down, &q_s)], m)?;
                    dispatch_bias_residual(ctx, p, &x_s, &q_s, &l.ff_down_b, m, h)?;
                }
                Ok(())
            };

            #[cfg(target_os = "linux")]
            if let Some(ane) = self.ane.as_ref() {
                let mut ring = super::vision_ane::AneGlimmerVision::new_ring();
                let n_ane = ane.hybrid_ane_rows(n_tok);
                let mut p = ctx.begin_concurrent()?;
                for il in 0..cfg.n_layer {
                    let l = &self.layers[il];
                    dispatch_layernorm(
                        ctx,
                        &p,
                        &x,
                        &l.ln1_w,
                        &l.ln1_b,
                        &h_buf,
                        n_tok,
                        h,
                        cfg.ln_eps,
                    )?;
                    if n_ane > 0 && ane.has_qkv(il) {
                        p = ane.run_qkv_hybrid(
                            ctx,
                            p,
                            &mut ring,
                            il,
                            &h_buf,
                            &q,
                            &k,
                            &v,
                            n_tok,
                            n_ane,
                            h,
                            |pass, n_gpu| {
                                let hg = h_buf.view(0, &[n_gpu * h])?;
                                let qg = q.view(0, &[n_gpu * h])?;
                                let kg = k.view(0, &[n_gpu * h])?;
                                let vg = v.view(0, &[n_gpu * h])?;
                                project_rows(
                                    ctx,
                                    pass,
                                    &hg,
                                    &xb,
                                    &[(&l.q, &qg), (&l.k, &kg), (&l.v, &vg)],
                                    n_gpu,
                                )?;
                                dispatch_bias_add(ctx, pass, &qg, &l.q_b, n_gpu, h)?;
                                dispatch_bias_add(ctx, pass, &kg, &l.k_b, n_gpu, h)?;
                                dispatch_bias_add(ctx, pass, &vg, &l.v_b, n_gpu, h)
                            },
                        )?;
                    } else if !ane.mode.is_hybrid() && ane.has_qkv(il) {
                        p = ane.run_qkv_full(
                            ctx, p, &mut ring, il, &h_buf, &q, &k, &v, n_tok, h,
                        )?;
                    } else {
                        project_rows(
                            ctx,
                            &p,
                            &h_buf,
                            &xb,
                            &[(&l.q, &q), (&l.k, &k), (&l.v, &v)],
                            n_tok,
                        )?;
                        dispatch_bias_add(ctx, &p, &q, &l.q_b, n_tok, h)?;
                        dispatch_bias_add(ctx, &p, &k, &l.k_b, n_tok, h)?;
                        dispatch_bias_add(ctx, &p, &v, &l.v_b, n_tok, h)?;
                    }
                    dispatch_rope2d(
                        ctx,
                        &p,
                        &q,
                        &k,
                        &pos_w_t,
                        &pos_h_t,
                        &self.inv_freq,
                        n_tok,
                        cfg.n_head,
                        cfg.head_dim,
                    )?;
                    let bounds =
                        if cfg.is_global_layer(il) { &global_b_t } else { &sparse_b_t };
                    dispatch_attn(
                        ctx,
                        &p,
                        &q,
                        &k,
                        &v,
                        bounds,
                        &h_buf,
                        n_tok,
                        cfg.n_head,
                        cfg.head_dim,
                    )?;
                    if !ane.mode.is_hybrid() && ane.has_wo(il) {
                        p = ane.run_wo_full(ctx, p, &mut ring, il, &h_buf, &q, n_tok, h)?;
                        dispatch_bias_residual(ctx, &p, &x, &q, &self.zeros_h, n_tok, h)?;
                    } else {
                        project_rows(ctx, &p, &h_buf, &xb, &[(&l.o, &q)], n_tok)?;
                        dispatch_bias_residual(ctx, &p, &x, &q, &l.o_b, n_tok, h)?;
                    }
                    dispatch_layernorm(
                        ctx,
                        &p,
                        &x,
                        &l.ln2_w,
                        &l.ln2_b,
                        &h_buf,
                        n_tok,
                        h,
                        cfg.ln_eps,
                    )?;
                    if n_ane > 0 && ane.has_ff_mlp(il) {
                        let n_gpu = n_tok - n_ane;
                        p = ane.run_ff_hybrid(
                            ctx,
                            p,
                            &mut ring,
                            il,
                            &h_buf,
                            &q,
                            n_tok,
                            n_ane,
                            h,
                            |pass, rows_gpu| run_gpu_ffn(pass, l, rows_gpu),
                        )?;
                        let x_ane = x.view(n_gpu * h, &[n_ane * h])?;
                        let q_ane = q.view(n_gpu * h, &[n_ane * h])?;
                        dispatch_bias_residual(
                            ctx,
                            &p,
                            &x_ane,
                            &q_ane,
                            &self.zeros_h,
                            n_ane,
                            h,
                        )?;
                    } else if !ane.mode.is_hybrid() && ane.has_ff_mlp(il) {
                        p = ane.run_ff_full(ctx, p, &mut ring, il, &h_buf, &q, n_tok, h)?;
                        dispatch_bias_residual(ctx, &p, &x, &q, &self.zeros_h, n_tok, h)?;
                    } else {
                        run_gpu_ffn(&p, l, n_tok)?;
                    }
                    if (il + 1) % COMMIT_STRIDE == 0 && il + 1 < cfg.n_layer {
                        ring.push(p.commit()?)?;
                        p = ctx.begin_concurrent()?;
                    }
                }
                dispatch_layernorm(
                    ctx,
                    &p,
                    &x,
                    &self.post_ln_w,
                    &self.post_ln_b,
                    &h_buf,
                    n_tok,
                    h,
                    cfg.ln_eps,
                )?;
                ring.push(p.commit()?)?;
                ring.wait_all()?;
            } else {
                for chunk_start in (0..cfg.n_layer).step_by(COMMIT_STRIDE) {
                    let chunk_end = (chunk_start + COMMIT_STRIDE).min(cfg.n_layer);
                    let p = ctx.begin_concurrent()?;
                    for il in chunk_start..chunk_end {
                        let l = &self.layers[il];
                        // LN1 + Q/K/V projections + biases + 2D RoPE
                        dispatch_layernorm(
                            ctx,
                            &p,
                            &x,
                            &l.ln1_w,
                            &l.ln1_b,
                            &h_buf,
                            n_tok,
                            h,
                            cfg.ln_eps,
                        )?;
                        project_rows(
                            ctx,
                            &p,
                            &h_buf,
                            &xb,
                            &[(&l.q, &q), (&l.k, &k), (&l.v, &v)],
                            n_tok,
                        )?;
                        dispatch_bias_add(ctx, &p, &q, &l.q_b, n_tok, h)?;
                        dispatch_bias_add(ctx, &p, &k, &l.k_b, n_tok, h)?;
                        dispatch_bias_add(ctx, &p, &v, &l.v_b, n_tok, h)?;
                        dispatch_rope2d(
                            ctx,
                            &p,
                            &q,
                            &k,
                            &pos_w_t,
                            &pos_h_t,
                            &self.inv_freq,
                            n_tok,
                            cfg.n_head,
                            cfg.head_dim,
                        )?;
                        let bounds =
                            if cfg.is_global_layer(il) { &global_b_t } else { &sparse_b_t };
                        dispatch_attn(
                            ctx,
                            &p,
                            &q,
                            &k,
                            &v,
                            bounds,
                            &h_buf,
                            n_tok,
                            cfg.n_head,
                            cfg.head_dim,
                        )?;
                        // Output projection + bias + residual
                        project_rows(ctx, &p, &h_buf, &xb, &[(&l.o, &q)], n_tok)?;
                        dispatch_bias_residual(ctx, &p, &x, &q, &l.o_b, n_tok, h)?;

                        // LN2 + chunked FFN (up -> bias+gelu_erf -> down -> bias+residual)
                        dispatch_layernorm(
                            ctx,
                            &p,
                            &x,
                            &l.ln2_w,
                            &l.ln2_b,
                            &h_buf,
                            n_tok,
                            h,
                            cfg.ln_eps,
                        )?;
                        run_gpu_ffn(&p, l, n_tok)?;
                    }
                    if chunk_end == cfg.n_layer {
                        dispatch_layernorm(
                            ctx,
                            &p,
                            &x,
                            &self.post_ln_w,
                            &self.post_ln_b,
                            &h_buf,
                            n_tok,
                            h,
                            cfg.ln_eps,
                        )?;
                    }
                    p.commit_wait()?;
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                for chunk_start in (0..cfg.n_layer).step_by(COMMIT_STRIDE) {
                    let chunk_end = (chunk_start + COMMIT_STRIDE).min(cfg.n_layer);
                    let p = ctx.begin_concurrent()?;
                    for il in chunk_start..chunk_end {
                        let l = &self.layers[il];
                        dispatch_layernorm(
                            ctx,
                            &p,
                            &x,
                            &l.ln1_w,
                            &l.ln1_b,
                            &h_buf,
                            n_tok,
                            h,
                            cfg.ln_eps,
                        )?;
                        project_rows(
                            ctx,
                            &p,
                            &h_buf,
                            &xb,
                            &[(&l.q, &q), (&l.k, &k), (&l.v, &v)],
                            n_tok,
                        )?;
                        dispatch_bias_add(ctx, &p, &q, &l.q_b, n_tok, h)?;
                        dispatch_bias_add(ctx, &p, &k, &l.k_b, n_tok, h)?;
                        dispatch_bias_add(ctx, &p, &v, &l.v_b, n_tok, h)?;
                        dispatch_rope2d(
                            ctx,
                            &p,
                            &q,
                            &k,
                            &pos_w_t,
                            &pos_h_t,
                            &self.inv_freq,
                            n_tok,
                            cfg.n_head,
                            cfg.head_dim,
                        )?;
                        let bounds =
                            if cfg.is_global_layer(il) { &global_b_t } else { &sparse_b_t };
                        dispatch_attn(
                            ctx,
                            &p,
                            &q,
                            &k,
                            &v,
                            bounds,
                            &h_buf,
                            n_tok,
                            cfg.n_head,
                            cfg.head_dim,
                        )?;
                        project_rows(ctx, &p, &h_buf, &xb, &[(&l.o, &q)], n_tok)?;
                        dispatch_bias_residual(ctx, &p, &x, &q, &l.o_b, n_tok, h)?;
                        dispatch_layernorm(
                            ctx,
                            &p,
                            &x,
                            &l.ln2_w,
                            &l.ln2_b,
                            &h_buf,
                            n_tok,
                            h,
                            cfg.ln_eps,
                        )?;
                        run_gpu_ffn(&p, l, n_tok)?;
                    }
                    if chunk_end == cfg.n_layer {
                        dispatch_layernorm(
                            ctx,
                            &p,
                            &x,
                            &self.post_ln_w,
                            &self.post_ln_b,
                            &h_buf,
                            n_tok,
                            h,
                            cfg.ln_eps,
                        )?;
                    }
                    p.commit_wait()?;
                }
            }
            h_buf.to_f32()?
        };

        // Un-permute and apply channel-outer ds x ds pixel-shuffle on host.
        let n_out = (input.grid_h / cfg.merge_size) * (input.grid_w / cfg.merge_size);
        let shuffled = unpermute_and_pixel_shuffle(
            &h_perm,
            &plan.inv_perm,
            input.grid_h,
            input.grid_w,
            h,
            cfg.merge_size,
        );
        let shuffled_dim = h * cfg.merge_size * cfg.merge_size;

        // 3-layer erf-GELU MLP projector: mm.0 -> gelu_erf -> mm.1 -> gelu_erf -> mm.2.
        let p_in = Tensor::from_f32(ctx, &shuffled, &[n_out * shuffled_dim])?;
        let p_h0 = Tensor::uninit(ctx, &[n_out * cfg.mm_hidden_0], DType::F32)?;
        let p_h1 = Tensor::uninit(ctx, &[n_out * cfg.mm_hidden_1], DType::F32)?;
        let p_out = Tensor::uninit(ctx, &[n_out * cfg.proj_dim], DType::F32)?;
        let xb_proj = Tensor::uninit(
            ctx,
            &[n_out * shuffled_dim.max(cfg.mm_hidden_0).max(cfg.mm_hidden_1)],
            DType::BF16,
        )?;
        let p = ctx.begin_concurrent()?;
        project_rows(ctx, &p, &p_in, &xb_proj, &[(&self.mm0, &p_h0)], n_out)?;
        dispatch_bias_gelu_erf(ctx, &p, &p_h0, &p_h0, n_out, cfg.mm_hidden_0, false)?;
        project_rows(ctx, &p, &p_h0, &xb_proj, &[(&self.mm1, &p_h1)], n_out)?;
        dispatch_bias_gelu_erf(ctx, &p, &p_h1, &p_h1, n_out, cfg.mm_hidden_1, false)?;
        project_rows(ctx, &p, &p_h1, &xb_proj, &[(&self.mm2, &p_out)], n_out)?;
        p.commit_wait()?;
        p_out.to_f32()
    }
}
