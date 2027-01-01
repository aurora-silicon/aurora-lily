//! Vision tower (`gemma4v`) GPU execution and packed multi-image/video-frame batching.

use anyhow::{Context, Result, ensure};
use half::bf16;
use rayon::prelude::*;

use super::media::VisionInput;
use super::mmproj::{ClipClamp, VisionConfig};
use crate::gguf::Mapped;
use crate::gguf::{GgmlType, Gguf};
use crate::kernels::embeddinggemma2 as k;
use crate::kernels::embeddinggemma2_mm as k_mm;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Maximum vision patches packed into a single GPU forward pass.
pub const MAX_VISION_PATCHES: usize = 16_384;
/// The largest image or video frame budget without matrix units. Vision
/// attention is all-to-all over 9 patches per soft token, and the driver gives
/// a job about 2 s; there the tower also takes one image per pass and submits
/// each layer as its own job.
// shortcut: sized from an M5 Pro with matrix units switched off (about 0.12 s
// a layer at 560). An M1 takes 1.32 s for one layer's attention at 560
// (2026-11-29), so that attention goes as jobs of bounded rows
// (`k::attention_jobs`); measure the rest of a layer before raising it.
pub const MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS: usize = 560;
/// Short-pass Vulkan command-buffer threshold for single small images (non-MU GPUs).
pub const VISION_SHORT_PASS_MAX_PATCHES: usize = 512;
/// Short-pass Vulkan command-buffer threshold on GPUs with matrix units.
pub const VISION_SHORT_PASS_MAX_PATCHES_MU: usize = 4096;

/// One transformer block in `gemma4v`.
pub struct VisionLayerW {
    pub ln1: Tensor,
    pub q: QWeight,
    pub k: QWeight,
    pub v: QWeight,
    pub attn_out: QWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_post_norm: Tensor,
    pub ln2: Tensor,
    pub ffn_gate: QWeight,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    pub ffn_post_norm: Tensor,
    pub q_clamp: ClipClamp,
    pub k_clamp: ClipClamp,
    pub v_clamp: ClipClamp,
    pub attn_out_clamp: ClipClamp,
    pub ffn_gate_clamp: ClipClamp,
    pub ffn_up_clamp: ClipClamp,
    pub ffn_down_clamp: ClipClamp,
}

/// Loaded `gemma4v` vision encoder on GPU.
pub struct VisionTower {
    pub cfg: VisionConfig,
    pub patch_proj: QWeight,
    pub pos_embd: Tensor,
    pub inv_freq_2d: Tensor,
    pub layers: Vec<VisionLayerW>,
    pub std_bias: Option<Tensor>,
    pub std_scale: Option<Tensor>,
    pub mm_proj: QWeight,
    pub mm_proj_clamp: ClipClamp,
    extra_buffers: Vec<Buffer>,
}

/// Reusable GPU scratch workspace for vision encoding.
///
/// F32 fallback buffers (`patches_f32`, `h_f32`, `heads_f32`, `mid_f32`, `gate_f32`,
/// `up_f32`, `pool_f32`) are allocated lazily only when a non-MU GPU, non-MU weight
/// type, or active vision clamp actually reads them.
pub struct VisionScratch {
    pub max_patches: usize,
    pub max_soft: usize,
    dummy_f32: Tensor,
    patches_f32: Option<Tensor>,
    patches_bf16: Tensor,
    pos_x: Tensor,
    pos_y: Tensor,
    seq_bounds: Tensor,
    pool_meta: Tensor,
    x: Tensor,
    h_bf16: Tensor,
    h_f32: Option<Tensor>,
    q_f32: Tensor,
    k_f32: Tensor,
    v_f32: Tensor,
    q_f16: Tensor,
    k_f16: Tensor,
    v_f16: Tensor,
    heads_bf16: Tensor,
    heads_f32: Option<Tensor>,
    attn_out: Tensor,
    mid_bf16: Tensor,
    mid_f32: Option<Tensor>,
    gate_f32: Option<Tensor>,
    up_f32: Option<Tensor>,
    ffn_out: Tensor,
    pool_bf16: Tensor,
    pool_f32: Option<Tensor>,
    out_emb: Tensor,
    i8_scratch: Option<Tensor>,
}

impl VisionScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &VisionConfig,
        max_patches: usize,
    ) -> Result<Self> {
        let mp = max_patches.max(256).next_multiple_of(64);
        let ms = mp.div_ceil(cfg.merge_size * cfg.merge_size).max(64);
        let h = cfg.hidden;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;

        Ok(Self {
            max_patches: mp,
            max_soft: ms,
            dummy_f32: Tensor::uninit(ctx, &[1], DType::F32)?,
            patches_f32: None,
            patches_bf16: Tensor::uninit(ctx, &[mp, patch_dim], DType::BF16)?,
            pos_x: Tensor::uninit(ctx, &[mp], DType::U32)?,
            pos_y: Tensor::uninit(ctx, &[mp], DType::U32)?,
            seq_bounds: Tensor::uninit(ctx, &[2 * mp], DType::U32)?,
            pool_meta: Tensor::uninit(ctx, &[4 * ms], DType::U32)?,
            x: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            h_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            h_f32: None,
            q_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            k_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            v_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            q_f16: Tensor::uninit(ctx, &[mp, h], DType::F16)?,
            k_f16: Tensor::uninit(ctx, &[mp, h], DType::F16)?,
            v_f16: Tensor::uninit(ctx, &[mp, h], DType::F16)?,
            heads_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            heads_f32: None,
            attn_out: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            mid_bf16: Tensor::uninit(ctx, &[mp, cfg.ff], DType::BF16)?,
            mid_f32: None,
            gate_f32: None,
            up_f32: None,
            ffn_out: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            pool_bf16: Tensor::uninit(ctx, &[ms, h], DType::BF16)?,
            pool_f32: None,
            out_emb: Tensor::uninit(ctx, &[ms, cfg.proj_dim], DType::F32)?,
            i8_scratch: None,
        })
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        cfg: &VisionConfig,
        patches: usize,
        soft: usize,
    ) -> Result<()> {
        if patches > self.max_patches || soft > self.max_soft {
            let need_p = patches.max(soft * cfg.merge_size * cfg.merge_size);
            *self = Self::new(ctx, cfg, need_p.max(self.max_patches))?;
        }
        Ok(())
    }

    fn ensure_f32_fallback(
        &mut self,
        ctx: &MetalContext,
        cfg: &VisionConfig,
    ) -> Result<()> {
        let mp = self.max_patches;
        let ms = self.max_soft;
        let h = cfg.hidden;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        if self.patches_f32.is_none() {
            self.patches_f32 = Some(Tensor::uninit(ctx, &[mp, patch_dim], DType::F32)?);
        }
        if self.h_f32.is_none() {
            self.h_f32 = Some(Tensor::uninit(ctx, &[mp, h], DType::F32)?);
        }
        if self.heads_f32.is_none() {
            self.heads_f32 = Some(Tensor::uninit(ctx, &[mp, h], DType::F32)?);
        }
        if self.mid_f32.is_none() {
            self.mid_f32 = Some(Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?);
        }
        if self.gate_f32.is_none() {
            self.gate_f32 = Some(Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?);
        }
        if self.up_f32.is_none() {
            self.up_f32 = Some(Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?);
        }
        if self.pool_f32.is_none() {
            self.pool_f32 = Some(Tensor::uninit(ctx, &[ms, h], DType::F32)?);
        }
        Ok(())
    }

    fn ensure_i8_scratch(
        &mut self,
        ctx: &MetalContext,
        tower: &VisionTower,
        m: usize,
    ) -> Result<()> {
        if !k::i8_enabled(ctx) || m <= 32 {
            return Ok(());
        }
        let mut max_k = 0usize;
        let mut consider = |w: &QWeight| {
            if w.ty == GgmlType::Q8_0 && w.cols.is_multiple_of(32) {
                max_k = max_k.max(w.cols);
            }
        };
        consider(&tower.patch_proj);
        consider(&tower.mm_proj);
        for l in &tower.layers {
            consider(&l.attn_out);
            consider(&l.ffn_gate);
            consider(&l.ffn_up);
            consider(&l.ffn_down);
        }
        if max_k == 0 {
            return Ok(());
        }
        let Some(need) = k::i8_scratch_bytes(self.max_patches, max_k, false) else {
            return Ok(());
        };
        if self.i8_scratch.as_ref().is_none_or(|t| t.byte_len() < need) {
            self.i8_scratch =
                Some(Tensor::uninit(ctx, &[need.div_ceil(4)], DType::U32)?);
        }
        Ok(())
    }
}

/// Returns the end of the pass that starts at `inputs[start]`: one image without
/// matrix units, else as many as fit [`MAX_VISION_PATCHES`] (at least one).
fn pass_end(inputs: &[&VisionInput], start: usize, mu: bool) -> usize {
    let mut end = start + 1;
    let mut patches = inputs[start].n_patches;
    while mu && end < inputs.len() {
        patches += inputs[end].n_patches;
        if patches > MAX_VISION_PATCHES {
            break;
        }
        end += 1;
    }
    end
}

/// Returns the patches of the largest pass [`VisionTower::encode_batch`] makes
/// of `inputs`: a scratch of this size never grows while encoding them.
pub(crate) fn largest_pass_patches(inputs: &[&VisionInput], mu: bool) -> usize {
    let mut largest = 0;
    let mut start = 0;
    while start < inputs.len() {
        let end = pass_end(inputs, start, mu);
        largest = largest.max(inputs[start..end].iter().map(|i| i.n_patches).sum());
        start = end;
    }
    largest
}

fn geglu_fused_takes(gate: &QWeight, up: &QWeight, m: usize, mu: bool) -> bool {
    if !mu || gate.ty != up.ty || gate.row_bytes != up.row_bytes {
        return false;
    }
    let k = gate.cols;
    match gate.ty {
        GgmlType::Bf16 => k.is_multiple_of(64),
        GgmlType::Q8_0 => k.is_multiple_of(32),
        GgmlType::Q4K => {
            k.is_multiple_of(256) && m > crate::kernels::glm53::GEMV_MAX_ROWS
        }
        _ => false,
    }
}

pub(crate) fn load_linear_as_bf16_or_qweight(
    ctx: &MetalContext,
    gguf: &Gguf,
    mapped: &Mapped,
    name: &str,
    cols: usize,
    rows: usize,
    extra: &mut Vec<Buffer>,
) -> Result<QWeight> {
    let info = gguf.require(name)?;
    if info.dims.len() == 2 && info.ty != GgmlType::F32 {
        return mapped.q(name);
    }
    let vals = gguf
        .read_rows_f32(info, 0..info.rows())
        .with_context(|| format!("reading {name} to convert to BF16"))?;
    ensure!(
        vals.len() == rows * cols,
        "{name} element count {} != {rows} * {cols}",
        vals.len()
    );
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in &vals {
        bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    let qw = QWeight::from_bytes(ctx, &bytes, GgmlType::Bf16, cols, rows)?;
    extra.push(qw.t.shared_buffer());
    Ok(qw)
}

fn inv_freq_2d(ctx: &MetalContext, head_dim: usize, rope_theta: f32) -> Result<Tensor> {
    let half = head_dim / 2;
    let pairs = head_dim / 4;
    let freqs: Vec<f32> = (0..pairs)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / half as f32))
        .collect();
    Tensor::from_f32(ctx, &freqs, &[pairs])
}

fn stage_u32(dst: &Tensor, words: &[u32]) -> Result<()> {
    if words.is_empty() {
        return Ok(());
    }
    dst.view(0, &[words.len()])?.write_bytes(bytemuck::cast_slice(words))
}

fn stage_vision_patches(
    dst_f32: Option<&Tensor>,
    dst_bf16: &Tensor,
    inputs: &[&VisionInput],
    total_elems: usize,
) -> Result<()> {
    if total_elems == 0 {
        return Ok(());
    }
    ensure!(dst_bf16.dtype() == DType::BF16 && dst_bf16.numel() >= total_elems);
    let bf16_ptr = dst_bf16.contents_ptr();
    ensure!((bf16_ptr as usize).is_multiple_of(2));
    // SAFETY: GPU is idle on VisionScratch between commit_wait-synchronized chunks,
    // pointer is 2-byte aligned, and the allocation holds at least `total_elems` u16s.
    let dst_bf16_slice =
        unsafe { core::slice::from_raw_parts_mut(bf16_ptr.cast::<u16>(), total_elems) };
    let mut dst_f32_slice = match dst_f32 {
        Some(t) => {
            ensure!(t.dtype() == DType::F32 && t.numel() >= total_elems);
            let ptr = t.contents_ptr();
            ensure!((ptr as usize).is_multiple_of(4));
            // SAFETY: GPU is idle, pointer is 4-byte aligned, and length is checked.
            Some(unsafe {
                core::slice::from_raw_parts_mut(ptr.cast::<f32>(), total_elems)
            })
        }
        None => None,
    };

    let mut off = 0usize;
    for &vis in inputs {
        let src = &vis.patches;
        let n = src.len();
        let bf_dst = &mut dst_bf16_slice[off..off + n];
        if n >= 131_072 {
            bf_dst.par_chunks_mut(16_384).zip(src.par_chunks(16_384)).for_each(
                |(d, s)| {
                    for (out, &v) in d.iter_mut().zip(s) {
                        *out = bf16::from_f32(v).to_bits();
                    }
                },
            );
        } else {
            for (out, &v) in bf_dst.iter_mut().zip(src) {
                *out = bf16::from_f32(v).to_bits();
            }
        }
        if let Some(f32_dst) = dst_f32_slice.as_deref_mut() {
            f32_dst[off..off + n].copy_from_slice(src);
        }
        off += n;
    }
    ensure!(off == total_elems);
    Ok(())
}

impl VisionTower {
    pub(crate) fn load(
        ctx: &MetalContext,
        gguf: &Gguf,
        mapped: &Mapped,
        cfg: VisionConfig,
    ) -> Result<Self> {
        let h = cfg.hidden;
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let mut extra_buffers = Vec::new();
        let patch_proj = load_linear_as_bf16_or_qweight(
            ctx,
            gguf,
            mapped,
            "v.patch_embd.weight",
            patch_dim,
            h,
            &mut extra_buffers,
        )?;
        let pos_embd = mapped.f32("v.position_embd.weight")?;
        let std_bias = if cfg.has_std { Some(mapped.f32("v.std_bias")?) } else { None };
        let std_scale =
            if cfg.has_std { Some(mapped.f32("v.std_scale")?) } else { None };
        let mm_proj = mapped.q("mm.input_projection.weight")?;
        let mm_proj_clamp = ClipClamp::from_gguf(gguf, "mm.input_projection.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let f = |s: &str| mapped.f32(&format!("v.blk.{il}.{s}"));
            let q = |s: &str| mapped.q(&format!("v.blk.{il}.{s}"));
            let c = |s: &str| ClipClamp::from_gguf(gguf, &format!("v.blk.{il}.{s}"));
            layers.push(VisionLayerW {
                ln1: f("ln1.weight")?,
                q: q("attn_q.weight")?,
                k: q("attn_k.weight")?,
                v: q("attn_v.weight")?,
                attn_out: q("attn_out.weight")?,
                q_norm: f("attn_q_norm.weight")?,
                k_norm: f("attn_k_norm.weight")?,
                attn_post_norm: f("attn_post_norm.weight")?,
                ln2: f("ln2.weight")?,
                ffn_gate: q("ffn_gate.weight")?,
                ffn_up: q("ffn_up.weight")?,
                ffn_down: q("ffn_down.weight")?,
                ffn_post_norm: f("ffn_post_norm.weight")?,
                q_clamp: c("attn_q.weight")?,
                k_clamp: c("attn_k.weight")?,
                v_clamp: c("attn_v.weight")?,
                attn_out_clamp: c("attn_out.weight")?,
                ffn_gate_clamp: c("ffn_gate.weight")?,
                ffn_up_clamp: c("ffn_up.weight")?,
                ffn_down_clamp: c("ffn_down.weight")?,
            });
        }

        let tower = Self {
            inv_freq_2d: inv_freq_2d(ctx, cfg.head_dim, cfg.rope_theta)?,
            cfg,
            patch_proj,
            pos_embd,
            layers,
            std_bias,
            std_scale,
            mm_proj,
            mm_proj_clamp,
            extra_buffers,
        };
        tower.prewarm(ctx)?;
        Ok(tower)
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        ctx: &MetalContext,
        cfg: VisionConfig,
        patch_proj: QWeight,
        pos_embd: Tensor,
        layers: Vec<VisionLayerW>,
        mm_proj: QWeight,
    ) -> Result<Self> {
        Ok(Self {
            inv_freq_2d: inv_freq_2d(ctx, cfg.head_dim, cfg.rope_theta)?,
            cfg,
            patch_proj,
            pos_embd,
            layers,
            std_bias: None,
            std_scale: None,
            mm_proj,
            mm_proj_clamp: ClipClamp::default(),
            extra_buffers: Vec::new(),
        })
    }

    pub fn prewarm(&self, ctx: &MetalContext) -> Result<()> {
        let rope_name = match self.cfg.head_dim {
            64 => "eg2_v_qkv_rope2d_64",
            72 => "eg2_v_qkv_rope2d_72",
            other => anyhow::bail!("eg2_v prewarm unsupported head_dim {other}"),
        };
        for name in ["eg2_v_add_pos_norm", rope_name, "eg2_v_pool_norm"] {
            let _ = ctx.pipeline(name, k_mm::SOURCE, MslVersion::V3_1)?;
        }
        let has_clamp = self.mm_proj_clamp.is_active()
            || self.layers.iter().any(|l| {
                l.q_clamp.is_active()
                    || l.k_clamp.is_active()
                    || l.v_clamp.is_active()
                    || l.attn_out_clamp.is_active()
                    || l.ffn_gate_clamp.is_active()
                    || l.ffn_up_clamp.is_active()
                    || l.ffn_down_clamp.is_active()
            });
        if has_clamp {
            let _ =
                ctx.pipeline("eg2_clamp_f32_bf16", k_mm::SOURCE, MslVersion::V3_1)?;
        }
        let attn_src = if ctx.matrix_units() { k::SOURCE_ATTN } else { k::SOURCE };
        let attn_name = match (ctx.matrix_units(), self.cfg.head_dim) {
            (true, 64) => "eg2_attn_mu_64",
            (true, 72) => "eg2_attn_mu_72",
            (false, 64) => "eg2_attn_scalar_64",
            (false, 72) => "eg2_attn_scalar_72",
            (_, other) => anyhow::bail!("eg2_v prewarm unsupported head_dim {other}"),
        };
        let _ = ctx.pipeline(attn_name, attn_src, MslVersion::V3_1)?;
        for name in ["eg2_post_attn", "eg2_post_ffn"] {
            let _ = ctx.pipeline(name, k::SOURCE, MslVersion::V3_1)?;
        }
        for l in &self.layers {
            if k::k16_takes(&l.ffn_down) {
                let (name, src) = match (ctx.matrix_units(), l.ffn_down.ty) {
                    (true, GgmlType::F16) => ("eg2_gemm_k16_f16", k::SOURCE_GEMM),
                    (true, GgmlType::Bf16) => ("eg2_gemm_k16_bf16", k::SOURCE_GEMM),
                    (true, GgmlType::F32) => ("eg2_gemm_k16_f32", k::SOURCE_GEMM),
                    (false, GgmlType::F16) => ("eg2_sgemm_k16_f16", k::SOURCE),
                    (false, GgmlType::Bf16) => ("eg2_sgemm_k16_bf16", k::SOURCE),
                    (false, GgmlType::F32) => ("eg2_sgemm_k16_f32", k::SOURCE),
                    _ => continue,
                };
                let _ = ctx.pipeline(name, src, MslVersion::V3_1)?;
                break;
            }
        }
        if ctx.matrix_units() {
            let has_bf16 = self.layers.iter().any(|l| l.q.ty == GgmlType::Bf16)
                || self.mm_proj.ty == GgmlType::Bf16
                || self.patch_proj.ty == GgmlType::Bf16;
            let has_q8 = self.patch_proj.ty == GgmlType::Q8_0
                || self.mm_proj.ty == GgmlType::Q8_0
                || self.layers.iter().any(|l| {
                    l.q.ty == GgmlType::Q8_0
                        || l.k.ty == GgmlType::Q8_0
                        || l.v.ty == GgmlType::Q8_0
                        || l.attn_out.ty == GgmlType::Q8_0
                        || l.ffn_gate.ty == GgmlType::Q8_0
                        || l.ffn_up.ty == GgmlType::Q8_0
                        || l.ffn_down.ty == GgmlType::Q8_0
                });
            if has_bf16 {
                if self.cfg.head_dim == 64 {
                    let _ = ctx.pipeline(
                        "eg2_v_qkv_rope2d_bf16_m64",
                        k_mm::SOURCE,
                        MslVersion::V3_1,
                    )?;
                }
                for name in [
                    "eg2_cmat_bf16_n16_sk4",
                    "eg2_gemm_bf16_sets_m16",
                    "eg2_gemm_bf16_sets_m64",
                    "eg2_gemm_geglu_bf16_sk4",
                    "eg2_gemm_geglu_bf16_m16",
                    "eg2_gemm_geglu_bf16_m64",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
            }
            if has_q8 {
                if self.cfg.head_dim == 64 {
                    let _ = ctx.pipeline(
                        "eg2_v_qkv_rope2d_q8_0_m128",
                        k_mm::SOURCE,
                        MslVersion::V3_1,
                    )?;
                }
                for name in [
                    "eg2_cmat_q8_0_n16_sk4",
                    "eg2_cmat_q8_0_n16_sk8",
                    "eg2_gemm_q8_0_sets_m16",
                    "eg2_gemm_q8_0_sets_m32",
                    "eg2_gemm_q8_0_sets_m128",
                    "eg2_gemm_geglu_q8_0_sk4",
                    "eg2_gemm_geglu_q8_0_m16",
                    "eg2_gemm_geglu_q8_0_m128",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
                if k::i8_enabled(ctx) {
                    for name in [
                        "eg2_quant_bf16_to_i8_g32_b_m32",
                        "eg2_i8_q8_0_sets_m64",
                        "eg2_i8_geglu_q8_0_m32",
                    ] {
                        let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn weight_buffers(&self) -> Vec<Buffer> {
        self.extra_buffers.clone()
    }

    pub fn new_scratch(
        &self,
        ctx: &MetalContext,
        max_patches: usize,
    ) -> Result<VisionScratch> {
        VisionScratch::new(ctx, &self.cfg, max_patches)
    }

    /// Encodes a slice of still images / video frames in packed GPU batches
    /// (isolated via `seq_bounds`) and returns concatenated `[total_soft_tokens, proj_dim]` F32.
    pub fn encode_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut VisionScratch,
        inputs: &[&VisionInput],
    ) -> Result<Vec<f32>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let mu = ctx.matrix_units();
        ensure!(
            mu || inputs
                .iter()
                .all(|i| i.soft_tokens <= MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS),
            "without matrix units an image takes at most \
             {MAX_SOFT_TOKENS_WITHOUT_MATRIX_UNITS} soft tokens"
        );
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let total_soft_all: usize = inputs.iter().map(|i| i.soft_tokens).sum();
        let mut out_all = Vec::with_capacity(total_soft_all * cfg.proj_dim);

        let mut idx = 0usize;
        while idx < inputs.len() {
            let end = pass_end(inputs, idx, mu);
            let m: usize = inputs[idx..end].iter().map(|i| i.n_patches).sum();
            let chunk_soft: usize =
                inputs[idx..end].iter().map(|i| i.soft_tokens).sum();
            sc.ensure_capacity(ctx, cfg, m, chunk_soft)?;
            // Keep small images on their standalone precision when
            // batching them crosses the INT8 activation threshold.
            let allow_i8 = m > 32 && inputs[idx..end].iter().any(|v| v.n_patches > 32);
            if allow_i8 {
                sc.ensure_i8_scratch(ctx, self, m)?;
            }

            let need_f32_fallback = !mu
                || k::needs_f32(&self.patch_proj, m, mu)
                || k::needs_f32(&self.mm_proj, chunk_soft, mu)
                || self.mm_proj_clamp.is_active()
                || self.layers.iter().any(|l| {
                    k::needs_f32(&l.q, m, mu)
                        || k::needs_f32(&l.k, m, mu)
                        || k::needs_f32(&l.v, m, mu)
                        || k::needs_f32(&l.attn_out, m, mu)
                        || k::needs_f32(&l.ffn_gate, m, mu)
                        || k::needs_f32(&l.ffn_up, m, mu)
                        || k::needs_f32(&l.ffn_down, m, mu)
                        || l.q_clamp.is_active()
                        || l.k_clamp.is_active()
                        || l.v_clamp.is_active()
                        || l.attn_out_clamp.is_active()
                        || l.ffn_gate_clamp.is_active()
                        || l.ffn_up_clamp.is_active()
                        || l.ffn_down_clamp.is_active()
                        || !geglu_fused_takes(&l.ffn_gate, &l.ffn_up, m, mu)
                });
            if need_f32_fallback {
                sc.ensure_f32_fallback(ctx, cfg)?;
            }

            let mut pos_x = Vec::with_capacity(m);
            let mut pos_y = Vec::with_capacity(m);
            let mut seq_bounds = Vec::with_capacity(2 * m);
            let mut pool_meta = Vec::with_capacity(4 * chunk_soft);

            let mut patch_base = 0usize;
            for &vis in &inputs[idx..end] {
                ensure!(
                    vis.patches.len() == vis.n_patches * patch_dim
                        && vis.pos_x.len() == vis.n_patches
                        && vis.pos_y.len() == vis.n_patches
                        && vis.grid_w.is_multiple_of(cfg.merge_size)
                        && vis.grid_h.is_multiple_of(cfg.merge_size),
                    "invalid VisionInput dimensions ({}x{}, {} patches)",
                    vis.grid_w,
                    vis.grid_h,
                    vis.n_patches
                );
                pos_x.extend_from_slice(&vis.pos_x);
                pos_y.extend_from_slice(&vis.pos_y);
                let s0 = u32::try_from(patch_base)?;
                let s1 = u32::try_from(patch_base + vis.n_patches)?;
                for _ in 0..vis.n_patches {
                    seq_bounds.push(s0);
                    seq_bounds.push(s1);
                }
                let sw = vis.grid_w / cfg.merge_size;
                let sh = vis.grid_h / cfg.merge_size;
                for oy in 0..sh {
                    for ox in 0..sw {
                        pool_meta.push(s0);
                        pool_meta.push(vis.grid_w as u32);
                        pool_meta.push(ox as u32);
                        pool_meta.push(oy as u32);
                    }
                }
                patch_base += vis.n_patches;
            }

            let patch_need_f32 = k::needs_f32(&self.patch_proj, m, mu);
            let patches_f32_buf = sc.patches_f32.as_ref().unwrap_or(&sc.dummy_f32);
            let h_f32_buf = sc.h_f32.as_ref().unwrap_or(&sc.dummy_f32);
            let heads_f32_buf = sc.heads_f32.as_ref().unwrap_or(&sc.dummy_f32);
            let mid_f32_buf = sc.mid_f32.as_ref().unwrap_or(&sc.dummy_f32);
            let gate_f32_buf = sc.gate_f32.as_ref().unwrap_or(&sc.dummy_f32);
            let up_f32_buf = sc.up_f32.as_ref().unwrap_or(&sc.dummy_f32);
            let pool_f32_buf = sc.pool_f32.as_ref().unwrap_or(&sc.dummy_f32);

            stage_vision_patches(
                patch_need_f32.then_some(patches_f32_buf),
                &sc.patches_bf16,
                &inputs[idx..end],
                m * patch_dim,
            )?;
            stage_u32(&sc.pos_x, &pos_x)?;
            stage_u32(&sc.pos_y, &pos_y)?;
            stage_u32(&sc.seq_bounds, &seq_bounds)?;
            stage_u32(&sc.pool_meta, &pool_meta)?;

            let mut pass = ctx.begin_concurrent()?;
            let short_limit = if mu {
                VISION_SHORT_PASS_MAX_PATCHES_MU
            } else {
                VISION_SHORT_PASS_MAX_PATCHES
            };
            if m <= short_limit {
                pass.set_short();
            }

            let patches_f32 = if patch_need_f32 {
                patches_f32_buf.view(0, &[m * patch_dim])?
            } else {
                sc.dummy_f32.clone()
            };
            let patches_bf16 = sc.patches_bf16.view(0, &[m * patch_dim])?;
            let x_view = sc.x.view(0, &[m * h])?;
            let i8_sc = sc.i8_scratch.as_ref().filter(|_| allow_i8);
            k::proj_sets_i8(
                ctx,
                &pass,
                &patches_f32,
                &patches_bf16,
                &[(&self.patch_proj, &x_view)],
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            let l0_need_f32 = {
                let l0 = &self.layers[0];
                k::needs_f32(&l0.q, m, mu)
                    || k::needs_f32(&l0.k, m, mu)
                    || k::needs_f32(&l0.v, m, mu)
                    || l0.q_clamp.inp_active()
                    || l0.k_clamp.inp_active()
                    || l0.v_clamp.inp_active()
            };
            k_mm::vision_add_pos_norm(
                ctx,
                &pass,
                &sc.x,
                &self.pos_embd,
                &sc.pos_x,
                &sc.pos_y,
                &self.layers[0].ln1,
                &sc.h_bf16,
                l0_need_f32.then_some(h_f32_buf),
                h,
                cfg.pos_size,
                m,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let q_f32 = sc.q_f32.view(0, &[m * h])?;
            let k_f32 = sc.k_f32.view(0, &[m * h])?;
            let v_f32 = sc.v_f32.view(0, &[m * h])?;
            let q_f16 = sc.q_f16.view(0, &[m * h])?;
            let k_f16 = sc.k_f16.view(0, &[m * h])?;
            let v_f16 = sc.v_f16.view(0, &[m * h])?;
            let heads_bf16 = sc.heads_bf16.view(0, &[m * h])?;
            let heads_f32 = if sc.heads_f32.is_some() {
                heads_f32_buf.view(0, &[m * h])?
            } else {
                sc.dummy_f32.clone()
            };
            let attn_out_v = sc.attn_out.view(0, &[m * h])?;
            let ffn_out_v = sc.ffn_out.view(0, &[m * h])?;
            let gate_v = if sc.gate_f32.is_some() {
                gate_f32_buf.view(0, &[m * cfg.ff])?
            } else {
                sc.dummy_f32.clone()
            };
            let up_v = if sc.up_f32.is_some() {
                up_f32_buf.view(0, &[m * cfg.ff])?
            } else {
                sc.dummy_f32.clone()
            };

            for (il, l) in self.layers.iter().enumerate() {
                let can_fuse_qkv_shape = mu
                    && cfg.head_dim == 64
                    && h.is_multiple_of(64)
                    && cfg.n_head * 64 == h
                    && !l.q_clamp.is_active()
                    && !l.k_clamp.is_active()
                    && !l.v_clamp.is_active()
                    && l.q.cols == h
                    && l.k.cols == h
                    && l.v.cols == h
                    && l.q.rows == h
                    && l.k.rows == h
                    && l.v.rows == h;
                let can_fuse_qkv_bf16 = can_fuse_qkv_shape
                    && l.q.ty == GgmlType::Bf16
                    && l.k.ty == GgmlType::Bf16
                    && l.v.ty == GgmlType::Bf16;
                let can_fuse_qkv_q8 = can_fuse_qkv_shape
                    && l.q.ty == GgmlType::Q8_0
                    && l.k.ty == GgmlType::Q8_0
                    && l.v.ty == GgmlType::Q8_0
                    && l.k.row_bytes == l.q.row_bytes
                    && l.v.row_bytes == l.q.row_bytes;
                if can_fuse_qkv_bf16 {
                    k_mm::vision_qkv_rope2d_bf16(
                        ctx,
                        &pass,
                        &sc.h_bf16,
                        &l.q,
                        &l.k,
                        &l.v,
                        &l.q_norm,
                        &l.k_norm,
                        &self.inv_freq_2d,
                        &sc.pos_x,
                        &sc.pos_y,
                        &q_f16,
                        &k_f16,
                        &v_f16,
                        cfg.n_head,
                        m,
                        cfg.rms_eps,
                    )?;
                    pass.memory_barrier()?;
                } else if can_fuse_qkv_q8 {
                    k_mm::vision_qkv_rope2d_q8_0(
                        ctx,
                        &pass,
                        &sc.h_bf16,
                        &l.q,
                        &l.k,
                        &l.v,
                        &l.q_norm,
                        &l.k_norm,
                        &self.inv_freq_2d,
                        &sc.pos_x,
                        &sc.pos_y,
                        &q_f16,
                        &k_f16,
                        &v_f16,
                        cfg.n_head,
                        m,
                        cfg.rms_eps,
                    )?;
                    pass.memory_barrier()?;
                } else {
                    // Keep Q/K/V activations in BF16 (no per-32 INT8 activation
                    // quantization) before Vision's unscaled (scale=1.0)
                    // per-head RMSNorm'd attention.
                    if !l.q_clamp.inp_active()
                        && !l.k_clamp.inp_active()
                        && !l.v_clamp.inp_active()
                    {
                        k::proj_sets(
                            ctx,
                            &pass,
                            h_f32_buf,
                            &sc.h_bf16,
                            &[(&l.q, &q_f32), (&l.k, &k_f32), (&l.v, &v_f32)],
                            m,
                        )?;
                    } else if l.q_clamp.same_inp(&l.k_clamp)
                        && l.q_clamp.same_inp(&l.v_clamp)
                    {
                        k_mm::clamp_f32_bf16(
                            ctx,
                            &pass,
                            h_f32_buf,
                            Some(h_f32_buf),
                            Some(&sc.h_bf16),
                            m * h,
                            l.q_clamp.inp_min,
                            l.q_clamp.inp_max,
                        )?;
                        pass.memory_barrier()?;
                        k::proj_sets(
                            ctx,
                            &pass,
                            h_f32_buf,
                            &sc.h_bf16,
                            &[(&l.q, &q_f32), (&l.k, &k_f32), (&l.v, &v_f32)],
                            m,
                        )?;
                    } else {
                        for (w, c, dst) in [
                            (&l.q, l.q_clamp, &q_f32),
                            (&l.k, l.k_clamp, &k_f32),
                            (&l.v, l.v_clamp, &v_f32),
                        ] {
                            if c.inp_active() {
                                k_mm::clamp_f32_bf16(
                                    ctx,
                                    &pass,
                                    h_f32_buf,
                                    Some(&sc.attn_out),
                                    Some(&sc.heads_bf16),
                                    m * h,
                                    c.inp_min,
                                    c.inp_max,
                                )?;
                                pass.memory_barrier()?;
                                k::proj_sets(
                                    ctx,
                                    &pass,
                                    &sc.attn_out,
                                    &sc.heads_bf16,
                                    &[(w, dst)],
                                    m,
                                )?;
                                pass.memory_barrier()?;
                            } else {
                                k::proj_sets(
                                    ctx,
                                    &pass,
                                    h_f32_buf,
                                    &sc.h_bf16,
                                    &[(w, dst)],
                                    m,
                                )?;
                            }
                        }
                    }
                    pass.memory_barrier()?;
                    if l.q_clamp.out_active()
                        || l.k_clamp.out_active()
                        || l.v_clamp.out_active()
                    {
                        for (dst, c) in [
                            (&q_f32, l.q_clamp),
                            (&k_f32, l.k_clamp),
                            (&v_f32, l.v_clamp),
                        ] {
                            if c.out_active() {
                                k_mm::clamp_f32_bf16(
                                    ctx,
                                    &pass,
                                    dst,
                                    Some(dst),
                                    None,
                                    m * h,
                                    c.out_min,
                                    c.out_max,
                                )?;
                            }
                        }
                        pass.memory_barrier()?;
                    }

                    k_mm::vision_qkv_rope2d(
                        ctx,
                        &pass,
                        &q_f32,
                        &k_f32,
                        &v_f32,
                        &l.q_norm,
                        &l.k_norm,
                        &self.inv_freq_2d,
                        &sc.pos_x,
                        &sc.pos_y,
                        &q_f16,
                        &k_f16,
                        &v_f16,
                        cfg.n_head,
                        cfg.head_dim,
                        m,
                        cfg.rms_eps,
                    )?;
                    pass.memory_barrier()?;
                }

                let ao_f32 =
                    k::needs_f32(&l.attn_out, m, mu) || l.attn_out_clamp.inp_active();
                pass = k::attention_jobs(
                    ctx,
                    pass,
                    &q_f16,
                    &k_f16,
                    &v_f16,
                    &sc.seq_bounds,
                    &heads_bf16,
                    ao_f32.then_some(&heads_f32),
                    cfg.n_head,
                    cfg.n_head,
                    cfg.head_dim,
                    0,
                    m,
                )?;
                pass.memory_barrier()?;
                if l.attn_out_clamp.inp_active() {
                    k_mm::clamp_f32_bf16(
                        ctx,
                        &pass,
                        &heads_f32,
                        Some(&heads_f32),
                        Some(&heads_bf16),
                        m * h,
                        l.attn_out_clamp.inp_min,
                        l.attn_out_clamp.inp_max,
                    )?;
                    pass.memory_barrier()?;
                }

                k::proj_sets_i8(
                    ctx,
                    &pass,
                    &heads_f32,
                    &heads_bf16,
                    &[(&l.attn_out, &attn_out_v)],
                    m,
                    i8_sc,
                )?;
                pass.memory_barrier()?;
                if l.attn_out_clamp.out_active() {
                    k_mm::clamp_f32_bf16(
                        ctx,
                        &pass,
                        &attn_out_v,
                        Some(&attn_out_v),
                        None,
                        m * h,
                        l.attn_out_clamp.out_min,
                        l.attn_out_clamp.out_max,
                    )?;
                    pass.memory_barrier()?;
                }

                let ffn_in_f32 = k::needs_f32(&l.ffn_gate, m, mu)
                    || k::needs_f32(&l.ffn_up, m, mu)
                    || l.ffn_gate_clamp.inp_active()
                    || l.ffn_up_clamp.inp_active();
                k::post_attn(
                    ctx,
                    &pass,
                    &sc.attn_out,
                    &l.attn_post_norm,
                    &sc.x,
                    &l.ln2,
                    &sc.h_bf16,
                    ffn_in_f32.then_some(h_f32_buf),
                    h,
                    m,
                    cfg.rms_eps,
                )?;
                pass.memory_barrier()?;

                let down_f32 =
                    k::needs_f32(&l.ffn_down, m, mu) || l.ffn_down_clamp.inp_active();
                if !l.ffn_gate_clamp.is_active() && !l.ffn_up_clamp.is_active() {
                    k::geglu_proj_i8(
                        ctx,
                        &pass,
                        &l.ffn_gate,
                        &l.ffn_up,
                        h_f32_buf,
                        &sc.h_bf16,
                        &sc.mid_bf16,
                        down_f32.then_some(mid_f32_buf),
                        gate_f32_buf,
                        up_f32_buf,
                        m,
                        i8_sc,
                    )?;
                } else {
                    if l.ffn_gate_clamp.same_inp(&l.ffn_up_clamp) {
                        if l.ffn_gate_clamp.inp_active() {
                            k_mm::clamp_f32_bf16(
                                ctx,
                                &pass,
                                h_f32_buf,
                                Some(h_f32_buf),
                                Some(&sc.h_bf16),
                                m * h,
                                l.ffn_gate_clamp.inp_min,
                                l.ffn_gate_clamp.inp_max,
                            )?;
                            pass.memory_barrier()?;
                        }
                        k::proj_sets_i8(
                            ctx,
                            &pass,
                            h_f32_buf,
                            &sc.h_bf16,
                            &[(&l.ffn_gate, &gate_v), (&l.ffn_up, &up_v)],
                            m,
                            i8_sc,
                        )?;
                    } else {
                        for (w, c, dst) in [
                            (&l.ffn_gate, l.ffn_gate_clamp, &gate_v),
                            (&l.ffn_up, l.ffn_up_clamp, &up_v),
                        ] {
                            if c.inp_active() {
                                k_mm::clamp_f32_bf16(
                                    ctx,
                                    &pass,
                                    h_f32_buf,
                                    Some(&sc.attn_out),
                                    Some(&sc.heads_bf16),
                                    m * h,
                                    c.inp_min,
                                    c.inp_max,
                                )?;
                                pass.memory_barrier()?;
                                k::proj_sets_i8(
                                    ctx,
                                    &pass,
                                    &sc.attn_out,
                                    &sc.heads_bf16,
                                    &[(w, dst)],
                                    m,
                                    i8_sc,
                                )?;
                                pass.memory_barrier()?;
                            } else {
                                k::proj_sets_i8(
                                    ctx,
                                    &pass,
                                    h_f32_buf,
                                    &sc.h_bf16,
                                    &[(w, dst)],
                                    m,
                                    i8_sc,
                                )?;
                                if i8_sc.is_some() {
                                    pass.memory_barrier()?;
                                }
                            }
                        }
                    }
                    pass.memory_barrier()?;
                    if l.ffn_gate_clamp.out_active() || l.ffn_up_clamp.out_active() {
                        if l.ffn_gate_clamp.out_active() {
                            k_mm::clamp_f32_bf16(
                                ctx,
                                &pass,
                                &gate_v,
                                Some(&gate_v),
                                None,
                                m * cfg.ff,
                                l.ffn_gate_clamp.out_min,
                                l.ffn_gate_clamp.out_max,
                            )?;
                        }
                        if l.ffn_up_clamp.out_active() {
                            k_mm::clamp_f32_bf16(
                                ctx,
                                &pass,
                                &up_v,
                                Some(&up_v),
                                None,
                                m * cfg.ff,
                                l.ffn_up_clamp.out_min,
                                l.ffn_up_clamp.out_max,
                            )?;
                        }
                        pass.memory_barrier()?;
                    }
                    k::geglu_bf16(
                        ctx,
                        &pass,
                        gate_f32_buf,
                        up_f32_buf,
                        &sc.mid_bf16,
                        down_f32.then_some(mid_f32_buf),
                        cfg.ff,
                        m,
                    )?;
                }
                pass.memory_barrier()?;
                if l.ffn_down_clamp.inp_active() {
                    k_mm::clamp_f32_bf16(
                        ctx,
                        &pass,
                        mid_f32_buf,
                        Some(mid_f32_buf),
                        Some(&sc.mid_bf16),
                        m * cfg.ff,
                        l.ffn_down_clamp.inp_min,
                        l.ffn_down_clamp.inp_max,
                    )?;
                    pass.memory_barrier()?;
                }

                k::proj_sets_i8(
                    ctx,
                    &pass,
                    mid_f32_buf,
                    &sc.mid_bf16,
                    &[(&l.ffn_down, &ffn_out_v)],
                    m,
                    i8_sc,
                )?;
                pass.memory_barrier()?;
                if l.ffn_down_clamp.out_active() {
                    k_mm::clamp_f32_bf16(
                        ctx,
                        &pass,
                        &ffn_out_v,
                        Some(&ffn_out_v),
                        None,
                        m * h,
                        l.ffn_down_clamp.out_min,
                        l.ffn_down_clamp.out_max,
                    )?;
                    pass.memory_barrier()?;
                }

                if il + 1 < cfg.n_layer {
                    let nl = &self.layers[il + 1];
                    let next_f32 = k::needs_f32(&nl.q, m, mu)
                        || k::needs_f32(&nl.k, m, mu)
                        || k::needs_f32(&nl.v, m, mu)
                        || nl.q_clamp.inp_active()
                        || nl.k_clamp.inp_active()
                        || nl.v_clamp.inp_active();
                    k::post_attn(
                        ctx,
                        &pass,
                        &sc.ffn_out,
                        &l.ffn_post_norm,
                        &sc.x,
                        &nl.ln1,
                        &sc.h_bf16,
                        next_f32.then_some(h_f32_buf),
                        h,
                        m,
                        cfg.rms_eps,
                    )?;
                } else {
                    k::post_ffn(
                        ctx,
                        &pass,
                        &sc.ffn_out,
                        &l.ffn_post_norm,
                        &sc.x,
                        &sc.h_bf16,
                        h,
                        m,
                        cfg.rms_eps,
                    )?;
                }
                pass.memory_barrier()?;
                // A job per layer keeps each far inside the driver's time.
                if !mu {
                    pass.commit_wait()?;
                    pass = ctx.begin_concurrent()?;
                }
            }

            let mm_f32 = k::needs_f32(&self.mm_proj, chunk_soft, mu)
                || self.mm_proj_clamp.inp_active();
            k_mm::vision_pool_norm_std(
                ctx,
                &pass,
                &sc.x,
                &sc.pool_meta,
                &sc.pool_bf16,
                mm_f32.then_some(pool_f32_buf),
                self.std_bias.as_ref().zip(self.std_scale.as_ref()),
                h,
                cfg.merge_size,
                chunk_soft,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let pool_f32 = if mm_f32 {
                pool_f32_buf.view(0, &[chunk_soft * h])?
            } else {
                sc.dummy_f32.clone()
            };
            let pool_bf16 = sc.pool_bf16.view(0, &[chunk_soft * h])?;
            let out_view = sc.out_emb.view(0, &[chunk_soft * cfg.proj_dim])?;
            if self.mm_proj_clamp.inp_active() {
                k_mm::clamp_f32_bf16(
                    ctx,
                    &pass,
                    &pool_f32,
                    Some(&pool_f32),
                    Some(&pool_bf16),
                    chunk_soft * h,
                    self.mm_proj_clamp.inp_min,
                    self.mm_proj_clamp.inp_max,
                )?;
                pass.memory_barrier()?;
            }
            let mm_i8_sc = sc.i8_scratch.as_ref().filter(|_| {
                chunk_soft > 32 && inputs[idx..end].iter().any(|v| v.soft_tokens > 32)
            });
            k::proj_sets_i8(
                ctx,
                &pass,
                &pool_f32,
                &pool_bf16,
                &[(&self.mm_proj, &out_view)],
                chunk_soft,
                mm_i8_sc,
            )?;
            if self.mm_proj_clamp.out_active() {
                pass.memory_barrier()?;
                k_mm::clamp_f32_bf16(
                    ctx,
                    &pass,
                    &out_view,
                    Some(&out_view),
                    None,
                    chunk_soft * cfg.proj_dim,
                    self.mm_proj_clamp.out_min,
                    self.mm_proj_clamp.out_max,
                )?;
            }
            pass.commit_wait()?;

            out_all.extend_from_slice(&out_view.to_f32()?);
            idx = end;
        }

        Ok(out_all)
    }
}
