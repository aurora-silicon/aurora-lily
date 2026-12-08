//! Audio Conformer tower (`gemma4a`) GPU execution.

use anyhow::{Result, ensure};
use half::bf16;

use super::media::{AudioMelChunk, sscp_output_frames};
use super::mmproj::{AudioConfig, ClipClamp};
use super::vision::load_linear_as_bf16_or_qweight;
use crate::gguf::{GgmlType, Gguf};
use crate::glm53::model::Mapped;
use crate::kernels::embeddinggemma2 as k;
use crate::kernels::embeddinggemma2_mm as k_mm;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, ComputePass, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Default capacity (30s audio at 100 mel frames/sec + headroom).
pub const DEFAULT_AUDIO_MAX_FRAMES: usize = 3072;
/// Short-pass threshold on Conformer output frame count (non-MU GPUs).
pub const AUDIO_SHORT_PASS_MAX_POS: usize = 256;
/// Short-pass threshold on Conformer output frame count on GPUs with matrix units.
pub const AUDIO_SHORT_PASS_MAX_POS_MU: usize = 1024;
/// Maximum packed Conformer output frames per multi-chunk audio GPU batch.
pub const MAX_AUDIO_BATCH_POS: usize = 2048;

/// One Conformer layer's weights and activation clamp bounds.
pub struct AudioLayerW {
    pub ffn_norm: Tensor,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    pub ffn_post_norm: Tensor,
    pub c_ffn_up: ClipClamp,
    pub c_ffn_down: ClipClamp,

    pub attn_pre_norm: Tensor,
    pub attn_q: QWeight,
    pub attn_k: QWeight,
    pub attn_v: QWeight,
    pub attn_k_rel: QWeight,
    pub attn_out: QWeight,
    pub attn_post_norm: Tensor,
    pub per_dim_scale: Tensor,
    pub c_q: ClipClamp,
    pub c_k: ClipClamp,
    pub c_v: ClipClamp,
    pub c_attn_out: ClipClamp,

    pub conv_pre_norm: Tensor,
    pub conv_pw1: QWeight,
    pub conv_dw: Tensor,
    pub conv_post_dw_norm: Tensor,
    pub conv_pw2: QWeight,
    pub c_conv_pw1: ClipClamp,
    pub c_conv_pw2: ClipClamp,

    pub ffn_norm_1: Tensor,
    pub ffn_up_1: QWeight,
    pub ffn_down_1: QWeight,
    pub ffn_post_norm_1: Tensor,
    pub ln2: Tensor,
    pub c_ffn_up_1: ClipClamp,
    pub c_ffn_down_1: ClipClamp,
}

/// Loaded `gemma4a` Audio Conformer encoder on GPU.
pub struct AudioTower {
    pub cfg: AudioConfig,
    pub conv0_w: Tensor,
    pub conv0_norm_w: Tensor,
    pub conv1_w: Tensor,
    pub conv1_norm_w: Tensor,
    conv0_w_packed: Option<Tensor>,
    conv1_w_packed: Option<Tensor>,
    pub inp_proj: QWeight,
    pub pos_emb_f32: Tensor,
    pub pos_emb_bf16: Tensor,
    pub rpe_k: Vec<Tensor>,
    conv_dw_t: Vec<Tensor>,
    pub layers: Vec<AudioLayerW>,
    pub out_proj: QWeight,
    pub out_bias: Tensor,
    pub mm_proj: QWeight,
    extra_buffers: Vec<Buffer>,
}

/// Reusable GPU scratch workspace for Conformer audio encoding.
pub struct AudioScratch {
    pub max_frames: usize,
    pub max_pos: usize,
    max_t1: usize,
    mel_f32: Tensor,
    sscp_mid: Tensor,
    sscp_out_f32: Tensor,
    sscp_out_bf16: Tensor,
    chunk_starts: Tensor,
    x: Tensor,
    h_bf16: Tensor,
    h_f32: Tensor,
    ff_mid_f32: Tensor,
    mid_bf16: Tensor,
    mid_f32: Tensor,
    sub_f32: Tensor,
    q_f32: Tensor,
    k_f32: Tensor,
    v_f32: Tensor,
    heads_bf16: Tensor,
    heads_f32: Tensor,
    glu_in_f32: Tensor,
    glu_out_f32: Tensor,
    out_1536_f32: Tensor,
    out_1536_bf16: Tensor,
    out_1536_norm_f32: Tensor,
    emb_out_f32: Tensor,
    i8_scratch: Option<Tensor>,
}

impl AudioScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &AudioConfig,
        max_frames: usize,
    ) -> Result<Self> {
        let mf = max_frames.max(64).next_multiple_of(32);
        let t1 = (mf - 1) / 2 + 1;
        let mp = sscp_output_frames(mf).max(32);
        Self::with_dims(ctx, cfg, mf, t1, mp)
    }

    fn with_dims(
        ctx: &MetalContext,
        cfg: &AudioConfig,
        max_frames: usize,
        max_t1: usize,
        max_pos: usize,
    ) -> Result<Self> {
        let mf = max_frames.max(64).next_multiple_of(32);
        let t1 = max_t1.max((mf - 1) / 2 + 1);
        let f1 = (cfg.n_mel - 1) / 2 + 1;
        let mp = max_pos.max(sscp_output_frames(mf)).max(32);
        let h = cfg.hidden;

        Ok(Self {
            max_frames: mf,
            max_pos: mp,
            max_t1: t1,
            mel_f32: Tensor::uninit(ctx, &[mf * cfg.n_mel], DType::F32)?,
            sscp_mid: Tensor::uninit(ctx, &[t1 * f1 * cfg.conv0_ch], DType::F32)?,
            sscp_out_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            sscp_out_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            chunk_starts: Tensor::uninit(ctx, &[mp], DType::U32)?,
            x: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            h_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            h_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            ff_mid_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            mid_bf16: Tensor::uninit(ctx, &[mp, cfg.ff], DType::BF16)?,
            mid_f32: Tensor::uninit(ctx, &[mp, cfg.ff], DType::F32)?,
            sub_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            q_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            k_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            v_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            heads_bf16: Tensor::uninit(ctx, &[mp, h], DType::BF16)?,
            heads_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            glu_in_f32: Tensor::uninit(ctx, &[mp, 2 * h], DType::F32)?,
            glu_out_f32: Tensor::uninit(ctx, &[mp, h], DType::F32)?,
            out_1536_f32: Tensor::uninit(ctx, &[mp, cfg.out_proj_dim], DType::F32)?,
            out_1536_bf16: Tensor::uninit(ctx, &[mp, cfg.out_proj_dim], DType::BF16)?,
            out_1536_norm_f32: Tensor::uninit(
                ctx,
                &[mp, cfg.out_proj_dim],
                DType::F32,
            )?,
            emb_out_f32: Tensor::uninit(ctx, &[mp, cfg.proj_dim], DType::F32)?,
            i8_scratch: None,
        })
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        cfg: &AudioConfig,
        n_frames: usize,
    ) -> Result<()> {
        if n_frames > self.max_frames {
            *self = Self::new(ctx, cfg, n_frames)?;
        }
        Ok(())
    }

    fn ensure_batch_capacity(
        &mut self,
        ctx: &MetalContext,
        cfg: &AudioConfig,
        total_frames: usize,
        total_t1: usize,
        total_pos: usize,
    ) -> Result<()> {
        if total_frames > self.max_frames
            || total_t1 > self.max_t1
            || total_pos > self.max_pos
        {
            *self = Self::with_dims(
                ctx,
                cfg,
                total_frames.max(self.max_frames),
                total_t1.max(self.max_t1),
                total_pos.max(self.max_pos),
            )?;
        }
        Ok(())
    }

    fn ensure_i8_scratch(
        &mut self,
        ctx: &MetalContext,
        tower: &AudioTower,
        n_pos: usize,
    ) -> Result<()> {
        if !k::i8_enabled(ctx) || n_pos <= 32 {
            return Ok(());
        }
        let mut max_k = 0usize;
        let mut consider = |w: &QWeight| {
            if w.ty == GgmlType::Q8_0 && w.cols.is_multiple_of(32) {
                max_k = max_k.max(w.cols);
            }
        };
        consider(&tower.inp_proj);
        consider(&tower.out_proj);
        consider(&tower.mm_proj);
        for l in &tower.layers {
            consider(&l.ffn_up);
            consider(&l.ffn_down);
            consider(&l.attn_q);
            consider(&l.attn_k);
            consider(&l.attn_v);
            consider(&l.attn_out);
            consider(&l.conv_pw1);
            consider(&l.conv_pw2);
            consider(&l.ffn_up_1);
            consider(&l.ffn_down_1);
        }
        if max_k == 0 {
            return Ok(());
        }
        let Some(need) = k::i8_scratch_bytes(self.max_pos, max_k, false) else {
            return Ok(());
        };
        if self.i8_scratch.as_ref().is_none_or(|t| t.byte_len() < need) {
            self.i8_scratch =
                Some(Tensor::uninit(ctx, &[need.div_ceil(4)], DType::U32)?);
        }
        Ok(())
    }
}

fn build_rpe_tables(ctx: &MetalContext, cfg: &AudioConfig) -> Result<(Tensor, Tensor)> {
    let n_embd = cfg.hidden;
    let num_timescales = n_embd / 2;
    let log_inc = 10_000.0f32.ln() / num_timescales.saturating_sub(1).max(1) as f32;
    let rpe_len = cfg.max_past + 1;
    let mut f32_vals = vec![0.0f32; rpe_len * n_embd];
    for p in 0..rpe_len {
        let position = (cfg.max_past - p) as f32;
        for i in 0..num_timescales {
            let inv_ts = (-(i as f32) * log_inc).exp();
            let scaled = position * inv_ts;
            let (s, c) = scaled.sin_cos();
            f32_vals[p * n_embd + i] = s;
            f32_vals[p * n_embd + num_timescales + i] = c;
        }
    }
    let bf16_vals: Vec<bf16> = f32_vals.iter().map(|&v| bf16::from_f32(v)).collect();
    let t_f32 = Tensor::from_f32(ctx, &f32_vals, &[rpe_len, n_embd])?;
    let t_bf16 = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&bf16_vals),
        &[rpe_len, n_embd],
        DType::BF16,
    )?;
    Ok((t_f32, t_bf16))
}

fn precompute_layer_rpe_k(
    ctx: &MetalContext,
    cfg: &AudioConfig,
    pos_emb_f32: &Tensor,
    pos_emb_bf16: &Tensor,
    layers: &[AudioLayerW],
) -> Result<Vec<Tensor>> {
    let rpe_len = cfg.max_past + 1;
    let h = cfg.hidden;
    let mut out = Vec::with_capacity(layers.len());
    for _ in layers {
        out.push(Tensor::uninit(ctx, &[rpe_len, h], DType::F32)?);
    }
    if !layers.is_empty() {
        let pass = ctx.begin()?;
        for (l, dst) in layers.iter().zip(out.iter()) {
            k::proj_sets(
                ctx,
                &pass,
                pos_emb_f32,
                pos_emb_bf16,
                &[(&l.attn_k_rel, dst)],
                rpe_len,
            )?;
        }
        pass.commit_wait()?;
    }
    Ok(out)
}

fn repack_conv0(
    ctx: &MetalContext,
    conv0_w: &Tensor,
    c_out: usize,
) -> Result<Option<Tensor>> {
    if c_out == 0 || c_out > 128 {
        return Ok(None);
    }
    let src = conv0_w.to_f32()?;
    ensure!(src.len() >= 9 * c_out, "conv0_w too small for [9, {c_out}]");
    let mut dst = vec![0.0f32; 9 * c_out];
    for oc in 0..c_out {
        for k in 0..9 {
            dst[k * c_out + oc] = src[oc * 9 + k];
        }
    }
    Ok(Some(Tensor::from_f32(ctx, &dst, &[9, c_out])?))
}

fn repack_conv1(
    ctx: &MetalContext,
    conv1_w: &Tensor,
    c_in: usize,
    c_out: usize,
) -> Result<Option<Tensor>> {
    if !(c_out == 32 && c_in > 0 && c_in <= 128 && c_in.is_multiple_of(4)) {
        return Ok(None);
    }
    let src = conv1_w.to_f32()?;
    ensure!(
        src.len() >= 9 * c_in * c_out,
        "conv1_w too small for [9, {c_in}, {c_out}]"
    );
    let mut dst = vec![0.0f32; 9 * c_in * c_out];
    for oc in 0..c_out {
        for ic in 0..c_in {
            for k in 0..9 {
                dst[(k * c_in + ic) * c_out + oc] = src[(oc * c_in + ic) * 9 + k];
            }
        }
    }
    Ok(Some(Tensor::from_f32(ctx, &dst, &[9, c_in, c_out])?))
}

fn repack_conv_dw(
    ctx: &MetalContext,
    layers: &[AudioLayerW],
    h: usize,
) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(layers.len());
    for l in layers {
        let src = l.conv_dw.to_f32()?;
        ensure!(src.len() >= 5 * h, "conv_dw too small for [5, {h}]");
        let mut dst = vec![0.0f32; 5 * h];
        for c in 0..h {
            for j in 0..5 {
                dst[j * h + c] = src[c * 5 + j];
            }
        }
        out.push(Tensor::from_f32(ctx, &dst, &[5, h])?);
    }
    Ok(out)
}

impl AudioTower {
    pub(crate) fn load(
        ctx: &MetalContext,
        gguf: &Gguf,
        mapped: &Mapped,
        cfg: AudioConfig,
    ) -> Result<Self> {
        let h = cfg.hidden;
        let mut extra_buffers = Vec::new();
        let inp_proj = load_linear_as_bf16_or_qweight(
            ctx,
            gguf,
            mapped,
            "a.input_projection.weight",
            h,
            h,
            &mut extra_buffers,
        )?;
        let (pos_emb_f32, pos_emb_bf16) = build_rpe_tables(ctx, &cfg)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let f = |s: &str| mapped.f32(&format!("a.blk.{il}.{s}"));
            let q = |s: &str| mapped.q(&format!("a.blk.{il}.{s}"));
            let c = |s: &str| ClipClamp::from_gguf(gguf, &format!("a.blk.{il}.{s}"));
            layers.push(AudioLayerW {
                ffn_norm: f("ffn_norm.weight")?,
                ffn_up: q("ffn_up.weight")?,
                ffn_down: q("ffn_down.weight")?,
                ffn_post_norm: f("ffn_post_norm.weight")?,
                c_ffn_up: c("ffn_up.weight")?,
                c_ffn_down: c("ffn_down.weight")?,

                attn_pre_norm: f("attn_pre_norm.weight")?,
                attn_q: q("attn_q.weight")?,
                attn_k: q("attn_k.weight")?,
                attn_v: q("attn_v.weight")?,
                attn_k_rel: q("attn_k_rel.weight")?,
                attn_out: q("attn_out.weight")?,
                attn_post_norm: f("attn_post_norm.weight")?,
                per_dim_scale: f("per_dim_scale.weight")?,
                c_q: c("attn_q.weight")?,
                c_k: c("attn_k.weight")?,
                c_v: c("attn_v.weight")?,
                c_attn_out: c("attn_out.weight")?,

                // GGUF swaps conv_norm (pre-conv) and norm_conv (post-dw-conv).
                conv_pre_norm: f("conv_norm.weight")?,
                conv_pw1: q("conv_pw1.weight")?,
                conv_dw: f("conv_dw.weight")?,
                conv_post_dw_norm: f("norm_conv.weight")?,
                conv_pw2: q("conv_pw2.weight")?,
                c_conv_pw1: c("conv_pw1.weight")?,
                c_conv_pw2: c("conv_pw2.weight")?,

                ffn_norm_1: f("ffn_norm_1.weight")?,
                ffn_up_1: q("ffn_up_1.weight")?,
                ffn_down_1: q("ffn_down_1.weight")?,
                ffn_post_norm_1: f("ffn_post_norm_1.weight")?,
                ln2: f("ln2.weight")?,
                c_ffn_up_1: c("ffn_up_1.weight")?,
                c_ffn_down_1: c("ffn_down_1.weight")?,
            });
        }

        let conv0_w = mapped.f32("a.conv1d.0.weight")?;
        let conv1_w = mapped.f32("a.conv1d.1.weight")?;
        let conv0_w_packed = repack_conv0(ctx, &conv0_w, cfg.conv0_ch)?;
        let conv1_w_packed = repack_conv1(ctx, &conv1_w, cfg.conv0_ch, cfg.conv1_ch)?;
        let conv_dw_t = repack_conv_dw(ctx, &layers, h)?;
        if let Some(t) = &conv0_w_packed {
            extra_buffers.push(t.shared_buffer());
        }
        if let Some(t) = &conv1_w_packed {
            extra_buffers.push(t.shared_buffer());
        }
        for t in &conv_dw_t {
            extra_buffers.push(t.shared_buffer());
        }

        let rpe_k =
            precompute_layer_rpe_k(ctx, &cfg, &pos_emb_f32, &pos_emb_bf16, &layers)?;

        let tower = Self {
            conv0_w,
            conv0_norm_w: mapped.f32("a.conv1d.0.norm.weight")?,
            conv1_w,
            conv1_norm_w: mapped.f32("a.conv1d.1.norm.weight")?,
            conv0_w_packed,
            conv1_w_packed,
            inp_proj,
            pos_emb_f32,
            pos_emb_bf16,
            rpe_k,
            conv_dw_t,
            layers,
            out_proj: mapped.q("a.pre_encode.out.weight")?,
            out_bias: mapped.f32("a.pre_encode.out.bias")?,
            mm_proj: mapped.q("mm.a.input_projection.weight")?,
            cfg,
            extra_buffers,
        };
        tower.prewarm(ctx)?;
        Ok(tower)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        ctx: &MetalContext,
        cfg: AudioConfig,
        conv0_w: Tensor,
        conv0_norm_w: Tensor,
        conv1_w: Tensor,
        conv1_norm_w: Tensor,
        inp_proj: QWeight,
        layers: Vec<AudioLayerW>,
        out_proj: QWeight,
        out_bias: Tensor,
        mm_proj: QWeight,
    ) -> Result<Self> {
        let (pos_emb_f32, pos_emb_bf16) = build_rpe_tables(ctx, &cfg)?;
        let rpe_k =
            precompute_layer_rpe_k(ctx, &cfg, &pos_emb_f32, &pos_emb_bf16, &layers)?;
        let conv0_w_packed = repack_conv0(ctx, &conv0_w, cfg.conv0_ch)?;
        let conv1_w_packed = repack_conv1(ctx, &conv1_w, cfg.conv0_ch, cfg.conv1_ch)?;
        let conv_dw_t = repack_conv_dw(ctx, &layers, cfg.hidden)?;
        let mut extra_buffers = Vec::new();
        if let Some(t) = &conv0_w_packed {
            extra_buffers.push(t.shared_buffer());
        }
        if let Some(t) = &conv1_w_packed {
            extra_buffers.push(t.shared_buffer());
        }
        for t in &conv_dw_t {
            extra_buffers.push(t.shared_buffer());
        }
        Ok(Self {
            cfg,
            conv0_w,
            conv0_norm_w,
            conv1_w,
            conv1_norm_w,
            conv0_w_packed,
            conv1_w_packed,
            inp_proj,
            pos_emb_f32,
            pos_emb_bf16,
            rpe_k,
            conv_dw_t,
            layers,
            out_proj,
            out_bias,
            mm_proj,
            extra_buffers,
        })
    }

    pub fn prewarm(&self, ctx: &MetalContext) -> Result<()> {
        for name in [
            "eg2_a_sscp_conv2d",
            "eg2_a_sscp_conv2d_g32",
            "eg2_a_sscp_conv2d_packed_c1",
            "eg2_a_sscp_conv2d_packed_g32",
            "eg2_a_rmsnorm_clamp",
            "eg2_a_clamp_silu_clamp",
            "eg2_a_post_res",
            "eg2_a_post_res_norm_clamp",
            "eg2_a_clamp_glu",
            "eg2_a_conv_dw5_norm_silu",
            "eg2_a_conv_dw5_t_norm_silu",
            "eg2_a_attn_rpe_128",
            "eg2_a_bias_rmsnorm",
        ] {
            let _ = ctx.pipeline(name, k_mm::SOURCE, MslVersion::V3_1)?;
        }
        if ctx.matrix_units() {
            let has_bf16 = self.layers.iter().any(|l| l.ffn_up.ty == GgmlType::Bf16)
                || self.inp_proj.ty == GgmlType::Bf16
                || self.out_proj.ty == GgmlType::Bf16
                || self.mm_proj.ty == GgmlType::Bf16;
            let has_q8 = self.inp_proj.ty == GgmlType::Q8_0
                || self.out_proj.ty == GgmlType::Q8_0
                || self.mm_proj.ty == GgmlType::Q8_0
                || self.layers.iter().any(|l| {
                    l.ffn_up.ty == GgmlType::Q8_0
                        || l.ffn_down.ty == GgmlType::Q8_0
                        || l.attn_q.ty == GgmlType::Q8_0
                        || l.attn_k.ty == GgmlType::Q8_0
                        || l.attn_v.ty == GgmlType::Q8_0
                        || l.attn_out.ty == GgmlType::Q8_0
                        || l.conv_pw1.ty == GgmlType::Q8_0
                        || l.conv_pw2.ty == GgmlType::Q8_0
                        || l.ffn_up_1.ty == GgmlType::Q8_0
                        || l.ffn_down_1.ty == GgmlType::Q8_0
                });
            if has_bf16 {
                for name in [
                    "eg2_cmat_bf16_n16_sk4",
                    "eg2_gemm_bf16_sets_m16",
                    "eg2_gemm_bf16_sets_m64",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
                for name in [
                    "eg2_a_ffn_up_silu_bf16_m16",
                    "eg2_a_ffn_up_silu_bf16_m64",
                    "eg2_a_conv_pw1_glu_bf16_m16",
                    "eg2_a_conv_pw1_glu_bf16_m64",
                ] {
                    let _ = ctx.pipeline(name, k_mm::SOURCE, MslVersion::V3_1)?;
                }
            }
            if has_q8 {
                for name in [
                    "eg2_cmat_q8_0_n16_sk4",
                    "eg2_cmat_q8_0_n16_sk8",
                    "eg2_gemm_q8_0_sets_m16",
                    "eg2_gemm_q8_0_sets_m32",
                    "eg2_gemm_q8_0_sets_m128",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
                if k::i8_enabled(ctx) {
                    for name in ["eg2_quant_bf16_to_i8_g32_b", "eg2_i8_q8_0_sets_m64"] {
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
        max_frames: usize,
    ) -> Result<AudioScratch> {
        AudioScratch::new(ctx, &self.cfg, max_frames)
    }

    /// Runs an FFN body (`up -> clamp_silu_clamp -> down`) assuming `h_bf16`/`h_f32`
    /// already holds the pre-normed & clamped FFN input. Leaves output in `sub_v`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_ffn_body(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sc: &AudioScratch,
        up: &QWeight,
        down: &QWeight,
        c_up: &ClipClamp,
        c_down: &ClipClamp,
        n_pos: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let ff = self.cfg.ff;
        let mu = ctx.matrix_units();
        let h_bf16 = sc.h_bf16.view(0, &[n_pos * h])?;
        let h_f32 = sc.h_f32.view(0, &[n_pos * h])?;
        let ff_mid = sc.ff_mid_f32.view(0, &[n_pos * ff])?;
        let mid_bf16 = sc.mid_bf16.view(0, &[n_pos * ff])?;
        let mid_f32 = sc.mid_f32.view(0, &[n_pos * ff])?;
        let sub_v = sc.sub_f32.view(0, &[n_pos * h])?;
        let i8_sc = sc.i8_scratch.as_ref().filter(|_| n_pos > 32);

        if k_mm::audio_ffn_up_silu_bf16_takes(ctx, up, down, n_pos) {
            k_mm::audio_ffn_up_silu_bf16(
                ctx,
                pass,
                &h_bf16,
                up,
                &mid_bf16,
                n_pos,
                c_up.out_min,
                c_up.out_max,
                c_down.inp_min,
                c_down.inp_max,
            )?;
            pass.memory_barrier()?;
        } else {
            k::proj_sets_i8(
                ctx,
                pass,
                &h_f32,
                &h_bf16,
                &[(up, &ff_mid)],
                n_pos,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            k_mm::audio_clamp_silu_clamp(
                ctx,
                pass,
                &ff_mid,
                &mid_bf16,
                k::needs_f32(down, n_pos, mu).then_some(&mid_f32),
                ff,
                n_pos,
                c_up.out_min,
                c_up.out_max,
                c_down.inp_min,
                c_down.inp_max,
            )?;
            pass.memory_barrier()?;
        }

        k::proj_sets_i8(
            ctx,
            pass,
            &mid_f32,
            &mid_bf16,
            &[(down, &sub_v)],
            n_pos,
            i8_sc,
        )?;
        pass.memory_barrier()
    }

    /// Encodes a batch of <=30s log-mel chunks, packing multiple chunks into a
    /// single Conformer pass (isolated via per-frame `chunk_starts`) when supported.
    /// Returns one `[n_out_tokens * proj_dim]` F32 vector per input chunk.
    pub fn encode_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut AudioScratch,
        chunks: &[&AudioMelChunk],
    ) -> Result<Vec<Vec<f32>>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let mu = ctx.matrix_units();
        let can_pack = mu;
        let f1 = (cfg.n_mel - 1) / 2 + 1;
        let mut results = Vec::with_capacity(chunks.len());

        let mut idx = 0usize;
        while idx < chunks.len() {
            let mut end = idx;
            let mut total_frames = 0usize;
            let mut total_t1 = 0usize;
            let mut total_pos = 0usize;
            while end < chunks.len() {
                let c = chunks[end];
                ensure!(c.n_frames > 0 && c.n_mel == cfg.n_mel);
                ensure!(c.data.len() == c.n_frames * cfg.n_mel);
                let n_pos = sscp_output_frames(c.n_frames);
                let out_tokens = c.n_out_tokens.min(n_pos);
                ensure!(out_tokens > 0);
                if end > idx && (!can_pack || total_pos + n_pos > MAX_AUDIO_BATCH_POS) {
                    break;
                }
                total_frames += c.n_frames;
                total_t1 += (c.n_frames - 1) / 2 + 1;
                total_pos += n_pos;
                end += 1;
                if !can_pack || total_pos >= MAX_AUDIO_BATCH_POS {
                    break;
                }
            }

            let batch = &chunks[idx..end];
            let multi = batch.len() > 1;
            sc.ensure_batch_capacity(ctx, cfg, total_frames, total_t1, total_pos)?;
            sc.ensure_i8_scratch(ctx, self, total_pos)?;

            struct ChunkSpan {
                mel_off: usize,
                t_in: usize,
                t1_off: usize,
                t1: usize,
                pos_off: usize,
                n_pos: usize,
                out_tokens: usize,
            }

            let mut spans = Vec::with_capacity(batch.len());
            let mut mel_off = 0usize;
            let mut t1_off = 0usize;
            let mut pos_off = 0usize;
            let mut chunk_starts_host =
                if multi { Vec::with_capacity(total_pos) } else { Vec::new() };

            for &c in batch {
                let t1 = (c.n_frames - 1) / 2 + 1;
                let n_pos = sscp_output_frames(c.n_frames);
                let out_tokens = c.n_out_tokens.min(n_pos);
                sc.mel_f32
                    .view(mel_off * cfg.n_mel, &[c.data.len()])?
                    .write_bytes(bytemuck::cast_slice(&c.data))?;
                if multi {
                    let s0 = u32::try_from(pos_off)?;
                    chunk_starts_host.resize(pos_off + n_pos, s0);
                }
                spans.push(ChunkSpan {
                    mel_off,
                    t_in: c.n_frames,
                    t1_off,
                    t1,
                    pos_off,
                    n_pos,
                    out_tokens,
                });
                mel_off += c.n_frames;
                t1_off += t1;
                pos_off += n_pos;
            }
            if multi {
                sc.chunk_starts
                    .view(0, &[total_pos])?
                    .write_bytes(bytemuck::cast_slice(&chunk_starts_host))?;
            }
            let chunk_starts_v =
                if multi { Some(sc.chunk_starts.view(0, &[total_pos])?) } else { None };
            let chunk_starts_opt = chunk_starts_v.as_ref();

            let pass = ctx.begin_concurrent()?;
            let short_limit =
                if mu { AUDIO_SHORT_PASS_MAX_POS_MU } else { AUDIO_SHORT_PASS_MAX_POS };
            if total_pos <= short_limit {
                pass.set_short();
            }

            // 1. SSCP stem: per-chunk Conv0 (parallel across batch), single barrier,
            //    per-chunk Conv1 (parallel across batch), single barrier, then inp_proj.
            for sp in &spans {
                let mel_v =
                    sc.mel_f32.view(sp.mel_off * cfg.n_mel, &[sp.t_in * cfg.n_mel])?;
                let mid_v = sc.sscp_mid.view(
                    sp.t1_off * f1 * cfg.conv0_ch,
                    &[sp.t1 * f1 * cfg.conv0_ch],
                )?;
                if let Some(cw0) = &self.conv0_w_packed {
                    k_mm::audio_sscp_conv2d_packed_c1(
                        ctx,
                        &pass,
                        &mel_v,
                        cw0,
                        &self.conv0_norm_w,
                        &mid_v,
                        None,
                        sp.t_in,
                        cfg.n_mel,
                        cfg.conv0_ch,
                        cfg.rms_eps,
                    )?;
                } else {
                    k_mm::audio_sscp_conv2d(
                        ctx,
                        &pass,
                        &mel_v,
                        &self.conv0_w,
                        &self.conv0_norm_w,
                        &mid_v,
                        None,
                        sp.t_in,
                        cfg.n_mel,
                        1,
                        cfg.conv0_ch,
                        cfg.rms_eps,
                    )?;
                }
            }
            pass.memory_barrier()?;

            let inp_need_f32 = k::needs_f32(&self.inp_proj, total_pos, mu);
            for sp in &spans {
                let mid_v = sc.sscp_mid.view(
                    sp.t1_off * f1 * cfg.conv0_ch,
                    &[sp.t1 * f1 * cfg.conv0_ch],
                )?;
                let out_f32_s =
                    sc.sscp_out_f32.view(sp.pos_off * h, &[sp.n_pos * h])?;
                let out_bf16_s =
                    sc.sscp_out_bf16.view(sp.pos_off * h, &[sp.n_pos * h])?;
                if let Some(cw1) = &self.conv1_w_packed {
                    k_mm::audio_sscp_conv2d_packed_g32(
                        ctx,
                        &pass,
                        &mid_v,
                        cw1,
                        &self.conv1_norm_w,
                        inp_need_f32.then_some(&out_f32_s),
                        Some(&out_bf16_s),
                        sp.t1,
                        f1,
                        cfg.conv0_ch,
                        cfg.rms_eps,
                    )?;
                } else {
                    k_mm::audio_sscp_conv2d(
                        ctx,
                        &pass,
                        &mid_v,
                        &self.conv1_w,
                        &self.conv1_norm_w,
                        &out_f32_s,
                        Some(&out_bf16_s),
                        sp.t1,
                        f1,
                        cfg.conv0_ch,
                        cfg.conv1_ch,
                        cfg.rms_eps,
                    )?;
                }
            }
            pass.memory_barrier()?;

            let sscp_out_f32 = sc.sscp_out_f32.view(0, &[total_pos * h])?;
            let sscp_out_bf16 = sc.sscp_out_bf16.view(0, &[total_pos * h])?;
            let x_v = sc.x.view(0, &[total_pos * h])?;
            let i8_sc = sc.i8_scratch.as_ref().filter(|_| total_pos > 32);
            k::proj_sets_i8(
                ctx,
                &pass,
                &sscp_out_f32,
                &sscp_out_bf16,
                &[(&self.inp_proj, &x_v)],
                total_pos,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            let q_scale = (1.0f32 / (cfg.head_dim as f32).sqrt()) / 2.0f32.ln();
            let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();

            let h_bf16 = sc.h_bf16.view(0, &[total_pos * h])?;
            let h_f32 = sc.h_f32.view(0, &[total_pos * h])?;
            let sub_v = sc.sub_f32.view(0, &[total_pos * h])?;
            let q_v = sc.q_f32.view(0, &[total_pos * h])?;
            let k_v = sc.k_f32.view(0, &[total_pos * h])?;
            let v_v = sc.v_f32.view(0, &[total_pos * h])?;
            let heads_bf16 = sc.heads_bf16.view(0, &[total_pos * h])?;
            let heads_f32 = sc.heads_f32.view(0, &[total_pos * h])?;
            let glu_in = sc.glu_in_f32.view(0, &[total_pos * 2 * h])?;
            let glu_out = sc.glu_out_f32.view(0, &[total_pos * h])?;

            // Prime layer 0's FFN1 input norm + clamp.
            if let Some(l0) = self.layers.first() {
                k_mm::audio_rmsnorm_clamp(
                    ctx,
                    &pass,
                    &x_v,
                    Some(&l0.ffn_norm),
                    &h_bf16,
                    k::needs_f32(&l0.ffn_up, total_pos, mu).then_some(&h_f32),
                    h,
                    total_pos,
                    cfg.rms_eps,
                    l0.c_ffn_up.inp_min,
                    l0.c_ffn_up.inp_max,
                )?;
                pass.memory_barrier()?;
            } else {
                k_mm::clamp_f32_bf16(
                    ctx,
                    &pass,
                    &x_v,
                    None,
                    Some(&h_bf16),
                    total_pos * h,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                )?;
                pass.memory_barrier()?;
            }

            // 2. Conformer layers (all 4 sublayer post_res + next_norm_clamp transitions fused).
            for (il, l) in self.layers.iter().enumerate() {
                // FFN 1 body (half-step).
                self.dispatch_ffn_body(
                    ctx,
                    &pass,
                    sc,
                    &l.ffn_up,
                    &l.ffn_down,
                    &l.c_ffn_up,
                    &l.c_ffn_down,
                    total_pos,
                )?;

                // FFN 1 post-res -> Self-attention pre-norm + clamp + Q/K/V projections.
                if l.c_q.same_inp(&l.c_k) && l.c_q.same_inp(&l.c_v) {
                    let qkv_f32 = k::needs_f32(&l.attn_q, total_pos, mu)
                        || k::needs_f32(&l.attn_k, total_pos, mu)
                        || k::needs_f32(&l.attn_v, total_pos, mu);
                    k_mm::audio_post_res_norm_clamp(
                        ctx,
                        &pass,
                        &sub_v,
                        Some(&l.ffn_post_norm),
                        None,
                        &x_v,
                        &l.attn_pre_norm,
                        &h_bf16,
                        qkv_f32.then_some(&h_f32),
                        h,
                        total_pos,
                        cfg.rms_eps,
                        l.c_ffn_down.out_min,
                        l.c_ffn_down.out_max,
                        0.5,
                        l.c_q.inp_min,
                        l.c_q.inp_max,
                    )?;
                    pass.memory_barrier()?;
                    k::proj_sets_i8(
                        ctx,
                        &pass,
                        &h_f32,
                        &h_bf16,
                        &[(&l.attn_q, &q_v), (&l.attn_k, &k_v), (&l.attn_v, &v_v)],
                        total_pos,
                        i8_sc,
                    )?;
                } else {
                    k_mm::audio_post_res(
                        ctx,
                        &pass,
                        &sub_v,
                        Some(&l.ffn_post_norm),
                        None,
                        &x_v,
                        None,
                        h,
                        total_pos,
                        cfg.rms_eps,
                        l.c_ffn_down.out_min,
                        l.c_ffn_down.out_max,
                        0.5,
                    )?;
                    pass.memory_barrier()?;
                    for (w, dst, cl) in [
                        (&l.attn_q, &q_v, &l.c_q),
                        (&l.attn_k, &k_v, &l.c_k),
                        (&l.attn_v, &v_v, &l.c_v),
                    ] {
                        k_mm::audio_rmsnorm_clamp(
                            ctx,
                            &pass,
                            &x_v,
                            Some(&l.attn_pre_norm),
                            &h_bf16,
                            k::needs_f32(w, total_pos, mu).then_some(&h_f32),
                            h,
                            total_pos,
                            cfg.rms_eps,
                            cl.inp_min,
                            cl.inp_max,
                        )?;
                        pass.memory_barrier()?;
                        k::proj_sets_i8(
                            ctx,
                            &pass,
                            &h_f32,
                            &h_bf16,
                            &[(w, dst)],
                            total_pos,
                            i8_sc,
                        )?;
                        pass.memory_barrier()?;
                    }
                }
                pass.memory_barrier()?;

                // Local causal RPE self-attention (tiled SMEM window).
                let ao_f32 = k::needs_f32(&l.attn_out, total_pos, mu);
                k_mm::audio_attn_rpe_128_batched(
                    ctx,
                    &pass,
                    &q_v,
                    &k_v,
                    &v_v,
                    &self.rpe_k[il],
                    &l.per_dim_scale,
                    &heads_bf16,
                    ao_f32.then_some(&heads_f32),
                    chunk_starts_opt,
                    cfg.n_head,
                    total_pos,
                    cfg.max_past,
                    q_scale,
                    k_scale,
                    cfg.softcap,
                    (l.c_q.out_min, l.c_q.out_max),
                    (l.c_k.out_min, l.c_k.out_max),
                    (l.c_v.out_min, l.c_v.out_max),
                    (l.c_attn_out.inp_min, l.c_attn_out.inp_max),
                )?;
                pass.memory_barrier()?;

                k::proj_sets_i8(
                    ctx,
                    &pass,
                    &heads_f32,
                    &heads_bf16,
                    &[(&l.attn_out, &sub_v)],
                    total_pos,
                    i8_sc,
                )?;
                pass.memory_barrier()?;

                // Fused Attn post-res -> Conv pre-norm + clamp.
                k_mm::audio_post_res_norm_clamp(
                    ctx,
                    &pass,
                    &sub_v,
                    Some(&l.attn_post_norm),
                    None,
                    &x_v,
                    &l.conv_pre_norm,
                    &h_bf16,
                    k::needs_f32(&l.conv_pw1, total_pos, mu).then_some(&h_f32),
                    h,
                    total_pos,
                    cfg.rms_eps,
                    l.c_attn_out.out_min,
                    l.c_attn_out.out_max,
                    1.0,
                    l.c_conv_pw1.inp_min,
                    l.c_conv_pw1.inp_max,
                )?;
                pass.memory_barrier()?;

                // Convolution module.
                if k_mm::audio_conv_pw1_glu_bf16_takes(ctx, &l.conv_pw1) {
                    k_mm::audio_conv_pw1_glu_bf16(
                        ctx,
                        &pass,
                        &h_bf16,
                        &l.conv_pw1,
                        &glu_out,
                        total_pos,
                        l.c_conv_pw1.out_min,
                        l.c_conv_pw1.out_max,
                    )?;
                    pass.memory_barrier()?;
                } else {
                    k::proj_sets_i8(
                        ctx,
                        &pass,
                        &h_f32,
                        &h_bf16,
                        &[(&l.conv_pw1, &glu_in)],
                        total_pos,
                        i8_sc,
                    )?;
                    pass.memory_barrier()?;
                    k_mm::audio_clamp_glu(
                        ctx,
                        &pass,
                        &glu_in,
                        &glu_out,
                        h,
                        total_pos,
                        l.c_conv_pw1.out_min,
                        l.c_conv_pw1.out_max,
                    )?;
                    pass.memory_barrier()?;
                }
                k_mm::audio_conv_dw5_t_norm_silu(
                    ctx,
                    &pass,
                    &glu_out,
                    &self.conv_dw_t[il],
                    &l.conv_post_dw_norm,
                    &h_bf16,
                    k::needs_f32(&l.conv_pw2, total_pos, mu).then_some(&h_f32),
                    chunk_starts_opt,
                    h,
                    total_pos,
                    cfg.rms_eps,
                    l.c_conv_pw2.inp_min,
                    l.c_conv_pw2.inp_max,
                )?;
                pass.memory_barrier()?;
                k::proj_sets_i8(
                    ctx,
                    &pass,
                    &h_f32,
                    &h_bf16,
                    &[(&l.conv_pw2, &sub_v)],
                    total_pos,
                    i8_sc,
                )?;
                pass.memory_barrier()?;

                // Fused Conv post-res -> FFN 2 pre-norm + clamp.
                k_mm::audio_post_res_norm_clamp(
                    ctx,
                    &pass,
                    &sub_v,
                    None,
                    None,
                    &x_v,
                    &l.ffn_norm_1,
                    &h_bf16,
                    k::needs_f32(&l.ffn_up_1, total_pos, mu).then_some(&h_f32),
                    h,
                    total_pos,
                    cfg.rms_eps,
                    l.c_conv_pw2.out_min,
                    l.c_conv_pw2.out_max,
                    1.0,
                    l.c_ffn_up_1.inp_min,
                    l.c_ffn_up_1.inp_max,
                )?;
                pass.memory_barrier()?;

                // FFN 2 body (half-step).
                self.dispatch_ffn_body(
                    ctx,
                    &pass,
                    sc,
                    &l.ffn_up_1,
                    &l.ffn_down_1,
                    &l.c_ffn_up_1,
                    &l.c_ffn_down_1,
                    total_pos,
                )?;

                // FFN 2 post-res + ln2 -> fused next layer FFN 1 pre-norm + clamp (or final out_proj BF16).
                if il + 1 < cfg.n_layer {
                    let nl = &self.layers[il + 1];
                    k_mm::audio_post_res_norm_clamp(
                        ctx,
                        &pass,
                        &sub_v,
                        Some(&l.ffn_post_norm_1),
                        Some(&l.ln2),
                        &x_v,
                        &nl.ffn_norm,
                        &h_bf16,
                        k::needs_f32(&nl.ffn_up, total_pos, mu).then_some(&h_f32),
                        h,
                        total_pos,
                        cfg.rms_eps,
                        l.c_ffn_down_1.out_min,
                        l.c_ffn_down_1.out_max,
                        0.5,
                        nl.c_ffn_up.inp_min,
                        nl.c_ffn_up.inp_max,
                    )?;
                } else {
                    k_mm::audio_post_res(
                        ctx,
                        &pass,
                        &sub_v,
                        Some(&l.ffn_post_norm_1),
                        Some(&l.ln2),
                        &x_v,
                        Some(&h_bf16),
                        h,
                        total_pos,
                        cfg.rms_eps,
                        l.c_ffn_down_1.out_min,
                        l.c_ffn_down_1.out_max,
                        0.5,
                    )?;
                }
                pass.memory_barrier()?;
            }

            // 3. Output projection + bias + unweighted RMSNorm + mm.a projection.
            let out_1536_f32 =
                sc.out_1536_f32.view(0, &[total_pos * cfg.out_proj_dim])?;
            let out_1536_bf16 =
                sc.out_1536_bf16.view(0, &[total_pos * cfg.out_proj_dim])?;
            let out_1536_norm =
                sc.out_1536_norm_f32.view(0, &[total_pos * cfg.out_proj_dim])?;
            let emb_out_v = sc.emb_out_f32.view(0, &[total_pos * cfg.proj_dim])?;

            k::proj_sets_i8(
                ctx,
                &pass,
                &x_v,
                &h_bf16,
                &[(&self.out_proj, &out_1536_f32)],
                total_pos,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            k_mm::audio_bias_rmsnorm(
                ctx,
                &pass,
                &out_1536_f32,
                &self.out_bias,
                &out_1536_bf16,
                k::needs_f32(&self.mm_proj, total_pos, mu).then_some(&out_1536_norm),
                cfg.out_proj_dim,
                total_pos,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            k::proj_sets_i8(
                ctx,
                &pass,
                &out_1536_norm,
                &out_1536_bf16,
                &[(&self.mm_proj, &emb_out_v)],
                total_pos,
                i8_sc,
            )?;
            pass.commit_wait()?;

            let raw = emb_out_v.to_f32()?;
            for sp in &spans {
                let start = sp.pos_off * cfg.proj_dim;
                let end_el = (sp.pos_off + sp.out_tokens) * cfg.proj_dim;
                results.push(raw[start..end_el].to_vec());
            }

            idx = end;
        }

        Ok(results)
    }

    /// Encodes one <=30s log-mel chunk and returns `[n_out_tokens, proj_dim]` F32.
    pub fn encode_chunk(
        &self,
        ctx: &MetalContext,
        sc: &mut AudioScratch,
        chunk: &AudioMelChunk,
    ) -> Result<Vec<f32>> {
        let mut batch = self.encode_batch(ctx, sc, &[chunk])?;
        batch.pop().ok_or_else(|| anyhow::anyhow!("empty audio encode_batch result"))
    }
}
