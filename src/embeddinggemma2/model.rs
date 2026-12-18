//! EmbeddingGemma 2 packed multi-sequence Vulkan/Metal inference model.

use std::path::Path;

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::config::Config;
use super::multimodal::{
    MmProj, MultimodalInput, MultimodalScratch, assemble_multimodal_sequences,
};
use super::schema;
use super::tokenizer::EmbeddingTokenizer;
use crate::gguf::{GgmlType, Gguf};
use crate::glm53::model::Mapped;
use crate::kernels::embeddinggemma2 as k;
use crate::kernels::embeddinggemma2_mm as k_mm;
use crate::kernels::glm53::QWeight;
use crate::metal::{Buffer, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Maximum tokens packed into one GPU pass before splitting across chunks of
/// whole sequences (keeping individual sequences intact).
pub const MAX_PACK_TOKENS: usize = 4096;

/// Packed token cap on matrix-unit GPUs (M5 / NAX): halves pass submission
/// overhead on large batches and boosts GEMM M-dimension utilization.
pub const MAX_PACK_TOKENS_MU: usize = 8192;

/// Maximum tokens packed into one GPU pass for `ctx`.
pub fn max_pack_tokens(ctx: &MetalContext) -> usize {
    if ctx.matrix_units() { MAX_PACK_TOKENS_MU } else { MAX_PACK_TOKENS }
}

/// Short-pass command-buffer cutoff tuned on non-MU GPUs.
pub const SHORT_PASS_MAX_TOKENS: usize = 256;

/// One transformer + PLE layer's weights on the GPU.
pub struct LayerW {
    pub attn_norm: Tensor,
    pub q: QWeight,
    pub k: QWeight,
    pub v: QWeight,
    pub attn_out: QWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub post_attn_norm: Tensor,
    pub ffn_norm: Tensor,
    pub ffn_gate: QWeight,
    pub ffn_up: QWeight,
    pub ffn_down: QWeight,
    pub post_ffw_norm: Tensor,
    pub inp_gate: QWeight,
    pub proj: QWeight,
    pub post_norm: Tensor,
    pub out_scale: Tensor,
}

/// EmbeddingGemma 2 weights, optional multimodal projector, and runtime tables on GPU.
pub struct EmbeddingGemma2Model {
    pub cfg: Config,
    pub tokenizer: Option<EmbeddingTokenizer>,
    pub mmproj: Option<MmProj>,
    mapped: Option<Mapped>,
    pub layers: Vec<LayerW>,
    pub embed: QWeight,
    pub per_layer_model_proj: QWeight,
    pub per_layer_proj_norm: Tensor,
    pub output_norm: Tensor,
    pub output: QWeight,
    pub inv_freq_swa: Tensor,
    pub inv_freq_full: Tensor,
}

/// Packed batch of variable-length token sequences for one GPU pass.
#[derive(Clone, Debug)]
pub struct PackedBatch {
    pub tokens: Vec<u32>,
    pub positions: Vec<u32>,
    pub seq_bounds: Vec<u32>,
    pub seq_starts: Vec<u32>,
    pub batch_size: usize,
}

impl PackedBatch {
    /// Packs `seqs` into flat token/position/bounds buffers for bidirectional
    /// isolated attention and sequence-level mean pooling.
    pub fn pack(seqs: &[&[u32]], vocab: usize, context_length: usize) -> Result<Self> {
        ensure!(!seqs.is_empty(), "empty embedding batch");
        let total: usize = seqs.iter().map(|s| s.len()).sum();
        let mut tokens = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut seq_bounds = Vec::with_capacity(2 * total);
        let mut seq_starts = Vec::with_capacity(seqs.len() + 1);
        seq_starts.push(0);
        let mut offset = 0usize;
        for (idx, seq) in seqs.iter().enumerate() {
            ensure!(!seq.is_empty(), "embedding sequence {idx} is empty");
            ensure!(
                seq.len() <= context_length,
                "embedding sequence {idx} length {} exceeds context_length {context_length}",
                seq.len()
            );
            let start = u32::try_from(offset)?;
            let end = u32::try_from(offset + seq.len())?;
            for (pos, &tok) in seq.iter().enumerate() {
                ensure!(
                    (tok as usize) < vocab,
                    "token id {tok} out of bounds for vocabulary {vocab}"
                );
                tokens.push(tok);
                positions.push(pos as u32);
                seq_bounds.push(start);
                seq_bounds.push(end);
            }
            offset += seq.len();
            seq_starts.push(end);
        }
        Ok(Self { tokens, positions, seq_bounds, seq_starts, batch_size: seqs.len() })
    }

    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }
}

/// The longest sequence without matrix units. A global layer's scalar
/// attention is quadratic in the length and goes as jobs of bounded rows
/// (`k::attention_jobs`), and past `SHORT_PASS_MAX_TOKENS` each layer is its
/// own job; at 4,096 tokens an M1 runs the rest of a layer in about 0.2 s
/// (2026-11-29).
pub const MAX_SEQ_WITHOUT_MATRIX_UNITS: usize = 4096;

/// Reusable GPU scratch workspace that grows lazily to fit larger batches.
pub struct Scratch {
    pub max_tokens: usize,
    pub max_batch: usize,
    tokens: Tensor,
    positions: Tensor,
    seq_bounds: Tensor,
    seq_starts: Tensor,
    attn_tiles_swa: Tensor,
    attn_tiles_full: Tensor,
    soft_tokens: Tensor,
    soft_dst_rows: Tensor,
    x: Tensor,
    h_bf16: Tensor,
    h_f32: Tensor,
    ple_raw: Tensor,
    ple: Tensor,
    q_f32: Tensor,
    k_f32: Tensor,
    v_f32: Tensor,
    q_f16: Tensor,
    k_f16: Tensor,
    v_f16: Tensor,
    heads_bf16: Tensor,
    heads_f32: Tensor,
    attn_out: Tensor,
    mid_bf16: Tensor,
    mid_f32: Tensor,
    gate_f32: Tensor,
    up_f32: Tensor,
    ffn_out: Tensor,
    g_ple_bf16: Tensor,
    g_ple_f32: Tensor,
    ple_gate_f32: Tensor,
    p_out: Tensor,
    h_final: Tensor,
    pooled_f32: Tensor,
    pooled_bf16: Tensor,
    raw_emb: Tensor,
    i8_scratch: Option<Tensor>,
}

impl Scratch {
    /// Allocates scratch sized for up to `max_tokens` packed tokens and
    /// `max_batch` sequences.
    pub fn new(
        ctx: &MetalContext,
        cfg: &Config,
        max_tokens: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let mt = max_tokens.max(64).next_multiple_of(64);
        let mb = max_batch.max(8).next_multiple_of(8);
        let h = cfg.hidden;
        let ple_w = cfg.ple_dim;
        let qw = cfg.max_q_width();
        let kvw = cfg.max_kv_width();
        let mu = ctx.matrix_units();
        // On matrix-unit GPUs, fused PLE-model-proj and BF16/INT8 GEMM/GeGLU/PLE
        // paths never touch these F32 fallback buffers; keep 1-element dummies
        // and grow them lazily only if a checkpoint falls back to F32 paths.
        let opt_f32 = |shape: &[usize]| {
            if mu {
                Tensor::uninit(ctx, &[1], DType::F32)
            } else {
                Tensor::uninit(ctx, shape, DType::F32)
            }
        };

        Ok(Self {
            max_tokens: mt,
            max_batch: mb,
            tokens: Tensor::uninit(ctx, &[mt], DType::U32)?,
            positions: Tensor::uninit(ctx, &[mt], DType::U32)?,
            seq_bounds: Tensor::uninit(ctx, &[2 * mt], DType::U32)?,
            seq_starts: Tensor::uninit(ctx, &[mb + 1], DType::U32)?,
            attn_tiles_swa: Tensor::uninit(ctx, &[4 * mt], DType::U32)?,
            attn_tiles_full: Tensor::uninit(ctx, &[4 * mt], DType::U32)?,
            soft_tokens: Tensor::uninit(ctx, &[mt, h], DType::F32)?,
            soft_dst_rows: Tensor::uninit(ctx, &[mt], DType::U32)?,
            x: Tensor::uninit(ctx, &[mt, h], DType::F32)?,
            h_bf16: Tensor::uninit(ctx, &[mt, h], DType::BF16)?,
            h_f32: opt_f32(&[mt, h])?,
            ple_raw: opt_f32(&[mt, cfg.n_layer * ple_w])?,
            ple: Tensor::uninit(ctx, &[cfg.n_layer, mt, ple_w], DType::F32)?,
            q_f32: Tensor::uninit(ctx, &[mt, qw], DType::F32)?,
            k_f32: Tensor::uninit(ctx, &[mt, kvw], DType::F32)?,
            v_f32: Tensor::uninit(ctx, &[mt, kvw], DType::F32)?,
            q_f16: Tensor::uninit(ctx, &[mt, qw], DType::F16)?,
            k_f16: Tensor::uninit(ctx, &[mt, kvw], DType::F16)?,
            v_f16: Tensor::uninit(ctx, &[mt, kvw], DType::F16)?,
            heads_bf16: Tensor::uninit(ctx, &[mt, qw], DType::BF16)?,
            heads_f32: Tensor::uninit(ctx, &[mt, qw], DType::F32)?,
            attn_out: Tensor::uninit(ctx, &[mt, h], DType::F32)?,
            mid_bf16: Tensor::uninit(ctx, &[mt, cfg.ff], DType::BF16)?,
            mid_f32: opt_f32(&[mt, cfg.ff])?,
            gate_f32: opt_f32(&[mt, cfg.ff])?,
            up_f32: opt_f32(&[mt, cfg.ff])?,
            ffn_out: Tensor::uninit(ctx, &[mt, h], DType::F32)?,
            g_ple_bf16: Tensor::uninit(ctx, &[mt, ple_w], DType::BF16)?,
            g_ple_f32: opt_f32(&[mt, ple_w])?,
            ple_gate_f32: opt_f32(&[mt, ple_w])?,
            p_out: Tensor::uninit(ctx, &[mt, h], DType::F32)?,
            h_final: Tensor::uninit(ctx, &[mt, h], DType::F32)?,
            pooled_f32: Tensor::uninit(ctx, &[mb, h], DType::F32)?,
            pooled_bf16: Tensor::uninit(ctx, &[mb, h], DType::BF16)?,
            raw_emb: Tensor::uninit(ctx, &[mb, cfg.embd_out], DType::F32)?,
            i8_scratch: None,
        })
    }

    fn ensure_i8_scratch(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        layers: &[LayerW],
        m: usize,
    ) -> Result<()> {
        if !k::i8_enabled(ctx) || m <= 32 {
            return Ok(());
        }
        let need_q8 = layers.iter().any(|l| {
            [
                l.q.ty,
                l.attn_out.ty,
                l.ffn_gate.ty,
                l.ffn_down.ty,
                l.inp_gate.ty,
                l.proj.ty,
            ]
            .contains(&GgmlType::Q8_0)
        });
        if !need_q8 {
            return Ok(());
        }
        let max_k = cfg.ff.max(cfg.max_q_width()).max(cfg.hidden).max(cfg.ple_dim);
        let Some(need) = k::i8_scratch_bytes(self.max_tokens, max_k, false) else {
            return Ok(());
        };
        if self.i8_scratch.as_ref().is_none_or(|t| t.byte_len() < need) {
            self.i8_scratch =
                Some(Tensor::uninit(ctx, &[need.div_ceil(4)], DType::U32)?);
        }
        Ok(())
    }

    fn ensure_ple_raw(&mut self, ctx: &MetalContext, cfg: &Config) -> Result<()> {
        let need = self.max_tokens * cfg.n_layer * cfg.ple_dim;
        if self.ple_raw.numel() < need {
            self.ple_raw = Tensor::uninit(
                ctx,
                &[self.max_tokens, cfg.n_layer * cfg.ple_dim],
                DType::F32,
            )?;
        }
        Ok(())
    }

    fn ensure_layer_fallbacks(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        layers: &[LayerW],
        m: usize,
        mu: bool,
    ) -> Result<()> {
        if !mu {
            return Ok(());
        }
        let mut need_h = false;
        let mut need_mid = false;
        let mut need_ffn_scratch = false;
        let mut need_g_ple = false;
        let mut need_ple_scratch = false;
        for l in layers {
            if k::needs_f32(&l.q, m, mu)
                || k::needs_f32(&l.k, m, mu)
                || k::needs_f32(&l.v, m, mu)
                || k::needs_f32(&l.ffn_gate, m, mu)
                || k::needs_f32(&l.ffn_up, m, mu)
            {
                need_h = true;
            }
            let down_f32 = k::needs_f32(&l.ffn_down, m, mu);
            if down_f32 {
                need_mid = true;
            }
            let geglu_fused = !down_f32
                && l.ffn_gate.ty == l.ffn_up.ty
                && l.ffn_gate.row_bytes == l.ffn_up.row_bytes
                && match l.ffn_gate.ty {
                    GgmlType::Bf16 => l.ffn_gate.cols.is_multiple_of(64),
                    GgmlType::Q8_0 => l.ffn_gate.cols.is_multiple_of(32),
                    GgmlType::Q4K => l.ffn_gate.cols.is_multiple_of(256),
                    _ => false,
                };
            if !geglu_fused {
                need_ffn_scratch = true;
            }
            let ple_f32 = k::needs_f32(&l.proj, m, mu);
            if ple_f32 {
                need_g_ple = true;
            }
            let ple_fused = !ple_f32
                && match l.inp_gate.ty {
                    GgmlType::Bf16 => l.inp_gate.cols.is_multiple_of(64),
                    GgmlType::Q8_0 => l.inp_gate.cols.is_multiple_of(32),
                    GgmlType::Q4K => l.inp_gate.cols.is_multiple_of(256),
                    _ => false,
                };
            if !ple_fused {
                need_ple_scratch = true;
            }
        }
        let mt = self.max_tokens;
        if need_h && self.h_f32.numel() < mt * cfg.hidden {
            self.h_f32 = Tensor::uninit(ctx, &[mt, cfg.hidden], DType::F32)?;
        }
        if need_mid && self.mid_f32.numel() < mt * cfg.ff {
            self.mid_f32 = Tensor::uninit(ctx, &[mt, cfg.ff], DType::F32)?;
        }
        if need_ffn_scratch {
            if self.gate_f32.numel() < mt * cfg.ff {
                self.gate_f32 = Tensor::uninit(ctx, &[mt, cfg.ff], DType::F32)?;
            }
            if self.up_f32.numel() < mt * cfg.ff {
                self.up_f32 = Tensor::uninit(ctx, &[mt, cfg.ff], DType::F32)?;
            }
        }
        if need_g_ple && self.g_ple_f32.numel() < mt * cfg.ple_dim {
            self.g_ple_f32 = Tensor::uninit(ctx, &[mt, cfg.ple_dim], DType::F32)?;
        }
        if need_ple_scratch && self.ple_gate_f32.numel() < mt * cfg.ple_dim {
            self.ple_gate_f32 = Tensor::uninit(ctx, &[mt, cfg.ple_dim], DType::F32)?;
        }
        Ok(())
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        cfg: &Config,
        tokens: usize,
        batch: usize,
    ) -> Result<()> {
        if tokens > self.max_tokens || batch > self.max_batch {
            *self = Self::new(
                ctx,
                cfg,
                tokens.max(self.max_tokens),
                batch.max(self.max_batch),
            )?;
        }
        Ok(())
    }
}

fn inv_freq_tensor(
    ctx: &MetalContext,
    head_dim: usize,
    rope_base: f32,
) -> Result<Tensor> {
    let half = head_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1.0 / rope_base.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    Tensor::from_f32(ctx, &freqs, &[half])
}

fn stage_u32(dst: &Tensor, words: &[u32]) -> Result<()> {
    if words.is_empty() {
        return Ok(());
    }
    dst.view(0, &[words.len()])?.write_bytes(bytemuck::cast_slice(words))
}

impl EmbeddingGemma2Model {
    /// Loads and validates an EmbeddingGemma 2 GGUF onto the GPU and prewarms its kernels.
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        Self::load_with_mmproj(ctx, path, None)
    }

    /// Loads an EmbeddingGemma 2 GGUF and optionally attaches a validated `mmproj` GGUF
    /// (Vision `gemma4v` and/or Audio `gemma4a`).
    pub fn load_with_mmproj(
        ctx: &MetalContext,
        path: &Path,
        mmproj_path: Option<&Path>,
    ) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let mut cfg = Config::from_gguf(&gguf)?;
        schema::validate_gguf(&cfg, &gguf)?;
        let tokenizer = EmbeddingTokenizer::from_gguf(&gguf, &cfg)?;
        if !ctx.matrix_units() {
            cfg.context_length = cfg.context_length.min(MAX_SEQ_WITHOUT_MATRIX_UNITS);
        }
        let mapped = Mapped::map(ctx, &gguf)?;
        let mmproj = match mmproj_path {
            Some(mp) => Some(MmProj::load(ctx, mp, cfg.hidden)?),
            None => None,
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let q = |s: &str| mapped.q(&format!("blk.{il}.{s}"));
            let f = |s: &str| mapped.f32(&format!("blk.{il}.{s}"));
            layers.push(LayerW {
                attn_norm: f("attn_norm.weight")?,
                q: q("attn_q.weight")?,
                k: q("attn_k.weight")?,
                v: q("attn_v.weight")?,
                attn_out: q("attn_output.weight")?,
                q_norm: f("attn_q_norm.weight")?,
                k_norm: f("attn_k_norm.weight")?,
                post_attn_norm: f("post_attention_norm.weight")?,
                ffn_norm: f("ffn_norm.weight")?,
                ffn_gate: q("ffn_gate.weight")?,
                ffn_up: q("ffn_up.weight")?,
                ffn_down: q("ffn_down.weight")?,
                post_ffw_norm: f("post_ffw_norm.weight")?,
                inp_gate: q("inp_gate.weight")?,
                proj: q("proj.weight")?,
                post_norm: f("post_norm.weight")?,
                out_scale: f("layer_output_scale.weight")?,
            });
        }

        let model = Self {
            inv_freq_swa: inv_freq_tensor(ctx, cfg.head_dim_swa, cfg.rope_base_swa)?,
            inv_freq_full: inv_freq_tensor(ctx, cfg.head_dim, cfg.rope_base)?,
            embed: mapped.q("token_embd.weight")?,
            per_layer_model_proj: mapped.q("per_layer_model_proj.weight")?,
            per_layer_proj_norm: mapped.f32("per_layer_proj_norm.weight")?,
            output_norm: mapped.f32("output_norm.weight")?,
            output: mapped.q("output.weight")?,
            cfg,
            tokenizer: Some(tokenizer),
            mmproj,
            mapped: Some(mapped),
            layers,
        };
        model.prewarm(ctx)?;
        Ok(model)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        ctx: &MetalContext,
        cfg: Config,
        layers: Vec<LayerW>,
        embed: QWeight,
        per_layer_model_proj: QWeight,
        per_layer_proj_norm: Tensor,
        output_norm: Tensor,
        output: QWeight,
    ) -> Result<Self> {
        Ok(Self {
            inv_freq_swa: inv_freq_tensor(ctx, cfg.head_dim_swa, cfg.rope_base_swa)?,
            inv_freq_full: inv_freq_tensor(ctx, cfg.head_dim, cfg.rope_base)?,
            cfg,
            tokenizer: None,
            mmproj: None,
            mapped: None,
            layers,
            embed,
            per_layer_model_proj,
            per_layer_proj_norm,
            output_norm,
            output,
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts_mm(
        ctx: &MetalContext,
        cfg: Config,
        tokenizer: Option<EmbeddingTokenizer>,
        mmproj: Option<MmProj>,
        layers: Vec<LayerW>,
        embed: QWeight,
        per_layer_model_proj: QWeight,
        per_layer_proj_norm: Tensor,
        output_norm: Tensor,
        output: QWeight,
    ) -> Result<Self> {
        Ok(Self {
            inv_freq_swa: inv_freq_tensor(ctx, cfg.head_dim_swa, cfg.rope_base_swa)?,
            inv_freq_full: inv_freq_tensor(ctx, cfg.head_dim, cfg.rope_base)?,
            cfg,
            tokenizer,
            mmproj,
            mapped: None,
            layers,
            embed,
            per_layer_model_proj,
            per_layer_proj_norm,
            output_norm,
            output,
        })
    }

    /// Pre-compiles Vulkan pipelines used by this checkpoint so the first query
    /// incurs no JIT stall.
    pub fn prewarm(&self, ctx: &MetalContext) -> Result<()> {
        for name in [
            "eg2_rmsnorm_to_bf16",
            "eg2_ple_norm_transpose",
            "eg2_post_attn",
            "eg2_post_ffn",
            "eg2_layer_out",
            "eg2_mean_pool",
        ] {
            let _ = ctx.pipeline(name, k::SOURCE, MslVersion::V3_1)?;
        }
        let emb_name = match self.embed.ty {
            GgmlType::Bf16 => "eg2_embed_bf16",
            GgmlType::F16 => "eg2_embed_f16",
            GgmlType::F32 => "eg2_embed_f32",
            GgmlType::Q8_0 => "eg2_embed_q8_0",
            GgmlType::Q4_0 => "eg2_embed_q4_0",
            GgmlType::Q4K => "eg2_embed_q4_k",
            GgmlType::Q5K => "eg2_embed_q5_k",
            GgmlType::Q6K => "eg2_embed_q6_k",
            _ => "",
        };
        if !emb_name.is_empty() {
            let _ = ctx.pipeline(emb_name, k::SOURCE, MslVersion::V3_1)?;
        }
        let (attn_src, s256, s512) = if ctx.matrix_units() {
            (k::SOURCE_ATTN, k::attention_mu_spec(256)?.0, k::attention_mu_spec(512)?.0)
        } else {
            (k::SOURCE, "eg2_attn_scalar_256", "eg2_attn_scalar_512")
        };
        if self.cfg.swa.iter().any(|&s| s) {
            let d = self.cfg.head_dim_swa;
            let _ = ctx.pipeline(
                if d == 256 { "eg2_qkv_rope_256" } else { "eg2_qkv_rope_512" },
                k::SOURCE,
                MslVersion::V3_1,
            )?;
            let _ = ctx.pipeline(
                if d == 256 { s256 } else { s512 },
                attn_src,
                MslVersion::V3_1,
            )?;
        }
        if self.cfg.swa.iter().any(|&s| !s) {
            let d = self.cfg.head_dim;
            let _ = ctx.pipeline(
                if d == 256 { "eg2_qkv_rope_256" } else { "eg2_qkv_rope_512" },
                k::SOURCE,
                MslVersion::V3_1,
            )?;
            let _ = ctx.pipeline(
                if d == 256 { s256 } else { s512 },
                attn_src,
                MslVersion::V3_1,
            )?;
        }
        if ctx.matrix_units() {
            let use_i8 = k::i8_enabled(ctx);
            if self.cfg.ple_dim == 512 {
                let ple_mp_name = match self.per_layer_model_proj.ty {
                    GgmlType::Bf16 => "eg2_ple_model_proj_bf16",
                    GgmlType::Q8_0 => "eg2_ple_model_proj_q8_0",
                    _ => "",
                };
                if !ple_mp_name.is_empty() {
                    let _ =
                        ctx.pipeline(ple_mp_name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
            }
            let has_bf16 = self.layers.iter().any(|l| l.q.ty == GgmlType::Bf16)
                || self.per_layer_model_proj.ty == GgmlType::Bf16;
            let has_q8 = self.layers.iter().any(|l| {
                l.q.ty == GgmlType::Q8_0
                    || l.inp_gate.ty == GgmlType::Q8_0
                    || l.ffn_gate.ty == GgmlType::Q8_0
            });
            let has_q4k = self.layers.iter().any(|l| {
                l.q.ty == GgmlType::Q4K
                    || l.ffn_gate.ty == GgmlType::Q4K
                    || l.inp_gate.ty == GgmlType::Q4K
            }) || self.per_layer_model_proj.ty == GgmlType::Q4K
                || self.output.ty == GgmlType::Q4K;
            if has_bf16 {
                for name in [
                    "eg2_cmat_bf16_n16_sk4",
                    "eg2_gemm_bf16_sets_m16",
                    "eg2_gemm_bf16_sets_m64",
                    "eg2_gemm_geglu_bf16_sk4",
                    "eg2_gemm_geglu_bf16_m16",
                    "eg2_gemm_geglu_bf16_m64",
                    "eg2_gemm_ple_bf16_sk4",
                    "eg2_gemm_ple_bf16_m16",
                    "eg2_gemm_ple_bf16_m64",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
            }
            if has_q8 {
                for name in [
                    "eg2_cmat_q8_0_n16_sk4",
                    "eg2_cmat_q8_0_n16_sk8",
                    "eg2_gemm_q8_0_sets_m16",
                    "eg2_gemm_q8_0_sets_m32",
                    "eg2_gemm_q8_0_sets_m128",
                    "eg2_gemm_geglu_q8_0_sk4",
                    "eg2_gemm_geglu_q8_0_m16",
                    "eg2_gemm_geglu_q8_0_m128",
                    "eg2_gemm_ple_q8_0_sk4",
                    "eg2_gemm_ple_q8_0_m16",
                    "eg2_gemm_ple_q8_0_m128",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
                if use_i8 {
                    for name in [
                        "eg2_quant_bf16_to_i8_g32_b_m32",
                        "eg2_i8_q8_0_sets_m64",
                        "eg2_i8_geglu_q8_0_m32",
                        "eg2_i8_ple_q8_0_m64",
                    ] {
                        let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                    }
                }
            }
            if has_q4k {
                for name in [
                    "eg2_cmat_q4_k_n16_sk4",
                    "eg2_gemm_q4_k_sets_m16",
                    "eg2_gemm_q4_k_sets_m128",
                    "eg2_gemm_geglu_q4_k_sk4",
                    "eg2_gemm_geglu_q4_k_m16",
                    "eg2_gemm_geglu_q4_k_m128",
                    "eg2_gemm_ple_q4_k_sk4",
                    "eg2_gemm_ple_q4_k_m64",
                    "eg2_gemm_ple_q4_k_m128",
                ] {
                    let _ = ctx.pipeline(name, k::SOURCE_GEMM, MslVersion::V3_1)?;
                }
            }
        }
        if let Some(mm) = &self.mmproj {
            let _ = ctx.pipeline(
                "eg2_scatter_soft_tokens",
                k_mm::SOURCE,
                MslVersion::V3_1,
            )?;
            mm.prewarm(ctx)?;
        }
        Ok(())
    }

    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let mut out = self.mapped.as_ref().map_or_else(Vec::new, |m| m.buffers.clone());
        if let Some(mm) = &self.mmproj {
            out.extend(mm.weight_buffers());
        }
        out
    }

    pub fn new_scratch(
        &self,
        ctx: &MetalContext,
        max_tokens: usize,
        max_batch: usize,
    ) -> Result<Scratch> {
        Scratch::new(ctx, &self.cfg, max_tokens, max_batch)
    }

    /// Runs the full packed forward pass on one validated `PackedBatch` and
    /// returns raw unnormalized `[B, embd_out]` pooled+projected vectors.
    pub fn run_packed_raw(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        batch: &PackedBatch,
    ) -> Result<Vec<f32>> {
        self.run_packed_impl(ctx, sc, batch, None)
    }

    fn run_packed_impl(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        batch: &PackedBatch,
        soft: Option<(&[f32], &[u32])>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let m = batch.total_tokens();
        let b = batch.batch_size;
        let mu = ctx.matrix_units();
        sc.ensure_capacity(ctx, cfg, m, b)?;
        sc.ensure_layer_fallbacks(ctx, cfg, &self.layers, m, mu)?;
        // Packing short multimodal requests must not, by itself, switch
        // their activations from BF16 to INT8. The scratch can also be
        // left over from a longer request, so gate its use independently.
        let allow_i8 = m > 32
            && (soft.is_none()
                || batch.seq_starts.windows(2).any(|w| w[1] - w[0] > 32));
        if allow_i8 {
            sc.ensure_i8_scratch(ctx, cfg, &self.layers, m)?;
        }

        stage_u32(&sc.tokens, &batch.tokens)?;
        stage_u32(&sc.positions, &batch.positions)?;
        stage_u32(&sc.seq_bounds, &batch.seq_bounds)?;
        stage_u32(&sc.seq_starts, &batch.seq_starts)?;
        let (swa_tt, n_tiles_swa, full_tt, n_tiles_full) = if mu {
            let mut swa_tt = 0usize;
            let mut full_tt = 0usize;
            for il in 0..cfg.n_layer {
                let tt = k::attention_tile_tokens(
                    cfg.head_dim_of(il),
                    cfg.n_head,
                    cfg.n_head_kv[il],
                )?;
                if cfg.swa[il] {
                    swa_tt = tt;
                } else {
                    full_tt = tt;
                }
            }
            let n_swa = if swa_tt > 0 {
                let t = k::build_attention_tiles(&batch.seq_starts, swa_tt);
                stage_u32(&sc.attn_tiles_swa, &t)?;
                t.len() / 4
            } else {
                0
            };
            let n_full = if full_tt > 0 {
                let t = k::build_attention_tiles(&batch.seq_starts, full_tt);
                stage_u32(&sc.attn_tiles_full, &t)?;
                t.len() / 4
            } else {
                0
            };
            (swa_tt, n_swa, full_tt, n_full)
        } else {
            (0, 0, 0, 0)
        };
        let n_soft = if let Some((vals, rows)) = soft {
            ensure!(
                vals.len() == rows.len() * cfg.hidden,
                "soft token float count {} != {} * {}",
                vals.len(),
                rows.len(),
                cfg.hidden
            );
            if !rows.is_empty() {
                sc.soft_tokens
                    .view(0, &[vals.len()])?
                    .write_bytes(bytemuck::cast_slice(vals))?;
                stage_u32(&sc.soft_dst_rows, rows)?;
            }
            rows.len()
        } else {
            0
        };

        let mut pass = ctx.begin_concurrent()?;
        if m <= SHORT_PASS_MAX_TOKENS || (mu && m <= max_pack_tokens(ctx)) {
            pass.set_short();
        }

        // 1. Token embedding lookup scaled by sqrt(hidden) -> sc.x & sc.h_bf16.
        let sqrt_h = (cfg.hidden as f32).sqrt();
        k::embed(ctx, &pass, &self.embed, &sc.tokens, &sc.x, &sc.h_bf16, m, sqrt_h)?;
        pass.memory_barrier()?;

        // 1b. Overwrite multimodal placeholder rows with unscaled soft tokens.
        if n_soft > 0 {
            k_mm::scatter_soft_tokens(
                ctx,
                &pass,
                &sc.soft_tokens,
                &sc.soft_dst_rows,
                &sc.x,
                &sc.h_bf16,
                cfg.hidden,
                n_soft,
            )?;
            pass.memory_barrier()?;
        }

        // 2. Global PLE projection + 1/sqrt(H) + RMSNorm + transpose -> `sc.ple`.
        let fused_ple = k::ple_model_proj(
            ctx,
            &pass,
            &self.per_layer_model_proj,
            &sc.h_bf16,
            &self.per_layer_proj_norm,
            &sc.ple,
            cfg.n_layer,
            cfg.ple_dim,
            m,
            1.0 / sqrt_h,
            cfg.rms_eps,
        )?;
        if fused_ple {
            // `rmsnorm_to_bf16` below overwrites `sc.h_bf16`; wait for fused PLE to finish reading it.
            pass.memory_barrier()?;
        } else {
            sc.ensure_ple_raw(ctx, cfg)?;
            k::proj_sets(
                ctx,
                &pass,
                &sc.x,
                &sc.h_bf16,
                &[(&self.per_layer_model_proj, &sc.ple_raw)],
                m,
            )?;
            pass.memory_barrier()?;
            // 3. Concurrently normalize+transpose PLE and normalize layer 0 attention input.
            k::ple_norm_transpose(
                ctx,
                &pass,
                &sc.ple_raw,
                &self.per_layer_proj_norm,
                &sc.ple,
                cfg.n_layer,
                cfg.ple_dim,
                m,
                1.0 / sqrt_h,
                cfg.rms_eps,
            )?;
        }
        let qkv_f32_0 = {
            let l0 = &self.layers[0];
            k::needs_f32(&l0.q, m, mu)
                || k::needs_f32(&l0.k, m, mu)
                || k::needs_f32(&l0.v, m, mu)
        };
        k::rmsnorm_to_bf16(
            ctx,
            &pass,
            &sc.x,
            &self.layers[0].attn_norm,
            &sc.h_bf16,
            qkv_f32_0.then_some(&sc.h_f32),
            cfg.hidden,
            m,
            cfg.rms_eps,
        )?;
        pass.memory_barrier()?;

        // 4. Transformer + PLE layers.
        for (il, l) in self.layers.iter().enumerate() {
            let n_head = cfg.n_head;
            let kvh = cfg.n_head_kv[il];
            let head_dim = cfg.head_dim_of(il);
            let qw = n_head * head_dim;
            let kvw = kvh * head_dim;
            let half_window = if cfg.swa[il] { cfg.half_window } else { 0 };
            let inv_freq =
                if cfg.swa[il] { &self.inv_freq_swa } else { &self.inv_freq_full };

            let q_f32 = sc.q_f32.view(0, &[m * qw])?;
            let k_f32 = sc.k_f32.view(0, &[m * kvw])?;
            let v_f32 = sc.v_f32.view(0, &[m * kvw])?;
            let q_f16 = sc.q_f16.view(0, &[m * qw])?;
            let k_f16 = sc.k_f16.view(0, &[m * kvw])?;
            let v_f16 = sc.v_f16.view(0, &[m * kvw])?;
            let heads_bf16 = sc.heads_bf16.view(0, &[m * qw])?;
            let heads_f32 = sc.heads_f32.view(0, &[m * qw])?;

            let i8_sc = sc.i8_scratch.as_ref().filter(|_| allow_i8);
            k::proj_sets_i8(
                ctx,
                &pass,
                &sc.h_f32,
                &sc.h_bf16,
                &[(&l.q, &q_f32), (&l.k, &k_f32), (&l.v, &v_f32)],
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            k::qkv_rope(
                ctx,
                &pass,
                &q_f32,
                &k_f32,
                &v_f32,
                &l.q_norm,
                &l.k_norm,
                inv_freq,
                &sc.positions,
                &q_f16,
                &k_f16,
                &v_f16,
                n_head,
                kvh,
                head_dim,
                m,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let attn_out_needs_f32 = k::needs_f32(&l.attn_out, m, mu);
            let attn_tiles = if mu {
                let tt = k::attention_tile_tokens(head_dim, n_head, kvh)?;
                if cfg.swa[il] && tt == swa_tt && n_tiles_swa > 0 {
                    Some((&sc.attn_tiles_swa, n_tiles_swa))
                } else if !cfg.swa[il] && tt == full_tt && n_tiles_full > 0 {
                    Some((&sc.attn_tiles_full, n_tiles_full))
                } else {
                    None
                }
            } else {
                None
            };
            pass = k::attention_jobs_tiled(
                ctx,
                pass,
                &q_f16,
                &k_f16,
                &v_f16,
                &sc.seq_bounds,
                attn_tiles,
                &heads_bf16,
                attn_out_needs_f32.then_some(&heads_f32),
                n_head,
                kvh,
                head_dim,
                half_window,
                m,
            )?;
            pass.memory_barrier()?;

            k::proj_sets_i8(
                ctx,
                &pass,
                &heads_f32,
                &heads_bf16,
                &[(&l.attn_out, &sc.attn_out)],
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            let ffn_in_needs_f32 =
                k::needs_f32(&l.ffn_gate, m, mu) || k::needs_f32(&l.ffn_up, m, mu);
            k::post_attn(
                ctx,
                &pass,
                &sc.attn_out,
                &l.post_attn_norm,
                &sc.x,
                &l.ffn_norm,
                &sc.h_bf16,
                ffn_in_needs_f32.then_some(&sc.h_f32),
                cfg.hidden,
                m,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let down_needs_f32 = k::needs_f32(&l.ffn_down, m, mu);
            k::geglu_proj_i8(
                ctx,
                &pass,
                &l.ffn_gate,
                &l.ffn_up,
                &sc.h_f32,
                &sc.h_bf16,
                &sc.mid_bf16,
                down_needs_f32.then_some(&sc.mid_f32),
                &sc.gate_f32,
                &sc.up_f32,
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            k::proj_sets_i8(
                ctx,
                &pass,
                &sc.mid_f32,
                &sc.mid_bf16,
                &[(&l.ffn_down, &sc.ffn_out)],
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            // post_ffn updates `sc.x` (F32 `pe_in`) AND `sc.h_bf16` (BF16 `pe_in`).
            k::post_ffn(
                ctx,
                &pass,
                &sc.ffn_out,
                &l.post_ffw_norm,
                &sc.x,
                &sc.h_bf16,
                cfg.hidden,
                m,
                cfg.rms_eps,
            )?;
            pass.memory_barrier()?;

            let ple_slice = sc.ple.view(il * m * cfg.ple_dim, &[m, cfg.ple_dim])?;
            let ple_proj_needs_f32 = k::needs_f32(&l.proj, m, mu);
            k::ple_proj_i8(
                ctx,
                &pass,
                &l.inp_gate,
                &sc.x,
                &sc.h_bf16,
                &ple_slice,
                &sc.g_ple_bf16,
                ple_proj_needs_f32.then_some(&sc.g_ple_f32),
                &sc.ple_gate_f32,
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            k::proj_sets_i8(
                ctx,
                &pass,
                &sc.g_ple_f32,
                &sc.g_ple_bf16,
                &[(&l.proj, &sc.p_out)],
                m,
                i8_sc,
            )?;
            pass.memory_barrier()?;

            let is_final = il + 1 == cfg.n_layer;
            let (next_norm, next_f32_need) = if is_final {
                (&self.output_norm, true)
            } else {
                let nl = &self.layers[il + 1];
                let need = k::needs_f32(&nl.q, m, mu)
                    || k::needs_f32(&nl.k, m, mu)
                    || k::needs_f32(&nl.v, m, mu);
                (&nl.attn_norm, need)
            };
            let out_f32 = if is_final {
                Some(&sc.h_final)
            } else if next_f32_need {
                Some(&sc.h_f32)
            } else {
                None
            };
            k::layer_out(
                ctx,
                &pass,
                &sc.p_out,
                &l.post_norm,
                &sc.x,
                &l.out_scale,
                next_norm,
                &sc.h_bf16,
                out_f32,
                cfg.hidden,
                m,
                cfg.rms_eps,
                is_final,
            )?;
            pass.memory_barrier()?;
            // Without matrix units a layer is its own job: the kernel driver
            // gives a job about 2 s, and a command buffer of the concurrent
            // pass's 128 dispatches spans several layers, over 2 s past some
            // 3,000 tokens on an M1 (2026-11-29). A short pass stays one job:
            // all 24 layers take 0.49 s there even at 263 tokens, a little
            // past the short-pass limit.
            if !mu && m > SHORT_PASS_MAX_TOKENS {
                pass.commit_wait()?;
                pass = ctx.begin_concurrent()?;
            }
        }

        // 5. Mean pool over sequence tokens ([B, hidden]) -> output projection ([B, embd_out]).
        k::mean_pool(
            ctx,
            &pass,
            &sc.h_final,
            &sc.seq_starts,
            &sc.pooled_f32,
            &sc.pooled_bf16,
            cfg.hidden,
            b,
        )?;
        pass.memory_barrier()?;

        let raw_out = sc.raw_emb.view(0, &[b * cfg.embd_out])?;
        k::proj_sets(
            ctx,
            &pass,
            &sc.pooled_f32,
            &sc.pooled_bf16,
            &[(&self.output, &raw_out)],
            b,
        )?;
        pass.commit_wait()?;

        let raw = raw_out.to_f32()?;
        Ok(raw)
    }

    /// Computes embeddings for an arbitrary slice of token sequences, packing up
    /// to [`MAX_PACK_TOKENS`] whole tokens per GPU pass and applying Matryoshka
    /// truncation + L2 normalization.
    pub fn embed_token_batches(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        seqs: &[&[u32]],
        dimensions: Option<usize>,
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let dim = match dimensions {
            Some(d) => {
                ensure!(
                    (1..=self.cfg.embd_out).contains(&d),
                    "dimensions {d} out of range 1..={}",
                    self.cfg.embd_out
                );
                d
            }
            None => self.cfg.embd_out,
        };
        if seqs.is_empty() {
            return Ok(Vec::new());
        }

        let pack_limit = max_pack_tokens(ctx);
        let mut all_embeddings = Vec::with_capacity(seqs.len());
        let mut idx = 0usize;
        while idx < seqs.len() {
            let mut chunk_tokens = 0usize;
            let mut end = idx;
            while end < seqs.len() {
                let len = seqs[end].len();
                if end > idx && chunk_tokens + len > pack_limit {
                    break;
                }
                chunk_tokens += len;
                end += 1;
                if chunk_tokens >= pack_limit {
                    break;
                }
            }
            let batch = PackedBatch::pack(
                &seqs[idx..end],
                self.cfg.vocab,
                self.cfg.context_length,
            )?;
            let raw = self.run_packed_raw(ctx, sc, &batch)?;
            for bi in 0..batch.batch_size {
                let row = &raw[bi * self.cfg.embd_out..bi * self.cfg.embd_out + dim];
                let mut v = row.to_vec();
                if normalize {
                    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
                    let inv = 1.0 / norm;
                    for x in &mut v {
                        *x *= inv;
                    }
                }
                all_embeddings.push(v);
            }
            idx = end;
        }
        Ok(all_embeddings)
    }

    /// Tokenizes `texts` and embeds them, returning `(embeddings, total_prompt_tokens)`.
    pub fn embed_texts(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        texts: &[&str],
        dimensions: Option<usize>,
        normalize: bool,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("EmbeddingGemma2Model has no tokenizer"))?;
        let encoded: Vec<Vec<u32>> = if texts.len() >= 8 {
            texts.par_iter().map(|&t| tok.encode(t)).collect::<Result<Vec<_>>>()?
        } else {
            let mut out = Vec::with_capacity(texts.len());
            for &t in texts {
                out.push(tok.encode(t)?);
            }
            out
        };
        let prompt_tokens: usize = encoded.iter().map(Vec::len).sum();
        let slices: Vec<&[u32]> = encoded.iter().map(|v| v.as_slice()).collect();
        let embs = self.embed_token_batches(ctx, sc, &slices, dimensions, normalize)?;
        Ok((embs, prompt_tokens))
    }

    /// Encodes a batch of multimodal inputs (arbitrary combinations of text, images,
    /// audio, and video) on GPU, returning `(embeddings, total_prompt_tokens)`.
    pub fn embed_multimodal(
        &self,
        ctx: &MetalContext,
        mm_sc: &mut MultimodalScratch,
        inputs: &[MultimodalInput],
        dimensions: Option<usize>,
        normalize: bool,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let dim = match dimensions {
            Some(d) => {
                ensure!(
                    (1..=self.cfg.embd_out).contains(&d),
                    "dimensions {d} out of range 1..={}",
                    self.cfg.embd_out
                );
                d
            }
            None => self.cfg.embd_out,
        };
        if inputs.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("EmbeddingGemma2Model has no tokenizer"))?;

        let assembled = assemble_multimodal_sequences(
            ctx,
            self.mmproj.as_ref(),
            mm_sc,
            tok,
            self.cfg.hidden,
            inputs,
        )?;
        let total_prompt_tokens: usize = assembled.iter().map(|s| s.tokens.len()).sum();
        let mut all_embeddings = Vec::with_capacity(assembled.len());

        let pack_limit = max_pack_tokens(ctx);
        let mut idx = 0usize;
        while idx < assembled.len() {
            let mut chunk_tokens = 0usize;
            let mut end = idx;
            while end < assembled.len() {
                let len = assembled[end].tokens.len();
                if end > idx && chunk_tokens + len > pack_limit {
                    break;
                }
                chunk_tokens += len;
                end += 1;
                if chunk_tokens >= pack_limit {
                    break;
                }
            }

            let seq_slices: Vec<&[u32]> =
                assembled[idx..end].iter().map(|s| s.tokens.as_slice()).collect();
            let batch = PackedBatch::pack(
                &seq_slices,
                self.cfg.vocab,
                self.cfg.context_length,
            )?;

            let mut chunk_soft = Vec::new();
            let mut chunk_rows = Vec::new();
            let mut token_offset = 0u32;
            for seq in &assembled[idx..end] {
                chunk_soft.extend_from_slice(&seq.soft_tokens);
                for &rel in &seq.soft_rows {
                    chunk_rows.push(token_offset + rel);
                }
                token_offset += u32::try_from(seq.tokens.len())?;
            }
            let soft = (!chunk_rows.is_empty())
                .then_some((chunk_soft.as_slice(), chunk_rows.as_slice()));

            let raw = self.run_packed_impl(ctx, &mut mm_sc.text, &batch, soft)?;
            for bi in 0..batch.batch_size {
                let row = &raw[bi * self.cfg.embd_out..bi * self.cfg.embd_out + dim];
                let mut v = row.to_vec();
                if normalize {
                    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
                    let inv = 1.0 / norm;
                    for x in &mut v {
                        *x *= inv;
                    }
                }
                all_embeddings.push(v);
            }
            idx = end;
        }
        Ok((all_embeddings, total_prompt_tokens))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/embeddinggemma2/model.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/embeddinggemma2/multimodal.rs"]
mod mm_tests;
