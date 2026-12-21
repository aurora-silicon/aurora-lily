//! Unified multimodal tower attachment and scratch management for `GraphModel`.
//!
//! Consolidates Qwen4 vision (with 3-axis M-RoPE row overrides), Gemma 4
//! `mmproj` (vision + audio encoders), Muse Glimmer `GlimmerVision`, and
//! Inkling 2 `Inkling2Vision` behind one lazily-allocated surface so text-only
//! workloads allocate zero extra VRAM and `src/graph_ir/engine.rs` needs no
//! per-model multimodal boilerplate.

use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;

use crate::embeddinggemma2::audio::{AudioScratch, DEFAULT_AUDIO_MAX_FRAMES};
use crate::embeddinggemma2::media::{AudioMelChunk, VisionInput as EmbeddingVisionInput};
use crate::embeddinggemma2::multimodal::MmProj;
use crate::embeddinggemma2::vision::{MAX_VISION_PATCHES, VisionScratch};
use crate::engine::VisionTower;
use crate::engine::media::{ImageEmbeds, MediaPayload, MediaSpan, PreparedMedia};
use crate::glimmer::vision::GlimmerVision;
use crate::inkling2::vision::Inkling2Vision;
use crate::kernels::Rope;
use crate::kernels::elementwise::{Gelu, add_bf16, copy_words, gelu_bf16};
use crate::kernels::gemm::gemm_bf16_nt_bias;
use crate::kernels::norm::layernorm_bf16;
use crate::kernels::vision::{
    ATTN_D, attention_full_bf16, patch_pos_embed_bf16, qkv_rope_2d_bf16,
};
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::qwen4exp::config::VisionConfig as Qwen4VisionConfig;
use crate::qwen4exp::vision_weights::VisionWeights as Qwen4VisionWeights;
use crate::tensor::{DType, Tensor};

/// Rotary base for the Qwen4 vision tower's 2-D rotary embeddings (matches
/// `src/qwen4exp/vision.rs`).
const QWEN4_VISION_ROPE_THETA: f32 = 10_000.0;

/// LayerNorm epsilon used throughout the Qwen4 vision tower (`nn.LayerNorm`).
const QWEN4_VISION_LAYERNORM_EPS: f32 = 1e-6;

/// Multimodal tower attached to a loaded `GraphModel`.
///
/// The `None` variant represents a text-only checkpoint (or one loaded with
/// `--vision off`), imposing zero memory overhead on text execution paths.
#[derive(Default)]
pub(crate) enum MultimodalTower {
    /// No vision or audio tower is loaded.
    #[default]
    None,
    /// Resident BF16 Qwen4 vision tower and its configuration.
    Qwen4 {
        cfg: Qwen4VisionConfig,
        weights: Box<Qwen4VisionWeights>,
    },
    /// Companion Gemma 4 `mmproj` GGUF carrying optional `gemma4v` vision and
    /// `gemma4a` audio encoders.
    Gemma4 {
        mmproj: Box<MmProj>,
    },
    /// Companion Muse Glimmer `mmproj` GGUF vision encoder.
    Glimmer {
        vision: Box<GlimmerVision>,
    },
    /// Companion Inkling 2 (`inkling2v`) `mmproj` GGUF vision encoder.
    Inkling2 {
        vision: Box<Inkling2Vision>,
    },
}

/// Lazily allocated per-tower encoder scratch buffers.
///
/// All fields start as `None`, so text-only workloads allocate zero VRAM.
/// Buffers grow on demand the first time an image or audio clip is encoded.
#[derive(Default)]
pub(crate) struct MultimodalScratch {
    qwen4: Option<Qwen4VisionScratch>,
    gemma4_vision: Option<VisionScratch>,
    gemma4_audio: Option<AudioScratch>,
}

impl MultimodalScratch {
    /// Creates an empty scratch container that allocates no GPU memory until
    /// an encoder is invoked.
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

impl MultimodalTower {
    /// Returns whether any multimodal tower is attached.
    pub(crate) fn is_loaded(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns the loaded vision tower summary for startup logging and
    /// `Prefill::vision_tower`, or `None` when no vision encoder is loaded.
    pub(crate) fn vision_tower(&self) -> Option<VisionTower> {
        match self {
            Self::None => None,
            Self::Qwen4 { cfg, weights } => {
                Some(VisionTower::Loaded { bytes: weights.bytes(), blocks: cfg.depth })
            }
            Self::Gemma4 { mmproj } => {
                let vcfg = mmproj.cfg.vision.as_ref()?;
                let bytes = mmproj.weight_buffers().iter().map(|b| b.length()).sum();
                Some(VisionTower::Loaded { bytes, blocks: vcfg.n_layer })
            }
            Self::Glimmer { vision } => {
                let bytes = vision.weight_buffers().iter().map(|b| b.length()).sum();
                Some(VisionTower::Loaded { bytes, blocks: vision.cfg.n_layer })
            }
            Self::Inkling2 { vision } => {
                Some(VisionTower::Loaded { bytes: vision.bytes, blocks: vision.cfg.n_layer })
            }
        }
    }

    /// Returns the loaded audio tower summary for startup logging and
    /// `Prefill::audio_tower`, or `None` when no audio encoder is loaded.
    ///
    /// When a Gemma 4 `mmproj` carries both vision and audio encoders, its
    /// shared mapped buffers are counted on [`Self::vision_tower`] and this
    /// method reports `0` bytes to avoid double counting.
    pub(crate) fn audio_tower(&self) -> Option<VisionTower> {
        match self {
            Self::Gemma4 { mmproj } => {
                let acfg = mmproj.cfg.audio.as_ref()?;
                let bytes = if mmproj.cfg.vision.is_some() {
                    0
                } else {
                    mmproj.weight_buffers().iter().map(|b| b.length()).sum()
                };
                Some(VisionTower::Loaded { bytes, blocks: acfg.n_layer })
            }
            Self::None | Self::Qwen4 { .. } | Self::Glimmer { .. } | Self::Inkling2 { .. } => None,
        }
    }

    /// Returns whether this tower provides a vision encoder whose spans use
    /// non-causal sliding-window attention on supporting text backbones.
    ///
    /// For Gemma 4, callers combine this with `cfg.vision_non_causal()` (true
    /// on 26B-A4B and 31B, false on E4B and E2B).
    pub(crate) fn has_non_causal_vision(&self) -> bool {
        match self {
            Self::Gemma4 { mmproj } => mmproj.vision.is_some(),
            Self::None | Self::Qwen4 { .. } | Self::Glimmer { .. } | Self::Inkling2 { .. } => false,
        }
    }

    /// Returns whether the attached tower disables disk session persistence.
    ///
    /// Matches each backend's exact persistence semantics: Gemma 4 and Inkling
    /// 2 disable persistence when a multimodal tower is attached, whereas
    /// Glimmer and Qwen4 keep persistence enabled.
    pub(crate) fn disables_persistence(&self) -> bool {
        matches!(self, Self::Gemma4 { .. } | Self::Inkling2 { .. })
    }

    /// Returns kernel-side ANE memory held by the tower outside Vulkan's
    /// `current_allocated()`.
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        match self {
            Self::Glimmer { vision } => vision.ane_non_vulkan_bytes(),
            Self::Inkling2 { vision } => vision.ane_non_vulkan_bytes(),
            Self::None | Self::Qwen4 { .. } | Self::Gemma4 { .. } => 0,
        }
    }

    /// Returns owned handles to the GPU weight buffers held by this tower, for
    /// memory pinning (`--pin-weights`).
    ///
    /// Note that `Inkling2Vision` currently keeps its `Mapped` handle private,
    /// so the `Inkling2` variant returns an empty vector until that type
    /// exposes its buffers.
    pub(crate) fn weight_buffers(&self) -> Vec<Buffer> {
        match self {
            Self::None | Self::Inkling2 { .. } => Vec::new(),
            Self::Qwen4 { weights, .. } => qwen4_weight_buffers(weights),
            Self::Gemma4 { mmproj } => mmproj.weight_buffers(),
            Self::Glimmer { vision } => vision.weight_buffers().to_vec(),
        }
    }

    /// Drops auto-enabled ANE vision programs when fitting a tight memory
    /// limit, returning `true` if any programs were released.
    pub(crate) fn drop_auto_ane(&mut self) -> bool {
        match self {
            Self::Glimmer { vision } if vision.has_auto_ane() => {
                vision.drop_ane();
                true
            }
            _ => false,
        }
    }

    /// Runs a patch-grid vision encoder over preprocessed float32 patch rows
    /// (`[grid_h * grid_w, patch_dim]`).
    ///
    /// Qwen4 returns an owned BF16 `[grid_h * grid_w / 4, out_hidden_size]`
    /// tensor; Inkling 2 returns an F32 `[grid_h * grid_w / 4, text_hidden]`
    /// tensor. Gemma 4 and Glimmer use [`Self::encode_media`] instead.
    pub(crate) fn encode_image(
        &self,
        ctx: &MetalContext,
        scratch: &mut MultimodalScratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen4 { cfg, weights } => run_qwen4_vision_forward(
                ctx,
                cfg,
                weights,
                &mut scratch.qwen4,
                pixels,
                grid_h,
                grid_w,
            ),
            Self::Inkling2 { vision } => vision.encode(ctx, pixels, grid_h, grid_w),
            Self::Gemma4 { .. } | Self::Glimmer { .. } => {
                bail!("this multimodal tower uses encode_media rather than encode_image")
            }
            Self::None => bail!("this model has no vision tower loaded"),
        }
    }

    /// Encodes uncached multimodal items (images and/or audio clips) whose
    /// prompt spans extend past `reused`, returning `(span, f32_embeds)` pairs
    /// sorted by `span.start`.
    pub(crate) fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut MultimodalScratch,
        media: &[PreparedMedia],
        reused: usize,
    ) -> Result<Vec<(MediaSpan, Vec<f32>)>> {
        let uncached: Vec<&PreparedMedia> = media
            .iter()
            .filter(|item| item.spans.iter().any(|sp| sp.end() > reused))
            .collect();
        if uncached.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::Gemma4 { mmproj } => encode_gemma4_media(ctx, mmproj, scratch, &uncached),
            Self::Glimmer { vision } => encode_glimmer_media(ctx, vision, &uncached),
            Self::Qwen4 { .. } | Self::Inkling2 { .. } => {
                bail!("this multimodal tower uses encode_image rather than encode_media")
            }
            Self::None => bail!("this model has no multimodal towers loaded"),
        }
    }
}

/// A prefill chunk's share of a Qwen4 vision input: the position rows its
/// kernels read (`U32 [rows, 3]`, row `i` for sequence index `base + i`) and
/// the images whose rows may fall into the chunk.
pub(crate) struct PrefillVision<'p> {
    pub(crate) positions: Tensor,
    pub(crate) base: usize,
    pub(crate) images: &'p [ImageEmbeds<'p>],
}

impl PrefillVision<'_> {
    /// Returns the 3-axis rotary position descriptor for this prefill chunk.
    pub(crate) fn rope(&self) -> Rope<'_> {
        Rope::Rows { positions: &self.positions, base: self.base }
    }
}

/// Soft-token or vision rows replacing the embedding rows of one batch: the
/// batch row the run starts at and a `[rows, hidden]` BF16 view of the merged
/// rows.
pub(crate) struct RowOverride {
    pub(crate) row: usize,
    pub(crate) rows: Tensor,
}

/// Returns every image span overlapping token range `first..first + rows`,
/// clipped to that range. Empty for a batch without placeholders.
pub(crate) fn row_overrides(
    images: &[ImageEmbeds<'_>],
    first: usize,
    rows: usize,
    h: usize,
) -> Result<Vec<RowOverride>> {
    let mut out = Vec::new();
    for image in images {
        let a = image.span.start.max(first);
        let b = image.span.end().min(first + rows);
        if a >= b {
            continue;
        }
        ensure!(
            image.rows.shape() == [image.span.len, h] && image.rows.dtype() == DType::BF16,
            "image rows are {:?} {:?}, the span at {} needs bf16 [{}, {h}]",
            image.rows.shape(),
            image.rows.dtype(),
            image.span.start,
            image.span.len
        );
        out.push(RowOverride {
            row: a - first,
            rows: image.rows.view((a - image.span.start) * h, &[b - a, h])?,
        });
    }
    Ok(out)
}

/// Copies each override's merged BF16 rows into the gathered token embeddings
/// `x` (`[rows, h]` BF16).
pub(crate) fn override_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    overrides: &[RowOverride],
    h: usize,
) -> Result<()> {
    for o in overrides {
        copy_words(ctx, pass, &o.rows, &x.view(o.row * h, o.rows.shape())?)?;
    }
    Ok(())
}

/// Collects deduplicated GPU buffer handles covering every tensor in a Qwen4
/// vision tower.
fn qwen4_weight_buffers(w: &Qwen4VisionWeights) -> Vec<Buffer> {
    let mut out: Vec<Buffer> = Vec::new();
    let mut push = |t: &Tensor| {
        let buf = t.shared_buffer();
        if !out.iter().any(|existing| Rc::ptr_eq(existing, &buf)) {
            out.push(buf);
        }
    };
    push(&w.patch_proj_w);
    push(&w.patch_proj_b);
    push(&w.pos_embed);
    for b in &w.blocks {
        push(&b.norm1_w);
        push(&b.norm1_b);
        push(&b.qkv_w);
        push(&b.qkv_b);
        push(&b.proj_w);
        push(&b.proj_b);
        push(&b.norm2_w);
        push(&b.norm2_b);
        push(&b.fc1_w);
        push(&b.fc1_b);
        push(&b.fc2_w);
        push(&b.fc2_b);
    }
    push(&w.merger_norm_w);
    push(&w.merger_norm_b);
    push(&w.merger_fc1_w);
    push(&w.merger_fc1_b);
    push(&w.merger_fc2_w);
    push(&w.merger_fc2_b);
    out
}

/// Lazily allocated Qwen4 vision-tower intermediates for up to `capacity`
/// patches. Mirrors `src/qwen4exp/vision.rs::VisionScratch`.
struct Qwen4VisionScratch {
    capacity: usize,
    pixels: Tensor,
    x: Tensor,
    h: Tensor,
    qkv: Tensor,
    attn: Tensor,
    tmp: Tensor,
    mlp: Tensor,
    merged: Tensor,
}

impl Qwen4VisionScratch {
    fn new(ctx: &MetalContext, v: &Qwen4VisionConfig, capacity: usize) -> Result<Self> {
        let (h, i) = (v.hidden_size, v.intermediate_size);
        ensure!(h <= i, "the merger intermediate does not fit the MLP scratch");
        let z = |shape: &[usize]| Tensor::zeros(ctx, shape, DType::BF16);
        Ok(Self {
            capacity,
            pixels: z(&[capacity, v.patch_dim()])?,
            x: z(&[capacity, h])?,
            h: z(&[capacity, h])?,
            qkv: z(&[capacity, 3 * h])?,
            attn: z(&[capacity, h])?,
            tmp: z(&[capacity, h])?,
            mlp: z(&[capacity, i])?,
            merged: z(&[capacity / 4, v.out_hidden_size])?,
        })
    }

    fn ensure(
        ctx: &MetalContext,
        slot: &mut Option<Self>,
        v: &Qwen4VisionConfig,
        n: usize,
    ) -> Result<()> {
        let have = slot.as_ref().map_or(0, |s| s.capacity);
        if have < n {
            *slot = None;
            *slot = Some(Self::new(ctx, v, n.div_ceil(4) * 4)?);
        }
        Ok(())
    }
}

/// Runs the Qwen4 vision tower over preprocessed float32 patch rows and
/// returns an owned BF16 `[grid_h * grid_w / 4, out_hidden_size]` tensor.
fn run_qwen4_vision_forward(
    ctx: &MetalContext,
    config: &Qwen4VisionConfig,
    weights: &Qwen4VisionWeights,
    scratch: &mut Option<Qwen4VisionScratch>,
    pixels: &[f32],
    gh: usize,
    gw: usize,
) -> Result<Tensor> {
    let v = config;
    ensure!(
        v.head_dim() == ATTN_D,
        "vision head dim {} is not the compiled attention head dim {ATTN_D}",
        v.head_dim()
    );
    let (hid, patch_dim, heads) = (v.hidden_size, v.patch_dim(), v.num_heads);
    let merge = v.spatial_merge_size * v.spatial_merge_size;
    let n = gh * gw;
    ensure!(
        gh >= 2 && gw >= 2 && gh.is_multiple_of(2) && gw.is_multiple_of(2),
        "grid ({gh}, {gw}) is not made of 2 x 2 merge blocks"
    );
    ensure!(
        pixels.len() == n * patch_dim,
        "pixel_values has {} elements, grid ({gh}, {gw}) x {patch_dim} needs {}",
        pixels.len(),
        n * patch_dim
    );
    let scale = (v.head_dim() as f32).powf(-0.5);
    let merge_dim = v.merge_dim();
    let out_hidden = v.out_hidden_size;
    Qwen4VisionScratch::ensure(ctx, scratch, config, n)?;
    let s = scratch.as_ref().context("vision scratch missing after allocation")?;
    let w = weights;

    let px = s.pixels.view(0, &[n, patch_dim])?;
    let x = s.x.view(0, &[n, hid])?;
    let h = s.h.view(0, &[n, hid])?;
    let qkv = s.qkv.view(0, &[n, 3 * hid])?;
    let attn = s.attn.view(0, &[n, hid])?;
    let tmp = s.tmp.view(0, &[n, hid])?;
    let mlp = s.mlp.view(0, &[n, v.intermediate_size])?;
    let h4 = s.h.view(0, &[n / merge, merge_dim])?;
    let mlp4 = s.mlp.view(0, &[n / merge, merge_dim])?;
    let merged = s.merged.view(0, &[n / merge, out_hidden])?;

    let cast: Vec<bf16> = pixels.iter().map(|&p| bf16::from_f32(p)).collect();
    px.write_bytes(bytemuck::cast_slice(&cast))?;

    let pass = ctx.begin()?;
    pass.set_label("vision");
    gemm_bf16_nt_bias(ctx, &pass, &px, &w.patch_proj_w, &w.patch_proj_b, &x)?;
    patch_pos_embed_bf16(ctx, &pass, &x, &w.pos_embed, gh, gw)?;
    for b in &w.blocks {
        layernorm_bf16(ctx, &pass, &x, &b.norm1_w, &b.norm1_b, &h, QWEN4_VISION_LAYERNORM_EPS)?;
        gemm_bf16_nt_bias(ctx, &pass, &h, &b.qkv_w, &b.qkv_b, &qkv)?;
        qkv_rope_2d_bf16(ctx, &pass, &qkv, heads, gh, gw, QWEN4_VISION_ROPE_THETA)?;
        attention_full_bf16(ctx, &pass, &qkv, &attn, heads, scale)?;
        gemm_bf16_nt_bias(ctx, &pass, &attn, &b.proj_w, &b.proj_b, &tmp)?;
        add_bf16(ctx, &pass, &x, &tmp, &x)?;
        layernorm_bf16(ctx, &pass, &x, &b.norm2_w, &b.norm2_b, &h, QWEN4_VISION_LAYERNORM_EPS)?;
        gemm_bf16_nt_bias(ctx, &pass, &h, &b.fc1_w, &b.fc1_b, &mlp)?;
        gelu_bf16(ctx, &pass, &mlp, Gelu::Tanh)?;
        gemm_bf16_nt_bias(ctx, &pass, &mlp, &b.fc2_w, &b.fc2_b, &tmp)?;
        add_bf16(ctx, &pass, &x, &tmp, &x)?;
    }
    layernorm_bf16(
        ctx,
        &pass,
        &x,
        &w.merger_norm_w,
        &w.merger_norm_b,
        &h,
        QWEN4_VISION_LAYERNORM_EPS,
    )?;
    gemm_bf16_nt_bias(ctx, &pass, &h4, &w.merger_fc1_w, &w.merger_fc1_b, &mlp4)?;
    gelu_bf16(ctx, &pass, &mlp4, Gelu::Erf)?;
    gemm_bf16_nt_bias(ctx, &pass, &mlp4, &w.merger_fc2_w, &w.merger_fc2_b, &merged)?;
    pass.commit()?.wait_retain()?;

    let shape = [n / merge, out_hidden];
    ensure!(
        merged.shape() == shape,
        "the tower produced {:?} rows for a ({gh}, {gw}) grid, expected {shape:?}",
        merged.shape()
    );
    Tensor::from_bytes(ctx, merged.raw_bytes(), &shape, DType::BF16)
}

/// Encodes Gemma 4 image inputs as a single packed batch through `gemma4v`.
fn encode_gemma4_vision(
    ctx: &MetalContext,
    mmproj: &MmProj,
    scratch: &mut Option<VisionScratch>,
    inputs: &[&EmbeddingVisionInput],
) -> Result<(Vec<f32>, usize)> {
    let vcfg = mmproj.cfg.vision.as_ref().context("loaded mmproj has no vision encoder")?;
    let tower = mmproj.vision.as_ref().context("loaded mmproj has no vision encoder")?;
    let v_sc = match scratch {
        Some(s) => s,
        None => scratch.insert(tower.new_scratch(ctx, MAX_VISION_PATCHES.min(4096))?),
    };
    let embeds = tower.encode_batch(ctx, v_sc, inputs)?;
    Ok((embeds, vcfg.proj_dim))
}

/// Encodes one Gemma 4 log-mel audio chunk through `gemma4a`.
fn encode_gemma4_audio(
    ctx: &MetalContext,
    mmproj: &MmProj,
    scratch: &mut Option<AudioScratch>,
    chunk: &AudioMelChunk,
) -> Result<(Vec<f32>, usize)> {
    let acfg = mmproj.cfg.audio.as_ref().context("loaded mmproj has no audio encoder")?;
    let tower = mmproj.audio.as_ref().context("loaded mmproj has no audio encoder")?;
    let a_sc = match scratch {
        Some(s) => s,
        None => scratch.insert(tower.new_scratch(ctx, DEFAULT_AUDIO_MAX_FRAMES)?),
    };
    let embeds = tower.encode_chunk(ctx, a_sc, chunk)?;
    Ok((embeds, acfg.proj_dim))
}

/// Encodes uncached Gemma 4 multimodal items (images and/or audio clips) into
/// `(span, f32_embeds)` pairs sorted by `span.start`.
fn encode_gemma4_media(
    ctx: &MetalContext,
    mmproj: &MmProj,
    scratch: &mut MultimodalScratch,
    media: &[&PreparedMedia],
) -> Result<Vec<(MediaSpan, Vec<f32>)>> {
    let mut out: Vec<(MediaSpan, Vec<f32>)> = Vec::new();
    let mut img_indices: Vec<usize> = Vec::new();
    let mut img_refs: Vec<&EmbeddingVisionInput> = Vec::new();
    for (idx, item) in media.iter().enumerate() {
        if let MediaPayload::Image(v) = &item.payload {
            img_indices.push(idx);
            img_refs.push(v);
        }
    }
    if !img_refs.is_empty() {
        let (all_embs, h) =
            encode_gemma4_vision(ctx, mmproj, &mut scratch.gemma4_vision, &img_refs)?;
        let mut off = 0usize;
        for idx in img_indices {
            let span = *media[idx]
                .spans
                .first()
                .with_context(|| format!("image media item {idx} has no span"))?;
            let len = span.len.checked_mul(h).context("vision embedding length overflow")?;
            let end = off.checked_add(len).context("vision embedding offset overflow")?;
            ensure!(
                end <= all_embs.len(),
                "vision encoder output truncated ({off} + {len} > {})",
                all_embs.len()
            );
            out.push((span, all_embs[off..end].to_vec()));
            off = end;
        }
    }
    for item in media {
        if let MediaPayload::Audio(chunks) = &item.payload {
            ensure!(
                chunks.len() == item.spans.len(),
                "audio chunk count ({}) != span count ({})",
                chunks.len(),
                item.spans.len()
            );
            for (chunk, &span) in chunks.iter().zip(&item.spans) {
                let (emb, h) =
                    encode_gemma4_audio(ctx, mmproj, &mut scratch.gemma4_audio, chunk)?;
                ensure!(
                    emb.len() == span.len * h,
                    "audio encoder output len {} != {} * {h}",
                    emb.len(),
                    span.len
                );
                out.push((span, emb));
            }
        }
    }
    out.sort_by_key(|(sp, _)| sp.start);
    Ok(out)
}

/// Encodes uncached Muse Glimmer images into `(span, f32_embeds)` pairs sorted
/// by `span.start`.
fn encode_glimmer_media(
    ctx: &MetalContext,
    vision: &GlimmerVision,
    media: &[&PreparedMedia],
) -> Result<Vec<(MediaSpan, Vec<f32>)>> {
    let h = vision.cfg.proj_dim;
    let mut out = Vec::new();
    for item in media {
        match &item.payload {
            MediaPayload::Image(v) => {
                ensure!(
                    item.spans.len() == 1,
                    "expected 1 span for Glimmer image, got {}",
                    item.spans.len()
                );
                let span = item.spans[0];
                let embs = vision.encode(ctx, v)?;
                ensure!(
                    embs.len() == span.len * h,
                    "Glimmer vision output len {} != {} * {h}",
                    embs.len(),
                    span.len
                );
                out.push((span, embs));
            }
            MediaPayload::Audio(_) => {
                bail!("audio input is not supported by Glimmer");
            }
        }
    }
    out.sort_by_key(|(sp, _)| sp.start);
    Ok(out)
}
