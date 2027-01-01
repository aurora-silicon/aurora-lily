//! Unified multimodal tower attachment and scratch management for `GraphModel`.
//!
//! Consolidates Qwen4 vision (with 3-axis M-RoPE row overrides), Gemma 4
//! `mmproj` (vision + audio encoders), Muse Glimmer `GlimmerVision`, and
//! Inkling 2 `Inkling2Vision` behind one lazily-allocated surface so text-only
//! workloads allocate zero extra VRAM and `src/graph_ir/engine.rs` needs no
//! per-model multimodal boilerplate.

use std::rc::Rc;

use anyhow::{Context as _, Result, bail, ensure};

use crate::embeddinggemma2::audio::{AudioScratch, DEFAULT_AUDIO_MAX_FRAMES};
use crate::embeddinggemma2::media::{
    AudioMelChunk, VisionInput as EmbeddingVisionInput,
};
use crate::embeddinggemma2::multimodal::MmProj;
use crate::embeddinggemma2::vision::{
    MAX_VISION_PATCHES, VisionScratch, largest_pass_patches,
};
use crate::engine::VisionTower;
use crate::engine::media::{ImageEmbeds, MediaPayload, MediaSpan, PreparedMedia};
use crate::glimmer::vision::GlimmerVision;
use crate::inkling2::vision::Inkling2Vision;
use crate::kernels::Rope;
use crate::kernels::elementwise::copy_words;
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::qwen4exp::config::VisionConfig as Qwen4VisionConfig;
use crate::qwen4exp::vision::{
    VisionScratch as Qwen4VisionScratch, forward_with as qwen4_vision_forward_with,
};
use crate::qwen4exp::vision_weights::{
    VisionLinearWeight as Qwen4VisionLinearWeight, VisionWeights as Qwen4VisionWeights,
};
use crate::tensor::{DType, Tensor};

/// Multimodal tower attached to a loaded `GraphModel`.
///
/// The `None` variant represents a text-only checkpoint (or one loaded with
/// `--vision off`), imposing zero memory overhead on text execution paths.
#[derive(Default)]
pub(crate) enum MultimodalTower {
    /// No vision or audio tower is loaded.
    #[default]
    None,
    /// Resident BF16 or MLX affine-quantized Qwen4 vision tower and its
    /// configuration.
    Qwen4 { cfg: Qwen4VisionConfig, weights: Box<Qwen4VisionWeights> },
    /// Companion Gemma 4 `mmproj` GGUF carrying optional `gemma4v` vision and
    /// `gemma4a` audio encoders.
    Gemma4 { mmproj: Box<MmProj> },
    /// Companion Muse Glimmer `mmproj` GGUF vision encoder.
    Glimmer { vision: Box<GlimmerVision> },
    /// Companion Inkling 2 (`inkling2v`) `mmproj` GGUF vision encoder.
    Inkling2 { vision: Box<Inkling2Vision> },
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
            Self::Inkling2 { vision } => Some(VisionTower::Loaded {
                bytes: vision.bytes,
                blocks: vision.cfg.n_layer,
            }),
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
            Self::None
            | Self::Qwen4 { .. }
            | Self::Glimmer { .. }
            | Self::Inkling2 { .. } => None,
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
            Self::None
            | Self::Qwen4 { .. }
            | Self::Glimmer { .. }
            | Self::Inkling2 { .. } => false,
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
            Self::Inkling2 { vision } if vision.has_auto_ane() => {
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
                bail!(
                    "this multimodal tower uses encode_media rather than encode_image"
                )
            }
            Self::None => bail!("this model has no vision tower loaded"),
        }
    }

    /// Encodes uncached multimodal items (images and/or audio clips) whose
    /// prompt spans extend past `reused`, returning `(span, f32_embeds)` pairs
    /// sorted by `span.start`.
    ///
    /// Gemma 4 keeps its encoder scratch in `scratch` for the next call when
    /// `keep_scratch` is set. Otherwise the vision scratch is sized to these
    /// images and all of it is freed before this returns, also on an error.
    pub(crate) fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut MultimodalScratch,
        media: &[PreparedMedia],
        reused: usize,
        keep_scratch: bool,
    ) -> Result<Vec<(MediaSpan, Vec<f32>)>> {
        let uncached: Vec<&PreparedMedia> = media
            .iter()
            .filter(|item| item.spans.iter().any(|sp| sp.end() > reused))
            .collect();
        if uncached.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::Gemma4 { mmproj } => {
                let out =
                    encode_gemma4_media(ctx, mmproj, scratch, &uncached, keep_scratch);
                if !keep_scratch {
                    // Both encoders wait for their passes and copy the rows out.
                    *scratch = MultimodalScratch::new();
                }
                out
            }
            Self::Glimmer { vision } => encode_glimmer_media(ctx, vision, &uncached),
            Self::Qwen4 { .. } | Self::Inkling2 { .. } => {
                bail!(
                    "this multimodal tower uses encode_image rather than encode_media"
                )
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
            image.rows.shape() == [image.span.len, h]
                && image.rows.dtype() == DType::BF16,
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
/// vision tower (including `codes`, `scales`, and `biases` for MLX
/// affine-quantized linear weights).
fn qwen4_weight_buffers(w: &Qwen4VisionWeights) -> Vec<Buffer> {
    fn push(out: &mut Vec<Buffer>, t: &Tensor) {
        let buf = t.shared_buffer();
        if !out.iter().any(|existing| Rc::ptr_eq(existing, &buf)) {
            out.push(buf);
        }
    }
    fn push_linear(out: &mut Vec<Buffer>, lw: &Qwen4VisionLinearWeight) {
        match lw {
            Qwen4VisionLinearWeight::Bf16(t) => push(out, t),
            Qwen4VisionLinearWeight::Affine(q) => {
                push(out, &q.codes);
                push(out, &q.scales);
                push(out, &q.biases);
            }
        }
    }
    let mut out: Vec<Buffer> = Vec::new();
    push(&mut out, &w.patch_proj_w);
    push(&mut out, &w.patch_proj_b);
    push(&mut out, &w.pos_embed);
    for b in &w.blocks {
        push(&mut out, &b.norm1_w);
        push(&mut out, &b.norm1_b);
        push_linear(&mut out, &b.qkv_w);
        push(&mut out, &b.qkv_b);
        push_linear(&mut out, &b.proj_w);
        push(&mut out, &b.proj_b);
        push(&mut out, &b.norm2_w);
        push(&mut out, &b.norm2_b);
        push_linear(&mut out, &b.fc1_w);
        push(&mut out, &b.fc1_b);
        push_linear(&mut out, &b.fc2_w);
        push(&mut out, &b.fc2_b);
    }
    push(&mut out, &w.merger_norm_w);
    push(&mut out, &w.merger_norm_b);
    push_linear(&mut out, &w.merger_fc1_w);
    push(&mut out, &w.merger_fc1_b);
    push_linear(&mut out, &w.merger_fc2_w);
    push(&mut out, &w.merger_fc2_b);
    out
}

/// Runs the Qwen4 vision tower over preprocessed float32 patch rows via
/// `qwen4exp::vision::forward_with` (covering both BF16 and MLX affine-quantized
/// checkpoints with the full fused GPU pipeline) and returns an owned BF16
/// `[grid_h * grid_w / 4, out_hidden_size]` tensor.
fn run_qwen4_vision_forward(
    ctx: &MetalContext,
    config: &Qwen4VisionConfig,
    weights: &Qwen4VisionWeights,
    scratch: &mut Option<Qwen4VisionScratch>,
    pixels: &[f32],
    gh: usize,
    gw: usize,
) -> Result<Tensor> {
    let out = qwen4_vision_forward_with(
        ctx,
        config,
        weights,
        scratch,
        pixels,
        gh,
        gw,
        config.depth,
    )?;
    let merge = config.spatial_merge_size * config.spatial_merge_size;
    let shape = [(gh * gw) / merge, config.out_hidden_size];
    ensure!(
        out.merged.shape() == shape,
        "the tower produced {:?} rows for a ({gh}, {gw}) grid, expected {shape:?}",
        out.merged.shape()
    );
    Tensor::from_bytes(ctx, out.merged.raw_bytes(), &shape, DType::BF16)
}

/// Encodes Gemma 4 image inputs as a single packed batch through `gemma4v`.
fn encode_gemma4_vision(
    ctx: &MetalContext,
    mmproj: &MmProj,
    scratch: &mut Option<VisionScratch>,
    inputs: &[&EmbeddingVisionInput],
    keep_scratch: bool,
) -> Result<(Vec<f32>, usize)> {
    let vcfg =
        mmproj.cfg.vision.as_ref().context("loaded mmproj has no vision encoder")?;
    let tower =
        mmproj.vision.as_ref().context("loaded mmproj has no vision encoder")?;
    let v_sc = match scratch {
        Some(s) => s,
        None => {
            let patches = if keep_scratch {
                MAX_VISION_PATCHES.min(4096)
            } else {
                largest_pass_patches(inputs, ctx.matrix_units())
            };
            scratch.insert(tower.new_scratch(ctx, patches)?)
        }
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
    let acfg =
        mmproj.cfg.audio.as_ref().context("loaded mmproj has no audio encoder")?;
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
    keep_scratch: bool,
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
        let (all_embs, h) = encode_gemma4_vision(
            ctx,
            mmproj,
            &mut scratch.gemma4_vision,
            &img_refs,
            keep_scratch,
        )?;
        let mut off = 0usize;
        for idx in img_indices {
            let span = *media[idx]
                .spans
                .first()
                .with_context(|| format!("image media item {idx} has no span"))?;
            let len =
                span.len.checked_mul(h).context("vision embedding length overflow")?;
            let end =
                off.checked_add(len).context("vision embedding offset overflow")?;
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

#[cfg(test)]
#[path = "../../tests/unit/graph_ir/vision_scratch.rs"]
mod tests;
