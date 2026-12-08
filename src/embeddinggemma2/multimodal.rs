//! Combined multimodal projector (`mmproj`) and sequence assembly for
//! EmbeddingGemma 2 across text, images, audio, and video.

use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::audio::{AudioScratch, AudioTower, DEFAULT_AUDIO_MAX_FRAMES};
use super::config::Config;
use super::media::{
    AudioMelChunk, DecodedVideo, VisionInput, format_video_timestamp,
    sscp_output_frames,
};
use super::mmproj::MmProjConfig;
use super::model::{MAX_PACK_TOKENS, Scratch};
use super::tokenizer::EmbeddingTokenizer;
use super::vision::{MAX_VISION_PATCHES, VisionScratch, VisionTower};
use crate::gguf::Gguf;
use crate::glm53::model::Mapped;
use crate::metal::{Buffer, MetalContext};

/// Loaded `gemma4v` / `gemma4a` projector towers on GPU.
pub struct MmProj {
    pub cfg: MmProjConfig,
    pub vision: Option<VisionTower>,
    pub audio: Option<AudioTower>,
    mapped: Option<Mapped>,
}

/// One ordered piece of a multimodal embedding input sequence.
#[derive(Clone, Debug)]
pub enum MultimodalPart {
    Text(String),
    Image(VisionInput),
    Audio(Vec<AudioMelChunk>),
    Video { decoded: DecodedVideo, add_timestamps: bool },
}

/// Complete multimodal input sequence consisting of ordered parts.
#[derive(Clone, Debug)]
pub struct MultimodalInput {
    pub parts: Vec<MultimodalPart>,
}

/// Combined reusable scratch workspace for text backbone + vision/audio towers.
pub struct MultimodalScratch {
    pub text: Scratch,
    pub vision: Option<VisionScratch>,
    pub audio: Option<AudioScratch>,
}

impl MultimodalScratch {
    pub fn new(
        ctx: &MetalContext,
        cfg: &Config,
        mm: Option<&MmProj>,
        max_tokens: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let vision = match mm.and_then(|m| m.vision.as_ref()) {
            Some(v) => Some(v.new_scratch(ctx, MAX_VISION_PATCHES.min(4096))?),
            None => None,
        };
        let audio = match mm.and_then(|m| m.audio.as_ref()) {
            Some(a) => Some(a.new_scratch(ctx, DEFAULT_AUDIO_MAX_FRAMES)?),
            None => None,
        };
        Ok(Self {
            text: Scratch::new(
                ctx,
                cfg,
                max_tokens.clamp(256, MAX_PACK_TOKENS),
                max_batch,
            )?,
            vision,
            audio,
        })
    }
}

impl MmProj {
    pub fn load(ctx: &MetalContext, path: &Path, text_hidden: usize) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let cfg = MmProjConfig::from_gguf(&gguf, text_hidden)?;
        cfg.validate_gguf(&gguf)?;
        let mapped = Mapped::map(ctx, &gguf)?;
        let vision = match &cfg.vision {
            Some(vcfg) => Some(VisionTower::load(ctx, &gguf, &mapped, vcfg.clone())?),
            None => None,
        };
        let audio = match &cfg.audio {
            Some(acfg) => Some(AudioTower::load(ctx, &gguf, &mapped, acfg.clone())?),
            None => None,
        };
        Ok(Self { cfg, vision, audio, mapped: Some(mapped) })
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        cfg: MmProjConfig,
        vision: Option<VisionTower>,
        audio: Option<AudioTower>,
    ) -> Self {
        Self { cfg, vision, audio, mapped: None }
    }

    pub fn prewarm(&self, ctx: &MetalContext) -> Result<()> {
        if let Some(v) = &self.vision {
            v.prewarm(ctx)?;
        }
        if let Some(a) = &self.audio {
            a.prewarm(ctx)?;
        }
        Ok(())
    }

    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let mut out = self.mapped.as_ref().map_or_else(Vec::new, |m| m.buffers.clone());
        if let Some(v) = &self.vision {
            out.extend(v.weight_buffers());
        }
        if let Some(a) = &self.audio {
            out.extend(a.weight_buffers());
        }
        out
    }
}

#[derive(Default)]
pub(crate) struct AssembledSequence {
    pub tokens: Vec<u32>,
    /// Flat F32 soft tokens `[soft_rows.len(), H]` in sequence order.
    pub soft_tokens: Vec<f32>,
    /// Within-sequence token indices corresponding to each row in `soft_tokens`.
    pub soft_rows: Vec<u32>,
}

/// Returns the exact token count [`assemble_multimodal_sequences`] produces for
/// `input` (including `bos`, multimodal start/end wrappers, soft-token placeholders,
/// optional video timestamps, and `eos`) without touching the GPU.
pub fn count_multimodal_tokens(
    tok: &EmbeddingTokenizer,
    input: &MultimodalInput,
) -> Result<usize> {
    let mut len = usize::from(tok.add_bos());
    let mut last_tok = tok.add_bos().then_some(tok.bos());
    let mmt = tok.mm_tokens();
    let add_text =
        |s: &str, len: &mut usize, last_tok: &mut Option<u32>| -> Result<()> {
            let ids = tok.encode_raw(s)?;
            if let Some(&last) = ids.last() {
                *len += ids.len();
                *last_tok = Some(last);
            }
            Ok(())
        };
    let add_audio = |chunk: &AudioMelChunk,
                     len: &mut usize,
                     last_tok: &mut Option<u32>|
     -> Result<()> {
        let n_soft = chunk.n_out_tokens.min(sscp_output_frames(chunk.n_frames));
        ensure!(n_soft > 0, "audio chunk has 0 output tokens");
        *len += 2 + n_soft;
        *last_tok = Some(mmt.eoa);
        Ok(())
    };
    for part in &input.parts {
        match part {
            MultimodalPart::Text(text) => add_text(text, &mut len, &mut last_tok)?,
            MultimodalPart::Image(v) => {
                len += 2 + v.soft_tokens;
                last_tok = Some(mmt.eoi);
            }
            MultimodalPart::Audio(chunks) => {
                ensure!(!chunks.is_empty(), "audio part has 0 chunks");
                for chunk in chunks {
                    add_audio(chunk, &mut len, &mut last_tok)?;
                }
            }
            MultimodalPart::Video { decoded, add_timestamps } => {
                ensure!(!decoded.frames.is_empty(), "video has 0 frames");
                for (fi, f) in decoded.frames.iter().enumerate() {
                    if *add_timestamps {
                        if fi > 0 {
                            add_text(" ", &mut len, &mut last_tok)?;
                        }
                        let ts =
                            decoded.frame_timestamps_s.get(fi).copied().unwrap_or(0.0);
                        add_text(
                            &format!("{} ", format_video_timestamp(f64::from(ts))),
                            &mut len,
                            &mut last_tok,
                        )?;
                    }
                    len += 2 + f.soft_tokens;
                    last_tok = Some(mmt.eoi);
                }
                for ac in &decoded.audio {
                    if *add_timestamps {
                        add_text(" ", &mut len, &mut last_tok)?;
                    }
                    add_audio(ac, &mut len, &mut last_tok)?;
                }
            }
        }
    }
    if tok.add_eos() && last_tok != Some(tok.eos()) {
        len += 1;
    }
    ensure!(len > 0, "assembled multimodal sequence is empty");
    Ok(len)
}

/// Encodes all vision and audio media across `inputs` on the GPU and assembles
/// per-sequence token IDs and soft-token embeddings (`sqrt(H)` NOT applied).
pub(crate) fn assemble_multimodal_sequences(
    ctx: &MetalContext,
    mm: Option<&MmProj>,
    sc: &mut MultimodalScratch,
    tok: &EmbeddingTokenizer,
    hidden: usize,
    inputs: &[MultimodalInput],
) -> Result<Vec<AssembledSequence>> {
    ensure!(!inputs.is_empty(), "empty multimodal embedding batch");

    // 1. Collect all VisionInputs and AudioMelChunks across `inputs` so each
    //    tower runs ONE packed GPU pass.
    let mut vision_refs: Vec<&VisionInput> = Vec::new();
    let mut audio_refs: Vec<&AudioMelChunk> = Vec::new();
    for inp in inputs {
        for part in &inp.parts {
            match part {
                MultimodalPart::Text(_) => {}
                MultimodalPart::Image(v) => vision_refs.push(v),
                MultimodalPart::Audio(chunks) => {
                    ensure!(!chunks.is_empty(), "audio part has 0 chunks");
                    for c in chunks {
                        audio_refs.push(c);
                    }
                }
                MultimodalPart::Video { decoded, .. } => {
                    ensure!(!decoded.frames.is_empty(), "video has 0 frames");
                    for f in &decoded.frames {
                        vision_refs.push(f);
                    }
                    for ac in &decoded.audio {
                        audio_refs.push(ac);
                    }
                }
            }
        }
    }

    let vision_embs = if !vision_refs.is_empty() {
        let mm = mm.context("image/video input provided, but no mmproj is loaded")?;
        let v_tower = mm
            .vision
            .as_ref()
            .context("mmproj has no vision encoder for image/video input")?;
        let v_sc = match &mut sc.vision {
            Some(s) => s,
            None => sc
                .vision
                .insert(v_tower.new_scratch(ctx, MAX_VISION_PATCHES.min(4096))?),
        };
        v_tower.encode_batch(ctx, v_sc, &vision_refs)?
    } else {
        Vec::new()
    };

    // 2. Encode all audio chunks in one batched Conformer pass when any audio exists.
    let audio_embs = if !audio_refs.is_empty() {
        let mm = mm.context("audio input provided, but no mmproj is loaded")?;
        let a_tower =
            mm.audio.as_ref().context("mmproj has no audio encoder for audio input")?;
        let a_sc = match &mut sc.audio {
            Some(s) => s,
            None => {
                sc.audio.insert(a_tower.new_scratch(ctx, DEFAULT_AUDIO_MAX_FRAMES)?)
            }
        };
        a_tower.encode_batch(ctx, a_sc, &audio_refs)?
    } else {
        Vec::new()
    };

    let mmt = tok.mm_tokens();
    let mut v_cursor = 0usize;
    let mut a_cursor = 0usize;
    let mut out = Vec::with_capacity(inputs.len());

    let push_image_span = |seq: &mut AssembledSequence,
                           n_soft: usize,
                           v_embs: &[f32],
                           cursor: &mut usize|
     -> Result<()> {
        let need = n_soft * hidden;
        ensure!(
            *cursor + need <= v_embs.len(),
            "vision soft token cursor out of bounds"
        );
        seq.tokens.push(mmt.boi);
        for _ in 0..n_soft {
            let row = u32::try_from(seq.tokens.len())?;
            seq.tokens.push(mmt.image);
            seq.soft_rows.push(row);
        }
        seq.soft_tokens.extend_from_slice(&v_embs[*cursor..*cursor + need]);
        *cursor += need;
        seq.tokens.push(mmt.eoi);
        Ok(())
    };

    let mut push_audio_chunk = |seq: &mut AssembledSequence| -> Result<()> {
        let emb = audio_embs
            .get(a_cursor)
            .context("audio soft token cursor out of bounds")?;
        a_cursor += 1;
        ensure!(emb.len().is_multiple_of(hidden));
        let n_soft = emb.len() / hidden;
        seq.tokens.push(mmt.boa);
        for _ in 0..n_soft {
            let row = u32::try_from(seq.tokens.len())?;
            seq.tokens.push(mmt.audio);
            seq.soft_rows.push(row);
        }
        seq.soft_tokens.extend_from_slice(emb);
        seq.tokens.push(mmt.eoa);
        Ok(())
    };

    for inp in inputs {
        let mut seq = AssembledSequence::default();
        if tok.add_bos() {
            seq.tokens.push(tok.bos());
        }
        for part in &inp.parts {
            match part {
                MultimodalPart::Text(text) => {
                    seq.tokens.extend(tok.encode_raw(text)?);
                }
                MultimodalPart::Image(v) => {
                    push_image_span(
                        &mut seq,
                        v.soft_tokens,
                        &vision_embs,
                        &mut v_cursor,
                    )?;
                }
                MultimodalPart::Audio(chunks) => {
                    for _ in chunks {
                        push_audio_chunk(&mut seq)?;
                    }
                }
                MultimodalPart::Video { decoded, add_timestamps } => {
                    if *add_timestamps {
                        for (fi, f) in decoded.frames.iter().enumerate() {
                            if fi > 0 {
                                seq.tokens.extend(tok.encode_raw(" ")?);
                            }
                            let ts = decoded
                                .frame_timestamps_s
                                .get(fi)
                                .copied()
                                .unwrap_or(0.0);
                            seq.tokens.extend(tok.encode_raw(&format!(
                                "{} ",
                                format_video_timestamp(f64::from(ts))
                            ))?);
                            push_image_span(
                                &mut seq,
                                f.soft_tokens,
                                &vision_embs,
                                &mut v_cursor,
                            )?;
                        }
                    } else {
                        for f in &decoded.frames {
                            push_image_span(
                                &mut seq,
                                f.soft_tokens,
                                &vision_embs,
                                &mut v_cursor,
                            )?;
                        }
                    }
                    for _ in &decoded.audio {
                        if *add_timestamps {
                            seq.tokens.extend(tok.encode_raw(" ")?);
                        }
                        push_audio_chunk(&mut seq)?;
                    }
                }
            }
        }
        if tok.add_eos() && seq.tokens.last().copied() != Some(tok.eos()) {
            seq.tokens.push(tok.eos());
        }
        ensure!(!seq.tokens.is_empty(), "assembled multimodal sequence is empty");
        out.push(seq);
    }

    ensure!(
        v_cursor == vision_embs.len(),
        "unused vision soft tokens left after assembly"
    );
    ensure!(
        a_cursor == audio_embs.len(),
        "unused audio soft tokens left after assembly"
    );
    Ok(out)
}
