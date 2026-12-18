//! Inputs to prefill with image positions or soft tokens.

use crate::qwen4exp::{ImageSpan, Positions};
use crate::tensor::Tensor;

/// A contiguous run of multimodal soft tokens in a prompt (in full-prompt
/// token coordinates).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSpan {
    pub start: usize,
    pub len: usize,
    /// Use non-causal SWA over this span when `cfg.vision_non_causal()` is true
    /// (26B-A4B / 31B image spans; E4B/E2B and audio spans are always causal).
    pub non_causal: bool,
}

impl MediaSpan {
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// Payload of one Gemma 4 / MedGemma 2 multimodal item (image or audio clip).
#[derive(Debug, Clone)]
pub enum MediaPayload {
    Image(crate::embeddinggemma2::media::VisionInput),
    Audio(Vec<crate::embeddinggemma2::media::AudioMelChunk>),
}

/// One Gemma 4 / MedGemma 2 multimodal item with its expanded prompt span(s)
/// and SHA-256 content digest for session caching.
#[derive(Debug, Clone)]
pub struct PreparedMedia {
    pub payload: MediaPayload,
    pub spans: Vec<MediaSpan>,
    pub digest: [u8; 32],
}

/// One image of a prompt: its placeholder span and the tower's merged rows.
pub struct ImageEmbeds<'t> {
    pub span: ImageSpan,
    /// bf16 `[span.len, hidden_size]`: the tower's merged output, one row per
    /// placeholder in order (what the reference `masked_scatter`s into the
    /// token embeddings).
    pub rows: &'t Tensor,
}

/// What a prompt with images adds to its tokens for
/// [`super::Prefill::prefill_with_vision`].
pub struct VisionInput<'t> {
    /// Positions of the whole prompt from sequence index 0, not only of the
    /// tokens being fed: the kernels also rope the head's catch-up row one
    /// before the chunk and the first token of every indexer block the chunk
    /// completes, which can lie before it.
    pub positions: &'t Positions,
    pub images: &'t [ImageEmbeds<'t>],
}
