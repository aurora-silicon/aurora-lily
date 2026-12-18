//! Inputs to prefill with image positions or soft tokens.

use crate::tensor::Tensor;
use serde::Serialize;

/// One image's run of `<|image_pad|>` tokens in a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ImageSpan {
    /// Sequence index of the first placeholder.
    pub start: usize,
    /// Placeholders: `grid_h * grid_w / 4`, one per 2 x 2 merge block.
    pub len: usize,
    /// The image's patch grid (`image_grid_thw[1]`, an even count).
    pub grid_h: usize,
    /// The image's patch grid (`image_grid_thw[2]`, an even count).
    pub grid_w: usize,
}

impl ImageSpan {
    /// The merged grid the placeholders cover, `(rows, cols)`.
    pub fn merged_grid(&self) -> (usize, usize) {
        (self.grid_h / 2, self.grid_w / 2)
    }

    /// Sequence index one past the last placeholder.
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// The 3-axis rotary positions of every token of a prompt and the offset
/// every later token takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Positions {
    /// Per token: `[temporal, height, width]`.
    pub rows: Vec<[u32; 3]>,
    /// `max(position) + 1 - seq_len` (the reference's `rope_deltas`): a
    /// token generated at sequence index `s` sits at `s + rope_delta` on all
    /// three axes. Zero for a text-only prompt.
    pub rope_delta: i64,
}

impl Positions {
    /// Tokens covered.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Whether every token's three axes equal its sequence index, in which
    /// case the scalar RoPE with delta 0 is exact.
    pub fn is_identity(&self) -> bool {
        self.rope_delta == 0
            && self.rows.iter().enumerate().all(|(i, row)| {
                let p = i as u32;
                *row == [p, p, p]
            })
    }

    /// The rows of sequence indices `range`, flattened for upload.
    pub fn flat(&self, range: std::ops::Range<usize>) -> Vec<u32> {
        self.rows[range].iter().flatten().copied().collect()
    }
}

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
