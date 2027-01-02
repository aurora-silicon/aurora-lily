//! OpenAI-compatible request schemas and their validation into a
//! [`Prepared`] generation.
//!
//! Images (`docs/architecture.md`, "The server") arrive as `image_url`
//! content parts whose URL is a base64 data URI; a new one is decoded,
//! preprocessed and digested here, on the connection thread, so the engine
//! thread gets pixel rows it can hand straight to the tower. One the
//! [`ImageMemo`] already knows (an agent resends its whole history every
//! turn) only has its URI hashed, and is preprocessed on the engine thread
//! in the rare case the tower has to run over it again. The
//! chat template writes `<|vision_start|><|image_pad|><|vision_end|>` where
//! an image sits; after tokenisation the single pad is expanded to one
//! placeholder per 2 x 2 patch block, which is what the reference processor
//! does before tokenising. Message text cannot produce a placeholder: the
//! prompt is encoded with [`Tokenizer::encode_chat`], which tokenizes a
//! special token's spelling in content as plain text. The placeholder ids
//! are still counted against the images, which guards the invariant itself
//! (one marker triple per image) whatever writes the prompt.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::data_uri::{
    decode_audio_input, parse_audio_data_uri, parse_embedding_image_data_uri,
    parse_image_data_uri, parse_video_data_uri,
};
use super::structured::{self, Grammars, Structured};
use super::timings::Speculation;
use super::tool_loop::ToolLoopGuard;
use super::tools::{ToolSchema, template_tool_calls};
use lily::embeddinggemma2::media::{
    DEFAULT_IMAGE_MAX_SOFT_TOKENS, MAX_SOFT_TOKENS, MAX_VIDEO_FPS, MAX_VIDEO_FRAMES,
    VideoOptions, compute_gemma4a_log_mel, decode_audio_pcm16k, decode_video,
    preprocess_image_bytes,
};
use lily::embeddinggemma2::mmproj::{AudioConfig, VisionConfig};
use lily::embeddinggemma2::multimodal::{
    MultimodalInput, MultimodalPart, count_multimodal_tokens,
};
use lily::kernels::sample::SamplingParams;
use lily::qwen4exp::ImageSpan;
use lily::qwen4exp::image::{ImageLimits, preprocess};
use lily::sha256::Sha256;
use lily::thinking::{ThinkingSettings, opens_thinking};
use lily::tokenizer::{ChatRender, Tokenizer};

#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

impl StringOrVec {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

/// A request's stop strings without the empty ones: `""` is found at the
/// start of any text, so it would end every answer before its first
/// character.
fn stop_strings(stop: Option<StringOrVec>) -> Vec<String> {
    let mut strings = stop.map(StringOrVec::into_vec).unwrap_or_default();
    strings.retain(|s| !s.is_empty());
    strings
}

/// Reads `null` as `false`, like a field left out: the API's schema makes
/// `stream` nullable, and clients send the fields they did not set as null.
fn null_as_false<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

/// The `image_url` field of an image part: OpenAI's `{url, detail}` object
/// (`detail` is accepted and ignored: the server-side pixel cap decides the
/// resolution) or, for symmetry with `input_text`, the URL as a string.
#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum ImageUrl {
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
    Plain(String),
}

impl ImageUrl {
    fn url(&self) -> &str {
        match self {
            Self::Object { url, .. } | Self::Plain(url) => url,
        }
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct Part {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrl>,
    #[serde(default)]
    pub input_audio: Option<InputAudio>,
    #[serde(default)]
    pub audio_url: Option<ImageUrl>,
}

/// One piece of a message's content, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentItem {
    Text(String),
    /// The image's URL as sent (a data URI, or something to refuse).
    Image(String),
    /// Audio payload (base64 or `data:audio/...;base64,...` URI) with optional format.
    Audio {
        data: String,
        format: Option<String>,
    },
}

impl Content {
    /// The content as ordered items: text parts (`text`, `input_text`),
    /// image parts (`image_url` with `image_url: {url}` or a string,
    /// `input_image` with `image_url` as a string), and audio parts
    /// (`input_audio` with `input_audio: {data, format}`, `audio_url`).
    pub(super) fn into_items(self) -> Result<Vec<ContentItem>> {
        match self {
            Self::Text(t) => Ok(vec![ContentItem::Text(t)]),
            Self::Parts(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for part in parts {
                    match part.kind.as_str() {
                        "text" | "input_text" => {
                            out.push(ContentItem::Text(part.text.unwrap_or_default()))
                        }
                        "image_url" | "input_image" => {
                            let url = part.image_url.with_context(|| {
                                format!(
                                    "content part type {:?} has no image_url",
                                    part.kind
                                )
                            })?;
                            out.push(ContentItem::Image(url.url().to_owned()));
                        }
                        "input_audio" => {
                            let audio = part.input_audio.with_context(|| {
                                format!(
                                    "content part type {:?} has no input_audio",
                                    part.kind
                                )
                            })?;
                            out.push(ContentItem::Audio {
                                data: audio.data,
                                format: audio.format,
                            });
                        }
                        "audio_url" => {
                            let url = part.audio_url.with_context(|| {
                                format!(
                                    "content part type {:?} has no audio_url",
                                    part.kind
                                )
                            })?;
                            out.push(ContentItem::Audio {
                                data: url.url().to_owned(),
                                format: None,
                            });
                        }
                        other => bail!(
                            "content part type {other:?} is not supported (text, input_text, \
                             image_url, input_image, input_audio and audio_url)"
                        ),
                    }
                }
                Ok(out)
            }
        }
    }
}

/// The items as the chat template takes them: one flat string when there is
/// no image or audio (byte-identical to the text-only rendering), otherwise
/// the list of `{type: "text", text}`, `{type: "image"}`, and `{type: "audio"}`
/// objects in order, from which the template writes the media markers.
pub(super) fn template_content(items: Vec<ContentItem>) -> Value {
    if items.iter().all(|i| matches!(i, ContentItem::Text(_))) {
        let mut out = String::new();
        for item in items {
            if let ContentItem::Text(t) = item {
                out.push_str(&t);
            }
        }
        return Value::String(out);
    }
    Value::Array(
        items
            .into_iter()
            .map(|item| match item {
                ContentItem::Text(text) => {
                    serde_json::json!({"type": "text", "text": text})
                }
                ContentItem::Image(_) => serde_json::json!({"type": "image"}),
                ContentItem::Audio { .. } => serde_json::json!({"type": "audio"}),
            })
            .collect(),
    )
}

/// Which multimodal preprocessing & placeholder convention the loaded model uses.
#[derive(Debug, Clone, Default)]
pub enum MediaMode {
    /// Qwen4 / Qwen3.8-VL (`<|vision_start|><|image_pad|><|vision_end|>`).
    #[default]
    Qwen4,
    /// Gemma 4 / MedGemma 2 (`gemma4v` vision + optional `gemma4a` audio).
    Gemma4 { vision: Option<Box<VisionConfig>>, audio: Option<Box<AudioConfig>> },
    /// Muse Glimmer 1.5 (`<|image_start|><|patch|>...<|image_end|>`).
    Glimmer { vision: Option<Box<lily::glimmer::vision::GlimmerVisionConfig>> },
}

/// What the server accepts as images (and audio on Gemma 4): the preprocessing
/// limits, whether the tower(s) are there to run them at all (`Err` carries
/// the reason a request is refused), and the memo of images already seen.
#[derive(Debug, Clone)]
pub struct ImagePolicy {
    pub limits: ImageLimits,
    pub available: Result<(), String>,
    pub audio_available: Result<(), String>,
    pub mode: MediaMode,
    pub memo: Arc<ImageMemo>,
}

impl ImagePolicy {
    /// No images or audio at all, with `why` as the refusal.
    pub fn unavailable(why: &str) -> Self {
        Self {
            limits: ImageLimits::default(),
            available: Err(why.to_owned()),
            audio_available: Err(why.to_owned()),
            mode: MediaMode::Qwen4,
            memo: Arc::default(),
        }
    }
}

/// What preprocessing an image produced, short of the rows themselves: its
/// grid and [`image_digest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageIdentity {
    pub grid_h: usize,
    pub grid_w: usize,
    pub digest: [u8; 32],
}

/// Images seen recently, by the SHA-256 of their data URI, with the
/// identity preprocessing gave them. An agent session resends every earlier
/// image on every turn; with the memo those cost a hash of the URI instead of
/// a decode, a resize and a hash of the rows, and their rows are only made
/// again if the tower has to run over them (the session cache lost them).
/// The limits are fixed for the process, so an identity never goes stale.
/// Bounded at [`ImageMemo::CAPACITY`] entries, oldest insertion first out.
#[derive(Debug, Default)]
pub struct ImageMemo {
    inner: Mutex<MemoInner>,
}

#[derive(Debug, Default)]
struct MemoInner {
    map: HashMap<[u8; 32], ImageIdentity>,
    order: VecDeque<[u8; 32]>,
}

impl ImageMemo {
    /// About 80 bytes an entry.
    pub const CAPACITY: usize = 4096;

    /// The memo key of a data URI.
    pub fn key(url: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(url.as_bytes());
        h.finish()
    }

    pub fn get(&self, key: &[u8; 32]) -> Option<ImageIdentity> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).map.get(key).copied()
    }

    pub fn insert(&self, key: [u8; 32], identity: ImageIdentity) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.map.insert(key, identity).is_none() {
            inner.order.push_back(key);
            while inner.order.len() > Self::CAPACITY {
                if let Some(old) = inner.order.pop_front() {
                    inner.map.remove(&old);
                }
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).map.len()
    }
}

/// The tower's input rows of an image: made on the connection thread for an
/// image the memo did not know, or kept as the data URI for one it did, to
/// be preprocessed only if the tower has to run over it.
#[derive(Debug, Clone)]
pub enum ImagePixels {
    Ready(Vec<f32>),
    Deferred { url: String, limits: ImageLimits },
}

/// One image of a request: its rows (or how to make them), the placeholder
/// span in the expanded prompt and the digest the caches identify it by.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// `[grid_h * grid_w, PATCH_DIM]` f32 rows (see
    /// [`lily::qwen4exp::image::preprocess`]).
    pub pixels: ImagePixels,
    pub span: ImageSpan,
    /// SHA-256 over the f32 pixel rows followed by the grid: two files that
    /// preprocess to the same rows are the same image to the model.
    pub digest: [u8; 32],
}

impl PreparedImage {
    /// The rows, preprocessing a deferred image now. A deferred image must
    /// come out with the grid and digest the memo gave it; anything else is
    /// refused rather than encoded under the wrong cache identity.
    pub fn rows(&self) -> Result<Cow<'_, [f32]>> {
        match &self.pixels {
            ImagePixels::Ready(rows) => Ok(Cow::Borrowed(rows)),
            ImagePixels::Deferred { url, limits } => {
                let data = parse_image_data_uri(url)?;
                let pv = preprocess(&data.bytes, limits)
                    .with_context(|| format!("preprocessing a {}", data.media_type))?;
                let identity = ImageIdentity {
                    grid_h: pv.grid_h,
                    grid_w: pv.grid_w,
                    digest: image_digest(&pv.data, pv.grid_h, pv.grid_w),
                };
                ensure!(
                    identity.grid_h == self.span.grid_h
                        && identity.grid_w == self.span.grid_w
                        && identity.digest == self.digest,
                    "a remembered image preprocessed differently the second time"
                );
                Ok(Cow::Owned(pv.data))
            }
        }
    }
}

/// The identity and, when it had to be made, the rows of the image at `url`:
/// from the memo without decoding when it knows the URI, otherwise
/// preprocessed here and remembered. `k` numbers the image in errors.
fn prepare_image(
    url: String,
    k: usize,
    images: &ImagePolicy,
) -> Result<(ImagePixels, ImageIdentity)> {
    let key = ImageMemo::key(&url);
    if let Some(identity) = images.memo.get(&key) {
        return Ok((ImagePixels::Deferred { url, limits: images.limits }, identity));
    }
    let data = parse_image_data_uri(&url).with_context(|| format!("image {k}"))?;
    let pv = preprocess(&data.bytes, &images.limits)
        .with_context(|| format!("image {k} ({})", data.media_type))?;
    let identity = ImageIdentity {
        grid_h: pv.grid_h,
        grid_w: pv.grid_w,
        digest: image_digest(&pv.data, pv.grid_h, pv.grid_w),
    };
    images.memo.insert(key, identity);
    Ok((ImagePixels::Ready(pv.data), identity))
}

/// Digests the preprocessed rows and the grid ([`PreparedImage::digest`]).
pub fn image_digest(pixels: &[f32], grid_h: usize, grid_w: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytemuck::cast_slice(pixels));
    h.update(&(grid_h as u64).to_le_bytes());
    h.update(&(grid_w as u64).to_le_bytes());
    h.finish()
}

/// The vocabulary ids the chat template writes for vision content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaceholderIds {
    pub image_pad: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    /// `<|video_pad|>`, which no request may carry (video is not supported).
    pub video_pad: Option<u32>,
}

impl PlaceholderIds {
    /// The ids from the tokenizer, `None` when the vocabulary has no image
    /// placeholder (a text-only checkpoint).
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        Some(Self {
            image_pad: tokenizer.token_id("<|image_pad|>")?,
            vision_start: tokenizer.token_id("<|vision_start|>")?,
            vision_end: tokenizer.token_id("<|vision_end|>")?,
            video_pad: tokenizer.token_id("<|video_pad|>"),
        })
    }
}

/// Checks that the tokenised prompt carries exactly the vision markers the
/// template wrote for `images` images (one `<|vision_start|>`, one
/// `<|image_pad|>` and one `<|vision_end|>` each, and no `<|video_pad|>`),
/// so no prompt reaches the model with a fake image span or a bare
/// placeholder. Message text cannot produce these ids
/// ([`Tokenizer::encode_chat`]); what is left to catch is a template that
/// writes markers other than one triple per image.
pub fn check_placeholders(
    prompt: &[u32],
    ids: &PlaceholderIds,
    images: usize,
) -> Result<()> {
    let count = |id: u32| prompt.iter().filter(|&&t| t == id).count();
    let n = images;
    let (pads, starts, ends) =
        (count(ids.image_pad), count(ids.vision_start), count(ids.vision_end));
    ensure!(
        pads == n && starts == n && ends == n,
        "the prompt carries {pads} <|image_pad|>, {starts} <|vision_start|> and {ends} <|vision_end|> \
         tokens for {n} images: these placeholder tokens are reserved for image content, one \
         triple per image"
    );
    if let Some(video) = ids.video_pad {
        ensure!(
            count(video) == 0,
            "the prompt carries a <|video_pad|> token: video input is not supported"
        );
    }
    Ok(())
}

/// After [`check_placeholders`] for `grids.len()` images: expands each single
/// `<|image_pad|>` to `grid_h * grid_w / 4` copies for its image in order and
/// returns the expanded prompt with the spans.
pub fn expand_image_pads(
    prompt: &[u32],
    ids: &PlaceholderIds,
    grids: &[(usize, usize)],
) -> Result<(Vec<u32>, Vec<ImageSpan>)> {
    check_placeholders(prompt, ids, grids.len())?;
    let n = grids.len();
    let extra: usize = grids.iter().map(|&(h, w)| h * w / 4).sum();
    let mut out = Vec::with_capacity(prompt.len() + extra);
    let mut spans = Vec::with_capacity(n);
    let mut next = grids.iter();
    for &token in prompt {
        if token == ids.image_pad {
            let &(grid_h, grid_w) = next.next().expect("one grid per counted pad");
            ensure!(
                grid_h >= 2 && grid_w >= 2 && grid_h % 2 == 0 && grid_w % 2 == 0,
                "image grid ({grid_h}, {grid_w}) is not made of 2 x 2 merge blocks"
            );
            let len = grid_h * grid_w / 4;
            spans.push(ImageSpan { start: out.len(), len, grid_h, grid_w });
            out.extend(std::iter::repeat_n(token, len));
        } else {
            out.push(token);
        }
    }
    Ok((out, spans))
}

pub use lily::engine::media::{
    MediaPayload as Gemma4MediaPayload, PreparedMedia as PreparedGemma4Media,
};

/// Maximum visual soft tokens for a Gemma 4 image under `limits` (defaults to
/// `MAX_SOFT_TOKENS = 1120` matching `llama.cpp`'s `dyn_size_target`, or honors
/// a smaller `--image-max-pixels` cap).
pub fn gemma4_image_max_soft(vcfg: &VisionConfig, limits: &ImageLimits) -> usize {
    if limits.max_pixels == lily::qwen4exp::image::DEFAULT_MAX_PIXELS {
        MAX_SOFT_TOKENS
    } else {
        let side = vcfg.patch_size * vcfg.merge_size;
        let px_per_soft = (side * side).max(1);
        (limits.max_pixels / px_per_soft).clamp(70, MAX_SOFT_TOKENS)
    }
}

pub fn gemma4_image_digest(v: &lily::embeddinggemma2::media::VisionInput) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"gemma4v");
    h.update(bytemuck::cast_slice(&v.patches));
    h.update(&(v.grid_h as u64).to_le_bytes());
    h.update(&(v.grid_w as u64).to_le_bytes());
    h.update(&(v.soft_tokens as u64).to_le_bytes());
    h.finish()
}

pub fn glimmer_image_digest(v: &lily::embeddinggemma2::media::VisionInput) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"glimmerv");
    h.update(bytemuck::cast_slice(&v.patches));
    h.update(&(v.grid_h as u64).to_le_bytes());
    h.update(&(v.grid_w as u64).to_le_bytes());
    h.update(&(v.soft_tokens as u64).to_le_bytes());
    h.finish()
}

/// Vocabulary token IDs Muse Glimmer 1.5 uses for multimodal markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlimmerPlaceholderIds {
    pub boi: u32,
    pub eoi: u32,
    pub patch: u32,
    pub vid_start: Option<u32>,
    pub vid_end: Option<u32>,
    pub video: Option<u32>,
}

impl GlimmerPlaceholderIds {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        Some(Self {
            boi: tokenizer.token_id("<|image_start|>")?,
            eoi: tokenizer.token_id("<|image_end|>")?,
            patch: tokenizer.token_id("<|patch|>")?,
            vid_start: tokenizer.token_id("<|vid_start|>"),
            vid_end: tokenizer.token_id("<|vid_end|>"),
            video: tokenizer.token_id("<|video|>"),
        })
    }
}

/// Validates and expands Muse Glimmer chat-template image markers:
/// `<|patch|>` -> `<|image_start|>` + `soft_tokens` × `<|patch|>` + `<|image_end|>`.
/// Populates `item.spans` on each element of `media` in prompt order.
pub fn expand_glimmer_placeholders(
    prompt: &[u32],
    ids: &GlimmerPlaceholderIds,
    media: &mut [PreparedGemma4Media],
) -> Result<Vec<u32>> {
    let count = |id: u32| prompt.iter().filter(|&&t| t == id).count();
    let n_img = media
        .iter()
        .filter(|m| matches!(m.payload, Gemma4MediaPayload::Image(_)))
        .count();
    ensure!(n_img == media.len(), "Glimmer only supports image media items");
    ensure!(
        count(ids.boi) == 0 && count(ids.eoi) == 0,
        "the prompt carries stray <|image_start|> or <|image_end|> delimiter tokens"
    );
    for (opt, name) in [
        (ids.vid_start, "<|vid_start|>"),
        (ids.vid_end, "<|vid_end|>"),
        (ids.video, "<|video|>"),
    ] {
        if let Some(id) = opt {
            ensure!(
                count(id) == 0,
                "the prompt carries a {name} token: video input is not supported"
            );
        }
    }
    let marks = count(ids.patch);
    ensure!(
        marks == n_img,
        "the prompt carries {marks} <|patch|> tokens for {n_img} images"
    );
    let extra: usize = media
        .iter()
        .map(|m| match &m.payload {
            Gemma4MediaPayload::Image(v) => v.soft_tokens + 2,
            Gemma4MediaPayload::Audio(_) => 0,
        })
        .sum();
    let mut out = Vec::with_capacity(prompt.len() + extra);
    let mut cursor = 0usize;
    for &tok in prompt {
        if tok == ids.patch {
            let item = &mut media[cursor];
            cursor += 1;
            let Gemma4MediaPayload::Image(v) = &item.payload else { unreachable!() };
            out.push(ids.boi);
            let start = out.len();
            out.extend(std::iter::repeat_n(ids.patch, v.soft_tokens));
            out.push(ids.eoi);
            item.spans = vec![lily::gemma4::MediaSpan {
                start,
                len: v.soft_tokens,
                non_causal: false,
            }];
        } else {
            out.push(tok);
        }
    }
    Ok(out)
}

pub fn gemma4_audio_digest(
    chunks: &[lily::embeddinggemma2::media::AudioMelChunk],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"gemma4a");
    h.update(&(chunks.len() as u64).to_le_bytes());
    for c in chunks {
        h.update(&(c.n_frames as u64).to_le_bytes());
        h.update(&(c.n_mel as u64).to_le_bytes());
        h.update(&(c.n_out_tokens as u64).to_le_bytes());
        h.update(bytemuck::cast_slice(&c.data));
    }
    h.finish()
}

/// Vocabulary token IDs Gemma 4 / MedGemma 2 uses for multimodal markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4PlaceholderIds {
    pub boi: u32,
    pub eoi: u32,
    pub image_soft: u32,
    pub boa: Option<u32>,
    pub eoa: Option<u32>,
    pub audio_soft: Option<u32>,
    pub video_soft: Option<u32>,
}

impl Gemma4PlaceholderIds {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        Some(Self {
            boi: tokenizer.token_id("<|image>")?,
            eoi: tokenizer.token_id("<image|>")?,
            image_soft: tokenizer.token_id("<|image|>")?,
            boa: tokenizer.token_id("<|audio>"),
            eoa: tokenizer.token_id("<audio|>"),
            audio_soft: tokenizer.token_id("<|audio|>"),
            video_soft: tokenizer.token_id("<|video|>"),
        })
    }
}

/// Validates and expands Gemma 4 chat-template media markers:
/// - `<|image|>` -> `<|image>` + `soft_tokens` × `<|image|>` + `<image|>`
/// - `<|audio|>` -> per mel chunk: `<|audio>` + `n_soft` × `<|audio|>` + `<audio|>`
///
/// Refuses stray `<|image>`/`<image|>`/`<|audio>`/`<audio|>` markers and `<|video|>`.
/// Populates `item.spans` on each element of `media` in prompt order.
pub fn expand_gemma4_placeholders(
    prompt: &[u32],
    ids: &Gemma4PlaceholderIds,
    media: &mut [PreparedGemma4Media],
) -> Result<Vec<u32>> {
    let count = |id: u32| prompt.iter().filter(|&&t| t == id).count();
    let n_img = media
        .iter()
        .filter(|m| matches!(m.payload, Gemma4MediaPayload::Image(_)))
        .count();
    let n_aud = media
        .iter()
        .filter(|m| matches!(m.payload, Gemma4MediaPayload::Audio(_)))
        .count();
    ensure!(
        count(ids.boi) == 0 && count(ids.eoi) == 0,
        "the prompt carries stray <|image> or <image|> delimiter tokens"
    );
    if let Some(boa) = ids.boa {
        ensure!(count(boa) == 0, "the prompt carries a stray <|audio> token");
    }
    if let Some(eoa) = ids.eoa {
        ensure!(count(eoa) == 0, "the prompt carries a stray <audio|> token");
    }
    if let Some(video) = ids.video_soft {
        ensure!(
            count(video) == 0,
            "the prompt carries a <|video|> token: video input is not supported"
        );
    }
    let img_marks = count(ids.image_soft);
    ensure!(
        img_marks == n_img,
        "the prompt carries {img_marks} <|image|> tokens for {n_img} images"
    );
    let aud_marks = ids.audio_soft.map_or(0, count);
    ensure!(
        aud_marks == n_aud,
        "the prompt carries {aud_marks} <|audio|> tokens for {n_aud} audio clips"
    );
    if n_aud > 0 {
        ensure!(
            ids.boa.is_some() && ids.eoa.is_some() && ids.audio_soft.is_some(),
            "this checkpoint's tokenizer lacks Gemma 4 audio placeholder tokens"
        );
    }

    let extra: usize = media
        .iter()
        .map(|m| match &m.payload {
            Gemma4MediaPayload::Image(v) => v.soft_tokens + 2,
            Gemma4MediaPayload::Audio(chunks) => chunks
                .iter()
                .map(|c| {
                    c.n_out_tokens.min(
                        lily::embeddinggemma2::media::sscp_output_frames(c.n_frames),
                    ) + 2
                })
                .sum(),
        })
        .sum();
    let mut out = Vec::with_capacity(prompt.len() + extra);
    let mut img_cursor = 0usize;
    let mut aud_cursor = 0usize;
    for &tok in prompt {
        if tok == ids.image_soft {
            while img_cursor < media.len()
                && !matches!(media[img_cursor].payload, Gemma4MediaPayload::Image(_))
            {
                img_cursor += 1;
            }
            let item = &mut media[img_cursor];
            img_cursor += 1;
            let Gemma4MediaPayload::Image(v) = &item.payload else { unreachable!() };
            out.push(ids.boi);
            let start = out.len();
            out.extend(std::iter::repeat_n(ids.image_soft, v.soft_tokens));
            out.push(ids.eoi);
            item.spans = vec![lily::gemma4::MediaSpan {
                start,
                len: v.soft_tokens,
                non_causal: true,
            }];
        } else if Some(tok) == ids.audio_soft {
            while aud_cursor < media.len()
                && !matches!(media[aud_cursor].payload, Gemma4MediaPayload::Audio(_))
            {
                aud_cursor += 1;
            }
            let item = &mut media[aud_cursor];
            aud_cursor += 1;
            let Gemma4MediaPayload::Audio(chunks) = &item.payload else {
                unreachable!()
            };
            let boa = ids.boa.expect("checked above");
            let eoa = ids.eoa.expect("checked above");
            let a_soft = ids.audio_soft.expect("checked above");
            item.spans.clear();
            for c in chunks {
                let n_soft = c
                    .n_out_tokens
                    .min(lily::embeddinggemma2::media::sscp_output_frames(c.n_frames));
                out.push(boa);
                let start = out.len();
                out.extend(std::iter::repeat_n(a_soft, n_soft));
                out.push(eoa);
                item.spans.push(lily::gemma4::MediaSpan {
                    start,
                    len: n_soft,
                    non_causal: false,
                });
            }
        } else {
            out.push(tok);
        }
    }
    Ok(out)
}

#[derive(Deserialize, Debug, Clone)]
pub struct InMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// Sampling fields shared by both endpoints. Unset fields take the server
/// defaults (the checkpoint's `generation_config.json` unless overridden).
#[derive(Deserialize, Debug, Clone, Default)]
pub struct SamplingFields {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<InMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default, deserialize_with = "null_as_false")]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(flatten)]
    pub sampling: SamplingFields,
    #[serde(default)]
    pub stop: Option<StringOrVec>,
    #[serde(default, deserialize_with = "null_as_false")]
    pub ignore_eos: bool,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(flatten)]
    pub thinking_controls: ThinkingFields,
}

/// The thinking controls' request fields ([`lily::thinking`]), on both
/// endpoints (and in a chat request's `chat_template_kwargs`, which win).
#[derive(Deserialize, Debug, Clone, Default)]
pub struct ThinkingFields {
    /// The model's thinking tokens before the block is closed; negative
    /// turns a server default off.
    #[serde(default)]
    pub thinking_budget: Option<i64>,
    /// Nudges before the budget.
    #[serde(default)]
    pub thinking_nudges: Option<bool>,
    /// A tool call at a line start inside the block ends it.
    #[serde(default)]
    pub tool_call_ends_thinking: Option<bool>,
    /// Prevent a stop token drawn while thinking is open from ending the turn
    /// (closes `<think>` with `\n</think>\n\n` even without a budget).
    #[serde(default)]
    pub strict_thinking: Option<bool>,
}

impl ThinkingFields {
    /// Refuses a budget of 0 (`origin` names where it came from): a budget
    /// is a positive token count, and a negative one turns a default off.
    fn check(&self, origin: &str) -> Result<()> {
        ensure!(
            self.thinking_budget != Some(0),
            "{origin}thinking_budget must be a positive token count, or negative to \
             turn the server's default off; got 0"
        );
        Ok(())
    }

    /// The fields of a `chat_template_kwargs` object (the others ignored).
    fn from_kwargs(kwargs: &serde_json::Map<String, Value>) -> Result<Self> {
        let bool_field = |name: &str| -> Result<Option<bool>> {
            match kwargs.get(name) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Bool(b)) => Ok(Some(*b)),
                Some(other) => {
                    bail!("chat_template_kwargs.{name} must be a boolean, got {other}")
                }
            }
        };
        let thinking_budget = match kwargs.get("thinking_budget") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_i64().with_context(|| {
                format!(
                    "chat_template_kwargs.thinking_budget must be an integer, got {v}"
                )
            })?),
        };
        let fields = Self {
            thinking_budget,
            thinking_nudges: bool_field("thinking_nudges")?,
            tool_call_ends_thinking: bool_field("tool_call_ends_thinking")?,
            strict_thinking: bool_field("strict_thinking")?,
        };
        fields.check("chat_template_kwargs.")?;
        Ok(fields)
    }

    /// `self` where set, `other` elsewhere.
    fn or(self, other: Self) -> Self {
        Self {
            thinking_budget: self.thinking_budget.or(other.thinking_budget),
            thinking_nudges: self.thinking_nudges.or(other.thinking_nudges),
            tool_call_ends_thinking: self
                .tool_call_ends_thinking
                .or(other.tool_call_ends_thinking),
            strict_thinking: self.strict_thinking.or(other.strict_thinking),
        }
    }

    /// The settings these fields ask for over `defaults`; `default_budget`
    /// is the server's budget for the request (by its effort and turn), and
    /// `seed` picks the inserted texts' variants.
    fn resolve(
        &self,
        defaults: &ThinkingDefaults,
        default_budget: Option<usize>,
        seed: u64,
    ) -> ThinkingSettings {
        let budget = match self.thinking_budget {
            Some(b) if b < 0 => None,
            Some(b) => Some(b as usize),
            None => default_budget,
        };
        ThinkingSettings {
            budget,
            grace: defaults.grace,
            nudges: budget.is_some() && self.thinking_nudges.unwrap_or(defaults.nudges),
            tool_call_ends_thinking: self
                .tool_call_ends_thinking
                .unwrap_or(defaults.tool_call_ends_thinking),
            strict_thinking: self.strict_thinking.unwrap_or(defaults.strict_thinking),
            seed,
        }
    }
}

/// The server's thinking budget per template reasoning effort
/// (`--thinking-budget`): `low=8000,medium=8000,xhigh=16000` (`high` is
/// `xhigh`, as in requests), one number for every level, or `off` for none.
/// A level left out has no budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ThinkingBudgets {
    pub low: Option<usize>,
    pub medium: Option<usize>,
    pub xhigh: Option<usize>,
}

/// The largest thinking budget, grace window and tool-turn factor the
/// server takes (flags and runtime settings alike): far above any context,
/// so no product of them overflows.
pub const MAX_THINKING_TOKENS: usize = 1 << 20;
pub const MAX_TOOL_TURN_FACTOR: f64 = 100.0;

impl ThinkingBudgets {
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        if text == "off" {
            return Ok(Self::default());
        }
        if let Ok(all) = text.parse::<usize>() {
            ensure!(all > 0, "a thinking budget must be a positive token count");
            ensure!(
                all <= MAX_THINKING_TOKENS,
                "a thinking budget must be at most {MAX_THINKING_TOKENS} tokens"
            );
            return Ok(Self { low: Some(all), medium: Some(all), xhigh: Some(all) });
        }
        let mut budgets = Self::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (level, value) = part.split_once('=').with_context(|| {
                format!("thinking budget {part:?} is not level=tokens or a number")
            })?;
            let value: usize = value.trim().parse().with_context(|| {
                format!("thinking budget {part:?}: {value:?} is not a token count")
            })?;
            ensure!(
                value > 0,
                "thinking budget {part:?}: a budget must be a positive token count"
            );
            ensure!(
                value <= MAX_THINKING_TOKENS,
                "thinking budget {part:?}: a budget must be at most {MAX_THINKING_TOKENS} tokens"
            );
            let slot = match level.trim() {
                "low" => &mut budgets.low,
                "medium" => &mut budgets.medium,
                "high" | "xhigh" => &mut budgets.xhigh,
                other => bail!(
                    "unknown reasoning effort {other:?} in the thinking budget (low, medium, xhigh)"
                ),
            };
            *slot = Some(value);
        }
        Ok(budgets)
    }

    /// The budget at a template effort (`None`: the template's default,
    /// xhigh).
    pub fn at(&self, effort: Option<&str>) -> Option<usize> {
        match effort {
            Some("low") => self.low,
            Some("medium") => self.medium,
            _ => self.xhigh,
        }
    }
}

/// The server's defaults for the thinking controls (all off unless the
/// flags turn them on), for chat requests; a raw completion gets only what
/// it asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinkingDefaults {
    pub budgets: ThinkingBudgets,
    /// Scales the budget of a turn whose last message is a tool result
    /// (`--thinking-budget-tool-turn-factor`; 1 leaves it).
    pub tool_turn_factor: f64,
    pub nudges: bool,
    pub tool_call_ends_thinking: bool,
    pub strict_thinking: bool,
    pub grace: usize,
}

impl Default for ThinkingDefaults {
    fn default() -> Self {
        Self {
            budgets: ThinkingBudgets::default(),
            tool_turn_factor: 1.0,
            nudges: false,
            tool_call_ends_thinking: false,
            strict_thinking: false,
            grace: lily::thinking::DEFAULT_GRACE,
        }
    }
}

impl ThinkingDefaults {
    /// The checks the start and the runtime settings make: a tool-turn
    /// factor that is a positive number no larger than
    /// [`MAX_TOOL_TURN_FACTOR`], a grace of at most [`MAX_THINKING_TOKENS`].
    /// (The budgets are checked as they are parsed.)
    pub fn validate(&self) -> Result<()> {
        check_tool_turn_factor(self.tool_turn_factor)?;
        check_grace(self.grace)
    }

    /// The server's budget for a chat turn at `effort` (the template's,
    /// `None` for its default), after a tool result when `tool_turn`.
    pub fn budget(&self, effort: Option<&str>, tool_turn: bool) -> Option<usize> {
        let budget = self.budgets.at(effort)?;
        Some(if tool_turn {
            ((budget as f64 * self.tool_turn_factor).round() as usize).max(1)
        } else {
            budget
        })
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: StringOrVec,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default, deserialize_with = "null_as_false")]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(flatten)]
    pub sampling: SamplingFields,
    #[serde(default)]
    pub stop: Option<StringOrVec>,
    #[serde(default, deserialize_with = "null_as_false")]
    pub ignore_eos: bool,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub echo: Option<bool>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(flatten)]
    pub thinking_controls: ThinkingFields,
}

/// Server-side defaults a request may override.
#[derive(Debug, Clone)]
pub struct Defaults {
    pub sampling: SamplingParams,
    /// Whether chat prompts open a reasoning block unless the request says otherwise.
    pub thinking: bool,
    /// Template `reasoning_effort` (`low`, `medium`, `xhigh`) when thinking is on.
    pub reasoning_effort: Option<String>,
    pub thinking_controls: ThinkingDefaults,
    /// Identical tool calls in a row that end a chat turn (0: off).
    pub tool_loop_max_repeats: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Completion,
}

/// A validated request, ready for the engine.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub kind: Kind,
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_strings: Vec<String>,
    pub ignore_eos: bool,
    pub stream: bool,
    pub include_usage: bool,
    /// The chat prompt ends inside an open `<think>` block.
    pub thinking_open: bool,
    /// The thinking controls asked for ([`ThinkingSettings::any`] false when
    /// none). Chat requests only close thinking at a tool call when tools
    /// were offered: without them the call would come back as text.
    pub thinking: ThinkingSettings,
    /// Tools the model may call (`None` when none were offered or
    /// `tool_choice` is `none`).
    pub tools: Option<Vec<ToolSchema>>,
    /// Counts repeated tool calls, those of the history included; `None`
    /// when the server has the guard off.
    pub tool_loop: Option<ToolLoopGuard>,
    pub cache_key: Option<String>,
    /// The `max_tokens` the request asked for when it had to be clamped to
    /// the room the prompt leaves in the context (for the log).
    pub clamped_from: Option<usize>,
    /// The request's images in prompt order, preprocessed; their spans are
    /// runs of `<|image_pad|>` in `prompt`. Empty for text and Gemma 4.
    pub images: Vec<PreparedImage>,
    /// Gemma 4 / MedGemma 2 multimodal items (images and audio clips) in
    /// prompt order; empty for text and Qwen4.
    pub gemma4_media: Vec<PreparedGemma4Media>,
    /// Images decoded on the connection thread, the ones the memo did not
    /// know (for the log).
    pub images_decoded: usize,
    /// Wall time of parsing and preparing the request on the connection
    /// thread, images included (set by the caller, for the log).
    pub prepare_secs: f64,
    /// How many of the prompt's last tokens a follow-up's prompt does not
    /// repeat ([`lily::tokenizer::ChatPrompt::reply_suffix`]): the engine
    /// takes the prompt's checkpoint before them. 0 for completions, whose
    /// follow-ups the client renders.
    pub reply_suffix: usize,
    /// The compiled `response_format`; `None` for free text.
    pub constraint: Option<Structured>,
}

/// The completion budget a request gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub max_tokens: usize,
    /// Set when the request asked for more than the prompt leaves room for.
    pub clamped_from: Option<usize>,
}

/// A request's sampling: its fields over the server's `defaults` (the
/// runtime settings' snapshot the request was prepared from), validated.
pub(crate) fn resolve_sampling(
    fields: &SamplingFields,
    defaults: &SamplingParams,
) -> Result<SamplingParams> {
    let top_k = match fields.top_k {
        None => defaults.top_k,
        Some(k) if k < 0 => 0,
        Some(k) => k as usize,
    };
    let seed = match fields.seed {
        Some(s) => s as u64,
        None => {
            // Fresh entropy per request so repeated prompts do not replay.
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            t ^ (std::process::id() as u64).rotate_left(32)
        }
    };
    let params = SamplingParams {
        temperature: fields.temperature.unwrap_or(defaults.temperature),
        top_k,
        top_p: fields.top_p.unwrap_or(defaults.top_p),
        min_p: fields.min_p.unwrap_or(defaults.min_p),
        presence_penalty: fields.presence_penalty.unwrap_or(defaults.presence_penalty),
        frequency_penalty: fields
            .frequency_penalty
            .unwrap_or(defaults.frequency_penalty),
        repetition_penalty: fields
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty),
        seed,
        masked: false,
    };
    params.validate()?;
    Ok(params)
}

/// How many completion tokens a request may generate. A prompt that fills
/// the context is refused (nothing could be generated); a `max_tokens` the
/// prompt leaves no room for is clamped to that room, as OpenAI-compatible
/// servers do, and the response then ends with `finish_reason: "length"`.
fn resolve_budget(
    prompt_tokens: usize,
    requested: Option<usize>,
    max_seq: usize,
) -> Result<Budget> {
    ensure!(prompt_tokens > 0, "the prompt is empty");
    ensure!(
        prompt_tokens < max_seq,
        "prompt exceeds the server context: {prompt_tokens} prompt tokens, {max_seq} tokens of context \
         (at least one completion token must fit)"
    );
    let room = max_seq - prompt_tokens;
    match requested {
        Some(0) => bail!("max_tokens must be greater than zero"),
        Some(n) if n > room => Ok(Budget { max_tokens: room, clamped_from: Some(n) }),
        Some(n) => Ok(Budget { max_tokens: n, clamped_from: None }),
        None => Ok(Budget { max_tokens: room, clamped_from: None }),
    }
}

/// `--thinking-budget-tool-turn-factor`'s check.
pub fn check_tool_turn_factor(f: f64) -> Result<()> {
    ensure!(
        f.is_finite() && f > 0.0 && f <= MAX_TOOL_TURN_FACTOR,
        "--thinking-budget-tool-turn-factor must be a positive number of at most {MAX_TOOL_TURN_FACTOR}"
    );
    Ok(())
}

/// `--thinking-budget-grace`'s check.
pub fn check_grace(grace: usize) -> Result<()> {
    ensure!(
        grace <= MAX_THINKING_TOKENS,
        "--thinking-budget-grace must be at most {MAX_THINKING_TOKENS} tokens"
    );
    Ok(())
}

pub use lily::tokenizer::template_effort;

fn map_reasoning_effort(value: &str) -> Result<Option<Option<String>>> {
    // Outer None: no opinion. Some(None): thinking off. Some(Some(e)): effort.
    // Keep the canonical API effort level so ThinkingBudgets::at agrees with
    // the CLI default (`--reasoning-effort medium` -> medium budget);
    // `Tokenizer` maps to the model template's vocabulary (e.g. Qwen4's
    // `high`) when rendering the prompt.
    match value {
        "none" | "minimal" | "off" => Ok(Some(None)),
        "low" => Ok(Some(Some("low".into()))),
        "medium" => Ok(Some(Some("medium".into()))),
        "high" => Ok(Some(Some("high".into()))),
        "xhigh" | "max" => Ok(Some(Some("xhigh".into()))),
        _ => bail!(
            "unknown reasoning_effort {value:?}; use none, low, medium, high or xhigh"
        ),
    }
}

/// One request message as the chat template wants it: `text` is its content
/// already flattened ([`template_content`]; `message.content` is ignored),
/// `developer` becomes `system`, and an assistant turn carries its reasoning
/// and its tool calls with object arguments.
fn template_message(index: usize, message: InMessage, text: Value) -> Result<Value> {
    let mut value = match message.role.as_str() {
        "system" | "developer" => {
            serde_json::json!({"role": "system", "content": text})
        }
        "user" => serde_json::json!({"role": "user", "content": text}),
        "assistant" => {
            let mut v = serde_json::json!({"role": "assistant", "content": text});
            if let Some(r) = message.reasoning_content.or(message.reasoning) {
                v["reasoning_content"] = Value::String(r);
            }
            if let Some(calls) = &message.tool_calls {
                v["tool_calls"] = Value::Array(template_tool_calls(calls)?);
            }
            v
        }
        "tool" => {
            let mut v = serde_json::json!({"role": "tool", "content": text});
            if let Some(id) = message.tool_call_id {
                v["tool_call_id"] = Value::String(id);
            }
            v
        }
        other => bail!("message {index}: unsupported role {other:?}"),
    };
    if let Some(name) = message.name {
        value["name"] = Value::String(name);
    }
    Ok(value)
}

/// The messages of a text-only request as the chat template wants them
/// (what [`prepare_chat`] renders, for a whole recorded conversation in
/// [`super::transcript`]). An image is refused: a transcript has no tower
/// to expand its placeholders for.
pub fn template_messages(messages: Vec<InMessage>) -> Result<Vec<Value>> {
    messages
        .into_iter()
        .enumerate()
        .map(|(index, mut message)| {
            let items = message
                .content
                .take()
                .map(Content::into_items)
                .transpose()
                .with_context(|| format!("message {index}"))?
                .unwrap_or_default();
            ensure!(
                items.iter().all(|i| matches!(i, ContentItem::Text(_))),
                "message {index} carries an image, which a transcript does not render"
            );
            template_message(index, message, template_content(items))
        })
        .collect()
}

/// Validates a chat request and renders its prompt; `images` says what the
/// server takes as image content.
pub fn prepare_chat(
    request: ChatRequest,
    tokenizer: &Tokenizer,
    defaults: &Defaults,
    max_seq: usize,
    images: &ImagePolicy,
    grammars: &Grammars,
) -> Result<Prepared> {
    ensure!(request.n.is_none_or(|n| n == 1), "n must be 1");
    ensure!(!request.logprobs.unwrap_or(false), "logprobs are not supported");
    let schema = match &request.response_format {
        Some(format) => structured::requested_schema(format)?,
        None => None,
    };
    ensure!(!request.messages.is_empty(), "messages must not be empty");
    ensure!(
        request.stream || request.stream_options.is_none(),
        "stream_options requires stream: true"
    );

    // Thinking and effort: chat_template_kwargs win, then the top-level
    // fields, then the server defaults.
    let kwargs = request.chat_template_kwargs.as_ref().and_then(Value::as_object);
    let mut enable_thinking = defaults.thinking;
    let mut effort = defaults.reasoning_effort.clone();
    if let Some(value) = &request.reasoning_effort {
        match map_reasoning_effort(value)? {
            Some(None) => enable_thinking = false,
            Some(Some(e)) => {
                enable_thinking = true;
                effort = Some(e);
            }
            None => {}
        }
    }
    if let Some(flag) = request.enable_thinking {
        enable_thinking = flag;
    }
    let mut preserve_thinking = None;
    if let Some(kwargs) = kwargs {
        if let Some(flag) = kwargs.get("enable_thinking").and_then(Value::as_bool) {
            enable_thinking = flag;
        }
        if let Some(value) = kwargs.get("reasoning_effort").and_then(Value::as_str) {
            match map_reasoning_effort(value)? {
                Some(None) => enable_thinking = false,
                Some(Some(e)) => effort = Some(e),
                None => {}
            }
        }
        if let Some(flag) = kwargs.get("preserve_thinking").and_then(Value::as_bool) {
            preserve_thinking = Some(flag);
        }
    }
    request.thinking_controls.check("")?;
    let thinking_fields = match kwargs {
        Some(kwargs) => {
            ThinkingFields::from_kwargs(kwargs)?.or(request.thinking_controls.clone())
        }
        None => request.thinking_controls.clone(),
    };

    let tool_choice_none = request
        .tool_choice
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(|c| c == "none");
    let tools_json: Option<Vec<Value>> = match &request.tools {
        Some(tools) if !tools.is_empty() && !tool_choice_none => Some(tools.clone()),
        _ => None,
    };
    let tools = tools_json.as_deref().map(ToolSchema::from_request).transpose()?;
    if schema.is_some() {
        ensure!(
            tools.is_none(),
            "response_format cannot be combined with tools; send tool_choice \"none\" \
             or leave the tools out"
        );
        ensure!(
            !request.ignore_eos,
            "response_format cannot be combined with ignore_eos: the end of the JSON \
             value ends the answer"
        );
    }

    let mut messages = Vec::with_capacity(request.messages.len());
    let mut prepared_images: Vec<PreparedImage> = Vec::new();
    let mut gemma4_media: Vec<PreparedGemma4Media> = Vec::new();
    let mut grids: Vec<(usize, usize)> = Vec::new();
    let mut images_decoded = 0;
    for (index, mut message) in request.messages.into_iter().enumerate() {
        let mut items = message
            .content
            .take()
            .map(Content::into_items)
            .transpose()
            .with_context(|| format!("message {index}"))?
            .unwrap_or_default();
        if items.iter().any(|i| matches!(i, ContentItem::Image(_))) {
            if let Err(why) = &images.available {
                bail!("message {index} carries an image: {why}");
            }
            ensure!(
                message.role == "user",
                "message {index}: images are accepted in user messages only (got role {:?})",
                message.role
            );
        }
        if items.iter().any(|i| matches!(i, ContentItem::Audio { .. })) {
            if let Err(why) = &images.audio_available {
                bail!("message {index} carries audio: {why}");
            }
            ensure!(
                message.role == "user",
                "message {index}: audio is accepted in user messages only (got role {:?})",
                message.role
            );
        }
        for item in &mut items {
            match item {
                ContentItem::Text(_) => {}
                ContentItem::Image(url) => match &images.mode {
                    MediaMode::Qwen4 => {
                        let k = prepared_images.len() + 1;
                        let (pixels, identity) =
                            prepare_image(std::mem::take(url), k, images)?;
                        if matches!(pixels, ImagePixels::Ready(_)) {
                            images_decoded += 1;
                        }
                        grids.push((identity.grid_h, identity.grid_w));
                        // The span is filled in after tokenisation.
                        prepared_images.push(PreparedImage {
                            pixels,
                            span: ImageSpan {
                                start: 0,
                                len: 0,
                                grid_h: identity.grid_h,
                                grid_w: identity.grid_w,
                            },
                            digest: identity.digest,
                        });
                    }
                    MediaMode::Gemma4 { vision, .. } => {
                        let vcfg = vision.as_deref().with_context(|| {
                            format!(
                                "message {index}: loaded mmproj carries no vision encoder"
                            )
                        })?;
                        let k = gemma4_media.len() + 1;
                        let data = parse_embedding_image_data_uri(url)
                            .with_context(|| format!("image {k}"))?;
                        let max_soft = gemma4_image_max_soft(vcfg, &images.limits);
                        let v = preprocess_image_bytes(
                            &data.bytes,
                            &images.limits,
                            vcfg,
                            max_soft,
                            Some(70),
                        )
                        .with_context(|| format!("image {k} ({})", data.media_type))?;
                        let digest = gemma4_image_digest(&v);
                        images_decoded += 1;
                        gemma4_media.push(PreparedGemma4Media {
                            payload: Gemma4MediaPayload::Image(v),
                            spans: Vec::new(),
                            digest,
                        });
                    }
                    MediaMode::Glimmer { vision } => {
                        let vcfg = vision.as_deref().with_context(|| {
                            format!(
                                "message {index}: loaded mmproj carries no vision encoder"
                            )
                        })?;
                        let k = gemma4_media.len() + 1;
                        let data = parse_embedding_image_data_uri(url)
                            .with_context(|| format!("image {k}"))?;
                        let v = lily::glimmer::vision::preprocess_image_bytes(
                            &data.bytes,
                            &images.limits,
                            vcfg,
                        )
                        .with_context(|| format!("image {k} ({})", data.media_type))?;
                        let digest = glimmer_image_digest(&v);
                        images_decoded += 1;
                        gemma4_media.push(PreparedGemma4Media {
                            payload: Gemma4MediaPayload::Image(v),
                            spans: Vec::new(),
                            digest,
                        });
                    }
                },
                ContentItem::Audio { data, format } => match &images.mode {
                    MediaMode::Qwen4 | MediaMode::Glimmer { .. } => {
                        bail!("message {index}: audio is not supported by this model");
                    }
                    MediaMode::Gemma4 { audio, .. } => {
                        let acfg = audio.as_deref().with_context(|| {
                            format!(
                                "message {index}: loaded mmproj carries no audio encoder"
                            )
                        })?;
                        let k = gemma4_media.len() + 1;
                        let raw = decode_audio_input(data, format.as_deref())
                            .with_context(|| format!("audio {k}"))?;
                        let pcm = decode_audio_pcm16k(&raw)
                            .with_context(|| format!("decoding audio {k}"))?;
                        let chunks = compute_gemma4a_log_mel(&pcm, acfg)
                            .with_context(|| format!("audio {k} mel spectrogram"))?;
                        ensure!(
                            !chunks.is_empty(),
                            "audio {k} produced zero mel frames"
                        );
                        let digest = gemma4_audio_digest(&chunks);
                        images_decoded += 1;
                        gemma4_media.push(PreparedGemma4Media {
                            payload: Gemma4MediaPayload::Audio(chunks),
                            spans: Vec::new(),
                            digest,
                        });
                    }
                },
            }
        }
        messages.push(template_message(index, message, template_content(items))?);
    }
    let last_role = messages.last().and_then(|m| m["role"].as_str()).unwrap_or("");
    ensure!(
        matches!(last_role, "user" | "tool"),
        "the final message must have role user or tool (got {last_role:?})"
    );

    // Message text is encoded as text: a special token's spelling in it (a
    // model answer quoting `<|image_pad|>`, a tool result writing
    // `<|im_end|>`) never becomes the special token.
    let rendered = tokenizer
        .encode_chat_prompt(&ChatRender {
            messages: &messages,
            tools: tools_json.as_deref(),
            enable_thinking,
            reasoning_effort: if enable_thinking { effort.as_deref() } else { None },
            preserve_thinking,
        })
        .context("rendering the chat template")?;
    // Counted from the end: the media placeholders expanded below all lie
    // before it (the engine checks that again).
    let reply_suffix = rendered.reply_suffix;
    let mut prompt = rendered.ids;
    match &images.mode {
        MediaMode::Qwen4 => match PlaceholderIds::from_tokenizer(tokenizer) {
            Some(ids) if grids.is_empty() => check_placeholders(&prompt, &ids, 0)?,
            Some(ids) => {
                let (expanded, spans) = expand_image_pads(&prompt, &ids, &grids)?;
                prompt = expanded;
                for (image, span) in prepared_images.iter_mut().zip(spans) {
                    image.span = span;
                }
            }
            None => ensure!(
                prepared_images.is_empty(),
                "this checkpoint's tokenizer has no image placeholder token"
            ),
        },
        MediaMode::Gemma4 { .. } => {
            match Gemma4PlaceholderIds::from_tokenizer(tokenizer) {
                Some(ids) => {
                    prompt =
                        expand_gemma4_placeholders(&prompt, &ids, &mut gemma4_media)?;
                }
                None => ensure!(
                    gemma4_media.is_empty(),
                    "this checkpoint's tokenizer has no Gemma 4 media placeholder tokens"
                ),
            }
        }
        MediaMode::Glimmer { .. } => {
            match GlimmerPlaceholderIds::from_tokenizer(tokenizer) {
                Some(ids) => {
                    prompt =
                        expand_glimmer_placeholders(&prompt, &ids, &mut gemma4_media)?;
                }
                None => ensure!(
                    gemma4_media.is_empty(),
                    "this checkpoint's tokenizer has no Glimmer media placeholder tokens"
                ),
            }
        }
    }
    let budget = resolve_budget(
        prompt.len(),
        request.max_completion_tokens.or(request.max_tokens),
        max_seq,
    )?;
    let sampling = resolve_sampling(&request.sampling, &defaults.sampling)?;
    let mut thinking = thinking_fields.resolve(
        &defaults.thinking_controls,
        defaults.thinking_controls.budget(
            if enable_thinking { effort.as_deref() } else { None },
            last_role == "tool",
        ),
        sampling.seed,
    );
    thinking.tool_call_ends_thinking &= tools.is_some();
    thinking.strict_thinking &= enable_thinking && !request.ignore_eos;
    let nano = tokenizer.tool_grammar() == super::tools::ToolGrammar::Mistral5;
    if nano || tokenizer.tool_grammar() == super::tools::ToolGrammar::Glimmer {
        // The model settings in the prompt control reasoning. The generic
        // injection code only understands <think> and </think>.
        thinking = Default::default();
    }
    let mut thinking_open = enable_thinking || nano;
    let constraint = match schema {
        Some(schema) => {
            // The grammar starts where the reasoning ends, so go by what the
            // prompt really opens: not every template follows the flag.
            let tail = &prompt[prompt.len().saturating_sub(4)..];
            thinking_open = opens_thinking(&tokenizer.decode(tail, false)?);
            // An end of turn inside the block would leave no answer.
            thinking.strict_thinking = thinking_open;
            // Nor may a call that no tool was offered for be moved out of the
            // reasoning: the grammar has no place for it.
            thinking.tool_call_ends_thinking = false;
            Some(grammars.compile(tokenizer, schema, thinking_open)?)
        }
        None => None,
    };
    Ok(Prepared {
        kind: Kind::Chat,
        prompt,
        max_tokens: budget.max_tokens,
        sampling,
        stop_strings: stop_strings(request.stop),
        ignore_eos: request.ignore_eos,
        stream: request.stream,
        include_usage: request
            .stream_options
            .and_then(|o| o.include_usage)
            .unwrap_or(false),
        // Even low effort can emit a [THINK] block. The parser checks
        // the opener and otherwise passes the answer straight through.
        thinking_open,
        thinking,
        tools,
        tool_loop: ToolLoopGuard::new(defaults.tool_loop_max_repeats, &messages),
        cache_key: request.prompt_cache_key,
        clamped_from: budget.clamped_from,
        images: prepared_images,
        gemma4_media,
        images_decoded,
        prepare_secs: 0.0,
        reply_suffix,
        constraint,
    })
}

/// Validates a raw text completion request. The prompt is encoded as given:
/// special tokens spelled in it stay special, since a client sending a raw
/// prompt renders the template itself (unlike chat, where only the
/// server's template writes them).
pub fn prepare_completion(
    request: CompletionRequest,
    tokenizer: &Tokenizer,
    defaults: &Defaults,
    max_seq: usize,
) -> Result<Prepared> {
    ensure!(request.n.is_none_or(|n| n == 1), "n must be 1");
    ensure!(
        request.logprobs.as_ref().is_none_or(Value::is_null),
        "logprobs are not supported"
    );
    ensure!(!request.echo.unwrap_or(false), "echo is not supported");
    ensure!(
        request.stream || request.stream_options.is_none(),
        "stream_options requires stream: true"
    );
    let prompts = request.prompt.into_vec();
    ensure!(prompts.len() == 1, "exactly one prompt string is supported");
    let prompt = tokenizer.encode(&prompts[0])?;
    // OpenAI's completions default is 16 tokens.
    let budget =
        resolve_budget(prompt.len(), Some(request.max_tokens.unwrap_or(16)), max_seq)?;
    let sampling = resolve_sampling(&request.sampling, &defaults.sampling)?;
    // A raw prompt gets exactly the controls it asks for: the server's
    // defaults are for chat, and the engine applies them only when the
    // prompt ends with `<think>\n`.
    request.thinking_controls.check("")?;
    let mut thinking = request.thinking_controls.resolve(
        &ThinkingDefaults {
            grace: defaults.thinking_controls.grace,
            ..ThinkingDefaults::default()
        },
        None,
        sampling.seed,
    );
    thinking.strict_thinking &= !request.ignore_eos;
    Ok(Prepared {
        kind: Kind::Completion,
        prompt,
        max_tokens: budget.max_tokens,
        sampling,
        stop_strings: stop_strings(request.stop),
        ignore_eos: request.ignore_eos,
        stream: request.stream,
        include_usage: request
            .stream_options
            .and_then(|o| o.include_usage)
            .unwrap_or(false),
        thinking_open: false,
        thinking,
        tools: None,
        tool_loop: None,
        cache_key: request.prompt_cache_key,
        clamped_from: budget.clamped_from,
        images: Vec::new(),
        gemma4_media: Vec::new(),
        images_decoded: 0,
        prepare_secs: 0.0,
        reply_suffix: 0,
        constraint: None,
    })
}

#[cfg(test)]
pub(super) fn resolve_budget_for_test(
    prompt: usize,
    requested: Option<usize>,
    max_seq: usize,
) -> Result<Budget> {
    resolve_budget(prompt, requested, max_seq)
}

/// The response's `usage` object. `reasoning_tokens` is `Some` wherever a
/// reasoning block is possible (chat completions), 0 when none was
/// generated, and lands in `completion_tokens_details` next to the draft
/// head's accepted and rejected counts, which appear only when drafts ran.
pub(super) fn usage(
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    speculation: Option<Speculation>,
) -> Value {
    let mut usage = serde_json::json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    });
    let mut details = serde_json::Map::new();
    if let Some(reasoning) = reasoning_tokens {
        details.insert("reasoning_tokens".into(), reasoning.into());
    }
    if let Some(s) = speculation {
        details.insert("accepted_prediction_tokens".into(), s.accepted.into());
        details.insert(
            "rejected_prediction_tokens".into(),
            (s.drafted - s.accepted).into(),
        );
    }
    if !details.is_empty() {
        usage["completion_tokens_details"] = Value::Object(details);
    }
    usage
}

/// OpenAI `input_audio` payload (raw base64 or `data:audio/...;base64,...` URI).
#[derive(Deserialize, Debug, Clone)]
pub struct InputAudio {
    pub data: String,
    #[serde(default)]
    pub format: Option<String>,
}

/// Ordered content part accepted inside a multimodal `POST /v1/embeddings` item.
#[derive(Deserialize, Debug, Clone)]
pub struct EmbeddingContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrl>,
    #[serde(default)]
    pub input_audio: Option<InputAudio>,
    #[serde(default)]
    pub audio_url: Option<ImageUrl>,
    #[serde(default)]
    pub video_url: Option<ImageUrl>,
}

/// Multimodal `{"content": [...]}` object matching OpenAI / `llama-server` embeddings.
#[derive(Deserialize, Debug, Clone)]
pub struct EmbeddingContentObj {
    pub content: Vec<EmbeddingContentPart>,
}

/// One element of a mixed multimodal/text batch in `POST /v1/embeddings`.
#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum EmbeddingBatchItem {
    Text(String),
    ContentObj(EmbeddingContentObj),
    Parts(Vec<EmbeddingContentPart>),
}

/// Input accepted by OpenAI & multimodal `POST /v1/embeddings`: string, array of
/// strings, token-id array, batch of token-id arrays, `{content: [...]}`, array of
/// content parts, or mixed batch of text / multimodal items.
#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Many(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
    ContentObj(EmbeddingContentObj),
    Parts(Vec<EmbeddingContentPart>),
    MixedBatch(Vec<EmbeddingBatchItem>),
}

/// Server multimodal capabilities and preprocessing limits for `/v1/embeddings`.
#[derive(Debug, Clone)]
pub struct EmbeddingMmPolicy {
    pub vision: std::result::Result<VisionConfig, String>,
    pub audio: std::result::Result<AudioConfig, String>,
    pub image_limits: ImageLimits,
    pub default_image_max_soft_tokens: usize,
    pub default_video: VideoOptions,
    /// The largest image or frame budget the loaded model takes; the engine
    /// lowers it before it is ready.
    pub max_soft_tokens: Arc<AtomicUsize>,
}

impl EmbeddingMmPolicy {
    pub fn text_only(why: &str) -> Self {
        Self {
            vision: Err(why.to_owned()),
            audio: Err(why.to_owned()),
            image_limits: ImageLimits::default(),
            default_image_max_soft_tokens: DEFAULT_IMAGE_MAX_SOFT_TOKENS,
            default_video: VideoOptions::default(),
            max_soft_tokens: Arc::new(AtomicUsize::new(MAX_SOFT_TOKENS)),
        }
    }
}

/// Wire request body for OpenAI-compatible & multimodal `POST /v1/embeddings`.
#[derive(Deserialize, Debug, Clone)]
pub struct EmbeddingRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub image_max_soft_tokens: Option<usize>,
    #[serde(default)]
    pub video_fps: Option<f32>,
    #[serde(default)]
    pub video_max_frames: Option<usize>,
    #[serde(default)]
    pub video_max_soft_tokens: Option<usize>,
    #[serde(default)]
    pub video_timestamps: Option<bool>,
    #[serde(default)]
    pub video_include_audio: Option<bool>,
    #[serde(default)]
    pub normalize: Option<bool>,
}

/// Output wire encoding requested on `/v1/embeddings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingFormat {
    Float,
    Base64,
}

impl EmbeddingRequest {
    /// Whether preparing this request may decode media, whose host memory the
    /// server admits one request at a time.
    pub fn may_decode_media(&self) -> bool {
        matches!(
            self.input,
            EmbeddingInput::ContentObj(_)
                | EmbeddingInput::Parts(_)
                | EmbeddingInput::MixedBatch(_)
        )
    }
}

/// Validated payload kind carried by [`PreparedEmbedding`].
#[derive(Debug, Clone)]
pub enum PreparedEmbeddingKind {
    Tokens(Vec<Vec<u32>>),
    Multimodal(Vec<MultimodalInput>),
}

/// Validated, preprocessed `/v1/embeddings` request ready for the GPU engine.
#[derive(Debug, Clone)]
pub struct PreparedEmbedding {
    pub kind: PreparedEmbeddingKind,
    pub prompt_tokens: usize,
    pub format: EmbeddingFormat,
    pub dimensions: Option<usize>,
    pub normalize: bool,
}

impl PreparedEmbedding {
    pub fn len(&self) -> usize {
        match &self.kind {
            PreparedEmbeddingKind::Tokens(seqs) => seqs.len(),
            PreparedEmbeddingKind::Multimodal(inputs) => inputs.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Host heap bytes held by decoded vision/audio tensors in this request.
    pub fn decoded_media_bytes(&self) -> usize {
        let vision_bytes = |v: &lily::embeddinggemma2::media::VisionInput| {
            v.patches.len() * std::mem::size_of::<f32>()
                + (v.pos_x.len() + v.pos_y.len()) * std::mem::size_of::<u32>()
        };
        let audio_bytes = |chunks: &[lily::embeddinggemma2::media::AudioMelChunk]| {
            chunks
                .iter()
                .map(|c| c.data.len() * std::mem::size_of::<f32>())
                .sum::<usize>()
        };
        match &self.kind {
            PreparedEmbeddingKind::Tokens(_) => 0,
            PreparedEmbeddingKind::Multimodal(inputs) => inputs
                .iter()
                .flat_map(|inp| inp.parts.iter())
                .map(|part| match part {
                    MultimodalPart::Text(_) => 0,
                    MultimodalPart::Image(v) => vision_bytes(v),
                    MultimodalPart::Audio(chunks) => audio_bytes(chunks),
                    MultimodalPart::Video { decoded, .. } => {
                        decoded.frames.iter().map(vision_bytes).sum::<usize>()
                            + audio_bytes(&decoded.audio)
                    }
                })
                .sum(),
        }
    }
}

/// Validate output options before either embedding engine decodes media
/// or admits work to its GPU queue. Keep an omitted dimension distinct.
pub(crate) fn embedding_options(
    encoding: Option<&str>,
    dimensions: Option<usize>,
    normalize: Option<bool>,
    max_dim: usize,
) -> Result<(EmbeddingFormat, Option<usize>, bool)> {
    let format = match encoding {
        None | Some("float") => EmbeddingFormat::Float,
        Some("base64") => EmbeddingFormat::Base64,
        Some(other) => {
            bail!(
                "unsupported encoding_format {other:?} (expected \"float\" or \"base64\")"
            )
        }
    };
    if let Some(d) = dimensions {
        ensure!(
            (1..=max_dim).contains(&d),
            "dimensions {d} out of range 1..={}",
            max_dim
        );
    }
    Ok((format, dimensions, normalize.unwrap_or(true)))
}

fn validate_embedding_header(
    request: &EmbeddingRequest,
    cfg: &lily::embeddinggemma2::config::Config,
) -> Result<(EmbeddingFormat, Option<usize>, bool)> {
    embedding_options(
        request.encoding_format.as_deref(),
        request.dimensions,
        request.normalize,
        cfg.embd_out,
    )
}

fn validate_token_sequences(
    sequences: &[Vec<u32>],
    cfg: &lily::embeddinggemma2::config::Config,
) -> Result<usize> {
    let mut prompt_tokens = 0usize;
    for (idx, seq) in sequences.iter().enumerate() {
        ensure!(!seq.is_empty(), "input sequence {idx} must not be empty");
        ensure!(
            seq.len() <= cfg.context_length,
            "input sequence {idx} length {} exceeds context_length {}",
            seq.len(),
            cfg.context_length
        );
        for &id in seq {
            ensure!(
                (id as usize) < cfg.vocab,
                "token id {id} out of range 0..{}",
                cfg.vocab
            );
        }
        prompt_tokens = prompt_tokens
            .checked_add(seq.len())
            .filter(|&n| n <= MAX_REQUEST_TOKENS)
            .with_context(|| {
                format!("request exceeds {MAX_REQUEST_TOKENS} total tokens")
            })?;
    }
    Ok(prompt_tokens)
}

fn resolve_mm_options(
    request: &EmbeddingRequest,
    mm: &EmbeddingMmPolicy,
) -> Result<(usize, VideoOptions)> {
    let max_soft = mm.max_soft_tokens.load(Ordering::Acquire);
    let image_max_soft =
        request.image_max_soft_tokens.unwrap_or(mm.default_image_max_soft_tokens);
    ensure!(
        (1..=max_soft).contains(&image_max_soft),
        "image_max_soft_tokens must be in 1..={max_soft}"
    );

    let fps = request.video_fps.unwrap_or(mm.default_video.fps);
    ensure!(
        fps > 0.0 && fps <= MAX_VIDEO_FPS,
        "video_fps must be > 0 and <= {MAX_VIDEO_FPS}"
    );

    let max_frames = request.video_max_frames.unwrap_or(mm.default_video.max_frames);
    ensure!(
        (1..=MAX_VIDEO_FRAMES).contains(&max_frames),
        "video_max_frames must be in 1..={MAX_VIDEO_FRAMES}"
    );

    let max_soft_tokens_per_frame = request
        .video_max_soft_tokens
        .unwrap_or(mm.default_video.max_soft_tokens_per_frame);
    ensure!(
        (1..=max_soft).contains(&max_soft_tokens_per_frame),
        "video_max_soft_tokens must be in 1..={max_soft}"
    );

    let video_opts = VideoOptions {
        fps,
        max_frames,
        overflow: mm.default_video.overflow,
        max_soft_tokens_per_frame,
        add_timestamps: request
            .video_timestamps
            .unwrap_or(mm.default_video.add_timestamps),
        include_audio: request
            .video_include_audio
            .unwrap_or(mm.default_video.include_audio),
    };
    Ok((image_max_soft, video_opts))
}

/// Media tokens one request may decode to, over all its items. Each costs up
/// to 28 KB of host memory before the engine sees it.
const MAX_REQUEST_MEDIA_TOKENS: usize = 32_768;
/// Total prompt tokens across all items in one embedding request, so a single
/// 2,048-item text batch cannot hold the engine thread for tens of minutes.
const MAX_REQUEST_TOKENS: usize = 131_072;
/// Items in one `input` array (OpenAI's limit).
const MAX_REQUEST_ITEMS: usize = 2048;

/// Image, audio and video parts in one request: each costs a decode, during
/// which other media requests wait.
const MAX_REQUEST_MEDIA_PARTS: usize = 128;
/// Wall-clock budget across all media decodes in one request, checked before
/// each media part starts so a multi-part request cannot hold the media lock
/// for hours.
const MAX_REQUEST_DECODE_WALL: Duration = Duration::from_secs(180);

/// Bounds the content parts over all items, before any is decoded.
fn ensure_part_counts(input: &EmbeddingInput) -> Result<()> {
    let lists: Vec<&[EmbeddingContentPart]> = match input {
        EmbeddingInput::ContentObj(obj) => vec![&obj.content],
        EmbeddingInput::Parts(parts) => vec![parts],
        EmbeddingInput::MixedBatch(items) => items
            .iter()
            .filter_map(|item| match item {
                EmbeddingBatchItem::Text(_) => None,
                EmbeddingBatchItem::ContentObj(obj) => Some(obj.content.as_slice()),
                EmbeddingBatchItem::Parts(parts) => Some(parts.as_slice()),
            })
            .collect(),
        _ => return Ok(()),
    };
    let parts: usize = lists.iter().map(|l| l.len()).sum();
    ensure!(
        parts <= MAX_REQUEST_ITEMS,
        "the request has more than {MAX_REQUEST_ITEMS} content parts"
    );
    let media = lists
        .iter()
        .flat_map(|l| l.iter())
        .filter(|p| !matches!(p.kind.as_str(), "text" | "input_text"))
        .count();
    ensure!(
        media <= MAX_REQUEST_MEDIA_PARTS,
        "the request has more than {MAX_REQUEST_MEDIA_PARTS} media parts"
    );
    Ok(())
}

fn ensure_item_count(n: usize) -> Result<()> {
    ensure!(n <= MAX_REQUEST_ITEMS, "input has more than {MAX_REQUEST_ITEMS} items");
    Ok(())
}

/// Soft tokens a decoded media part puts into its sequence.
fn media_tokens(part: &MultimodalPart) -> usize {
    match part {
        MultimodalPart::Text(_) => 0,
        MultimodalPart::Image(v) => v.soft_tokens,
        MultimodalPart::Audio(chunks) => chunks.iter().map(|c| c.n_out_tokens).sum(),
        MultimodalPart::Video { decoded, .. } => {
            decoded.frames.iter().map(|f| f.soft_tokens).sum::<usize>()
                + decoded.audio.iter().map(|c| c.n_out_tokens).sum::<usize>()
        }
    }
}

/// Shared atomic budget across parallel media decodes within one request.
/// Once any part exceeds the token/wall-clock cap or fails, `cancelled` flips
/// so sibling workers skip decoding and the first root error is returned.
struct MediaDecodeBudget {
    used: AtomicUsize,
    cancelled: AtomicBool,
    deadline: Instant,
}

impl MediaDecodeBudget {
    fn new(deadline: Instant) -> Self {
        Self { used: AtomicUsize::new(0), cancelled: AtomicBool::new(false), deadline }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn check_deadline(&self) -> Result<()> {
        if Instant::now() >= self.deadline {
            self.cancel();
            bail!(
                "media decoding exceeded the {} s request budget",
                MAX_REQUEST_DECODE_WALL.as_secs()
            );
        }
        Ok(())
    }

    fn charge(&self, tokens: usize) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let prev = self.used.fetch_add(tokens, Ordering::AcqRel);
        if prev.checked_add(tokens).is_none_or(|total| total > MAX_REQUEST_MEDIA_TOKENS)
        {
            self.cancel();
            bail!("the request's media exceeds {MAX_REQUEST_MEDIA_TOKENS} tokens");
        }
        Ok(())
    }
}

fn decode_mm_part(
    part: EmbeddingContentPart,
    mm: &EmbeddingMmPolicy,
    image_max_soft: usize,
    video_opts: &VideoOptions,
    budget: &MediaDecodeBudget,
) -> Result<Option<MultimodalPart>> {
    let is_media = !matches!(part.kind.as_str(), "text" | "input_text");
    if is_media {
        if budget.is_cancelled() {
            return Ok(None);
        }
        budget.check_deadline()?;
    }
    let decoded = (|| -> Result<MultimodalPart> {
        match part.kind.as_str() {
            "text" | "input_text" => {
                Ok(MultimodalPart::Text(part.text.unwrap_or_default()))
            }
            "image_url" | "input_image" => {
                let vcfg =
                    mm.vision.as_ref().map_err(|why| anyhow::anyhow!("{why}"))?;
                let url = part.image_url.with_context(|| {
                    format!("content part type {:?} has no image_url", part.kind)
                })?;
                let media = parse_embedding_image_data_uri(url.url())?;
                let vis = preprocess_image_bytes(
                    &media.bytes,
                    &mm.image_limits,
                    vcfg,
                    image_max_soft,
                    None,
                )?;
                Ok(MultimodalPart::Image(vis))
            }
            "input_audio" => {
                let acfg = mm.audio.as_ref().map_err(|why| anyhow::anyhow!("{why}"))?;
                let ia = part
                    .input_audio
                    .context("content part type \"input_audio\" has no input_audio")?;
                let bytes = decode_audio_input(&ia.data, ia.format.as_deref())?;
                let pcm = decode_audio_pcm16k(&bytes)?;
                let chunks = compute_gemma4a_log_mel(&pcm, acfg)?;
                Ok(MultimodalPart::Audio(chunks))
            }
            "audio_url" => {
                let acfg = mm.audio.as_ref().map_err(|why| anyhow::anyhow!("{why}"))?;
                let url = part
                    .audio_url
                    .context("content part type \"audio_url\" has no audio_url")?;
                let media = parse_audio_data_uri(url.url())?;
                let pcm = decode_audio_pcm16k(&media.bytes)?;
                let chunks = compute_gemma4a_log_mel(&pcm, acfg)?;
                Ok(MultimodalPart::Audio(chunks))
            }
            "video_url" => {
                let vcfg =
                    mm.vision.as_ref().map_err(|why| anyhow::anyhow!("{why}"))?;
                let url = part
                    .video_url
                    .context("content part type \"video_url\" has no video_url")?;
                ensure!(
                    video_opts.max_frames * video_opts.max_soft_tokens_per_frame
                        <= MAX_REQUEST_MEDIA_TOKENS,
                    "video_max_frames * video_max_soft_tokens exceeds \
                     {MAX_REQUEST_MEDIA_TOKENS}"
                );
                let media = parse_video_data_uri(url.url())?;
                let acfg = mm.audio.as_ref().ok();
                let decoded = decode_video(
                    &media.bytes,
                    video_opts,
                    &mm.image_limits,
                    vcfg,
                    acfg,
                    None,
                )?;
                Ok(MultimodalPart::Video {
                    decoded,
                    add_timestamps: video_opts.add_timestamps,
                })
            }
            other => bail!(
                "content part type {other:?} is not supported (text, input_text, \
                 image_url, input_image, input_audio, audio_url, and video_url)"
            ),
        }
    })();
    match decoded {
        Ok(part) => {
            budget.charge(media_tokens(&part))?;
            Ok(Some(part))
        }
        Err(err) => {
            budget.cancel();
            Err(err)
        }
    }
}

fn prepare_mm_item(
    parts: Vec<EmbeddingContentPart>,
    mm: &EmbeddingMmPolicy,
    image_max_soft: usize,
    video_opts: &VideoOptions,
    budget: &MediaDecodeBudget,
    parallel_parts: bool,
) -> Result<Option<MultimodalInput>> {
    ensure!(!parts.is_empty(), "content parts must not be empty");
    let media_count = parts
        .iter()
        .filter(|p| !matches!(p.kind.as_str(), "text" | "input_text"))
        .count();
    if parallel_parts && media_count >= 2 {
        let results: Vec<Result<Option<MultimodalPart>>> = parts
            .into_par_iter()
            .map(|part| decode_mm_part(part, mm, image_max_soft, video_opts, budget))
            .collect();
        let mut out = Vec::with_capacity(results.len());
        for res in results {
            match res? {
                Some(part) => out.push(part),
                None => return Ok(None),
            }
        }
        return Ok(Some(MultimodalInput { parts: out }));
    }
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        match decode_mm_part(part, mm, image_max_soft, video_opts, budget)? {
            Some(p) => out.push(p),
            None => return Ok(None),
        }
    }
    Ok(Some(MultimodalInput { parts: out }))
}

/// Validates an [`EmbeddingRequest`], encodes text or decodes/preprocesses
/// multimodal inputs on the HTTP thread, and checks total token bounds.
pub fn prepare_embedding(
    request: EmbeddingRequest,
    tokenizer: &lily::embeddinggemma2::tokenizer::EmbeddingTokenizer,
    cfg: &lily::embeddinggemma2::config::Config,
    mm: &EmbeddingMmPolicy,
) -> Result<PreparedEmbedding> {
    let (format, dimensions, normalize) = validate_embedding_header(&request, cfg)?;
    let (image_max_soft, video_opts) = resolve_mm_options(&request, mm)?;

    ensure_part_counts(&request.input)?;
    let budget = MediaDecodeBudget::new(Instant::now() + MAX_REQUEST_DECODE_WALL);
    let (kind, prompt_tokens) = match request.input {
        EmbeddingInput::Single(s) => {
            let seqs = vec![tokenizer.encode(&s)?];
            let pt = validate_token_sequences(&seqs, cfg)?;
            (PreparedEmbeddingKind::Tokens(seqs), pt)
        }
        EmbeddingInput::Many(texts) => {
            ensure!(!texts.is_empty(), "input must not be empty");
            ensure_item_count(texts.len())?;
            let seqs = if texts.len() >= 8 {
                let total_tokens = AtomicUsize::new(0);
                let aborted = AtomicBool::new(false);
                let results: Vec<Result<Option<Vec<u32>>>> = texts
                    .par_iter()
                    .map(|text| {
                        if aborted.load(Ordering::Acquire) {
                            return Ok(None);
                        }
                        let seq = match tokenizer.encode(text) {
                            Ok(s) => s,
                            Err(e) => {
                                aborted.store(true, Ordering::Release);
                                return Err(e);
                            }
                        };
                        let prev = total_tokens.fetch_add(seq.len(), Ordering::AcqRel);
                        if prev
                            .checked_add(seq.len())
                            .is_none_or(|n| n > MAX_REQUEST_TOKENS)
                        {
                            aborted.store(true, Ordering::Release);
                            bail!("request exceeds {MAX_REQUEST_TOKENS} total tokens");
                        }
                        Ok(Some(seq))
                    })
                    .collect();
                let mut seqs = Vec::with_capacity(results.len());
                for res in results {
                    if let Some(seq) = res? {
                        seqs.push(seq);
                    }
                }
                seqs
            } else {
                let mut seqs = Vec::with_capacity(texts.len());
                for text in &texts {
                    seqs.push(tokenizer.encode(text)?);
                }
                seqs
            };
            let prompt_tokens = validate_token_sequences(&seqs, cfg)?;
            (PreparedEmbeddingKind::Tokens(seqs), prompt_tokens)
        }
        EmbeddingInput::Tokens(ids) => {
            let seqs = vec![ids];
            let pt = validate_token_sequences(&seqs, cfg)?;
            (PreparedEmbeddingKind::Tokens(seqs), pt)
        }
        EmbeddingInput::TokenBatch(batches) => {
            ensure!(!batches.is_empty(), "input must not be empty");
            ensure_item_count(batches.len())?;
            let pt = validate_token_sequences(&batches, cfg)?;
            (PreparedEmbeddingKind::Tokens(batches), pt)
        }
        EmbeddingInput::ContentObj(obj) => {
            let mm_in = prepare_mm_item(
                obj.content,
                mm,
                image_max_soft,
                &video_opts,
                &budget,
                true,
            )?
            .context("media decoding cancelled")?;
            let pt = count_multimodal_tokens(tokenizer, &mm_in)?;
            ensure!(
                pt <= cfg.context_length,
                "input sequence 0 length {pt} exceeds context_length {}",
                cfg.context_length
            );
            (PreparedEmbeddingKind::Multimodal(vec![mm_in]), pt)
        }
        EmbeddingInput::Parts(parts) => {
            let mm_in =
                prepare_mm_item(parts, mm, image_max_soft, &video_opts, &budget, true)?
                    .context("media decoding cancelled")?;
            let pt = count_multimodal_tokens(tokenizer, &mm_in)?;
            ensure!(
                pt <= cfg.context_length,
                "input sequence 0 length {pt} exceeds context_length {}",
                cfg.context_length
            );
            (PreparedEmbeddingKind::Multimodal(vec![mm_in]), pt)
        }
        EmbeddingInput::MixedBatch(items) => {
            ensure!(!items.is_empty(), "input must not be empty");
            ensure_item_count(items.len())?;
            let decode_item =
                |item: EmbeddingBatchItem| -> Result<Option<MultimodalInput>> {
                    match item {
                        EmbeddingBatchItem::Text(s) => Ok(Some(MultimodalInput {
                            parts: vec![MultimodalPart::Text(s)],
                        })),
                        EmbeddingBatchItem::ContentObj(obj) => prepare_mm_item(
                            obj.content,
                            mm,
                            image_max_soft,
                            &video_opts,
                            &budget,
                            false,
                        ),
                        EmbeddingBatchItem::Parts(parts) => prepare_mm_item(
                            parts,
                            mm,
                            image_max_soft,
                            &video_opts,
                            &budget,
                            false,
                        ),
                    }
                };
            let mm_inputs: Vec<MultimodalInput> = if items.len() > 1 {
                let results: Vec<Result<Option<MultimodalInput>>> =
                    items.into_par_iter().map(decode_item).collect();
                let mut out = Vec::with_capacity(results.len());
                for res in results {
                    if let Some(mm_in) = res? {
                        out.push(mm_in);
                    }
                }
                out
            } else {
                let mut out = Vec::with_capacity(1);
                for item in items {
                    let mm_in = match item {
                        EmbeddingBatchItem::Text(s) => {
                            MultimodalInput { parts: vec![MultimodalPart::Text(s)] }
                        }
                        EmbeddingBatchItem::ContentObj(obj) => prepare_mm_item(
                            obj.content,
                            mm,
                            image_max_soft,
                            &video_opts,
                            &budget,
                            true,
                        )?
                        .context("media decoding cancelled")?,
                        EmbeddingBatchItem::Parts(parts) => prepare_mm_item(
                            parts,
                            mm,
                            image_max_soft,
                            &video_opts,
                            &budget,
                            true,
                        )?
                        .context("media decoding cancelled")?,
                    };
                    out.push(mm_in);
                }
                out
            };

            let token_counts: Vec<usize> = if mm_inputs.len() >= 8 {
                mm_inputs
                    .par_iter()
                    .map(|mm_in| count_multimodal_tokens(tokenizer, mm_in))
                    .collect::<Result<Vec<_>>>()?
            } else {
                mm_inputs
                    .iter()
                    .map(|mm_in| count_multimodal_tokens(tokenizer, mm_in))
                    .collect::<Result<Vec<_>>>()?
            };
            let mut prompt_tokens = 0usize;
            for (idx, pt) in token_counts.into_iter().enumerate() {
                ensure!(
                    pt <= cfg.context_length,
                    "input sequence {idx} length {pt} exceeds context_length {}",
                    cfg.context_length
                );
                prompt_tokens = prompt_tokens
                    .checked_add(pt)
                    .filter(|&n| n <= MAX_REQUEST_TOKENS)
                    .with_context(|| {
                        format!("request exceeds {MAX_REQUEST_TOKENS} total tokens")
                    })?;
            }
            (PreparedEmbeddingKind::Multimodal(mm_inputs), prompt_tokens)
        }
    };

    Ok(PreparedEmbedding { kind, prompt_tokens, format, dimensions, normalize })
}

/// Validates pre-tokenized embedding sequences against `cfg` (for tests or
/// direct callers without text tokenization).
#[cfg(test)]
pub(super) fn validate_prepared_tokens(
    request: EmbeddingRequest,
    cfg: &lily::embeddinggemma2::config::Config,
) -> Result<PreparedEmbedding> {
    let (format, dimensions, normalize) = validate_embedding_header(&request, cfg)?;
    let sequences = match request.input {
        EmbeddingInput::Tokens(ids) => vec![ids],
        EmbeddingInput::TokenBatch(batches) => {
            ensure!(!batches.is_empty(), "input must not be empty");
            batches
        }
        EmbeddingInput::Single(_)
        | EmbeddingInput::Many(_)
        | EmbeddingInput::ContentObj(_)
        | EmbeddingInput::Parts(_)
        | EmbeddingInput::MixedBatch(_) => {
            bail!("expected token IDs when no tokenizer is provided")
        }
    };
    let prompt_tokens = validate_token_sequences(&sequences, cfg)?;
    Ok(PreparedEmbedding {
        kind: PreparedEmbeddingKind::Tokens(sequences),
        prompt_tokens,
        format,
        dimensions,
        normalize,
    })
}

/// Formats normalized embedding vectors into an OpenAI `/v1/embeddings` JSON
/// response (`float` array or base64 little-endian `f32` string per item).
pub fn embedding_response(
    model: &str,
    vectors: Vec<Vec<f32>>,
    format: EmbeddingFormat,
    prompt_tokens: usize,
) -> Value {
    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vec)| {
            let embedding = match format {
                EmbeddingFormat::Float => serde_json::json!(vec),
                EmbeddingFormat::Base64 => Value::String(
                    super::data_uri::encode_base64(bytemuck::cast_slice(&vec)),
                ),
            };
            serde_json::json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();
    serde_json::json!({
        "object": "list",
        "data": data,
        "model": model,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        }
    })
}

#[cfg(test)]
#[path = "../tests/unit/serve/api.rs"]
mod tests;
