//! OpenAI-compatible HTTP server for Mistral Multimodal Embed (`POST /v1/embeddings`).
//!
//! Serves `/health`, `/v1/models`, and `POST /v1/embeddings` on the same
//! minimal HTTP/1.1 transport (`crate::http`) and loopback/API-key
//! security guards as the generative server.
//!
//! Concurrent requests are coalesced on the engine thread via
//! [`crate::embedding::Coalescer`]: the worker blocks on `recv()` for the first
//! live job and immediately drains additional compatible queued jobs via
//! non-blocking `try_recv()` (zero wait for a lone request), bounded by
//! independent ceilings on items, text tokens, image patches, and video frames
//! while preserving strict FIFO admission order and per-job isolation.
//!
//! Supported `POST /v1/embeddings` request shapes:
//! - Standard OpenAI text inputs:
//!   - `"input": "a photo of a windmill"`
//!   - `"input": ["text 1", "text 2"]`
//!   - `"input": [1, 4079, 2]` or `"input": [[1, 4079, 2], [1, 1097, 2]]`
//! - Multimodal inputs (single object or array mixing any modalities):
//!   - `{"type": "text", "text": "..."}`
//!   - `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`
//!     (or `"image_url": "data:..."` or `{"type": "image", ...}`)
//!   - `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`
//!     (or `{"type": "video", "frames": ["data:image/jpeg;base64,...", ...]}`)
//!
//! Optional request fields:
//! - `encoding_format`: `"float"` (default) or `"base64"` (little-endian IEEE-754 f32)
//! - `dimensions`: `1..=1024` (default `1024`; re-normalizes after truncation when `normalize` is true)
//! - `normalize`: `true` (default) or `false`
//! - `image_size`: longest-edge pixels for images (default from `preprocessor_config.json`, 448)
//! - `image_transform`: `"keep_ratio"` (default) | `"squash"` | `"center_crop"`
//! - `video_size`: longest-edge pixels for video frames (default 224)
//! - `video_num_frames`: sampled frames per video (default 16)

use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use lily::metal::MetalContext;
use lily::mistral_embed::config::{PreprocessDefaults, TransformKind};
use lily::mistral_embed::model::MistralEmbedModel;
use lily::mistral_embed::preprocess::{
    ImagePreprocessOptions, MAX_RESIZE_EDGE, MAX_VIDEO_FRAMES, PreprocessedImage,
    PreprocessedVideo, decode_video_bytes, preprocess_image_bytes,
    preprocess_video_frames,
};
use lily::mistral_embed::tokenizer::EmbedTokenizer;
use lily::qwen4exp::image::{ImageLimits, decode_image};

use crate::api::{EmbeddingFormat, embedding_options, embedding_response};
pub use crate::data_uri::encode_base64;
use crate::data_uri::{decode_base64, parse_image_data_uri};
pub use crate::embedding::{BatchCaps, BatchCost, ReplyRx, ReplyTx, reply_channel};
use crate::{ServeOptions, dashboard, embedding, http, lenient_json};

const MAX_EMBED_BODY_BYTES: usize = 256 << 20;
const MAX_BATCH_ITEMS: usize = 1024;
const MODEL_ID: &str = "mistral-multimodal-embed-1b";

/// Default super-batch ceilings for GPUs without matrix units (M1/M4):
/// keeps text scratch ~200 MB, vision scratch ~150 MB, and every Vulkan/ANE
/// submission well below the GPU watchdog budget.
const NON_MU_BATCH_CAPS: BatchCaps = BatchCaps {
    max_items: 128,
    max_tokens: 4096,
    max_image_patches: 4096,
    max_video_frames: 32,
};

/// Default super-batch ceilings for matrix-unit GPUs (M5 Max / M5 Ultra):
/// matches EmbeddingGemma2's 8192-token ceiling and packs up to 8 full
/// 448x448 images (~300 MB scratch) or 4 16-frame videos per super-batch.
const MU_BATCH_CAPS: BatchCaps = BatchCaps {
    max_items: 256,
    max_tokens: 8192,
    max_image_patches: 8192,
    max_video_frames: 64,
};

/// Returns the default super-batch admission ceilings for the active GPU tier.
pub fn default_batch_caps(matrix_units: bool) -> BatchCaps {
    if matrix_units { MU_BATCH_CAPS } else { NON_MU_BATCH_CAPS }
}

#[derive(Deserialize)]
struct EmbedRequest {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    normalize: Option<bool>,
    #[serde(default)]
    image_size: Option<usize>,
    #[serde(default)]
    image_transform: Option<String>,
    #[serde(default)]
    video_size: Option<usize>,
    #[serde(default)]
    video_num_frames: Option<usize>,
}

/// One input item submitted to the Mistral Embed engine worker.
pub enum PreparedItem {
    /// Raw text string to be tokenized by the engine backend.
    Text(String),
    /// Raw client token IDs to be validated and EOS-normalized by the backend.
    Tokens(Vec<u32>),
    /// Token IDs already encoded/normalized on an HTTP worker thread so the
    /// single engine thread does not serialize tokenization across requests.
    NormalizedTokens(Vec<u32>),
    /// Preprocessed BF16 image patch grid ready for GPU upload.
    Image(PreprocessedImage),
    /// Preprocessed video frames ready for vision + temporal encoding.
    Video(PreprocessedVideo),
}

/// One client embedding request queued for the engine worker.
pub struct EmbedJob {
    pub items: Vec<PreparedItem>,
    pub normalize: bool,
    pub dimensions: usize,
    pub reply: ReplyTx<Result<EmbedReply>>,
}

/// Engine response for a single [`EmbedJob`].
#[derive(Debug)]
pub struct EmbedReply {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
    pub elapsed_ms: f64,
}

/// Inference backend interface for Mistral Multimodal Embed.
///
/// Implemented by [`MistralEmbedModel`] for production GPU/ANE serving and by
/// deterministic test backends for unit/integration testing without hardware.
pub trait EmbedBackend {
    fn projection_dim(&self) -> usize;
    fn spatial_merge_size(&self) -> usize;
    fn text_vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    fn encode_text(&self, text: &str) -> Result<Vec<u32>>;
    fn normalize_token_ids(&self, ids: Vec<u32>) -> Result<Vec<u32>>;
    fn embed_token_batches(
        &self,
        seqs: &[&[u32]],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>>;
    fn embed_images(
        &self,
        images: &[PreprocessedImage],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>>;
    fn embed_videos(
        &self,
        videos: &[PreprocessedVideo],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>>;
}

impl EmbedBackend for MistralEmbedModel {
    fn projection_dim(&self) -> usize {
        self.config().projection_dim
    }

    fn spatial_merge_size(&self) -> usize {
        self.config().spatial_merge_size
    }

    fn text_vocab_size(&self) -> usize {
        self.config().text_vocab_size
    }

    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id
    }

    fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer().encode(text)
    }

    fn normalize_token_ids(&self, ids: Vec<u32>) -> Result<Vec<u32>> {
        self.tokenizer().normalize_token_ids(ids, self.config().text_vocab_size)
    }

    fn embed_token_batches(
        &self,
        seqs: &[&[u32]],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        MistralEmbedModel::embed_token_batches(self, seqs, normalize)
    }

    fn embed_images(
        &self,
        images: &[PreprocessedImage],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        MistralEmbedModel::embed_images(self, images, normalize)
    }

    fn embed_videos(
        &self,
        videos: &[PreprocessedVideo],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        MistralEmbedModel::embed_videos(self, videos, normalize)
    }
}

/// Formats an [`EmbedReply`] into an OpenAI `/v1/embeddings` JSON payload with
/// `timings.elapsed_ms`.
pub fn format_embed_response(
    model_name: &str,
    reply: EmbedReply,
    encoding: EmbeddingFormat,
) -> Value {
    let mut response =
        embedding_response(model_name, reply.embeddings, encoding, reply.prompt_tokens);
    response["timings"] = json!({"elapsed_ms": reply.elapsed_ms});
    response
}

/// Runs the blocking HTTP embedding server until interrupted.
pub fn run(model_dir: &Path, options: ServeOptions) -> Result<()> {
    let bind_addr = resolve_bind(&options.bind)?;
    let api_key = options.api_key.as_ref().map(|k| k.as_str().to_owned());
    if !bind_addr.ip().is_loopback() && api_key.is_none() {
        bail!("--bind {} is not loopback and requires --api-key-file", options.bind);
    }

    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("binding http://{bind_addr}"))?;
    let local_addr = listener.local_addr()?;

    let cfg = lily::mistral_embed::config::Config::from_dir(model_dir)?;
    let defaults = PreprocessDefaults::from_dir(model_dir);
    let tokenizer = EmbedTokenizer::from_dir(model_dir, cfg.eos_token_id)?;

    let (ready_engine, ready) = mpsc::sync_channel(1);
    let model_dir_owned = model_dir.to_path_buf();

    // Engine thread owns the GPU/ANE context and model.
    let (tx, engine_thread) = embedding::worker(
        options.queue.max(1),
        move |rx: mpsc::Receiver<EmbedJob>| -> Result<()> {
            let ctx = MetalContext::new().context("creating GPU context")?;
            let caps = default_batch_caps(ctx.matrix_units());
            let model = MistralEmbedModel::load(ctx, &model_dir_owned)?;
            let _ = ready_engine.send(());
            eprintln!(
                "ready: serving {MODEL_ID} on http://{local_addr} (POST /v1/embeddings)"
            );
            run_worker_loop(&model, rx, caps);
            Ok(())
        },
    )?;
    // The sender drops on an early load error or panic. Join for the cause.
    if ready.recv().is_err() {
        return engine_thread.join().map_err(|_| anyhow!("engine thread panicked"))?;
    }

    let shared = Arc::new(ServerState {
        cfg,
        defaults,
        tokenizer,
        port: local_addr.port(),
        loopback_listener: local_addr.ip().is_loopback(),
        bound_ip: local_addr.ip(),
        api_key,
        tx,
    });

    embedding::listen(
        listener,
        options.queue.max(1),
        shared,
        || engine_thread.is_finished(),
        |stream| {
            let _ = send_err(
                stream,
                503,
                "server_error",
                "too many open connections; retry later",
                true,
            );
        },
        |st, stream| handle_connection(stream, st),
    );
    engine_thread.join().map_err(|_| anyhow!("engine thread panicked"))?
}

struct ServerState {
    cfg: lily::mistral_embed::config::Config,
    defaults: PreprocessDefaults,
    tokenizer: EmbedTokenizer,
    port: u16,
    loopback_listener: bool,
    bound_ip: IpAddr,
    api_key: Option<String>,
    tx: mpsc::SyncSender<EmbedJob>,
}

/// Modality compatibility lane for cross-request coalescing.
///
/// Keeping text-only, image, and video jobs in separate lanes prevents fast
/// text requests from waiting behind heavy vision/video passes while allowing
/// same-lane and mixed-within-lane requests to pack their shared towers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchLane {
    TextOnly,
    Image,
    Video,
}

impl BatchLane {
    fn from_cost(cost: BatchCost) -> Self {
        if cost.video_frames > 0 {
            Self::Video
        } else if cost.image_patches > 0 {
            Self::Image
        } else {
            Self::TextOnly
        }
    }
}

enum ReadyItem {
    Tokens(Vec<u32>),
    Image(PreprocessedImage),
    Video(PreprocessedVideo),
}

struct ReadyJob {
    items: Vec<ReadyItem>,
    normalize: bool,
    dimensions: usize,
    prompt_tokens: usize,
    cost: BatchCost,
    lane: BatchLane,
    reply: ReplyTx<Result<EmbedReply>>,
}

struct BatchAcc {
    lane: BatchLane,
    cost: BatchCost,
}

struct JobMeta {
    normalize: bool,
    dimensions: usize,
    prompt_tokens: usize,
    reply: ReplyTx<Result<EmbedReply>>,
}

/// Runs the coalescing engine worker loop until `rx` is closed and drained.
///
/// Blocks on `recv()` for the first live job, then immediately drains
/// compatible queued jobs via `try_recv()` without sleeping, preserving strict
/// FIFO order when a job exceeds `caps` or belongs to a different modality lane.
pub fn run_worker_loop(
    backend: &dyn EmbedBackend,
    rx: mpsc::Receiver<EmbedJob>,
    caps: BatchCaps,
) {
    let mut coalescer: embedding::Coalescer<ReadyJob> = embedding::Coalescer::new();
    while let Some(batch) = coalescer.next_batch(
        &rx,
        |raw| raw.reply.is_closed(),
        |ready| ready.reply.is_closed(),
        |raw| prepare_job(backend, raw),
        |(reply, err)| {
            let _ = reply.send(Err(err));
        },
        |head| BatchAcc { lane: head.lane, cost: head.cost },
        |acc, next| {
            if next.lane != acc.lane {
                return false;
            }
            let Some(combined) = caps.try_add(acc.cost, next.cost) else {
                return false;
            };
            acc.cost = combined;
            true
        },
    ) {
        run_super_batch(backend, caps, batch);
    }
}

/// Validates and prepares one [`EmbedJob`] in isolation so preprocessing or
/// tokenization errors fail only that job and never poison its batch.
fn prepare_job(
    backend: &dyn EmbedBackend,
    job: EmbedJob,
) -> std::result::Result<ReadyJob, (ReplyTx<Result<EmbedReply>>, anyhow::Error)> {
    let EmbedJob { items, normalize, dimensions, reply } = job;
    match prepare_job_items(backend, items, dimensions) {
        Ok((ready_items, prompt_tokens, cost)) => {
            let lane = BatchLane::from_cost(cost);
            Ok(ReadyJob {
                items: ready_items,
                normalize,
                dimensions,
                prompt_tokens,
                cost,
                lane,
                reply,
            })
        }
        Err(err) => Err((reply, err)),
    }
}

fn prepare_job_items(
    backend: &dyn EmbedBackend,
    items: Vec<PreparedItem>,
    dimensions: usize,
) -> Result<(Vec<ReadyItem>, usize, BatchCost)> {
    ensure!(!items.is_empty(), "input must contain at least one item");
    let full_dim = backend.projection_dim();
    ensure!(
        dimensions >= 1 && dimensions <= full_dim,
        "dimensions {dimensions} out of range 1..={full_dim}"
    );
    let merge = backend.spatial_merge_size();
    ensure!(merge > 0, "invalid spatial_merge_size {merge}");
    let merge_sq = merge * merge;
    let vocab_size = backend.text_vocab_size();
    let eos = backend.eos_token_id();

    let mut ready = Vec::with_capacity(items.len());
    let mut prompt_tokens = 0usize;
    let mut cost = BatchCost { items: items.len(), ..BatchCost::default() };

    for item in items {
        match item {
            PreparedItem::Text(s) => {
                let ids = backend.encode_text(&s)?;
                ensure!(!ids.is_empty(), "tokenizer produced an empty sequence");
                prompt_tokens = prompt_tokens
                    .checked_add(ids.len())
                    .context("prompt token count overflow")?;
                cost.tokens = cost
                    .tokens
                    .checked_add(ids.len())
                    .context("batch token count overflow")?;
                ready.push(ReadyItem::Tokens(ids));
            }
            PreparedItem::Tokens(ids) => {
                let norm = backend.normalize_token_ids(ids)?;
                ensure!(!norm.is_empty(), "empty token id sequence");
                prompt_tokens = prompt_tokens
                    .checked_add(norm.len())
                    .context("prompt token count overflow")?;
                cost.tokens = cost
                    .tokens
                    .checked_add(norm.len())
                    .context("batch token count overflow")?;
                ready.push(ReadyItem::Tokens(norm));
            }
            PreparedItem::NormalizedTokens(ids) => {
                ensure!(!ids.is_empty(), "empty token id sequence");
                let mut has_eos = false;
                for &id in &ids {
                    ensure!(
                        (id as usize) < vocab_size,
                        "token id {id} out of range (vocab_size {vocab_size})"
                    );
                    if id == eos {
                        has_eos = true;
                    }
                }
                ensure!(
                    has_eos,
                    "normalized token sequence missing eos_token_id={eos}"
                );
                prompt_tokens = prompt_tokens
                    .checked_add(ids.len())
                    .context("prompt token count overflow")?;
                cost.tokens = cost
                    .tokens
                    .checked_add(ids.len())
                    .context("batch token count overflow")?;
                ready.push(ReadyItem::Tokens(ids));
            }
            PreparedItem::Image(img) => {
                validate_preprocessed_image(&img, merge)?;
                let patches = img.num_patches();
                prompt_tokens = prompt_tokens
                    .checked_add(patches / merge_sq)
                    .context("prompt token count overflow")?;
                cost.image_patches = cost
                    .image_patches
                    .checked_add(patches)
                    .context("batch image patch count overflow")?;
                ready.push(ReadyItem::Image(img));
            }
            PreparedItem::Video(vid) => {
                ensure!(!vid.frames.is_empty(), "video clip has zero frames");
                let (gh, gw) = (vid.frames[0].grid_h, vid.frames[0].grid_w);
                for (fi, frame) in vid.frames.iter().enumerate() {
                    validate_preprocessed_image(frame, merge)
                        .with_context(|| format!("invalid video frame {fi}"))?;
                    ensure!(
                        frame.grid_h == gh && frame.grid_w == gw,
                        "video frame {fi} grid {}x{} does not match {gh}x{gw}",
                        frame.grid_h,
                        frame.grid_w
                    );
                }
                let per_frame = (gh * gw) / merge_sq;
                let vid_tokens = per_frame
                    .checked_mul(vid.frames.len())
                    .context("video token count overflow")?;
                prompt_tokens = prompt_tokens
                    .checked_add(vid_tokens)
                    .context("prompt token count overflow")?;
                cost.video_frames = cost
                    .video_frames
                    .checked_add(vid.frames.len())
                    .context("batch video frame count overflow")?;
                ready.push(ReadyItem::Video(vid));
            }
        }
    }

    Ok((ready, prompt_tokens, cost))
}

fn validate_preprocessed_image(img: &PreprocessedImage, merge: usize) -> Result<()> {
    let patches = img
        .grid_h
        .checked_mul(img.grid_w)
        .context("preprocessed image patch grid overflow")?;
    ensure!(patches > 0, "preprocessed image has zero patches");
    ensure!(
        img.grid_h.is_multiple_of(merge) && img.grid_w.is_multiple_of(merge),
        "preprocessed image grid {}x{} is not divisible by spatial_merge_size {merge}",
        img.grid_h,
        img.grid_w
    );
    ensure!(img.row_width > 0, "preprocessed image has zero row_width");
    let expected_len = patches
        .checked_mul(img.row_width)
        .context("preprocessed image buffer length overflow")?;
    ensure!(
        img.patches_bf16.len() == expected_len,
        "preprocessed image buffer length {} != expected {} ({patches} patches * row_width {})",
        img.patches_bf16.len(),
        expected_len,
        img.row_width
    );
    Ok(())
}

/// Executes a coalesced super-batch across the text, image, and video towers
/// and fans results back out to each job's slice, dimensions, and normalization.
fn run_super_batch(backend: &dyn EmbedBackend, caps: BatchCaps, jobs: Vec<ReadyJob>) {
    let live_jobs: Vec<ReadyJob> =
        jobs.into_iter().filter(|j| !j.reply.is_closed()).collect();
    if live_jobs.is_empty() {
        return;
    }

    let t0 = Instant::now();
    let full_dim = backend.projection_dim();
    // Let the GPU L2-normalize directly when every job in the super-batch
    // wants full-dimension normalized outputs; otherwise fetch raw f32
    // projections and apply per-job Matryoshka truncation/normalization on CPU.
    let gpu_norm = live_jobs.iter().all(|j| j.normalize && j.dimensions == full_dim);

    let num_jobs = live_jobs.len();
    let mut metas = Vec::with_capacity(num_jobs);
    let mut job_outputs: Vec<Vec<Option<Vec<f32>>>> = Vec::with_capacity(num_jobs);
    let mut job_errors: Vec<Option<String>> = vec![None; num_jobs];

    let mut text_slots: Vec<(usize, usize)> = Vec::new();
    let mut text_seqs: Vec<Vec<u32>> = Vec::new();
    let mut img_slots: Vec<(usize, usize)> = Vec::new();
    let mut imgs: Vec<PreprocessedImage> = Vec::new();
    let mut vid_slots: Vec<(usize, usize)> = Vec::new();
    let mut vids: Vec<PreprocessedVideo> = Vec::new();

    for (job_idx, job) in live_jobs.into_iter().enumerate() {
        job_outputs.push(vec![None; job.items.len()]);
        metas.push(JobMeta {
            normalize: job.normalize,
            dimensions: job.dimensions,
            prompt_tokens: job.prompt_tokens,
            reply: job.reply,
        });
        for (item_idx, item) in job.items.into_iter().enumerate() {
            match item {
                ReadyItem::Tokens(ids) => {
                    text_slots.push((job_idx, item_idx));
                    text_seqs.push(ids);
                }
                ReadyItem::Image(img) => {
                    img_slots.push((job_idx, item_idx));
                    imgs.push(img);
                }
                ReadyItem::Video(vid) => {
                    vid_slots.push((job_idx, item_idx));
                    vids.push(vid);
                }
            }
        }
    }

    if !text_seqs.is_empty() {
        match run_text_chunked(backend, &text_seqs, caps, gpu_norm) {
            Ok(embs) => {
                scatter_embeddings(
                    &text_slots,
                    embs,
                    &metas,
                    full_dim,
                    gpu_norm,
                    &mut job_outputs,
                    &mut job_errors,
                );
            }
            Err(err) => {
                let msg = format!("{err:#}");
                for &(job_idx, _) in &text_slots {
                    if job_errors[job_idx].is_none() {
                        job_errors[job_idx] = Some(msg.clone());
                    }
                }
            }
        }
    }

    if !imgs.is_empty() {
        match run_images_chunked(backend, &imgs, caps, gpu_norm) {
            Ok(embs) => {
                scatter_embeddings(
                    &img_slots,
                    embs,
                    &metas,
                    full_dim,
                    gpu_norm,
                    &mut job_outputs,
                    &mut job_errors,
                );
            }
            Err(err) => {
                let msg = format!("{err:#}");
                for &(job_idx, _) in &img_slots {
                    if job_errors[job_idx].is_none() {
                        job_errors[job_idx] = Some(msg.clone());
                    }
                }
            }
        }
    }

    if !vids.is_empty() {
        match run_videos_chunked(backend, &vids, caps, gpu_norm) {
            Ok(embs) => {
                scatter_embeddings(
                    &vid_slots,
                    embs,
                    &metas,
                    full_dim,
                    gpu_norm,
                    &mut job_outputs,
                    &mut job_errors,
                );
            }
            Err(err) => {
                let msg = format!("{err:#}");
                for &(job_idx, _) in &vid_slots {
                    if job_errors[job_idx].is_none() {
                        job_errors[job_idx] = Some(msg.clone());
                    }
                }
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    for ((meta, outputs), err_opt) in metas.into_iter().zip(job_outputs).zip(job_errors)
    {
        if meta.reply.is_closed() {
            continue;
        }
        let res = match err_opt {
            Some(msg) => Err(anyhow!("{msg}")),
            None => outputs
                .into_iter()
                .map(|o| o.context("missing embedding output"))
                .collect::<Result<Vec<_>>>()
                .map(|embeddings| EmbedReply {
                    embeddings,
                    prompt_tokens: meta.prompt_tokens,
                    elapsed_ms,
                }),
        };
        let _ = meta.reply.send(res);
    }
}

fn scatter_embeddings(
    slots: &[(usize, usize)],
    embs: Vec<Vec<f32>>,
    metas: &[JobMeta],
    full_dim: usize,
    gpu_norm: bool,
    job_outputs: &mut [Vec<Option<Vec<f32>>>],
    job_errors: &mut [Option<String>],
) {
    if embs.len() != slots.len() {
        let msg = format!(
            "backend returned {} embeddings for {} inputs",
            embs.len(),
            slots.len()
        );
        for &(job_idx, _) in slots {
            if job_errors[job_idx].is_none() {
                job_errors[job_idx] = Some(msg.clone());
            }
        }
        return;
    }
    for (&(job_idx, item_idx), emb) in slots.iter().zip(embs) {
        let meta = &metas[job_idx];
        let needs_renorm = meta.normalize && !gpu_norm;
        let final_emb = if meta.dimensions < full_dim || needs_renorm {
            embedding::finalize_embedding(emb, meta.dimensions, needs_renorm)
        } else {
            emb
        };
        job_outputs[job_idx][item_idx] = Some(final_emb);
    }
}

fn run_text_chunked(
    backend: &dyn EmbedBackend,
    seqs: &[Vec<u32>],
    caps: BatchCaps,
    gpu_norm: bool,
) -> Result<Vec<Vec<f32>>> {
    let total_tokens: usize = seqs.iter().map(Vec::len).sum();
    if seqs.len() <= caps.max_items && total_tokens <= caps.max_tokens {
        let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
        return backend.embed_token_batches(&refs, gpu_norm);
    }

    // Fallback for a single oversized request that exceeds caps on its own:
    // partition its sequences into contiguous sub-batches bounded by caps.
    let mut out = Vec::with_capacity(seqs.len());
    let mut start = 0usize;
    while start < seqs.len() {
        let mut end = start + 1;
        let mut tokens = seqs[start].len();
        while end < seqs.len()
            && (end - start) < caps.max_items
            && tokens.saturating_add(seqs[end].len()) <= caps.max_tokens
        {
            tokens += seqs[end].len();
            end += 1;
        }
        let refs: Vec<&[u32]> = seqs[start..end].iter().map(Vec::as_slice).collect();
        let chunk = backend.embed_token_batches(&refs, gpu_norm)?;
        ensure!(
            chunk.len() == end - start,
            "backend returned {} embeddings for {} text inputs",
            chunk.len(),
            end - start
        );
        out.extend(chunk);
        start = end;
    }
    Ok(out)
}

fn run_images_chunked(
    backend: &dyn EmbedBackend,
    imgs: &[PreprocessedImage],
    caps: BatchCaps,
    gpu_norm: bool,
) -> Result<Vec<Vec<f32>>> {
    let total_patches: usize = imgs.iter().map(PreprocessedImage::num_patches).sum();
    if imgs.len() <= caps.max_items && total_patches <= caps.max_image_patches {
        return backend.embed_images(imgs, gpu_norm);
    }

    let mut out = Vec::with_capacity(imgs.len());
    let mut start = 0usize;
    while start < imgs.len() {
        let mut end = start + 1;
        let mut patches = imgs[start].num_patches();
        while end < imgs.len()
            && (end - start) < caps.max_items
            && patches.saturating_add(imgs[end].num_patches()) <= caps.max_image_patches
        {
            patches += imgs[end].num_patches();
            end += 1;
        }
        let chunk = backend.embed_images(&imgs[start..end], gpu_norm)?;
        ensure!(
            chunk.len() == end - start,
            "backend returned {} embeddings for {} image inputs",
            chunk.len(),
            end - start
        );
        out.extend(chunk);
        start = end;
    }
    Ok(out)
}

fn run_videos_chunked(
    backend: &dyn EmbedBackend,
    vids: &[PreprocessedVideo],
    caps: BatchCaps,
    gpu_norm: bool,
) -> Result<Vec<Vec<f32>>> {
    let total_frames: usize = vids.iter().map(|v| v.frames.len()).sum();
    if vids.len() <= caps.max_items && total_frames <= caps.max_video_frames {
        return backend.embed_videos(vids, gpu_norm);
    }

    let mut out = Vec::with_capacity(vids.len());
    let mut start = 0usize;
    while start < vids.len() {
        let mut end = start + 1;
        let mut frames = vids[start].frames.len();
        while end < vids.len()
            && (end - start) < caps.max_items
            && frames.saturating_add(vids[end].frames.len()) <= caps.max_video_frames
        {
            frames += vids[end].frames.len();
            end += 1;
        }
        let chunk = backend.embed_videos(&vids[start..end], gpu_norm)?;
        ensure!(
            chunk.len() == end - start,
            "backend returned {} embeddings for {} video inputs",
            chunk.len(),
            end - start
        );
        out.extend(chunk);
        start = end;
    }
    Ok(out)
}

fn handle_connection(stream: TcpStream, st: &ServerState) {
    let (mut req, body) = match http::read_head_within(
        &stream,
        MAX_EMBED_BODY_BYTES,
        http::Deadlines::default(),
    ) {
        Ok(pair) => pair,
        Err(e) => {
            let status = http_read_error_status(&e);
            let _ = send_err(
                stream,
                status,
                "invalid_request_error",
                &format!("{e:#}"),
                true,
            );
            return;
        }
    };

    let path = req.path.split('?').next().unwrap_or(req.path.as_str()).to_owned();

    if let Err((status, msg)) = check_guard(&req, &path, st) {
        let _ = send_err(stream, status, "invalid_request_error", msg, true);
        return;
    }

    match (req.method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let _ = send_json(
                stream,
                200,
                &json!({"status": "ok", "state": "ready", "model": MODEL_ID}),
            );
        }
        ("GET", "/v1/models") => {
            let _ = send_json(
                stream,
                200,
                &json!({
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": 0,
                        "owned_by": "lily"
                    }]
                }),
            );
        }
        ("POST", "/v1/embeddings") => {
            if let Err(e) = body.read(&mut req) {
                let status = http_read_error_status(&e);
                let _ = send_err(
                    stream,
                    status,
                    "invalid_request_error",
                    &format!("{e:#}"),
                    false,
                );
                return;
            }
            let (reply_tx, reply_rx) = embedding::reply_channel();
            let (job, encoding, model_name) =
                match parse_and_prepare(&mut req.body, st, reply_tx) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = send_err(
                            stream,
                            400,
                            "invalid_request_error",
                            &format!("{e:#}"),
                            false,
                        );
                        return;
                    }
                };
            if st.tx.try_send(job).is_err() {
                let _ = send_err(
                    stream,
                    503,
                    "server_error",
                    "the embedding queue is full; retry later",
                    false,
                );
                return;
            }
            match reply_rx.recv() {
                Ok(Ok(reply)) => {
                    let response = format_embed_response(&model_name, reply, encoding);
                    let _ = send_json(stream, 200, &response);
                }
                Ok(Err(e)) => {
                    let _ =
                        send_err(stream, 500, "server_error", &format!("{e:#}"), false);
                }
                Err(_) => {
                    let _ =
                        send_err(stream, 500, "server_error", "engine stopped", false);
                }
            }
        }
        ("POST", "/v1/chat/completions" | "/v1/completions") => {
            let _ = send_err(
                stream,
                400,
                "invalid_request_error",
                "this model is an embedding model; use POST /v1/embeddings",
                true,
            );
        }
        _ => {
            let _ = send_err(stream, 404, "invalid_request_error", "not found", true);
        }
    }
}

fn parse_and_prepare(
    body: &mut [u8],
    st: &ServerState,
    reply: ReplyTx<Result<EmbedReply>>,
) -> Result<(EmbedJob, EmbeddingFormat, String)> {
    let req: EmbedRequest =
        lenient_json::from_slice(body).context("parsing /v1/embeddings JSON")?;
    let max_dim = st.cfg.projection_dim;
    let (encoding, dimensions, normalize) = embedding_options(
        req.encoding_format.as_deref(),
        req.dimensions,
        req.normalize,
        max_dim,
    )?;
    let dimensions = dimensions.unwrap_or(max_dim);
    let transform = match &req.image_transform {
        Some(s) => s.parse::<TransformKind>()?,
        None => st.defaults.image_transform,
    };
    let grid_unit = st.cfg.grid_unit();
    let image_size = req.image_size.unwrap_or(st.defaults.image_size);
    ensure!(
        image_size >= grid_unit && image_size <= MAX_RESIZE_EDGE,
        "image_size {image_size} out of range {grid_unit}..={MAX_RESIZE_EDGE}"
    );
    let video_size = req.video_size.unwrap_or(st.defaults.video_size);
    ensure!(
        video_size >= grid_unit && video_size <= MAX_RESIZE_EDGE,
        "video_size {video_size} out of range {grid_unit}..={MAX_RESIZE_EDGE}"
    );
    let img_opts = ImagePreprocessOptions {
        size: image_size,
        transform,
        use_cv2_resize: st.defaults.use_cv2_resize,
        limits: ImageLimits::default(),
    };
    let vid_opts = ImagePreprocessOptions {
        size: video_size,
        transform,
        use_cv2_resize: st.defaults.use_cv2_resize,
        limits: ImageLimits::default(),
    };
    let video_num_frames = req.video_num_frames.unwrap_or(st.defaults.video_num_frames);
    ensure!(
        video_num_frames > 0 && video_num_frames <= MAX_VIDEO_FRAMES,
        "video_num_frames {video_num_frames} out of range 1..={MAX_VIDEO_FRAMES}"
    );

    let items = parse_input_value(
        &req.input,
        &st.cfg,
        &st.tokenizer,
        &img_opts,
        &vid_opts,
        video_num_frames,
    )?;
    ensure!(!items.is_empty(), "input must contain at least one item");
    ensure!(
        items.len() <= MAX_BATCH_ITEMS,
        "input batch of {} items exceeds limit of {MAX_BATCH_ITEMS}",
        items.len()
    );

    let model_name = req.model.unwrap_or_else(|| MODEL_ID.to_owned());
    Ok((EmbedJob { items, normalize, dimensions, reply }, encoding, model_name))
}

fn parse_input_value(
    val: &Value,
    cfg: &lily::mistral_embed::config::Config,
    tokenizer: &EmbedTokenizer,
    img_opts: &ImagePreprocessOptions,
    vid_opts: &ImagePreprocessOptions,
    video_num_frames: usize,
) -> Result<Vec<PreparedItem>> {
    match val {
        Value::String(s) => {
            Ok(vec![PreparedItem::NormalizedTokens(tokenizer.encode(s)?)])
        }
        Value::Object(_) => Ok(vec![parse_multimodal_obj(
            val,
            cfg,
            tokenizer,
            img_opts,
            vid_opts,
            video_num_frames,
        )?]),
        Value::Array(arr) => {
            ensure!(!arr.is_empty(), "input array is empty");
            // Check if this is a flat array of integer token IDs: `[1, 4079, 2]`.
            if arr.iter().all(Value::is_u64) {
                let ids: Vec<u32> = arr
                    .iter()
                    .map(|v| {
                        let n = v.as_u64().context("expected integer token id")?;
                        u32::try_from(n).context("token id overflows u32")
                    })
                    .collect::<Result<_>>()?;
                let norm = tokenizer.normalize_token_ids(ids, cfg.text_vocab_size)?;
                return Ok(vec![PreparedItem::NormalizedTokens(norm)]);
            }
            ensure!(
                arr.len() <= MAX_BATCH_ITEMS,
                "input batch of {} items exceeds limit of {MAX_BATCH_ITEMS}",
                arr.len()
            );
            let mut items = Vec::with_capacity(arr.len());
            for elem in arr {
                match elem {
                    Value::String(s) => {
                        items
                            .push(PreparedItem::NormalizedTokens(tokenizer.encode(s)?));
                    }
                    Value::Array(toks) => {
                        let ids: Vec<u32> = toks
                            .iter()
                            .map(|v| {
                                let n =
                                    v.as_u64().context("expected integer token id")?;
                                u32::try_from(n).context("token id overflows u32")
                            })
                            .collect::<Result<_>>()?;
                        let norm =
                            tokenizer.normalize_token_ids(ids, cfg.text_vocab_size)?;
                        items.push(PreparedItem::NormalizedTokens(norm));
                    }
                    Value::Object(_) => items.push(parse_multimodal_obj(
                        elem,
                        cfg,
                        tokenizer,
                        img_opts,
                        vid_opts,
                        video_num_frames,
                    )?),
                    _ => bail!("unsupported element in input array"),
                }
            }
            Ok(items)
        }
        _ => bail!("input must be a string, object, or array"),
    }
}

fn parse_multimodal_obj(
    obj: &Value,
    cfg: &lily::mistral_embed::config::Config,
    tokenizer: &EmbedTokenizer,
    img_opts: &ImagePreprocessOptions,
    vid_opts: &ImagePreprocessOptions,
    video_num_frames: usize,
) -> Result<PreparedItem> {
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or_else(|| {
        if obj.get("text").is_some() {
            "text"
        } else if obj.get("image_url").is_some() || obj.get("image").is_some() {
            "image_url"
        } else if obj.get("video_url").is_some() || obj.get("frames").is_some() {
            "video_url"
        } else {
            ""
        }
    });

    match kind {
        "text" | "input_text" => {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .context("text input object missing string `text` field")?;
            Ok(PreparedItem::NormalizedTokens(tokenizer.encode(text)?))
        }
        "image_url" | "input_image" | "image" => {
            let url = extract_url(obj.get("image_url").or_else(|| obj.get("image")))
                .context("image input missing `image_url`")?;
            let data = parse_image_data_uri(url)?;
            let img = preprocess_image_bytes(&data.bytes, cfg, img_opts)?;
            Ok(PreparedItem::Image(img))
        }
        "video_url" | "input_video" | "video" => {
            if let Some(frames_val) = obj.get("frames").and_then(Value::as_array) {
                ensure!(!frames_val.is_empty(), "video `frames` array is empty");
                ensure!(
                    frames_val.len() <= MAX_VIDEO_FRAMES,
                    "video has {} frames, limit is {MAX_VIDEO_FRAMES}",
                    frames_val.len()
                );
                let mut rgbs = Vec::with_capacity(frames_val.len());
                for f in frames_val {
                    let url = extract_url(Some(f)).context(
                        "each video frame must be a data URI string or {url}",
                    )?;
                    let data = parse_image_data_uri(url)?;
                    rgbs.push(decode_image(&data.bytes, &vid_opts.limits)?);
                }
                let vid = preprocess_video_frames(&rgbs, cfg, vid_opts)?;
                return Ok(PreparedItem::Video(vid));
            }
            let url = extract_url(obj.get("video_url").or_else(|| obj.get("video")))
                .context("video input missing `video_url` or `frames`")?;
            let bytes = parse_video_data_uri(url)?;
            let rgbs = decode_video_bytes(&bytes, video_num_frames)?;
            let vid = preprocess_video_frames(&rgbs, cfg, vid_opts)?;
            Ok(PreparedItem::Video(vid))
        }
        other => bail!(
            "unsupported multimodal input type {other:?} (expected text, image_url, or video_url)"
        ),
    }
}

fn extract_url(v: Option<&Value>) -> Option<&str> {
    match v? {
        Value::String(s) => Some(s.as_str()),
        Value::Object(m) => m.get("url").and_then(Value::as_str),
        _ => None,
    }
}

fn parse_video_data_uri(url: &str) -> Result<Vec<u8>> {
    let Some(rest) = url.strip_prefix("data:") else {
        bail!(
            "video URLs are not fetched; pass a base64 data URI (data:video/mp4;base64,...)"
        );
    };
    let Some((header, payload)) = rest.split_once(',') else {
        bail!("video data URI missing ',' separating header and payload");
    };
    let mut params = header.split(';');
    let media = params.next().unwrap_or("").trim().to_ascii_lowercase();
    ensure!(
        media.starts_with("video/") || media == "application/octet-stream",
        "video data URI has unsupported media type {media:?}"
    );
    ensure!(
        params.any(|p| p.trim().eq_ignore_ascii_case("base64")),
        "video data URI must be base64-encoded"
    );
    let bytes = decode_base64(payload)?;
    ensure!(!bytes.is_empty(), "video data URI payload is empty");
    Ok(bytes)
}

fn check_guard(
    request: &http::Request,
    path: &str,
    st: &ServerState,
) -> Result<(), (u16, &'static str)> {
    let keyed = st.api_key.as_deref().is_some_and(|key| {
        let Some(given) = request.header("Authorization").and_then(|v| {
            let (scheme, token) = v.trim().split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
        }) else {
            return false;
        };
        let (a, b) = (given.as_bytes(), key.as_bytes());
        a.len() == b.len()
            && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
    });
    if st.loopback_listener
        && !keyed
        && !request.header("Host").is_some_and(|h| {
            dashboard::names_host(h, &st.bound_ip.to_string(), st.port)
                || dashboard::names_host(h, "127.0.0.1", st.port)
                || dashboard::names_host(h, "localhost", st.port)
                || dashboard::names_host(h, "[::1]", st.port)
        })
    {
        return Err((403, "the API answers under its own loopback address only"));
    }
    if !keyed && !dashboard::origin_allowed(request.header("Origin"), st.port) {
        return Err((403, "requests from other origins are refused"));
    }
    if request.method == "POST"
        && let Err(why) =
            dashboard::write_guard(request.header("Content-Type"), None, st.port)
    {
        return Err((415, why));
    }
    if st.api_key.is_some() && path != "/health" && !keyed {
        return Err((401, "missing or wrong API key (Authorization: Bearer <key>)"));
    }
    Ok(())
}

fn http_read_error_status(err: &anyhow::Error) -> u16 {
    if err.is::<http::BodyTooLarge>() {
        413
    } else if err.chain().any(|c| {
        c.downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut)
    }) {
        408
    } else {
        400
    }
}

fn resolve_bind(bind: &str) -> Result<SocketAddr> {
    bind.to_socket_addrs()
        .with_context(|| format!("resolving --bind {bind:?}"))?
        .next()
        .with_context(|| format!("--bind {bind:?} resolved to no address"))
}

fn send_json(stream: TcpStream, status: u16, body: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(body)?;
    http::respond_raw(stream, status, "application/json", &[], &bytes)
}

fn send_err(
    stream: TcpStream,
    status: u16,
    kind: &str,
    message: &str,
    unread: bool,
) -> Result<()> {
    let body = serde_json::to_vec(&json!({
        "error": {"message": message, "type": kind}
    }))?;
    if unread {
        http::respond_unread(stream, status, "application/json", &[], &body)
    } else {
        http::respond_raw(stream, status, "application/json", &[], &body)
    }
}
