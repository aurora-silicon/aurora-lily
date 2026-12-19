//! OpenAI-compatible HTTP server for Mistral Multimodal Embed (`POST /v1/embeddings`).
//!
//! Serves `/health`, `/v1/models`, and `POST /v1/embeddings` on the same
//! minimal HTTP/1.1 transport (`crate::serve::http`) and loopback/API-key
//! security guards as the generative server.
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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use super::config::{PreprocessDefaults, TransformKind};
use super::model::MistralEmbedModel;
use super::preprocess::{
    ImagePreprocessOptions, MAX_RESIZE_EDGE, MAX_VIDEO_FRAMES, PreprocessedImage,
    PreprocessedVideo, decode_video_bytes, preprocess_image_bytes,
    preprocess_video_frames,
};
use crate::metal::MetalContext;
use crate::qwen4exp::image::{ImageLimits, decode_image};
use crate::serve::api::{EmbeddingFormat, embedding_options, embedding_response};
pub use crate::serve::data_uri::encode_base64;
use crate::serve::data_uri::{decode_base64, parse_image_data_uri};
use crate::serve::{ServeOptions, dashboard, http};

const MAX_EMBED_BODY_BYTES: usize = 256 << 20;
const MAX_BATCH_ITEMS: usize = 1024;
const MODEL_ID: &str = "mistral-multimodal-embed-1b";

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

enum PreparedItem {
    Text(String),
    Tokens(Vec<u32>),
    Image(PreprocessedImage),
    Video(PreprocessedVideo),
}

struct EmbedJob {
    items: Vec<PreparedItem>,
    normalize: bool,
    dimensions: usize,
    encoding: EmbeddingFormat,
    model_name: String,
    reply: mpsc::SyncSender<Result<EmbedReply>>,
}

struct EmbedReply {
    embeddings: Vec<Vec<f32>>,
    prompt_tokens: usize,
    elapsed_ms: f64,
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

    let cfg = super::config::Config::from_dir(model_dir)?;
    let defaults = PreprocessDefaults::from_dir(model_dir);

    let (tx, rx) = mpsc::sync_channel::<EmbedJob>(options.queue.max(1));
    let ready = Arc::new(AtomicBool::new(false));
    let ready_engine = ready.clone();
    let model_dir_owned = model_dir.to_path_buf();

    // Engine thread owns the GPU/ANE context and model.
    let engine_thread = std::thread::Builder::new()
        .name("lily-embed-engine".into())
        .spawn(move || -> Result<()> {
            let ctx = MetalContext::new().context("creating GPU context")?;
            let model = MistralEmbedModel::load(ctx, &model_dir_owned)?;
            ready_engine.store(true, Ordering::Release);
            eprintln!(
                "ready: serving {MODEL_ID} on http://{local_addr} (POST /v1/embeddings)"
            );
            while let Ok(job) = rx.recv() {
                let res = run_job(&model, &job);
                let _ = job.reply.send(res);
            }
            Ok(())
        })
        .context("spawning embed engine thread")?;

    // Wait until the model finishes loading (or fails early).
    while !ready.load(Ordering::Acquire) {
        if engine_thread.is_finished() {
            return engine_thread
                .join()
                .map_err(|_| anyhow::anyhow!("engine thread panicked"))?;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let max_conns = options.queue.max(1).saturating_mul(2).saturating_add(64);
    let active_conns = Arc::new(AtomicUsize::new(0));

    let shared = Arc::new(ServerState {
        cfg,
        defaults,
        port: local_addr.port(),
        loopback_listener: local_addr.ip().is_loopback(),
        bound_ip: local_addr.ip(),
        api_key,
        tx,
    });

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if active_conns.fetch_add(1, Ordering::AcqRel) >= max_conns {
                    active_conns.fetch_sub(1, Ordering::AcqRel);
                    let _ = send_err(
                        stream,
                        503,
                        "server_error",
                        "too many open connections; retry later",
                        true,
                    );
                    continue;
                }
                let st = shared.clone();
                let conns = active_conns.clone();
                let spawned = std::thread::Builder::new()
                    .name("lily-embed-http".into())
                    .spawn(move || {
                        struct ConnGuard(Arc<AtomicUsize>);
                        impl Drop for ConnGuard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        let _guard = ConnGuard(conns);
                        handle_connection(stream, &st);
                    });
                if spawned.is_err() {
                    active_conns.fetch_sub(1, Ordering::AcqRel);
                }
            }
            Err(e) => {
                eprintln!("accept error: {e}");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    Ok(())
}

struct ServerState {
    cfg: super::config::Config,
    defaults: PreprocessDefaults,
    port: u16,
    loopback_listener: bool,
    bound_ip: IpAddr,
    api_key: Option<String>,
    tx: mpsc::SyncSender<EmbedJob>,
}

fn run_job(model: &MistralEmbedModel, job: &EmbedJob) -> Result<EmbedReply> {
    let t0 = Instant::now();
    let n = job.items.len();
    let mut out: Vec<Option<Vec<f32>>> = vec![None; n];
    let mut prompt_tokens = 0usize;

    // Group texts/tokens into one packed text batch.
    let mut text_indices = Vec::new();
    let mut text_seqs: Vec<Vec<u32>> = Vec::new();
    let mut img_indices = Vec::new();
    let mut imgs: Vec<PreprocessedImage> = Vec::new();
    let mut vid_indices = Vec::new();
    let mut vids: Vec<PreprocessedVideo> = Vec::new();

    for (i, item) in job.items.iter().enumerate() {
        match item {
            PreparedItem::Text(s) => {
                let ids = model.tokenizer().encode(s)?;
                prompt_tokens += ids.len();
                text_indices.push(i);
                text_seqs.push(ids);
            }
            PreparedItem::Tokens(ids) => {
                let norm = model
                    .tokenizer()
                    .normalize_token_ids(ids.clone(), model.config().text_vocab_size)?;
                prompt_tokens += norm.len();
                text_indices.push(i);
                text_seqs.push(norm);
            }
            PreparedItem::Image(img) => {
                prompt_tokens += img.num_patches()
                    / (model.config().spatial_merge_size
                        * model.config().spatial_merge_size);
                img_indices.push(i);
                imgs.push(img.clone());
            }
            PreparedItem::Video(vid) => {
                let per_frame = vid.frames[0].num_patches()
                    / (model.config().spatial_merge_size
                        * model.config().spatial_merge_size);
                prompt_tokens += per_frame * vid.frames.len();
                vid_indices.push(i);
                vids.push(vid.clone());
            }
        }
    }

    // Need raw projection before truncation if dimensions < projection_dim; otherwise
    // let the GPU L2-normalize directly.
    let full_dim = model.config().projection_dim;
    let truncate = job.dimensions < full_dim;
    let gpu_norm = job.normalize && !truncate;

    if !text_seqs.is_empty() {
        let refs: Vec<&[u32]> = text_seqs.iter().map(Vec::as_slice).collect();
        let embs = model.embed_token_batches(&refs, gpu_norm)?;
        for (idx, emb) in text_indices.into_iter().zip(embs) {
            out[idx] =
                Some(finalize_dim(emb, job.dimensions, job.normalize && truncate));
        }
    }
    if !imgs.is_empty() {
        let embs = model.embed_images(&imgs, gpu_norm)?;
        for (idx, emb) in img_indices.into_iter().zip(embs) {
            out[idx] =
                Some(finalize_dim(emb, job.dimensions, job.normalize && truncate));
        }
    }
    if !vids.is_empty() {
        let embs = model.embed_videos(&vids, gpu_norm)?;
        for (idx, emb) in vid_indices.into_iter().zip(embs) {
            out[idx] =
                Some(finalize_dim(emb, job.dimensions, job.normalize && truncate));
        }
    }

    let embeddings = out
        .into_iter()
        .map(|o| o.context("missing embedding output"))
        .collect::<Result<Vec<_>>>()?;
    Ok(EmbedReply {
        embeddings,
        prompt_tokens,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn finalize_dim(mut v: Vec<f32>, dim: usize, renorm: bool) -> Vec<f32> {
    if v.len() > dim {
        v.truncate(dim);
    }
    if renorm {
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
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
            let job = match parse_and_prepare(&req.body, st) {
                Ok(j) => j,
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
            let encoding = job.encoding;
            let model_name = job.model_name.clone();
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let job = EmbedJob { reply: reply_tx, ..job };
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
                    let mut response = embedding_response(
                        &model_name,
                        reply.embeddings,
                        encoding,
                        reply.prompt_tokens,
                    );
                    response["timings"] = json!({"elapsed_ms": reply.elapsed_ms});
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

fn parse_and_prepare(body: &[u8], st: &ServerState) -> Result<EmbedJob> {
    let req: EmbedRequest =
        serde_json::from_slice(body).context("parsing /v1/embeddings JSON")?;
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

    let items =
        parse_input_value(&req.input, &st.cfg, &img_opts, &vid_opts, video_num_frames)?;
    ensure!(!items.is_empty(), "input must contain at least one item");
    ensure!(
        items.len() <= MAX_BATCH_ITEMS,
        "input batch of {} items exceeds limit of {MAX_BATCH_ITEMS}",
        items.len()
    );

    let (dummy_tx, _) = mpsc::sync_channel(1);
    Ok(EmbedJob {
        items,
        normalize,
        dimensions,
        encoding,
        model_name: req.model.unwrap_or_else(|| MODEL_ID.to_owned()),
        reply: dummy_tx,
    })
}

fn parse_input_value(
    val: &Value,
    cfg: &super::config::Config,
    img_opts: &ImagePreprocessOptions,
    vid_opts: &ImagePreprocessOptions,
    video_num_frames: usize,
) -> Result<Vec<PreparedItem>> {
    match val {
        Value::String(s) => Ok(vec![PreparedItem::Text(s.clone())]),
        Value::Object(_) => Ok(vec![parse_multimodal_obj(
            val,
            cfg,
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
                        u32::try_from(v.as_u64().unwrap_or(0))
                            .context("token id overflows u32")
                    })
                    .collect::<Result<_>>()?;
                return Ok(vec![PreparedItem::Tokens(ids)]);
            }
            let mut items = Vec::with_capacity(arr.len());
            for elem in arr {
                match elem {
                    Value::String(s) => items.push(PreparedItem::Text(s.clone())),
                    Value::Array(toks) => {
                        let ids: Vec<u32> = toks
                            .iter()
                            .map(|v| {
                                let n =
                                    v.as_u64().context("expected integer token id")?;
                                u32::try_from(n).context("token id overflows u32")
                            })
                            .collect::<Result<_>>()?;
                        items.push(PreparedItem::Tokens(ids));
                    }
                    Value::Object(_) => items.push(parse_multimodal_obj(
                        elem,
                        cfg,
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
    cfg: &super::config::Config,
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
            Ok(PreparedItem::Text(text.to_owned()))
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
