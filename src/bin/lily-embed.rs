//! EmbeddingGemma 2 CLI: generate embeddings, verify parity vs llama.cpp, and benchmark.

use std::collections::HashMap;
use std::io::Write as _;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use lily::embeddinggemma2::config::Config;
use lily::embeddinggemma2::media::{
    AudioMelChunk, DecodedVideo, ImageLimits, VideoOptions, VisionInput,
    compute_gemma4a_log_mel, decode_audio_pcm16k, decode_video, preprocess_image_bytes,
    select_frames_expr,
};
use lily::embeddinggemma2::mmproj::{AudioConfig, VisionConfig, find_mmproj_beside};
use lily::embeddinggemma2::model::{EmbeddingGemma2Model, MAX_PACK_TOKENS, Scratch};
use lily::embeddinggemma2::multimodal::{
    MultimodalInput, MultimodalPart, MultimodalScratch, count_multimodal_tokens,
};
use lily::gguf::Gguf;
use lily::metal::MetalContext;
use lily::serve::data_uri::encode_base64;
use rayon::prelude::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum BenchModality {
    Text,
    Image,
    Audio,
    Video,
    Mixed,
    All,
}

#[derive(Parser)]
#[command(name = "lily-embed", about = "EmbeddingGemma 2 Vulkan CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compute embeddings for text, images, audio, and/or video inputs.
    Embed {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long)]
        no_mmproj: bool,
        #[arg(long)]
        text: Vec<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        doc: Option<PathBuf>,
        #[arg(long)]
        image: Vec<PathBuf>,
        #[arg(long)]
        audio: Vec<PathBuf>,
        #[arg(long)]
        video: Vec<PathBuf>,
        /// Emit one embedding per CLI input instead of combining into one sequence.
        #[arg(long)]
        separate: bool,
        #[arg(long, default_value_t = lily::embeddinggemma2::media::DEFAULT_IMAGE_MAX_SOFT_TOKENS)]
        image_max_soft_tokens: usize,
        #[arg(long, default_value_t = lily::embeddinggemma2::media::DEFAULT_VIDEO_FPS)]
        video_fps: f32,
        #[arg(long, default_value_t = lily::embeddinggemma2::media::DEFAULT_VIDEO_MAX_FRAMES)]
        video_max_frames: usize,
        #[arg(long, default_value_t = lily::embeddinggemma2::media::DEFAULT_VIDEO_MAX_SOFT_TOKENS)]
        video_max_soft_tokens: usize,
        #[arg(long)]
        video_timestamps: bool,
        #[arg(long)]
        video_include_audio: bool,
        #[arg(long)]
        dimensions: Option<usize>,
        #[arg(long)]
        no_normalize: bool,
        #[arg(long)]
        json: bool,
    },
    /// Compare tokenization and embeddings against llama.cpp (cosine >= 0.9999).
    Compare {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Optional running `llama-server` base URL for multimodal parity checks.
        #[arg(long)]
        llama_server: Option<String>,
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long)]
        video: Option<PathBuf>,
        #[arg(long, default_value_t = 1120)]
        image_max_soft_tokens: usize,
        #[arg(long)]
        video_timestamps: bool,
        #[arg(long)]
        video_include_audio: bool,
        #[arg(long, default_value = "llama-embedding")]
        llama_embedding: PathBuf,
        #[arg(long, default_value = "llama-tokenize")]
        llama_tokenize: PathBuf,
        #[arg(long, default_value = "/tmp/eg2_long.txt")]
        long_file: PathBuf,
    },
    /// Benchmark throughput and latency (respects LILY_KERNEL_PROFILE=1).
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long)]
        no_mmproj: bool,
        #[arg(long, value_enum, default_value_t = BenchModality::Text)]
        modality: BenchModality,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 280)]
        image_soft_tokens: usize,
        #[arg(long, default_value_t = 5.0)]
        audio_secs: f32,
        #[arg(long, default_value_t = 8)]
        video_frames: usize,
        #[arg(long, default_value_t = 140)]
        video_soft_tokens: usize,
        #[arg(long, default_value_t = 3)]
        warmup: usize,
        #[arg(long, default_value_t = 10)]
        iters: usize,
        #[arg(long)]
        matrix: bool,
    },
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    let d = (na.sqrt() * nb.sqrt()).max(1e-30);
    (dot / d) as f32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn profile_report(iters: usize) {
    if std::env::var_os("LILY_KERNEL_PROFILE").is_none_or(|v| v == "0") {
        return;
    }
    let passes = lily::metal::profile::take();
    if passes.is_empty() {
        return;
    }
    let mut by: HashMap<&str, (usize, f64)> = HashMap::new();
    let mut total = 0.0;
    for p in &passes {
        for k in &p.kernels {
            let e = by.entry(k.name).or_default();
            e.0 += 1;
            e.1 += k.gpu_secs;
            total += k.gpu_secs;
        }
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let n = iters as f64;
    eprintln!("  ms/iter  share   calls/iter  kernel");
    for (name, (calls, secs)) in rows {
        eprintln!(
            "  {:7.3}  {:5.1}%  {:10.1}  {name}",
            secs / n * 1e3,
            if total > 0.0 { 100.0 * secs / total } else { 0.0 },
            calls as f64 / n
        );
    }
    eprintln!("  {:7.3}  kernels summed per iter", total / n * 1e3);
}

fn resolve_mmproj(
    model_path: &Path,
    mmproj: Option<PathBuf>,
    no_mmproj: bool,
) -> Result<Option<PathBuf>> {
    ensure!(
        !(mmproj.is_some() && no_mmproj),
        "--mmproj cannot be combined with --no-mmproj"
    );
    if mmproj.is_some() {
        return Ok(mmproj);
    }
    if no_mmproj {
        return Ok(None);
    }
    let g = Gguf::open(model_path)?;
    let cfg = Config::from_gguf(&g)?;
    find_mmproj_beside(model_path, cfg.hidden)
}

fn print_embed_output(
    embs: &[Vec<f32>],
    prompt_tokens: usize,
    json_out: bool,
) -> Result<()> {
    if json_out {
        let data: Vec<_> = embs
            .iter()
            .enumerate()
            .map(|(i, e)| {
                serde_json::json!({
                    "object": "embedding",
                    "index": i,
                    "embedding": e,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "object": "list",
                "data": data,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "total_tokens": prompt_tokens,
                }
            }))?
        );
    } else {
        for (i, e) in embs.iter().enumerate() {
            let preview: Vec<String> =
                e.iter().take(6).map(|v| format!("{v:.6}")).collect();
            let norm: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
            println!(
                "seq {i}: dim={} norm={norm:.6} [{}, ...]",
                e.len(),
                preview.join(", ")
            );
        }
    }
    Ok(())
}

struct EmbedArgs {
    model: PathBuf,
    mmproj: Option<PathBuf>,
    no_mmproj: bool,
    texts: Vec<String>,
    file: Option<PathBuf>,
    doc: Option<PathBuf>,
    images: Vec<PathBuf>,
    audios: Vec<PathBuf>,
    videos: Vec<PathBuf>,
    separate: bool,
    image_max_soft_tokens: usize,
    video_fps: f32,
    video_max_frames: usize,
    video_max_soft_tokens: usize,
    video_timestamps: bool,
    video_include_audio: bool,
    dimensions: Option<usize>,
    no_normalize: bool,
    json: bool,
}

fn run_embed(args: EmbedArgs) -> Result<()> {
    lily::instance::acquire()?;
    let mut inputs = args.texts;
    if let Some(p) = args.file {
        let s = std::fs::read_to_string(&p)
            .with_context(|| format!("reading {}", p.display()))?;
        for line in s.lines() {
            if !line.is_empty() {
                inputs.push(line.to_string());
            }
        }
    }
    if let Some(p) = args.doc {
        let s = std::fs::read_to_string(&p)
            .with_context(|| format!("reading {}", p.display()))?;
        inputs.push(s.trim_end_matches(['\r', '\n']).to_string());
    }
    let has_media =
        !args.images.is_empty() || !args.audios.is_empty() || !args.videos.is_empty();
    ensure!(
        !inputs.is_empty() || has_media,
        "provide --text, --file, --doc, --image, --audio, or --video"
    );

    if !has_media {
        let ctx = MetalContext::new()?;
        let model = EmbeddingGemma2Model::load(&ctx, &args.model)?;
        let max_toks = inputs.len() * 256;
        let mut sc =
            model.new_scratch(&ctx, max_toks.min(4096), inputs.len().max(8))?;
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let (embs, prompt_tokens) = model.embed_texts(
            &ctx,
            &mut sc,
            &refs,
            args.dimensions,
            !args.no_normalize,
        )?;
        return print_embed_output(&embs, prompt_tokens, args.json);
    }

    ensure!(args.image_max_soft_tokens >= 1, "--image-max-soft-tokens must be >= 1");
    ensure!(
        args.video_fps.is_finite() && args.video_fps > 0.0,
        "--video-fps must be finite and > 0"
    );
    ensure!(args.video_max_frames >= 1, "--video-max-frames must be >= 1");
    ensure!(args.video_max_soft_tokens >= 1, "--video-max-soft-tokens must be >= 1");

    let mm_path = resolve_mmproj(&args.model, args.mmproj, args.no_mmproj)?.context(
        "multimodal inputs require an mmproj GGUF (--mmproj or sibling mmproj*.gguf)",
    )?;
    let ctx = MetalContext::new()?;
    let model =
        EmbeddingGemma2Model::load_with_mmproj(&ctx, &args.model, Some(&mm_path))?;
    let mm = model.mmproj.as_ref().context("mmproj did not load")?;
    let limits = ImageLimits::default();

    let vcfg_img = if !args.images.is_empty() {
        Some(
            &mm.vision
                .as_ref()
                .context("mmproj has no vision encoder for --image")?
                .cfg,
        )
    } else {
        None
    };
    let acfg_aud = if !args.audios.is_empty() {
        Some(&mm.audio.as_ref().context("mmproj has no audio encoder for --audio")?.cfg)
    } else {
        None
    };
    let vcfg_vid = if !args.videos.is_empty() {
        Some(
            &mm.vision
                .as_ref()
                .context("mmproj has no vision encoder for --video")?
                .cfg,
        )
    } else {
        None
    };
    let acfg_vid = mm.audio.as_ref().map(|a| &a.cfg);
    let vid_opts = VideoOptions {
        fps: args.video_fps,
        max_frames: args.video_max_frames,
        max_soft_tokens_per_frame: args.video_max_soft_tokens,
        add_timestamps: args.video_timestamps,
        include_audio: args.video_include_audio,
        ..VideoOptions::default()
    };

    let decode_images = || -> Result<Vec<VisionInput>> {
        let Some(vcfg) = vcfg_img else { return Ok(Vec::new()) };
        let one = |p: &PathBuf| -> Result<VisionInput> {
            let bytes =
                std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            preprocess_image_bytes(
                &bytes,
                &limits,
                vcfg,
                args.image_max_soft_tokens,
                None,
            )
        };
        if args.images.len() > 1 {
            args.images.par_iter().map(one).collect()
        } else {
            args.images.iter().map(one).collect()
        }
    };
    let decode_audios = || -> Result<Vec<Vec<AudioMelChunk>>> {
        let Some(acfg) = acfg_aud else { return Ok(Vec::new()) };
        let one = |p: &PathBuf| -> Result<Vec<AudioMelChunk>> {
            let bytes =
                std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            let pcm = decode_audio_pcm16k(&bytes)?;
            compute_gemma4a_log_mel(&pcm, acfg)
        };
        if args.audios.len() > 1 {
            args.audios.par_iter().map(one).collect()
        } else {
            args.audios.iter().map(one).collect()
        }
    };
    let decode_videos = || -> Result<Vec<DecodedVideo>> {
        let Some(vcfg) = vcfg_vid else { return Ok(Vec::new()) };
        let one = |p: &PathBuf| -> Result<DecodedVideo> {
            let bytes =
                std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            decode_video(&bytes, &vid_opts, &limits, vcfg, acfg_vid, None)
        };
        if args.videos.len() > 1 {
            args.videos.par_iter().map(one).collect()
        } else {
            args.videos.iter().map(one).collect()
        }
    };

    let ((vis_res, aud_res), vid_res) =
        rayon::join(|| rayon::join(decode_images, decode_audios), decode_videos);
    let vis_list = vis_res?;
    let aud_list = aud_res?;
    let vid_list = vid_res?;

    let mm_inputs: Vec<MultimodalInput> = if args.separate {
        let mut out = Vec::new();
        for t in inputs {
            out.push(MultimodalInput { parts: vec![MultimodalPart::Text(t)] });
        }
        for v in vis_list {
            out.push(MultimodalInput { parts: vec![MultimodalPart::Image(v)] });
        }
        for a in aud_list {
            out.push(MultimodalInput { parts: vec![MultimodalPart::Audio(a)] });
        }
        for decoded in vid_list {
            out.push(MultimodalInput {
                parts: vec![MultimodalPart::Video {
                    decoded,
                    add_timestamps: args.video_timestamps,
                }],
            });
        }
        out
    } else {
        let mut parts = Vec::new();
        for t in inputs {
            parts.push(MultimodalPart::Text(t));
        }
        for v in vis_list {
            parts.push(MultimodalPart::Image(v));
        }
        for a in aud_list {
            parts.push(MultimodalPart::Audio(a));
        }
        for decoded in vid_list {
            parts.push(MultimodalPart::Video {
                decoded,
                add_timestamps: args.video_timestamps,
            });
        }
        vec![MultimodalInput { parts }]
    };

    let tok = model.tokenizer.as_ref().context("model missing tokenizer")?;
    let mut est_tokens = 0usize;
    for inp in &mm_inputs {
        est_tokens = est_tokens.max(count_multimodal_tokens(tok, inp)?);
    }
    let mut mm_sc = MultimodalScratch::new(
        &ctx,
        &model.cfg,
        model.mmproj.as_ref(),
        est_tokens.clamp(256, MAX_PACK_TOKENS),
        mm_inputs.len().max(8),
    )?;
    let (embs, prompt_tokens) = model.embed_multimodal(
        &ctx,
        &mut mm_sc,
        &mm_inputs,
        args.dimensions,
        !args.no_normalize,
    )?;
    print_embed_output(&embs, prompt_tokens, args.json)
}

fn detect_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        "image/jpeg"
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        "image/webp"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else {
        "image/png"
    }
}

fn detect_audio_format<'a>(path: &Path, bytes: &'a [u8]) -> &'a str {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return "wav";
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mp3") => "mp3",
        Some("flac") => "flac",
        Some("ogg") => "ogg",
        Some("m4a") => "m4a",
        Some("mp4") => "mp4",
        Some("webm") => "webm",
        Some("opus") => "opus",
        _ => "wav",
    }
}

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn write_new(tag: &str, ext: &str, bytes: &[u8]) -> Result<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let nanos =
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "lily_embed_{tag}_{}_{id}_{nanos}.{ext}",
            std::process::id(),
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut file = opts
            .open(&path)
            .with_context(|| format!("creating temp file {}", path.display()))?;
        let tmp = Self { path };
        file.write_all(bytes)
            .with_context(|| format!("writing temp file {}", tmp.path.display()))?;
        Ok(tmp)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn create_new(tag: &str) -> Result<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let nanos =
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir()
            .join(format!("lily_embed_{tag}_{}_{id}_{nanos}", std::process::id(),));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        builder
            .create(&path)
            .with_context(|| format!("creating temp dir {}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn query_llama_server_embedding(
    server_url: &str,
    payload: &serde_json::Value,
) -> Result<(Vec<f32>, usize)> {
    let url = format!("{}/v1/embeddings", server_url.trim_end_matches('/'));
    let tmp = TempFile::write_new("server_req", "json", &serde_json::to_vec(payload)?)?;
    let out = Command::new("curl")
        .args(["-sS", "-f", "-H", "Content-Type: application/json", "-d"])
        .arg(format!("@{}", tmp.path.display()))
        .arg(&url)
        .output()
        .with_context(|| format!("querying llama-server at {url}"))?;
    drop(tmp);
    ensure!(
        out.status.success(),
        "llama-server request failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let emb: Vec<f32> = val["data"][0]["embedding"]
        .as_array()
        .context("missing data[0].embedding from llama-server")?
        .iter()
        .map(|v| v.as_f64().map(|x| x as f32).context("non-numeric float"))
        .collect::<Result<Vec<f32>>>()?;
    let pt = val["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as usize;
    Ok((emb, pt))
}

fn extract_video_parts_for_llama_server(
    decoded: &DecodedVideo,
    path: &Path,
    opts: &VideoOptions,
) -> Result<Vec<serde_json::Value>> {
    let tmp_dir = TempDir::create_new("cmp_vid")?;
    let dir = &tmp_dir.path;

    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-print_format", "json", "-show_streams", "-show_format"])
        .arg(path)
        .output()?;
    ensure!(probe.status.success(), "ffprobe failed on {}", path.display());
    let info: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let vstream = info["streams"]
        .as_array()
        .and_then(|s| s.iter().find(|x| x["codec_type"] == "video"))
        .context("video has no video stream")?;
    let src_fps = vstream["avg_frame_rate"]
        .as_str()
        .or_else(|| vstream["r_frame_rate"].as_str())
        .and_then(|s| {
            let (n, d) = s.split_once('/')?;
            let nf: f64 = n.parse().ok()?;
            let df: f64 = d.parse().ok()?;
            (nf > 0.0 && df > 0.0).then_some(nf / df)
        })
        .unwrap_or(1.0);

    let indices: Vec<usize> = decoded
        .frame_timestamps_s
        .iter()
        .map(|&t| (f64::from(t) * src_fps).round() as usize)
        .collect();
    let sel = select_frames_expr(&indices);
    let pat = dir.join("f_%03d.png");
    let st = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(path)
        .args(["-vf", &sel, "-fps_mode", "passthrough"])
        .arg(&pat)
        .status()?;
    ensure!(st.success(), "ffmpeg PNG extraction failed");

    let mut content = Vec::new();
    for (fi, &ts) in decoded.frame_timestamps_s.iter().enumerate() {
        if opts.add_timestamps {
            if fi > 0 {
                content.push(serde_json::json!({"type": "text", "text": " "}));
            }
            let ts_txt =
                lily::embeddinggemma2::media::format_video_timestamp(f64::from(ts));
            content.push(
                serde_json::json!({"type": "text", "text": format!("{ts_txt} ")}),
            );
        }
        let png = std::fs::read(dir.join(format!("f_{:03}.png", fi + 1)))?;
        let uri = format!("data:image/png;base64,{}", encode_base64(&png));
        content
            .push(serde_json::json!({"type": "image_url", "image_url": {"url": uri}}));
    }
    if opts.include_audio && !decoded.audio.is_empty() {
        let wav_path = dir.join("audio.wav");
        let st = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-i"])
            .arg(path)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "wav"])
            .arg(&wav_path)
            .status()?;
        ensure!(st.success(), "ffmpeg WAV extraction failed");
        if opts.add_timestamps {
            content.push(serde_json::json!({"type": "text", "text": " "}));
        }
        let wav = std::fs::read(&wav_path)?;
        content.push(serde_json::json!({
            "type": "input_audio",
            "input_audio": {"data": encode_base64(&wav), "format": "wav"}
        }));
    }
    drop(tmp_dir);
    Ok(content)
}

#[allow(clippy::too_many_arguments)]
fn run_compare_mm_server(
    model_path: &Path,
    mmproj: Option<PathBuf>,
    llama_server: &str,
    image: Option<PathBuf>,
    audio: Option<PathBuf>,
    video: Option<PathBuf>,
    image_max_soft_tokens: usize,
    video_timestamps: bool,
    video_include_audio: bool,
) -> Result<()> {
    lily::instance::acquire()?;
    let mm_path = resolve_mmproj(model_path, mmproj, false)?.context(
        "multimodal compare requires an mmproj GGUF (--mmproj or sibling mmproj*.gguf)",
    )?;
    let limits = ImageLimits::default();
    let g_mm = Gguf::open(&mm_path)?;
    let text_hidden = Config::from_gguf(&Gguf::open(model_path)?)?.hidden;
    let mm_cfg =
        lily::embeddinggemma2::mmproj::MmProjConfig::from_gguf(&g_mm, text_hidden)?;
    drop(g_mm);

    let mut payload_cases: Vec<(&str, f32, serde_json::Value, MultimodalInput)> =
        Vec::new();
    let sample_text = "A golden retriever running on a sunny beach";
    payload_cases.push((
        "text",
        0.9999,
        serde_json::json!({"input": sample_text}),
        MultimodalInput { parts: vec![MultimodalPart::Text(sample_text.into())] },
    ));

    let mut mixed_parts = Vec::new();
    let mut mixed_json = Vec::new();

    if let Some(ref p) = image {
        let vcfg = mm_cfg.vision.as_ref().context("mmproj has no vision encoder")?;
        let bytes = std::fs::read(p)?;
        let mime = detect_image_mime(&bytes);
        let uri = format!("data:{mime};base64,{}", encode_base64(&bytes));
        let min_cos = if mime == "image/jpeg" { 0.9995 } else { 0.9999 };
        let vis = preprocess_image_bytes(
            &bytes,
            &limits,
            vcfg,
            image_max_soft_tokens,
            Some(70),
        )?;
        let part = serde_json::json!({"type": "image_url", "image_url": {"url": uri}});
        payload_cases.push((
            "image",
            min_cos,
            serde_json::json!({"input": {"content": [part.clone()]}}),
            MultimodalInput { parts: vec![MultimodalPart::Image(vis.clone())] },
        ));
        mixed_json.push(part);
        mixed_parts.push(MultimodalPart::Image(vis));
    }

    if let Some(ref p) = audio {
        let acfg = mm_cfg.audio.as_ref().context("mmproj has no audio encoder")?;
        let bytes = std::fs::read(p)?;
        let fmt = detect_audio_format(p, &bytes);
        let mel = compute_gemma4a_log_mel(&decode_audio_pcm16k(&bytes)?, acfg)?;
        let part = serde_json::json!({
            "type": "input_audio",
            "input_audio": {"data": encode_base64(&bytes), "format": fmt}
        });
        payload_cases.push((
            "audio",
            0.9999,
            serde_json::json!({"input": {"content": [part.clone()]}}),
            MultimodalInput { parts: vec![MultimodalPart::Audio(mel.clone())] },
        ));
        if !mixed_json.is_empty() {
            mixed_json.push(serde_json::json!({"type": "text", "text": " "}));
            mixed_parts.push(MultimodalPart::Text(" ".into()));
        }
        mixed_json.push(part);
        mixed_parts.push(MultimodalPart::Audio(mel));
    }

    if let Some(ref p) = video {
        let vcfg = mm_cfg.vision.as_ref().context("mmproj has no vision encoder")?;
        let acfg = mm_cfg.audio.as_ref();
        let bytes = std::fs::read(p)?;
        let opts = VideoOptions {
            max_soft_tokens_per_frame: image_max_soft_tokens.min(1120),
            add_timestamps: video_timestamps,
            include_audio: video_include_audio,
            ..VideoOptions::default()
        };
        let decoded = decode_video(&bytes, &opts, &limits, vcfg, acfg, Some(70))?;
        let parts_json = extract_video_parts_for_llama_server(&decoded, p, &opts)?;
        payload_cases.push((
            "video",
            0.9999,
            serde_json::json!({"input": {"content": parts_json}}),
            MultimodalInput {
                parts: vec![MultimodalPart::Video {
                    decoded,
                    add_timestamps: video_timestamps,
                }],
            },
        ));
    }

    if mixed_parts.len() >= 2 {
        payload_cases.push((
            "mixed",
            0.9999,
            serde_json::json!({"input": {"content": mixed_json}}),
            MultimodalInput { parts: mixed_parts },
        ));
    }

    // Query llama-server references before creating Lily's MetalContext.
    let mut refs = Vec::with_capacity(payload_cases.len());
    for (_, _, payload, _) in &payload_cases {
        refs.push(query_llama_server_embedding(llama_server, payload)?);
    }

    let ctx = MetalContext::new()?;
    let model =
        EmbeddingGemma2Model::load_with_mmproj(&ctx, model_path, Some(&mm_path))?;
    let mut mm_sc = MultimodalScratch::new(
        &ctx,
        &model.cfg,
        model.mmproj.as_ref(),
        MAX_PACK_TOKENS,
        8,
    )?;

    for ((label, min_cos, _, inp), (ref_emb, ref_pt)) in
        payload_cases.iter().zip(refs.iter())
    {
        let (embs, pt) = model.embed_multimodal(
            &ctx,
            &mut mm_sc,
            std::slice::from_ref(inp),
            None,
            true,
        )?;
        let cos = cosine(&embs[0], ref_emb);
        let md = max_abs_diff(&embs[0], ref_emb);
        println!(
            "{label}: lily_pt={pt} ref_pt={ref_pt} cosine={cos:.6} max_abs={md:.6}"
        );
        ensure!(pt == *ref_pt, "{label}: token count {pt} != {ref_pt}");
        ensure!(cos >= *min_cos, "{label}: cosine {cos:.6} < {min_cos:.6}");
    }
    Ok(())
}

fn llama_tokenize_ids(bin: &Path, model: &Path, text: &str) -> Result<Vec<u32>> {
    let tmp = TempFile::write_new("tok", "txt", text.as_bytes())?;
    let out = Command::new(bin)
        .arg("-m")
        .arg(model)
        .arg("-f")
        .arg(&tmp.path)
        .arg("--ids")
        .arg("--no-parse-special")
        .output()
        .with_context(|| format!("running {}", bin.display()))?;
    ensure!(
        out.status.success(),
        "llama-tokenize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .rfind(|l| l.trim_start().starts_with('['))
        .context("missing token list from llama-tokenize")?;
    let ids: Vec<u32> = serde_json::from_str(line.trim())?;
    Ok(ids)
}

fn llama_embeddings(bin: &Path, model: &Path, lines: &[&str]) -> Result<Vec<Vec<f32>>> {
    let tmp = TempFile::write_new("ref", "txt", lines.join("\n").as_bytes())?;
    let out = Command::new(bin)
        .arg("-m")
        .arg(model)
        .arg("-f")
        .arg(&tmp.path)
        .arg("-c")
        .arg("4096")
        .arg("-b")
        .arg("4096")
        .arg("-ub")
        .arg("4096")
        .arg("--embd-output-format")
        .arg("json")
        .arg("--no-warmup")
        .output()
        .with_context(|| format!("running {}", bin.display()))?;
    ensure!(
        out.status.success(),
        "llama-embedding failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let start =
        stdout.find('{').context("no JSON payload in llama-embedding output")?;
    let val: serde_json::Value = serde_json::from_str(&stdout[start..])?;
    let arr =
        val["data"].as_array().context("missing data array in llama-embedding JSON")?;
    ensure!(
        arr.len() == lines.len(),
        "llama-embedding returned {} vectors for {} inputs",
        arr.len(),
        lines.len()
    );
    arr.iter()
        .map(|item| {
            item["embedding"]
                .as_array()
                .context("missing embedding array")?
                .iter()
                .map(|v| v.as_f64().map(|x| x as f32).context("non-numeric float"))
                .collect::<Result<Vec<f32>>>()
        })
        .collect()
}

fn run_compare(
    model_path: &Path,
    llama_emb_bin: &Path,
    llama_tok_bin: &Path,
    long_file: &Path,
) -> Result<()> {
    lily::instance::acquire()?;
    let tok_cases = [
        "task: search result | query: What is fast Vulkan inference on Apple M5 Pro?",
        "fn main() { println!(\"hello\"); }",
        "   leading whitespace\tand newlines\nnext line — café 🚀",
        "short",
    ];
    let batch_texts = [
        "task: search result | query: What is fast Vulkan inference on Apple M5 Pro?",
        "task: search result | query: How does bidirectional sliding-window attention work in EmbeddingGemma 2?",
        "fn dot_product(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }",
        "Apple M5 Pro features unified memory and cooperative matrix units.",
        "One short string.",
        "Another longer query comparing variable-length sequence packing with zero padding overhead.",
    ];
    let long_text = if long_file.exists() {
        std::fs::read_to_string(long_file)?
            .replace(['\r', '\n'], " ")
            .trim()
            .to_string()
    } else {
        "Apple M5 Pro runs non-causal sliding-window attention with symmetric context bounds across 24 transformer layers. ".repeat(100)
    };

    // Run llama.cpp references BEFORE opening Lily's MetalContext so GPU isn't shared.
    let mut ref_toks = Vec::with_capacity(tok_cases.len());
    for t in tok_cases {
        ref_toks.push(llama_tokenize_ids(llama_tok_bin, model_path, t)?);
    }
    let ref_single = llama_embeddings(llama_emb_bin, model_path, &[batch_texts[0]])?;
    let ref_batch = llama_embeddings(llama_emb_bin, model_path, &batch_texts)?;
    let ref_long = llama_embeddings(llama_emb_bin, model_path, &[long_text.as_str()])?;

    let ctx = MetalContext::new()?;
    let model = EmbeddingGemma2Model::load(&ctx, model_path)?;
    let tok = model.tokenizer.as_ref().context("model missing tokenizer")?;

    // 1. Tokenizer parity
    for (i, t) in tok_cases.iter().enumerate() {
        let got = tok.encode(t)?;
        ensure!(
            got == ref_toks[i],
            "tokenizer mismatch on case {i}:\n  lily:  {got:?}\n  llama: {:?}",
            ref_toks[i]
        );
    }
    println!(
        "tokenizer: all {} cases match llama-tokenize identically",
        tok_cases.len()
    );

    // 2. Single, batched, long SWA embeddings
    let long_ids = tok.encode(&long_text)?;
    let mut sc =
        model.new_scratch(&ctx, long_ids.len().max(2048), batch_texts.len().max(8))?;

    let (lily_single, _) =
        model.embed_texts(&ctx, &mut sc, &[batch_texts[0]], None, true)?;
    let (lily_batch, _) = model.embed_texts(&ctx, &mut sc, &batch_texts, None, true)?;
    let (lily_long, _) =
        model.embed_texts(&ctx, &mut sc, &[long_text.as_str()], None, true)?;

    let check = |label: &str, a: &[f32], b: &[f32], min_cos: f32| -> Result<()> {
        let c = cosine(a, b);
        let md = max_abs_diff(a, b);
        println!("{label}: cosine={c:.6} max_abs={md:.6}");
        ensure!(c >= min_cos, "{label} cosine {c} < {min_cos}");
        Ok(())
    };

    check("single_short", &lily_single[0], &ref_single[0], 0.9999)?;
    for i in 0..batch_texts.len() {
        check(&format!("batch[{i}]"), &lily_batch[i], &ref_batch[i], 0.9999)?;
    }
    check(
        &format!("long_swa({} toks)", long_ids.len()),
        &lily_long[0],
        &ref_long[0],
        0.9999,
    )?;

    // 3. Packed batch vs single-sequence consistency
    for (i, &t) in batch_texts.iter().enumerate() {
        let (solo, _) = model.embed_texts(&ctx, &mut sc, &[t], None, true)?;
        check(&format!("packed_vs_single[{i}]"), &lily_batch[i], &solo[0], 0.99995)?;
    }

    Ok(())
}

fn bench_shape(
    ctx: &MetalContext,
    model: &EmbeddingGemma2Model,
    sc: &mut Scratch,
    batch: usize,
    tokens: usize,
    warmup: usize,
    iters: usize,
) -> Result<()> {
    let mut seq = Vec::with_capacity(tokens);
    seq.push(model.cfg.bos);
    for p in 1..tokens.saturating_sub(1) {
        seq.push(100 + (p as u32 % 4096));
    }
    if tokens > 1 {
        seq.push(model.cfg.eos);
    }
    let seqs: Vec<&[u32]> = vec![seq.as_slice(); batch];

    for _ in 0..warmup {
        let _ = model.embed_token_batches(ctx, sc, &seqs, None, true)?;
    }
    let _ = lily::metal::profile::take();

    let mut dts = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = model.embed_token_batches(ctx, sc, &seqs, None, true)?;
        dts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    dts.sort_by(f64::total_cmp);
    let med = dts[dts.len() / 2];
    let min = dts[0];
    let max = *dts.last().unwrap_or(&med);
    let total_tok = (batch * tokens) as f64;
    let seq_s = (batch as f64) / (med * 1e-3);
    let tok_s = total_tok / (med * 1e-3);
    println!(
        "batch={batch:3} len={tokens:4} total_tok={:5}: median={med:7.3} ms (min={min:7.3}, max={max:7.3})  {seq_s:8.1} seq/s  {tok_s:9.1} tok/s",
        batch * tokens
    );
    profile_report(iters);
    Ok(())
}

fn run_bench(
    model_path: &Path,
    batch: usize,
    tokens: usize,
    warmup: usize,
    iters: usize,
    matrix: bool,
) -> Result<()> {
    lily::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let model = EmbeddingGemma2Model::load(&ctx, model_path)?;
    let mut sc = model.new_scratch(&ctx, (batch * tokens).max(4096), batch.max(64))?;

    if matrix {
        for &(b, l) in &[
            (1usize, 32usize),
            (1, 128),
            (1, 512),
            (1, 2048),
            (16, 64),
            (32, 64),
            (64, 64),
            (8, 512),
            (2, 2048),
        ] {
            bench_shape(&ctx, &model, &mut sc, b, l, warmup, iters)?;
        }
    } else {
        bench_shape(&ctx, &model, &mut sc, batch, tokens, warmup, iters)?;
    }
    Ok(())
}

fn factor_grid(target_soft: usize, max_side_soft: usize) -> (usize, usize) {
    let mut best = (target_soft.min(max_side_soft).max(1), 1usize);
    let limit = (target_soft as f64).sqrt().floor() as usize;
    for d in (1..=limit).rev() {
        if target_soft.is_multiple_of(d) {
            let q = target_soft / d;
            if q <= max_side_soft && d <= max_side_soft {
                return (q, d);
            }
            best = (q.min(max_side_soft), d.min(max_side_soft));
        }
    }
    best
}

fn synthetic_vision_input(vcfg: &VisionConfig, soft_tokens: usize) -> VisionInput {
    let merge = vcfg.merge_size.max(1);
    let max_side_soft = (vcfg.pos_size / merge).max(1);
    let (sw, sh) = factor_grid(soft_tokens.max(1), max_side_soft);
    let grid_w = sw * merge;
    let grid_h = sh * merge;
    let n_patches = grid_w * grid_h;
    let patch_dim = 3 * vcfg.patch_size * vcfg.patch_size;
    let patches: Vec<f32> =
        (0..n_patches * patch_dim).map(|i| ((i % 251) as f32) * 0.007 - 0.9).collect();
    let mut pos_x = Vec::with_capacity(n_patches);
    let mut pos_y = Vec::with_capacity(n_patches);
    for py in 0..grid_h {
        for px in 0..grid_w {
            pos_x.push(px as u32);
            pos_y.push(py as u32);
        }
    }
    VisionInput {
        patches,
        pos_x,
        pos_y,
        grid_w,
        grid_h,
        n_patches,
        soft_tokens: sw * sh,
    }
}

fn synthetic_audio_chunks(acfg: &AudioConfig, secs: f32) -> Result<Vec<AudioMelChunk>> {
    let n_samples = ((secs.max(0.1) * acfg.sample_rate as f32).round() as usize)
        .max(acfg.window_len);
    let pcm: Vec<f32> =
        (0..n_samples).map(|i| (i as f32 * 0.025).sin() * 0.5).collect();
    compute_gemma4a_log_mel(&pcm, acfg)
}

fn synthetic_video(
    vcfg: &VisionConfig,
    frames: usize,
    soft_per_frame: usize,
) -> DecodedVideo {
    let frame = synthetic_vision_input(vcfg, soft_per_frame);
    let timestamps: Vec<f32> = (0..frames).map(|i| i as f32).collect();
    DecodedVideo {
        frames: vec![frame; frames],
        frame_timestamps_s: timestamps,
        duration_s: frames as f32,
        audio: Vec::new(),
    }
}

fn bench_mm_shape(
    ctx: &MetalContext,
    model: &EmbeddingGemma2Model,
    mm_sc: &mut MultimodalScratch,
    label: &str,
    inputs: &[MultimodalInput],
    warmup: usize,
    iters: usize,
) -> Result<()> {
    let mut prompt_tokens = 0usize;
    for _ in 0..warmup {
        let (_, pt) = model.embed_multimodal(ctx, mm_sc, inputs, None, true)?;
        prompt_tokens = pt;
    }
    if warmup == 0 {
        let (_, pt) = model.embed_multimodal(ctx, mm_sc, inputs, None, true)?;
        prompt_tokens = pt;
    }
    let _ = lily::metal::profile::take();

    let mut dts = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        let _ = model.embed_multimodal(ctx, mm_sc, inputs, None, true)?;
        dts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    dts.sort_by(f64::total_cmp);
    let med = dts[dts.len() / 2];
    let min = dts[0];
    let max = *dts.last().unwrap_or(&med);
    let seq_s = (inputs.len() as f64) / (med * 1e-3);
    let tok_s = (prompt_tokens as f64) / (med * 1e-3);
    println!(
        "{label:<28} batch={:2} tok={prompt_tokens:5}: median={med:7.3} ms (min={min:7.3}, max={max:7.3})  {seq_s:7.1} seq/s  {tok_s:8.1} tok/s",
        inputs.len()
    );
    profile_report(iters.max(1));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_mm(
    model_path: &Path,
    mmproj: Option<PathBuf>,
    no_mmproj: bool,
    modality: BenchModality,
    batch: usize,
    image_soft_tokens: usize,
    audio_secs: f32,
    video_frames: usize,
    video_soft_tokens: usize,
    warmup: usize,
    iters: usize,
) -> Result<()> {
    lily::instance::acquire()?;
    let mm_path = resolve_mmproj(model_path, mmproj, no_mmproj)?.context(
        "multimodal bench requires an mmproj GGUF (--mmproj or sibling mmproj*.gguf)",
    )?;
    let ctx = MetalContext::new()?;
    let model =
        EmbeddingGemma2Model::load_with_mmproj(&ctx, model_path, Some(&mm_path))?;
    let mm = model.mmproj.as_ref().context("mmproj did not load")?;
    let vcfg = &mm.vision.as_ref().context("mmproj missing vision encoder")?.cfg;
    let acfg = &mm.audio.as_ref().context("mmproj missing audio encoder")?.cfg;
    let mut mm_sc = MultimodalScratch::new(
        &ctx,
        &model.cfg,
        model.mmproj.as_ref(),
        MAX_PACK_TOKENS,
        batch.max(64),
    )?;

    match modality {
        BenchModality::Text => unreachable!(),
        BenchModality::Image => {
            let vis = synthetic_vision_input(vcfg, image_soft_tokens);
            let inputs =
                vec![
                    MultimodalInput { parts: vec![MultimodalPart::Image(vis)] };
                    batch
                ];
            let label = format!("image {batch}x{image_soft_tokens}");
            bench_mm_shape(&ctx, &model, &mut mm_sc, &label, &inputs, warmup, iters)?;
        }
        BenchModality::Audio => {
            let aud = synthetic_audio_chunks(acfg, audio_secs)?;
            let inputs =
                vec![
                    MultimodalInput { parts: vec![MultimodalPart::Audio(aud)] };
                    batch
                ];
            let label = format!("audio {batch}x{audio_secs:.1}s");
            bench_mm_shape(&ctx, &model, &mut mm_sc, &label, &inputs, warmup, iters)?;
        }
        BenchModality::Video => {
            let dec = synthetic_video(vcfg, video_frames, video_soft_tokens);
            let inputs = vec![
                MultimodalInput {
                    parts: vec![MultimodalPart::Video {
                        decoded: dec,
                        add_timestamps: true,
                    }],
                };
                batch
            ];
            let label = format!("video {batch}x({video_frames}x{video_soft_tokens})");
            bench_mm_shape(&ctx, &model, &mut mm_sc, &label, &inputs, warmup, iters)?;
        }
        BenchModality::Mixed => {
            let vis = synthetic_vision_input(vcfg, image_soft_tokens);
            let aud = synthetic_audio_chunks(acfg, audio_secs)?;
            let inputs = vec![
                MultimodalInput {
                    parts: vec![
                        MultimodalPart::Text("Photo and sound clip: ".into()),
                        MultimodalPart::Image(vis),
                        MultimodalPart::Text(" ".into()),
                        MultimodalPart::Audio(aud),
                    ],
                };
                batch
            ];
            let label = format!("mixed {batch}x(txt+img+aud)");
            bench_mm_shape(&ctx, &model, &mut mm_sc, &label, &inputs, warmup, iters)?;
        }
        BenchModality::All => {
            let vis_280 = synthetic_vision_input(vcfg, 280);
            let aud_5s = synthetic_audio_chunks(acfg, 5.0)?;
            let aud_30s = synthetic_audio_chunks(acfg, 30.0)?;
            let vid_8 = synthetic_video(vcfg, 8, 140);
            let vid_32 = synthetic_video(vcfg, 32, 140);

            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "image 1x280",
                &[MultimodalInput {
                    parts: vec![MultimodalPart::Image(vis_280.clone())],
                }],
                warmup,
                iters,
            )?;
            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "image 8x280",
                &vec![
                    MultimodalInput {
                        parts: vec![MultimodalPart::Image(vis_280.clone())]
                    };
                    8
                ],
                warmup,
                iters,
            )?;
            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "audio 5s",
                &[MultimodalInput {
                    parts: vec![MultimodalPart::Audio(aud_5s.clone())],
                }],
                warmup,
                iters,
            )?;
            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "audio 30s",
                &[MultimodalInput { parts: vec![MultimodalPart::Audio(aud_30s)] }],
                warmup,
                iters,
            )?;
            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "video 8x140",
                &[MultimodalInput {
                    parts: vec![MultimodalPart::Video {
                        decoded: vid_8,
                        add_timestamps: true,
                    }],
                }],
                warmup,
                iters,
            )?;
            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "video 32x140",
                &[MultimodalInput {
                    parts: vec![MultimodalPart::Video {
                        decoded: vid_32,
                        add_timestamps: true,
                    }],
                }],
                warmup,
                iters,
            )?;
            bench_mm_shape(
                &ctx,
                &model,
                &mut mm_sc,
                "mixed 1x(text+280img+5saud)",
                &[MultimodalInput {
                    parts: vec![
                        MultimodalPart::Text("Photo and sound clip: ".into()),
                        MultimodalPart::Image(vis_280),
                        MultimodalPart::Text(" ".into()),
                        MultimodalPart::Audio(aud_5s),
                    ],
                }],
                warmup,
                iters,
            )?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Embed {
            model,
            mmproj,
            no_mmproj,
            text,
            file,
            doc,
            image,
            audio,
            video,
            separate,
            image_max_soft_tokens,
            video_fps,
            video_max_frames,
            video_max_soft_tokens,
            video_timestamps,
            video_include_audio,
            dimensions,
            no_normalize,
            json,
        } => run_embed(EmbedArgs {
            model,
            mmproj,
            no_mmproj,
            texts: text,
            file,
            doc,
            images: image,
            audios: audio,
            videos: video,
            separate,
            image_max_soft_tokens,
            video_fps,
            video_max_frames,
            video_max_soft_tokens,
            video_timestamps,
            video_include_audio,
            dimensions,
            no_normalize,
            json,
        }),
        Cmd::Compare {
            model,
            mmproj,
            llama_server,
            image,
            audio,
            video,
            image_max_soft_tokens,
            video_timestamps,
            video_include_audio,
            llama_embedding,
            llama_tokenize,
            long_file,
        } => {
            if let Some(url) = llama_server {
                run_compare_mm_server(
                    &model,
                    mmproj,
                    &url,
                    image,
                    audio,
                    video,
                    image_max_soft_tokens,
                    video_timestamps,
                    video_include_audio,
                )
            } else {
                run_compare(&model, &llama_embedding, &llama_tokenize, &long_file)
            }
        }
        Cmd::Bench {
            model,
            mmproj,
            no_mmproj,
            modality,
            batch,
            tokens,
            image_soft_tokens,
            audio_secs,
            video_frames,
            video_soft_tokens,
            warmup,
            iters,
            matrix,
        } => {
            if modality == BenchModality::Text {
                run_bench(&model, batch, tokens, warmup, iters, matrix)
            } else {
                run_bench_mm(
                    &model,
                    mmproj,
                    no_mmproj,
                    modality,
                    batch,
                    image_soft_tokens,
                    audio_secs,
                    video_frames,
                    video_soft_tokens,
                    warmup,
                    iters,
                )
            }
        }
    }
}
