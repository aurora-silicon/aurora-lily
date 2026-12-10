//! Host-side image, audio, and video preprocessors for multimodal EmbeddingGemma 2:
//! - Vision (`gemma4v`): PNG/JPEG decode (`qwen4exp::image`) + `ffmpeg` fallback for
//!   WebP/GIF/BMP/TIFF, aspect-ratio-preserving soft-token sizing, PIL-exact
//!   bicubic resize, normalization, and `(c, ky, kx)` `[n_patches, 768]` patchify.
//! - Audio (`gemma4a`): pure-Rust WAV decoder (PCM 8/16/24/32-bit, float32,
//!   polyphase/sinc resample to 16 kHz) + `ffmpeg` fallback for MP3/FLAC/OGG/M4A/Opus,
//!   matching `mtmd_audio_preprocessor_gemma4a` (30s chunks, semicausal left pad 160,
//!   periodic Hann 320->512 FFT, 128 HTK mel filterbank, `ln(max(v, 0.001))`).
//! - Video: `ffprobe` + `ffmpeg` frame & optional soundtrack extraction matching
//!   `EmbeddingGemma2VideoProcessor` (`fps=1`, `max_frames=32`, uniform/truncate
//!   overflow, `max_soft_tokens=140`, optional `mm:ss` timestamps).

use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

use super::mmproj::{AudioConfig, VisionConfig};
pub use crate::qwen4exp::image::{ImageLimits, RgbImage};
use crate::qwen4exp::image::{decode_image, resize_bicubic_slice};

/// Default visual soft-token budget per still image (`processor_config.json`).
pub const DEFAULT_IMAGE_MAX_SOFT_TOKENS: usize = 280;
/// Default visual soft-token budget per video frame (`processor_config.json`).
pub const DEFAULT_VIDEO_MAX_SOFT_TOKENS: usize = 140;
/// Default video sampling rate in frames per second.
pub const DEFAULT_VIDEO_FPS: f32 = 1.0;
/// Default maximum sampled frames per video clip.
pub const DEFAULT_VIDEO_MAX_FRAMES: usize = 32;
/// Upper bounds on what a request may ask for or carry: every one of these
/// sizes an allocation, so an unbounded value kills the process.
pub const MAX_SOFT_TOKENS: usize = 1120;
pub const MAX_VIDEO_FPS: f32 = 60.0;
pub const MAX_VIDEO_FRAMES: usize = 128;
pub const MAX_AUDIO_SECONDS: usize = 20 * 60;
const MAX_VIDEO_RAW_BYTES: usize = 1 << 30;
const WAV_RATES: std::ops::RangeInclusive<u32> = 8_000..=384_000;
/// CPU seconds one `ffmpeg` run may spend.
const FFMPEG_CPU_SECONDS: &str = "120";
/// Wall-clock time after which a child is killed: one that waits rather than
/// computes would otherwise never end.
const CHILD_WALL: Duration = Duration::from_secs(180);
const PROBE_BYTES: usize = 1 << 20;
/// Demuxers that read only the file they are given. Manifests (DASH, HLS,
/// concat) name other files, which a client's bytes must not reach.
const FFMPEG_FORMATS: &str = "mov,matroska,ogg,mp3,flac,wav,aac,avi,mpeg,mpegts,mpegvideo,gif,\
                              webp_pipe,bmp_pipe,tiff_pipe";

/// `ffmpeg`/`ffprobe` restricted to [`FFMPEG_FORMATS`] and local files.
fn ff(program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.args(["-v", "error", "-format_whitelist", FFMPEG_FORMATS]);
    cmd.args(["-protocol_whitelist", "file"]);
    if program == "ffmpeg" {
        cmd.args(["-timelimit", FFMPEG_CPU_SECONDS]);
    }
    cmd
}

/// Preprocessed vision input ready for GPU `VisionTower::encode_batch`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionInput {
    /// `[n_patches, 768]` F32 row-major, inner layout `((c * patch + ky) * patch + kx)`.
    pub patches: Vec<f32>,
    /// X patch coordinate `0..grid_w` per patch.
    pub pos_x: Vec<u32>,
    /// Y patch coordinate `0..grid_h` per patch.
    pub pos_y: Vec<u32>,
    pub grid_w: usize,
    pub grid_h: usize,
    pub n_patches: usize,
    pub soft_tokens: usize,
}

/// One <=30s log-mel chunk (`[n_frames, n_mel]` row-major) ready for `AudioTower`.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMelChunk {
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub n_mel: usize,
    pub n_out_tokens: usize,
}

/// Overflow handling strategy when a video yields more frames than `max_frames`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VideoOverflow {
    #[default]
    Uniform,
    Truncate,
}

/// Options controlling video decoding and frame/audio sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoOptions {
    pub fps: f32,
    pub max_frames: usize,
    pub overflow: VideoOverflow,
    pub max_soft_tokens_per_frame: usize,
    pub add_timestamps: bool,
    pub include_audio: bool,
}

impl Default for VideoOptions {
    fn default() -> Self {
        Self {
            fps: DEFAULT_VIDEO_FPS,
            max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            overflow: VideoOverflow::Uniform,
            max_soft_tokens_per_frame: DEFAULT_VIDEO_MAX_SOFT_TOKENS,
            add_timestamps: false,
            include_audio: false,
        }
    }
}

/// Preprocessed video frames and optional soundtrack audio chunks.
#[derive(Clone, Debug)]
pub struct DecodedVideo {
    pub frames: Vec<VisionInput>,
    pub frame_timestamps_s: Vec<f32>,
    pub duration_s: f32,
    pub audio: Vec<AudioMelChunk>,
}

/// Decodes encoded image bytes into an 8-bit [`RgbImage`]. Uses native Rust PNG/JPEG
/// decoders under `limits`, with `ffmpeg` fallback for WebP/GIF/BMP/TIFF.
pub fn decode_image_rgb(bytes: &[u8], limits: &ImageLimits) -> Result<RgbImage> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(&[0xFF, 0xD8]) {
        return decode_image(bytes, limits);
    }
    decode_image_with_ffmpeg(bytes, limits)
}

/// Computes `EmbeddingGemma2Processor::get_aspect_ratio_preserving_size` -> `(w, h)`,
/// both multiples of `patch_size * merge_size`, fitting within `max_soft_tokens`
/// merged visual tokens.
pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_soft_tokens: usize,
    merge_size: usize,
) -> Result<(usize, usize)> {
    ensure!(height > 0 && width > 0, "image {width} x {height} is zero-sized");
    ensure!(patch_size > 0 && merge_size > 0 && max_soft_tokens > 0);
    let max_patches = max_soft_tokens
        .checked_mul(merge_size * merge_size)
        .context("max_patches overflows")?;
    let side_mult = patch_size * merge_size;
    let total_px = (height as f64) * (width as f64);
    let target_px = (max_patches * patch_size * patch_size) as f64;
    let factor = (target_px / total_px).sqrt();
    let ideal_h = factor * (height as f64);
    let ideal_w = factor * (width as f64);

    let mut target_h = ((ideal_h / side_mult as f64).floor() as usize) * side_mult;
    let mut target_w = ((ideal_w / side_mult as f64).floor() as usize) * side_mult;

    if target_h == 0 && target_w == 0 {
        anyhow::bail!(
            "cannot resize {width}x{height} to fit {max_soft_tokens} tokens \
             with alignment {side_mult}"
        );
    }

    let max_side_len = (max_patches / (merge_size * merge_size)) * side_mult;
    if target_h == 0 {
        target_h = side_mult;
        target_w = (((width as f64 / height as f64).floor() as usize) * side_mult)
            .clamp(side_mult, max_side_len);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = (((height as f64 / width as f64).floor() as usize) * side_mult)
            .clamp(side_mult, max_side_len);
    }

    ensure!(
        target_h * target_w <= max_patches * patch_size * patch_size,
        "resized {target_w}x{target_h} exceeds {max_patches} patches"
    );
    Ok((target_w, target_h))
}

/// Computes `llama.cpp` `mtmd_image_preprocessor_dyn_size::get_target_size` -> `(w, h)`.
/// When an image fits within `[min_soft_tokens, max_soft_tokens]`, `dyn_size` and
/// `aspect_ratio_preserving_size` agree closely once rounded to `48` px multiples.
pub fn dyn_size_target(
    height: usize,
    width: usize,
    patch_size: usize,
    merge_size: usize,
    min_soft_tokens: usize,
    max_soft_tokens: usize,
) -> Result<(usize, usize)> {
    ensure!(height > 0 && width > 0, "image {width} x {height} is zero-sized");
    let align = (patch_size * merge_size) as f64;
    let min_pixels = (min_soft_tokens as f64) * align * align;
    let max_pixels = (max_soft_tokens as f64) * align * align;

    let mut w_bar = ((width as f64 / align).round().max(1.0)) * align;
    let mut h_bar = ((height as f64 / align).round().max(1.0)) * align;

    if h_bar * w_bar > max_pixels {
        let beta = ((height as f64) * (width as f64) / max_pixels).sqrt();
        h_bar = align.max((height as f64 / beta / align).floor() * align);
        w_bar = align.max((width as f64 / beta / align).floor() * align);
    } else if min_pixels > 0.0 && h_bar * w_bar < min_pixels {
        let beta = (min_pixels / ((height as f64) * (width as f64))).sqrt();
        h_bar = (height as f64 * beta / align).ceil() * align;
        w_bar = (width as f64 * beta / align).ceil() * align;
    }
    Ok((w_bar as usize, h_bar as usize))
}

/// Resizes, normalizes, and patchifies an RGB image for `VisionTower` (`gemma4v`).
///
/// When `min_soft_tokens` is `Some(min)`, uses `llama.cpp`'s `[min, max]` `dyn_size`
/// rule (used for `llama-server` parity tests); when `None`, uses Hugging Face
/// `EmbeddingGemma2Processor::get_aspect_ratio_preserving_size`.
pub fn preprocess_image_rgb(
    rgb: &RgbImage,
    cfg: &VisionConfig,
    max_soft_tokens: usize,
    min_soft_tokens: Option<usize>,
) -> Result<VisionInput> {
    preprocess_image_rgb_slice(
        &rgb.data,
        rgb.width,
        rgb.height,
        cfg,
        max_soft_tokens,
        min_soft_tokens,
    )
}

fn preprocess_image_rgb_slice(
    src_data: &[u8],
    src_w: usize,
    src_h: usize,
    cfg: &VisionConfig,
    max_soft_tokens: usize,
    min_soft_tokens: Option<usize>,
) -> Result<VisionInput> {
    let (target_w, target_h) = match min_soft_tokens {
        Some(min_toks) => dyn_size_target(
            src_h,
            src_w,
            cfg.patch_size,
            cfg.merge_size,
            min_toks,
            max_soft_tokens,
        )?,
        None => aspect_ratio_preserving_size(
            src_h,
            src_w,
            cfg.patch_size,
            max_soft_tokens,
            cfg.merge_size,
        )?,
    };
    let resized_owned = if target_w == src_w && target_h == src_h {
        None
    } else {
        Some(resize_bicubic_slice(src_data, src_w, src_h, target_w, target_h))
    };
    let pixels: &[u8] = match resized_owned.as_ref() {
        Some(img) => &img.data,
        None => src_data,
    };

    let ps = cfg.patch_size;
    let ps2 = ps * ps;
    let grid_w = target_w / ps;
    let grid_h = target_h / ps;
    let n_patches = grid_w * grid_h;
    let soft_tokens = n_patches / (cfg.merge_size * cfg.merge_size);
    let patch_dim = 3 * ps2;

    let mut patches = vec![0.0f32; n_patches * patch_dim];
    let mut pos_x = Vec::with_capacity(n_patches);
    let mut pos_y = Vec::with_capacity(n_patches);
    for py in 0..grid_h {
        let y = py as u32;
        for px in 0..grid_w {
            pos_x.push(px as u32);
            pos_y.push(y);
        }
    }

    // Precompute normalization scale and offset per RGB channel:
    // x_raw = (((u8 / 255.0) - mean) / std) * 2.0 - 1.0
    let s0 = 2.0 / (255.0 * cfg.image_std[0]);
    let s1 = 2.0 / (255.0 * cfg.image_std[1]);
    let s2 = 2.0 / (255.0 * cfg.image_std[2]);
    let b0 = -2.0 * cfg.image_mean[0] / cfg.image_std[0] - 1.0;
    let b1 = -2.0 * cfg.image_mean[1] / cfg.image_std[1] - 1.0;
    let b2 = -2.0 * cfg.image_mean[2] / cfg.image_std[2] - 1.0;

    let row_stride = grid_w * patch_dim;
    let do_patch_row = |(py, dst_row): (usize, &mut [f32])| {
        for px in 0..grid_w {
            let dst = &mut dst_row[px * patch_dim..(px + 1) * patch_dim];
            let (dst_r, rest) = dst.split_at_mut(ps2);
            let (dst_g, dst_b) = rest.split_at_mut(ps2);
            for ky in 0..ps {
                let src_row =
                    &pixels[((py * ps + ky) * target_w + px * ps) * 3..][..ps * 3];
                let off = ky * ps;
                for (kx, s) in src_row.chunks_exact(3).enumerate() {
                    dst_r[off + kx] = f32::from(s[0]) * s0 + b0;
                    dst_g[off + kx] = f32::from(s[1]) * s1 + b1;
                    dst_b[off + kx] = f32::from(s[2]) * s2 + b2;
                }
            }
        }
    };
    if n_patches >= 256 && grid_h >= 8 {
        patches.par_chunks_exact_mut(row_stride).enumerate().for_each(do_patch_row);
    } else {
        patches.chunks_exact_mut(row_stride).enumerate().for_each(do_patch_row);
    }

    Ok(VisionInput { patches, pos_x, pos_y, grid_w, grid_h, n_patches, soft_tokens })
}

/// Decodes arbitrary encoded image bytes and runs [`preprocess_image_rgb`].
pub fn preprocess_image_bytes(
    bytes: &[u8],
    limits: &ImageLimits,
    cfg: &VisionConfig,
    max_soft_tokens: usize,
    min_soft_tokens: Option<usize>,
) -> Result<VisionInput> {
    let rgb = decode_image_rgb(bytes, limits)?;
    preprocess_image_rgb(&rgb, cfg, max_soft_tokens, min_soft_tokens)
}

/// SSCP subsampling output time length for `n_frames` input frames (`kernel=3, stride=2, pad=1`).
pub fn sscp_output_frames(n_frames: usize) -> usize {
    if n_frames == 0 {
        return 0;
    }
    let f1 = (n_frames - 1) / 2 + 1;
    (f1 - 1) / 2 + 1
}

/// Decodes audio bytes (`WAV` in pure Rust for PCM 8/16/24/32-bit and float32;
/// `ffmpeg` fallback for MP3/FLAC/OGG/M4A/Opus/WebM) to 16 kHz mono F32 PCM in `[-1, 1]`.
pub fn decode_audio_pcm16k(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(!bytes.is_empty(), "audio data is empty");
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav_mono_16k(bytes);
    }
    decode_audio_with_ffmpeg(bytes)
}

/// Runs `cmd` keeping at most `limit` bytes of its stdout, and kills it past
/// that: frame counts, sizes and durations a container declares do not bound
/// what `ffmpeg` writes.
fn run_bounded(mut cmd: Command, limit: usize, what: &str) -> Result<Vec<u8>> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("running ffmpeg for {what}"))?;
    let pid = child.id() as libc::pid_t;
    let (done, finished) = mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        let late = finished.recv_timeout(CHILD_WALL) == Err(RecvTimeoutError::Timeout);
        if late {
            // SAFETY: the child is not reaped until this thread is joined, so
            // `pid` still names it.
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
        late
    });
    let mut stderr = child.stderr.take().context("ffmpeg stderr")?;
    // Drained beside stdout, so a noisy child cannot block on a full pipe.
    let errors = std::thread::spawn(move || {
        let mut head = Vec::new();
        let _ = (&mut stderr).take(4096).read_to_end(&mut head);
        let _ = std::io::copy(&mut stderr, &mut std::io::sink());
        head
    });
    let mut out = Vec::new();
    let read = child
        .stdout
        .take()
        .context("ffmpeg stdout")?
        .take(limit as u64 + 1)
        .read_to_end(&mut out);
    if read.is_err() || out.len() > limit {
        let _ = child.kill();
    }
    drop(done);
    let late = watchdog.join().unwrap_or(false);
    let status = child.wait().context("waiting for ffmpeg")?;
    let errors = errors.join().unwrap_or_default();
    ensure!(!late, "{what} was killed after {} s", CHILD_WALL.as_secs());
    read.context("reading ffmpeg output")?;
    ensure!(out.len() <= limit, "{what} produced more than {limit} bytes");
    ensure!(
        status.success(),
        "{what} failed: {}",
        String::from_utf8_lossy(&errors).trim()
    );
    Ok(out)
}

/// `select` expression keeping `indices`. Summed as a balanced tree, because
/// `ffmpeg` refuses an expression nested more than 100 deep.
pub fn select_frames_expr(indices: &[usize]) -> String {
    fn sum(indices: &[usize]) -> String {
        match indices {
            [] => "0".to_owned(),
            [i] => format!("eq(n,{i})"),
            _ => {
                let (a, b) = indices.split_at(indices.len() / 2);
                format!("({}+{})", sum(a), sum(b))
            }
        }
    }
    format!("select='{}'", sum(indices))
}

fn decode_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.checked_add(size).context("WAV chunk size overflows")?;
        ensure!(end <= bytes.len(), "WAV chunk exceeds file length");
        let chunk = &bytes[pos..end];
        if id == b"fmt " {
            ensure!(chunk.len() >= 16, "WAV fmt chunk too short");
            let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
            let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sample_rate =
                u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID's first 2 bytes.
            let actual_tag = if tag == 0xFFFE && chunk.len() >= 26 {
                u16::from_le_bytes([chunk[24], chunk[25]])
            } else {
                tag
            };
            fmt = Some((actual_tag, channels, sample_rate, bits));
        } else if id == b"data" {
            data = Some(chunk);
        }
        pos = end + (size & 1);
    }

    let (tag, channels, sample_rate, bits) = fmt.context("WAV missing fmt chunk")?;
    let pcm = data.context("WAV missing data chunk")?;
    ensure!(channels > 0, "WAV has 0 channels");
    ensure!(
        WAV_RATES.contains(&sample_rate),
        "WAV sample rate {sample_rate} Hz is outside {WAV_RATES:?}"
    );
    let ch = channels as usize;

    let mut mono = match (tag, bits) {
        (1, 8) => {
            let frames = pcm.len() / ch;
            let mut out = Vec::with_capacity(frames);
            for frame in pcm.chunks_exact(ch) {
                let sum: f32 =
                    frame.iter().map(|&b| (f32::from(b) - 128.0) / 128.0).sum();
                out.push(sum / ch as f32);
            }
            out
        }
        (1, 16) if ch == 1 => pcm
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) * (1.0 / 32768.0))
            .collect(),
        (1, 16) => {
            let stride = ch * 2;
            let mut out = Vec::with_capacity(pcm.len() / stride);
            for frame in pcm.chunks_exact(stride) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let v = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
                    sum += f32::from(v) / 32768.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (1, 24) => {
            let stride = ch * 3;
            let mut out = Vec::with_capacity(pcm.len() / stride);
            for frame in pcm.chunks_exact(stride) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let b = &frame[3 * c..3 * c + 3];
                    let raw = i32::from_le_bytes([b[0], b[1], b[2], 0]);
                    let signed = (raw << 8) >> 8;
                    sum += (signed as f32) / 8_388_608.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (1, 32) => {
            let stride = ch * 4;
            let mut out = Vec::with_capacity(pcm.len() / stride);
            for frame in pcm.chunks_exact(stride) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let v = i32::from_le_bytes([
                        frame[4 * c],
                        frame[4 * c + 1],
                        frame[4 * c + 2],
                        frame[4 * c + 3],
                    ]);
                    sum += (v as f64 / 2_147_483_648.0) as f32;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let stride = ch * 4;
            let mut out = Vec::with_capacity(pcm.len() / stride);
            for frame in pcm.chunks_exact(stride) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes([
                        frame[4 * c],
                        frame[4 * c + 1],
                        frame[4 * c + 2],
                        frame[4 * c + 3],
                    ]);
                    ensure!(s.is_finite(), "WAV float sample is not finite");
                    sum += s;
                }
                let avg = sum / ch as f32;
                ensure!(avg.is_finite(), "WAV float sample overflows f32");
                out.push(avg);
            }
            out
        }
        _ => bail!("unsupported WAV format tag {tag} with {bits} bits/sample"),
    };

    ensure_audio_length(mono.len(), sample_rate as usize)?;
    if sample_rate != 16_000 {
        mono = resample_sinc_lanczos(&mono, sample_rate, 16_000);
    }
    Ok(mono)
}

fn ensure_audio_length(samples: usize, rate: usize) -> Result<()> {
    ensure!(
        samples <= MAX_AUDIO_SECONDS * rate,
        "audio is longer than {MAX_AUDIO_SECONDS} s"
    );
    Ok(())
}

const LANCZOS_A: i32 = 3;
/// Maximum polyphase period (`dst_rate / gcd(src_rate, dst_rate)`) that uses a
/// precomputed FIR table (covers all standard rates 8k..384k -> 16k).
const MAX_POLYPHASE_PHASES: usize = 1024;
/// Minimum output sample count to fan out WAV resampling across rayon.
const RESAMPLE_PAR_SAMPLES: usize = 4096;

#[inline]
fn lanczos_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax < f64::from(LANCZOS_A) {
        let px = std::f64::consts::PI * x;
        let pax = px / f64::from(LANCZOS_A);
        (px.sin() / px) * (pax.sin() / pax)
    } else {
        0.0
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

struct PolyphaseLanczos {
    p: u64,
    q: u64,
    radius: isize,
    taps: usize,
    /// `[q * taps]` pre-normalized weights (`w / wsum`) for interior samples.
    w_norm: Vec<f64>,
    /// `[q * taps]` raw weights for boundary samples where some taps are OOB.
    w_raw: Vec<f64>,
}

impl PolyphaseLanczos {
    fn new(src_rate: u32, dst_rate: u32) -> Self {
        let g = gcd_u32(src_rate, dst_rate);
        let p = u64::from(src_rate / g);
        let q = u64::from(dst_rate / g);
        let ratio = f64::from(dst_rate) / f64::from(src_rate);
        let filter_scale = ratio.min(1.0);
        let radius = (f64::from(LANCZOS_A) / filter_scale).ceil() as isize;
        let taps = (2 * radius + 1) as usize;
        let q_usize = q as usize;
        let mut w_raw = vec![0.0f64; q_usize * taps];
        let mut w_norm = vec![0.0f64; q_usize * taps];
        for phase in 0..q_usize {
            let frac = ((phase as u64 * p) % q) as f64 / (q as f64);
            let raw_row = &mut w_raw[phase * taps..(phase + 1) * taps];
            let norm_row = &mut w_norm[phase * taps..(phase + 1) * taps];
            let mut wsum = 0.0f64;
            for (t, slot) in raw_row.iter_mut().enumerate() {
                let d = t as isize - radius;
                let w = lanczos_weight((frac - d as f64) * filter_scale);
                *slot = w;
                wsum += w;
            }
            if wsum > 0.0 {
                let inv = 1.0 / wsum;
                for (n, &r) in norm_row.iter_mut().zip(raw_row.iter()) {
                    *n = r * inv;
                }
            }
        }
        Self { p, q, radius, taps, w_norm, w_raw }
    }

    fn resample(&self, samples: &[f32], out_len: usize) -> Vec<f32> {
        let n_in = samples.len() as isize;
        let p = self.p;
        let q = self.q;
        let radius = self.radius;
        let taps = self.taps;
        let w_norm = &self.w_norm;
        let w_raw = &self.w_raw;
        let mut out = vec![0.0f32; out_len];

        let fill_chunk = |base: usize, chunk: &mut [f32]| {
            for (off, dst) in chunk.iter_mut().enumerate() {
                let i = (base + off) as u64;
                let num = i * p;
                let k0 = (num / q) as isize;
                let phase = (i % q) as usize;
                let w_off = phase * taps;
                if k0 >= radius && k0 + radius < n_in {
                    let src = &samples[(k0 - radius) as usize..][..taps];
                    let w = &w_norm[w_off..w_off + taps];
                    let mut acc = 0.0f64;
                    for (&s, &wt) in src.iter().zip(w) {
                        acc += f64::from(s) * wt;
                    }
                    *dst = acc as f32;
                } else {
                    let start_d = (-radius).max(-k0);
                    let end_d = radius.min(n_in - 1 - k0);
                    let w = &w_raw[w_off..w_off + taps];
                    let mut acc = 0.0f64;
                    let mut wsum = 0.0f64;
                    for d in start_d..=end_d {
                        let wt = w[(d + radius) as usize];
                        acc += f64::from(samples[(k0 + d) as usize]) * wt;
                        wsum += wt;
                    }
                    *dst = if wsum > 0.0 { (acc / wsum) as f32 } else { 0.0 };
                }
            }
        };

        if out_len >= RESAMPLE_PAR_SAMPLES {
            const CHUNK: usize = 2048;
            out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
                fill_chunk(ci * CHUNK, chunk);
            });
        } else {
            fill_chunk(0, &mut out);
        }
        out
    }
}

fn cached_polyphase(src_rate: u32, dst_rate: u32) -> Option<&'static PolyphaseLanczos> {
    static P48K: OnceLock<PolyphaseLanczos> = OnceLock::new();
    static P44K1: OnceLock<PolyphaseLanczos> = OnceLock::new();
    static P32K: OnceLock<PolyphaseLanczos> = OnceLock::new();
    static P24K: OnceLock<PolyphaseLanczos> = OnceLock::new();
    match (src_rate, dst_rate) {
        (48_000, 16_000) => {
            Some(P48K.get_or_init(|| PolyphaseLanczos::new(48_000, 16_000)))
        }
        (44_100, 16_000) => {
            Some(P44K1.get_or_init(|| PolyphaseLanczos::new(44_100, 16_000)))
        }
        (32_000, 16_000) => {
            Some(P32K.get_or_init(|| PolyphaseLanczos::new(32_000, 16_000)))
        }
        (24_000, 16_000) => {
            Some(P24K.get_or_init(|| PolyphaseLanczos::new(24_000, 16_000)))
        }
        _ => None,
    }
}

fn resample_sinc_lanczos(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == dst_rate {
        return samples.to_vec();
    }
    let ratio = f64::from(dst_rate) / f64::from(src_rate);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    if let Some(poly) = cached_polyphase(src_rate, dst_rate) {
        return poly.resample(samples, out_len);
    }
    let q = (dst_rate / gcd_u32(src_rate, dst_rate)) as usize;
    if q <= MAX_POLYPHASE_PHASES {
        let poly = PolyphaseLanczos::new(src_rate, dst_rate);
        return poly.resample(samples, out_len);
    }

    // General fallback for arbitrary non-compact rational ratios.
    let filter_scale = ratio.min(1.0);
    let radius = (f64::from(LANCZOS_A) / filter_scale).ceil() as isize;
    let n_in = samples.len() as isize;
    let mut out = vec![0.0f32; out_len];
    let fill_chunk = |base: usize, chunk: &mut [f32]| {
        for (off, dst) in chunk.iter_mut().enumerate() {
            let i = base + off;
            let center = (i as f64) / ratio;
            let k0 = center.floor() as isize;
            let k_lo = (k0 - radius).max(0);
            let k_hi = (k0 + radius).min(n_in - 1);
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for k in k_lo..=k_hi {
                let w = lanczos_weight((center - k as f64) * filter_scale);
                acc += f64::from(samples[k as usize]) * w;
                wsum += w;
            }
            *dst = if wsum > 0.0 { (acc / wsum) as f32 } else { 0.0 };
        }
    };
    if out_len >= RESAMPLE_PAR_SAMPLES {
        const CHUNK: usize = 2048;
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
            fill_chunk(ci * CHUNK, chunk);
        });
    } else {
        fill_chunk(0, &mut out);
    }
    out
}

/// Cached tables for Gemma 4 Audio log-mel spectrogram: periodic Hann window,
/// packed N/2-point real-FFT bit-reversal + stage/unpack twiddles, and sparse
/// HTK mel filterbank spans.
struct MelPlan {
    n_fft: usize,
    win_len: usize,
    /// `win_len` periodic Hann window values promoted from `f32` to `f64`.
    hann: Vec<f64>,
    /// Bit-reversal map for the packed `m = n_fft / 2` complex FFT.
    bitrev: Vec<usize>,
    /// Contiguous twiddles `(cos, sin)` for stages `len = 8, 16, ..., m`.
    /// Stage with `half` occupies `half` entries starting at `half - 4`.
    stage_tw_re: Vec<f64>,
    stage_tw_im: Vec<f64>,
    /// Real-FFT unpack twiddles `W_{n_fft}^k` for `k = 0..m/2`.
    unpack_re: Vec<f64>,
    unpack_im: Vec<f64>,
    /// Per mel bin `m`: `(start_bin, weights_offset, len)` of contiguous nonzero
    /// triangular HTK filterbank entries.
    mel_bins: Vec<(usize, usize, usize)>,
    mel_weights: Vec<f64>,
}

struct MelScratch {
    zr: Vec<f64>,
    zi: Vec<f64>,
    mag: Vec<f64>,
}

impl MelScratch {
    fn new(n_fft: usize) -> Self {
        let m = n_fft / 2;
        Self { zr: vec![0.0f64; m], zi: vec![0.0f64; m], mag: vec![0.0f64; m + 1] }
    }
}

impl MelPlan {
    fn new(sample_rate: usize, n_fft: usize, win_len: usize, n_mel: usize) -> Self {
        let mut hann = Vec::with_capacity(win_len);
        for i in 0..win_len {
            let w = 0.5f32
                - 0.5f32
                    * ((2.0 * std::f64::consts::PI * i as f64) / win_len as f64).cos()
                        as f32;
            hann.push(f64::from(w));
        }

        let m = n_fft / 2;
        let bits = m.trailing_zeros();
        let bitrev: Vec<usize> =
            (0..m).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();

        // Stages len = 8..=m (half = 4..=m/2): total twiddles = m - 4 (or 0 if m < 8).
        let tw_len = m.saturating_sub(4);
        let mut stage_tw_re = Vec::with_capacity(tw_len);
        let mut stage_tw_im = Vec::with_capacity(tw_len);
        let mut len = 8usize;
        while len <= m {
            let half = len >> 1;
            let step = -2.0 * std::f64::consts::PI / (len as f64);
            for k in 0..half {
                let angle = step * (k as f64);
                stage_tw_re.push(angle.cos());
                stage_tw_im.push(angle.sin());
            }
            len <<= 1;
        }

        let half_m = m / 2;
        let mut unpack_re = Vec::with_capacity(half_m);
        let mut unpack_im = Vec::with_capacity(half_m);
        let step_n = -2.0 * std::f64::consts::PI / (n_fft as f64);
        for k in 0..half_m {
            let angle = step_n * (k as f64);
            unpack_re.push(angle.cos());
            unpack_im.push(angle.sin());
        }

        let dense = build_htk_mel_filterbank(
            n_mel,
            n_fft,
            sample_rate as f64,
            0.0,
            0.5 * sample_rate as f64,
        );
        let n_bins = n_fft / 2 + 1;
        let mut mel_bins = Vec::with_capacity(n_mel);
        let mut mel_weights = Vec::with_capacity(n_mel * 6);
        for b in 0..n_mel {
            let row = &dense[b * n_bins..(b + 1) * n_bins];
            let first = row.iter().position(|&w| w != 0.0);
            let last = row.iter().rposition(|&w| w != 0.0);
            match (first, last) {
                (Some(lo), Some(hi)) => {
                    let off = mel_weights.len();
                    for &w in &row[lo..=hi] {
                        mel_weights.push(f64::from(w));
                    }
                    mel_bins.push((lo, off, hi - lo + 1));
                }
                _ => mel_bins.push((0, 0, 0)),
            }
        }

        Self {
            n_fft,
            win_len,
            hann,
            bitrev,
            stage_tw_re,
            stage_tw_im,
            unpack_re,
            unpack_im,
            mel_bins,
            mel_weights,
        }
    }

    /// Computes one log-mel frame directly from `chunk` (virtual left-pad `pad_left`
    /// zeros) into `out_row`, reusing caller scratch buffers.
    #[inline]
    fn process_frame(
        &self,
        chunk: &[f32],
        pad_left: usize,
        base: usize,
        mel_floor: f64,
        scratch: &mut MelScratch,
        out_row: &mut [f32],
    ) {
        let m = self.n_fft / 2;
        let win_len = self.win_len;
        let hann = &self.hann;
        let bitrev = &self.bitrev;
        let zr = &mut scratch.zr;
        let zi = &mut scratch.zi;
        let mag = &mut scratch.mag;

        // Zero-fill packed buffer (elements >= win_len/2 stay zero-padded) and
        // pack even/odd real samples directly into bit-reversed positions.
        zr.fill(0.0);
        zi.fill(0.0);
        let win_pairs = win_len / 2;
        if base >= pad_left && base - pad_left + win_len <= chunk.len() {
            let src = &chunk[base - pad_left..base - pad_left + win_len];
            for k in 0..win_pairs {
                let br = bitrev[k];
                zr[br] = f64::from(src[2 * k]) * hann[2 * k];
                zi[br] = f64::from(src[2 * k + 1]) * hann[2 * k + 1];
            }
            if win_len & 1 != 0 {
                let idx = win_len - 1;
                zr[bitrev[win_pairs]] = f64::from(src[idx]) * hann[idx];
            }
        } else {
            let sample_at = |i: usize| -> f64 {
                let j = base + i;
                if j >= pad_left && j - pad_left < chunk.len() {
                    f64::from(chunk[j - pad_left])
                } else {
                    0.0
                }
            };
            for k in 0..win_pairs {
                let br = bitrev[k];
                zr[br] = sample_at(2 * k) * hann[2 * k];
                zi[br] = sample_at(2 * k + 1) * hann[2 * k + 1];
            }
            if win_len & 1 != 0 {
                let idx = win_len - 1;
                zr[bitrev[win_pairs]] = sample_at(idx) * hann[idx];
            }
        }

        // Stage len = 2 (half = 1, twiddle = (1, 0)).
        for start in (0..m).step_by(2) {
            let u_r = zr[start];
            let u_i = zi[start];
            let v_r = zr[start + 1];
            let v_i = zi[start + 1];
            zr[start] = u_r + v_r;
            zi[start] = u_i + v_i;
            zr[start + 1] = u_r - v_r;
            zi[start + 1] = u_i - v_i;
        }

        // Stage len = 4 (half = 2, twiddles = (1, 0) and (0, -1)).
        if m >= 4 {
            for start in (0..m).step_by(4) {
                let u0_r = zr[start];
                let u0_i = zi[start];
                let v0_r = zr[start + 2];
                let v0_i = zi[start + 2];
                zr[start] = u0_r + v0_r;
                zi[start] = u0_i + v0_i;
                zr[start + 2] = u0_r - v0_r;
                zi[start + 2] = u0_i - v0_i;

                let u1_r = zr[start + 1];
                let u1_i = zi[start + 1];
                // Multiply by -i: (a + bi)(-i) = b - ai.
                let v1_r = zi[start + 3];
                let v1_i = -zr[start + 3];
                zr[start + 1] = u1_r + v1_r;
                zi[start + 1] = u1_i + v1_i;
                zr[start + 3] = u1_r - v1_r;
                zi[start + 3] = u1_i - v1_i;
            }
        }

        // Stages len = 8..=m with cached twiddles.
        let mut len = 8usize;
        while len <= m {
            let half = len >> 1;
            let tw_off = half - 4;
            let tw_r = &self.stage_tw_re[tw_off..tw_off + half];
            let tw_i = &self.stage_tw_im[tw_off..tw_off + half];
            for start in (0..m).step_by(len) {
                for k in 0..half {
                    let i0 = start + k;
                    let i1 = i0 + half;
                    let wr = tw_r[k];
                    let wi = tw_i[k];
                    let u_r = zr[i0];
                    let u_i = zi[i0];
                    let x_r = zr[i1];
                    let x_i = zi[i1];
                    let v_r = x_r * wr - x_i * wi;
                    let v_i = x_r * wi + x_i * wr;
                    zr[i0] = u_r + v_r;
                    zi[i0] = u_i + v_i;
                    zr[i1] = u_r - v_r;
                    zi[i1] = u_i - v_i;
                }
            }
            len <<= 1;
        }

        // Unpack M-point complex FFT into N/2 + 1 real-FFT magnitudes.
        mag[0] = (zr[0] + zi[0]).abs();
        mag[m] = (zr[0] - zi[0]).abs();
        let half_m = m / 2;
        mag[half_m] = (zr[half_m] * zr[half_m] + zi[half_m] * zi[half_m]).sqrt();
        for k in 1..half_m {
            let mk = m - k;
            let a_r = zr[k];
            let a_i = zi[k];
            let b_r = zr[mk];
            let b_i = zi[mk];
            let e_r = 0.5 * (a_r + b_r);
            let e_i = 0.5 * (a_i - b_i);
            let o_r = 0.5 * (a_i + b_i);
            let o_i = 0.5 * (b_r - a_r);
            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let t_r = wr * o_r - wi * o_i;
            let t_i = wr * o_i + wi * o_r;
            let xk_r = e_r + t_r;
            let xk_i = e_i + t_i;
            let xmk_r = e_r - t_r;
            let xmk_i = e_i - t_i;
            mag[k] = (xk_r * xk_r + xk_i * xk_i).sqrt();
            mag[mk] = (xmk_r * xmk_r + xmk_i * xmk_i).sqrt();
        }

        // Sparse HTK mel projection (only nonzero triangular spans).
        for (dst, &(start_k, w_off, w_len)) in out_row.iter_mut().zip(&self.mel_bins) {
            let m_slice = &mag[start_k..start_k + w_len];
            let w_slice = &self.mel_weights[w_off..w_off + w_len];
            let mut acc = 0.0f64;
            for (&mv, &wv) in m_slice.iter().zip(w_slice) {
                acc += mv * wv;
            }
            *dst = acc.max(mel_floor).ln() as f32;
        }
    }
}

fn default_gemma4a_mel_plan() -> &'static MelPlan {
    static PLAN: OnceLock<MelPlan> = OnceLock::new();
    PLAN.get_or_init(|| MelPlan::new(16_000, 512, 320, 128))
}

/// Computes Gemma 4 Audio log-mel spectrogram chunks matching `llama.cpp`'s
/// `mtmd_audio_preprocessor_gemma4a` (`30s` chunks, periodic Hann 320->512 FFT,
/// 128 HTK mel bins in `0..8000 Hz`, `ln(max(v, 0.001))`).
/// Output rows have shape `[n_frames, 128]` row-major.
pub fn compute_gemma4a_log_mel(
    samples: &[f32],
    cfg: &AudioConfig,
) -> Result<Vec<AudioMelChunk>> {
    ensure!(!samples.is_empty(), "audio waveform is empty");
    let chunk_samples = 30usize * cfg.sample_rate;
    let n_fft = cfg.n_fft;
    let win_len = cfg.window_len;
    let hop = cfg.hop_len;
    ensure!(n_fft.is_power_of_two() && n_fft >= 4 && n_fft >= win_len);

    let custom_plan;
    let plan: &MelPlan = if cfg.sample_rate == 16_000
        && n_fft == 512
        && win_len == 320
        && cfg.n_mel == 128
    {
        default_gemma4a_mel_plan()
    } else {
        custom_plan = MelPlan::new(cfg.sample_rate, n_fft, win_len, cfg.n_mel);
        &custom_plan
    };

    let mel_floor = f64::from(cfg.mel_floor);
    let pad_left = win_len / 2;

    let mut chunks = Vec::new();
    for off in (0..samples.len()).step_by(chunk_samples) {
        let chunk = &samples[off..(off + chunk_samples).min(samples.len())];
        let n_with_left = chunk.len() + pad_left;
        if n_with_left < win_len + 1 {
            continue;
        }
        let pt_frames = (n_with_left - (win_len + 1)) / hop + 1;
        if pt_frames == 0 {
            continue;
        }

        let mut data = vec![0.0f32; pt_frames * cfg.n_mel];
        if pt_frames >= 64 {
            const BLOCK_FRAMES: usize = 16;
            let block_elems = BLOCK_FRAMES * cfg.n_mel;
            data.par_chunks_mut(block_elems).enumerate().for_each_init(
                || MelScratch::new(n_fft),
                |scratch, (bi, block_out)| {
                    let t0 = bi * BLOCK_FRAMES;
                    for (local_t, out_row) in
                        block_out.chunks_exact_mut(cfg.n_mel).enumerate()
                    {
                        plan.process_frame(
                            chunk,
                            pad_left,
                            (t0 + local_t) * hop,
                            mel_floor,
                            scratch,
                            out_row,
                        );
                    }
                },
            );
        } else {
            let mut scratch = MelScratch::new(n_fft);
            for (t, out_row) in data.chunks_exact_mut(cfg.n_mel).enumerate() {
                plan.process_frame(
                    chunk,
                    pad_left,
                    t * hop,
                    mel_floor,
                    &mut scratch,
                    out_row,
                );
            }
        }

        let n_out_tokens = sscp_output_frames(pt_frames).min(cfg.audio_seq_length);
        chunks.push(AudioMelChunk {
            data,
            n_frames: pt_frames,
            n_mel: cfg.n_mel,
            n_out_tokens,
        });
    }
    ensure!(!chunks.is_empty(), "audio clip is too short to produce any mel frames");
    Ok(chunks)
}

/// HTK mel filterbank (`[n_mel, n_fft/2 + 1]`, unit peak, no Slaney normalization),
/// matching `mtmd_audio_cache::fill_mel_filterbank_matrix(..., use_htk = true)`.
pub fn build_htk_mel_filterbank(
    n_mel: usize,
    n_fft: usize,
    sample_rate: f64,
    fmin: f64,
    fmax: f64,
) -> Vec<f32> {
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0f64.powf(m / 2595.0) - 1.0);
    let m_lo = hz_to_mel(fmin);
    let m_hi = hz_to_mel(fmax);
    let mut hz_pts = Vec::with_capacity(n_mel + 2);
    for i in 0..=(n_mel + 1) {
        let mel = m_lo + (m_hi - m_lo) * (i as f64 / (n_mel + 1) as f64);
        hz_pts.push(mel_to_hz(mel));
    }
    let n_bins = n_fft / 2 + 1;
    let bin_hz = sample_rate / n_fft as f64;
    let mut out = vec![0.0f32; n_mel * n_bins];
    for m in 0..n_mel {
        let f_left = hz_pts[m];
        let f_center = hz_pts[m + 1];
        let f_right = hz_pts[m + 2];
        let denom_l = (f_center - f_left).max(1e-30);
        let denom_r = (f_right - f_center).max(1e-30);
        for k in 0..n_bins {
            let f = k as f64 * bin_hz;
            let w = if f >= f_left && f <= f_center {
                (f - f_left) / denom_l
            } else if f > f_center && f <= f_right {
                (f_right - f) / denom_r
            } else {
                0.0
            };
            out[m * n_bins + k] = w as f32;
        }
    }
    out
}

/// In-place radix-2 Cooley-Tukey complex FFT (`re.len() == im.len()`, power of 2).
pub fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * std::f64::consts::PI / (len as f64);
        let wlen_r = angle.cos();
        let wlen_i = angle.sin();
        for start in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_r = re[start + k];
                let u_i = im[start + k];
                let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_r + v_r;
                im[start + k] = u_i + v_i;
                re[start + k + half] = u_r - v_r;
                im[start + k + half] = u_i - v_i;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

/// Computes sampled source frame indices matching
/// `EmbeddingGemma2VideoProcessor::sample_frames`.
pub fn sample_video_frame_indices(
    total_src_frames: usize,
    src_fps: f64,
    duration_s: f64,
    target_fps: Option<f64>,
    max_frames: Option<usize>,
    overflow: VideoOverflow,
) -> Result<Vec<usize>> {
    ensure!(total_src_frames > 0, "video has 0 frames");
    let step = match target_fps {
        Some(fps) if fps > 0.0 && src_fps > 0.0 && duration_s > 0.0 => {
            Some((src_fps / fps, ((duration_s * fps) as usize).max(1)))
        }
        _ => None,
    };
    let n = step.map_or(total_src_frames, |(_, n)| n);
    let take = match max_frames {
        Some(cap) => {
            ensure!(cap > 0, "max_frames must be positive");
            n.min(cap)
        }
        None => n,
    };
    Ok((0..take)
        .map(|i| {
            let pos = if take == n || overflow == VideoOverflow::Truncate {
                i
            } else if take == 1 {
                0
            } else {
                ((i as f64) * ((n - 1) as f64) / ((take - 1) as f64)) as usize
            };
            step.map_or(pos, |(step, _)| {
                ((pos as f64 * step) as usize).min(total_src_frames - 1)
            })
        })
        .collect())
}

/// Formats seconds as `"mm:ss"` matching `EmbeddingGemma2Processor::timestamp_fmt`.
pub fn format_video_timestamp(sec: f64) -> String {
    let s = sec.round().max(0.0) as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

const TEMP_PREFIX: &str = "lily_eg2_media_";

/// Removes this process's temporary media files: at exit, those of decodes
/// that will not finish.
pub fn remove_temp_media() {
    let mine = format!("{TEMP_PREFIX}{}_", std::process::id());
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().starts_with(&mine) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

struct TempMediaFile {
    path: PathBuf,
}

impl TempMediaFile {
    fn write_new(bytes: &[u8], ext: &str) -> Result<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        // The clock keeps a file a killed process left behind from colliding.
        let nanos =
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir()
            .join(format!("{TEMP_PREFIX}{}_{id}_{nanos}.{ext}", std::process::id(),));
        // Client media: owner-only, and never through a file already there.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("creating temp media {}", path.display()))?;
        let tmp = Self { path };
        file.write_all(bytes)
            .with_context(|| format!("writing temp media {}", tmp.path.display()))?;
        Ok(tmp)
    }
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Decodes video frames and optional soundtrack audio using `ffprobe` and `ffmpeg`.
pub fn decode_video(
    bytes: &[u8],
    opts: &VideoOptions,
    limits: &ImageLimits,
    vcfg: &VisionConfig,
    acfg: Option<&AudioConfig>,
    min_soft_tokens: Option<usize>,
) -> Result<DecodedVideo> {
    ensure!(!bytes.is_empty(), "video data is empty");
    let tmp = TempMediaFile::write_new(bytes, "bin")?;

    let mut probe = ff("ffprobe");
    probe
        .args(["-print_format", "json", "-show_streams", "-show_format"])
        .arg(&tmp.path);
    let probed = run_bounded(probe, PROBE_BYTES, "video probe")?;

    let info: serde_json::Value =
        serde_json::from_slice(&probed).context("parsing ffprobe JSON")?;
    let streams = info
        .get("streams")
        .and_then(|v| v.as_array())
        .context("ffprobe JSON has no streams")?;
    let vstream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|t| t.as_str()) == Some("video"))
        .context("input media has no video stream")?;
    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(|t| t.as_str()) == Some("audio"));

    let width = vstream.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let height = vstream.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    ensure!(
        width > 0
            && height > 0
            && width <= limits.max_side
            && height <= limits.max_side,
        "video dimensions {width}x{height} out of limits (max_side={})",
        limits.max_side
    );
    ensure!(
        u64::from(width) * u64::from(height) <= limits.max_source_pixels,
        "video frame pixel count {} exceeds {}",
        u64::from(width) * u64::from(height),
        limits.max_source_pixels
    );

    let rotation = vstream
        .get("side_data_list")
        .and_then(|v| v.as_array())
        .and_then(|list| list.iter().find_map(|d| d.get("rotation")?.as_f64()))
        .unwrap_or(0.0);
    let (width, height) = if (rotation.abs() % 180.0 - 90.0).abs() < 1.0 {
        (height, width)
    } else {
        (width, height)
    };

    let src_fps = parse_ffprobe_rate(
        vstream
            .get("avg_frame_rate")
            .and_then(|v| v.as_str())
            .or_else(|| vstream.get("r_frame_rate").and_then(|v| v.as_str())),
    )
    .unwrap_or(1.0);
    let duration_s = vstream
        .get("duration")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            info.get("format")
                .and_then(|f| f.get("duration"))
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<f64>().ok())
        })
        .unwrap_or(0.0);
    let nb_frames = vstream
        .get("nb_frames")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| {
            if duration_s > 0.0 && src_fps > 0.0 {
                (duration_s * src_fps).round().max(1.0) as usize
            } else {
                0
            }
        });

    let frame_bytes = (width as usize) * (height as usize) * 3;
    let run_video = || -> Result<(Vec<f32>, Vec<VisionInput>)> {
        // When metadata lacks exact frame count or fps, extract directly at target fps up to cap.
        let (timestamps_s, raw_rgb) = if nb_frames > 0 && src_fps > 0.0 {
            let dur =
                if duration_s > 0.0 { duration_s } else { nb_frames as f64 / src_fps };
            let mut target_indices = sample_video_frame_indices(
                nb_frames,
                src_fps,
                dur,
                (opts.fps > 0.0).then_some(f64::from(opts.fps)),
                Some(opts.max_frames),
                opts.overflow,
            )?;
            // `select` emits a source frame once, so repeats would shift timestamps.
            target_indices.dedup();
            // `scale` holds every frame to the probed size: a stream may change
            // resolution partway.
            let select_expr = format!(
                "{},scale={width}:{height}",
                select_frames_expr(&target_indices)
            );
            let raw = run_ffmpeg_raw_frames(
                &tmp.path,
                &[
                    "-vf",
                    &select_expr,
                    "-fps_mode",
                    "passthrough",
                    "-frames:v",
                    &target_indices.len().to_string(),
                ],
                target_indices.len(),
                frame_bytes,
            )?;
            let count = raw.len() / frame_bytes;
            let ts: Vec<f32> = target_indices[..count]
                .iter()
                .map(|&idx| (idx as f64 / src_fps) as f32)
                .collect();
            (ts, raw)
        } else {
            let vf = format!("fps={},scale={width}:{height}", opts.fps.max(0.1));
            let max_s = opts.max_frames.to_string();
            let raw = run_ffmpeg_raw_frames(
                &tmp.path,
                &["-vf", &vf, "-frames:v", &max_s],
                opts.max_frames,
                frame_bytes,
            )?;
            let count = raw.len() / frame_bytes;
            let ts: Vec<f32> =
                (0..count).map(|i| i as f32 / opts.fps.max(0.1)).collect();
            (ts, raw)
        };
        let n_frames = raw_rgb.len() / frame_bytes;
        ensure!(n_frames > 0, "ffmpeg decoded 0 video frames");

        let frames = if n_frames > 1 {
            raw_rgb
                .par_chunks_exact(frame_bytes)
                .map(|chunk| {
                    preprocess_image_rgb_slice(
                        chunk,
                        width as usize,
                        height as usize,
                        vcfg,
                        opts.max_soft_tokens_per_frame,
                        min_soft_tokens,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![preprocess_image_rgb_slice(
                &raw_rgb[..frame_bytes],
                width as usize,
                height as usize,
                vcfg,
                opts.max_soft_tokens_per_frame,
                min_soft_tokens,
            )?]
        };
        Ok((timestamps_s, frames))
    };

    let (video_res, audio_res) = if opts.include_audio && has_audio {
        if let Some(a) = acfg {
            rayon::join(run_video, || -> Result<Vec<AudioMelChunk>> {
                let pcm = run_ffmpeg_audio_path(&tmp.path)?;
                if pcm.is_empty() {
                    Ok(Vec::new())
                } else {
                    compute_gemma4a_log_mel(&pcm, a)
                }
            })
        } else {
            (run_video(), Ok(Vec::new()))
        }
    } else {
        (run_video(), Ok(Vec::new()))
    };
    let (timestamps_s, frames) = video_res?;
    let audio = audio_res?;

    let dur_out = if duration_s > 0.0 {
        duration_s as f32
    } else {
        timestamps_s.last().copied().unwrap_or(0.0)
    };

    Ok(DecodedVideo {
        frames,
        frame_timestamps_s: timestamps_s,
        duration_s: dur_out,
        audio,
    })
}

fn parse_ffprobe_rate(rate: Option<&str>) -> Option<f64> {
    let s = rate?;
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.parse().ok()?;
        let d: f64 = den.parse().ok()?;
        (d > 0.0 && n > 0.0).then_some(n / d)
    } else {
        let v: f64 = s.parse().ok()?;
        (v > 0.0).then_some(v)
    }
}

fn run_ffmpeg_raw_frames(
    path: &std::path::Path,
    extra_args: &[&str],
    expected_frames: usize,
    frame_bytes: usize,
) -> Result<Vec<u8>> {
    let limit = expected_frames
        .checked_mul(frame_bytes)
        .filter(|&n| n <= MAX_VIDEO_RAW_BYTES)
        .with_context(|| {
            format!(
                "{expected_frames} video frames of {frame_bytes} bytes exceed \
                 {MAX_VIDEO_RAW_BYTES} decoded bytes"
            )
        })?;
    let mut cmd = ff("ffmpeg");
    cmd.arg("-i").arg(path);
    cmd.args(extra_args);
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]);
    let mut buf = run_bounded(cmd, limit, "video decode")?;
    let aligned = (buf.len() / frame_bytes) * frame_bytes;
    buf.truncate(aligned);
    Ok(buf)
}

fn decode_image_with_ffmpeg(bytes: &[u8], limits: &ImageLimits) -> Result<RgbImage> {
    let tmp = TempMediaFile::write_new(bytes, "img")?;
    let mut probe = ff("ffprobe");
    probe
        .args([
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
        ])
        .arg(&tmp.path);
    let probed = run_bounded(probe, PROBE_BYTES, "image probe")
        .context("unsupported or corrupt image")?;
    let dims = String::from_utf8_lossy(&probed);
    let (w_s, h_s) = dims
        .trim()
        .split_once('x')
        .with_context(|| format!("unexpected ffprobe dimensions {dims:?}"))?;
    let w: u32 = w_s.parse().context("invalid image width")?;
    let h: u32 = h_s.parse().context("invalid image height")?;
    ensure!(
        w > 0 && h > 0 && w <= limits.max_side && h <= limits.max_side,
        "image dimensions {w}x{h} out of limits"
    );
    ensure!(
        u64::from(w) * u64::from(h) <= limits.max_source_pixels,
        "image pixel count {} exceeds {}",
        u64::from(w) * u64::from(h),
        limits.max_source_pixels
    );
    // `-noautorotate` keeps the probed size, as the PNG/JPEG decoders do.
    let mut cmd = ff("ffmpeg");
    cmd.args(["-noautorotate", "-i"]).arg(&tmp.path).args([
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    let rgb = run_bounded(cmd, w as usize * h as usize * 3, "image decode")?;
    RgbImage::new(w as usize, h as usize, rgb)
}

fn decode_audio_with_ffmpeg(bytes: &[u8]) -> Result<Vec<f32>> {
    // Always pass audio through a seekable temp file so ffmpeg parses container/gapless
    // headers (e.g., MP3 Xing/Info LAME delay) identically to offline decoders.
    let tmp = TempMediaFile::write_new(bytes, "aud")?;
    run_ffmpeg_audio_path(&tmp.path)
}

fn run_ffmpeg_audio_path(path: &std::path::Path) -> Result<Vec<f32>> {
    let mut cmd = ff("ffmpeg");
    cmd.arg("-i").arg(path).args(["-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]);
    // Not `-t`: it goes by timestamps, which the file's author writes.
    let pcm = run_bounded(
        cmd,
        MAX_AUDIO_SECONDS * 16_000 * 4,
        &format!("audio decode (at most {MAX_AUDIO_SECONDS} s)"),
    )?;
    ensure!(pcm.len().is_multiple_of(4), "odd f32le byte count");
    Ok(pcm
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/embeddinggemma2/media.rs"]
mod tests;
