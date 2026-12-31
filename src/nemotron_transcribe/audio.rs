//! Audio ingest of the Nemotron Transcribe API: an uploaded file to 16 kHz
//! mono samples on the PCM16 grid, as NeMo-Speech.cpp's `audio_ingest.cpp`,
//! `audio_decoders.cpp` and `audio_resampler.cpp` produce them
//! (docs/nemotron-transcribe.md).
//!
//! - WAV (RIFF, RIFX, RF64/BW64): PCM 8/16/24/32-bit, IEEE float 32/64,
//!   A-law, mu-law, and `WAVE_FORMAT_EXTENSIBLE` with those. A plain RIFF
//!   PCM16 / A-law / mu-law file takes the reference's strict integer path:
//!   the channel mean in integers truncated toward zero. Everything else is
//!   decoded to f32 (8-bit `(u - 128) / 128`, 16-bit `/ 32768`, 24/32-bit
//!   left-justified to 32 bits times 2^-31) and averaged in f32.
//! - FLAC and MP3 through Symphonia (the reference uses miniaudio's dr_flac
//!   and dr_mp3): FLAC samples are left-justified 32-bit integers in both, so
//!   they match exactly; MP3 decoders differ in their synthesis rounding, so
//!   MP3 samples land within two PCM16 steps of the reference's (gapless
//!   trimming on, as dr_mp3's), not bit for bit.
//! - Any other container is a 422, as in the reference.
//! - Other rates go through the same polyphase windowed-sinc resampler (the
//!   coefficients are computed in f64 where the reference uses `long double`,
//!   then both are rounded to f32: the tables match), and resampled or float
//!   audio is snapped to the PCM16 grid (`pcm16_round_trip`).
//!
//! The near-digital-silence gate and the duration limit of the SALM
//! recognizer live here too, since the server checks them on these samples.

use std::fmt;

/// The model's sample rate.
pub const TARGET_RATE: u32 = 16_000;
/// The longest upload the server accepts (`kMaxUploadSeconds`), and the
/// longest audio the recognizer takes (`kMaxDurationSeconds`).
pub const MAX_UPLOAD_SECONDS: f64 = 3600.0;
/// The fewest 16 kHz samples: two 10 ms mel frames, which the unbiased
/// per-feature standard deviation needs.
pub const MIN_SAMPLES: usize = 320;
/// Near-digital silence: every |x| below this peak (-60 dBFS) ...
pub const SILENCE_PEAK: f64 = 1e-3;
/// ... and an RMS below this (-90 dBFS).
pub const SILENCE_RMS: f64 = 3e-5;

const MIN_INPUT_RATE: u32 = 8_000;
const MAX_INPUT_RATE: u32 = 96_000;

/// The reference's client errors (400 or 422), or local cancellation (499).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioError {
    pub status: u16,
    pub message: String,
    /// Longer than the limits (`AudioLimitError` in the reference).
    pub over_limit: bool,
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AudioError {}

fn fail(status: u16, message: impl Into<String>) -> AudioError {
    AudioError { status, message: message.into(), over_limit: false }
}

fn over_limit_msg(message: impl Into<String>) -> AudioError {
    AudioError { status: 400, message: message.into(), over_limit: true }
}

fn over_limit() -> AudioError {
    over_limit_msg("audio exceeds configured limit")
}

fn malformed(what: &str) -> AudioError {
    fail(400, format!("malformed WAV: {what}"))
}

fn too_short() -> AudioError {
    fail(400, "audio is shorter than one feature frame (320 samples at 16 kHz)")
}

/// Limits of one decode (`IngestOptions`).
#[derive(Clone, Copy, Debug)]
pub struct IngestOptions {
    /// Cap on 16 kHz samples; `usize::MAX` disables it.
    pub max_samples: usize,
    /// Duration limit in seconds; 0 disables it.
    pub max_duration_seconds: f64,
    /// Fewest 16 kHz samples.
    pub min_samples: usize,
}

impl Default for IngestOptions {
    /// The upload limits.
    fn default() -> Self {
        Self {
            max_samples: MAX_UPLOAD_SECONDS as usize * TARGET_RATE as usize,
            max_duration_seconds: MAX_UPLOAD_SECONDS,
            min_samples: MIN_SAMPLES,
        }
    }
}

impl IngestOptions {
    /// Local files: no length limit (the recognizer applies its own).
    pub fn local_file() -> Self {
        Self { max_samples: usize::MAX, max_duration_seconds: 0.0, ..Self::default() }
    }
}

/// A decoded upload.
#[derive(Clone, Debug)]
pub struct DecodedAudio {
    /// 16 kHz mono samples, multiples of 1/32768.
    pub samples: Vec<f32>,
    /// The upload's own sample rate and channel count.
    pub source_rate: u32,
    pub channels: u16,
    /// `samples.len() / 16000` seconds.
    pub duration_s: f64,
    /// "wav-passthrough", "wav-decoded", "wav-resampled" (the integer WAV
    /// path), "wav", "flac" or "mp3".
    pub decoder: &'static str,
}

/// Decodes an upload with the default (upload) limits.
pub fn load_audio(bytes: &[u8]) -> Result<DecodedAudio, AudioError> {
    load_audio_cancellable(bytes, &|| false)
}

/// Poll between blocks so a disconnected upload does not hold the inference
/// worker through a whole recording. Never return partial audio.
pub fn load_audio_cancellable(
    bytes: &[u8],
    cancelled: &dyn Fn() -> bool,
) -> Result<DecodedAudio, AudioError> {
    decode_any_cancellable(bytes, &IngestOptions::default(), cancelled)
}

fn checkpoint(cancelled: &dyn Fn() -> bool) -> Result<(), AudioError> {
    if cancelled() { Err(fail(499, "audio decoding cancelled")) } else { Ok(()) }
}

// ---- small readers ----------------------------------------------------------

fn rd16(p: &[u8], be: bool) -> u16 {
    if be { u16::from_be_bytes([p[0], p[1]]) } else { u16::from_le_bytes([p[0], p[1]]) }
}

fn rd32(p: &[u8], be: bool) -> u32 {
    let b = [p[0], p[1], p[2], p[3]];
    if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
}

fn rd64le(p: &[u8]) -> u64 {
    u64::from(rd32(p, false)) | (u64::from(rd32(&p[4..], false)) << 32)
}

// ---- probing ----------------------------------------------------------------

/// The container, from the leading bytes (`probe_kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    RiffWave,
    Rifx,
    Rf64,
    Flac,
    Mp3,
    Other,
}

/// Bytes of a leading ID3v2 tag (header, body and footer), when `d` has one.
fn id3_len(d: &[u8]) -> Option<usize> {
    if d.len() >= 10 && &d[..3] == b"ID3" {
        let size = (usize::from(d[6] & 0x7f) << 21)
            | (usize::from(d[7] & 0x7f) << 14)
            | (usize::from(d[8] & 0x7f) << 7)
            | usize::from(d[9] & 0x7f);
        Some(10 + size + if d[5] & 0x10 != 0 { 10 } else { 0 })
    } else {
        None
    }
}

fn is_mpeg_sync(p: &[u8]) -> bool {
    // An MPEG-1/2/2.5 audio frame header: 11-bit sync, layer != 00 (ADTS),
    // bitrate != 1111, version != 01 (reserved).
    p.len() >= 4
        && p[0] == 0xFF
        && (p[1] & 0xE0) == 0xE0
        && (p[1] & 0x06) != 0
        && (p[2] & 0xF0) != 0xF0
        && (p[1] & 0x18) != 0x08
}

pub fn probe_kind(d: &[u8]) -> Kind {
    if d.len() >= 12 && &d[8..12] == b"WAVE" {
        match &d[..4] {
            b"RIFF" => return Kind::RiffWave,
            b"RIFX" => return Kind::Rifx,
            b"RF64" | b"BW64" => return Kind::Rf64,
            _ => {}
        }
    }
    if d.len() >= 4 && &d[..4] == b"fLaC" {
        return Kind::Flac;
    }
    if let Some(tag) = id3_len(d) {
        if tag + 4 <= d.len() && &d[tag..tag + 4] == b"fLaC" {
            return Kind::Flac;
        }
        return Kind::Mp3;
    }
    if is_mpeg_sync(d) {
        return Kind::Mp3;
    }
    Kind::Other
}

// ---- strict RIFF (integer path) ---------------------------------------------

const PCM: u16 = 1;
const ALAW: u16 = 6;
const MULAW: u16 = 7;

struct StrictWav<'a> {
    format: u16,
    channels: u16,
    bits: u16,
    sample_rate: u32,
    data: &'a [u8],
    canonical_header: bool,
}

/// Strict RIFF/WAVE parsing (`parse_strict_wav`): a declared size past the
/// end, a truncated chunk or a missing fmt/data chunk is a 400. A streamed
/// WAV (sizes 0xFFFFFFFF) runs its data chunk to the end, cut to whole
/// frames.
fn parse_strict_wav<'a>(
    d: &'a [u8],
    cancelled: &dyn Fn() -> bool,
) -> Result<StrictWav<'a>, AudioError> {
    let len = d.len();
    if len < 12 || &d[..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err(malformed("missing RIFF/WAVE header"));
    }
    const UNKNOWN: u32 = 0xFFFF_FFFF;
    let declared = u64::from(rd32(&d[4..], false));
    if declared != u64::from(UNKNOWN) && declared + 8 > len as u64 {
        return Err(malformed("truncated RIFF payload"));
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<(usize, usize, bool)> = None;
    while pos + 8 <= len {
        checkpoint(cancelled)?;
        let id = &d[pos..pos + 4];
        let mut chunk = u64::from(rd32(&d[pos + 4..], false));
        let start = (pos + 8) as u64;
        let open_ended = chunk == u64::from(UNKNOWN) && id == b"data";
        if open_ended {
            chunk = len as u64 - start;
        }
        let end = start + chunk;
        if end > len as u64 {
            return Err(malformed("truncated chunk"));
        }
        let s = start as usize;
        if id == b"fmt " && fmt.is_none() {
            if chunk < 16 {
                return Err(malformed("short fmt chunk"));
            }
            fmt = Some((
                rd16(&d[s..], false),
                rd16(&d[s + 2..], false),
                rd32(&d[s + 4..], false),
                rd16(&d[s + 14..], false),
            ));
        } else if id == b"data" && data.is_none() {
            data = Some((s, chunk as usize, open_ended));
            if open_ended {
                break;
            }
        }
        pos = (end + (chunk & 1)) as usize;
    }
    let (format, channels, sample_rate, bits) =
        fmt.ok_or_else(|| malformed("missing fmt chunk"))?;
    let (offset, mut data_len, open_ended) =
        data.ok_or_else(|| malformed("missing data chunk"))?;
    if channels == 0 || sample_rate == 0 {
        return Err(fail(400, "invalid audio: zero channels or sample rate"));
    }
    if open_ended && bits >= 8 {
        let frame = usize::from(bits / 8) * usize::from(channels);
        data_len -= data_len % frame;
    }
    Ok(StrictWav {
        format,
        channels,
        bits,
        sample_rate,
        data: &d[offset..offset + data_len],
        canonical_header: offset == 44 && len == 44 + data_len,
    })
}

/// Bytes per frame of the encodings the integer path decodes (PCM16, 8-bit
/// A-law and mu-law); `None` for any other.
fn integer_frame_bytes(w: &StrictWav<'_>) -> Result<Option<usize>, AudioError> {
    let bytes = if w.format == PCM && w.bits == 16 {
        2
    } else if (w.format == ALAW || w.format == MULAW) && w.bits == 8 {
        1
    } else {
        return Ok(None);
    };
    let frame = bytes * usize::from(w.channels);
    if !w.data.len().is_multiple_of(frame) {
        return Err(malformed("partial audio frame"));
    }
    Ok(Some(frame))
}

/// The most source frames at `rate` within `max_samples`, plus one
/// (saturating).
fn max_sample_frames(o: &IngestOptions, rate: u32) -> u64 {
    let rate = u64::from(rate);
    if rate == 0 || o.max_samples as u64 > u64::MAX / rate {
        return u64::MAX;
    }
    o.max_samples as u64 * rate / u64::from(TARGET_RATE) + 1
}

/// Source frames at `rate` past the limits (`frame_cap`).
fn frame_cap(o: &IngestOptions, rate: u32) -> u64 {
    let mut cap = max_sample_frames(o, rate);
    if o.max_duration_seconds > 0.0 {
        let frames = (o.max_duration_seconds * f64::from(rate)).floor() + 1.0;
        if frames < cap as f64 {
            cap = frames as u64;
        }
    }
    cap
}

/// The duration error the recognizer and the ingest return
/// (`duration_limit_error`): `None` within `limit + 1e-6` s or for `limit <= 0`.
pub fn duration_limit_error(seconds: f64, limit: f64) -> Option<String> {
    if limit <= 0.0 || seconds <= limit + 1e-6 {
        return None;
    }
    Some(format!("audio is {seconds:.1} s, the limit is {limit:.0} s"))
}

fn check_duration(seconds: f64, o: &IngestOptions) -> Result<(), AudioError> {
    // NaN compares false, as in the reference.
    if o.max_duration_seconds > 0.0 && seconds > o.max_duration_seconds + 1e-6 {
        return Err(over_limit_msg(format!(
            "audio is {seconds:.1} s, the limit is {:.0} s",
            o.max_duration_seconds
        )));
    }
    Ok(())
}

pub fn supported_input_sample_rate(rate: u32) -> bool {
    (MIN_INPUT_RATE..=MAX_INPUT_RATE).contains(&rate)
}

fn check_rate(rate: u32) -> Result<(), AudioError> {
    if rate != TARGET_RATE && !supported_input_sample_rate(rate) {
        return Err(fail(
            400,
            "invalid audio: sample rate must be between 8000 and 96000 Hz",
        ));
    }
    Ok(())
}

/// Check before expanding any PCM. Compressed streams repeat this with the
/// running count because a declared length can be absent or dishonest.
fn check_frames(frames: u64, rate: u32, o: &IngestOptions) -> Result<(), AudioError> {
    if frames >= frame_cap(o, rate) {
        check_duration(frames as f64 / f64::from(rate), o)?;
        return Err(over_limit());
    }
    Ok(())
}

fn finish(
    samples: Vec<f32>,
    source_rate: u32,
    channels: u16,
    decoder: &'static str,
    o: &IngestOptions,
) -> Result<DecodedAudio, AudioError> {
    let duration_s = samples.len() as f64 / f64::from(TARGET_RATE);
    check_duration(duration_s, o)?;
    if samples.len() > o.max_samples {
        return Err(over_limit());
    }
    if samples.len() < o.min_samples {
        return Err(too_short());
    }
    Ok(DecodedAudio { samples, source_rate, channels, duration_s, decoder })
}

/// ITU-T G.711 mu-law to 16-bit PCM.
pub fn decode_mulaw(value: u8) -> i16 {
    let value = !value;
    let sign = value & 0x80;
    let exponent = i32::from((value >> 4) & 0x07);
    let mantissa = i32::from(value & 0x0f);
    let magnitude = ((mantissa << 3) + 0x84) << exponent;
    let sample = magnitude - 0x84;
    (if sign != 0 { -sample } else { sample }) as i16
}

/// ITU-T G.711 A-law to 16-bit PCM.
pub fn decode_alaw(value: u8) -> i16 {
    let value = value ^ 0x55;
    let mut sample = i32::from(value & 0x0f) << 4;
    let segment = i32::from((value & 0x70) >> 4);
    sample += 8;
    if segment >= 1 {
        sample += 0x100;
    }
    if segment > 1 {
        sample <<= segment - 1;
    }
    (if value & 0x80 != 0 { sample } else { -sample }) as i16
}

/// PCM16, A-law and mu-law RIFF: the integer channel mean truncated toward
/// zero, then 16 kHz (`decode_integer_wav`).
fn decode_integer_wav(
    w: &StrictWav<'_>,
    frame_bytes: usize,
    o: &IngestOptions,
    cancelled: &dyn Fn() -> bool,
) -> Result<DecodedAudio, AudioError> {
    let frames = w.data.len() / frame_bytes;
    check_rate(w.sample_rate)?;
    check_frames(frames as u64, w.sample_rate, o)?;
    let passthrough = w.canonical_header
        && w.format == PCM
        && w.channels == 1
        && w.sample_rate == TARGET_RATE
        && w.bits == 16;
    let channels = usize::from(w.channels);
    let sample_bytes = frame_bytes / channels;
    let mut mono = Resampler::new(w.sample_rate, TARGET_RATE, frames);
    let samples = w.data.chunks_exact(frame_bytes).map(|frame| {
        let mut sum = 0i64;
        for s in frame.chunks_exact(sample_bytes) {
            sum += i64::from(match w.format {
                PCM => rd16(s, false) as i16,
                ALAW => decode_alaw(s[0]),
                _ => decode_mulaw(s[0]),
            });
        }
        let mean = (sum / channels as i64) as i16;
        f32::from(mean) * (1.0 / 32768.0)
    });
    mono.extend_wav(samples, frame_bytes, cancelled)?;
    let how = if w.sample_rate != TARGET_RATE {
        "wav-resampled"
    } else if passthrough {
        "wav-passthrough"
    } else {
        "wav-decoded"
    };
    finish(mono.pcm16(cancelled)?, w.sample_rate, w.channels, how, o)
}

// ---- the WAV family (float path) --------------------------------------------

struct WavFmt {
    tag: u16,
    channels: u16,
    rate: u32,
    block_align: u16,
    bits: u16,
}

struct WavLayout<'a> {
    be: bool,
    rf64: bool,
    fmt: Option<WavFmt>,
    data: Option<&'a [u8]>,
}

/// Only a streamed data chunk may run to EOF. A declared length is binding.
fn parse_wav_layout<'a>(
    d: &'a [u8],
    cancelled: &dyn Fn() -> bool,
) -> Result<WavLayout<'a>, AudioError> {
    let invalid = || malformed("invalid or truncated chunks");
    let n = d.len();
    if n < 12 || &d[8..12] != b"WAVE" {
        return Err(invalid());
    }
    let mut w = WavLayout { be: false, rf64: false, fmt: None, data: None };
    match &d[..4] {
        b"RIFF" => {}
        b"RIFX" => w.be = true,
        b"RF64" | b"BW64" => w.rf64 = true,
        _ => return Err(invalid()),
    }
    let declared = rd32(&d[4..], w.be);
    if declared != u32::MAX && u64::from(declared) + 8 > n as u64 {
        return Err(invalid());
    }
    let mut ds64_data = None;
    let mut pos = 12usize;
    while pos + 8 <= n {
        checkpoint(cancelled)?;
        let id = &d[pos..pos + 4];
        let mut len = u64::from(rd32(&d[pos + 4..], w.be));
        let body = pos + 8;
        if id == b"ds64" && len >= 24 && body + 24 <= n {
            let riff_size = rd64le(&d[body..]);
            if riff_size > (n - 8) as u64 {
                return Err(invalid());
            }
            ds64_data = Some(rd64le(&d[body + 8..]));
        } else if id == b"fmt " && w.fmt.is_none() {
            if len < 16 || body + 16 > n {
                return Err(invalid());
            }
            let f = &d[body..];
            let mut fmt = WavFmt {
                tag: rd16(f, w.be),
                channels: rd16(&f[2..], w.be),
                rate: rd32(&f[4..], w.be),
                block_align: rd16(&f[12..], w.be),
                bits: rd16(&f[14..], w.be),
            };
            if fmt.tag == 0xFFFE {
                if len < 40 || body + 40 > n {
                    return Err(invalid());
                }
                // The first two bytes of the SubFormat GUID.
                fmt.tag = rd16(&f[24..], w.be);
            }
            w.fmt = Some(fmt);
        } else if id == b"data" && w.data.is_none() {
            if len == u64::from(u32::MAX) {
                if w.rf64 {
                    len = ds64_data.ok_or_else(invalid)?;
                } else {
                    let block =
                        usize::from(w.fmt.as_ref().ok_or_else(invalid)?.block_align)
                            .max(1);
                    len = ((n - body) / block * block) as u64;
                }
            }
            w.data = Some(
                d[body..]
                    .get(..usize::try_from(len).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?,
            );
        }
        if len > (n - body) as u64 {
            return Err(invalid());
        }
        pos = (body as u64 + len + (len & 1)) as usize;
    }
    (w.fmt.is_some() && w.data.is_some()).then_some(w).ok_or_else(invalid)
}

/// The f32 channel mean of interleaved frames, summed in f32 and divided in
/// f64 (`mix_down`).
pub fn mix_down(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    for row in interleaved.chunks_exact(channels) {
        let mut sum = row[0];
        for &v in &row[1..] {
            sum += v;
        }
        mono.push((f64::from(sum) / channels as f64) as f32);
    }
}

fn decode_wav_family(
    d: &[u8],
    o: &IngestOptions,
    cancelled: &dyn Fn() -> bool,
) -> Result<DecodedAudio, AudioError> {
    let w = parse_wav_layout(d, cancelled)?;
    let f = w.fmt.ok_or_else(|| malformed("missing fmt chunk"))?;
    let data = w.data.ok_or_else(|| malformed("missing data chunk"))?;
    check_rate(f.rate)?;
    if f.channels == 0 || f.block_align == 0 {
        return Err(malformed("invalid channel count or block alignment"));
    }
    let width = usize::from(f.bits).div_ceil(8);
    let pcm = f.tag == 0x0001 && (1..=4).contains(&width);
    let flt = f.tag == 0x0003 && (f.bits == 32 || f.bits == 64);
    let g711 = (f.tag == 0x0006 || f.tag == 0x0007) && f.bits == 8;
    if !pcm && !flt && !g711 {
        return Err(fail(
            422,
            format!(
                "unsupported audio format: WAV format tag 0x{:04X} (this build decodes PCM, IEEE float, A-law and mu-law WAV)",
                f.tag
            ),
        ));
    }
    let sample_bytes = if flt {
        usize::from(f.bits / 8)
    } else if g711 {
        1
    } else {
        width
    };
    let channels = usize::from(f.channels);
    let block = usize::from(f.block_align);
    if block < sample_bytes * channels || !data.len().is_multiple_of(block) {
        return Err(malformed("invalid or partial audio frame"));
    }
    let frames = data.len() / block;
    if frames == 0 {
        return Err(fail(422, "audio must be non-empty"));
    }
    check_frames(frames as u64, f.rate, o)?;
    let be = w.be;
    let mut mono = Resampler::new(f.rate, TARGET_RATE, frames);
    let samples = data.chunks_exact(block).map(|frame| {
        let mut sum = 0.0f32;
        for c in 0..channels {
            let s = &frame[c * sample_bytes..];
            let v = if pcm {
                match width {
                    1 => (i32::from(s[0]) - 128) as f32 * (1.0 / 128.0),
                    2 => f32::from(rd16(s, be) as i16) * (1.0 / 32768.0),
                    3 => {
                        let u = if be {
                            (u32::from(s[0]) << 24)
                                | (u32::from(s[1]) << 16)
                                | (u32::from(s[2]) << 8)
                        } else {
                            (u32::from(s[0]) << 8)
                                | (u32::from(s[1]) << 16)
                                | (u32::from(s[2]) << 24)
                        };
                        u as i32 as f32 * (1.0 / 2_147_483_648.0)
                    }
                    _ => rd32(s, be) as i32 as f32 * (1.0 / 2_147_483_648.0),
                }
            } else if flt {
                if f.bits == 32 {
                    f32::from_bits(rd32(s, be))
                } else {
                    let u = if be {
                        (u64::from(rd32(s, true)) << 32)
                            | u64::from(rd32(&s[4..], true))
                    } else {
                        rd64le(s)
                    };
                    f64::from_bits(u) as f32
                }
            } else {
                let q = if f.tag == 0x0006 {
                    decode_alaw(s[0])
                } else {
                    decode_mulaw(s[0])
                };
                f32::from(q) * (1.0 / 32768.0)
            };
            sum += v;
        }
        (f64::from(sum) / channels as f64) as f32
    });
    mono.extend_wav(samples, block, cancelled)?;
    finish(mono.pcm16(cancelled)?, f.rate, f.channels, "wav", o)
}

// ---- FLAC and MP3 (Symphonia) ---------------------------------------------

fn corrupt() -> AudioError {
    fail(422, "invalid or truncated audio stream")
}

/// Only STREAMINFO matters to the decoder. Skip pictures and comments
/// without copying them into the demuxer's metadata store. Check the rate
/// before even walking the optional blocks.
fn flac_parts<'a>(
    d: &'a [u8],
    cancelled: &dyn Fn() -> bool,
) -> Result<([u8; 42], &'a [u8]), AudioError> {
    let mut header = [0; 42];
    header.copy_from_slice(d.get(..42).ok_or_else(corrupt)?);
    if rd32(&header[4..], true) & 0x7fff_ffff != 34 {
        return Err(corrupt());
    }
    check_rate(rd32(&header[18..], true) >> 12)?;
    let mut last = header[4] & 0x80 != 0;
    header[4] |= 0x80;
    let mut rest = &d[42..];
    while !last {
        checkpoint(cancelled)?;
        let block = rd32(rest.get(..4).ok_or_else(corrupt)?, true);
        last = block >> 31 != 0;
        rest = rest.get(4 + (block & 0xff_ffff) as usize..).ok_or_else(corrupt)?;
    }
    Ok((header, rest))
}

/// Symphonia needs an owned 'static reader. A bounded pipe lets the producer
/// borrow even a large upload; dropping the reader cancels an early reject.
/// An unseekable source also prevents bitrate estimates from masquerading
/// as declared MP3 frame counts.
fn decode_compressed(
    d: &[u8],
    o: &IngestOptions,
    flac: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<DecodedAudio, AudioError> {
    use std::io::Write;
    let d = d.get(id3_len(d).unwrap_or(0)..).ok_or_else(corrupt)?;
    let (header, audio) = if flac {
        let (header, audio) = flac_parts(d, cancelled)?;
        (Some(header), audio)
    } else {
        (None, d)
    };
    let (reader, mut writer) = std::io::pipe().map_err(|_| corrupt())?;
    std::thread::scope(move |scope| {
        let producer = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                if let Some(h) = header {
                    writer.write_all(&h)?;
                }
                writer.write_all(audio)
            })
            .map_err(|_| corrupt())?;
        let decoded = decode_packets(reader, audio, o, flac, cancelled)?;
        producer.join().map_err(|_| corrupt())?.map_err(|_| corrupt())?;
        Ok(decoded)
    })
}

fn decode_packets(
    source: std::io::PipeReader,
    mut audio: &[u8],
    o: &IngestOptions,
    flac: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<DecodedAudio, AudioError> {
    use symphonia::core::audio::{AudioBufferRef, Signal};
    use symphonia::core::codecs::{Decoder, DecoderOptions};
    use symphonia::core::formats::{FormatOptions, FormatReader};
    use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};

    use symphonia::core::errors::Error;
    use symphonia::core::io::ReadOnlySource;

    let mss = MediaSourceStream::new(
        Box::new(ReadOnlySource::new(source)),
        MediaSourceStreamOptions::default(),
    );
    // Gapless: the encoder delay and padding a LAME/Xing header declares
    // are trimmed, as dr_mp3 does (without it an MP3 decodes 1408 samples
    // longer than the reference's).
    let fopts = FormatOptions { enable_gapless: true, ..FormatOptions::default() };
    let invalid = |_: Error| corrupt();
    let mut reader: Box<dyn FormatReader> = if flac {
        Box::new(
            symphonia::default::formats::FlacReader::try_new(mss, &fopts)
                .map_err(invalid)?,
        )
    } else {
        Box::new(
            symphonia::default::formats::MpaReader::try_new(mss, &fopts)
                .map_err(invalid)?,
        )
    };
    let track = reader.default_track().ok_or_else(corrupt)?.clone();
    let params = &track.codec_params;
    let rate = params.sample_rate.ok_or_else(corrupt)?;
    check_rate(rate)?;
    let ch = params.channels.ok_or_else(corrupt)?.count();
    if ch == 0 {
        return Err(corrupt());
    }
    if let Some(n) = params.n_frames {
        check_frames(n, rate, o)?;
    }
    let dopts = DecoderOptions { verify: flac };
    let mut decoder: Box<dyn Decoder> = if flac {
        Box::new(
            symphonia::default::codecs::FlacDecoder::try_new(params, &dopts)
                .map_err(invalid)?,
        )
    } else {
        Box::new(
            symphonia::default::codecs::MpaDecoder::try_new(params, &dopts)
                .map_err(invalid)?,
        )
    };
    let mut frames = 0u64;
    let mut block = Vec::new();
    let mut mono = Vec::new();
    // Never allocate an hour of output on the strength of a header alone.
    let mut out = Resampler::new(rate, TARGET_RATE, 0);
    let mut first = true;
    loop {
        checkpoint(cancelled)?;
        let packet = match reader.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(_) => return Err(corrupt()),
        };
        // Both readers can silently resync or report EOF in a partial frame.
        // Match every packet against the original bytes. The MP3 reader may
        // consume an initial Xing/Info/VBRI metadata frame before packet 1.
        if first && !flac && !audio.starts_with(packet.buf()) {
            let tag = audio.get(..audio.len().min(40)).ok_or_else(corrupt)?;
            if !tag.windows(4).any(|s| matches!(s, b"Xing" | b"Info" | b"VBRI")) {
                return Err(corrupt());
            }
            let start = audio
                .windows(packet.buf().len())
                .take(2048)
                .position(|w| w == packet.buf())
                .ok_or_else(corrupt)?;
            audio = &audio[start..];
        }
        first = false;
        audio = audio.strip_prefix(packet.buf()).ok_or_else(corrupt)?;
        let decoded = decoder.decode(&packet).map_err(invalid)?;
        let spec = *decoded.spec();
        check_rate(spec.rate)?;
        if spec.rate != rate || spec.channels.count() != ch {
            return Err(corrupt());
        }
        let n = decoded.frames();
        frames += n as u64;
        check_frames(frames, rate, o)?;
        block.clear();
        block.resize(n * ch, 0.0);
        match decoded {
            AudioBufferRef::S32(b) => {
                for c in 0..ch {
                    for (i, &s) in b.chan(c).iter().enumerate() {
                        // Left-justified 32-bit samples times 2^-31: exact up
                        // to 24 bits, as dr_flac's s32 reads.
                        block[i * ch + c] = s as f32 * (1.0 / 2_147_483_648.0);
                    }
                }
            }
            AudioBufferRef::F32(b) => {
                for c in 0..ch {
                    for (i, &s) in b.chan(c).iter().enumerate() {
                        block[i * ch + c] = s;
                    }
                }
            }
            other => {
                let mut conv =
                    symphonia::core::audio::SampleBuffer::<f32>::new(n as u64, spec);
                conv.copy_interleaved_ref(other);
                block.copy_from_slice(&conv.samples()[..n * ch]);
            }
        }
        mono.clear();
        mix_down(&block, ch, &mut mono);
        out.extend(mono.iter().copied());
    }
    let id3v1 = !flac && audio.len() == 128 && audio.starts_with(b"TAG");
    if frames == 0
        || (!audio.is_empty() && !id3v1)
        || params.n_frames.is_some_and(|n| n != frames)
        || decoder.finalize().verify_ok == Some(false)
    {
        return Err(corrupt());
    }
    finish(out.pcm16(cancelled)?, rate, ch as u16, if flac { "flac" } else { "mp3" }, o)
}

// ---- the entry points -------------------------------------------------------

/// Decodes an upload into 16 kHz mono samples (`decode_any`).
pub fn decode_any(data: &[u8], o: &IngestOptions) -> Result<DecodedAudio, AudioError> {
    decode_any_cancellable(data, o, &|| false)
}

fn decode_any_cancellable(
    data: &[u8],
    o: &IngestOptions,
    cancelled: &dyn Fn() -> bool,
) -> Result<DecodedAudio, AudioError> {
    checkpoint(cancelled)?;
    if data.is_empty() {
        return Err(fail(422, "invalid or unsupported audio file"));
    }
    let kind = probe_kind(data);
    if kind == Kind::RiffWave {
        let w = parse_strict_wav(data, cancelled)?;
        if let Some(frame_bytes) = integer_frame_bytes(&w)? {
            return decode_integer_wav(&w, frame_bytes, o, cancelled);
        }
    }
    match kind {
        Kind::RiffWave | Kind::Rifx | Kind::Rf64 => {
            decode_wav_family(data, o, cancelled)
        }
        Kind::Flac | Kind::Mp3 => {
            decode_compressed(data, o, kind == Kind::Flac, cancelled)
        }
        Kind::Other => Err(fail(
            422,
            "unsupported audio format: this build decodes WAV, FLAC and MP3",
        )),
    }
}

/// Headerless interleaved samples decoded exactly as the same samples in a
/// WAV upload (`decode_raw`: Riva LINEAR_PCM / MULAW / ALAW).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawEncoding {
    Pcm16,
    Mulaw,
    Alaw,
}

pub fn decode_raw(
    data: &[u8],
    encoding: RawEncoding,
    sample_rate: u32,
    channels: u16,
    o: &IngestOptions,
) -> Result<DecodedAudio, AudioError> {
    if data.is_empty() {
        return Err(fail(422, "audio must be non-empty"));
    }
    if sample_rate == 0 {
        return Err(fail(400, "invalid audio: zero channels or sample rate"));
    }
    if channels < 1 {
        return Err(fail(
            400,
            "invalid audio: channel count must be between 1 and 65535",
        ));
    }
    let (bits, format) = match encoding {
        RawEncoding::Pcm16 => (16u16, PCM),
        RawEncoding::Mulaw => (8, MULAW),
        RawEncoding::Alaw => (8, ALAW),
    };
    let block_align = usize::from(channels) * usize::from(bits) / 8;
    if !data.len().is_multiple_of(block_align) {
        return Err(fail(
            400,
            "invalid audio: the byte count is not a whole number of sample frames",
        ));
    }
    if data.len() as u64 > 0xFFFF_FFFF - 36 {
        return Err(over_limit());
    }
    let w =
        StrictWav { format, channels, bits, sample_rate, data, canonical_header: true };
    decode_integer_wav(&w, block_align, o, &|| false)
}

/// Quantizes to the PCM16 grid (`pcm16_round_trip`): `x * 2^31` clipped to
/// i32, rounded to nearest even, then its high 16 bits (a floor to multiples
/// of 1/32768). Values on the grid are unchanged.
pub fn pcm16_round_trip(samples: &mut [f32]) {
    for v in samples {
        let scaled = *v * 2_147_483_648.0f32;
        let q: i16 = if f64::from(scaled) >= 2_147_483_647.0 {
            32767
        } else if f64::from(scaled) <= -2_147_483_648.0 {
            -32768
        } else if scaled.is_nan() {
            (i32::MIN >> 16) as i16
        } else {
            (scaled.round_ties_even() as i32 >> 16) as i16
        };
        *v = f32::from(q) * (1.0 / 32768.0);
    }
}

/// Near-digital silence (`policy::near_silent`): no samples, or every |x|
/// below [`SILENCE_PEAK`] and an RMS (accumulated in f64) below
/// [`SILENCE_RMS`]. The recognizer then answers an empty transcript without
/// running the encoder.
pub fn near_silent(samples: &[f32]) -> bool {
    let mut sum = 0.0f64;
    for &x in samples {
        let x = f64::from(x);
        if x.abs() >= SILENCE_PEAK {
            return false;
        }
        sum += x * x;
    }
    samples.is_empty() || (sum / samples.len() as f64).sqrt() < SILENCE_RMS
}

// ---- resampling -------------------------------------------------------------

const HALF_TAPS: usize = 16;
const TAPS: usize = 2 * HALF_TAPS;
const MAX_PHASES: u64 = 2048;

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn sinc(v: f64) -> f64 {
    if v.abs() < 1e-12 {
        return 1.0;
    }
    let a = std::f64::consts::PI * v;
    a.sin() / a
}

/// The windowed-sinc table (`phases x 32`) of one rate pair
/// (`filter_coefficients`): cutoff 0.94 of the output Nyquist when
/// downsampling, Hann-windowed over 16 taps either side, each phase
/// normalized to unit gain.
pub fn filter_coefficients(
    input_rate: u32,
    output_rate: u32,
    phases: usize,
) -> Vec<f32> {
    let mut coef = vec![0f32; phases * TAPS];
    let ratio = f64::from(output_rate) / f64::from(input_rate);
    let cutoff = if ratio < 1.0 { ratio * 0.94 } else { 1.0 };
    for phase in 0..phases {
        let fraction = phase as f64 / phases as f64;
        let mut weights = [0f64; TAPS];
        let mut sum = 0f64;
        for (tap, w) in weights.iter_mut().enumerate() {
            let offset = tap as i64 - HALF_TAPS as i64 + 1;
            let distance = fraction - offset as f64;
            if distance.abs() < HALF_TAPS as f64 {
                let window = 0.5
                    + 0.5 * (std::f64::consts::PI * distance / HALF_TAPS as f64).cos();
                *w = cutoff * sinc(cutoff * distance) * window;
            }
            sum += *w;
        }
        if sum.abs() < 1e-12 {
            continue;
        }
        for (tap, w) in weights.iter().enumerate() {
            coef[phase * TAPS + tap] = (w / sum) as f32;
        }
    }
    coef
}

/// Output samples of `count` inputs: `round_half_up(count * out / in)`.
fn rounded_output_count(count: u64, input_rate: u32, output_rate: u32) -> u64 {
    let (i, o) = (u128::from(input_rate), u128::from(output_rate));
    let c = u128::from(count);
    ((c / i) * o + ((c % i) * o + i / 2) / i) as u64
}

/// Resamples mono audio with NeMo-Speech.cpp's polyphase windowed-sinc filter.
pub fn resample(input: &[f32], input_rate: u32, output_rate: u32) -> Vec<f32> {
    if input_rate == output_rate || input.is_empty() {
        return input.to_vec();
    }
    let mut resampler = Resampler::new(input_rate, output_rate, input.len());
    resampler.extend(input.iter().copied());
    resampler.finish()
}

const BLOCK: usize = 4096;

/// Only the final mono output scales with duration. Keep the next filter's
/// left wing between blocks and defer its right wing until real samples
/// arrive. Only finish may clamp to the last sample.
struct Resampler {
    input_rate: u32,
    output_rate: u32,
    coef: Vec<f32>,
    input: Vec<f32>,
    output: Vec<f32>,
    frames: u64,
    index: u64,
    rem: u64,
}

impl Resampler {
    fn new(input_rate: u32, output_rate: u32, frames: usize) -> Self {
        let phases =
            u64::from(output_rate) / gcd(input_rate.into(), output_rate.into());
        let coef = if input_rate == output_rate {
            Vec::new()
        } else {
            filter_coefficients(
                input_rate,
                output_rate,
                phases.min(MAX_PHASES) as usize,
            )
        };
        let count = rounded_output_count(frames as u64, input_rate, output_rate);
        Self {
            input_rate,
            output_rate,
            coef,
            input: Vec::with_capacity(BLOCK + TAPS),
            output: Vec::with_capacity(count as usize),
            frames: 0,
            index: 0,
            rem: 0,
        }
    }

    fn extend_wav(
        &mut self,
        mut samples: impl ExactSizeIterator<Item = f32>,
        frame_bytes: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), AudioError> {
        // Bound both resampling and downmix work, even for wide frames.
        let batch = BLOCK.min((64 * 1024 / frame_bytes).max(1));
        while samples.len() != 0 {
            checkpoint(cancelled)?;
            self.extend(samples.by_ref().take(batch));
        }
        Ok(())
    }

    fn extend(&mut self, samples: impl Iterator<Item = f32>) {
        if self.input_rate == self.output_rate {
            self.output.extend(samples);
            return;
        }
        for x in samples {
            self.input.push(x);
            self.frames += 1;
            if self.input.len() == BLOCK + TAPS {
                self.emit(false);
            }
        }
    }

    fn emit(&mut self, last: bool) {
        let input = &self.input;
        let n = input.len();
        let phases = self.coef.len() / TAPS;
        let total =
            rounded_output_count(self.frames, self.input_rate, self.output_rate);
        let step_whole = u64::from(self.input_rate / self.output_rate);
        let step_rem = u64::from(self.input_rate % self.output_rate);
        let den = u64::from(self.output_rate);
        while (self.output.len() as u64) < total {
            if !last && self.index + HALF_TAPS as u64 >= n as u64 {
                break;
            }
            // Equivalent to rem/gcd when the phase table is exact.
            let phase = (self.rem * phases as u64 / den) as usize;
            let c = &self.coef[phase * TAPS..(phase + 1) * TAPS];
            let first = self.index as i64 - HALF_TAPS as i64 + 1;
            // Four interleaved partial sums in f64, combined pairwise, as the
            // reference's filtered_sample.
            let mut acc = [0f64; 4];
            if first >= 0 && first as usize + TAPS <= n {
                let x = &input[first as usize..first as usize + TAPS];
                for tap in (0..TAPS).step_by(4) {
                    for lane in 0..4 {
                        acc[lane] +=
                            f64::from(x[tap + lane]) * f64::from(c[tap + lane]);
                    }
                }
            } else {
                for (tap, &ct) in c.iter().enumerate() {
                    let at = (first + tap as i64).clamp(0, n as i64 - 1) as usize;
                    acc[tap % 4] += f64::from(input[at]) * f64::from(ct);
                }
            }
            self.output.push(((acc[0] + acc[1]) + (acc[2] + acc[3])) as f32);

            self.index += step_whole;
            self.rem += step_rem;
            if self.rem >= den {
                self.rem -= den;
                self.index += 1;
            }
        }
        let discard = self.index.saturating_sub(HALF_TAPS as u64 - 1).min(n as u64);
        self.input.drain(..discard as usize);
        self.index -= discard;
    }

    fn finish(mut self) -> Vec<f32> {
        if !self.input.is_empty() {
            self.emit(true);
        }
        self.output
    }

    fn pcm16(self, cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, AudioError> {
        let mut samples = self.finish();
        for block in samples.chunks_mut(BLOCK) {
            checkpoint(cancelled)?;
            pcm16_round_trip(block);
        }
        Ok(samples)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/audio.rs"]
mod tests;
