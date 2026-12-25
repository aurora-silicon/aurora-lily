//! The one URL form an image part may carry: a `data:` URI with base64
//! payload. The server never fetches an image by URL (a request to an
//! arbitrary address from the server is a request-forgery surface, and the
//! agent clients send data URIs anyway), so anything else is refused here
//! with a message that says so.
//!
//! The decoder takes the standard and the URL-safe alphabets (RFC 4648 §4
//! and §5), with or without `=` padding, and skips ASCII whitespace, which
//! some clients insert when they wrap long lines. No crate for it: the
//! dependency list is deliberately short and this is forty lines.

use anyhow::{Result, bail, ensure};

/// A parsed image data URI: the declared media type (`image/jpg` is
/// reported as `image/jpeg`) and the decoded bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageData {
    pub media_type: &'static str,
    pub bytes: Vec<u8>,
}

/// A parsed multimodal `data:` URI (image, audio, or video) with its normalized
/// MIME type and decoded raw bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaData {
    pub media_type: String,
    pub bytes: Vec<u8>,
}

fn refuse_external_scheme(url: &str, kind: &str, accepted: &str) -> Result<()> {
    let trimmed = url.trim();
    let scheme = trimmed.split(':').next().unwrap_or("").to_ascii_lowercase();
    if scheme == "http" || scheme == "https" || scheme == "file" {
        bail!(
            "{kind} URLs are not fetched ({scheme}: refused); the server accepts data URIs only ({accepted})"
        );
    }
    Ok(())
}

fn parse_typed_data_uri(
    url: &str,
    kind: &str,
    accepted: &str,
    normalize_mime: fn(&str) -> Option<&'static str>,
) -> Result<MediaData> {
    let Some(rest) = url.strip_prefix("data:") else {
        refuse_external_scheme(url, kind, accepted)?;
        bail!(
            "the {kind} URL is not a data URI; the server accepts data URIs only ({accepted})"
        );
    };
    let Some((header, payload)) = rest.split_once(',') else {
        bail!("the {kind} data URI has no ',' separating its header from the payload");
    };
    let mut params = header.split(';');
    let media = params.next().unwrap_or("").trim().to_ascii_lowercase();
    if media.is_empty() {
        bail!("the {kind} data URI names no media type; {accepted}");
    }
    let Some(media_type) = normalize_mime(&media) else {
        bail!("{kind} data URIs of type {media:?} are not accepted; {accepted}");
    };
    let base64 = params.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    ensure!(base64, "the {kind} data URI is not base64-encoded (`;base64` is missing)");
    let bytes = decode_base64(payload)?;
    ensure!(!bytes.is_empty(), "the {kind} data URI carries no data");
    Ok(MediaData { media_type: media_type.to_owned(), bytes })
}

/// Parses image `data:` URIs for `/v1/embeddings`: `image/png`, `image/jpeg`
/// (`image/jpg` normalized), `image/webp`, `image/gif`, `image/bmp`, `image/tiff`.
/// Refuses `http:`, `https:`, `file:`, and non-base64 payloads.
pub fn parse_embedding_image_data_uri(url: &str) -> Result<MediaData> {
    parse_typed_data_uri(
        url,
        "image",
        "data:image/<png|jpeg|webp|gif|bmp|tiff>;base64,...",
        |m| match m {
            "image/png" => Some("image/png"),
            "image/jpeg" | "image/jpg" => Some("image/jpeg"),
            "image/webp" => Some("image/webp"),
            "image/gif" => Some("image/gif"),
            "image/bmp" => Some("image/bmp"),
            "image/tiff" => Some("image/tiff"),
            _ => None,
        },
    )
}

/// Parses audio `data:` URIs (`wav`, `mp3`/`mpeg`, `flac`, `ogg`, `mp4`, `m4a`,
/// `aac`, `webm`, `opus`). Refuses `http:`, `https:`, `file:`.
pub fn parse_audio_data_uri(url: &str) -> Result<MediaData> {
    parse_typed_data_uri(
        url,
        "audio",
        "data:audio/<wav|mpeg|flac|ogg|mp4|m4a|aac|webm|opus>;base64,...",
        |m| match m {
            "audio/wav" | "audio/x-wav" | "audio/wave" => Some("audio/wav"),
            "audio/mpeg" | "audio/mp3" => Some("audio/mpeg"),
            "audio/flac" => Some("audio/flac"),
            "audio/ogg" => Some("audio/ogg"),
            "audio/mp4" => Some("audio/mp4"),
            "audio/m4a" => Some("audio/m4a"),
            "audio/aac" => Some("audio/aac"),
            "audio/webm" => Some("audio/webm"),
            "audio/opus" => Some("audio/opus"),
            _ => None,
        },
    )
}

/// Decodes OpenAI `input_audio: { data, format }`: accepts either a
/// `data:audio/...;base64,...` URI or raw base64 bytes paired with an optional
/// supported format (`wav`, `mp3`, `flac`, `ogg`, `m4a`, `mp4`, `aac`, `webm`,
/// `opus`). Strictly refuses URLs (`http://`, `https://`, `file://`).
pub fn decode_audio_input(data: &str, format: Option<&str>) -> Result<Vec<u8>> {
    let trimmed = data.trim();
    if trimmed.starts_with("data:") {
        return Ok(parse_audio_data_uri(trimmed)?.bytes);
    }
    refuse_external_scheme(
        trimmed,
        "audio",
        "raw base64 or data:audio/...;base64,...",
    )?;
    if trimmed.contains("://") {
        bail!(
            "audio URLs are not fetched; the server accepts base64 or data URIs only"
        );
    }
    if let Some(fmt) = format {
        let lower = fmt.trim().to_ascii_lowercase();
        ensure!(
            matches!(
                lower.as_str(),
                "wav"
                    | "mp3"
                    | "flac"
                    | "ogg"
                    | "m4a"
                    | "mp4"
                    | "aac"
                    | "webm"
                    | "opus"
            ),
            "unsupported audio format {fmt:?} (expected wav, mp3, flac, ogg, m4a, mp4, aac, webm, or opus)"
        );
    }
    let bytes = decode_base64(trimmed)?;
    ensure!(!bytes.is_empty(), "the audio payload carries no data");
    Ok(bytes)
}

/// Parses video `data:` URIs (`mp4`, `webm`, `quicktime`, `x-matroska`,
/// `x-msvideo`, `mpeg`, `ogg`). Refuses `http:`, `https:`, `file:`.
pub fn parse_video_data_uri(url: &str) -> Result<MediaData> {
    parse_typed_data_uri(
        url,
        "video",
        "data:video/<mp4|webm|quicktime|x-matroska|x-msvideo|mpeg|ogg>;base64,...",
        |m| match m {
            "video/mp4" => Some("video/mp4"),
            "video/webm" => Some("video/webm"),
            "video/quicktime" => Some("video/quicktime"),
            "video/x-matroska" => Some("video/x-matroska"),
            "video/x-msvideo" => Some("video/x-msvideo"),
            "video/mpeg" => Some("video/mpeg"),
            "video/ogg" => Some("video/ogg"),
            _ => None,
        },
    )
}

/// Parses `data:image/png;base64,...` or `data:image/jpeg;base64,...`.
/// Every other URL is refused: `http(s)`, `file`, other schemes, a
/// non-image or non-base64 data URI.
pub fn parse_image_data_uri(url: &str) -> Result<ImageData> {
    let Some(rest) = url.strip_prefix("data:") else {
        let scheme = url.split(':').next().unwrap_or("").to_ascii_lowercase();
        if scheme == "http" || scheme == "https" || scheme == "file" {
            bail!(
                "image URLs are not fetched ({scheme}: refused); the server accepts data URIs only \
                 (data:image/png;base64,... or data:image/jpeg;base64,...)"
            );
        }
        bail!(
            "the image URL is not a data URI; the server accepts data URIs only \
             (data:image/png;base64,... or data:image/jpeg;base64,...)"
        );
    };
    let Some((header, payload)) = rest.split_once(',') else {
        bail!("the image data URI has no ',' separating its header from the payload");
    };
    let mut params = header.split(';');
    let media = params.next().unwrap_or("").trim().to_ascii_lowercase();
    let media_type = match media.as_str() {
        "image/png" => "image/png",
        "image/jpeg" | "image/jpg" => "image/jpeg",
        "" => bail!(
            "the image data URI names no media type; the server accepts image/png and image/jpeg"
        ),
        other => bail!(
            "image data URIs of type {other:?} are not accepted; the server decodes image/png and image/jpeg"
        ),
    };
    let base64 = params.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    ensure!(base64, "the image data URI is not base64-encoded (`;base64` is missing)");
    let bytes = decode_base64(payload)?;
    ensure!(!bytes.is_empty(), "the image data URI carries no data");
    Ok(ImageData { media_type, bytes })
}

pub use lily::base64::{decode_base64, encode_base64};

#[cfg(test)]
#[path = "../tests/unit/serve/data_uri.rs"]
mod tests;
