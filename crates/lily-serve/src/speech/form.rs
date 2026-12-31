//! Multipart uploads stay binary: only small headers and text fields are
//! UTF-8. Never interpret a filename as a path or fetch external media.

use super::response::{Format, Output};
use super::{
    ApiResult, Error, Input, Model, Route, SpeechOptions, TEXT_LIMIT, audio, decode,
    policy,
};

const HEADER_LIMIT: usize = 8192;
const PART_LIMIT: usize = 64;

/// Look up a MIME parameter, skipping quoted strings (including escaped
/// quotes and semicolons in filenames) rather than splitting them as fields.
fn parameter<'a>(header: &'a str, expected: &str, key: &str) -> ApiResult<&'a str> {
    let bad = || Error::bad(format!("invalid {expected} {key} parameter"));
    let (kind, mut rest) = header.split_once(';').ok_or_else(bad)?;
    if !kind.trim().eq_ignore_ascii_case(expected) {
        return Err(bad());
    }
    let mut found = None;
    while !rest.trim().is_empty() {
        let (name, value) = rest.split_once('=').ok_or_else(bad)?;
        let value = value.trim_start();
        let item;
        if let Some(quoted) = value.strip_prefix('"') {
            let mut escaped = false;
            let end = quoted
                .bytes()
                .position(|b| {
                    if escaped {
                        escaped = false;
                        false
                    } else if b == b'\\' {
                        escaped = true;
                        false
                    } else {
                        b == b'"'
                    }
                })
                .ok_or_else(bad)?;
            item = &quoted[..end];
            rest = quoted[end + 1..].trim_start();
            if !rest.is_empty() {
                rest = rest.strip_prefix(';').ok_or_else(bad)?;
            }
        } else {
            let (field, tail) = value.split_once(';').unwrap_or((value, ""));
            item = field.trim();
            rest = tail;
        }
        if name.trim().eq_ignore_ascii_case(key) && found.replace(item).is_some() {
            return Err(bad());
        }
    }
    found.filter(|s| !s.is_empty()).ok_or_else(bad)
}

pub(super) fn boundary(media: &str) -> ApiResult<String> {
    if !media
        .split(';')
        .next()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("multipart/form-data"))
    {
        return Err(Error::new(415, "Content-Type must be multipart/form-data"));
    }
    let b = parameter(media, "multipart/form-data", "boundary")?;
    if b.len() > 70
        || b.ends_with(' ')
        || !b
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"'()+_,-./:=? ".contains(&c))
    {
        return Err(Error::bad("invalid multipart boundary"));
    }
    Ok(b.to_owned())
}

struct Form<'a> {
    file: &'a [u8],
    fields: Vec<(&'a str, &'a str)>,
}

fn parts<'a>(body: &'a [u8], boundary: &str) -> ApiResult<Form<'a>> {
    let bad = || Error::bad("malformed multipart upload");
    let delimiter = format!("\r\n--{boundary}");
    let marker = delimiter.as_bytes();
    let mut rest = body.strip_prefix(&marker[2..]).ok_or_else(bad)?;
    let mut file = None;
    let mut fields = Vec::new();
    let mut text_bytes = 0;
    for _ in 0..PART_LIMIT {
        if rest.starts_with(b"--") {
            if rest.len() != 2 && !rest[2..].starts_with(b"\r\n") {
                return Err(bad());
            }
            let file =
                file.ok_or_else(|| Error::bad("multipart field 'file' is required"))?;
            return Ok(Form { file, fields });
        }
        rest = rest.strip_prefix(b"\r\n").ok_or_else(bad)?;
        let headers = rest[..rest.len().min(HEADER_LIMIT)]
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(bad)?;
        let head = std::str::from_utf8(&rest[..headers]).map_err(|_| bad())?;
        let mut name = None;
        for line in head.split("\r\n") {
            let (key, value) = line.split_once(':').ok_or_else(bad)?;
            if key.eq_ignore_ascii_case("Content-Disposition") {
                if name.is_some() {
                    return Err(bad());
                }
                name = Some(parameter(value, "form-data", "name")?);
            }
        }
        let name = name.ok_or_else(bad)?;
        rest = &rest[headers + 4..];
        // A prefix of the boundary embedded in PCM is still audio.
        let end = rest
            .iter()
            .enumerate()
            .find_map(|(i, &byte)| {
                if byte != b'\r' {
                    return None;
                }
                let tail = rest[i..].strip_prefix(marker)?;
                (tail.starts_with(b"\r\n")
                    || tail == b"--"
                    || tail.starts_with(b"--\r\n"))
                .then_some(i)
            })
            .ok_or_else(bad)?;
        let value = &rest[..end];
        rest = &rest[end + marker.len()..];
        if name == "file" {
            if file.replace(value).is_some() {
                return Err(Error::bad("duplicate multipart file"));
            }
        } else {
            text_bytes += value.len();
            if text_bytes > TEXT_LIMIT {
                return Err(Error::new(413, "multipart fields too large"));
            }
            let value = std::str::from_utf8(value)
                .map_err(|_| Error::bad("invalid UTF-8 form field"))?;
            if !matches!(name, "timestamp_granularities" | "timestamp_granularities[]")
                && fields.iter().any(|&(key, prior)| key == name && prior != value)
            {
                return Err(Error::bad("conflicting multipart field values"));
            }
            fields.push((name, value));
        }
    }
    Err(Error::bad("too many multipart fields"))
}

impl<'a> Form<'a> {
    fn get(&self, key: &str) -> Option<&'a str> {
        self.fields.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    fn boolean(&self, key: &str) -> ApiResult<bool> {
        match self.get(key).unwrap_or("false").to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(Error::bad(format!("{key} must be a boolean"))),
        }
    }

    fn format(&self, translate: bool) -> ApiResult<Format> {
        match self.get("response_format").unwrap_or("json") {
            "json" => Ok(Format::Json),
            "verbose_json" => Ok(Format::Verbose),
            "text" => Ok(Format::Text),
            "srt" if !translate => Ok(Format::Srt),
            "vtt" if !translate => Ok(Format::Vtt),
            _ if translate => {
                Err(Error::bad("response_format must be json, verbose_json, or text"))
            }
            _ => Err(Error::bad(
                "response_format must be json, verbose_json, text, srt, or vtt",
            )),
        }
    }

    fn transcription(
        &self,
        format: Format,
        options: &mut SpeechOptions,
    ) -> ApiResult<()> {
        for &(name, value) in &self.fields {
            if matches!(name, "timestamp_granularities" | "timestamp_granularities[]") {
                if !matches!(value, "word" | "segment") {
                    return Err(Error::bad(
                        "timestamp_granularities must be word or segment",
                    ));
                }
                if format != Format::Verbose {
                    return Err(Error::bad(
                        "timestamp_granularities requires response_format=verbose_json",
                    ));
                }
            }
        }
        options.timestamps =
            matches!(format, Format::Verbose | Format::Srt | Format::Vtt);
        options.diarize = self.boolean("diarization")?;
        if options.diarize {
            if let Some(count) = self.get("max_speaker_count").filter(|s| !s.is_empty())
                && !count.parse::<i32>().is_ok_and(|n| n > 0)
            {
                return Err(Error::bad("max_speaker_count must be a positive integer"));
            }
            if format != Format::Verbose {
                return Err(Error::bad(
                    "diarization requires response_format=verbose_json",
                ));
            }
        }
        Ok(())
    }
}

pub(super) fn parse(
    body: &[u8],
    boundary: &str,
    route: Route,
    model: &Model,
    cancelled: &dyn Fn() -> bool,
) -> ApiResult<Input> {
    let form = parts(body, boundary)?;
    model.check(form.get("model").unwrap_or_default(), route)?;
    if audio::probe_kind(form.file) != audio::Kind::RiffWave {
        return Err(Error::new(422, "invalid or unsupported WAV file"));
    }
    let mut options = SpeechOptions::default();
    let output = if route == Route::Diarize {
        if !matches!(form.get("mode").unwrap_or("streaming"), "offline" | "streaming") {
            return Err(Error::bad("mode must be streaming or offline"));
        }
        options.diarize = true;
        options.timestamps = true;
        Output::Diarize
    } else {
        let translate = route == Route::Translate;
        let format = form.format(translate)?;
        for name in ["automatic_punctuation", "verbatim", "profanity_filter"] {
            form.boolean(name)?;
        }
        let mut boost = form.get("prompt").is_some_and(|s| !s.is_empty());
        if let Some(contexts) = form.get("speech_contexts").filter(|s| !s.is_empty()) {
            let contexts: serde_json::Value = serde_json::from_str(contexts)
                .map_err(|_| Error::bad("speech_contexts must be valid JSON"))?;
            boost |= !contexts
                .as_array()
                .ok_or_else(|| Error::bad("speech_contexts must be a JSON array"))?
                .is_empty();
        }
        if boost {
            return Err(Error::bad(
                "SALM does not yet support speech_contexts / phrase boosting",
            ));
        }
        options.prompt.language = form
            .get("language")
            .filter(|s| !matches!(*s, "" | "auto"))
            .map(str::to_owned);
        if translate {
            options.prompt.task = policy::Task::Translate;
            options.prompt.target_language = form
                .get("target_language")
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            policy::plan_prompt(&policy::PromptConfig::default(), &options.prompt)?;
        } else {
            form.transcription(format, &mut options)?;
        }
        Output::Audio(format)
    };
    Ok(Input { samples: decode(form.file, cancelled)?, options, output })
}
