//! Multipart and chat deliberately expose different transcripts, speaker
//! numbering, timestamps and subtitle layouts. Only chat emits token deltas.

use super::{
    ApiResult, Error, Event, Reply, SpeechOptions, SpeechResult, SyncSender, policy,
};
use anyhow::Result;
use lily::nemotron_transcribe::{align, subtitles};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Json,
    Verbose,
    Text,
    Srt,
    Vtt,
}

pub(super) enum Output {
    Audio(Format),
    Diarize,
    Chat(Chat),
}

impl Output {
    pub(super) fn delta(
        &mut self,
        part: &str,
        events: &SyncSender<Event>,
    ) -> Result<()> {
        if let Self::Chat(chat) = self
            && chat.stream
            && !part.is_empty()
        {
            let send = |chunk| {
                events
                    .try_send(Event::Delta(chunk))
                    .map_err(|_| anyhow::anyhow!("speech stream stalled"))
            };
            if chat.sent.is_empty() {
                send(chat.role())?;
            }
            send(chat.content(part))?;
            chat.sent.push_str(part);
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        opts: &SpeechOptions,
        result: SpeechResult,
    ) -> ApiResult<Reply> {
        match self {
            Self::Diarize => Ok(Reply::json(json!({"segments":segments(&result,1)}))),
            Self::Audio(format) => Ok(audio_reply(format, opts, result)),
            Self::Chat(chat) => chat.finish(opts, result),
        }
    }
}

fn segments(result: &SpeechResult, offset: usize) -> Vec<Value> {
    result
        .segments
        .iter()
        .map(|s| {
            json!({
                "start":align::round_decimals(s.start,3),
                "end":align::round_decimals(s.end,3),"speaker":s.speaker+offset
            })
        })
        .collect()
}

fn audio_reply(format: Format, opts: &SpeechOptions, result: SpeechResult) -> Reply {
    let aligned = subtitles::aligned_transcript(
        &result.words,
        opts.diarize,
        &subtitles::sanitize_punctuation_spacing,
    );
    // Keep the entire decoded transcript if only some speakers aligned.
    let complete = !aligned.words.is_empty() && result.unaligned_words == 0;
    let text = if complete {
        aligned.transcript
    } else {
        let decoded = if opts.diarize {
            policy::strip_speaker_tags(&result.text)
        } else {
            result.text
        };
        subtitles::sanitize_punctuation_spacing(&decoded)
    };
    let plain = "text/plain; charset=utf-8";
    match format {
        Format::Json => Reply::json(json!({"text":text})),
        Format::Text => Reply::Body(plain, format!("{text}\n")),
        Format::Srt | Format::Vtt => {
            // make_cues only uses the transcript when no timed words are supplied.
            let words = if complete {
                subtitles::subtitle_words(&aligned.words)
            } else {
                Vec::new()
            };
            let cues = subtitles::make_cues(
                &words,
                &text,
                ((result.duration_s * 1000.) as i32).max(1),
            );
            let vtt = format == Format::Vtt;
            Reply::Body(
                if vtt { "text/vtt; charset=utf-8" } else { plain },
                subtitles::render_cues(&cues, vtt),
            )
        }
        Format::Verbose => {
            let prompt = &opts.prompt;
            let mut body = json!({"text":text,"task":prompt.task.as_str(),"duration":result.duration_s});
            if prompt.task == policy::Task::Translate {
                body["language"] =
                    json!(prompt.target_language.as_deref().unwrap_or("en"));
            } else {
                body["language"] =
                    json!(prompt.language.as_deref().unwrap_or_default());
                let mut words = Vec::with_capacity(aligned.words.len());
                for w in aligned.words {
                    let mut word = json!({
                        "word": w.word,
                        "start": w.start_ms as f64 / 1000.,
                        "end": w.end_ms as f64 / 1000.,
                        "confidence": 0.0
                    });
                    if w.speaker_tag > 0 {
                        word["speaker"] = json!(w.speaker_tag);
                    }
                    words.push(word);
                }
                body["words"] = Value::Array(words);
                body["unaligned_words"] = json!(result.unaligned_words);
            }
            Reply::json(body)
        }
    }
}

pub(super) struct Chat {
    base: Value,
    stream: bool,
    include_usage: bool,
    subtitle: Option<String>,
    grid: Option<(String, usize)>,
    sent: String,
}

impl Chat {
    pub(super) fn new(
        model: String,
        stream: bool,
        include_usage: bool,
        subtitle: Option<String>,
        grid: Option<(String, usize)>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = format!(
            "chatcmpl-asr_{}_{}_{}",
            std::process::id(),
            crate::now_ms(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let object = if stream { "chat.completion.chunk" } else { "chat.completion" };
        Self {
            base: json!({"id":id,"object":object,"created":crate::now(),"model":model}),
            stream,
            include_usage,
            subtitle,
            grid,
            sent: String::new(),
        }
    }

    fn chunk(&self, delta: Value, reason: Option<&str>) -> Value {
        let mut chunk = self.base.clone();
        chunk["choices"] =
            json!([{"index":0,"delta":delta,"logprobs":null,"finish_reason":reason}]);
        chunk
    }

    fn role(&self) -> String {
        self.chunk(json!({"role":"assistant","content":""}), None).to_string()
    }

    fn content(&self, part: &str) -> String {
        self.chunk(json!({"content":part}), None).to_string()
    }

    fn finish(
        mut self,
        opts: &SpeechOptions,
        result: SpeechResult,
    ) -> ApiResult<Reply> {
        let payload =
            transcription(opts, &result, self.subtitle.as_deref(), self.grid.take())?;
        let usage = usage(result.usage);
        if !self.stream {
            let mut body = self.base;
            body["choices"] = json!([{"index":0,"message":{"role":"assistant","content":result.text,"refusal":null},
                "finish_reason":result.finish_reason,"logprobs":null}]);
            if let Some(usage) = usage {
                body["usage"] = usage;
            }
            body["transcription"] = payload;
            return Ok(Reply::json(body));
        }
        let mut chunks = Vec::new();
        if self.sent.is_empty() {
            chunks.push(self.role());
        }
        if let Some(tail) =
            result.text.strip_prefix(&self.sent).filter(|s| !s.is_empty())
        {
            chunks.push(self.content(tail));
        }
        let mut stop = self.chunk(json!({}), Some(&result.finish_reason));
        stop["transcription"] = payload;
        chunks.push(stop.to_string());
        if self.include_usage {
            let mut chunk = self.base;
            chunk["choices"] = json!([]);
            chunk["usage"] = usage.unwrap_or_else(
                || json!({"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}),
            );
            chunks.push(chunk.to_string());
        }
        Ok(Reply::Stream(chunks))
    }
}

fn usage(u: policy::Usage) -> Option<Value> {
    if u.prompt_tokens == 0 && u.completion_tokens == 0 {
        return None;
    }
    let mut usage = json!({"prompt_tokens":u.prompt_tokens,"completion_tokens":u.completion_tokens,
        "total_tokens":u.prompt_tokens+u.completion_tokens});
    if let Some(count) = u.audio_tokens.filter(|&n| n > 0) {
        usage["prompt_tokens_details"] = json!({"audio_tokens":count});
    }
    Some(usage)
}

fn transcription(
    opts: &SpeechOptions,
    result: &SpeechResult,
    subtitle: Option<&str>,
    grid: Option<(String, usize)>,
) -> ApiResult<Value> {
    let mut payload = json!({"schema_version":"1","task":"transcribe","transcript_origin":"llm",
        "language":opts.prompt.language.as_deref().unwrap_or("und"),
        "duration":result.duration_s,"text":result.text,"segments":[]});
    if !opts.timestamps {
        return Ok(payload);
    }
    let aligned = !result.words.is_empty();
    let partial = aligned && result.unaligned_words > 0;
    let reason = if partial {
        Some("partial_alignment")
    } else if aligned {
        None
    } else if result.text.is_empty() {
        Some("empty_transcript")
    } else {
        Some("ctc_alignment_failed")
    };
    if subtitle.is_some()
        && let Some(reason) = reason
    {
        return Err(Error {
            status: 422,
            code: Some("timestamp_unavailable"),
            ..Error::field(
                "subtitle_format",
                format!(
                    "word timestamps are unavailable ({reason}), so no subtitles can be rendered"
                ),
            )
        });
    }
    let mut grouped: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut words = Vec::with_capacity(result.words.len());
    for w in &result.words {
        let mut row = json!({
            "word": w.word, "word_index": w.word_index,
            "start": w.start, "end": w.end
        });
        let label = align::speaker_label(w.speaker);
        if w.speaker >= 0 {
            row["speaker"] = json!(label);
        }
        if let Some(slot) = w.speaker_slot {
            row["speaker_slot"] = json!(slot);
        }
        if w.speaker_confidence >= 0. {
            row["speaker_confidence"] = json!(w.speaker_confidence);
        }
        grouped.entry(label).or_default().push(row.clone());
        words.push(row);
    }
    payload["words"] = Value::Array(words);
    let cues = if partial {
        Vec::new()
    } else {
        subtitles::word_cues(&subtitles::timed_words(&result.words))
            .map_err(|_| Error::backend())?
    };
    payload["subtitle_cues"] = Value::Array(
        cues.iter()
            .map(|c| {
                json!({
                    "first_word": c.first_word, "last_word": c.last_word,
                    "start": c.start, "end": c.end, "text": c.text
                })
            })
            .collect(),
    );
    payload["word_timestamp_alignment"] = json!({
        "status":if partial {"partial"} else if aligned {"aligned"} else {"unavailable"},
        "model":null,"unaligned_words":result.unaligned_words,
        "canonical_word_version":"nemo-ctc-sot-v1","failure_reason":reason
    });
    if aligned {
        if let Some((name, frames)) = grid {
            let alignment = &mut payload["word_timestamp_alignment"];
            alignment["model"] = json!(name);
            alignment["frame_stride_seconds"] =
                json!(result.duration_s / frames as f64);
        }
        payload["diarization_timestamps"] = json!(segments(result, 0));
        payload["diarization_frame_seconds"] = json!(align::LABEL_SECONDS);
        payload["speaker_word_timestamps"] = json!(grouped);
    }
    if let Some(format) = subtitle {
        let text =
            subtitles::render_word_cues(&cues, format).map_err(|_| Error::backend())?;
        payload["subtitles"] = json!({"format":format,"text":text});
    }
    Ok(payload)
}
