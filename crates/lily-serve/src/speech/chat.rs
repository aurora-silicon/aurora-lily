//! The speech chat contract is intentionally narrower than text generation.
//! Deserialize into typed envelopes so duplicate keys are caught and tiny
//! JSON elements cannot expand into unbounded trees of serde_json::Value.

use super::response::{Chat, Output};
use super::{
    ApiResult, Error, Input, Model, Route, SpeechOptions, TEXT_LIMIT, decode, policy,
};
use serde::{
    Deserialize, Deserializer,
    de::{self, IgnoredAny, SeqAccess, Visitor},
};

// Derived struct visitors also accept positional arrays. Require a map
// before forwarding to them, without buffering or losing duplicate keys.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Map<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Map<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }
        d.deserialize_map(Map::<T>(std::marker::PhantomData))
    }
}

struct List<T, const MAX: usize>(Vec<T>);

impl<'de, T: Deserialize<'de>, const MAX: usize> Deserialize<'de> for List<T, MAX> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Bounded<T, const N: usize>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Bounded<T, N> {
            type Value = List<T, N>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "at most {N} items")
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(item) = seq.next_element()? {
                    if values.len() == N {
                        return Err(de::Error::invalid_length(N + 1, &self));
                    }
                    values.push(item);
                }
                Ok(List(values))
            }
        }
        d.deserialize_seq(Bounded::<T, MAX>(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: Option<String>,
    messages: Option<List<Object<Message>, 2>>,
    stream: Option<bool>,
    stream_options: Option<Object<StreamOptions>>,
    temperature: Option<f64>,
    seed: Option<i64>,
    #[serde(rename = "user")]
    _user: Option<IgnoredAny>,
    #[serde(rename = "metadata")]
    _metadata: Option<IgnoredAny>,
    modalities: Option<List<String, 2>>,
    n: Option<f64>,
    tools: Option<IgnoredAny>,
    tool_choice: Option<String>,
    response_format: Option<Object<TextFormat>>,
    max_tokens: Option<IgnoredAny>,
    max_completion_tokens: Option<IgnoredAny>,
    audio: Option<IgnoredAny>,
    language: Option<String>,
    timestamp_granularities: Option<List<String, 64>>,
    word_timestamps: Option<bool>,
    subtitle_format: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextFormat {
    r#type: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    #[serde(rename = "name")]
    _name: Option<IgnoredAny>,
    content: List<Object<Part>, 3>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    r#type: String,
    text: Option<String>,
    input_audio: Option<Object<Audio>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Audio {
    data: String,
    format: String,
}

impl Audio {
    fn bytes(self) -> ApiResult<Vec<u8>> {
        if self.data.is_empty() {
            return Err(Error::bad("input_audio.data must not be empty"));
        }
        if !(1..=16).contains(&self.format.len())
            || !self
                .format
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        {
            return Err(Error::bad(
                "input_audio.format must be a lowercase container name such as wav",
            ));
        }
        let invalid = || Error::bad("input_audio.data is not valid base64");
        // Lily's general decoder also allows whitespace, URL-safe digits,
        // missing padding and nonzero trailing bits. Enforce canonical RFC
        // 4648 without re-encoding a potentially 256 MiB string.
        if !self.data.len().is_multiple_of(4)
            || self
                .data
                .bytes()
                .any(|b| b.is_ascii_whitespace() || matches!(b, b'-' | b'_'))
        {
            return Err(invalid());
        }
        let bytes = lily::base64::decode_base64(&self.data).map_err(|_| invalid())?;
        let rem = bytes.len() % 3;
        if rem != 0
            && !self
                .data
                .ends_with(&lily::base64::encode_base64(&bytes[bytes.len() - rem..]))
        {
            return Err(invalid());
        }
        Ok(bytes)
    }
}

fn message(
    messages: Option<List<Object<Message>, 2>>,
) -> ApiResult<(Audio, Option<String>)> {
    let bad = |why| Error::field("messages", why);
    let mut list = messages.ok_or_else(|| bad("messages is required"))?.0;
    let shape = || {
        bad(
            "messages must be a list with exactly one user message whose content is a list of input_audio and text parts",
        )
    };
    if list.len() != 1 {
        return Err(shape());
    }
    let Object(msg) = list.pop().ok_or_else(shape)?;
    if msg.role != "user" {
        return Err(bad("the message role must be user"));
    }
    let mut audio = None;
    let mut text = None;
    let one = || bad("the message must carry exactly one input_audio part");
    for Object(part) in msg.content.0 {
        match part.r#type.as_str() {
            "input_audio" if part.text.is_none() => {
                let Object(data) =
                    part.input_audio.ok_or_else(|| bad("invalid input_audio part"))?;
                if audio.replace(data).is_some() {
                    return Err(one());
                }
            }
            "text" if part.input_audio.is_none() => {
                let value = part.text.ok_or_else(|| bad("invalid text part"))?;
                if value.len() > TEXT_LIMIT {
                    return Err(bad(
                        "the text part exceeds the configured limit of 262144 bytes",
                    ));
                }
                if text.replace(value).is_some() {
                    return Err(bad("the message must carry at most one text part"));
                }
            }
            _ => {
                return Err(bad(
                    "unsupported content part (supported: input_audio, text)",
                ));
            }
        }
    }
    Ok((audio.ok_or_else(one)?, text))
}

impl Request {
    fn validate(&self) -> ApiResult<bool> {
        if self.stream_options.is_some() && self.stream != Some(true) {
            return Err(Error::field(
                "stream_options",
                "stream_options requires stream",
            ));
        }
        if self.n.unwrap_or(1.0) != 1.0 {
            return Err(Error::field("n", "n must be 1: one transcript per upload"));
        }
        if self.tools.is_some() {
            return Err(Error::field("tools", "tools are not supported"));
        }
        if self.tool_choice.as_deref().is_some_and(|s| s != "none") {
            return Err(Error::field("tool_choice", "tools are not supported"));
        }
        if self.response_format.as_ref().is_some_and(|Object(f)| f.r#type != "text") {
            return Err(Error::field(
                "response_format",
                "response_format must be {\"type\": \"text\"}: the transcript is plain text and the structured payload rides under transcription",
            ));
        }
        for (field, option) in [
            ("max_tokens", &self.max_tokens),
            ("max_completion_tokens", &self.max_completion_tokens),
        ] {
            if option.is_some() {
                return Err(Error::field(
                    field,
                    format!(
                        "{field} is not supported: the decoder budget follows the audio duration"
                    ),
                ));
            }
        }
        if self.audio.is_some() {
            return Err(Error::field("audio", "audio output is not supported"));
        }
        if self.modalities.as_ref().is_some_and(|m| m.0 != ["text"]) {
            return Err(Error::field("modalities", "modalities must be [\"text\"]"));
        }
        if self.model.as_ref().is_none_or(String::is_empty) {
            return Err(Error::field("model", "model is required"));
        }
        if self.seed.is_some_and(|n| n < 0) {
            return Err(Error::field("seed", "seed must be a non-negative integer"));
        }
        if self.temperature.is_some_and(|t| !(0.0..=1.0).contains(&t)) {
            return Err(Error::field(
                "temperature",
                "temperature must be a finite number between 0 and 1",
            ));
        }
        if let Some(language) = &self.language {
            if language.is_empty() {
                return Err(Error::field("language", "language must not be empty"));
            }
            if language.len() > TEXT_LIMIT {
                return Err(Error::field(
                    "language",
                    "language exceeds the configured limit of 262144 bytes",
                ));
            }
        }
        let mut timestamps = self.word_timestamps.unwrap_or(false);
        if let Some(gran) = &self.timestamp_granularities {
            if self.word_timestamps.is_some() {
                return Err(Error::field(
                    "timestamp_granularities",
                    "use timestamp_granularities or word_timestamps",
                ));
            }
            if gran.0.iter().any(|s| !matches!(s.as_str(), "word" | "segment")) {
                return Err(Error::field(
                    "timestamp_granularities",
                    "timestamp_granularities must be a list of \"word\" and \"segment\"",
                ));
            }
            timestamps = !gran.0.is_empty();
        }
        if let Some(format) = &self.subtitle_format {
            if !matches!(format.as_str(), "srt" | "vtt") {
                return Err(Error::field(
                    "subtitle_format",
                    "subtitle_format must be srt or vtt",
                ));
            }
            if !timestamps {
                return Err(Error::field(
                    "word_timestamps",
                    format!("{format} requires word_timestamps=true"),
                ));
            }
            if self.stream == Some(true) {
                return Err(Error::field(
                    "subtitle_format",
                    "subtitle_format does not support stream=true",
                ));
            }
        }
        Ok(timestamps)
    }
}

pub(super) fn parse(
    body: &[u8],
    model: &Model,
    cancelled: &dyn Fn() -> bool,
) -> ApiResult<Input> {
    let Object(req): Object<Request> = serde_json::from_slice(body).map_err(|e| {
        let detail = e.to_string();
        Error::bad(if detail.len() < 512 {
            format!("invalid request body: {detail}")
        } else {
            "invalid request body".into()
        })
    })?;
    let timestamps = req.validate()?;
    let name = req.model.unwrap_or_default();
    let (audio, text) = message(req.messages)?;
    let bytes = audio.bytes()?;
    model.check(&name, Route::Chat)?;
    let samples = decode(&bytes, cancelled)?;
    let options = SpeechOptions {
        prompt: policy::PromptRequest {
            language: req.language,
            instruction: policy::chat_instruction(text.as_deref().unwrap_or_default())?,
            ..Default::default()
        },
        timestamps,
        temperature: req.temperature.unwrap_or_default() as f32,
        seed: req.seed.map(|s| s as u64),
        ..Default::default()
    };
    let output = Output::Chat(Chat::new(
        name,
        req.stream.unwrap_or(false),
        req.stream_options.and_then(|Object(s)| s.include_usage).unwrap_or(false),
        req.subtitle_format,
        model.ctc.as_ref().map(|ctc| (ctc.name.clone(), ctc.frames(samples.len()))),
    ));
    Ok(Input { samples, options, output })
}
