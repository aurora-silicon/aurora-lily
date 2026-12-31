//! The decoder's instruction: chat template, served prompts, language names
//! and hint, prompt planning and validation, and the instruction safety
//! checks. Port of NeMo-Speech.cpp `salm_policy.cpp` (instruction section),
//! the speaker prompt and special-token check of `salm_recognizer.cpp` /
//! `salm_engine.cpp`, and the chat route's instruction rules
//! (`server/http/chat_api.cpp`); Apache-2.0, NVIDIA.

use super::PolicyError;
use super::text::{py_rstrip, py_strip};

/// Where the audio embedding rows go. Not a token of the decoder's GGUF
/// vocabulary (the converter removes it: it has no embedding row); the engine
/// splits the user turn on this string.
pub const AUDIO_LOCATOR: &str = "<|audio|>";

/// Decoder chat template before the user turn: an empty system turn, no BOS.
pub const CHAT_PREFIX: &str = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n";
/// After the user turn: thinking disabled by an empty think block, so
/// generation starts right after `</think>`.
pub const CHAT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think></think>";

/// The served transcription instruction (`SalmConfig::prompt`).
pub const TRANSCRIPTION_PROMPT: &str = "Produce a verbatim transcript of the audio. Preserve named \
    entities, abbreviations, numbers, dates, measurements, acronyms, and technical terms as clearly \
    as possible. Keep the same language as spoken and do not translate. <|audio|>";

/// The speaker-tagged transcription prompt the model was trained with
/// (diarization requested, no client instruction). It plans as a client
/// instruction: no hint, no empty retry.
pub const SPEAKER_PROMPT: &str = "Transcribe this audio. Include all spoken words and verbal \
    fillers. Write numbers as spoken. Use no punctuation and no capitalization. Start every speaker \
    turn with a speaker tag such as <spk:0>, <spk:1>, <spk:2>, etc.; assign one stable tag per \
    speaker and keep speaker identities consistent. Output only the speaker-tagged transcript. \
    <|audio|>";

/// Translation into English (no target, an empty one, or English).
pub const TRANSLATION_PROMPT: &str = "Translate the audio into English. <|audio|>";

/// Second decode of a request whose first transcript is empty (note the
/// colon before the locator).
pub const FALLBACK_PROMPT: &str = "Transcribe the following. Write all numbers in words. Ignore \
    any music or background sounds: <|audio|>";

/// The chat template's turn markers, refused in a chat instruction: they
/// would forge or close a turn.
pub const CHAT_CONTROL_TOKENS: [&str; 4] =
    ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];

const LOCATOR_COUNT_ERROR: &str = "<|audio|> locator must appear exactly once";
const LOCATOR_PLACE_ERROR: &str =
    "<|audio|> locator must be final and be preceded by exactly one space";

/// BCP-47 primary subtag -> the name the hint and translation prompts use,
/// in the reference's order.
const LANGUAGE_NAMES: [(&str, &str); 43] = [
    ("en", "English"),
    ("ar", "Arabic"),
    ("zh", "Chinese"),
    ("fr", "French"),
    ("de", "German"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("es", "Spanish"),
    ("ko", "Korean"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("hy", "Armenian"),
    ("nn", "Norwegian"),
    ("nb", "Norwegian"),
    ("no", "Norwegian"),
    ("bg", "Bulgarian"),
    ("hr", "Croatian"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("nl", "Dutch"),
    ("et", "Estonian"),
    ("fi", "Finnish"),
    ("el", "Greek"),
    ("he", "Hebrew"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("lv", "Latvian"),
    ("lt", "Lithuanian"),
    ("mt", "Maltese"),
    ("ta", "Tamil"),
    ("bn", "Bengali"),
    ("pl", "Polish"),
    ("ro", "Romanian"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sv", "Swedish"),
    ("tr", "Turkish"),
    ("tl", "Filipino"),
    ("fil", "Filipino"),
    ("uk", "Ukrainian"),
    ("vi", "Vietnamese"),
];

/// The supported languages, in order.
pub fn language_names() -> &'static [(&'static str, &'static str)] {
    &LANGUAGE_NAMES
}

/// Client language tag -> the name the hint uses (`en`, `en-US`, `de_DE`
/// ...), `None` when unusable: absent or empty, more than two subtags, an
/// empty primary subtag, or a primary subtag outside the 43-entry map (`und`,
/// `auto`, `eng` ...). Python's `code.strip().lower().replace("_",
/// "-").split("-")`: the only non-ASCII character `lower()` maps into ASCII
/// is U+212A KELVIN SIGN (to `k`), so any other non-ASCII character keeps its
/// subtag out of the (ASCII) map.
pub fn language_name(code: Option<&str>) -> Option<&'static str> {
    let code = code?;
    let mut parts: Vec<String> = vec![String::new()];
    let mut poisoned: Vec<bool> = vec![false];
    for c in py_strip(code).chars() {
        let last = parts.len() - 1;
        match c {
            '-' | '_' => {
                parts.push(String::new());
                poisoned.push(false);
            }
            '\u{212A}' => parts[last].push('k'),
            c if c.is_ascii() => parts[last].push(c.to_ascii_lowercase()),
            c => {
                parts[last].push(c);
                poisoned[last] = true;
            }
        }
    }
    if parts.len() > 2 || parts[0].is_empty() || poisoned[0] {
        return None;
    }
    LANGUAGE_NAMES.iter().find(|(key, _)| *key == parts[0]).map(|(_, name)| *name)
}

/// What the request asks the decoder to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    #[default]
    Transcribe,
    Translate,
}

impl Task {
    /// `transcribe` / `translate` (the reference's `speechlm.task`); anything
    /// else is "task must be transcribe or translate".
    pub fn parse(task: &str) -> Result<Self, PolicyError> {
        match task {
            "transcribe" => Ok(Self::Transcribe),
            "translate" => Ok(Self::Translate),
            _ => Err(PolicyError::new("task must be transcribe or translate")),
        }
    }

    /// The name responses carry (`task`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }
}

/// Deployment configuration of the instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptConfig {
    /// The served transcription instruction.
    pub transcription_prompt: String,
    /// The served translation instruction into English.
    pub translation_prompt: String,
    /// Deployment override of the transcription instruction. Stripped; blank
    /// means "use `transcription_prompt`". It gets the language hint like the
    /// default prompt.
    pub transcription_override: String,
    pub language_hint: bool,
}

impl Default for PromptConfig {
    /// What the reference serves: its recognizer builds the config from
    /// `SalmConfig{}.prompt`.
    fn default() -> Self {
        Self {
            transcription_prompt: TRANSCRIPTION_PROMPT.to_string(),
            translation_prompt: TRANSLATION_PROMPT.to_string(),
            transcription_override: String::new(),
            language_hint: true,
        }
    }
}

/// One request's inputs to [`plan_prompt`], all as received.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptRequest {
    pub task: Task,
    /// The client's instruction (chat text part, CLI `--instruction`), or the
    /// speaker prompt (see [`recognizer_instruction`]).
    pub instruction: Option<String>,
    /// The client's language tag (`""` and `auto` are the caller's to drop).
    pub language: Option<String>,
    /// Translation target; absent or empty means English. A target outside
    /// [`language_names`] is a [`PolicyError`] (param `target_language`).
    pub target_language: Option<String>,
}

/// The planned instruction of one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptPlan {
    /// The validated user turn; always ends with `" <|audio|>"`.
    pub user_turn: String,
    /// The effective language responses report: for translation the target
    /// as received (`en` when absent), else the client tag as received, `und`
    /// when absent.
    pub language: String,
    /// The client's instruction replaced the served one.
    pub from_client: bool,
    /// The language-hint sentence was inserted.
    pub hinted: bool,
}

fn non_empty(s: &Option<String>) -> Option<&str> {
    s.as_deref().filter(|s| !s.is_empty())
}

fn effective_language(request: &PromptRequest) -> String {
    match request.task {
        Task::Translate => {
            non_empty(&request.target_language).unwrap_or("en").to_string()
        }
        Task::Transcribe => non_empty(&request.language).unwrap_or("und").to_string(),
    }
}

/// The two locator rules, shared by [`validate_prompt`] and the chat route.
/// `blank` is the route's notion of whitespace for the text before the
/// locator (Python `isspace` here, Unicode `White_Space` on the chat route).
fn check_locator(
    prompt: &str,
    blank: impl Fn(&str) -> bool,
) -> Result<(), PolicyError> {
    if prompt.matches(AUDIO_LOCATOR).count() != 1 {
        return Err(PolicyError::new(LOCATOR_COUNT_ERROR));
    }
    let Some(prefix) = prompt.strip_suffix(AUDIO_LOCATOR) else {
        return Err(PolicyError::new(LOCATOR_PLACE_ERROR));
    };
    // Exactly one ASCII space: a tab before it is fine, NBSP or two spaces
    // are not.
    let one_space = prefix.ends_with(' ') && !prefix.ends_with("  ");
    if !one_space || blank(prefix) {
        return Err(PolicyError::new(LOCATOR_PLACE_ERROR));
    }
    Ok(())
}

/// "<|audio|> locator must appear exactly once" (the match is
/// case-sensitive) / "<|audio|> locator must be final and be preceded by
/// exactly one space" (also when the text before it is blank).
pub fn validate_prompt(prompt: &str) -> Result<(), PolicyError> {
    check_locator(prompt, |prefix| py_strip(prefix).is_empty())
}

/// Insert "The speech is in {Name}." before the locator (see
/// [`language_name`]). Unchanged when disabled, the language is unusable, the
/// prompt does not end with the locator, or that very sentence is already
/// present (a different language's sentence does not count).
pub fn language_hint(prompt: &str, language: Option<&str>, enabled: bool) -> String {
    if !enabled {
        return prompt.to_string();
    }
    let (Some(name), Some(head)) =
        (language_name(language), prompt.strip_suffix(AUDIO_LOCATOR))
    else {
        return prompt.to_string();
    };
    let sentence = format!("The speech is in {name}.");
    if prompt.contains(&sentence) {
        return prompt.to_string();
    }
    format!("{} {sentence} {AUDIO_LOCATOR}", py_rstrip(head))
}

/// Instruction selection: the client instruction (stripped) > the
/// translation prompt > the deployment override > the served transcription
/// prompt; append `" <|audio|>"` when the locator is missing; hint only a
/// served transcription instruction; validate.
pub fn plan_prompt(
    config: &PromptConfig,
    request: &PromptRequest,
) -> Result<PromptPlan, PolicyError> {
    let translate = request.task == Task::Translate;
    let custom = request.instruction.as_deref().map(py_strip).unwrap_or("");
    let language = effective_language(request);
    let mut prompt = if !custom.is_empty() {
        custom.to_string()
    } else if translate {
        // Any language the model knows; English keeps the served prompt.
        let target = language_name(request.target_language.as_deref());
        if let (Some(raw), None) = (non_empty(&request.target_language), target) {
            return Err(PolicyError::with_param(
                format!("target_language {raw} is not supported"),
                "target_language",
            ));
        }
        match target {
            None | Some("English") => config.translation_prompt.clone(),
            Some(name) => format!("Translate the audio into {name}. {AUDIO_LOCATOR}"),
        }
    } else {
        let override_prompt = py_strip(&config.transcription_override);
        if override_prompt.is_empty() {
            config.transcription_prompt.clone()
        } else {
            override_prompt.to_string()
        }
    };
    if !prompt.contains(AUDIO_LOCATOR) {
        prompt.push(' ');
        prompt.push_str(AUDIO_LOCATOR);
    }
    let mut hinted = false;
    if custom.is_empty() && !translate {
        let with_hint = language_hint(&prompt, Some(&language), config.language_hint);
        hinted = with_hint != prompt;
        prompt = with_hint;
    }
    validate_prompt(&prompt)?;
    Ok(PromptPlan {
        user_turn: prompt,
        language,
        from_client: !custom.is_empty(),
        hinted,
    })
}

/// The instruction the recognizer plans with: the client's when it sent a
/// non-empty one (as received; [`plan_prompt`] strips it), else the speaker
/// prompt when diarization is requested, else none (the served prompt).
pub fn recognizer_instruction(client: Option<&str>, diarization: bool) -> Option<&str> {
    match client.filter(|c| !c.is_empty()) {
        Some(c) => Some(c),
        None if diarization => Some(SPEAKER_PROMPT),
        None => None,
    }
}

/// Whether an empty first transcript gets the [`FALLBACK_PROMPT`] decode: a
/// transcription without timestamps (or diarization) whose instruction is
/// served, not the client's (nor the speaker prompt).
pub fn empty_retry_armed(
    task: Task,
    timings_requested: bool,
    plan: &PromptPlan,
) -> bool {
    task == Task::Transcribe && !timings_requested && !plan.from_client
}

/// Unicode `White_Space`, the chat route's whitespace (Python's `isspace`
/// also counts U+001C..U+001F).
fn is_white_space(c: char) -> bool {
    matches!(c as u32,
        0x09..=0x0D | 0x20 | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F
        | 0x205F | 0x3000)
}

fn chat_trim(s: &str) -> &str {
    s.trim_matches(is_white_space)
}

/// The chat route's instruction rules on the final message's text part:
/// trimmed (Unicode `White_Space`), refused with "the final messages text
/// must not contain chat template control tokens" (param `messages`) when it
/// holds a turn marker, then the locator rules (no param) on the text with
/// `" <|audio|>"` appended when absent. Returns the trimmed instruction
/// without the appended locator, `None` for a blank text (the served prompt).
pub fn chat_instruction(text: &str) -> Result<Option<String>, PolicyError> {
    let custom = chat_trim(text);
    if CHAT_CONTROL_TOKENS.iter().any(|token| custom.contains(token)) {
        return Err(PolicyError::with_param(
            "the final messages text must not contain chat template control tokens",
            "messages",
        ));
    }
    if custom.is_empty() {
        return Ok(None);
    }
    let served = if custom.contains(AUDIO_LOCATOR) {
        custom.to_string()
    } else {
        format!("{custom} {AUDIO_LOCATOR}")
    };
    check_locator(&served, |prefix| chat_trim(prefix).is_empty())?;
    Ok(Some(custom.to_string()))
}

/// The model's own transcript vocabulary, which instructions may name (the
/// speaker prompt does): the full match of
/// `<spk:\d+>|<ev:[a-z_]+>|<sty:(?:stt|end):[a-z_]+>`.
pub fn is_transcript_tag(token: &str) -> bool {
    fn body(s: &str, ok: impl Fn(u8) -> bool) -> bool {
        !s.is_empty() && s.bytes().all(ok)
    }
    let Some(inner) = token.strip_prefix('<').and_then(|t| t.strip_suffix('>')) else {
        return false;
    };
    let name = |b: u8| b.is_ascii_lowercase() || b == b'_';
    if let Some(n) = inner.strip_prefix("spk:") {
        return body(n, |b| b.is_ascii_digit());
    }
    if let Some(n) = inner.strip_prefix("ev:") {
        return body(n, name);
    }
    inner
        .strip_prefix("sty:")
        .and_then(|rest| {
            rest.strip_prefix("stt:").or_else(|| rest.strip_prefix("end:"))
        })
        .is_some_and(|n| body(n, name))
}

/// One token of a tokenized instruction, as [`special_token_in`] needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenInfo {
    /// The token's text in the vocabulary.
    pub text: String,
    /// llama.cpp attribute CONTROL or USER_DEFINED (an added token).
    pub special: bool,
}

/// The recognizer's instruction check: the first special token of `text`
/// (tokenized by `tokenize` with special-token parsing, as the decoder's
/// tokenizer does) other than the locator and the transcript tags, as the
/// error "the final text must not contain chat template control tokens
/// (<tok> is a special token of the served tokenizer)".
pub fn special_token_in<I>(
    text: &str,
    tokenize: impl FnOnce(&str) -> I,
) -> Result<(), PolicyError>
where
    I: IntoIterator<Item = TokenInfo>,
{
    if text.is_empty() {
        return Ok(());
    }
    for token in tokenize(text) {
        if token.special
            && token.text != AUDIO_LOCATOR
            && !is_transcript_tag(&token.text)
        {
            return Err(PolicyError::new(format!(
                "the final text must not contain chat template control tokens ({} is a special \
                 token of the served tokenizer)",
                token.text
            )));
        }
    }
    Ok(())
}
