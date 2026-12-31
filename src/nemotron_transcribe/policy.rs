//! Request rules of the Nemotron 3.5 Transcribe speech LLM ("SALM"), ported
//! from NVIDIA NeMo-Speech.cpp (`src/speechlm/salm_policy.{h,cpp}`,
//! `salm_guards.{h,cpp}`, the request checks of `salm_recognizer.cpp` and of
//! the chat route, `server/http/chat_api.cpp`; Apache-2.0, Copyright (c) 2026
//! NVIDIA CORPORATION & AFFILIATES).
//!
//! Everything here is pure CPU and has no model or GPU state, so the engine
//! (`salm`) and the HTTP layer share one definition of each rule, and the
//! reference's goldens pin them byte for byte:
//!
//! - `prompt`: the decoder's chat template, the served instructions (the
//!   transcription, speaker, translation and empty-retry prompts), language
//!   names and the language hint, [`plan_prompt`], [`validate_prompt`], and
//!   the instruction safety checks of the recognizer and the chat route.
//! - `budget`: the output budget and duration limit, near-silence, the greedy
//!   BF16 pick, the sampling seed fold and usage accounting.
//! - `guards`: the loop guard that ends runaway output and the Latin-script
//!   guard.
//! - `text`: Python 3.12 whitespace semantics, the UTF-8 helpers that turn
//!   token pieces into text (whole or streamed), speaker-tag stripping and the
//!   response text (whole or streamed).
//!
//! Invalid requests are a [`PolicyError`] carrying the exact message clients
//! see (HTTP 400) and, where there is one, the offending public parameter.
//! It implements `std::error::Error`, so it travels inside `anyhow::Error`
//! and the HTTP layer recovers it with `downcast_ref::<PolicyError>()`.

mod budget;
pub(crate) use budget::generation_budget;
mod guards;
mod letter_mark;
mod prompt;
mod text;

pub use budget::{
    BudgetLimits, GREEDY_TEMPERATURE, LLAMA_DEFAULT_SEED, MAX_DURATION_SECONDS,
    MAX_OUTPUT_TOKENS, SILENCE_PEAK, SILENCE_RMS, Usage, add_usage, decode_usage,
    duration_limit_error, fold_seed, greedy_pick, is_greedy, near_silent,
    output_budget, validate_temperature,
};
pub use guards::{
    LoopGuard, is_latin_script, latin_script_language, loop_period, script_guard,
};
pub use prompt::{
    AUDIO_LOCATOR, CHAT_CONTROL_TOKENS, CHAT_PREFIX, CHAT_SUFFIX, FALLBACK_PROMPT,
    PromptConfig, PromptPlan, PromptRequest, SPEAKER_PROMPT, TRANSCRIPTION_PROMPT,
    TRANSLATION_PROMPT, Task, TokenInfo, chat_instruction, empty_retry_armed,
    is_transcript_tag, language_hint, language_name, language_names, plan_prompt,
    recognizer_instruction, special_token_in, validate_prompt,
};
pub use text::{
    ResponseTextStream, py_isspace, py_rstrip, py_strip, response_text,
    strip_speaker_tags, utf8_finish, utf8_lossy, utf8_pending,
};

use std::fmt;

/// An invalid request (HTTP 400): `message` is the exact text clients see,
/// `param` names the offending public field when there is one (the chat
/// route's `param`; `target_language`, `messages`, ...).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyError {
    pub message: String,
    pub param: Option<&'static str>,
}

impl PolicyError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), param: None }
    }

    pub fn with_param(message: impl Into<String>, param: &'static str) -> Self {
        Self { message: message.into(), param: Some(param) }
    }
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PolicyError {}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/policy.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/policy_guards.rs"]
mod guard_tests;
