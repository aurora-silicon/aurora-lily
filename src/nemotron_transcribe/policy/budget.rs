//! Numbers of a request: the output budget and duration limit, the
//! near-silence short-circuit, greedy and sampled token picks, and usage
//! accounting. Port of NeMo-Speech.cpp `salm_policy.cpp` (budget and usage
//! sections), the sampler seed fold of `salm_engine.cpp` and the temperature
//! check of `salm_recognizer.cpp`; Apache-2.0, NVIDIA.

use super::PolicyError;

/// NeMo reference ceiling for the minimum admission budget.
pub const MAX_OUTPUT_TOKENS: i64 = 21664;
/// Longest accepted audio, in seconds.
pub const MAX_DURATION_SECONDS: f64 = 3600.0;
/// Temperatures below this decode greedily.
pub const GREEDY_TEMPERATURE: f32 = 1e-5;
/// Near-digital silence: peak below -60 dBFS ...
pub const SILENCE_PEAK: f64 = 1e-3;
/// ... and RMS below -90 dBFS (one PCM16 LSB is 3.05e-5).
pub const SILENCE_RMS: f64 = 3e-5;
/// llama.cpp's "random seed" value, which a folded seed must avoid.
pub const LLAMA_DEFAULT_SEED: u32 = 0xFFFF_FFFF;

/// The decoder limits the budget must fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetLimits {
    /// The decoder's longest sequence (`asr.salm.max_context`, 73728).
    pub max_model_len: i64,
    pub max_output_tokens: i64,
}

impl BudgetLimits {
    pub fn new(max_model_len: i64) -> Self {
        Self { max_model_len, max_output_tokens: MAX_OUTPUT_TOKENS }
    }
}

fn check_duration(seconds: f64) -> Result<(), PolicyError> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(PolicyError::new("audio duration must be finite and non-negative"));
    }
    Ok(())
}

/// Python's `math.ceil` of a finite value, as an integer (the reference
/// casts `std::ceil` to int64).
fn py_ceil(x: f64) -> i64 {
    x.ceil() as i64
}

/// Audio rows the budget assumes: `max(1, ceil(12.5 s - 1e-9))`.
fn audio_prompt_tokens(seconds: f64) -> Result<i64, PolicyError> {
    check_duration(seconds)?;
    Ok(py_ceil(seconds * 12.5 - 1e-9).max(1))
}

/// Output tokens the budget allows: `max(24, ceil(6 s - 1e-9) + 24)`.
fn required_output_tokens(seconds: f64) -> Result<i64, PolicyError> {
    check_duration(seconds)?;
    Ok((py_ceil(seconds * 6.0 - 1e-9) + 24).max(24))
}

/// Reference admission budget of a `seconds`-long upload (the duration at
/// its original rate). Errors, in this order: invalid limits, an invalid
/// duration, a budget above the configured maximum, and audio rows + 128 +
/// budget beyond the context.
pub fn output_budget(seconds: f64, limits: BudgetLimits) -> Result<i64, PolicyError> {
    if limits.max_model_len < 1 || limits.max_output_tokens < 1 {
        return Err(PolicyError::new("model and output limits must be positive"));
    }
    let prompt = audio_prompt_tokens(seconds)? + 128;
    let available = limits.max_model_len - prompt;
    let required = required_output_tokens(seconds)?;
    if required > limits.max_output_tokens {
        return Err(PolicyError::new(format!(
            "duration-derived output budget {required} exceeds configured maximum {}",
            limits.max_output_tokens
        )));
    }
    if required > available {
        return Err(PolicyError::new(format!(
            "audio and output need {} tokens, max_model_len is {}",
            prompt + required,
            limits.max_model_len
        )));
    }
    Ok(required)
}

/// Keep NeMo's admission threshold, but let dense speech and speaker tags
/// consume spare context without restarting a potentially streamed decode.
/// The decoder also clamps against the actual tokenized prompt and EOS slot.
pub(crate) fn generation_budget(
    seconds: f64,
    context: i64,
) -> Result<i64, PolicyError> {
    let limits = BudgetLimits::new(context);
    output_budget(seconds, limits)?;
    let available = context - audio_prompt_tokens(seconds)? - 128;
    let dense = py_ceil(seconds * 12.0 - 1e-9) + 24;
    Ok(dense.min(available))
}

/// printf `%.{precision}f`: Rust's fixed-precision formatting rounds the
/// exact binary value half to even like glibc; only the non-finite spellings
/// differ.
fn printf_fixed(x: f64, precision: usize) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan" } else { "nan" }.to_string();
    }
    format!("{x:.precision$}")
}

/// "audio is {seconds:.1f} s, the limit is {limit:.0f} s" when `seconds >
/// limit + 1e-6`, else `None` (`limit <= 0`: no limit). A NaN duration is
/// over any limit, as the reference's comparison falls through.
pub fn duration_limit_error(seconds: f64, limit: f64) -> Option<String> {
    if limit <= 0.0 || seconds <= limit + 1e-6 {
        return None;
    }
    Some(format!(
        "audio is {} s, the limit is {} s",
        printf_fixed(seconds, 1),
        printf_fixed(limit, 0)
    ))
}

/// Near-digital silence, computed in doubles on the samples before
/// resampling: no samples, or peak below [`SILENCE_PEAK`] and RMS below
/// [`SILENCE_RMS`]. Such a request gets an empty transcript without running
/// the encoder or the decoder.
pub fn near_silent(samples: &[f32]) -> bool {
    let mut sum = 0.0f64;
    for &s in samples {
        let x = f64::from(s);
        if x.abs() >= SILENCE_PEAK {
            return false;
        }
        sum += x * x;
    }
    samples.is_empty() || (sum / samples.len() as f64).sqrt() < SILENCE_RMS
}

/// The token greedy decoding picks: the largest logit after rounding every
/// logit to BF16 (round to nearest even), the lowest id among equal values.
/// The checkpoint's reference computes its logits in BF16, so this is the
/// token its argmax gives; a GPU argmax must follow the same rule.
pub fn greedy_pick(logits: &[f32]) -> usize {
    let mut best = 0;
    let mut top = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        let bits = logit.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
        let value = f32::from_bits(rounded);
        if value > top {
            // strict: the first of equal values stays
            top = value;
            best = i;
        }
    }
    best
}

/// Whether `temperature` decodes greedily.
pub fn is_greedy(temperature: f32) -> bool {
    temperature < GREEDY_TEMPERATURE
}

/// "temperature must be between 0 and 1" (NaN included).
pub fn validate_temperature(temperature: f32) -> Result<(), PolicyError> {
    if (0.0..=1.0).contains(&temperature) {
        Ok(())
    } else {
        Err(PolicyError::new("temperature must be between 0 and 1"))
    }
}

/// The 32-bit sampler seed of a request's 64-bit `seed`: the splitmix64
/// finalizer, with llama.cpp's "random" value [`LLAMA_DEFAULT_SEED`] mapped
/// to 0. Temperature sampling is `temp(T)` then a draw from the full
/// distribution with this seed.
pub fn fold_seed(seed: u64) -> u32 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let seed32 = (z ^ (z >> 31)) as u32;
    if seed32 == LLAMA_DEFAULT_SEED { 0 } else { seed32 }
}

/// Token usage of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Text tokens + audio rows.
    pub prompt_tokens: i64,
    /// Generated tokens, the end-of-turn token included when it ended the
    /// decode.
    pub completion_tokens: i64,
    pub audio_tokens: Option<i64>,
}

/// Usage of one decode.
pub fn decode_usage(
    text_prompt_tokens: i64,
    audio_rows: i64,
    generated_text_tokens: i64,
    ended_by_end_of_turn: bool,
) -> Usage {
    Usage {
        prompt_tokens: text_prompt_tokens + audio_rows,
        completion_tokens: generated_text_tokens + i64::from(ended_by_end_of_turn),
        audio_tokens: Some(audio_rows),
    }
}

/// Sum a further decode of the same upload (the empty retry): prompt and
/// completion tokens add, `audio_tokens` keeps the first value it gets.
pub fn add_usage(total: &mut Option<Usage>, decode: Option<Usage>) {
    let Some(decode) = decode else {
        return;
    };
    match total {
        None => *total = Some(decode),
        Some(t) => {
            t.prompt_tokens += decode.prompt_tokens;
            t.completion_tokens += decode.completion_tokens;
            if t.audio_tokens.is_none() {
                t.audio_tokens = decode.audio_tokens;
            }
        }
    }
}
