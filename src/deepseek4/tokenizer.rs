//! DeepSeek V4 Flash's tokenizer and chat template from the GGUF metadata:
//! byte-level BPE with the `joyai-llm` pre-tokenizer (DeepSeek V3's split
//! rules, which ds4's `bpe_tokenize_text` mirrors: digits in runs of up to
//! three, CJK and kana runs, then words, punctuation runs with their
//! trailing newlines, and whitespace), and the template from
//! `tokenizer.chat_template` (thinking switched by `enable_thinking`, DSML
//! tool calls).

use anyhow::{Result, ensure};

use crate::gguf::Gguf;

/// The pre-tokenizer's splits, applied in order (DeepSeek V3's
/// `tokenizer.json`).
const SPLITS: [&str; 3] = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// The beginning-of-sentence token the template opens with.
pub const BOS: &str = "<｜begin▁of▁sentence｜>";

fn gguf_vocab(g: &Gguf) -> Result<usize> {
    let arch = g.architecture()?;
    if let Some(v) =
        g.get(&format!("{arch}.vocab_size")).and_then(crate::gguf::Value::as_u64)
    {
        return Ok(v as usize);
    }
    if let Some(crate::gguf::Value::Array(toks)) = g.get("tokenizer.ggml.tokens") {
        return Ok(toks.len());
    }
    anyhow::bail!("{arch}.vocab_size and tokenizer.ggml.tokens are both missing")
}

/// The `tokenizer.json` of the file's vocabulary.
pub fn tokenizer_json(g: &Gguf) -> Result<String> {
    let vocab = gguf_vocab(g)?;
    crate::glm53::tokenizer::bpe_json(g, "joyai-llm", &SPLITS, vocab)
}

/// The file's chat template, its `bos_token` spelled out (lily renders
/// without one).
pub fn chat_template(g: &Gguf) -> Result<String> {
    let t = g.str("tokenizer.chat_template")?;
    ensure!(
        t.contains("enable_thinking"),
        "DeepSeek chat template has no thinking switch"
    );
    let open = "{{- bos_token -}}";
    if t.contains(open) {
        Ok(t.replace(open, &format!("{{{{- '{BOS}' -}}}}")))
    } else {
        Ok(t.to_string())
    }
}

/// Turn-ending ids: `<｜end▁of▁sentence｜>` (the file's eos) and
/// `<｜User｜>`.
pub fn stop_ids(g: &Gguf) -> Result<Vec<u32>> {
    let vocab = gguf_vocab(g)? as u64;
    let eos = g.u64("tokenizer.ggml.eos_token_id")?;
    ensure!(eos < vocab, "eos token {eos} is outside the vocabulary of {vocab}");
    let mut ids = vec![eos as u32];
    if let Some(crate::gguf::Value::Array(toks)) = g.get("tokenizer.ggml.tokens")
        && let Some(user) = toks.iter().position(|t| t.as_str() == Some("<｜User｜>"))
    {
        ids.push(user as u32);
    }
    Ok(ids)
}

/// Turn-ending ids for an oMLX / HF checkpoint directory: `cfg.eos` and
/// `<｜User｜>` if present in `tokenizer.json`.
pub fn stop_ids_from_dir(dir: &std::path::Path, cfg: &super::Config) -> Vec<u32> {
    let mut ids = vec![cfg.eos];
    if let Ok(tok) = crate::tokenizer::Tokenizer::from_model_dir(dir)
        && let Some(user) = tok.token_id("<｜User｜>")
        && !ids.contains(&user)
    {
        ids.push(user);
    }
    ids
}

/// Loads the tokenizer from a HuggingFace / oMLX checkpoint directory and
/// registers DeepSeek V4 stop tokens (`eos` and `<｜User｜>`).
pub fn from_dir(
    dir: &std::path::Path,
    cfg: &super::Config,
) -> Result<crate::tokenizer::Tokenizer> {
    let mut tok = crate::tokenizer::Tokenizer::from_model_dir(dir)?;
    let mut ids = vec![cfg.eos];
    if let Some(user) = tok.token_id("<｜User｜>")
        && !ids.contains(&user)
    {
        ids.push(user);
    }
    tok.add_stop_tokens(&ids);
    Ok(tok)
}

#[cfg(test)]
#[path = "../../tests/unit/deepseek4/tokenizer.rs"]
mod tests;
