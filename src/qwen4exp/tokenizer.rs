//! Qwen3.8-Flash-Next and Qwen4-35B-A3B tokenizer and chat template from a
//! GGUF's metadata or a Hugging Face checkpoint's `tiktoken.model` +
//! `tokenizer_config.json`: byte-level BPE with either the `qwen35`
//! pre-tokenizer (Qwen3.8: NFC normalization, standard BPE merges) or `qwen4`
//! (Qwen4: no normalization, tiktoken-style `ignore_merges: true`), and the
//! template without transformers' `{% generation %}` / `{% endgeneration %}`
//! tags.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Value, json};

use crate::gguf::Gguf;

/// Loads a Hugging Face `tiktoken.model` directory (`tiktoken.model` plus
/// optional `tokenizer_config.json`'s `added_tokens_decoder`) into a
/// `tokenizers::Tokenizer` using `qwen4`'s byte-level BPE configuration.
pub fn load_tiktoken_dir(dir: &Path, config: &Value) -> Result<tokenizers::Tokenizer> {
    let path = dir.join("tiktoken.model");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))?;
    let json = tiktoken_to_tokenizer_json(&text, config)
        .with_context(|| format!("building tokenizer JSON from {}", path.display()))?;
    tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .map_err(|e| anyhow::anyhow!("{e}"))
        .with_context(|| format!("loading tiktoken tokenizer from {}", path.display()))
}

/// Converts the contents of a `tiktoken.model` file (`<base64_bytes> <rank>`
/// per non-empty line) and `tokenizer_config.json`'s `added_tokens_decoder`
/// into a Hugging Face `tokenizer.json` string matching Qwen4's layout
/// (`QWEN35_SPLIT`, byte-level BPE, `ignore_merges: true`, compact decoder).
pub fn tiktoken_to_tokenizer_json(
    tiktoken_text: &str,
    config: &Value,
) -> Result<String> {
    let mut entries: Vec<(usize, Vec<u8>)> = Vec::new();
    for (lineno, raw_line) in tiktoken_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        let (Some(b64), Some(rank_str), None) =
            (parts.next(), parts.next(), parts.next())
        else {
            bail!(
                "tiktoken.model line {}: expected '<base64> <rank>', got {:?}",
                lineno + 1,
                line
            );
        };
        let bytes = crate::serve::data_uri::decode_base64(b64).with_context(|| {
            format!("tiktoken.model line {}: invalid base64 token", lineno + 1)
        })?;
        ensure!(
            !bytes.is_empty(),
            "tiktoken.model line {}: empty token bytes",
            lineno + 1
        );
        let rank: usize = rank_str.parse().with_context(|| {
            format!("tiktoken.model line {}: invalid rank {:?}", lineno + 1, rank_str)
        })?;
        entries.push((rank, bytes));
    }
    ensure!(!entries.is_empty(), "tiktoken.model contains no tokens");
    entries.sort_by_key(|(rank, _)| *rank);

    // GPT-2 ByteLevel maps bytes without a printable Latin-1 spelling above U+00FF.
    let mut next = 256u32;
    let alphabet: [char; 256] = std::array::from_fn(|i| match i {
        33..=126 | 161..=172 | 174..=255 => i as u8 as char,
        _ => {
            let c = char::from_u32(next).expect("byte alphabet fits Unicode");
            next += 1;
            c
        }
    });

    let mut vocab = serde_json::Map::with_capacity(entries.len());
    let mut ranks_by_bytes: HashMap<Vec<u8>, usize> =
        HashMap::with_capacity(entries.len());
    let mut spellings_by_rank: HashMap<usize, String> =
        HashMap::with_capacity(entries.len());
    let mut merges: Vec<String> = Vec::with_capacity(entries.len());
    let mut prev_rank: Option<usize> = None;

    for (rank, bytes) in entries {
        ensure!(
            prev_rank.is_none_or(|p| rank > p),
            "tiktoken.model has duplicate rank {rank}"
        );
        prev_rank = Some(rank);

        let spelling: String = bytes.iter().map(|&b| alphabet[b as usize]).collect();
        let mut splits: Vec<(usize, usize)> = Vec::new();
        for at in 1..bytes.len() {
            if let (Some(&ra), Some(&rb)) =
                (ranks_by_bytes.get(&bytes[..at]), ranks_by_bytes.get(&bytes[at..]))
            {
                splits.push((ra, rb));
            }
        }
        splits.sort_unstable();
        for (ra, rb) in splits {
            let a = &spellings_by_rank[&ra];
            let b = &spellings_by_rank[&rb];
            merges.push(format!("{a} {b}"));
        }
        ensure!(
            !vocab.contains_key(&spelling),
            "tiktoken.model has duplicate token spelling for rank {rank}"
        );
        vocab.insert(spelling.clone(), json!(rank));
        spellings_by_rank.insert(rank, spelling);
        ensure!(
            ranks_by_bytes.insert(bytes, rank).is_none(),
            "tiktoken.model has duplicate byte sequence for rank {rank}"
        );
    }

    ensure!(
        (0..=255u8).all(|b| ranks_by_bytes.contains_key(&[b][..])),
        "tiktoken.model is missing one or more single-byte tokens"
    );

    let mut added_entries: Vec<(u32, Value)> = Vec::new();
    if let Some(decoder) = config.get("added_tokens_decoder").and_then(Value::as_object)
    {
        for (id_str, info) in decoder {
            let id: u32 = id_str.parse().with_context(|| {
                format!("added_tokens_decoder has non-integer id {id_str:?}")
            })?;
            let content =
                info.get("content").and_then(Value::as_str).with_context(|| {
                    format!(
                        "added_tokens_decoder[{id_str}] is missing string 'content'"
                    )
                })?;
            let flag =
                |name: &str| info.get(name).and_then(Value::as_bool).unwrap_or(false);
            // `tokenizers` 0.21 assigns new sequential IDs to added tokens not
            // present in `model.vocab`; insert them at their exact ID so sparse
            // HF `added_tokens_decoder` IDs (e.g. `<|im_end|>`, `<think>`) survive.
            if let Some(existing) = spellings_by_rank.get(&(id as usize)) {
                ensure!(
                    existing == content,
                    "added_tokens_decoder[{id}] ({content:?}) collides with BPE token {existing:?}"
                );
            }
            if !vocab.contains_key(content) {
                vocab.insert(content.to_string(), json!(id));
            }
            added_entries.push((
                id,
                json!({
                    "id": id,
                    "content": content,
                    "single_word": flag("single_word"),
                    "lstrip": flag("lstrip"),
                    "rstrip": flag("rstrip"),
                    "normalized": flag("normalized"),
                    "special": flag("special"),
                }),
            ));
        }
        added_entries.sort_by_key(|(id, _)| *id);
    }
    let added: Vec<Value> = added_entries.into_iter().map(|(_, v)| v).collect();

    let pretokenizers = vec![
        json!({
            "type": "Split",
            "pattern": {"Regex": crate::qwen36::tokenizer::QWEN35_SPLIT},
            "behavior": "Isolated",
            "invert": false,
        }),
        json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false,
        }),
    ];
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": pretokenizers},
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false,
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": Value::Object(vocab),
            "merges": merges,
        },
    });
    Ok(doc.to_string())
}

fn vocab_size(g: &Gguf) -> Result<usize> {
    if let Ok(v) = g.u64(&format!("{}.vocab_size", super::gguf::ARCH)) {
        return Ok(v as usize);
    }
    match g.get("tokenizer.ggml.tokens") {
        Some(crate::gguf::Value::Array(v)) => Ok(v.len()),
        _ => bail!(
            "GGUF metadata {}.vocab_size and tokenizer.ggml.tokens both missing",
            super::gguf::ARCH
        ),
    }
}

/// The `tokenizer.json` of the file's vocabulary.
pub fn tokenizer_json(g: &Gguf) -> Result<String> {
    let vocab = vocab_size(g)?;
    match g.str("tokenizer.ggml.pre")? {
        "qwen35" => crate::glm53::tokenizer::bpe_json_normalized(
            g,
            "qwen35",
            &[crate::qwen36::tokenizer::QWEN35_SPLIT],
            vocab,
            json!({"type": "NFC"}),
        ),
        "qwen4" => crate::glm53::tokenizer::bpe_json_with_options(
            g,
            "qwen4",
            &[crate::qwen36::tokenizer::QWEN35_SPLIT],
            vocab,
            Value::Null,
            true,
            true,
        ),
        other => bail!("pre-tokenizer is {other}, expected qwen35 or qwen4"),
    }
}

/// Replaces transformers' `{% generation %}` / `{% endgeneration %}` tags with
/// equivalent Jinja comments preserving their whitespace trim markers (the tags
/// mark assistant tokens for training masks and render nothing; minijinja does
/// not know them).
pub fn strip_generation_tags(template: &str) -> Result<String> {
    let mut t = template.to_string();
    for tag in ["generation", "endgeneration"] {
        for (open, close, repl) in [
            ("{%-", "-%}", "{#- -#}"),
            ("{%-", "%}", "{#- #}"),
            ("{%", "-%}", "{# -#}"),
            ("{%", "%}", "{# #}"),
        ] {
            t = t.replace(&format!("{open} {tag} {close}"), repl);
        }
    }
    ensure!(
        !t.contains("generation %}") && !t.contains("generation -%}"),
        "unhandled generation tag in the template"
    );
    Ok(t)
}

/// The file's chat template without transformers' generation-mask tags.
pub fn chat_template(g: &Gguf) -> Result<String> {
    strip_generation_tags(g.str("tokenizer.chat_template")?)
}

/// Turn-ending ids: the file's eos (`<|im_end|>`) and its padding token
/// (`<|endoftext|>`, the HF config's eos).
pub fn stop_ids(g: &Gguf) -> Result<Vec<u32>> {
    let vocab = vocab_size(g)? as u64;
    let mut ids = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"] {
        if let Ok(id) = g.u64(key) {
            ensure!(id < vocab, "{key} {id} is outside the vocabulary of {vocab}");
            if !ids.contains(&(id as u32)) {
                ids.push(id as u32);
            }
        }
    }
    ensure!(!ids.is_empty(), "the GGUF names no eos token");
    Ok(ids)
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/tokenizer.rs"]
mod tests;
