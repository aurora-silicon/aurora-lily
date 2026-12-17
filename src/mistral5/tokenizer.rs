//! Tekken v15 uses byte ranks, a custom regex (including right-grouped
//! numbers), and a reserved prefix of control IDs. Reconstruct the BPE
//! merges in rank order so chat can use Lily's content-safe marked encoder.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::HashMap, path::Path};
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    models::bpe::BPE,
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

#[derive(Deserialize)]
struct Tekken {
    config: Config,
    vocab: Vec<Piece>,
    special_tokens: Vec<Special>,
}
#[derive(Deserialize)]
struct Config {
    version: String,
    pattern: String,
    default_num_special_tokens: usize,
    default_vocab_size: usize,
}
#[derive(Deserialize)]
struct Piece {
    rank: usize,
    token_bytes: String,
}
#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}

pub fn load(dir: &Path) -> Result<Tokenizer> {
    let data: Tekken =
        serde_json::from_slice(&std::fs::read(dir.join("tekken.json"))?)?;
    let offset = data.config.default_num_special_tokens;
    ensure!(
        data.config.version == "v15"
            && offset == 1000
            && data.config.default_vocab_size == super::VOCAB
            && data.vocab.len() + offset == super::VOCAB,
        "expected Nano Tekken v15 vocabulary"
    );
    let mut words: Vec<_> = (0..offset).map(|i| format!("<SPECIAL_{i}>")).collect();
    for s in data.special_tokens {
        ensure!(s.rank < offset, "invalid special token rank");
        words[s.rank] = s.token_str;
    }
    for (id, s) in [
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (9, "[TOOL_CALLS]"),
        (32, "[ARGS]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"),
        (37, "[/MODEL_SETTINGS]"),
    ] {
        ensure!(words[id] == s, "expected {s} at token {id}");
    }
    let special: Vec<_> =
        words.iter().map(|s| AddedToken::from(s.clone(), true)).collect();
    // ByteLevel maps bytes with no printable Latin-1 spelling above U+00FF.
    let mut next = 256;
    let alphabet: [char; 256] = std::array::from_fn(|i| match i {
        33..=126 | 161..=172 | 174..=255 => i as u8 as char,
        _ => {
            next += 1;
            char::from_u32(next - 1).expect("byte alphabet fits Unicode")
        }
    });
    let mut ranks = HashMap::new();
    let mut merges = Vec::new();
    for (i, p) in data.vocab.into_iter().enumerate() {
        ensure!(p.rank == i, "unexpected Tekken rank {}", p.rank);
        let bytes = crate::serve::data_uri::decode_base64(&p.token_bytes)?;
        ensure!(
            !bytes.is_empty() && bytes.len() <= 1024,
            "invalid Tekken token length"
        );
        for at in 1..bytes.len() {
            if let (Some(&a), Some(&b)) =
                (ranks.get(&bytes[..at]), ranks.get(&bytes[at..]))
            {
                let (a, b): (usize, usize) = (a, b);
                merges.push((words[a].clone(), words[b].clone()));
            }
        }
        words.push(bytes.iter().map(|&b| alphabet[b as usize]).collect());
        ensure!(ranks.insert(bytes, offset + i).is_none(), "duplicate Tekken piece");
    }
    ensure!((0..=255u8).all(|i| ranks.contains_key(&[i][..])), "missing Tekken byte");
    let vocab: tokenizers::models::bpe::Vocab =
        words.into_iter().enumerate().map(|(i, w)| (w, i as u32)).collect();
    ensure!(vocab.len() == super::VOCAB, "duplicate Tekken spelling");
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tok = Tokenizer::new(bpe);
    let split = Split::new(
        SplitPattern::Regex(data.config.pattern),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(anyhow::Error::msg)
    .context("Tekken split")?;
    let bytes = ByteLevel::new(false, false, false);
    tok.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), bytes.into()])));
    tok.with_decoder(Some(bytes));
    tok.add_special_tokens(&special);
    Ok(tok)
}

// Settings follow the leading system messages. Later system messages
// stay in place, and adjacent turns from one speaker share delimiters.
pub const TEMPLATE: &str = r#"<s>{% set ns = namespace(started=false) -%}
{% for m in messages -%}
{% if m.role != 'system' and not ns.started -%}
{% set ns.started = true -%}
{% if tools %}[AVAILABLE_TOOLS]{{ tools|tojson }}[/AVAILABLE_TOOLS]{% endif -%}
[MODEL_SETTINGS]{"reasoning_effort": "{{ 'low' if not enable_thinking or reasoning_effort == 'low' else 'max' if reasoning_effort in ['xhigh','max'] else 'high' }}"}[/MODEL_SETTINGS]
{%- endif -%}
{% if m.role == 'system' %}[SYSTEM_PROMPT]{{ m.content }}[/SYSTEM_PROMPT]
{%- elif m.role == 'user' -%}
{% if loop.first or loop.previtem.role != 'user' %}[INST]{% else %}{{ '\n\n' }}{% endif -%}
{{ m.content }}{% if loop.last or loop.nextitem.role != 'user' %}[/INST]{% endif -%}
{% elif m.role == 'assistant' -%}
{% if not loop.first and loop.previtem.role == 'assistant' %}{{ '\n\n' }}{% endif -%}
{% if preserve_thinking and m.reasoning_content %}[THINK]{{ m.reasoning_content }}[/THINK]{% endif -%}
{{ m.content or '' }}{% for call in m.tool_calls or [] %}[TOOL_CALLS]{{ call.function.name }}[ARGS]{{ call.function.arguments|tojson }}{% endfor -%}
{% if loop.last or loop.nextitem.role != 'assistant' %}</s>{% endif -%}
{% elif m.role == 'tool' %}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]
{%- else %}{{ raise_exception('unsupported Mistral role') }}{% endif -%}
{% endfor %}"#;
