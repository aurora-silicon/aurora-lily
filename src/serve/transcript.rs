//! A recorded conversation rendered whole: one token sequence through the
//! server's own template path ([`super::api::template_messages`],
//! [`Tokenizer::encode_chat`]) with every assistant turn marked as the
//! request that produced it, the input of offline cache and routing studies
//! (`lily-render-chat`, `lily-trace-routing`, `lily-cache-replay`).
//!
//! The conversation is rendered once, with every assistant turn's reasoning
//! kept (`preserve_thinking`, the template's default), so the sequence is
//! what the server's session cache holds after the last turn. Request `k`
//! prefilled everything since turn `k - 1` ended, its own
//! `<|im_start|>assistant\n` header included, and generated the turn from
//! there through its `<|im_end|>`. That is an approximation of the live
//! requests in two places: the generation prompt's `<think>\n` was
//! prefilled by the server, and the closing `<|im_end|>` was sampled but
//! never fed (the next request prefilled it), yet both are counted as
//! generated here, about three positions per turn. The disk tier's recorded
//! sessions are split the same way, so traces from both compare directly.
//! Tools are rendered as the server renders them (none when `tool_choice`
//! is `none`); `chat_template_kwargs` are not applied.

use std::collections::BTreeMap;

use anyhow::{Context as _, Result, bail, ensure};

use super::api::{ChatRequest, template_messages};
use super::tools::ToolSchema;
use crate::tokenizer::{ChatRender, Tokenizer};

/// Maximum tokens before an assistant turn header across which a BPE
/// re-tokenization merge (for example `\n` + `\n` -> `\n\n`) is still
/// classified as assistant-boundary drift rather than a prior-turn edit.
pub const RETOKENIZATION_BOUNDARY_SLACK: usize = 64;

/// Token offsets of one assistant turn inside a rendered token sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnBoundary {
    /// Index of `<|im_start|>` opening this assistant turn.
    pub header_start: usize,
    /// First token after `<|im_start|>` + `markers.assistant`.
    pub body_start: usize,
    /// Exclusive end of this turn: one past `<|im_end|>` if closed, or the
    /// length of the sequence if the turn is still live/unterminated.
    pub turn_end: usize,
    /// Whether the turn ended with an explicit `<|im_end|>`.
    pub closed: bool,
}

/// Classification of how an incoming multi-turn prompt relates to a cached
/// lineage at their exact token-prefix divergence point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DivergenceKind {
    /// Cached tokens are an exact prefix of the prompt (no divergence).
    ExactPrefix,
    /// Raw token IDs diverged inside an assistant turn, but the decoded text
    /// of that turn is byte-for-byte identical (pure BPE re-tokenization).
    RetokenizationDrift,
    /// Raw token IDs diverged inside an assistant turn, and canonicalized
    /// text (normalized whitespace and sorted tool-call JSON keys) matches.
    ToolCallReformat,
    /// Divergence falls inside the latest assistant turn (or within
    /// [`RETOKENIZATION_BOUNDARY_SLACK`] tokens of its opener) without a
    /// decoder to distinguish pure re-tokenization from an edit.
    AssistantBoundaryDrift,
    /// Divergence alters prior context (system/user prompt or non-equivalent
    /// assistant text); never treat as benign re-tokenization.
    SemanticMismatch,
}

/// Exact-invariant divergence analysis between a cached lineage and an
/// incoming prompt.
///
/// Safety invariant: `safe_resume_limit` NEVER exceeds `exact_lcp` and NEVER
/// equals or exceeds `prompt.len()` (at least one token must still be fed).
/// Callers must only resume from a checkpoint at or before
/// `safe_resume_limit`, cleanly re-prefilling the small suffix after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixDivergence {
    /// Longest exact token prefix shared by cached lineage and prompt.
    pub exact_lcp: usize,
    /// Classification of the divergence at `exact_lcp`.
    pub kind: DivergenceKind,
    /// Assistant turn enclosing (or immediately following, within slack)
    /// `exact_lcp`, when present.
    pub enclosing_turn: Option<TurnBoundary>,
    /// Maximum position safe to resume from (`<= exact_lcp` and `< prompt.len()`).
    pub safe_resume_limit: usize,
}

/// Scans `tokens` for every assistant turn delimited by `markers` without
/// requiring a trailing generation prompt, so it works on live cached
/// sessions and partial prefixes as well as complete transcripts.
pub fn assistant_turn_boundaries(
    tokens: &[u32],
    markers: &TurnMarkers,
) -> Vec<TurnBoundary> {
    let header = markers.assistant.as_slice();
    if header.is_empty() || tokens.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == markers.im_start && tokens[i + 1..].starts_with(header) {
            let body_start = i + 1 + header.len();
            if let Some(rel_end) =
                tokens[body_start..].iter().position(|&id| id == markers.im_end)
            {
                let turn_end = body_start + rel_end + 1;
                out.push(TurnBoundary {
                    header_start: i,
                    body_start,
                    turn_end,
                    closed: true,
                });
                i = turn_end;
                continue;
            }
            out.push(TurnBoundary {
                header_start: i,
                body_start,
                turn_end: tokens.len(),
                closed: false,
            });
            break;
        }
        i += 1;
    }
    out
}

/// Returns the last assistant turn boundary present in `tokens`, if any.
pub fn last_assistant_boundary(
    tokens: &[u32],
    markers: &TurnMarkers,
) -> Option<TurnBoundary> {
    assistant_turn_boundaries(tokens, markers).pop()
}

/// Canonicalizes a parsed JSON value into a deterministic compact string with
/// recursively sorted object keys so reformatted tool-call arguments compare
/// identically regardless of key order or whitespace.
fn canonicalize_json_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "null".to_owned(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => {
            serde_json::to_string(s).unwrap_or_else(|_| format!("{s:?}"))
        }
        serde_json::Value::Array(items) => {
            let mut out = String::from("[");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&canonicalize_json_value(item));
            }
            out.push(']');
            out
        }
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<&str, &serde_json::Value> =
                map.iter().map(|(k, val)| (k.as_str(), val)).collect();
            let mut out = String::from("{");
            for (idx, (k, val)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(
                    &serde_json::to_string(k).unwrap_or_else(|_| format!("{k:?}")),
                );
                out.push(':');
                out.push_str(&canonicalize_json_value(val));
            }
            out.push('}');
            out
        }
    }
}

/// Normalizes assistant-turn text for re-tokenization / tool-call reformatting
/// comparison: any embedded balanced JSON object/array (such as tool-call
/// arguments inside `<tool_call>{...}</tool_call>`) is parsed and re-emitted
/// with sorted keys and compact spacing, and surrounding ASCII whitespace runs
/// are collapsed to single spaces.
pub fn canonicalize_assistant_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut pending_space = false;

    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap_or('\0');
        if ch.is_ascii_whitespace() {
            pending_space = !out.is_empty();
            i += ch.len_utf8();
            continue;
        }
        if ch == '{' || ch == '[' {
            let mut stream = serde_json::Deserializer::from_str(&text[i..])
                .into_iter::<serde_json::Value>();
            if let Some(Ok(val)) = stream.next() {
                let consumed = stream.byte_offset();
                if consumed > 0 {
                    if pending_space {
                        out.push(' ');
                        pending_space = false;
                    }
                    out.push_str(&canonicalize_json_value(&val));
                    i += consumed;
                    continue;
                }
            }
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Callback decoding a slice of token IDs into UTF-8 text for exact vs
/// canonicalized re-tokenization drift comparison.
pub type TokenDecoder<'a> = &'a dyn Fn(&[u32]) -> Result<String>;

/// Classifies the exact-prefix divergence between `cached` and `prompt` using
/// `markers` and an optional token decoder.
///
/// The returned `safe_resume_limit` is always `<= exact_lcp` and strictly less
/// than `prompt.len()` (or `0` when `prompt` is empty), guaranteeing callers
/// never resume across divergent prior context.
pub fn classify_prefix_divergence(
    cached: &[u32],
    prompt: &[u32],
    markers: &TurnMarkers,
    decode: Option<TokenDecoder<'_>>,
) -> PrefixDivergence {
    let exact_lcp = cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let safe_resume_limit = exact_lcp.min(prompt.len().saturating_sub(1));
    if exact_lcp == cached.len() && cached.len() <= prompt.len() {
        return PrefixDivergence {
            exact_lcp,
            kind: DivergenceKind::ExactPrefix,
            enclosing_turn: last_assistant_boundary(cached, markers),
            safe_resume_limit,
        };
    }

    let cached_turns = assistant_turn_boundaries(cached, markers);
    let last_turn = cached_turns.last().copied();
    let enclosing_turn = cached_turns.iter().copied().find(|t| {
        let slack_start = t.header_start.saturating_sub(RETOKENIZATION_BOUNDARY_SLACK);
        if exact_lcp < slack_start || exact_lcp >= t.turn_end {
            return false;
        }
        // Never attribute a divergence inside a preceding user/system turn
        // (separated from this assistant header by `<|im_end|>`) to this
        // assistant turn.
        if exact_lcp < t.header_start
            && cached[exact_lcp..t.header_start].contains(&markers.im_end)
        {
            return false;
        }
        true
    });

    let Some(turn) = enclosing_turn else {
        return PrefixDivergence {
            exact_lcp,
            kind: DivergenceKind::SemanticMismatch,
            enclosing_turn: None,
            safe_resume_limit,
        };
    };

    if let Some(decode_fn) = decode {
        let prompt_turns = assistant_turn_boundaries(prompt, markers);
        let prompt_turn = prompt_turns.iter().copied().find(|pt| {
            let slack_start =
                turn.header_start.saturating_sub(RETOKENIZATION_BOUNDARY_SLACK);
            let slack_end =
                turn.header_start.saturating_add(RETOKENIZATION_BOUNDARY_SLACK);
            pt.header_start >= slack_start && pt.header_start <= slack_end
        });
        if let Some(pt) = prompt_turn {
            // Compare from `min(exact_lcp, body_start)` through the body
            // (excluding any trailing `<|im_end|>`) so any mismatch before the
            // body is verified too while a live cached turn can still match a
            // closed assistant turn echoed back by the client.
            let c_end = if turn.closed {
                turn.turn_end.saturating_sub(1)
            } else {
                turn.turn_end
            };
            let p_end =
                if pt.closed { pt.turn_end.saturating_sub(1) } else { pt.turn_end };
            let c_start = exact_lcp.min(turn.body_start).min(c_end);
            let p_start = exact_lcp.min(pt.body_start).min(p_end);
            if let (Ok(c_text), Ok(p_text)) =
                (decode_fn(&cached[c_start..c_end]), decode_fn(&prompt[p_start..p_end]))
            {
                let kind = if c_text == p_text {
                    DivergenceKind::RetokenizationDrift
                } else if canonicalize_assistant_text(&c_text)
                    == canonicalize_assistant_text(&p_text)
                {
                    DivergenceKind::ToolCallReformat
                } else {
                    DivergenceKind::SemanticMismatch
                };
                return PrefixDivergence {
                    exact_lcp,
                    kind,
                    enclosing_turn: Some(turn),
                    safe_resume_limit,
                };
            }
        }
        return PrefixDivergence {
            exact_lcp,
            kind: DivergenceKind::SemanticMismatch,
            enclosing_turn: Some(turn),
            safe_resume_limit,
        };
    }

    let is_latest = last_turn == Some(turn);
    let kind = if is_latest && exact_lcp >= turn.header_start {
        DivergenceKind::AssistantBoundaryDrift
    } else {
        DivergenceKind::SemanticMismatch
    };
    PrefixDivergence { exact_lcp, kind, enclosing_turn: Some(turn), safe_resume_limit }
}

/// A whole conversation's ids and its assistant turns as requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// The conversation through its last message, without the trailing
    /// generation prompt the template appends.
    pub tokens: Vec<u32>,
    /// One `[p0, p1, p2]` per assistant turn, in order: prefilled `p0..p1`,
    /// generated `p1..p2`. Consecutive (`p0` is the previous `p2`, the first
    /// is 0), so a trailing non-assistant tail lies past the last `p2`.
    pub requests: Vec<[usize; 3]>,
}

impl Transcript {
    /// Tokens inside the generated spans.
    pub fn generated(&self) -> usize {
        self.requests.iter().map(|r| r[2] - r[1]).sum()
    }
}

/// The ids that delimit turns in a render.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnMarkers {
    pub im_start: u32,
    pub im_end: u32,
    /// The ids after `<|im_start|>` that open an assistant turn
    /// (`assistant\n`).
    pub assistant: Vec<u32>,
}

impl TurnMarkers {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self> {
        let im_start = tokenizer
            .token_id("<|im_start|>")
            .context("the tokenizer has no <|im_start|> token")?;
        let im_end = tokenizer
            .token_id("<|im_end|>")
            .context("the tokenizer has no <|im_end|> token")?;
        let assistant = tokenizer.encode("assistant\n")?;
        ensure!(!assistant.is_empty(), "`assistant\\n` encodes to nothing");
        Ok(Self { im_start, im_end, assistant })
    }
}

/// Renders a recorded chat request (all its messages, the last one usually
/// an assistant turn) as one sequence with each assistant turn a request.
/// `tools` are validated as the server would; `reasoning_effort` applies
/// only with thinking on. The request's own sampling and thinking fields
/// are ignored.
pub fn render_transcript(
    request: ChatRequest,
    tokenizer: &Tokenizer,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Result<Transcript> {
    ensure!(!request.messages.is_empty(), "messages must not be empty");
    // As `prepare_chat`: `tool_choice: "none"` renders no tools.
    let tool_choice_none =
        request.tool_choice.as_ref().is_some_and(|c| c.as_str() == Some("none"));
    let tools = request.tools.filter(|t| !t.is_empty() && !tool_choice_none);
    if let Some(tools) = &tools {
        ToolSchema::from_request(tools)?;
    }
    let turns = request.messages.iter().filter(|m| m.role == "assistant").count();
    let messages = template_messages(request.messages)?;
    let ids = tokenizer
        .encode_chat(&ChatRender {
            messages: &messages,
            tools: tools.as_deref(),
            enable_thinking,
            reasoning_effort: if enable_thinking { reasoning_effort } else { None },
            preserve_thinking: Some(true),
        })
        .context("rendering the chat template")?;
    let transcript = split_turns(ids, &TurnMarkers::from_tokenizer(tokenizer)?)?;
    ensure!(
        transcript.requests.len() == turns,
        "the render has {} assistant turns, the conversation {turns}",
        transcript.requests.len()
    );
    Ok(transcript)
}

/// Cuts the generation prompt off a whole-conversation render (`ids`, which
/// must end in one) and marks each assistant turn before it as a request.
///
/// Only the template writes `<|im_start|>` and `<|im_end|>`
/// ([`Tokenizer::encode_chat`] encodes message text as text), so an
/// assistant turn is an `<|im_start|>` followed by `markers.assistant`, and
/// it ends at the next `<|im_end|>`.
pub fn split_turns(mut ids: Vec<u32>, markers: &TurnMarkers) -> Result<Transcript> {
    let header = markers.assistant.as_slice();
    let starts: Vec<usize> = (0..ids.len())
        .filter(|&i| ids[i] == markers.im_start && ids[i + 1..].starts_with(header))
        .collect();
    let Some((&prompt, turns)) = starts.split_last() else {
        bail!("the render has no assistant header, so no generation prompt");
    };
    ensure!(
        !ids[prompt..].contains(&markers.im_end),
        "the render does not end in a generation prompt"
    );
    let mut requests = Vec::with_capacity(turns.len());
    let mut p0 = 0;
    for &start in turns {
        let p1 = start + 1 + header.len();
        let len = ids[p1..prompt]
            .iter()
            .position(|&id| id == markers.im_end)
            .with_context(|| format!("the assistant turn at {start} never ends"))?;
        let p2 = p1 + len + 1;
        ensure!(
            !ids[p1..p2].contains(&markers.im_start),
            "the assistant turn at {start} contains another turn's start"
        );
        requests.push([p0, p1, p2]);
        p0 = p2;
    }
    ids.truncate(prompt);
    Ok(Transcript { tokens: ids, requests })
}

#[cfg(test)]
#[path = "../../tests/unit/serve/transcript.rs"]
mod tests;
