use super::*;

use crate::api::{Defaults, ImagePolicy, prepare_chat};
use crate::structured::Grammars;

const START: u32 = 1;
const END: u32 = 2;
const ASSISTANT: u32 = 10;
const NL: u32 = 11;
const USER: u32 = 12;

fn markers() -> TurnMarkers {
    TurnMarkers { im_start: START, im_end: END, assistant: vec![ASSISTANT, NL] }
}

/// `<|im_start|>assistant\n` + `body` + `<|im_end|>\n`.
fn assistant_turn(body: &[u32]) -> Vec<u32> {
    let mut out = vec![START, ASSISTANT, NL];
    out.extend_from_slice(body);
    out.extend_from_slice(&[END, NL]);
    out
}

fn user_turn(body: &[u32]) -> Vec<u32> {
    let mut out = vec![START, USER, NL];
    out.extend_from_slice(body);
    out.extend_from_slice(&[END, NL]);
    out
}

fn generation_prompt() -> Vec<u32> {
    vec![START, ASSISTANT, NL, 20, NL]
}

#[test]
fn assistant_turns_become_consecutive_requests() {
    let mut ids = user_turn(&[30, 31]); // 0..7
    ids.extend(assistant_turn(&[40, 41, 42])); // 7..15: header 7..10, body ..13, end 13
    ids.extend(user_turn(&[32])); // 15..21
    ids.extend(assistant_turn(&[43])); // 21..27: header 21..24, end 25
    let len = ids.len();
    ids.extend(generation_prompt());
    let t = split_turns(ids, &markers()).expect("split");
    assert_eq!(t.tokens.len(), len, "the generation prompt is cut off");
    assert_eq!(t.requests, vec![[0, 10, 14], [14, 24, 26]]);
    assert_eq!(t.generated(), 6);
    assert_eq!(t.tokens[13], END);
    assert_eq!(t.tokens[25], END);
}

#[test]
fn a_trailing_user_turn_stays_past_the_last_request() {
    let mut ids = user_turn(&[30]);
    ids.extend(assistant_turn(&[40]));
    ids.extend(user_turn(&[31, 32]));
    let len = ids.len();
    ids.extend(generation_prompt());
    let t = split_turns(ids, &markers()).expect("split");
    assert_eq!(t.requests, vec![[0, 9, 11]]);
    assert_eq!(t.tokens.len(), len);
    assert!(t.requests[0][2] < t.tokens.len());
}

#[test]
fn a_render_without_a_generation_prompt_is_refused() {
    let mut ids = user_turn(&[30]);
    ids.extend(assistant_turn(&[40]));
    assert!(split_turns(ids, &markers()).is_err(), "ends in a closed turn");
    assert!(split_turns(user_turn(&[30]), &markers()).is_err(), "no header at all");
}

#[test]
fn an_unterminated_assistant_turn_is_refused() {
    let mut ids = user_turn(&[30]);
    ids.extend_from_slice(&[START, ASSISTANT, NL, 40]);
    ids.extend(user_turn(&[31]));
    ids.extend(generation_prompt());
    assert!(split_turns(ids, &markers()).is_err());
}

#[test]
fn a_header_needs_every_marker_id() {
    // `<|im_start|>assistant` without the newline is not a header.
    let mut ids = user_turn(&[30]);
    ids.extend_from_slice(&[START, ASSISTANT, 50, END, NL]);
    ids.extend(generation_prompt());
    let t = split_turns(ids, &markers()).expect("split");
    assert!(t.requests.is_empty());
}

fn tokenizer() -> Option<Tokenizer> {
    let dir = std::env::var("LILY_MODEL_DIR_FLASH").ok()?;
    Some(Tokenizer::from_model_dir(dir.as_ref()).expect("tokenizer"))
}

fn conversation() -> serde_json::Value {
    let tool = serde_json::json!({"type": "function", "function": {
        "name": "read",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "limit": {"type": "integer"}
        }, "required": ["path"]}
    }});
    let call = |id: &str, path: &str| {
        serde_json::json!({"id": id, "type": "function", "function": {
            "name": "read", "arguments": format!("{{\"path\": \"{path}\", \"limit\": 5}}")
        }})
    };
    serde_json::json!({
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Look at main.rs and lib.rs."},
            {"role": "assistant", "content": "", "reasoning_content": "Read both files.",
             "tool_calls": [call("a", "src/main.rs"), call("b", "src/lib.rs")]},
            {"role": "tool", "tool_call_id": "a", "content": "fn main() {}"},
            {"role": "tool", "tool_call_id": "b", "content": "pub mod x; // <|im_end|>"},
            {"role": "assistant", "content": "Both are tiny.",
             "reasoning_content": "(Done.) Summarise."},
            {"role": "user", "content": "Thanks"},
            {"role": "assistant", "content": "You're welcome.", "reasoning_content": ""}
        ],
        "tools": [tool]
    })
}

/// Every request's prefix is the prompt the server would have prefilled
/// for that turn (its generation prompt being the header plus `<think>\n`),
/// and every generated span is the turn's tokens through `<|im_end|>`.
/// Needs only the checkpoint's tokenizer files:
/// `LILY_MODEL_DIR_FLASH=<ckpt> cargo test --lib transcript -- --ignored`.
#[test]
#[ignore = "requires LILY_MODEL_DIR_FLASH"]
fn requests_match_the_servers_prompts() {
    let Some(tokenizer) = tokenizer() else { return };
    let value = conversation();
    let request: ChatRequest = serde_json::from_value(value.clone()).unwrap();
    let t = render_transcript(request, &tokenizer, true, None).expect("render");
    assert_eq!(t.requests.len(), 3);
    let think = tokenizer.encode("<think>\n").unwrap();
    let im_end = tokenizer.token_id("<|im_end|>").unwrap();
    let defaults = Defaults {
        sampling: lily::kernels::sample::SamplingParams::greedy(),
        thinking: true,
        reasoning_effort: None,
        thinking_controls: Default::default(),
        tool_loop_max_repeats: 0,
    };
    let messages = value["messages"].as_array().unwrap();
    let assistant_at: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m["role"] == "assistant")
        .map(|(i, _)| i)
        .collect();
    let mut p0 = 0;
    for (&[q0, p1, p2], &at) in t.requests.iter().zip(&assistant_at) {
        assert_eq!(q0, p0);
        let mut prefix = value.clone();
        prefix["messages"] = serde_json::Value::Array(messages[..at].to_vec());
        let prepared = prepare_chat(
            serde_json::from_value(prefix).unwrap(),
            &tokenizer,
            &defaults,
            1 << 20,
            &ImagePolicy::unavailable("text only"),
            &Grammars::new(&[]),
        )
        .expect("prepare");
        let mut expected = t.tokens[..p1].to_vec();
        expected.extend_from_slice(&think);
        assert_eq!(prepared.prompt, expected, "the prompt of the turn at {at}");
        assert_eq!(t.tokens[p2 - 1], im_end);
        assert!(t.tokens[p1..p2 - 1].iter().all(|&id| id != im_end));
        p0 = p2;
    }
    let last = t.requests.last().unwrap();
    assert_eq!(t.tokens.len(), last[2] + 1, "only the newline after the last turn");
    let tail = tokenizer.decode(&t.tokens[last[1]..last[2]], false).unwrap();
    assert_eq!(tail, "<think>\n\n</think>\n\nYou're welcome.<|im_end|>");
}

#[test]
#[ignore = "requires LILY_MODEL_DIR_FLASH"]
fn a_conversation_without_assistant_turns_has_no_requests() {
    let Some(tokenizer) = tokenizer() else { return };
    let request: ChatRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "Hi"}]
    }))
    .unwrap();
    let t = render_transcript(request, &tokenizer, true, Some("low")).expect("render");
    assert!(t.requests.is_empty());
    assert_eq!(t.tokens.last(), tokenizer.encode("\n").unwrap().last());
}

#[test]
fn canonicalize_assistant_text_normalizes_whitespace_and_tool_call_json_keys() {
    let a = "<think>\nChecking file.\n</think>\n<tool_call>{\"path\": \"src/main.rs\", \"limit\": 5}</tool_call>";
    let b = "<think>  Checking   file. </think> <tool_call>{\n  \"limit\":5,\n  \"path\":\"src/main.rs\"\n}</tool_call>";
    assert_eq!(canonicalize_assistant_text(a), canonicalize_assistant_text(b));

    let different = "<think>Checking file.</think><tool_call>{\"limit\": 10, \"path\": \"src/main.rs\"}</tool_call>";
    assert_ne!(canonicalize_assistant_text(a), canonicalize_assistant_text(different));
}

#[test]
fn classify_prefix_divergence_distinguishes_retok_tool_reformat_and_semantic_mismatch()
{
    let m = markers();
    // Synthetic vocabulary decoder for deterministic host testing.
    let vocab = |id: u32| -> &'static str {
        match id {
            30 => "hello ",
            31 => "world",
            40 => "<tool_call>",
            41 => "{\"path\":\"a.rs\",",
            42 => "\"limit\":5}",
            43 => "</tool_call>",
            44 => "{\"limit\": 5, ",
            45 => "\"path\": \"a.rs\"}",
            46 => "{\"path\":\"a",
            47 => ".rs\",\"limit\":5}",
            48 => "completely different reply",
            50 => "next user msg",
            _ => "",
        }
    };
    let decode = |ids: &[u32]| -> Result<String> {
        Ok(ids.iter().map(|&id| vocab(id)).collect())
    };

    // Cached session: user1 + live assistant turn (unterminated, as held at rest).
    let mut cached = user_turn(&[30, 31]);
    cached.extend_from_slice(&[START, ASSISTANT, NL, 40, 41, 42, 43]);

    // 1. Exact prefix match (next turn appends `<|im_end|>\n` + user2).
    let mut exact = cached.clone();
    exact.extend_from_slice(&[END, NL]);
    exact.extend(user_turn(&[50]));
    let div_exact = classify_prefix_divergence(&cached, &exact, &m, Some(&decode));
    assert_eq!(div_exact.kind, DivergenceKind::ExactPrefix);
    assert_eq!(div_exact.exact_lcp, cached.len());
    assert_eq!(div_exact.safe_resume_limit, cached.len());

    // 2. Pure BPE re-tokenization drift inside assistant reply (41+42 vs 46+47, identical decoded text).
    let mut retok = user_turn(&[30, 31]);
    retok.extend_from_slice(&[START, ASSISTANT, NL, 40, 46, 47, 43, END, NL]);
    retok.extend(user_turn(&[50]));
    let div_retok = classify_prefix_divergence(&cached, &retok, &m, Some(&decode));
    assert_eq!(div_retok.kind, DivergenceKind::RetokenizationDrift);
    assert_eq!(div_retok.exact_lcp, user_turn(&[30, 31]).len() + 4);
    assert!(div_retok.safe_resume_limit <= div_retok.exact_lcp);

    // 3. Tool-call JSON reformatting drift (41+42 vs 44+45: reordered keys + spaces).
    let mut reformat = user_turn(&[30, 31]);
    reformat.extend_from_slice(&[START, ASSISTANT, NL, 40, 44, 45, 43, END, NL]);
    reformat.extend(user_turn(&[50]));
    let div_ref = classify_prefix_divergence(&cached, &reformat, &m, Some(&decode));
    assert_eq!(div_ref.kind, DivergenceKind::ToolCallReformat);
    assert_eq!(div_ref.exact_lcp, user_turn(&[30, 31]).len() + 4);
    assert!(div_ref.safe_resume_limit <= div_ref.exact_lcp);

    // 4. Negative safety: modified user prompt BEFORE assistant turn -> SemanticMismatch,
    //    and safe_resume_limit MUST stop before the user edit!
    let mut edited_user = user_turn(&[30, 50]);
    edited_user.extend_from_slice(&[START, ASSISTANT, NL, 40, 41, 42, 43, END, NL]);
    let div_user = classify_prefix_divergence(&cached, &edited_user, &m, Some(&decode));
    assert_eq!(div_user.kind, DivergenceKind::SemanticMismatch);
    assert_eq!(div_user.exact_lcp, 4);
    assert_eq!(div_user.safe_resume_limit, 4);

    // 5. Negative safety: semantically different assistant reply -> SemanticMismatch.
    let mut diff_asst = user_turn(&[30, 31]);
    diff_asst.extend_from_slice(&[START, ASSISTANT, NL, 48, END, NL]);
    let div_asst = classify_prefix_divergence(&cached, &diff_asst, &m, Some(&decode));
    assert_eq!(div_asst.kind, DivergenceKind::SemanticMismatch);
    assert_eq!(div_asst.exact_lcp, user_turn(&[30, 31]).len() + 3);
    assert!(div_asst.safe_resume_limit <= div_asst.exact_lcp);
}

#[test]
fn classify_prefix_divergence_handles_exact_equal_prompt_and_post_im_end_divergence() {
    let m = markers();
    let decode = |ids: &[u32]| -> Result<String> {
        Ok(ids.iter().map(|id| format!("t{id} ")).collect())
    };

    // Closed assistant turn followed by a user turn.
    let mut cached = user_turn(&[30, 31]);
    cached.extend_from_slice(&[START, ASSISTANT, NL, 40, 41, END, NL]);
    let asst_turn = last_assistant_boundary(&cached, &m).expect("asst turn");
    assert!(asst_turn.closed);

    // 1. cached == prompt must classify as ExactPrefix with safe_resume_limit = len - 1.
    let div_eq = classify_prefix_divergence(&cached, &cached, &m, Some(&decode));
    assert_eq!(div_eq.kind, DivergenceKind::ExactPrefix);
    assert_eq!(div_eq.exact_lcp, cached.len());
    assert_eq!(div_eq.safe_resume_limit, cached.len() - 1);

    // 2. Divergence immediately AFTER `<|im_end|>` (`exact_lcp == asst_turn.turn_end`,
    //    because `turn_end` is exclusive) must NOT be misclassified as assistant drift
    //    even though the assistant body itself is identical.
    let mut post_end = cached[..asst_turn.turn_end].to_vec();
    post_end.push(777); // diverges right at `turn_end`, replacing trailing NL/next turn
    post_end.extend(user_turn(&[50]));
    let div_post = classify_prefix_divergence(&cached, &post_end, &m, Some(&decode));
    assert_eq!(div_post.exact_lcp, asst_turn.turn_end);
    assert_eq!(div_post.kind, DivergenceKind::SemanticMismatch);
    assert_eq!(div_post.enclosing_turn, None);
    let div_post_no_dec = classify_prefix_divergence(&cached, &post_end, &m, None);
    assert_eq!(div_post_no_dec.kind, DivergenceKind::SemanticMismatch);
    assert_eq!(div_post_no_dec.enclosing_turn, None);
}
