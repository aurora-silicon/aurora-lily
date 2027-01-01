use serde_json::{Value, json};

use super::from_slice;
use crate::api::{ChatRequest, CompletionRequest, EmbeddingRequest, template_messages};

fn parse(text: &str) -> serde_json::Result<Value> {
    from_slice(&mut text.as_bytes().to_vec())
}

#[test]
fn half_an_emoji_becomes_the_replacement_character() {
    for (sent, read) in [
        (r#""ok \ud83d""#, "ok \u{fffd}"),
        (r#""\ude00 ok""#, "\u{fffd} ok"),
        (r#""\uD83D\n""#, "\u{fffd}\n"),
        (r#""\ud83dA""#, "\u{fffd}A"),
        (r#""\ud83d\u0041""#, "\u{fffd}A"),
        (r#""\ud83d\ud83d""#, "\u{fffd}\u{fffd}"),
        (r#""\ude00\ud83d""#, "\u{fffd}\u{fffd}"),
        // The pair after a lone half stays whole.
        (r#""\ud83d\ud83d\ude00""#, "\u{fffd}😀"),
        (r#""\ud83d\ude00 \uD83D\uDE00 \ud83d""#, "😀 😀 \u{fffd}"),
    ] {
        assert_eq!(parse(sent).expect(sent), read, "{sent}");
    }
}

#[test]
fn an_escaped_backslash_is_not_the_start_of_an_escape() {
    // The lone half at the end makes the scan run over the rest.
    for (sent, read) in [
        (r#""\\ud83d \ud83d""#, "\\ud83d \u{fffd}"),
        (r#""\\\ud83d""#, "\\\u{fffd}"),
        (r#""\\\\ud83d \ud83d""#, "\\\\ud83d \u{fffd}"),
        (r#""\"\ud83d\"""#, "\"\u{fffd}\""),
    ] {
        assert_eq!(parse(sent).expect(sent), read, "{sent}");
    }
}

#[test]
fn a_document_that_parses_is_left_alone() {
    let sent = r#"{"a": "\ud83d\ude00 \\ud83d 😀"}"#;
    let mut body = sent.as_bytes().to_vec();
    let read: Value = from_slice(&mut body).expect("valid JSON");
    assert_eq!(read, json!({"a": "😀 \\ud83d 😀"}));
    assert_eq!(body, sent.as_bytes());
}

#[test]
fn other_defects_are_still_errors() {
    for sent in [
        "",
        "\\",
        r#"""#,
        r#""\"#,
        r#""\u"#,
        r#""\ud83"#,
        r#""\ud83d"#,
        r#""\ud83d\"#,
        r#""\ud83d\ude0"#,
        r#""\ud83d\ude0g""#,
        r#""\ud83é""#,
        r#"{"a": "\ud83d",}"#,
        r#"{"a": nope}"#,
    ] {
        assert!(parse(sent).is_err(), "{sent}");
    }
    // Where nothing was replaced, the error is the one serde_json gives.
    let sent = r#"{"a": nope}"#;
    assert_eq!(
        parse(sent).unwrap_err().to_string(),
        serde_json::from_str::<Value>(sent).unwrap_err().to_string()
    );
}

/// A conversation as an agent resends it: the cut text is in a tool result,
/// a content part and a tool call's arguments, where it is escaped once more.
#[test]
fn a_chat_with_cut_emojis_in_its_history_goes_on() {
    let mut body = br#"{"messages": [
        {"role": "user", "content": [{"type": "text", "text": "look \ud83d"}]},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1",
            "type": "function", "function": {"name": "write",
            "arguments": "{\"text\": \"a \\ud83d\", \"raw\": \"b \ud83d\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "done \ud83d"},
        {"role": "user", "content": "go on"}
    ]}"#
    .to_vec();
    let request: ChatRequest = from_slice(&mut body).expect("chat request");
    let messages = template_messages(request.messages).expect("template messages");
    assert_eq!(messages[0]["content"], "look \u{fffd}");
    assert_eq!(
        messages[1]["tool_calls"][0]["function"]["arguments"],
        json!({"text": "a \u{fffd}", "raw": "b \u{fffd}"})
    );
    assert_eq!(messages[2]["content"], "done \u{fffd}");
    assert_eq!(messages[3]["content"], "go on");
}

#[test]
fn completion_and_embedding_requests_take_a_cut_emoji() {
    let mut body = br#"{"prompt": "ok \ud83d"}"#.to_vec();
    from_slice::<CompletionRequest>(&mut body).expect("completion request");
    let mut body = br#"{"input": "ok \ud83d"}"#.to_vec();
    from_slice::<EmbeddingRequest>(&mut body).expect("embedding request");
}
