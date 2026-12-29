use serde_json::{Value, json};

use super::*;

#[test]
fn a_conversation_with_tools_becomes_chat_messages() {
    let body = json!({
        "model": "m",
        "max_tokens": 100,
        "stream": true,
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cch=1"},
            {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},
        ],
        "messages": [
            {"role": "user", "content": "read it"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hm", "signature": "lily"},
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "A"}]},
                {"type": "text", "text": "and?"},
            ]},
            {"role": "system", "content": "reminder"},
        ],
        "tools": [
            {"name": "Read", "description": "d", "input_schema": {"type": "object"}},
            {"type": "web_search_20250305", "name": "web_search"},
        ],
        "thinking": {"type": "disabled"},
        "stop_sequences": ["END"],
        "metadata": {"user_id": "u"},
    });
    let chat = chat_request(body.to_string().as_bytes()).unwrap();
    let messages = chat["messages"].as_array().unwrap();
    let roles: Vec<&str> =
        messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool", "user", "user"]);
    assert_eq!(messages[0]["content"], "Be brief.");
    assert_eq!(messages[2]["reasoning_content"], "hm");
    assert_eq!(
        messages[2]["tool_calls"][0]["function"]["arguments"],
        r#"{"path":"a"}"#
    );
    assert_eq!(messages[3]["content"], "A");
    assert_eq!(chat["tools"].as_array().unwrap().len(), 1);
    assert_eq!(chat["enable_thinking"], false);
    assert_eq!(chat["chat_template_kwargs"]["preserve_thinking"], true);
    assert_eq!(chat["stop"], json!(["END"]));
    assert_eq!(chat["prompt_cache_key"], "u");
    assert_eq!(chat["stream_options"]["include_usage"], true);
}

#[test]
fn errors_counting_and_defaults_follow_the_messages_api() {
    let body = json!({"messages": [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": true,
            "content": "no file"}]},
        {"role": "assistant", "content": "partial"},
    ]});
    let chat = count_request(body.to_string().as_bytes()).unwrap();
    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(messages[0]["content"], "Error: no file");
    assert_eq!(messages.last().unwrap()["role"], "user");
    assert_eq!(chat["enable_thinking"], false);
    let long = refusal(
        "prompt exceeds the server context: 9 prompt tokens, 8 tokens of context",
    );
    assert!(
        long["error"]["message"].as_str().unwrap().starts_with("prompt is too long")
    );
    assert_eq!(long["type"], "error");
}

#[test]
fn content_the_chat_route_cannot_render_is_refused() {
    for content in [
        json!([{"type": "document"}]),
        json!([{"type": "image", "source": {"type": "url", "url": "http://x"}}]),
    ] {
        let body = json!({"max_tokens": 1, "messages": [{"role": "user", "content": content}]});
        assert!(chat_request(body.to_string().as_bytes()).is_err());
    }
}

/// The `(event, data)` pairs of a translated stream.
fn events(bytes: &[u8]) -> Vec<(String, Value)> {
    std::str::from_utf8(bytes)
        .unwrap()
        .split_terminator("\n\n")
        .map(|event| {
            let (name, data) = event.split_once('\n').unwrap();
            let data =
                serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            (name.strip_prefix("event: ").unwrap().to_owned(), data)
        })
        .collect()
}

fn sse(value: Value) -> Vec<u8> {
    format!("data: {value}\n\n").into_bytes()
}

#[test]
fn a_stream_is_translated_block_by_block() {
    let delta = |delta: Value| sse(json!({"id": "c1", "choices": [{"delta": delta}]}));
    let call = json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
        "function": {"name": "Read", "arguments": "{}"}}]});
    let chunks = [
        delta(json!({"role": "assistant", "content": ""})),
        delta(json!({"reasoning_content": "a"})),
        delta(json!({"content": "b"})),
        delta(call),
        sse(json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})),
        sse(
            json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 4}}}),
        ),
        b"data: [DONE]\n\n".to_vec(),
    ];
    let mut reply = Reply::new(10, true);
    let out: Vec<u8> = chunks.iter().flat_map(|chunk| reply.translate(chunk)).collect();
    let events = events(&out);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    assert_eq!(events[8].1["index"], 2);
    assert_eq!(events[8].1["content_block"]["name"], "Read");
    assert_eq!(events[11].1["delta"]["stop_reason"], "tool_use");
    assert_eq!(events[11].1["usage"]["input_tokens"], 6);
    assert_eq!(events[11].1["usage"]["cache_read_input_tokens"], 4);
}

#[test]
fn whole_responses_and_errors_are_translated() {
    let chat = json!({"id": "c1", "model": "m", "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        "choices": [{"finish_reason": "length", "message": {"content": "hi"}}]});
    let mut reply = Reply::new(2, false);
    let message: Value =
        serde_json::from_slice(&reply.translate(chat.to_string().as_bytes())).unwrap();
    assert_eq!(message["type"], "message");
    assert_eq!(message["content"], json!([{"type": "text", "text": "hi"}]));
    assert_eq!(message["stop_reason"], "max_tokens");

    let error = json!({"error": {"message": "boom", "type": "server_error"}});
    let mut reply = Reply::new(2, true);
    let failed = events(&reply.translate(&sse(error)));
    assert_eq!(failed[0].0, "error");
    assert_eq!(failed[0].1["error"]["type"], "api_error");
    assert!(reply.translate(b"data: [DONE]\n\n").is_empty());
}
