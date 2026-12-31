//! `POST /v1/messages`, the Anthropic Messages API, so that clients that
//! speak only that protocol (Claude Code among them) connect to lily without
//! a translating proxy.
//!
//! It is a translation on both sides of the chat route: [`chat_request`]
//! turns a request into the `/v1/chat/completions` body that
//! [`super::api::prepare_chat`] already validates and renders, and
//! [`Reply`] turns what the engine writes for it back into a message or a
//! message event stream. The engine does not know which route a request came
//! from, so both get the same sessions, speculation and limits
//! (docs/server.md, "Anthropic Messages").

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

/// The signature of the thinking blocks lily returns. Clients send it back
/// with the block; lily signs nothing and does not check it.
const SIGNATURE: &str = "lily";

/// Claude Code's per-request attribution line. It can change between
/// requests, which at the start of the prompt would defeat the session cache.
const ATTRIBUTION: &str = "x-anthropic-billing-header:";

fn kind_of(block: &Value) -> &str {
    block.get("type").and_then(Value::as_str).unwrap_or("")
}

/// A string, or an array of content blocks as a string is one text block.
fn blocks(content: &Value) -> Result<Vec<Value>> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(vec![json!({"type": "text", "text": text})]),
        Value::Array(blocks) => Ok(blocks.clone()),
        _ => bail!("content must be a string or an array of blocks"),
    }
}

/// An image block as the chat route's `image_url` part.
fn image_part(block: &Value) -> Result<Value> {
    let source = &block["source"];
    let (Some("base64"), Some(media), Some(data)) = (
        source["type"].as_str(),
        source["media_type"].as_str(),
        source["data"].as_str(),
    ) else {
        bail!("images must have a base64 source; the server never fetches URLs");
    };
    let url = format!("data:{media};base64,{data}");
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

fn text_of(content: &Value) -> Result<String> {
    let mut text = String::new();
    for block in blocks(content)? {
        match kind_of(&block) {
            "text" => text.push_str(block["text"].as_str().unwrap_or("")),
            other => bail!("unsupported content block {other:?}"),
        }
    }
    Ok(text)
}

/// A user turn: its tool results become `tool` messages, in order and first,
/// and everything else one user message after them. An image inside a tool
/// result moves to that user message, the only place the chat route takes
/// images.
fn user_turn(content: &Value, messages: &mut Vec<Value>) -> Result<()> {
    let mut parts = Vec::new();
    let mut results = 0;
    for block in blocks(content)? {
        match kind_of(&block) {
            "text" => parts.push(json!({"type": "text", "text": block["text"]})),
            "image" => parts.push(image_part(&block)?),
            "tool_result" => {
                let failed = block["is_error"] == true;
                let mut text = String::from(if failed { "Error: " } else { "" });
                for inner in blocks(&block["content"])? {
                    match kind_of(&inner) {
                        "text" => text.push_str(inner["text"].as_str().unwrap_or("")),
                        "image" => parts.push(image_part(&inner)?),
                        // Claude Code's deferred tool names; nothing to show.
                        "tool_reference" => {}
                        other => bail!("unsupported tool result block {other:?}"),
                    }
                }
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": text,
                }));
                results += 1;
            }
            other => bail!("unsupported content block {other:?}"),
        }
    }
    if !parts.is_empty() || results == 0 {
        messages.push(json!({"role": "user", "content": parts}));
    }
    Ok(())
}

fn assistant_turn(content: &Value, messages: &mut Vec<Value>) -> Result<()> {
    let (mut text, mut reasoning, mut calls) =
        (String::new(), String::new(), Vec::new());
    for block in blocks(content)? {
        match kind_of(&block) {
            "text" => text.push_str(block["text"].as_str().unwrap_or("")),
            "thinking" => reasoning.push_str(block["thinking"].as_str().unwrap_or("")),
            "redacted_thinking" => {}
            "tool_use" => calls.push(json!({
                "id": block["id"],
                "type": "function",
                "function": {"name": block["name"], "arguments": block["input"].to_string()},
            })),
            other => bail!("unsupported content block {other:?}"),
        }
    }
    let mut message = json!({"role": "assistant", "content": text});
    if !reasoning.is_empty() {
        message["reasoning_content"] = reasoning.into();
    }
    if !calls.is_empty() {
        message["tool_calls"] = calls.into();
    }
    messages.push(message);
    Ok(())
}

/// The `/v1/chat/completions` body for a `/v1/messages` body. Fields lily
/// has no use for (`cache_control`, `context_management`, …) are ignored;
/// content it cannot render is refused.
pub fn chat_request(body: &[u8]) -> Result<Value> {
    let request: Value = serde_json::from_slice(body).context("invalid JSON")?;
    let turns = request["messages"].as_array().context("messages must be an array")?;
    let mut messages = Vec::new();

    let mut system = String::new();
    for block in blocks(&request["system"])? {
        if kind_of(&block) != "text" {
            bail!("unsupported system content block {:?}", kind_of(&block));
        }
        let text = block["text"].as_str().unwrap_or("");
        if !text.starts_with(ATTRIBUTION) {
            if !system.is_empty() {
                system.push('\n');
            }
            system.push_str(text);
        }
    }
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }

    for (index, turn) in turns.iter().enumerate() {
        let content = &turn["content"];
        match turn["role"].as_str() {
            Some("user") => user_turn(content, &mut messages),
            Some("assistant") => assistant_turn(content, &mut messages),
            // A system message amid the conversation: chat templates take a
            // system message only at the start.
            Some("system") => text_of(content).map(|text| {
                messages.push(json!({"role": "user", "content": text}));
            }),
            other => bail!("unsupported role {other:?}"),
        }
        .with_context(|| format!("message {index}"))?;
    }

    let mut chat = Map::new();
    chat.insert("messages".into(), messages.into());
    for (from, to) in [
        ("model", "model"),
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stop_sequences", "stop"),
    ] {
        if !request[from].is_null() {
            chat.insert(to.into(), request[from].clone());
        }
    }
    let stream = request["stream"].as_bool().unwrap_or(false);
    chat.insert("stream".into(), stream.into());
    if stream {
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }
    // Server tools (web search and the like) carry no schema and cannot run here.
    let tools: Vec<Value> = request["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|tool| tool["input_schema"].is_object())
        .map(|tool| {
            json!({"type": "function", "function": {
                "name": tool["name"],
                "description": tool["description"].as_str().unwrap_or(""),
                "parameters": tool["input_schema"],
            }})
        })
        .collect();
    if !tools.is_empty() {
        chat.insert("tools".into(), tools.into());
    }
    if request["tool_choice"]["type"] == "none" {
        chat.insert("tool_choice".into(), "none".into());
    }
    // The Messages API thinks only when asked to.
    let thinks = request["thinking"]["type"].as_str().is_some_and(|t| t != "disabled");
    chat.insert("enable_thinking".into(), thinks.into());
    // Clients return earlier thinking blocks; rendering them keeps the prompt
    // a prefix of the next one, which the session cache needs.
    chat.insert("chat_template_kwargs".into(), json!({"preserve_thinking": true}));
    if let Some(user) = request["metadata"]["user_id"].as_str() {
        chat.insert("prompt_cache_key".into(), user.into());
    }
    Ok(Value::Object(chat))
}

/// The body for `count_tokens`, which also takes a conversation that ends in
/// an assistant turn: the chat route renders only one that awaits a reply.
pub fn count_request(body: &[u8]) -> Result<Value> {
    let mut chat = chat_request(body)?;
    chat["stream"] = false.into();
    if let Some(object) = chat.as_object_mut() {
        object.remove("stream_options");
        object.remove("max_tokens");
    }
    let messages = chat["messages"].as_array_mut().context("no messages")?;
    if messages.last().is_some_and(|m| m["role"] == "assistant") {
        messages.push(json!({"role": "user", "content": ""}));
    }
    Ok(chat)
}

/// A refused request's body. Clients compact a conversation on an error that
/// says "prompt is too long".
pub fn refusal(why: &str) -> Value {
    let message = if why.contains("prompt exceeds the") {
        format!("prompt is too long: {why}")
    } else {
        why.to_owned()
    };
    json!({"type": "error", "error": {"type": "invalid_request_error", "message": message}})
}

/// The content block a stream has open.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
    ToolUse,
}

/// Turns one request's chat response into a Messages response, piece by
/// piece as the engine writes it.
pub struct Reply {
    /// The prompt's tokens, for the stream's first event; the final counts,
    /// with what the cache answered, come with the engine's usage.
    prompt_tokens: usize,
    stream: bool,
    open: Option<Block>,
    /// Content blocks started so far.
    blocks: usize,
    stop_reason: &'static str,
    usage: Value,
    ended: bool,
}

fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

fn usage(chat: &Value) -> Value {
    let cached = chat["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    let prompt = chat["prompt_tokens"].as_u64().unwrap_or(0);
    json!({
        "input_tokens": prompt.saturating_sub(cached),
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": 0,
        "output_tokens": chat["completion_tokens"].as_u64().unwrap_or(0),
    })
}

fn message_id(chat: &Value) -> String {
    format!("msg_{}", chat["id"].as_str().unwrap_or(""))
}

fn error_body(chat: &Value) -> Value {
    let kind = match chat["error"]["type"].as_str() {
        Some("invalid_request_error") => "invalid_request_error",
        _ => "api_error",
    };
    let mut body = refusal(chat["error"]["message"].as_str().unwrap_or("error"));
    body["error"]["type"] = kind.into();
    body
}

fn event(out: &mut Vec<u8>, kind: &str, mut data: Value) {
    data["type"] = kind.into();
    out.extend_from_slice(format!("event: {kind}\ndata: {data}\n\n").as_bytes());
}

/// A whole chat response (or error body) as a message.
fn message(chat: &Value) -> Value {
    if !chat["error"].is_null() {
        return error_body(chat);
    }
    let choice = &chat["choices"][0];
    let said = &choice["message"];
    let mut content = Vec::new();
    if let Some(thinking) =
        said["reasoning_content"].as_str().filter(|thinking| !thinking.is_empty())
    {
        content.push(
            json!({"type": "thinking", "thinking": thinking, "signature": SIGNATURE}),
        );
    }
    if let Some(text) = said["content"].as_str().filter(|text| !text.is_empty()) {
        content.push(json!({"type": "text", "text": text}));
    }
    for call in said["tool_calls"].as_array().into_iter().flatten() {
        let arguments = call["function"]["arguments"].as_str().unwrap_or("{}");
        let input = serde_json::from_str::<Value>(arguments)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        content.push(json!({
            "type": "tool_use",
            "id": call["id"],
            "name": call["function"]["name"],
            "input": input,
        }));
    }
    json!({
        "id": message_id(chat),
        "type": "message",
        "role": "assistant",
        "model": chat["model"],
        "content": content,
        "stop_reason": stop_reason(choice["finish_reason"].as_str().unwrap_or("stop")),
        "stop_sequence": null,
        "usage": usage(&chat["usage"]),
    })
}

impl Reply {
    pub fn new(prompt_tokens: usize, stream: bool) -> Self {
        Self {
            prompt_tokens,
            stream,
            open: None,
            blocks: 0,
            stop_reason: "end_turn",
            usage: json!({"output_tokens": 0}),
            ended: false,
        }
    }

    /// What to send the client for `body`, one write of the engine's: a
    /// `data:` event of a stream, or a whole JSON body. May be empty.
    pub fn translate(&mut self, body: &[u8]) -> Vec<u8> {
        let Some(data) = body.strip_prefix(b"data: ") else {
            // Not an event: a whole response, or an error before the stream.
            let chat: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
            return message(&chat).to_string().into_bytes();
        };
        debug_assert!(self.stream);
        let mut out = Vec::new();
        if data.trim_ascii() == b"[DONE]" {
            self.finish(&mut out);
            return out;
        }
        let chat: Value = serde_json::from_slice(data).unwrap_or(Value::Null);
        if !chat["error"].is_null() {
            event(&mut out, "error", error_body(&chat));
            self.ended = true;
            return out;
        }
        if !chat["usage"].is_null() {
            self.usage = usage(&chat["usage"]);
        }
        let choice = &chat["choices"][0];
        let delta = &choice["delta"];
        if delta["role"].is_string() {
            event(
                &mut out,
                "message_start",
                json!({"message": {
                    "id": message_id(&chat),
                    "type": "message",
                    "role": "assistant",
                    "model": chat["model"],
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": self.prompt_tokens, "output_tokens": 0},
                }}),
            );
        }
        if let Some(piece) =
            delta["reasoning_content"].as_str().filter(|piece| !piece.is_empty())
        {
            self.open(
                &mut out,
                Block::Thinking,
                json!({"type": "thinking", "thinking": "", "signature": ""}),
            );
            self.delta(&mut out, json!({"type": "thinking_delta", "thinking": piece}));
        }
        if let Some(piece) = delta["content"].as_str().filter(|piece| !piece.is_empty())
        {
            self.open(&mut out, Block::Text, json!({"type": "text", "text": ""}));
            self.delta(&mut out, json!({"type": "text_delta", "text": piece}));
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let function = &call["function"];
            // A call's first delta names it; any later one only extends it.
            if let Some(name) =
                function["name"].as_str().filter(|name| !name.is_empty())
            {
                self.close(&mut out);
                let block = json!({"type": "tool_use", "id": call["id"], "name": name, "input": {}});
                self.open(&mut out, Block::ToolUse, block);
            }
            if self.open == Some(Block::ToolUse)
                && let Some(arguments) = function["arguments"].as_str()
            {
                self.delta(
                    &mut out,
                    json!({"type": "input_json_delta", "partial_json": arguments}),
                );
            }
        }
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.stop_reason = stop_reason(finish);
        }
        out
    }

    fn open(&mut self, out: &mut Vec<u8>, kind: Block, block: Value) {
        if self.open == Some(kind) {
            return;
        }
        self.close(out);
        event(
            out,
            "content_block_start",
            json!({"index": self.blocks, "content_block": block}),
        );
        self.open = Some(kind);
        self.blocks += 1;
    }

    fn delta(&self, out: &mut Vec<u8>, delta: Value) {
        let index = self.blocks.saturating_sub(1);
        event(out, "content_block_delta", json!({"index": index, "delta": delta}));
    }

    fn close(&mut self, out: &mut Vec<u8>) {
        if self.open == Some(Block::Thinking) {
            self.delta(out, json!({"type": "signature_delta", "signature": SIGNATURE}));
        }
        if self.open.take().is_some() {
            let index = self.blocks.saturating_sub(1);
            event(out, "content_block_stop", json!({"index": index}));
        }
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        if self.ended {
            return;
        }
        self.ended = true;
        self.close(out);
        let delta = json!({"stop_reason": self.stop_reason, "stop_sequence": null});
        event(out, "message_delta", json!({"delta": delta, "usage": self.usage}));
        event(out, "message_stop", json!({}));
    }
}

#[cfg(test)]
#[path = "../tests/unit/serve/anthropic.rs"]
mod tests;
