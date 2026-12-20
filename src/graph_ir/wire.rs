//! Local-model self-wiring loop (`lily wire`).
//!
//! Summarizes an arbitrary MLX safetensors checkpoint via [`crate::graph_ir::inspect`],
//! prompts an OpenAI-compatible local LLM server (or any [`GraphSynthesizer`])
//! to emit a [`ModelGraphSpec`], runs strict static verification
//! ([`crate::graph_ir::validate`]), feeds exact repair diagnostics back until
//! validation passes, runs [`crate::graph_ir::optimize`], and saves
//! `lily-graph.json`.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::graph_ir::inspect::summarize_checkpoint;
use crate::graph_ir::optimize::{OptimizationReport, optimize_spec_with_report};
use crate::graph_ir::spec::{ModelGraphSpec, SCHEMA_VERSION, example_llama_spec};
use crate::graph_ir::validate::{ValidatedGraph, validate_spec};
use crate::safetensors::Checkpoint;

/// One chat message exchanged with a [`GraphSynthesizer`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

impl ChatMsg {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: "system".into(), content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".into(), content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: content.into() }
    }
}

/// Abstract backend that drafts and repairs a JSON [`ModelGraphSpec`].
pub trait GraphSynthesizer {
    fn generate(&mut self, messages: &[ChatMsg]) -> Result<String>;
}

/// Pure-stdlib HTTP/1.1 client for OpenAI-compatible `/v1/chat/completions`
/// endpoints (e.g. a running Lily server at `http://127.0.0.1:8000/v1/chat/completions`).
pub struct OpenAiHttpSynthesizer {
    url: String,
    model: Option<String>,
    api_key: Option<String>,
    timeout: Duration,
    temperature: f32,
    max_tokens: usize,
}

impl OpenAiHttpSynthesizer {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            model: None,
            api_key: None,
            timeout: Duration::from_secs(180),
            temperature: 0.0,
            max_tokens: 4096,
        }
    }

    pub fn with_model(mut self, model: Option<String>) -> Self {
        self.model = model;
        self
    }

    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key;
        self
    }
}

impl GraphSynthesizer for OpenAiHttpSynthesizer {
    fn generate(&mut self, messages: &[ChatMsg]) -> Result<String> {
        let (host_port, host_header, path) = parse_http_url(&self.url)?;
        let mut body_obj = json!({
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": false,
        });
        if let Some(ref model) = self.model
            && let Some(map) = body_obj.as_object_mut()
        {
            map.insert("model".into(), Value::String(model.clone()));
        }
        let body =
            serde_json::to_vec(&body_obj).context("encoding chat request JSON")?;

        let mut req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {host_header}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n",
            body.len()
        );
        if let Some(ref key) = self.api_key {
            let is_loopback = host_header.starts_with("127.0.0.1")
                || host_header.starts_with("localhost")
                || host_header.starts_with("[::1]");
            if !is_loopback {
                eprintln!(
                    "warning: sending wire API key over unencrypted http:// to {host_header}"
                );
            }
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req.push_str("\r\n");

        let mut stream = TcpStream::connect(&host_port).with_context(|| {
            format!("connecting to wire synthesizer at {host_port}")
        })?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));
        stream.write_all(req.as_bytes()).context("writing HTTP headers")?;
        stream.write_all(&body).context("writing HTTP body")?;
        stream.flush().context("flushing HTTP request")?;

        const MAX_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;
        let mut raw = Vec::new();
        stream
            .take(MAX_RESPONSE_BYTES + 1)
            .read_to_end(&mut raw)
            .context("reading HTTP response")?;
        ensure!(
            (raw.len() as u64) <= MAX_RESPONSE_BYTES,
            "wire synthesizer response exceeded {MAX_RESPONSE_BYTES} bytes"
        );
        let (status, resp_body) = parse_http_response(&raw)?;
        ensure!(
            (200..300).contains(&status),
            "wire synthesizer returned HTTP {status}: {}",
            String::from_utf8_lossy(&resp_body)
        );
        let parsed: Value = serde_json::from_slice(&resp_body)
            .context("parsing OpenAI JSON response")?;
        parsed
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::to_string)
            .context("OpenAI response missing choices[0].message.content")
    }
}

/// Options controlling [`auto_wire_with_options`].
#[derive(Clone, Debug)]
pub struct WireOptions {
    pub max_rounds: usize,
    /// Destination path for the optimized graph JSON. Defaults to
    /// `<model_dir>/lily-graph.json`.
    pub out_path: Option<PathBuf>,
}

impl Default for WireOptions {
    fn default() -> Self {
        Self { max_rounds: 5, out_path: None }
    }
}

/// Successful result of [`auto_wire`] / [`auto_wire_with_options`].
#[derive(Clone, Debug)]
pub struct WireOutcome {
    pub spec: ModelGraphSpec,
    pub optimized_spec: ModelGraphSpec,
    pub validated: ValidatedGraph,
    pub optimization: OptimizationReport,
    pub rounds_used: usize,
    pub output_path: PathBuf,
}

/// Runs the closed-loop self-wiring workflow with default options, writing
/// `<model_dir>/lily-graph.json`.
pub fn auto_wire(
    model_dir: &Path,
    synth: &mut dyn GraphSynthesizer,
    max_rounds: usize,
) -> Result<WireOutcome> {
    auto_wire_with_options(
        model_dir,
        synth,
        WireOptions { max_rounds: max_rounds.max(1), out_path: None },
    )
}

/// Runs the closed-loop self-wiring workflow with explicit [`WireOptions`].
pub fn auto_wire_with_options(
    model_dir: &Path,
    synth: &mut dyn GraphSynthesizer,
    opts: WireOptions,
) -> Result<WireOutcome> {
    ensure!(opts.max_rounds > 0, "max_rounds must be >= 1");
    let summary = summarize_checkpoint(model_dir)?;
    let ckpt = Checkpoint::open(model_dir)?;

    let mut messages = vec![
        ChatMsg::system(build_system_prompt()),
        ChatMsg::user(build_user_prompt(&summary.to_compact_text())),
    ];

    let mut last_error = String::new();
    for round in 1..=opts.max_rounds {
        let reply = synth
            .generate(&messages)
            .with_context(|| format!("wire round {round} generation failed"))?;

        let json_slice = match extract_json_block(&reply) {
            Ok(s) => s,
            Err(err) => {
                last_error = format!("JSON extraction error: {err}");
                messages.push(ChatMsg::assistant(reply));
                messages.push(ChatMsg::user(format!(
                    "{last_error}\nReply with ONLY a valid JSON ModelGraphSpec object (schema_version = {SCHEMA_VERSION})."
                )));
                continue;
            }
        };

        let spec: ModelGraphSpec = match serde_json::from_str(json_slice) {
            Ok(s) => s,
            Err(err) => {
                last_error = format!("JSON parse error: {err}");
                messages.push(ChatMsg::assistant(reply));
                messages.push(ChatMsg::user(format!(
                    "{last_error}\nFix the JSON syntax/fields and reply with ONLY a valid ModelGraphSpec object."
                )));
                continue;
            }
        };

        match validate_spec(&spec, &ckpt) {
            Ok(validated) => {
                let (optimized_spec, optimization) =
                    optimize_spec_with_report(&validated.spec, &ckpt);
                let output_path =
                    opts.out_path.unwrap_or_else(|| model_dir.join("lily-graph.json"));
                let serialized = serde_json::to_string_pretty(&optimized_spec)
                    .context("serializing optimized ModelGraphSpec")?;
                let file_name = output_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("lily-graph.json");
                let tmp_path = output_path
                    .with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
                std::fs::write(&tmp_path, serialized)
                    .with_context(|| format!("writing {}", tmp_path.display()))?;
                if let Err(err) = std::fs::rename(&tmp_path, &output_path) {
                    let _ = std::fs::remove_file(&tmp_path);
                    return Err(err).with_context(|| {
                        format!(
                            "renaming {} to {}",
                            tmp_path.display(),
                            output_path.display()
                        )
                    });
                }
                return Ok(WireOutcome {
                    spec,
                    optimized_spec,
                    validated,
                    optimization,
                    rounds_used: round,
                    output_path,
                });
            }
            Err(report) => {
                last_error = report.to_repair_prompt();
                messages.push(ChatMsg::assistant(reply));
                messages.push(ChatMsg::user(last_error.clone()));
            }
        }
    }

    bail!(
        "auto-wire failed to produce a valid ModelGraphSpec in {} round(s). Last error:\n{last_error}",
        opts.max_rounds
    )
}

/// Extracts a JSON object from an assistant reply (handling optional markdown
/// code fences and surrounding prose).
pub fn extract_json_block(text: &str) -> Result<&str> {
    let trimmed = text.trim();
    if let Some(fence_start) = trimmed.find("```json") {
        let after = &trimmed[fence_start + "```json".len()..];
        if let Some(fence_end) = after.find("```") {
            let candidate = after[..fence_end].trim();
            if candidate.starts_with('{') {
                return Ok(candidate);
            }
        }
    }
    if let Some(fence_start) = trimmed.find("```") {
        let after = &trimmed[fence_start + "```".len()..];
        if let Some(fence_end) = after.find("```") {
            let candidate = after[..fence_end].trim();
            if candidate.starts_with('{') {
                return Ok(candidate);
            }
        }
    }

    // Fall back to balanced outer `{ ... }` scan respecting JSON strings.
    let start = trimmed.find('{').context("no '{' found in assistant reply")?;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (rel, ch) in trimmed[start..].char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Ok(&trimmed[start..=start + rel]);
                    }
                }
                _ => {}
            }
        }
    }
    bail!("unterminated JSON object in assistant reply")
}

fn build_system_prompt() -> String {
    let example = serde_json::to_string(&example_llama_spec()).unwrap_or_default();
    format!(
        "You wire transformer checkpoints for Lily's declarative graph engine.\n\
         Output ONLY a single JSON object matching ModelGraphSpec (schema_version = {SCHEMA_VERSION}).\n\
         Rules:\n\
         - Every checkpoint tensor must be consumed by an op or matched by skip_prefixes.\n\
         - Layer templates start with residual activation \"x\" (width dims.hidden_size) and must leave \"x\" at dims.hidden_size.\n\
         - Use {{layer}} placeholders in per-layer tensor paths.\n\
         - Allowed op tags: rms_norm, linear, rope, qk_norm, gqa_attention, silu_mul, gelu_mul, add, scale, moe_block.\n\
         - For linear weights (MLX affine or BF16), give the base path without .weight/.scales/.biases.\n\
         - For norm weights, give the full tensor name (e.g. model.layers.{{layer}}.input_layernorm.weight).\n\
         Example:\n{example}"
    )
}

fn build_user_prompt(checkpoint_summary: &str) -> String {
    format!(
        "Produce a valid ModelGraphSpec JSON for this checkpoint:\n\n{checkpoint_summary}"
    )
}

fn parse_http_url(url: &str) -> Result<(String, String, String)> {
    let rest = url.strip_prefix("http://").with_context(|| {
        format!("unsupported URL scheme in {url:?} (only http:// is supported)")
    })?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/chat/completions"),
    };
    ensure!(!authority.is_empty(), "missing host in URL {url:?}");
    let host_port = if let Some(bracket_end) = authority.rfind(']') {
        // IPv6 literal, e.g. "[::1]:8000" or "[::1]".
        if authority[bracket_end + 1..].starts_with(':') {
            authority.to_string()
        } else {
            format!("{authority}:80")
        }
    } else if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok((host_port, authority.to_string(), path.to_string()))
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, Vec<u8>)> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("malformed HTTP response: missing header terminator")?;
    let header_text =
        std::str::from_utf8(&raw[..sep]).context("HTTP headers are not valid UTF-8")?;
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().context("empty HTTP status line")?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .context("missing HTTP status code")?
        .parse()
        .context("invalid HTTP status code")?;
    let chunked = lines.any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let body_raw = &raw[sep + 4..];
    let body = if chunked { decode_chunked(body_raw)? } else { body_raw.to_vec() };
    Ok((status, body))
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else {
            bail!("truncated chunked HTTP response");
        };
        let size_str = std::str::from_utf8(&data[..crlf])
            .context("invalid chunk size encoding")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .with_context(|| format!("invalid hex chunk size {size_str:?}"))?;
        data = &data[crlf + 2..];
        if size == 0 {
            break;
        }
        let need = size.checked_add(2).context("HTTP chunk size overflow")?;
        ensure!(data.len() >= need, "truncated HTTP chunk payload");
        out.extend_from_slice(&data[..size]);
        data = &data[need..];
    }
    Ok(out)
}
