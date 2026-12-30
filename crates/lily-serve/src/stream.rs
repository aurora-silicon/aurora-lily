//! Turns drawn token ids into API events: incremental detokenization that
//! respects UTF-8 boundaries, the `<think>` reasoning split, `<tool_call>`
//! blocks, and client stop strings.

use anyhow::Result;

use super::tool_loop::ToolLoopGuard;
use super::tools::{
    ParsedToolCall, ToolGrammar, ToolSchema, parse_tool_calls_as, resolve_atem_tool,
};
use lily::thinking::ReasoningScan;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Reasoning,
    Content,
    /// Inside `<tool_call>`, collecting the block.
    ToolBlock,
}

/// How the parser starts, decided by the prompt's shape.
pub struct ParserConfig {
    /// The prompt ended with an open `<think>` tag.
    pub thinking_open: bool,
    /// Tools offered in the request; `None` disables tool-call parsing.
    pub tools: Option<Vec<ToolSchema>>,
    pub stop_strings: Vec<String>,
    /// Raw text completions: no reasoning or tool parsing at all.
    pub raw: bool,
    /// A `<tool_call>` at a line start inside the reasoning block ends the
    /// block (with tools offered), as vLLM's Qwen3 reasoning parser has it:
    /// the safety net behind the decode-time rule
    /// ([`lily::thinking`]), which normally inserts the `</think>` first.
    pub tool_call_ends_thinking: bool,
}

pub struct OutputParser<D: FnMut(&[u32]) -> Result<String>> {
    detokenize: D,
    /// Tokens whose text has not been released because it ends mid-codepoint.
    pending: Vec<u32>,
    phase: Phase,
    /// Text of the current phase not yet emitted.
    buf: String,
    tools: Option<Vec<ToolSchema>>,
    /// The syntax of the model's tool calls.
    tool_grammar: ToolGrammar,
    stop_strings: Vec<String>,
    raw: bool,
    /// Set once a stop string matched or the tool-loop guard tripped;
    /// further tokens are ignored.
    pub stopped: bool,
    /// Whether any content or reasoning has been emitted (to trim the
    /// leading whitespace of a phase exactly once).
    phase_started: bool,
    tool_calls_emitted: usize,
    /// Tokens pushed while the reasoning block was open, the closing
    /// `</think>` (or the `<tool_call>` that ended it) included: what
    /// `reasoning_content` was generated from.
    reasoning_tokens: usize,
    tool_call_ends_thinking: bool,
    /// Line, fence and tool-call state over the reasoning text released so
    /// far, for the `<tool_call>` rule: the decode-time control's own scan
    /// ([`ReasoningScan`]), so a `<tool_call>` quoted in a fence, written
    /// mid-line or nested in a kept call is reasoning to both.
    reasoning_scan: ReasoningScan,
    /// The grammar's reasoning opener (Gemma's `<|channel>thought`) has been
    /// seen or ruled out.
    think_open_settled: bool,
    /// Glimmer's generation prompt ends just before the first recipient.
    glimmer_header: bool,
    glimmer_tool: Option<String>,
    /// Exact opening tag matched when entering `Phase::ToolBlock`, preserved
    /// verbatim if an unterminated or malformed block falls back to raw text.
    tool_open: String,
    /// How much of `buf` was searched for the closing tag in vain while in
    /// `Phase::ToolBlock`: a call can carry a whole file, and searching it
    /// from the start at every token is quadratic in its length.
    tool_scanned: usize,
    /// Ends the turn at a repeated tool call; `None` when off.
    tool_loop: Option<ToolLoopGuard>,
    /// Optional recipient name carried by an Inkling 2 JSON tool opener
    /// (`<|message_model|><name><|content_invoke_tool_json|>`).
    inkling2_tool_recipient: Option<String>,
}

impl<D: FnMut(&[u32]) -> Result<String>> OutputParser<D> {
    pub fn new(detokenize: D, config: ParserConfig) -> Self {
        let phase = if config.thinking_open && !config.raw {
            Phase::Reasoning
        } else {
            Phase::Content
        };
        Self {
            detokenize,
            pending: Vec::new(),
            phase,
            buf: String::new(),
            tools: config.tools,
            tool_grammar: ToolGrammar::Qwen,
            stop_strings: config.stop_strings,
            raw: config.raw,
            stopped: false,
            phase_started: false,
            tool_calls_emitted: 0,
            reasoning_tokens: 0,
            tool_call_ends_thinking: config.tool_call_ends_thinking,
            reasoning_scan: ReasoningScan::new(),
            think_open_settled: false,
            glimmer_header: false,
            glimmer_tool: None,
            tool_open: String::new(),
            tool_scanned: 0,
            tool_loop: None,
            inkling2_tool_recipient: None,
        }
    }

    /// Ends the turn ([`Self::stopped`]) at the call `guard` trips on.
    pub fn with_tool_loop_guard(mut self, guard: Option<ToolLoopGuard>) -> Self {
        self.tool_loop = guard;
        self
    }

    /// The repeated call that ended the turn and its count, if one did.
    pub fn tool_loop(&self) -> Option<(&str, usize)> {
        self.tool_loop.as_ref()?.tripped()
    }

    /// Parses tool calls in `grammar` (Qwen's unless set).
    pub fn with_tool_grammar(mut self, grammar: ToolGrammar) -> Self {
        self.tool_grammar = grammar;
        self.glimmer_header = grammar == ToolGrammar::Glimmer && !self.raw;
        if self.glimmer_header {
            self.phase = Phase::Content;
            self.tool_call_ends_thinking = false;
        }
        self
    }

    /// For a grammar whose model opens its reasoning itself (Gemma): when
    /// the prompt's text (`tail`, its last tokens) already opened the block
    /// (Gemma's template does after a tool response with thinking on), the
    /// output starts inside it, without the opener. Call after
    /// [`Self::with_tool_grammar`].
    pub fn with_prompt_tail(mut self, tail: &str) -> Self {
        if let (Some(open), false) = (self.tool_grammar.think_open(), self.raw)
            && tail.trim_end().ends_with(open)
        {
            self.phase = Phase::Reasoning;
            self.think_open_settled = true;
        }
        self
    }

    /// Where a `<tool_call>` ends the reasoning in `buf` (at a line start,
    /// outside a code fence and a kept tool call), when that rule is on and
    /// tools were offered.
    fn tool_call_in_reasoning(&self) -> Option<usize> {
        if !self.tool_call_ends_thinking || self.tools.is_none() {
            return None;
        }
        let mut scan = self.reasoning_scan.clone();
        let mut scanned = 0;
        let (tool_start, _) = self.tool_grammar.markers();
        for (i, _) in self.buf.match_indices(tool_start) {
            scan.feed(&self.buf[scanned..i]);
            if scan.call_may_start() {
                return Some(i);
            }
            scanned = i;
        }
        None
    }

    pub fn tool_calls_emitted(&self) -> usize {
        self.tool_calls_emitted
    }

    /// How many of the pushed tokens belong to the reasoning block (see
    /// the field); 0 when the prompt did not open one.
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// Feeds one drawn token (never a stop token) and returns the events it
    /// completes.
    pub fn push(&mut self, token: u32) -> Result<Vec<Event>> {
        if self.stopped {
            return Ok(Vec::new());
        }
        // Counted by the phase the token arrives in, so the tokens of a
        // `</think>` split across several all count as reasoning.
        if self.phase == Phase::Reasoning {
            self.reasoning_tokens += 1;
        }
        self.pending.push(token);
        let text = (self.detokenize)(&self.pending)?;
        // A trailing replacement character means the byte sequence is cut
        // mid-codepoint; wait for the next token (bounded so garbage cannot
        // stall the stream forever).
        if text.ends_with('\u{FFFD}') && self.pending.len() < 4 {
            return Ok(Vec::new());
        }
        self.pending.clear();
        Ok(self.feed_text(&text, false))
    }

    /// Releases everything still held back.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if !self.pending.is_empty() {
            if let Ok(text) = (self.detokenize)(&self.pending) {
                let text = text.trim_end_matches('\u{FFFD}').to_string();
                events.extend(self.feed_text(&text, true));
            }
            self.pending.clear();
        }
        events.extend(self.feed_text("", true));
        events
    }

    fn feed_text(&mut self, text: &str, final_flush: bool) -> Vec<Event> {
        let mut events = Vec::new();
        self.buf.push_str(text);
        loop {
            if self.glimmer_header {
                // The first header starts at " to=", subsequent headers
                // include the assistant marker. Never emit a partial header.
                if let Some((head, body)) = self.buf.split_once("<|message|>") {
                    let to = head
                        .trim_start()
                        .strip_prefix("<|start|>assistant")
                        .unwrap_or(head)
                        .trim_start()
                        .strip_prefix("to=")
                        .unwrap_or("user")
                        .trim();
                    self.phase =
                        if to == "self" { Phase::Reasoning } else { Phase::Content };
                    self.glimmer_tool = (!matches!(to, "self" | "user" | "commentary"))
                        .then(|| to.to_owned());
                    self.buf = body.to_string();
                    self.phase_started = false;
                    self.glimmer_header = false;
                } else {
                    // A truncated header carries no content. Preserve unframed
                    // replies, and bound buffering if a delimiter never arrives.
                    let lead = self.buf.trim_start();
                    let header =
                        ["to=", "<|start|>assistant to="].iter().any(|prefix| {
                            prefix.starts_with(lead) || lead.starts_with(prefix)
                        });
                    if header && self.buf.len() <= 1024 {
                        if final_flush {
                            self.buf.clear();
                        }
                        return events;
                    }
                    self.glimmer_header = false;
                    self.glimmer_tool = None;
                }
            }
            match self.phase {
                Phase::Reasoning => {
                    // A grammar whose model opens the reasoning itself:
                    // drop the opener, or take the output as content when
                    // it starts otherwise.
                    if let (false, Some(open)) =
                        (self.think_open_settled, self.tool_grammar.think_open())
                    {
                        let lead = self.buf.trim_start();
                        if let Some(rest) = lead.strip_prefix(open) {
                            self.buf = rest.to_string();
                            self.think_open_settled = true;
                        } else if open.starts_with(lead) && !final_flush {
                            return events;
                        } else {
                            self.think_open_settled = true;
                            self.phase = Phase::Content;
                            continue;
                        }
                    }
                    let think_end_marker = self.tool_grammar.think_end();
                    let think_end = self.buf.find(think_end_marker);
                    if let Some(idx) = self.tool_call_in_reasoning()
                        && think_end.is_none_or(|end| idx < end)
                    {
                        // The call ends the block: the text before it is
                        // reasoning, the call itself content (parsed there).
                        let reasoning = self.buf[..idx].to_string();
                        let rest = self.buf[idx..].to_string();
                        self.emit_text(
                            &mut events,
                            reasoning.trim_end_matches('\n'),
                            Phase::Reasoning,
                        );
                        self.phase = Phase::Content;
                        self.phase_started = false;
                        self.buf = rest;
                        continue;
                    }
                    if let Some(idx) = think_end {
                        self.glimmer_header =
                            self.tool_grammar == ToolGrammar::Glimmer && !self.raw;
                        let reasoning = self.buf[..idx].to_string();
                        let rest = self.buf[idx + think_end_marker.len()..].to_string();
                        self.emit_text(
                            &mut events,
                            reasoning.trim_end_matches('\n'),
                            Phase::Reasoning,
                        );
                        self.phase = Phase::Content;
                        self.phase_started = false;
                        self.buf = rest;
                        continue;
                    }
                    // Hold back a partial `</think>` and the newlines that
                    // precede it in the model's `\n</think>` habit.
                    let hold = if final_flush {
                        0
                    } else {
                        let tool_hold = if self.tool_call_ends_thinking
                            && self.tools.is_some()
                        {
                            partial_suffix_len(&self.buf, self.tool_grammar.markers().0)
                        } else {
                            0
                        };
                        partial_suffix_len(&self.buf, think_end_marker)
                            .max(tool_hold)
                            .max(trailing_newlines(&self.buf))
                    };
                    let release = self.buf.len() - hold;
                    let out: String = self.buf.drain(..release).collect();
                    if !out.is_empty() {
                        self.reasoning_scan.feed(&out);
                    }
                    self.emit_text(&mut events, &out, Phase::Reasoning);
                    if final_flush && !self.buf.is_empty() {
                        let rest = std::mem::take(&mut self.buf);
                        self.emit_text(&mut events, &rest, Phase::Reasoning);
                    }
                    return events;
                }
                Phase::Content => {
                    // A grammar whose model may open a reasoning block at
                    // the start of its output on its own (Gemma after a
                    // tool response, where the template opens none): that
                    // block is reasoning.
                    if let (false, Some(open), false) = (
                        self.think_open_settled,
                        self.tool_grammar.think_open(),
                        self.raw,
                    ) {
                        let lead = self.buf.trim_start();
                        if let Some(rest) = lead.strip_prefix(open) {
                            self.buf = rest.to_string();
                            self.think_open_settled = true;
                            self.phase = Phase::Reasoning;
                            self.phase_started = false;
                            continue;
                        } else if open.starts_with(lead) && !final_flush {
                            return events;
                        }
                        self.think_open_settled = true;
                    }
                    if self.tool_grammar == ToolGrammar::Inkling2 && !self.raw {
                        const TEXT_OPEN: &str = "<|message_model|><|content_text|>";
                        if let Some(rest) = self.buf.strip_prefix(TEXT_OPEN) {
                            self.buf = rest.to_string();
                        } else if !self.phase_started
                            && TEXT_OPEN.starts_with(&self.buf)
                            && !final_flush
                        {
                            return events;
                        }
                    }
                    let glimmer =
                        self.tool_grammar == ToolGrammar::Glimmer && !self.raw;
                    let tools_on = self.tools.is_some()
                        && !self.raw
                        && (!glimmer || self.glimmer_tool.is_some());
                    let (tool_start, _) = self.tool_grammar.markers();
                    let tool_match = if tools_on {
                        if self.tool_grammar == ToolGrammar::Inkling2 {
                            find_inkling2_tool_start(&self.buf)
                        } else {
                            self.buf.find(tool_start).map(|i| (i, i + tool_start.len()))
                        }
                    } else {
                        None
                    };
                    let tool_idx = tool_match.map(|(s, _)| s);
                    let stop_idx = self
                        .stop_strings
                        .iter()
                        .filter_map(|s| self.buf.find(s.as_str()))
                        .min();
                    if glimmer
                        && let Some(end) = self.buf.find("<|eom|>")
                        && tool_idx.is_none_or(|t| end < t)
                        && stop_idx.is_none_or(|s| end < s)
                    {
                        let text = self.buf[..end].to_string();
                        self.emit_text(&mut events, &text, Phase::Content);
                        self.buf.drain(..end + "<|eom|>".len());
                        self.glimmer_header = true;
                        continue;
                    }
                    if self.tool_grammar == ToolGrammar::Inkling2
                        && !self.raw
                        && let Some(end_idx) = self.buf.find("<|end_message|>")
                        && tool_idx.is_none_or(|t| end_idx < t)
                        && stop_idx.is_none_or(|s| end_idx < s)
                    {
                        let before = self.buf[..end_idx].to_string();
                        let rest =
                            self.buf[end_idx + "<|end_message|>".len()..].to_string();
                        self.emit_text(&mut events, &before, Phase::Content);
                        self.buf = rest;
                        continue;
                    }
                    if let Some(stop) = stop_idx
                        && tool_idx.is_none_or(|t| stop <= t)
                    {
                        let before = self.buf[..stop].to_string();
                        self.emit_text(&mut events, &before, Phase::Content);
                        self.stopped = true;
                        self.buf.clear();
                        return events;
                    }
                    if let Some((idx, body_start)) = tool_match {
                        let open = self.buf[idx..body_start].to_string();
                        self.inkling2_tool_recipient =
                            inkling2_json_recipient(&open).map(str::to_string);
                        self.tool_open = open;
                        let before = self.buf[..idx].trim_end().to_string();
                        let rest = self.buf[body_start..].to_string();
                        self.emit_text(&mut events, &before, Phase::Content);
                        self.phase = Phase::ToolBlock;
                        self.tool_scanned = 0;
                        self.buf = rest;
                        continue;
                    }
                    let mut hold = 0;
                    if !final_flush {
                        if tools_on {
                            // A `<tool_call>` may still arrive, split across
                            // tokens or after the whitespace the template puts
                            // between content and call.
                            // The whitespace before a partial marker is held
                            // with it (DSML's opening tag arrives as
                            // "\n\n<｜DSML｜tool" then "_calls>").
                            let partial = partial_suffix_len(&self.buf, tool_start);
                            let before = &self.buf[..self.buf.len() - partial];
                            hold = (partial + trailing_whitespace(before))
                                .max(trailing_whitespace(&self.buf));
                        }
                        if self.tool_grammar == ToolGrammar::Inkling2 && !self.raw {
                            hold = hold
                                .max(partial_suffix_len(&self.buf, "<|end_message|>"));
                            if tools_on {
                                hold = hold.max(inkling2_tool_hold(&self.buf));
                            }
                        }
                        if glimmer {
                            hold = hold.max(partial_suffix_len(&self.buf, "<|eom|>"));
                        }
                        let stop_hold = self
                            .stop_strings
                            .iter()
                            .map(|s| s.len().saturating_sub(1))
                            .max()
                            .unwrap_or(0);
                        hold = hold.max(stop_hold.min(self.buf.len()));
                    }
                    let release = floor_char_boundary(&self.buf, self.buf.len() - hold);
                    let out: String = self.buf.drain(..release).collect();
                    self.emit_text(&mut events, &out, Phase::Content);
                    return events;
                }
                Phase::ToolBlock => {
                    let (tool_start, tool_end) = self.tool_grammar.markers();
                    // Mistral's EOS is consumed by the generator. The parser
                    // therefore sees a complete call only at the final flush.
                    let mistral = self.tool_grammar == ToolGrammar::Mistral5;
                    let end = if mistral {
                        final_flush.then_some((self.buf.len(), self.buf.len()))
                    } else {
                        // Again from where the tag may have begun already.
                        let from = floor_char_boundary(
                            &self.buf,
                            self.tool_scanned.saturating_sub(tool_end.len() - 1),
                        );
                        self.tool_scanned = self.buf.len();
                        self.buf[from..]
                            .find(tool_end)
                            .map(|i| (from + i, from + i + tool_end.len()))
                    };
                    let Some((idx, after)) = end else {
                        if final_flush {
                            // Unterminated block: give the client the raw text.
                            let open = if self.tool_open.is_empty() {
                                tool_start.to_string()
                            } else {
                                std::mem::take(&mut self.tool_open)
                            };
                            self.inkling2_tool_recipient = None;
                            let raw =
                                format!("{open}{}", std::mem::take(&mut self.buf));
                            self.phase = Phase::Content;
                            self.emit_text(&mut events, &raw, Phase::Content);
                        }
                        return events;
                    };
                    let block = self.buf[..idx].to_string();
                    let rest = self.buf[after..].to_string();
                    let open = if self.tool_open.is_empty() {
                        tool_start.to_string()
                    } else {
                        std::mem::take(&mut self.tool_open)
                    };
                    let expected_recipient = self.inkling2_tool_recipient.take();
                    self.buf = rest;
                    self.phase = Phase::Content;
                    let tools = self.tools.as_deref().unwrap_or(&[]);
                    match parse_tool_calls_as(self.tool_grammar, &block, tools) {
                        Ok(calls)
                            if self.glimmer_tool.as_ref().is_none_or(|to| {
                                glimmer_recipient_matches(to, &calls, tools)
                            }) && expected_recipient
                                .as_deref()
                                .is_none_or(|r| calls.iter().all(|c| c.name == r)) =>
                        {
                            for call in calls {
                                if let Some(guard) = &mut self.tool_loop
                                    && guard.trips(&call)
                                {
                                    self.stopped = true;
                                    self.buf.clear();
                                    return events;
                                }
                                self.tool_calls_emitted += 1;
                                events.push(Event::ToolCall(call));
                            }
                        }
                        _ => {
                            let suffix = if mistral { "" } else { tool_end };
                            let raw = format!("{open}{block}{suffix}");
                            self.emit_text(&mut events, &raw, Phase::Content);
                        }
                    }
                    continue;
                }
            }
        }
    }

    fn emit_text(&mut self, events: &mut Vec<Event>, text: &str, phase: Phase) {
        let text =
            if self.phase_started { text } else { text.trim_start_matches('\n') };
        if text.is_empty() {
            return;
        }
        self.phase_started = true;
        match phase {
            Phase::Reasoning => events.push(Event::Reasoning(text.to_string())),
            _ => events.push(Event::Content(text.to_string())),
        }
    }
}

/// Whether a Glimmer recipient header matches the parsed ATEM tool call(s).
fn glimmer_recipient_matches(
    to: &str,
    calls: &[ParsedToolCall],
    tools: &[ToolSchema],
) -> bool {
    // Glimmer's chat template lists `"tool"` as a generic tool-call recipient
    // alongside individual tool names (`- "tool" or "[tool name]"`).
    if to == "tool" && !tools.iter().any(|t| t.name == "tool") {
        return true;
    }
    let resolved = resolve_atem_tool(to, tools).map(|t| t.name.as_str());
    calls.iter().all(|call| call.name == to || resolved == Some(call.name.as_str()))
}

const INKLING2_MSG_OPEN: &str = "<|message_model|>";
const INKLING2_XML_TAG: &str = "<|content_xml|>";
const INKLING2_JSON_TAG: &str = "<|content_invoke_tool_json|>";
const INKLING2_MAX_RECIPIENT_LEN: usize = 128;

/// Extracts the recipient name from a matched Inkling 2 JSON tool opener
/// (`<|message_model|><name><|content_invoke_tool_json|>`).
fn inkling2_json_recipient(open: &str) -> Option<&str> {
    let inner = open.strip_prefix(INKLING2_MSG_OPEN)?;
    inner.strip_suffix(INKLING2_JSON_TAG)
}

/// Finds the start and body offset of an Inkling 2 tool call in `buf`:
/// either `<|message_model|><|content_xml|>` or
/// `<|message_model|><recipient><|content_invoke_tool_json|>`.
fn find_inkling2_tool_start(buf: &str) -> Option<(usize, usize)> {
    let mut search_from = 0;
    while let Some(rel) = buf[search_from..].find(INKLING2_MSG_OPEN) {
        let idx = search_from + rel;
        let after_start = idx + INKLING2_MSG_OPEN.len();
        let after = &buf[after_start..];
        if after.starts_with(INKLING2_XML_TAG) {
            return Some((idx, after_start + INKLING2_XML_TAG.len()));
        }
        if let Some(tag_pos) = after.find(INKLING2_JSON_TAG) {
            let recipient = &after[..tag_pos];
            if !recipient.is_empty()
                && recipient.len() <= INKLING2_MAX_RECIPIENT_LEN
                && !recipient.contains(['<', '>'])
                && !recipient.chars().any(char::is_whitespace)
            {
                return Some((idx, after_start + tag_pos + INKLING2_JSON_TAG.len()));
            }
        }
        search_from = after_start;
    }
    None
}

/// Bytes to hold at the tail of `buf` while an Inkling 2 tool opener
/// (`<|message_model|><name><|content_invoke_tool_json|>`) may still be arriving.
fn inkling2_tool_hold(buf: &str) -> usize {
    let max_after = INKLING2_MAX_RECIPIENT_LEN + INKLING2_JSON_TAG.len();
    let mut hold = partial_suffix_len(buf, INKLING2_MSG_OPEN);
    if let Some(last) = buf.rfind(INKLING2_MSG_OPEN) {
        let after = &buf[last + INKLING2_MSG_OPEN.len()..];
        let is_other_tag = after.contains("<|content_text|>")
            || after.contains("<|content_thinking|>")
            || after.contains("<|end_message|>")
            || after.contains(INKLING2_XML_TAG)
            || after.contains(INKLING2_JSON_TAG);
        if !is_other_tag
            && after.len() < max_after
            && !after.chars().any(char::is_whitespace)
        {
            hold = hold.max(buf.len() - last);
        }
    }
    hold
}

/// Length of the longest suffix of `buf` that is a proper prefix of `marker`.
fn partial_suffix_len(buf: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(buf.len());
    (1..=max)
        .rev()
        .find(|&n| {
            buf.is_char_boundary(buf.len() - n)
                && marker.starts_with(&buf[buf.len() - n..])
        })
        .unwrap_or(0)
}

fn trailing_newlines(buf: &str) -> usize {
    buf.len() - buf.trim_end_matches('\n').len()
}

fn trailing_whitespace(buf: &str) -> usize {
    buf.len() - buf.trim_end().len()
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
#[path = "../tests/unit/serve/stream.rs"]
mod tests;
