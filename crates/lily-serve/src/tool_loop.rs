//! The tool-loop guard (`--tool-loop-max-repeats`, off by default): ends a
//! turn once the model has made the same tool call N times in a row.
//!
//! An agent client sends one request per tool round trip, so a loop shows
//! only across requests: the guard counts the calls the request's history
//! already holds since its last user message, then those the model makes
//! now. Repeated means the same name and the same arguments text, and, for
//! calls the client has answered, the same result: a poll whose answer
//! changes is progress, not a loop. Calls that differ in any byte are not
//! recognised.

use serde_json::Value;

use super::tools::ParsedToolCall;

/// The run of identical calls a turn ends with so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolLoopGuard {
    max_repeats: usize,
    /// Name and arguments of the last call, and how often it was made in a
    /// row.
    last: Option<(String, String)>,
    repeats: usize,
    tripped: bool,
}

impl ToolLoopGuard {
    /// The guard for a request with `messages` as the chat template takes
    /// them ([`super::api::template_messages`]); `None` when `max_repeats`
    /// is 0 (off).
    pub fn new(max_repeats: usize, messages: &[Value]) -> Option<Self> {
        if max_repeats == 0 {
            return None;
        }
        let mut guard = Self { max_repeats, last: None, repeats: 0, tripped: false };
        let turn = messages
            .iter()
            .rposition(|m| m["role"] == "user")
            .map_or(messages, |user| &messages[user + 1..]);
        let mut last_result = None;
        for (i, message) in turn.iter().enumerate() {
            let calls = message["tool_calls"].as_array().map_or(&[][..], Vec::as_slice);
            for call in calls {
                let result = turn[i + 1..]
                    .iter()
                    .take_while(|m| m["role"] == "tool")
                    .find(|m| m["tool_call_id"] == call["id"])
                    .map(|m| &m["content"]);
                if result != last_result {
                    guard.last = None;
                }
                last_result = result;
                let function = &call["function"];
                guard.count(
                    function["name"].as_str().unwrap_or_default(),
                    function["arguments"].to_string(),
                );
            }
        }
        Some(guard)
    }

    fn count(&mut self, name: &str, arguments: String) {
        if self.last.as_ref().is_some_and(|(n, a)| n == name && *a == arguments) {
            self.repeats += 1;
        } else {
            self.last = Some((name.to_owned(), arguments));
            self.repeats = 1;
        }
    }

    /// Counts a call the model just made. True when it is the N-th of its
    /// run: it must not reach the client, and the turn ends.
    pub fn trips(&mut self, call: &ParsedToolCall) -> bool {
        // Through a value, like the history's arguments, so a client that
        // writes the JSON with other whitespace still sends the same call.
        let arguments = serde_json::from_str::<Value>(&call.arguments)
            .map_or_else(|_| call.arguments.clone(), |v| v.to_string());
        self.count(&call.name, arguments);
        self.tripped = self.repeats >= self.max_repeats;
        self.tripped
    }

    /// The looping call's name and how often it was made, once the guard
    /// ended the turn.
    pub fn tripped(&self) -> Option<(&str, usize)> {
        let (name, _) = self.last.as_ref().filter(|_| self.tripped)?;
        Some((name.as_str(), self.repeats))
    }
}

#[cfg(test)]
#[path = "../tests/unit/serve/tool_loop.rs"]
mod tests;
