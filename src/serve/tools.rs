//! Tool definitions and the model's `<tool_call>` XML (GLM's, DeepSeek's and
//! Gemma 4's call syntaxes further down).
//!
//! Qwen3.8 emits calls as
//!
//! ```text
//! <tool_call>
//! <function=name>
//! <parameter=key>
//! value
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! Parameter values are plain text; the tool's JSON schema decides whether a
//! value is kept as a string or parsed as JSON (numbers, booleans, objects,
//! arrays), the way the reference parser in Qwen's own server does.

use std::collections::HashMap;

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Map, Value};

/// One function the request offered, reduced to what parsing needs.
#[derive(Debug, Clone)]
pub struct ToolSchema {
    pub name: String,
    /// How to read each of `parameters.properties`, if the schema has any.
    pub properties: HashMap<String, ParamKind>,
}

/// How the text a model wrote for a parameter is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// A string, whatever it looks like.
    Text,
    /// A string, or `null` where the text is exactly that (Pydantic's
    /// `Optional[str]`).
    NullableText,
    /// JSON, or a string where it does not parse (`Union[int, str]`).
    JsonOrText,
    /// JSON.
    Json,
}

impl ParamKind {
    /// The kind of a parameter with `schema`, whose `$ref`s point into
    /// `root` (the tool's `parameters`).
    fn of(schema: &Value, root: &Value) -> Self {
        let mut admits = Admits::default();
        let schema = admits.follow(schema, root);
        match schema.get("type") {
            Some(Value::String(t)) if t == "string" => return Self::Text,
            Some(Value::String(_)) => return Self::Json,
            Some(Value::Array(ts)) => {
                // Nullable strings are common: ["string", "null"].
                let text = ts.iter().any(|t| t == "string") && ts.len() <= 2;
                return if text { Self::Text } else { Self::Json };
            }
            // No type: an enum is mostly one of strings.
            _ if schema.get("enum").is_some() => return Self::Text,
            _ => {}
        }
        admits.add(schema, root);
        match (admits.string, admits.other, admits.null) {
            (true, true, _) => Self::JsonOrText,
            (true, false, true) => Self::NullableText,
            (false, true, _) | (false, false, true) => Self::Json,
            // A string, or nothing says: text is the safe read.
            (true, false, false) | (false, false, false) => Self::Text,
        }
    }

    /// The value the model wrote as `text`; an error where the schema takes
    /// no string and `text` is not JSON.
    fn read(self, text: &str) -> serde_json::Result<Value> {
        let string = || Value::String(text.to_string());
        match self {
            Self::NullableText if text.trim() == "null" => Ok(Value::Null),
            Self::Text | Self::NullableText => Ok(string()),
            Self::JsonOrText => {
                Ok(serde_json::from_str(text).unwrap_or_else(|_| string()))
            }
            Self::Json => serde_json::from_str(text),
        }
    }
}

/// The JSON types a schema without a `type` admits through its branches.
#[derive(Default)]
struct Admits<'a> {
    string: bool,
    null: bool,
    other: bool,
    /// The references followed, each once: a definition may name itself.
    seen: Vec<&'a str>,
}

impl<'a> Admits<'a> {
    /// The schema `schema` refers to, or itself. A reference that leads
    /// nowhere, or was followed already, stays.
    fn follow(&mut self, mut schema: &'a Value, root: &'a Value) -> &'a Value {
        while let Some(name) = schema.get("$ref").and_then(Value::as_str)
            && !self.seen.contains(&name)
            && let Some(target) = name.strip_prefix('#').and_then(|p| root.pointer(p))
        {
            self.seen.push(name);
            schema = target;
        }
        schema
    }

    fn add_type(&mut self, name: &str) {
        match name {
            "string" => self.string = true,
            "null" => self.null = true,
            _ => self.other = true,
        }
    }

    /// Adds what `schema` admits; false where it names no type at all.
    fn add(&mut self, schema: &'a Value, root: &'a Value) -> bool {
        let schema = self.follow(schema, root);
        match schema.get("type") {
            Some(Value::String(t)) => {
                self.add_type(t);
                return true;
            }
            Some(Value::Array(ts)) => {
                ts.iter().filter_map(Value::as_str).for_each(|t| self.add_type(t));
                return true;
            }
            _ => {}
        }
        let mut named = false;
        // Enums and constants may give their values without a type.
        let values = schema.get("enum").and_then(Value::as_array);
        for value in values.into_iter().flatten().chain(schema.get("const")) {
            self.add_type(match value {
                Value::String(_) => "string",
                Value::Null => "null",
                _ => "other",
            });
            named = true;
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            let branches = schema.get(key).and_then(Value::as_array);
            for branch in branches.into_iter().flatten() {
                if self.add(branch, root) {
                    named = true;
                } else if key != "allOf" {
                    // An alternative without a type takes anything; a part
                    // of `allOf` without one only narrows the others.
                    (self.string, self.other, named) = (true, true, true);
                }
            }
        }
        named
    }
}

impl ToolSchema {
    /// Reads OpenAI `{"type": "function", "function": {...}}` tool entries.
    pub fn from_request(tools: &[Value]) -> Result<Vec<Self>> {
        tools
            .iter()
            .map(|tool| {
                let function = tool
                    .get("function")
                    .filter(|f| f.is_object())
                    .context("each tool needs a `function` object")?;
                let name = function
                    .get("name")
                    .and_then(Value::as_str)
                    .context("each tool function needs a `name`")?
                    .to_string();
                let root = function.get("parameters").unwrap_or(&Value::Null);
                let properties = root
                    .get("properties")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .map(|(key, schema)| (key.clone(), ParamKind::of(schema, root)))
                    .collect();
                Ok(Self { name, properties })
            })
            .collect()
    }

    /// How to read parameter `key`; an unknown one keeps its text.
    fn param_kind(&self, key: &str) -> ParamKind {
        self.properties.get(key).copied().unwrap_or(ParamKind::Text)
    }
}

/// A parsed call: the function name and its arguments as a JSON object text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: String,
}

/// The tool-call syntax a model writes between `<tool_call>` and
/// `</tool_call>`, chosen by its tokenizer
/// ([`crate::tokenizer::Tokenizer::tool_grammar`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolGrammar {
    /// Qwen3.8's `<function=name><parameter=key>...` ([`parse_tool_call`]).
    #[default]
    Qwen,
    /// GLM's `name<arg_key>k</arg_key><arg_value>v</arg_value>...`
    /// ([`parse_glm_tool_call`]).
    Glm,
    /// DeepSeek V4's DSML: a `<｜DSML｜tool_calls>` block of `invoke`s
    /// ([`parse_dsml_tool_calls`]).
    Dsml,
    /// Gemma 4's `call:name{key:value,...}` between `<|tool_call>` and
    /// `<tool_call|>`, strings quoted by `<|"|>` ([`parse_gemma_tool_call`]),
    /// its reasoning in `<|channel>thought\n...<channel|>`.
    Gemma,
    /// Inkling 2's `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>`.
    Inkling2,
    /// Muse Glimmer addresses each message to a recipient and uses ATEM calls.
    Glimmer,
    /// Tekken v15 repeats the opener for parallel calls, then ends the turn.
    Mistral5,
}

impl ToolGrammar {
    /// The text that opens and closes a tool-call block.
    pub fn markers(self) -> (&'static str, &'static str) {
        match self {
            Self::Qwen | Self::Glm => ("<tool_call>", "</tool_call>"),
            Self::Glimmer => ("<atem:function_calls>", "</atem:function_calls>"),
            Self::Dsml => ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
            Self::Gemma => ("<|tool_call>", "<tool_call|>"),
            Self::Mistral5 => ("[TOOL_CALLS]", "</s>"),
            Self::Inkling2 => ("<|message_model|><|content_xml|>", "<|end_message|>"),
        }
    }

    /// The marker that ends the reasoning block.
    pub fn think_end(self) -> &'static str {
        match self {
            Self::Mistral5 => "[/THINK]",
            Self::Gemma => "<channel|>",
            Self::Inkling2 => "<|end_message|>",
            Self::Glimmer => "<|eom|>",
            _ => "</think>",
        }
    }

    /// What the model writes to open its reasoning when the prompt does not
    /// (Gemma's generation prompt with thinking on ends at the turn header).
    pub fn think_open(self) -> Option<&'static str> {
        match self {
            Self::Mistral5 => Some("[THINK]"),
            Self::Gemma => Some("<|channel>thought"),
            Self::Inkling2 => Some("<|message_model|><|content_thinking|>"),
            _ => None,
        }
    }
}

/// Parses a tool-call block in `grammar` into its calls (one, except
/// DSML's).
pub fn parse_tool_calls_as(
    grammar: ToolGrammar,
    block: &str,
    tools: &[ToolSchema],
) -> Result<Vec<ParsedToolCall>> {
    match grammar {
        ToolGrammar::Dsml => parse_dsml_tool_calls(block, tools),
        ToolGrammar::Mistral5 => parse_mistral_calls(block, tools),
        _ => Ok(vec![parse_tool_call_as(grammar, block, tools)?]),
    }
}

/// Parses a tool-call block in `grammar`.
pub fn parse_tool_call_as(
    grammar: ToolGrammar,
    block: &str,
    tools: &[ToolSchema],
) -> Result<ParsedToolCall> {
    match grammar {
        ToolGrammar::Qwen => parse_tool_call(block, tools),
        ToolGrammar::Inkling2 => parse_inkling2_tool_call(block, tools),
        ToolGrammar::Glimmer => parse_atem(block, tools),
        ToolGrammar::Glm => parse_glm_tool_call(block, tools),
        ToolGrammar::Mistral5 => {
            let mut calls = parse_mistral_calls(block, tools)?;
            ensure!(calls.len() == 1, "expected one tool call");
            Ok(calls.remove(0))
        }
        ToolGrammar::Gemma => parse_gemma_tool_call(block, tools),
        ToolGrammar::Dsml => {
            let mut calls = parse_dsml_tool_calls(block, tools)?;
            ensure!(
                calls.len() == 1,
                "{} DSML calls where one was expected",
                calls.len()
            );
            Ok(calls.remove(0))
        }
    }
}

/// Parses Inkling 2 tool calls: native JSON (`{"name":"...","args":{...}}`
/// from `<|message_model|><name><|content_invoke_tool_json|>`) or fallback XML.
pub fn parse_inkling2_tool_call(
    block: &str,
    tools: &[ToolSchema],
) -> Result<ParsedToolCall> {
    let trimmed = block.trim();
    if trimmed.starts_with('{') {
        let value: Value =
            serde_json::from_str(trimmed).context("invalid Inkling 2 tool JSON")?;
        let obj =
            value.as_object().context("Inkling 2 tool call must be a JSON object")?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("Inkling 2 tool call missing non-empty name")?;
        let raw_args = obj
            .get("args")
            .or_else(|| obj.get("arguments"))
            .cloned()
            .unwrap_or(Value::Null);
        let args_val = match raw_args {
            Value::Null => Value::Object(Map::new()),
            Value::String(s) => serde_json::from_str::<Value>(&s)
                .context("Inkling 2 tool arguments string is not valid JSON")?,
            other => other,
        };
        ensure!(args_val.is_object(), "Inkling 2 tool arguments must be a JSON object");
        return Ok(ParsedToolCall {
            name: name.to_string(),
            arguments: serde_json::to_string(&args_val)?,
        });
    }
    parse_tool_call(block, tools)
}

/// Parses the text between `<tool_call>` and `</tool_call>`.
pub fn parse_tool_call(block: &str, tools: &[ToolSchema]) -> Result<ParsedToolCall> {
    let block = block.trim();
    let rest = block
        .strip_prefix("<function=")
        .context("tool call does not start with <function=")?;
    let (name, rest) = rest.split_once('>').context("unterminated <function= tag")?;
    let name = name.trim();
    let body = rest
        .strip_suffix("</function>")
        .or_else(|| rest.trim_end().strip_suffix("</function>"))
        .context("tool call does not end with </function>")?;
    let schema = tools.iter().find(|t| t.name == name);
    let mut arguments = Map::new();
    let mut cursor = body;
    while let Some(start) = cursor.find("<parameter=") {
        let after = &cursor[start + "<parameter=".len()..];
        let (key, after) =
            after.split_once('>').context("unterminated <parameter= tag")?;
        let end = after.find("</parameter>").context("unterminated parameter")?;
        let raw = &after[..end];
        // The template writes one newline around the value; strip exactly that.
        let value = raw.strip_prefix('\n').unwrap_or(raw);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let typed = schema
            .and_then(|s| s.param_kind(key).read(value).ok())
            .unwrap_or_else(|| Value::String(value.to_string()));
        arguments.insert(key.trim().to_string(), typed);
        cursor = &after[end + "</parameter>".len()..];
    }
    if cursor.trim().contains("<parameter") {
        bail!("malformed parameter block");
    }
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments: serde_json::to_string(&Value::Object(arguments))?,
    })
}

/// Gemma 4's string quote in tool calls.
const GEMMA_QUOTE: &str = "<|\"|>";

/// Nesting depth of objects and arrays a Gemma call may have.
const GEMMA_MAX_DEPTH: usize = 32;

/// One value of Gemma's call syntax (the chat template's `format_argument`
/// with unquoted keys): a `<|"|>`-quoted string, `{key:value,...}`,
/// `[value,...]`, or a bare word (number, `true`, `false`, `null`; any
/// other word is kept as a string). Returns the value and the rest, which
/// is shorter: every value consumes input. A missing value, an unterminated
/// string or structure, a closer of the other kind, a missing separator and
/// nesting past [`GEMMA_MAX_DEPTH`] are errors.
fn gemma_value(s: &str, depth: usize) -> Result<(Value, &str)> {
    anyhow::ensure!(
        depth <= GEMMA_MAX_DEPTH,
        "Gemma call nested past {GEMMA_MAX_DEPTH}"
    );
    let s = s.trim_start();
    if let Some(rest) = s.strip_prefix(GEMMA_QUOTE) {
        let end = rest.find(GEMMA_QUOTE).context("unterminated Gemma string")?;
        return Ok((
            Value::String(rest[..end].to_string()),
            &rest[end + GEMMA_QUOTE.len()..],
        ));
    }
    if let Some(rest) = s.strip_prefix('{') {
        let (map, rest) = gemma_object(rest, depth + 1)?;
        return Ok((Value::Object(map), rest));
    }
    if let Some(rest) = s.strip_prefix('[') {
        let (items, rest) = gemma_array(rest, depth + 1)?;
        return Ok((Value::Array(items), rest));
    }
    let end = s
        .find(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ':' | '{' | '}' | '[' | ']')
        })
        .unwrap_or(s.len());
    let word = &s[..end];
    anyhow::ensure!(
        !word.is_empty() && !word.contains(GEMMA_QUOTE),
        "a Gemma value is missing"
    );
    let v = match word {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        "null" => Value::Null,
        _ => serde_json::from_str::<serde_json::Number>(word)
            .map(Value::Number)
            .unwrap_or_else(|_| Value::String(word.to_string())),
    };
    Ok((v, &s[end..]))
}

/// The items of an array after its `[`, up to and including its `]`.
fn gemma_array(s: &str, depth: usize) -> Result<(Vec<Value>, &str)> {
    let mut items = Vec::new();
    let mut s = s.trim_start();
    if let Some(r) = s.strip_prefix(']') {
        return Ok((items, r));
    }
    loop {
        let (v, r) = gemma_value(s, depth)?;
        items.push(v);
        let r = r.trim_start();
        if let Some(r) = r.strip_prefix(']') {
            return Ok((items, r));
        }
        s = r.strip_prefix(',').context("a Gemma array lacks a , or its ]")?;
    }
}

/// The pairs of an object after its `{`, up to and including its `}`.
fn gemma_object(s: &str, depth: usize) -> Result<(Map<String, Value>, &str)> {
    anyhow::ensure!(
        depth <= GEMMA_MAX_DEPTH,
        "Gemma call nested past {GEMMA_MAX_DEPTH}"
    );
    let mut map = Map::new();
    let mut s = s.trim_start();
    if let Some(r) = s.strip_prefix('}') {
        return Ok((map, r));
    }
    loop {
        // The key: quoted, or a run of characters up to its `:`.
        let (key, r) = match s.strip_prefix(GEMMA_QUOTE) {
            Some(r) => {
                let end = r.find(GEMMA_QUOTE).context("unterminated Gemma key")?;
                (&r[..end], &r[end + GEMMA_QUOTE.len()..])
            }
            None => {
                let end = s.find([':', ',', '{', '}', '[', ']']).unwrap_or(s.len());
                (s[..end].trim(), &s[end..])
            }
        };
        anyhow::ensure!(!key.is_empty(), "a Gemma object key is missing");
        let r = r
            .trim_start()
            .strip_prefix(':')
            .context("a Gemma object key lacks its :")?;
        let (v, r) = gemma_value(r, depth)?;
        map.insert(key.to_string(), v);
        let r = r.trim_start();
        if let Some(r) = r.strip_prefix('}') {
            return Ok((map, r));
        }
        s = r
            .strip_prefix(',')
            .context("a Gemma object lacks a , or its }")?
            .trim_start();
    }
}

/// Gemma 4's call: `call:name{key:value,...}`. Values keep their own types
/// (the syntax quotes strings), except that a string where the tool's
/// schema wants another type is read as JSON when it parses.
pub fn parse_gemma_tool_call(
    block: &str,
    tools: &[ToolSchema],
) -> Result<ParsedToolCall> {
    let block = block.trim();
    let rest = block
        .strip_prefix("call:")
        .context("Gemma tool call does not start with call:")?;
    let brace = rest.find('{').context("Gemma tool call without arguments")?;
    let name = rest[..brace].trim();
    let is_name_char =
        |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':');
    if name.is_empty() || !name.chars().all(is_name_char) {
        bail!("Gemma tool call has no function name");
    }
    let (mut arguments, tail) = gemma_object(&rest[brace + 1..], 1)?;
    if !tail.trim().is_empty() {
        bail!("text after a Gemma tool call");
    }
    if let Some(schema) = tools.iter().find(|t| t.name == name) {
        for (key, value) in arguments.iter_mut() {
            if let Value::String(text) = value
                && schema.param_kind(key) == ParamKind::Json
                && let Ok(v) = serde_json::from_str::<Value>(text)
            {
                *value = v;
            }
        }
    }
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments: serde_json::to_string(&Value::Object(arguments))?,
    })
}

/// GLM's call: the function name, then key/value pairs (GLM's template
/// writes string values as they are and other values as JSON, which the
/// schema typing reads back). A call without arguments is the bare name.
/// The name must be one token of identifier characters (letters, digits,
/// `_`, `-`, `.`, `:`), so a block of prose is not a call.
pub fn parse_glm_tool_call(
    block: &str,
    tools: &[ToolSchema],
) -> Result<ParsedToolCall> {
    let block = block.trim();
    let (name, mut cursor) = match block.find("<arg_key>") {
        Some(at) => (block[..at].trim(), &block[at..]),
        None => (block, ""),
    };
    let is_name_char =
        |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':');
    if name.is_empty() || !name.chars().all(is_name_char) {
        bail!("GLM tool call does not start with a function name");
    }
    let schema = tools.iter().find(|t| t.name == name);
    let mut arguments = Map::new();
    while let Some(rest) = cursor.trim_start().strip_prefix("<arg_key>") {
        let (key, rest) =
            rest.split_once("</arg_key>").context("unterminated <arg_key>")?;
        let rest = rest
            .trim_start()
            .strip_prefix("<arg_value>")
            .context("<arg_key> without an <arg_value>")?;
        let (value, rest) =
            rest.split_once("</arg_value>").context("unterminated <arg_value>")?;
        let key = key.trim();
        let typed = schema
            .and_then(|s| s.param_kind(key).read(value).ok())
            .unwrap_or_else(|| Value::String(value.to_string()));
        arguments.insert(key.to_string(), typed);
        cursor = rest;
    }
    if !cursor.trim().is_empty() {
        bail!("malformed GLM tool call arguments");
    }
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments: serde_json::to_string(&Value::Object(arguments))?,
    })
}

/// Resolves a Glimmer ATEM function or recipient name against the request's
/// declared tools.
///
/// Glimmer's chat template shows namespaced examples
/// (`example_tool_name_1.example_function_name_1`), so the model sometimes
/// qualifies flat OpenAI tool names with an invented namespace or method
/// (`bash.bash`, `bash.exec`, `functions.bash`). Match the declared name
/// literally first; otherwise accept an unambiguous declared tool matching
/// either the dotted prefix or suffix.
pub(crate) fn resolve_atem_tool<'a>(
    name: &str,
    tools: &'a [ToolSchema],
) -> Option<&'a ToolSchema> {
    if let Some(exact) = tools.iter().find(|t| t.name == name) {
        return Some(exact);
    }
    let suffix = name
        .rsplit_once('.')
        .filter(|(p, s)| !p.is_empty() && !s.is_empty())
        .and_then(|(_, s)| tools.iter().find(|t| t.name == s));
    let prefix = name
        .split_once('.')
        .filter(|(p, s)| !p.is_empty() && !s.is_empty())
        .and_then(|(p, _)| tools.iter().find(|t| t.name == p));
    match (suffix, prefix) {
        (Some(a), Some(b)) if a.name == b.name => Some(a),
        (Some(_), Some(_)) => None,
        (Some(t), None) | (None, Some(t)) => Some(t),
        (None, None) => None,
    }
}

/// ATEM attributes are escaped but values are literal text. Only the
/// schema tells us whether a JSON-looking value is a string.
fn parse_atem(block: &str, tools: &[ToolSchema]) -> Result<ParsedToolCall> {
    fn attr(s: &str) -> String {
        s.replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
    }
    let invoke = block
        .trim()
        .strip_prefix(r#"<atem:invoke name=""#)
        .and_then(|s| s.strip_suffix("</atem:invoke>"))
        .context("invalid ATEM invoke")?;
    let (name, body) = invoke.split_once(r#"">"#).context("missing ATEM name")?;
    let name = attr(name);
    let schema = resolve_atem_tool(&name, tools).context("unknown ATEM function")?;
    let mut args = Map::new();
    let mut rest = body.trim();
    while !rest.is_empty() {
        let (key, after) = rest
            .strip_prefix(r#"<atem:parameter name=""#)
            .and_then(|p| p.split_once(r#"">"#))
            .context("invalid ATEM parameter")?;
        let (value, tail) = after
            .split_once("</atem:parameter>")
            .context("unfinished ATEM parameter")?;
        let key = attr(key);
        let value = schema.param_kind(&key).read(value)?;
        ensure!(args.insert(key, value).is_none(), "duplicate ATEM parameter");
        rest = tail.trim_start();
    }
    Ok(ParsedToolCall {
        name: schema.name.clone(),
        arguments: serde_json::to_string(&args)?,
    })
}

/// Parses the inside of a DSML `tool_calls` block (DeepSeek V4's chat
/// template writes it): `<｜DSML｜invoke name="f">` elements, each of
/// `<｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter>`
/// (a JSON value unless `string="true"`), separated by newlines.
pub fn parse_dsml_tool_calls(
    block: &str,
    tools: &[ToolSchema],
) -> Result<Vec<ParsedToolCall>> {
    const INVOKE: &str = "<｜DSML｜invoke name=\"";
    const INVOKE_END: &str = "</｜DSML｜invoke>";
    const PARAM: &str = "<｜DSML｜parameter name=\"";
    const PARAM_END: &str = "</｜DSML｜parameter>";
    let mut calls = Vec::new();
    let mut cursor = block.trim();
    while !cursor.is_empty() {
        let rest =
            cursor.strip_prefix(INVOKE).context("DSML block without an invoke")?;
        let (name, rest) =
            rest.split_once("\">").context("unterminated invoke name")?;
        let (body, rest) =
            rest.split_once(INVOKE_END).context("unterminated invoke")?;
        let schema = tools.iter().find(|t| t.name == name);
        let mut arguments = Map::new();
        let mut params = body.trim();
        while !params.is_empty() {
            let p = params.strip_prefix(PARAM).context("malformed DSML parameter")?;
            let (key, p) = p.split_once('"').context("unterminated parameter name")?;
            let p = p.trim_start();
            let (is_string, p) = if let Some(p) = p.strip_prefix("string=\"true\">") {
                (true, p)
            } else if let Some(p) = p.strip_prefix("string=\"false\">") {
                (false, p)
            } else {
                bail!("DSML parameter without string=\"true|false\"");
            };
            let (value, p) =
                p.split_once(PARAM_END).context("unterminated DSML parameter")?;
            let typed = match schema {
                _ if is_string => None,
                Some(s) => s.param_kind(key).read(value).ok(),
                None => serde_json::from_str(value).ok(),
            }
            .unwrap_or_else(|| Value::String(value.to_string()));
            arguments.insert(key.to_string(), typed);
            params = p.trim_start();
        }
        calls.push(ParsedToolCall {
            name: name.to_string(),
            arguments: serde_json::to_string(&Value::Object(arguments))?,
        });
        cursor = rest.trim_start();
    }
    ensure!(!calls.is_empty(), "empty DSML tool-call block");
    Ok(calls)
}

/// Parses OpenAI-style `tool_calls` on an incoming assistant message into
/// the shape the chat template wants (`arguments` as an object).
pub fn template_tool_calls(calls: &[Value]) -> Result<Vec<Value>> {
    calls
        .iter()
        .map(|call| {
            let function = call
                .get("function")
                .filter(|f| f.is_object())
                .context("assistant tool_calls entries need a `function` object")?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .context("tool call function needs a `name`")?;
            let arguments = match function.get("arguments") {
                None | Some(Value::Null) => Value::Object(Map::new()),
                Some(Value::String(text)) => {
                    if text.trim().is_empty() {
                        Value::Object(Map::new())
                    } else {
                        serde_json::from_str::<Value>(text).with_context(|| {
                            format!("tool call {name}: arguments are not valid JSON")
                        })?
                    }
                }
                Some(other) => other.clone(),
            };
            anyhow::ensure!(
                arguments.is_object(),
                "tool call {name}: arguments must be a JSON object"
            );
            Ok(serde_json::json!({
                "id": call.get("id").cloned().unwrap_or(Value::Null),
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }))
        })
        .collect()
}

/// Consume exactly one JSON object at a time. A quoted marker in an
/// argument is data, even when more calls follow in the same turn.
fn parse_mistral_calls(
    mut block: &str,
    tools: &[ToolSchema],
) -> Result<Vec<ParsedToolCall>> {
    let mut out = Vec::new();
    loop {
        let (name, json) = block.split_once("[ARGS]").context("missing [ARGS]")?;
        let name = name.trim();
        ensure!(tools.iter().any(|t| t.name == name), "unknown tool {name}");
        let mut stream =
            serde_json::Deserializer::from_str(json).into_iter::<serde_json::Value>();
        let args = stream.next().context("missing tool arguments")??;
        ensure!(args.is_object(), "expected an argument object");
        out.push(ParsedToolCall { name: name.to_owned(), arguments: args.to_string() });
        let rest = json[stream.byte_offset()..].trim();
        if rest.is_empty() {
            return Ok(out);
        }
        block = rest
            .strip_prefix("[TOOL_CALLS]")
            .context("unexpected text after tool call")?;
    }
}

#[cfg(test)]
#[path = "../../tests/unit/serve/tools.rs"]
mod tests;
