//! `response_format`: answers held to JSON, or to a client's JSON schema.
//!
//! [`requested_schema`] reads the field, [`Grammars::compile`] turns the
//! schema into a [`Structured`], and the decode loops ask that for a token
//! mask before every draw ([`lily::constraint`]). llguidance does the
//! grammar work. It is given the vocabulary as bytes, so a token that ends
//! in the middle of a character or spans two JSON tokens is judged by what
//! it really spells.
//!
//! The mask starts at the answer. While the prompt or the model holds a
//! reasoning block open every token may come, and the grammar begins behind
//! `</think>`, after the blank line the templates put there: the JSON
//! grammar takes no leading whitespace, and blocking the line end the model
//! was trained to write would push it off its path.
//!
//! **What a schema may cost.** The schema is the client's, so it is input
//! to guard against. [`check_schema`] walks the JSON tree iteratively before
//! anything is compiled and refuses schemas that exceed byte size, node count,
//! nesting depth, object property limits (tighter when `minProperties` or
//! `maxProperties` is present, since `llguidance` expands optional properties
//! quadratically under `minProperties: 1` / `maxProperties: 1` and
//! `additionalProperties: false`, and recurses one stack frame per object
//! property in `ordered_sequence`), or `multipleOf` common-multiple limits
//! (guidance-ai/llguidance#519). [`Grammars::build`] also tightens
//! [`llguidance::api::ParserLimits`] for concurrent server requests.

use std::cell::RefCell;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, OnceLock};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use lily::constraint::{SharedConstraint, TokenConstraint};
use lily::tokenizer::Tokenizer;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};
use llguidance::{JsonCompileOptions, Matcher, ParserFactory, panic_utils};
use serde_json::{Value, json};

/// Maximum compact serialized JSON byte size of one `response_format` schema.
const MAX_SCHEMA_BYTES: usize = 64 * 1024;
/// Maximum JSON values (objects, arrays, scalars) in one schema.
const MAX_SCHEMA_NODES: usize = 2_048;
/// Maximum nesting depth of containers and values in one schema (root is 0).
const MAX_SCHEMA_DEPTH: usize = 32;
/// Maximum fields in any JSON object and maximum properties (`properties` +
/// `patternProperties` + extra `required` keys) on a single object schema.
/// `llguidance` `ordered_sequence` recurses one stack frame per property, so
/// capping per-object and total properties keeps compilation safely inside
/// the 2 MiB HTTP worker stack.
const MAX_OBJECT_PROPERTIES: usize = 256;
/// Maximum total object properties across one schema, bounding the merged
/// property count when `allOf` or `$ref` intersects multiple objects.
const MAX_TOTAL_PROPERTIES: usize = 512;
/// Tighter per-object property limit when `minProperties` or `maxProperties`
/// is present: `llguidance` `gen_json_object` expands optional properties
/// quadratically under `minProperties: 1` / `maxProperties: 1` and
/// `additionalProperties: false` before checking grammar limits.
const MAX_BOUNDED_PROPERTIES: usize = 32;
/// Maximum total object properties across a schema that uses `minProperties`
/// or `maxProperties`, bounding objects merged via `allOf` or `$ref`.
const MAX_BOUNDED_TOTAL_PROPERTIES: usize = 64;

/// The largest common multiple the `multipleOf` values of one schema may
/// have, counted in units of their finest decimal place. The values count
/// together because the ones that meet (`allOf`, `$ref`) are merged into
/// their common multiple. It also keeps that merge, which upstream does in
/// `u32` without a check, from overflowing: both factors divide this. At the
/// limit a schema compiles in about 30 ms, with one such field or fifty; at
/// ten times the limit it is half a second, and it grows from there.
const MAX_MULTIPLE: u128 = 10_000;

/// Server-wide `llguidance` parser limits for concurrent requests. Defaults
/// (`max_lexer_states = 250_000`, `max_grammar_size = 500_000`) allow hundreds
/// of megabytes per queued matcher; these caps bound memory and compile/step
/// CPU per request while still supporting everyday schemas and `multipleOf`
/// up to [`MAX_MULTIPLE`].
const MAX_ITEMS_IN_ROW: usize = 1_500;
const INITIAL_LEXER_FUEL: u64 = 250_000;
const STEP_LEXER_FUEL: u64 = 100_000;
const MAX_LEXER_STATES: usize = 16_384;
const MAX_GRAMMAR_SIZE: usize = 50_000;
const STEP_MAX_ITEMS: usize = 10_000;

/// The schema a request's `response_format` asks for; `None` for
/// `{"type": "text"}`.
pub fn requested_schema(format: &Value) -> Result<Option<Value>> {
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => {
            let schema = format
                .get("json_schema")
                .and_then(|named| named.get("schema"))
                .context("response_format json_schema needs json_schema.schema")?;
            ensure!(
                schema.is_object(),
                "response_format json_schema.schema must be a JSON object"
            );
            Ok(Some(schema.clone()))
        }
        kind => bail!(
            "response_format type {:?} is not supported (text, json_object, json_schema)",
            kind.unwrap_or("")
        ),
    }
}

/// Serialized byte length of a JSON string literal, including quotes and
/// escapes. Returns `None` as soon as the count exceeds `budget`.
fn json_str_bytes(s: &str, budget: usize) -> Option<usize> {
    if s.len().checked_add(2).is_none_or(|min| min > budget) {
        return None;
    }
    let mut total = 2usize;
    for b in s.bytes() {
        let step = match b {
            b'"' | b'\\' | b'\x08' | b'\x0c' | b'\n' | b'\r' | b'\t' => 2,
            0..=0x1f => 6,
            _ => 1,
        };
        total = total.checked_add(step)?;
        if total > budget {
            return None;
        }
    }
    Some(total)
}

/// Refuses schemas that could exhaust stack, memory or compile time before
/// anything reaches `llguidance`: serialized byte size, JSON node count,
/// nesting depth, object property counts (tighter with `minProperties` or
/// `maxProperties`), and `multipleOf` common multiples. Walks every object,
/// also those that are data (`const`, `default`): telling them apart is the
/// compiler's job, and a guard that got it wrong would let a value through.
fn check_schema(schema: &Value) -> Result<()> {
    let mut bytes = 0usize;
    let mut nodes = 0usize;
    let mut total_props = 0usize;
    let mut max_object_props = 0usize;
    let mut has_property_bounds = false;
    let mut multiples = Vec::new();
    let mut open = vec![(schema, 0usize)];

    let add_bytes = |bytes: &mut usize, n: usize| -> Result<()> {
        *bytes = bytes.saturating_add(n);
        ensure!(
            *bytes <= MAX_SCHEMA_BYTES,
            "response_format schema is too large: over {MAX_SCHEMA_BYTES} bytes"
        );
        Ok(())
    };

    while let Some((value, depth)) = open.pop() {
        ensure!(
            depth <= MAX_SCHEMA_DEPTH,
            "response_format schema is too deeply nested: depth over {MAX_SCHEMA_DEPTH}"
        );
        nodes += 1;
        ensure!(
            nodes <= MAX_SCHEMA_NODES,
            "response_format schema is too complex: over {MAX_SCHEMA_NODES} JSON values"
        );
        match value {
            Value::Null => add_bytes(&mut bytes, 4)?,
            Value::Bool(b) => add_bytes(&mut bytes, if *b { 4 } else { 5 })?,
            Value::Number(n) => add_bytes(&mut bytes, n.to_string().len())?,
            Value::String(s) => {
                let Some(len) = json_str_bytes(s, MAX_SCHEMA_BYTES - bytes) else {
                    bail!(
                        "response_format schema is too large: over {MAX_SCHEMA_BYTES} bytes"
                    );
                };
                bytes += len;
            }
            Value::Array(items) => {
                add_bytes(&mut bytes, 2 + items.len().saturating_sub(1))?;
                let next_depth = depth + 1;
                ensure!(
                    items.is_empty() || next_depth <= MAX_SCHEMA_DEPTH,
                    "response_format schema is too deeply nested: depth over {MAX_SCHEMA_DEPTH}"
                );
                ensure!(
                    nodes.saturating_add(open.len()).saturating_add(items.len())
                        <= MAX_SCHEMA_NODES,
                    "response_format schema is too complex: over {MAX_SCHEMA_NODES} JSON values"
                );
                for item in items {
                    open.push((item, next_depth));
                }
            }
            Value::Object(fields) => {
                ensure!(
                    fields.len() <= MAX_OBJECT_PROPERTIES,
                    "response_format schema object has too many fields: over \
                     {MAX_OBJECT_PROPERTIES}"
                );
                add_bytes(&mut bytes, 2 + fields.len().saturating_sub(1))?;

                let props = fields.get("properties").and_then(Value::as_object);
                let props_len = props.map_or(0, serde_json::Map::len);
                let pattern_len = fields
                    .get("patternProperties")
                    .and_then(Value::as_object)
                    .map_or(0, serde_json::Map::len);
                let extra_req = match fields.get("required").and_then(Value::as_array) {
                    Some(req) => {
                        ensure!(
                            req.len() <= MAX_OBJECT_PROPERTIES,
                            "response_format schema has too many required properties: \
                             over {MAX_OBJECT_PROPERTIES}"
                        );
                        req.iter()
                            .filter(|v| {
                                v.as_str().is_none_or(|k| {
                                    props.is_none_or(|m| !m.contains_key(k))
                                })
                            })
                            .count()
                    }
                    None => 0,
                };
                let object_props =
                    props_len.saturating_add(pattern_len).saturating_add(extra_req);
                ensure!(
                    object_props <= MAX_OBJECT_PROPERTIES,
                    "response_format schema has too many object properties: over \
                     {MAX_OBJECT_PROPERTIES} on one object"
                );
                max_object_props = max_object_props.max(object_props);
                total_props = total_props.saturating_add(object_props);
                ensure!(
                    total_props <= MAX_TOTAL_PROPERTIES,
                    "response_format schema has too many object properties: over \
                     {MAX_TOTAL_PROPERTIES} total"
                );
                if fields.contains_key("minProperties")
                    || fields.contains_key("maxProperties")
                {
                    has_property_bounds = true;
                    ensure!(
                        object_props <= MAX_BOUNDED_PROPERTIES,
                        "response_format schema with minProperties/maxProperties has \
                         too many object properties: over {MAX_BOUNDED_PROPERTIES}"
                    );
                }

                let next_depth = depth + 1;
                ensure!(
                    fields.is_empty() || next_depth <= MAX_SCHEMA_DEPTH,
                    "response_format schema is too deeply nested: depth over {MAX_SCHEMA_DEPTH}"
                );
                ensure!(
                    nodes.saturating_add(open.len()).saturating_add(fields.len())
                        <= MAX_SCHEMA_NODES,
                    "response_format schema is too complex: over {MAX_SCHEMA_NODES} JSON values"
                );
                for (key, child) in fields {
                    let Some(klen) = json_str_bytes(key, MAX_SCHEMA_BYTES - bytes)
                    else {
                        bail!(
                            "response_format schema is too large: over {MAX_SCHEMA_BYTES} bytes"
                        );
                    };
                    add_bytes(&mut bytes, klen.saturating_add(1))?;
                    if key == "multipleOf"
                        && let Value::Number(n) = child
                    {
                        multiples.push(decimal(n.as_f64().unwrap_or(f64::NAN))?);
                    }
                    open.push((child, next_depth));
                }
            }
        }
    }

    if has_property_bounds {
        ensure!(
            max_object_props <= MAX_BOUNDED_PROPERTIES
                && total_props <= MAX_BOUNDED_TOTAL_PROPERTIES,
            "response_format schema with minProperties/maxProperties has too many \
             object properties: limit is {MAX_BOUNDED_PROPERTIES} per object and \
             {MAX_BOUNDED_TOTAL_PROPERTIES} total"
        );
    }

    let finest = multiples.iter().map(|&(_, exp)| exp).max().unwrap_or(0);
    let mut common = 1u128;
    for (coef, exp) in multiples {
        let units = coef * 10u128.pow(finest - exp);
        common = common / gcd(common, units) * units;
        ensure!(
            common <= MAX_MULTIPLE,
            "the multipleOf values of the schema are too fine or too large together: \
             their common multiple is over {MAX_MULTIPLE} units of the last decimal place"
        );
    }
    Ok(())
}

/// `value` as `coef * 10^-exp`, scaled up the way llguidance scales it: a
/// value binary floating point cannot hold (0.07) must be judged by the
/// digits the compiler will see.
fn decimal(value: f64) -> Result<(u128, u32)> {
    ensure!(
        value.is_finite() && value > 0.0,
        "multipleOf must be a finite number above 0"
    );
    let (mut scaled, mut exp) = (value, 0);
    while scaled.fract() != 0.0 {
        scaled *= 10.0;
        exp += 1;
    }
    ensure!(scaled <= f64::from(u32::MAX), "multipleOf {value} has too many digits");
    let mut coef = scaled as u128;
    while exp > 0 && coef.is_multiple_of(10) {
        coef /= 10;
        exp -= 1;
    }
    ensure!(
        coef <= MAX_MULTIPLE && exp <= 9,
        "multipleOf {value} is not supported: more than {MAX_MULTIPLE} units of its \
         last decimal place"
    );
    Ok((coef, exp))
}

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Compiles the server's schemas. The vocabulary's trie is built on the
/// first constrained request (about a second and 100 MB for 250k tokens),
/// so a server that never gets one does not pay for it.
pub struct Grammars {
    stop_tokens: Vec<u32>,
    vocabulary: OnceLock<Result<Arc<ParserFactory>, String>>,
}

impl Grammars {
    /// `stop_tokens` are the ids that end a generation: what may follow a
    /// complete JSON value.
    pub fn new(stop_tokens: &[u32]) -> Self {
        Self { stop_tokens: stop_tokens.to_vec(), vocabulary: OnceLock::new() }
    }

    /// The constraint for `schema`. With `thinking` the prompt leaves a
    /// reasoning block open and the grammar waits for its end.
    pub fn compile(
        &self,
        tokenizer: &Tokenizer,
        mut schema: Value,
        thinking: bool,
    ) -> Result<Structured> {
        ensure!(
            tokenizer.tool_grammar().think_end() == "</think>",
            "response_format is not supported for this model"
        );
        check_schema(&schema)?;
        let factory = self
            .vocabulary
            .get_or_init(|| {
                self.build(tokenizer).map(Arc::new).map_err(|e| format!("{e:#}"))
            })
            .as_ref()
            .map_err(|e| anyhow!("response_format is not supported here: {e}"))?;
        // The key is llguidance's own way to set options from a schema; the
        // options are ours, so a client's are overwritten.
        JsonCompileOptions::default().apply_to(&mut schema);
        let mut matcher = panic_utils::catch_unwind(AssertUnwindSafe(|| {
            let parser =
                factory.create_parser(TopLevelGrammar::from_json_schema(schema))?;
            Ok(Matcher::new(Ok(parser)))
        }))
        .map_err(|e| anyhow!("response_format schema: {e:#}"))?;
        // The first mask shows a grammar over the limits while the client can
        // still get a 400. Behind the reasoning it would come too late.
        matcher
            .compute_mask_or_eos()
            .map_err(|e| anyhow!("response_format schema: {e:#}"))?;
        let id = |text: &str| tokenizer.token_id(text);
        let phase = if thinking {
            Phase::Thinking {
                close: id("</think>").context(
                    "response_format needs a </think> token to find the answer by",
                )?,
            }
        } else {
            Phase::Grammar
        };
        let line_ends = ["\n\n", "\n"]
            .iter()
            .filter_map(|text| match tokenizer.encode(text).as_deref() {
                Ok(&[id]) => Some(id),
                _ => None,
            })
            .collect();
        let mut structured = Structured {
            matcher,
            phase,
            line_ends,
            vocab: factory.tok_env().tok_trie().vocab_size(),
            mask: SimpleVob::new(),
        };
        structured.update_mask().context("response_format schema")?;
        Ok(structured)
    }

    fn build(&self, tokenizer: &Tokenizer) -> Result<ParserFactory> {
        let words = tokenizer.token_bytes()?;
        let stops: Vec<u32> = self
            .stop_tokens
            .iter()
            .copied()
            .filter(|&id| (id as usize) < words.len())
            .collect();
        let &[eos, ..] = stops.as_slice() else {
            bail!("the model has no stop token to end the JSON with");
        };
        let info = TokRxInfo::new(u32::try_from(words.len())?, eos);
        let trie = TokTrie::from(&info, &words).with_eos_tokens(&stops);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        let limits = factory.limits_mut();
        limits.max_items_in_row = MAX_ITEMS_IN_ROW;
        limits.initial_lexer_fuel = INITIAL_LEXER_FUEL;
        limits.step_lexer_fuel = STEP_LEXER_FUEL;
        limits.max_lexer_states = MAX_LEXER_STATES;
        limits.max_grammar_size = MAX_GRAMMAR_SIZE;
        limits.step_max_items = STEP_MAX_ITEMS;
        // The error goes to the client, who has the schema.
        limits.verbose_errors = false;
        Ok(factory)
    }
}

/// Where the answer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// In the reasoning, until the token `close`.
    Thinking { close: u32 },
    /// Right behind the reasoning: up to `left` more line ends, or the first
    /// JSON token.
    Gap { left: u8 },
    /// In the JSON.
    Grammar,
}

/// One request's constraint: the compiled grammar and how far the answer is
/// in it.
#[derive(Clone)]
pub struct Structured {
    matcher: Matcher,
    phase: Phase,
    /// The ids of `"\n\n"` and `"\n"`, where the vocabulary has them.
    line_ends: Vec<u32>,
    vocab: usize,
    /// The next token's mask; not kept while thinking.
    mask: SimpleVob,
}

impl fmt::Debug for Structured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Structured").field("phase", &self.phase).finish_non_exhaustive()
    }
}

impl Structured {
    /// Computes the mask of the next token, where the phase has one.
    fn update_mask(&mut self) -> Result<()> {
        if matches!(self.phase, Phase::Thinking { .. }) {
            return Ok(());
        }
        self.mask = self.matcher.compute_mask_or_eos()?;
        if matches!(self.phase, Phase::Gap { .. }) {
            for &id in &self.line_ends {
                self.mask.allow_token(id);
            }
        }
        ensure!(!self.mask.is_zero(), "no token continues the answer");
        Ok(())
    }

    /// The constraint as the decode loops take it.
    pub(super) fn into_shared(self) -> SharedConstraint {
        RefCell::new(Box::new(self))
    }
}

impl TokenConstraint for Structured {
    fn mask(&self) -> Option<&[u32]> {
        let thinking = matches!(self.phase, Phase::Thinking { .. });
        (!thinking).then(|| self.mask.as_slice())
    }

    fn accept(&mut self, token: u32) -> Result<()> {
        match self.phase {
            Phase::Thinking { close } => {
                if token == close {
                    self.phase = Phase::Gap { left: 2 };
                }
            }
            // The blank line is one token or two. No more than that, so the
            // model cannot fill its budget with line ends.
            Phase::Gap { left } if self.line_ends.contains(&token) => {
                self.phase = if left > 1 {
                    Phase::Gap { left: left - 1 }
                } else {
                    Phase::Grammar
                };
            }
            Phase::Gap { .. } | Phase::Grammar => {
                self.phase = Phase::Grammar;
                ensure!(
                    (token as usize) < self.vocab,
                    "response_format: unknown token {token}"
                );
                self.matcher
                    .consume_token(token)
                    .map_err(|e| anyhow!("response_format: token {token}: {e:#}"))?;
            }
        }
        self.update_mask().context("response_format")
    }
}

#[cfg(test)]
#[path = "../tests/unit/serve/structured.rs"]
mod tests;
