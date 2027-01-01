use super::*;
use crate::api::{
    ChatRequest, Defaults, ImagePolicy, Prepared, ThinkingDefaults, prepare_chat,
};
use lily::kernels::sample::SamplingParams;

const BLANK_LINE: u32 = 256;
const OPEN_KEY: u32 = 257;
const END: u32 = 258;
const END_OF_TEXT: u32 = 259;
const THINK: u32 = 260;
const THINK_END: u32 = 261;

/// A byte-level vocabulary: ids 0..256 are the single bytes, then the
/// merges `"\n\n"` and `{"` and the markup tokens. The chat template is
/// `template`.
fn tokenizer(template: &str) -> Tokenizer {
    let mut next = 0x100;
    let mut vocab = serde_json::Map::new();
    let mut spell = Vec::new();
    for byte in 0..=255u8 {
        let own = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let c = if own { u32::from(byte) } else { next };
        next += u32::from(!own);
        let c = char::from_u32(c).unwrap().to_string();
        vocab.insert(c.clone(), json!(byte));
        spell.push(c);
    }
    let line = &spell[usize::from(b'\n')];
    vocab.insert(format!("{line}{line}"), json!(BLANK_LINE));
    vocab.insert("{\"".into(), json!(OPEN_KEY));
    let added = [
        (END, "<|im_end|>", true),
        (END_OF_TEXT, "<|endoftext|>", true),
        (THINK, "<think>", false),
        (THINK_END, "</think>", false),
    ]
    .map(|(id, content, special)| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": special})
    });
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false,
        "trim_offsets": true, "use_regex": false});
    let spec = json!({
        "version": "1.0",
        "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab,
                  "merges": [format!("{line} {line}"), "{ \""]},
        "pre_tokenizer": byte_level,
        "decoder": byte_level,
    });
    let inner = tokenizers::Tokenizer::from_bytes(spec.to_string().as_bytes()).unwrap();
    Tokenizer::new(inner, &Value::Null, template.into()).unwrap()
}

fn grammars() -> Grammars {
    Grammars::new(&[END, END_OF_TEXT])
}

fn compile(schema: Value) -> Result<Structured> {
    grammars().compile(&tokenizer(""), schema, false)
}

fn error(schema: Value) -> String {
    format!("{:#}", compile(schema).unwrap_err())
}

/// The ids the next draw may return.
fn allowed(constraint: &Structured) -> Vec<u32> {
    let mask = constraint.mask().expect("a mask").to_vec();
    (0..mask.len() as u32 * 32)
        .filter(|id| mask[(id / 32) as usize] >> (id % 32) & 1 == 1)
        .collect()
}

/// Feeds `text` byte by byte, each byte checked against the mask first, and
/// says whether all of it was allowed.
fn takes(constraint: &mut Structured, text: &str) -> bool {
    text.bytes().all(|byte| {
        let ok = allowed(constraint).contains(&u32::from(byte));
        if ok {
            constraint.accept(u32::from(byte)).unwrap();
        }
        ok
    })
}

/// Whether `text` is a whole answer: allowed, and each stop token may follow.
fn is_answer(schema: &Value, text: &str) -> bool {
    let mut constraint = compile(schema.clone()).unwrap();
    takes(&mut constraint, text)
        && [END, END_OF_TEXT].iter().all(|id| allowed(&constraint).contains(id))
}

#[test]
fn json_object_takes_any_object_and_nothing_else() {
    let schema = requested_schema(&json!({"type": "json_object"})).unwrap().unwrap();
    assert!(is_answer(&schema, "{}"));
    let nested = "{\"a\": [1, -2.5e3, null, true], \"\u{17c}\": {\"b\": \"\\n\"}}";
    assert!(is_answer(&schema, nested));
    for text in ["[1]", "\"a\"", "1", "Sure", "{a", "{\"a\":}", "{}{"] {
        assert!(!is_answer(&schema, text), "{text}");
    }
}

#[test]
fn json_schema_holds_the_answer_to_the_schema() {
    let format = json!({"type": "json_schema", "json_schema": {"name": "row", "schema": {
        "$defs": {"unit": {"enum": ["kg", "lb"]}},
        "type": "object",
        "properties": {
            "weight": {"type": "integer", "multipleOf": 5},
            "unit": {"$ref": "#/$defs/unit"},
        },
        "required": ["weight", "unit"],
        "additionalProperties": false,
    }}});
    let schema = requested_schema(&format).unwrap().unwrap();
    assert!(is_answer(&schema, r#"{"weight": 85, "unit": "kg"}"#));
    for text in [
        "{}",
        r#"{"weight": 85}"#,
        r#"{"weight": 84, "unit": "kg"}"#,
        r#"{"weight": 85, "unit": "st"}"#,
        r#"{"weight": 85, "unit": "kg", "more": 1}"#,
    ] {
        assert!(!is_answer(&schema, text), "{text}");
    }
}

#[test]
fn a_token_is_judged_by_all_its_bytes_and_markup_is_never_text() {
    let mut constraint = compile(json!({"type": "object"})).unwrap();
    assert_eq!(allowed(&constraint), [u32::from(b'{'), OPEN_KEY]);
    constraint.accept(OPEN_KEY).unwrap();
    let inside = allowed(&constraint);
    assert!(inside.contains(&u32::from(b'<')), "the text of a marker is text");
    for id in [END, END_OF_TEXT, THINK, THINK_END, BLANK_LINE] {
        assert!(!inside.contains(&id), "token {id} inside a string");
    }
}

#[test]
fn a_token_the_grammar_does_not_allow_is_an_error() {
    let mut constraint = compile(json!({"type": "object"})).unwrap();
    assert!(constraint.accept(u32::from(b'x')).is_err());
    let mut constraint = compile(json!({"type": "object"})).unwrap();
    assert!(constraint.accept(100_000).is_err(), "past the vocabulary");
}

#[test]
fn the_grammar_waits_for_the_end_of_the_reasoning() {
    let start = || {
        let schema = json!({"type": "object"});
        grammars().compile(&tokenizer(""), schema, true).unwrap()
    };
    let braces = [u32::from(b'{'), OPEN_KEY];
    let line = u32::from(b'\n');

    let mut constraint = start();
    for token in [u32::from(b'x'), line, OPEN_KEY] {
        assert!(constraint.mask().is_none(), "free while thinking");
        constraint.accept(token).unwrap();
    }
    constraint.accept(THINK_END).unwrap();
    assert_eq!(allowed(&constraint), [line, braces[0], BLANK_LINE, braces[1]]);

    // The blank line as one token or as two, or no blank line at all.
    let mut merged = constraint.clone();
    merged.accept(BLANK_LINE).unwrap();
    assert!(takes(&mut merged, "{}"));
    let mut split = constraint.clone();
    split.accept(line).unwrap();
    split.accept(line).unwrap();
    assert_eq!(allowed(&split), braces, "no third line end");
    assert!(takes(&mut constraint, "{}"));
    assert_eq!(allowed(&constraint), [END, END_OF_TEXT]);
}

#[test]
fn a_schema_that_cannot_be_enforced_is_refused() {
    for schema in [
        json!({"type": "nope"}),
        json!({"type": "array", "uniqueItems": true}),
        json!({"$ref": "https://example.com/schema.json"}),
        json!({"type": "string", "pattern": "("}),
        json!({"type": "integer", "minimum": 3, "maximum": 2}),
    ] {
        let e = error(schema.clone());
        assert!(e.starts_with("response_format schema: "), "{schema}: {e}");
    }
}

#[test]
fn llguidance_options_in_a_schema_are_not_the_clients_to_set() {
    let schema = json!({"type": "object", "x-guidance": {"whitespace_flexible": "no"}});
    assert!(is_answer(&schema, "{ }"));
}

#[test]
fn pathological_multiples_are_refused_before_they_are_compiled() {
    let field =
        |multiple: Value| json!({"properties": {"a": {"multipleOf": multiple}}});
    // guidance-ai/llguidance#519.
    for multiple in [
        json!(1_000_003),
        json!(10_007),
        json!(4_294_967_295u32),
        json!(1e300),
        json!(1e-300),
        json!(1.0001),
        json!(0.123_456_789),
    ] {
        assert!(error(field(multiple.clone())).contains("multipleOf"), "{multiple}");
    }
    for multiple in [json!(0), json!(-5)] {
        assert!(error(field(multiple)).contains("above 0"));
    }
    // Small ones that merge into a large one, also through a reference.
    let merged = json!({"allOf": [{"multipleOf": 997}, {"multipleOf": 991}]});
    assert!(error(merged).contains("common multiple"));
    let referred = json!({
        "$defs": {"m": {"type": "integer", "multipleOf": 997}},
        "properties": {"a": {"$ref": "#/$defs/m", "multipleOf": 991}},
    });
    assert!(error(referred).contains("common multiple"));
}

#[test]
fn everyday_multiples_are_enforced() {
    for (multiple, good, bad) in [
        (json!(0.01), "19.99", "19.999"),
        (json!(0.5), "-2.5", "-2.4"),
        (json!(15), "45", "44"),
        (json!(1000), "7000", "7100"),
        (json!(10_000), "20000", "21000"),
    ] {
        let schema = json!({"type": "number", "multipleOf": multiple});
        assert!(is_answer(&schema, good), "{good} is a multiple of {multiple}");
        assert!(!is_answer(&schema, bad), "{bad} is no multiple of {multiple}");
    }
}

#[test]
fn non_finite_multiple_of_is_refused_without_looping() {
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let err = decimal(bad).unwrap_err().to_string();
        assert!(err.contains("above 0"), "{bad}: {err}");
    }
}

fn wide_object_schema(count: usize, required_all: bool) -> Value {
    let mut properties = serde_json::Map::with_capacity(count);
    let mut required = Vec::new();
    for i in 0..count {
        let name = format!("p{i}");
        properties.insert(name.clone(), json!({"type": "integer"}));
        if required_all {
            required.push(Value::String(name));
        }
    }
    let mut schema = serde_json::Map::new();
    schema.insert("type".into(), json!("object"));
    schema.insert("properties".into(), Value::Object(properties));
    if required_all {
        schema.insert("required".into(), Value::Array(required));
    }
    schema.insert("additionalProperties".into(), json!(false));
    Value::Object(schema)
}

#[test]
fn wide_object_schemas_are_refused_before_compile() {
    // Just past the per-object limit.
    let err = error(wide_object_schema(MAX_OBJECT_PROPERTIES + 1, false));
    assert!(err.contains("too many"), "{err}");

    // 15 000 properties would overflow a 2 MiB HTTP worker thread stack inside
    // llguidance's recursive ordered_sequence if it reached compilation.
    let err = error(wide_object_schema(15_000, false));
    assert!(
        err.contains("too large")
            || err.contains("too many")
            || err.contains("too complex"),
        "{err}"
    );

    // Wide `required` without `properties` also expands ordered_sequence.
    let req_only = json!({
        "type": "object",
        "required": (0..MAX_OBJECT_PROPERTIES + 1).map(|i| format!("r{i}")).collect::<Vec<_>>(),
    });
    assert!(error(req_only).contains("too many"));

    // Wide `const` object compiles into an ObjectSchema in llguidance.
    let mut const_obj = serde_json::Map::new();
    for i in 0..=MAX_OBJECT_PROPERTIES {
        const_obj.insert(format!("k{i}"), json!(1));
    }
    assert!(error(json!({"const": Value::Object(const_obj)})).contains("too many"));

    // Multiple objects merged via `allOf` past the schema-wide property cap.
    let split = json!({
        "allOf": [
            wide_object_schema(200, false),
            wide_object_schema(200, false),
            wide_object_schema(200, false),
        ]
    });
    assert!(error(split).contains("too many"));

    // An object right at the per-object limit still compiles and enforces
    // without overflowing the worker stack or tripping parser limits.
    let at_limit = wide_object_schema(MAX_OBJECT_PROPERTIES, false);
    assert!(is_answer(&at_limit, r#"{"p0": 1, "p255": 2}"#));
}

#[test]
fn wide_bounded_property_schemas_are_refused_before_compile() {
    // Direct minProperties: 1 / maxProperties: 1 with optional properties and
    // additionalProperties: false triggers quadratic expansion in llguidance.
    for (keyword, count) in [
        ("minProperties", MAX_BOUNDED_PROPERTIES + 1),
        ("maxProperties", MAX_BOUNDED_PROPERTIES + 1),
        ("minProperties", 2_000),
    ] {
        let mut schema = wide_object_schema(count, false);
        schema.as_object_mut().unwrap().insert(keyword.into(), json!(1));
        let err = error(schema);
        assert!(
            err.contains("minProperties/maxProperties")
                || err.contains("too large")
                || err.contains("too complex")
                || err.contains("too many"),
            "{keyword} ({count}): {err}"
        );
    }

    // `allOf` merging properties from sibling objects onto a separate
    // `minProperties: 1` branch must also be caught.
    let split_bounded = json!({
        "allOf": [
            wide_object_schema(25, false),
            wide_object_schema(25, false),
            wide_object_schema(25, false),
            {"minProperties": 1, "additionalProperties": false},
        ]
    });
    let err = error(split_bounded);
    assert!(err.contains("minProperties/maxProperties"), "{err}");

    // A schema right at the bounded limit with minProperties: 1 still compiles
    // cleanly without OOM or hitting parser limits.
    let mut at_bounded = wide_object_schema(MAX_BOUNDED_PROPERTIES, false);
    at_bounded.as_object_mut().unwrap().insert("minProperties".into(), json!(1));
    assert!(is_answer(&at_bounded, r#"{"p0": 1}"#));
    assert!(!is_answer(&at_bounded, "{}"));
}

#[test]
fn deeply_nested_schemas_are_refused_before_compile() {
    let mut deep = json!({"type": "integer"});
    for _ in 0..=MAX_SCHEMA_DEPTH {
        deep = json!({"type": "array", "items": deep});
    }
    let err = error(deep);
    assert!(err.contains("deeply nested"), "{err}");

    // Moderate nesting well inside the cap still compiles.
    let mut ok = json!({"type": "integer"});
    for _ in 0..6 {
        ok = json!({"type": "array", "items": ok});
    }
    assert!(is_answer(&ok, "[[[[[[1]]]]]]"));
}

#[test]
fn oversized_schemas_are_refused_before_compile() {
    // Byte-size cap (oversized description string, flat structure).
    let big_bytes = json!({
        "type": "string",
        "description": "a".repeat(MAX_SCHEMA_BYTES + 1),
    });
    let err = error(big_bytes);
    assert!(err.contains("too large"), "{err}");

    // Node-count cap (compact enum well below MAX_SCHEMA_BYTES, depth 2).
    let many_nodes = json!({
        "enum": (0..MAX_SCHEMA_NODES + 1).collect::<Vec<_>>(),
    });
    let err = error(many_nodes);
    assert!(err.contains("too complex"), "{err}");
}

#[test]
fn server_parser_limits_are_tightened() {
    let mut factory = grammars().build(&tokenizer("")).unwrap();
    let limits = factory.limits_mut();
    assert_eq!(limits.max_items_in_row, MAX_ITEMS_IN_ROW);
    assert_eq!(limits.initial_lexer_fuel, INITIAL_LEXER_FUEL);
    assert_eq!(limits.step_lexer_fuel, STEP_LEXER_FUEL);
    assert_eq!(limits.max_lexer_states, MAX_LEXER_STATES);
    assert_eq!(limits.max_grammar_size, MAX_GRAMMAR_SIZE);
    assert_eq!(limits.step_max_items, STEP_MAX_ITEMS);
    assert!(!limits.verbose_errors);
}

fn prepare(template: &str, thinking: bool, fields: Value) -> Result<Prepared> {
    let mut request = json!({"messages": [{"role": "user", "content": "a"}]});
    request.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
    let request: ChatRequest = serde_json::from_value(request)?;
    let defaults = Defaults {
        sampling: SamplingParams::greedy(),
        thinking,
        reasoning_effort: None,
        thinking_controls: ThinkingDefaults::default(),
        tool_loop_max_repeats: 0,
    };
    let images = ImagePolicy::unavailable("none");
    prepare_chat(request, &tokenizer(template), &defaults, 4096, &images, &grammars())
}

const PLAIN: &str = "{{ messages[0].content }}";
const THINKING: &str = "{{ messages[0].content }}<think>\n";

#[test]
fn a_request_without_a_format_carries_no_constraint() {
    for fields in [
        json!({}),
        json!({"response_format": null}),
        json!({"response_format": {"type": "text"}}),
    ] {
        let p = prepare(PLAIN, false, fields.clone()).unwrap();
        assert!(p.constraint.is_none(), "{fields}");
        assert!(!p.sampling.masked, "{fields}");
        assert!(!p.thinking.strict_thinking, "{fields}");
    }
}

#[test]
fn a_format_constrains_from_where_the_prompt_leaves_the_model() {
    let fields = json!({"response_format": {"type": "json_object"}});
    let p = prepare(PLAIN, true, fields.clone()).unwrap();
    assert!(!p.thinking_open, "the template opened no reasoning");
    assert!(p.constraint.unwrap().mask().is_some());

    let p = prepare(THINKING, true, fields).unwrap();
    assert!(p.thinking_open);
    assert!(p.thinking.strict_thinking, "an end inside the reasoning closes it");
    assert!(p.constraint.unwrap().mask().is_none());
}

#[test]
fn a_format_that_cannot_be_served_is_refused() {
    let object = json!({"type": "json_object"});
    let tools = json!([{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object"}}}]);
    for (fields, message) in [
        (
            json!({"response_format": {"type": "grammar"}}),
            "\"grammar\" is not supported",
        ),
        (json!({"response_format": {}}), "\"\" is not supported"),
        (
            json!({"response_format": {"type": "json_schema"}}),
            "needs json_schema.schema",
        ),
        (
            json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "a", "schema": true}}}),
            "must be a JSON object",
        ),
        (
            json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "a", "schema": {"type": "nope"}}}}),
            "response_format schema: ",
        ),
        (
            json!({"response_format": {"type": "json_schema", "json_schema": {
                "name": "a", "schema": {"type": "integer", "multipleOf": 1_000_003}}}}),
            "multipleOf",
        ),
        (json!({"response_format": object, "tools": tools}), "combined with tools"),
        (json!({"response_format": object, "ignore_eos": true}), "ignore_eos"),
    ] {
        let e = format!("{:#}", prepare(PLAIN, false, fields.clone()).unwrap_err());
        assert!(e.contains(message), "{fields}: {e}");
    }
}

/// What a step of a constrained answer costs the host: [`TokenConstraint::accept`]
/// checks one token and computes the mask of the next. Reads the tokenizer
/// of the checkpoint only.
#[test]
#[ignore = "timing only, requires LILY_MODEL_DIR_FLASH"]
fn mask_timing() {
    use std::time::Instant;
    let dir = std::env::var("LILY_MODEL_DIR_FLASH").expect("LILY_MODEL_DIR_FLASH");
    let tokenizer = Tokenizer::from_model_dir(dir.as_ref()).unwrap();
    let grammars = Grammars::new(tokenizer.stop_tokens());
    let schema = json!({"type": "object", "properties": {
        "name": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "price": {"type": "number", "multipleOf": 0.01},
        "unit": {"enum": ["kg", "lb", "piece"]},
        "notes": {"type": "string"},
    }, "required": ["name", "tags", "price", "unit", "notes"],
       "additionalProperties": false});
    let text = "{\"name\": \"Za\u{17c}\u{f3}\u{142}\u{107} \u{1f980}\", \"tags\": [\"a b\", \"c\\nd\"], \
        \"price\": 1234.56, \"unit\": \"piece\", \"notes\": \"The quick brown fox \
        jumps over the lazy dog, twice; then it says \\\"done\\\" and sleeps.\"}";
    let ids = tokenizer.encode(text).unwrap();
    for (what, schema) in [("object", json!({"type": "object"})), ("schema", schema)] {
        let start = Instant::now();
        let compiled = grammars.compile(&tokenizer, schema, false).unwrap();
        let compile = start.elapsed();
        let mut steps = Vec::new();
        for _ in 0..50 {
            let mut constraint = compiled.clone();
            for &id in &ids {
                let start = Instant::now();
                constraint.accept(id).unwrap();
                steps.push(start.elapsed());
            }
            let end = tokenizer.stop_tokens()[0];
            assert!(allowed(&constraint).contains(&end), "the answer is whole");
        }
        steps.sort();
        println!(
            "{what}: compile {compile:?} (the first builds the vocabulary), {} steps of \
             {} ids: p50 {:?}, p99 {:?}, max {:?}",
            steps.len(),
            compiled.vocab,
            steps[steps.len() / 2],
            steps[steps.len() * 99 / 100],
            steps[steps.len() - 1],
        );
    }
}
