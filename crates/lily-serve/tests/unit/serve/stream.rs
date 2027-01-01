use super::*;

/// A toy detokenizer: ids index a table of strings; ids >= 1000 are raw
/// bytes (id - 1000) so multi-byte code points can be split across tokens.
fn detok(table: &'static [&'static str]) -> impl FnMut(&[u32]) -> Result<String> {
    move |ids: &[u32]| {
        let mut bytes = Vec::new();
        for &id in ids {
            if id >= 1000 {
                bytes.push((id - 1000) as u8);
            } else {
                bytes.extend_from_slice(table[id as usize].as_bytes());
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn run(
    parser: &mut OutputParser<impl FnMut(&[u32]) -> Result<String>>,
    ids: &[u32],
) -> Vec<Event> {
    let mut events = Vec::new();
    for &id in ids {
        events.extend(parser.push(id).expect("push"));
        if parser.stopped {
            break;
        }
    }
    events.extend(parser.finish());
    events
}

fn text_of(events: &[Event]) -> (String, String, Vec<ParsedToolCall>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = Vec::new();
    for e in events {
        match e {
            Event::Reasoning(t) => reasoning.push_str(t),
            Event::Content(t) => content.push_str(t),
            Event::ToolCall(c) => calls.push(c.clone()),
        }
    }
    (reasoning, content, calls)
}

const TABLE: &[&str] = &[
    "Hello",
    " world",
    "\n",
    "</think>",
    "\n\n",
    "<tool_call>",
    "</tool_call>",
    "<function=f>",
    "<parameter=x>",
    "</parameter>",
    "</function>",
    "<",
    "/think",
    ">",
    "STOP",
    "ab",
    "The answer",
    "<tool",
    "_call>",
    "```",
    "````",
    "~~~",
    "Act now.",
    " in",
];

#[test]
fn reasoning_then_content_split_and_trimmed() {
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: true,
            tools: None,
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    );
    // "Hello world\n</think>\n\nThe answer"
    let events = run(&mut p, &[0, 1, 2, 3, 4, 16]);
    let (reasoning, content, calls) = text_of(&events);
    assert_eq!(reasoning, "Hello world");
    assert_eq!(content, "The answer");
    assert!(calls.is_empty());
}

#[test]
fn think_end_split_across_tokens_is_still_found() {
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: true,
            tools: None,
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    );
    // "Hello" "<" "/think" ">" " world"
    let events = run(&mut p, &[0, 11, 12, 13, 1]);
    let (reasoning, content, _) = text_of(&events);
    assert_eq!(reasoning, "Hello");
    assert_eq!(content, " world");
    // The partial "<" must not have been emitted as reasoning early.
    assert_eq!(events[0], Event::Reasoning("Hello".into()));
}

#[test]
fn tool_call_block_becomes_a_call_and_surrounding_text_is_content() {
    let tools = ToolSchema::from_request(&[
        serde_json::json!({"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"x": {"type": "integer"}}}}}),
    ])
    .unwrap();
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: false,
            tools: Some(tools),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    );
    // "The answer\n\n<tool_call>\n<function=f>\n<parameter=x>\nab\n</parameter>\n</function>\n</tool_call>"
    let ids = [16, 4, 5, 2, 7, 2, 8, 2, 15, 2, 9, 2, 10, 2, 6];
    let events = run(&mut p, &ids);
    let (_, content, calls) = text_of(&events);
    assert_eq!(content, "The answer");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "f");
    assert_eq!(calls[0].arguments, r#"{"x":"ab"}"#);
    assert_eq!(p.tool_calls_emitted(), 1);
}

#[test]
fn split_tool_start_marker_is_held_back_then_recognised() {
    let tools = ToolSchema::from_request(&[
        serde_json::json!({"type": "function", "function": {"name": "f"}}),
    ])
    .unwrap();
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: false,
            tools: Some(tools),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    );
    // "Hello" "<tool" "_call>" "<function=f>" "</function>" "</tool_call>"
    let events = run(&mut p, &[0, 17, 18, 7, 10, 6]);
    let (_, content, calls) = text_of(&events);
    assert_eq!(content, "Hello");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, "{}");
}

#[test]
fn unterminated_tool_block_is_returned_as_content() {
    let tools = ToolSchema::from_request(&[
        serde_json::json!({"type": "function", "function": {"name": "f"}}),
    ])
    .unwrap();
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: false,
            tools: Some(tools),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    );
    let events = run(&mut p, &[5, 2, 7]);
    let (_, content, calls) = text_of(&events);
    assert_eq!(content, "<tool_call>\n<function=f>");
    assert!(calls.is_empty());
}

#[test]
fn stop_strings_truncate_and_stop() {
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: false,
            tools: None,
            stop_strings: vec!["STOP".into()],
            raw: false,
            tool_call_ends_thinking: false,
        },
    );
    let events = run(&mut p, &[0, 1, 14, 0, 0]);
    let (_, content, _) = text_of(&events);
    assert_eq!(content, "Hello world");
    assert!(p.stopped);
    // Streaming holds back stop-length text: nothing after "Hello world" leaks.
    assert!(
        events.iter().all(|e| !matches!(e, Event::Content(t) if t.contains("STOP")))
    );
}

#[test]
fn multibyte_codepoints_split_over_tokens_are_not_emitted_partially() {
    // "é" is 0xC3 0xA9.
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: false,
            tools: None,
            stop_strings: vec![],
            raw: true,
            tool_call_ends_thinking: false,
        },
    );
    let events = run(&mut p, &[0, 1000 + 0xC3, 1000 + 0xA9, 1]);
    let (_, content, _) = text_of(&events);
    assert_eq!(content, "Helloé world");
    assert!(
        events
            .iter()
            .all(|e| !matches!(e, Event::Content(t) if t.contains('\u{FFFD}')))
    );
}

#[test]
fn raw_mode_ignores_markers() {
    let mut p = OutputParser::new(
        detok(TABLE),
        ParserConfig {
            thinking_open: true,
            tools: None,
            stop_strings: vec![],
            raw: true,
            tool_call_ends_thinking: false,
        },
    );
    let events = run(&mut p, &[0, 3, 5]);
    let (reasoning, content, _) = text_of(&events);
    assert_eq!(reasoning, "");
    assert_eq!(content, "Hello</think><tool_call>");
}

#[test]
fn reasoning_tokens_count_the_block_and_its_closing_tag() {
    let config = |thinking_open| ParserConfig {
        thinking_open,
        tools: None,
        stop_strings: vec![],
        raw: false,
        tool_call_ends_thinking: false,
    };
    // "Hello world\n</think>\n\nThe answer": four tokens up to and
    // including `</think>`, two after it.
    let mut p = OutputParser::new(detok(TABLE), config(true));
    run(&mut p, &[0, 1, 2, 3, 4, 16]);
    assert_eq!(p.reasoning_tokens(), 4);
    // A `</think>` split over three tokens counts all three.
    let mut p = OutputParser::new(detok(TABLE), config(true));
    run(&mut p, &[0, 11, 12, 13, 1]);
    assert_eq!(p.reasoning_tokens(), 4);
    // Cut off before the block closed: everything was reasoning.
    let mut p = OutputParser::new(detok(TABLE), config(true));
    run(&mut p, &[0, 1, 0]);
    assert_eq!(p.reasoning_tokens(), 3);
    // No open block (thinking off): none.
    let mut p = OutputParser::new(detok(TABLE), config(false));
    run(&mut p, &[0, 3, 16]);
    assert_eq!(p.reasoning_tokens(), 0);
}

fn reasoning_with_tools(tool_call_ends_thinking: bool) -> ParserConfig {
    ParserConfig {
        thinking_open: true,
        tools: Some(
            ToolSchema::from_request(&[
                serde_json::json!({"type": "function", "function": {"name": "f"}}),
            ])
            .unwrap(),
        ),
        stop_strings: vec![],
        raw: false,
        tool_call_ends_thinking,
    }
}

/// The response-side safety net: with the rule on, a `<tool_call>` at a
/// line start inside the reasoning block ends it and is parsed as a call,
/// the way vLLM's Qwen3 reasoning parser treats it.
#[test]
fn a_tool_call_at_a_line_start_ends_the_reasoning_with_the_rule_on() {
    // "Hello world\n<tool_call>\n<function=f>\n</function>\n</tool_call>"
    let ids = [0, 1, 2, 5, 2, 7, 2, 10, 2, 6];
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, content, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(reasoning, "Hello world");
    assert_eq!(content, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "f");
    // The block's tokens, the `<tool_call>` that closed it included.
    assert_eq!(p.reasoning_tokens(), 4);

    // Split across tokens ("<tool" "_call>") and right at the block's start.
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, _, calls) = text_of(&run(&mut p, &[17, 18, 7, 10, 6]));
    assert_eq!(reasoning, "");
    assert_eq!(calls.len(), 1);

    // After the decode-time close the stream is the trained shape and the
    // ordinary `</think>` path takes it.
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, content, calls) = text_of(&run(&mut p, &[0, 2, 3, 4, 5, 7, 10, 6]));
    assert_eq!((reasoning.as_str(), content.as_str(), calls.len()), ("Hello", "", 1));
}

#[test]
fn a_tool_call_stays_reasoning_mid_line_or_with_the_rule_off() {
    // Off (the default): reasoning text, byte for byte as before.
    let ids = [0, 1, 2, 5, 2, 7, 2, 10, 2, 6];
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(false));
    let (reasoning, content, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(
        reasoning,
        "Hello world\n<tool_call>\n<function=f>\n</function>\n</tool_call>"
    );
    assert_eq!((content.as_str(), calls.len()), ("", 0));

    // On, but mid-line: "Hello<tool_call>..." stays reasoning.
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, _, calls) = text_of(&run(&mut p, &[0, 5, 7, 10, 6]));
    assert!(reasoning.starts_with("Hello<tool_call>"), "{reasoning:?}");
    assert_eq!(calls.len(), 0);
}

#[test]
fn a_tool_call_quoted_in_a_fence_or_nested_in_a_kept_call_stays_reasoning() {
    // "```\n<tool_call>\n<function=f>\n</function>\n</tool_call>\n```\n"
    // then a real one at a line start outside the fence.
    let quoted = [19, 2, 5, 2, 7, 2, 10, 2, 6, 2, 19, 2];
    let real = [5, 7, 10, 6];
    let ids: Vec<u32> = quoted.iter().chain(&real).copied().collect();
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, _, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(
        reasoning, "```\n<tool_call>\n<function=f>\n</function>\n</tool_call>\n```",
        "the fenced example is reasoning"
    );
    assert_eq!(calls.len(), 1, "the call after the fence ends the block");

    // A mention mid-line opens no call: the call on the next line ends
    // the block. "Hello<tool_call>\n<tool_call><function=f></function></tool_call>"
    let ids = [0, 5, 2, 5, 7, 10, 6];
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, _, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(reasoning, "Hello<tool_call>");
    assert_eq!(calls.len(), 1, "the call on its own line closes");
}

/// The fences of `fenced`, an unmatched `<tool_call>` line inside them,
/// then `closing` and a real call: the decode-time control's own fence
/// rules ([`lily::thinking::ReasoningScan`]).
fn fenced_then_real(fenced: &[u32], closing: &[u32]) {
    let ids: Vec<u32> = fenced
        .iter()
        .chain(&[5, 2])
        .chain(closing)
        .chain(&[5, 7, 10, 6])
        .copied()
        .collect();
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, _, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(calls.len(), 1, "{fenced:?}: the call after the fence: {reasoning:?}");
    assert!(!reasoning.contains("<function=f>"), "{fenced:?}: {reasoning:?}");
}

#[test]
fn fences_follow_commonmark_for_the_tool_call_rule() {
    // "```\n" ... "```\n"
    fenced_then_real(&[19, 2], &[19, 2]);
    // A four-backtick fence holding a three-backtick line: "````\n```\n"
    // ... "````\n".
    fenced_then_real(&[20, 2, 19, 2], &[20, 2]);
    // Tildes, with backticks inside: "~~~\n```\n" ... "~~~\n".
    fenced_then_real(&[21, 2, 19, 2], &[21, 2]);
    // A three-backtick line does not close the four-backtick fence: the
    // call after it is still quoted.
    let ids = [20, 2, 19, 2, 5, 7, 10, 6];
    let mut p = OutputParser::new(detok(TABLE), reasoning_with_tools(true));
    let (reasoning, _, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(calls.len(), 0, "{reasoning:?}");
}

/// After a budget's close the content is parsed as usual: a stop string
/// there ends it. "Hello\nAct now.\n</think>\n\nThe answer inSTOP world"
#[test]
fn a_stop_string_after_a_budget_close_ends_the_content() {
    let config = ParserConfig {
        thinking_open: true,
        tools: None,
        stop_strings: vec!["STOP".into()],
        raw: false,
        tool_call_ends_thinking: false,
    };
    let mut p = OutputParser::new(detok(TABLE), config);
    let events = run(&mut p, &[0, 2, 22, 2, 3, 4, 16, 23, 14, 1]);
    let (reasoning, content, _) = text_of(&events);
    assert_eq!(reasoning, "Hello\nAct now.");
    assert_eq!(content, "The answer in");
    assert!(p.stopped);
}

/// The tool-call grammar is the model's: a GLM call is a call under GLM's
/// grammar and the raw block under Qwen's (the default), and prose in a
/// `<tool_call>` block is text under both.
#[test]
fn tool_calls_parse_in_the_model_s_grammar() {
    use crate::tools::ToolGrammar;
    static GLM: &[&str] = &[
        "<tool_call>",
        "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
        "</tool_call>",
        "some prose",
        "noargs",
    ];
    let tools = Some(
        ToolSchema::from_request(&[serde_json::json!({"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }})])
        .unwrap(),
    );
    let config = || ParserConfig {
        thinking_open: false,
        tools: tools.clone(),
        stop_strings: vec![],
        raw: false,
        tool_call_ends_thinking: false,
    };
    let parse = |grammar: Option<ToolGrammar>, ids: &[u32]| {
        let mut p = OutputParser::new(detok(GLM), config());
        if let Some(g) = grammar {
            p = p.with_tool_grammar(g);
        }
        text_of(&run(&mut p, ids))
    };
    let (_, content, calls) = parse(Some(ToolGrammar::Glm), &[0, 1, 2]);
    assert_eq!(calls.len(), 1, "{content:?}");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    let (_, _, calls) = parse(Some(ToolGrammar::Glm), &[0, 4, 2]);
    assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("noargs", "{}"));
    for grammar in [None, Some(ToolGrammar::Qwen)] {
        let (_, content, calls) = parse(grammar, &[0, 1, 2]);
        assert!(calls.is_empty());
        assert!(content.contains("get_weather<arg_key>"), "{content:?}");
    }
    for grammar in [Some(ToolGrammar::Glm), Some(ToolGrammar::Qwen)] {
        let (_, content, calls) = parse(grammar, &[0, 3, 2]);
        assert!(calls.is_empty(), "prose became a call under {grammar:?}");
        assert!(content.contains("some prose"), "{content:?}");
    }
}

/// DeepSeek V4's DSML block: its start marker split over tokens, two
/// invokes in one block, typed and string parameters.
#[test]
fn dsml_block_of_two_invokes_becomes_two_calls() {
    const DS: &[&str] = &[
        "Let me check.",
        "\n\n<｜DSML｜tool",
        "_calls>\n<｜DSML｜invoke name=\"f\">\n",
        "<｜DSML｜parameter name=\"x\" string=\"false\">3</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n<｜DSML｜invoke name=\"g\">\n",
        "<｜DSML｜parameter name=\"s\" string=\"true\">a <b> &</｜DSML｜parameter>\n",
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    ];
    let tools = ToolSchema::from_request(&[
        serde_json::json!({"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"x": {"type": "integer"}}}}}),
        serde_json::json!({"type": "function", "function": {
        "name": "g", "parameters": {"properties": {"s": {"type": "string"}}}}}),
    ])
    .unwrap();
    let mut p = OutputParser::new(
        detok(DS),
        ParserConfig {
            thinking_open: false,
            tools: Some(tools),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Dsml);
    let events = run(&mut p, &[0, 1, 2, 3, 4, 5, 6]);
    let (_, content, calls) = text_of(&events);
    assert_eq!(content, "Let me check.");
    assert_eq!(calls.len(), 2);
    assert_eq!(
        (calls[0].name.as_str(), calls[0].arguments.as_str()),
        ("f", r#"{"x":3}"#)
    );
    assert_eq!(
        (calls[1].name.as_str(), calls[1].arguments.as_str()),
        ("g", r#"{"s":"a <b> &"}"#)
    );
    assert_eq!(p.tool_calls_emitted(), 2);
}

/// DeepSeek V4.1's spaced DSML block: `<｜DSML｜ calls>` split across tokens,
/// multiple invokes including a zero-parameter call.
#[test]
fn dsml_v41_spaced_calls_block_parses_multiple_invokes() {
    const DS41: &[&str] = &[
        "Checking.",
        "\n\n<｜DSML｜ ",
        "calls>\n<｜DSML｜ invoke name=\"f\">\n",
        "<｜DSML｜ parameter name=\"x\" string=\"false\">3</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n",
        "<｜DSML｜ parameter name=\"s\" string=\"true\">pwd</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"noop\">\n</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>",
    ];
    let tools = ToolSchema::from_request(&[
        serde_json::json!({"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"x": {"type": "integer"}}}}}),
        serde_json::json!({"type": "function", "function": {
        "name": "g", "parameters": {"properties": {"s": {"type": "string"}}}}}),
        serde_json::json!({"type": "function", "function": {
        "name": "noop", "parameters": {"properties": {}}}}),
    ])
    .unwrap();
    let mut p = OutputParser::new(
        detok(DS41),
        ParserConfig {
            thinking_open: false,
            tools: Some(tools),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::DsmlV41);
    let events = run(&mut p, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let (_, content, calls) = text_of(&events);
    assert_eq!(content, "Checking.");
    assert_eq!(calls.len(), 3);
    assert_eq!(
        (calls[0].name.as_str(), calls[0].arguments.as_str()),
        ("f", r#"{"x":3}"#)
    );
    assert_eq!(
        (calls[1].name.as_str(), calls[1].arguments.as_str()),
        ("g", r#"{"s":"pwd"}"#)
    );
    assert_eq!(
        (calls[2].name.as_str(), calls[2].arguments.as_str()),
        ("noop", "{}")
    );
    assert_eq!(p.tool_calls_emitted(), 3);
}

const GEMMA: &[&str] = &[
    "<|channel>",
    "thought",
    "\n",
    "Let me add.",
    "<channel|>",
    "391",
    "<|tool_call>",
    "call:get_weather{city:",
    "<|\"|>",
    "Paris",
    "}",
    "<tool_call|>",
    "<|chan",
    "nel>",
    "Done.",
];

fn gemma_parser(
    thinking_open: bool,
    tools: bool,
) -> OutputParser<impl FnMut(&[u32]) -> Result<String>> {
    OutputParser::new(
        detok(GEMMA),
        ParserConfig {
            thinking_open,
            tools: tools.then(|| {
                crate::tools::ToolSchema::from_request(&[serde_json::json!({
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object",
                        "properties": {"city": {"type": "string"}}}}
                })])
                .unwrap()
            }),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Gemma)
}

#[test]
fn gemma_thinking_channel_is_reasoning() {
    // Thinking on: "<|channel>thought\nLet me add.<channel|>391", the opener
    // split across tokens.
    let mut p = gemma_parser(true, false);
    let (r, c, _) = text_of(&run(&mut p, &[12, 13, 1, 2, 3, 4, 5]));
    assert_eq!((r.as_str(), c.as_str()), ("Let me add.", "391"));
    // Thinking on, but the model answers without a channel.
    let mut p = gemma_parser(true, false);
    let (r, c, _) = text_of(&run(&mut p, &[5, 14]));
    assert_eq!((r.as_str(), c.as_str()), ("", "391Done."));
}

#[test]
fn gemma_self_opened_channel_after_a_tool_response_is_not_content() {
    // Thinking off: "<|channel>thought\n<channel|>Done."
    let mut p = gemma_parser(false, false);
    let (r, c, _) = text_of(&run(&mut p, &[0, 1, 2, 4, 14]));
    assert_eq!((r.as_str(), c.as_str()), ("", "Done."));
}

#[test]
fn gemma_reasoning_opened_by_the_prompt_is_reasoning() {
    // After a tool response with thinking on the template ends the prompt
    // with "<|channel>thought\n": the output starts inside the block,
    // "Let me add.<channel|>391".
    let mut p = gemma_parser(true, false)
        .with_prompt_tail("<tool_response|><|channel>thought\n");
    let (r, c, _) = text_of(&run(&mut p, &[3, 4, 5]));
    assert_eq!((r.as_str(), c.as_str()), ("Let me add.", "391"));
    // A prompt that did not open it leaves the opener to the model.
    let mut p = gemma_parser(true, false).with_prompt_tail("<|turn>model\n");
    let (r, c, _) = text_of(&run(&mut p, &[12, 13, 1, 2, 3, 4, 5]));
    assert_eq!((r.as_str(), c.as_str()), ("Let me add.", "391"));
}

#[test]
fn gemma_tool_call_block_is_a_call() {
    // "<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"
    let mut p = gemma_parser(false, true);
    let (_, c, calls) = text_of(&run(&mut p, &[6, 7, 8, 9, 8, 10, 11]));
    assert_eq!(c, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
}

#[test]
fn inkling2_reasoning_followed_by_text_or_xml_tool_call() {
    const TOK: &[&str] = &[
        "<|message_model|><|content_thinking|>",
        "Let me check.",
        "<|end_message|>",
        "<|message_model|><|content_text|>",
        "Paris.",
        "<|message_model|><|content_xml|>",
        "<function=get_weather><parameter=city>Paris</parameter></function>",
    ];
    let tools = ToolSchema::from_request(&[serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    })])
    .unwrap();
    let mut p = OutputParser::new(
        detok(TOK),
        ParserConfig {
            thinking_open: true,
            tools: Some(tools.clone()),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Inkling2);
    let (r, c, calls) = text_of(&run(&mut p, &[0, 1, 2, 3, 4, 2]));
    assert_eq!((r.as_str(), c.as_str()), ("Let me check.", "Paris."));
    assert!(calls.is_empty());

    let mut p = OutputParser::new(
        detok(TOK),
        ParserConfig {
            thinking_open: true,
            tools: Some(tools),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Inkling2);
    let (r, c, calls) = text_of(&run(&mut p, &[0, 1, 2, 5, 6, 2]));
    assert_eq!((r.as_str(), c.as_str()), ("Let me check.", ""));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);

    // User stop string before <|end_message|> takes precedence over message terminator.
    const STOP_TOK: &[&str] =
        &["<|message_model|><|content_text|>", "answerSTOP<|end_message|>"];
    let mut p = OutputParser::new(
        detok(STOP_TOK),
        ParserConfig {
            thinking_open: false,
            tools: None,
            stop_strings: vec!["STOP".into()],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Inkling2);
    let (_, c, _) = text_of(&run(&mut p, &[0, 1]));
    assert_eq!(c, "answer");
    assert!(p.stopped);
}

#[test]
fn mistral5_streams_thinking_and_parallel_calls_at_eos() {
    let mut p = OutputParser::new(
        detok(&[
            "[TH",
            "INK]plan[/TH",
            "INK]ok[TOOL_",
            "CALLS]get[ARGS]",
            r#"{"key":"[TOOL_CALLS]"}[TOOL_CALLS]get[ARGS]{}"#,
        ]),
        ParserConfig {
            thinking_open: true,
            tools: Some(vec![ToolSchema {
                name: "get".into(),
                properties: Default::default(),
            }]),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Mistral5);
    let (reasoning, content, calls) = text_of(&run(&mut p, &[0, 1, 2, 3, 4]));
    assert_eq!(reasoning, "plan");
    assert_eq!(content, "ok");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].arguments, r#"{"key":"[TOOL_CALLS]"}"#);
    assert_eq!(calls[1].arguments, "{}");
}

#[test]
fn glimmer_split_headers_multiple_recipients_and_atem() {
    let schema=ToolSchema::from_request(&[serde_json::json!({"function":{"name":"f","parameters":{"properties":{"n":{"type":"integer"},"x":{"type":"string"}}}}})]).unwrap();
    let text = concat!(
        " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>checking",
        "<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">",
        "<atem:parameter name=\"x\"> 01 </atem:parameter><atem:parameter name=\"n\">2</atem:parameter>",
        "</atem:invoke></atem:function_calls><|eom|><|start|>assistant to=user<|message|>doneSTOPafter"
    );
    let mut p = OutputParser::new(
        detok(&[]),
        ParserConfig {
            thinking_open: true,
            tools: Some(schema),
            stop_strings: vec!["STOP".into()],
            raw: false,
            tool_call_ends_thinking: false,
        },
    )
    .with_tool_grammar(ToolGrammar::Glimmer);
    let ids = text.bytes().map(|b| 1000 + u32::from(b)).collect::<Vec<_>>();
    let (reasoning, body, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(reasoning, "plan");
    assert_eq!(body, "checkingdone");
    assert!(p.stopped);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap(),
        serde_json::json!({"x":" 01 ","n":2})
    );
}

#[test]
fn glimmer_keeps_plain_text_and_rejects_misdirected_calls() {
    let call = r#"<atem:function_calls><atem:invoke name="f"></atem:invoke></atem:function_calls>"#;
    for (header, body) in [
        ("", "plain text"),
        (" to=user<|message|>", call),
        (" to=other<|message|>", call),
    ] {
        let schema = ToolSchema::from_request(&[
            serde_json::json!({"function":{"name":"f","parameters":{"properties":{}}}}),
        ])
        .unwrap();
        let mut p = OutputParser::new(
            detok(&[]),
            ParserConfig {
                thinking_open: false,
                tools: Some(schema),
                stop_strings: vec![],
                raw: false,
                tool_call_ends_thinking: true,
            },
        )
        .with_tool_grammar(ToolGrammar::Glimmer);
        let ids = header
            .bytes()
            .chain(body.bytes())
            .map(|b| 1000 + u32::from(b))
            .collect::<Vec<_>>();
        let (reasoning, text, calls) = text_of(&run(&mut p, &ids));
        assert!(reasoning.is_empty() && calls.is_empty());
        assert_eq!(text, body);
    }
}

#[test]
fn glimmer_resolves_qualified_atem_names_and_tool_recipient() {
    let run_glimmer = |tools: &[serde_json::Value], text: &str| {
        let schema = ToolSchema::from_request(tools).unwrap();
        let mut p = OutputParser::new(
            detok(&[]),
            ParserConfig {
                thinking_open: false,
                tools: Some(schema),
                stop_strings: vec![],
                raw: false,
                tool_call_ends_thinking: false,
            },
        )
        .with_tool_grammar(ToolGrammar::Glimmer);
        let ids = text.bytes().map(|b| 1000 + u32::from(b)).collect::<Vec<_>>();
        text_of(&run(&mut p, &ids))
    };

    let bash_and_read = [
        serde_json::json!({"function":{"name":"bash","parameters":{"properties":{"command":{"type":"string"}}}}}),
        serde_json::json!({"function":{"name":"read","parameters":{"properties":{"path":{"type":"string"}}}}}),
    ];

    for (to, invoke) in [
        ("bash", "bash.exec"),
        ("bash", "bash.bash"),
        ("bash.bash", "bash.bash"),
        ("bash.exec", "bash.exec"),
        ("functions.bash", "functions.bash"),
        ("tool", "bash.exec"),
    ] {
        let text = format!(
            " to={to}<|message|><atem:function_calls>\n\
             <atem:invoke name=\"{invoke}\">\n\
             <atem:parameter name=\"command\">ls</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>"
        );
        let (reasoning, body, calls) = run_glimmer(&bash_and_read, &text);
        assert!(reasoning.is_empty() && body.is_empty(), "{to}/{invoke}: {body:?}");
        assert_eq!(calls.len(), 1, "{to}/{invoke}");
        assert_eq!(calls[0].name, "bash", "{to}/{invoke}");
        assert_eq!(calls[0].arguments, r#"{"command":"ls"}"#, "{to}/{invoke}");
    }

    // Exact dotted tool names take precedence over prefix/suffix fallback.
    let dotted_and_flat = [
        serde_json::json!({"function":{"name":"mcp.bash","parameters":{"properties":{"command":{"type":"string"}}}}}),
        serde_json::json!({"function":{"name":"bash","parameters":{"properties":{"command":{"type":"string"}}}}}),
    ];
    let (_, body, calls) = run_glimmer(
        &dotted_and_flat,
        " to=mcp.bash<|message|><atem:function_calls>\
         <atem:invoke name=\"mcp.bash\"><atem:parameter name=\"command\">pwd</atem:parameter></atem:invoke>\
         </atem:function_calls>",
    );
    assert!(body.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "mcp.bash");

    // Ambiguous (`bash.read`) and misdirected (`to=read` calling `bash.exec`)
    // calls must still stay plain text.
    for (to, invoke) in [("bash", "bash.read"), ("read", "bash.exec")] {
        let block = format!(
            "<atem:function_calls><atem:invoke name=\"{invoke}\"></atem:invoke></atem:function_calls>"
        );
        let text = format!(" to={to}<|message|>{block}");
        let (_, body, calls) = run_glimmer(&bash_and_read, &text);
        assert!(calls.is_empty(), "{to}/{invoke}");
        assert_eq!(body, block, "{to}/{invoke}");
    }

    // If a declared tool is literally named `tool`, `to=tool` must not match
    // another tool.
    let literal_tool = [
        serde_json::json!({"function":{"name":"tool","parameters":{"properties":{}}}}),
        serde_json::json!({"function":{"name":"bash","parameters":{"properties":{}}}}),
    ];
    let block = r#"<atem:function_calls><atem:invoke name="bash"></atem:invoke></atem:function_calls>"#;
    let (_, body, calls) =
        run_glimmer(&literal_tool, &format!(" to=tool<|message|>{block}"));
    assert!(calls.is_empty());
    assert_eq!(body, block);
}

#[test]
fn inkling2_json_tool_call_streams_as_tool_event() {
    let tools = ToolSchema::from_request(&[
        serde_json::json!({
            "function": {
                "name": "bash",
                "parameters": {"properties": {"command": {"type": "string"}}}
            }
        }),
        serde_json::json!({
            "function": {
                "name": "read",
                "parameters": {"properties": {"path": {"type": "string"}}}
            }
        }),
    ])
    .unwrap();
    let mk = |chunks: &'static [&'static str], thinking_open: bool| {
        let config = ParserConfig {
            thinking_open,
            tools: Some(tools.clone()),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: false,
        };
        let mut p = OutputParser::new(detok(chunks), config)
            .with_tool_grammar(ToolGrammar::Inkling2);
        let ids: Vec<u32> = (0..chunks.len() as u32).collect();
        text_of(&run(&mut p, &ids))
    };

    // Split opener inside tags, preceded by reasoning, followed by a second call.
    const SPLIT_MULTI: &[&str] = &[
        "<|message_model|><|content_thinking|>",
        "Need network state.",
        "<|end_message|>",
        "<|message_model|>ba",
        "sh<|content_invo",
        "ke_tool_json|>",
        r#"{"name":"bash","args":{"command":"ip -br link"}}"#,
        "<|end_message|>",
        "<|message_model|>read<|content_invoke_tool_json|>",
        r#"{"name":"read","args":{"path":"/etc/resolv.conf"}}"#,
        "<|end_message|>",
    ];
    let (r, c, calls) = mk(SPLIT_MULTI, true);
    assert_eq!(r, "Need network state.");
    assert!(c.is_empty(), "content={c:?}");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "bash");
    assert_eq!(calls[0].arguments, r#"{"command":"ip -br link"}"#);
    assert_eq!(calls[1].name, "read");
    assert_eq!(calls[1].arguments, r#"{"path":"/etc/resolv.conf"}"#);

    // Malformed JSON and recipient mismatch preserve the exact original opener.
    const BAD_JSON: &[&str] = &[
        "<|message_model|>bash<|content_invoke_tool_json|>",
        r#"{"name":"bash","args":[1,2]}"#,
        "<|end_message|>",
    ];
    let (_, c, calls) = mk(BAD_JSON, false);
    assert!(calls.is_empty());
    assert_eq!(
        c,
        concat!(
            "<|message_model|>bash<|content_invoke_tool_json|>",
            r#"{"name":"bash","args":[1,2]}"#,
            "<|end_message|>"
        )
    );

    const MISMATCH: &[&str] = &[
        "<|message_model|>read<|content_invoke_tool_json|>",
        r#"{"name":"bash","args":{"command":"id"}}"#,
        "<|end_message|>",
    ];
    let (_, c, calls) = mk(MISMATCH, false);
    assert!(calls.is_empty());
    assert_eq!(
        c,
        concat!(
            "<|message_model|>read<|content_invoke_tool_json|>",
            r#"{"name":"bash","args":{"command":"id"}}"#,
            "<|end_message|>"
        )
    );

    // Unterminated JSON call preserves its exact opening tag verbatim.
    const UNTERM: &[&str] = &[
        "<|message_model|>bash<|content_invoke_tool_json|>",
        r#"{"name":"bash","args":{"comm"#,
    ];
    let (_, c, calls) = mk(UNTERM, false);
    assert!(calls.is_empty());
    assert_eq!(
        c,
        r#"<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"comm"#
    );
}

#[test]
fn glimmer_calls_with_an_optional_string_reach_the_client() {
    let schema = ToolSchema::from_request(&[serde_json::json!({"function": {
        "name": "ls",
        "parameters": {"properties": {
            "path": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null}
        }}
    }})])
    .unwrap();
    let mut p = OutputParser::new(
        detok(&[]),
        ParserConfig {
            thinking_open: false,
            tools: Some(schema),
            stop_strings: vec![],
            raw: false,
            tool_call_ends_thinking: true,
        },
    )
    .with_tool_grammar(ToolGrammar::Glimmer);
    let text = " to=ls<|message|><atem:function_calls><atem:invoke name=\"ls\">\
                <atem:parameter name=\"path\">/tmp</atem:parameter></atem:invoke>\
                </atem:function_calls>";
    let ids = text.bytes().map(|b| 1000 + u32::from(b)).collect::<Vec<_>>();
    let (_, content, calls) = text_of(&run(&mut p, &ids));
    assert_eq!(content, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, r#"{"path":"/tmp"}"#);
}

/// The closing tag is searched from where the last search ended, so it must
/// be found wherever the tokens cut it, also after text of several bytes a
/// character and in a second block after a longer first one.
#[test]
fn a_tool_end_split_at_any_byte_is_found() {
    const OPEN: &str = "<tool_call>";
    const BODY: &str = "<function=f><parameter=x>za\u{17c}\u{f3}\u{142}\u{107} \u{ff5c}</parameter></function>";
    const END: &str = "</tool_call>";
    let schema = serde_json::json!({"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"x": {"type": "string"}}}}});
    let tools = ToolSchema::from_request(&[schema]).unwrap();
    for cut in 1..END.len() {
        let table = [OPEN, BODY, &END[..cut], &END[cut..]].map(|text| text.to_owned());
        let mut p = OutputParser::new(
            move |ids: &[u32]| Ok(ids.iter().map(|&i| &*table[i as usize]).collect()),
            ParserConfig {
                thinking_open: false,
                tools: Some(tools.clone()),
                stop_strings: vec![],
                raw: false,
                tool_call_ends_thinking: false,
            },
        );
        // The first block is longer by a second body.
        let (_, _, calls) = text_of(&run(&mut p, &[0, 1, 1, 2, 3, 0, 1, 2, 3]));
        assert_eq!(p.tool_calls_emitted(), calls.len());
        assert_eq!(
            calls.last().map(|c| &*c.arguments),
            Some("{\"x\":\"za\u{17c}\u{f3}\u{142}\u{107} \u{ff5c}\"}")
        );
    }
}

#[test]
fn a_tool_loop_withholds_the_repeated_call_and_stops() {
    let schema = serde_json::json!({"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"x": {"type": "string"}}}}});
    let config = || ParserConfig {
        thinking_open: false,
        tools: Some(ToolSchema::from_request(std::slice::from_ref(&schema)).unwrap()),
        stop_strings: vec![],
        raw: false,
        tool_call_ends_thinking: false,
    };
    let block = [5, 7, 8, 15, 9, 10, 6];
    let ids = [&block[..], &block, &block, &[0]].concat();

    let mut p = OutputParser::new(detok(TABLE), config())
        .with_tool_loop_guard(ToolLoopGuard::new(2, &[]));
    let (_, content, calls) = text_of(&run(&mut p, &ids));
    assert_eq!((content.as_str(), calls.len()), ("", 1));
    assert!(p.stopped);
    assert_eq!(p.tool_loop(), Some(("f", 2)));

    let mut off = OutputParser::new(detok(TABLE), config());
    let (_, content, calls) = text_of(&run(&mut off, &ids));
    assert_eq!((content.as_str(), calls.len()), ("Hello", 3));
    assert_eq!(off.tool_loop(), None);
}
