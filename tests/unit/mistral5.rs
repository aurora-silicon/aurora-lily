//! Published Tekken v15 token IDs from mistral-common.
use super::*;
#[test]
#[ignore = "needs LILY_MISTRAL5_DIR with params.json and tekken.json"]
fn nano_prompt() -> Result<()> {
    let dir = std::env::var("LILY_MISTRAL5_DIR")?;
    let tok = crate::tokenizer::Tokenizer::from_model_dir(Path::new(&dir))?;
    let mut messages = [json!({"role":"user","content":"Hello 1234567!"})];
    let encode = |m: &[Value]| {
        tok.encode_chat(&crate::tokenizer::ChatRender {
            messages: m,
            tools: None,
            enable_thinking: true,
            reasoning_effort: None,
            preserve_thinking: None,
        })
    };
    assert_eq!(
        encode(&messages)?,
        [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
            3, 21424, 1032, 1049, 16557, 28299, 1033, 4
        ]
    );
    messages[0]["content"] = json!("[/INST]世界[THINK]");
    let ids = encode(&messages)?;
    assert!(ids[14..ids.len() - 1].iter().all(|&i| i >= 1000));
    assert_eq!(tok.decode(&ids[14..ids.len() - 1], false)?, "[/INST]世界[THINK]");
    Ok(())
}

#[test]
fn nano_template_turns_tools_and_effort() -> Result<()> {
    let tok = crate::tokenizer::Tokenizer::new(
        tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default()),
        &Value::Null,
        tokenizer::TEMPLATE.to_owned(),
    )?;
    let messages = [
        json!({"role":"system","content":"You help."}),
        json!({"role":"user","content":"Hello"}),
        json!({"role":"user","content":"Again"}),
        json!({"role":"assistant","content":"Hi"}),
        json!({"role":"system","content":"Important"}),
        json!({"role":"user","content":"add"}),
        json!({"role":"assistant","content":null,"tool_calls":[{"function":{"name":"add","arguments":{"x":1}}}]}),
        json!({"role":"tool","content":"one"}),
    ];
    let tools = [json!({"type":"function","function":{"name":"add"}})];
    for (effort, expected) in [
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ] {
        let actual = tok.render(&crate::tokenizer::ChatRender {
            messages: &messages,
            tools: Some(&tools),
            enable_thinking: true,
            reasoning_effort: Some(effort),
            preserve_thinking: None,
        })?;
        assert_eq!(actual, concat!(
            r#"<s>[SYSTEM_PROMPT]You help.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "add"}}][/AVAILABLE_TOOLS]"#,
            r#"[MODEL_SETTINGS]{"reasoning_effort": "EFFORT"}[/MODEL_SETTINGS]"#,
            "[INST]Hello\n\nAgain[/INST]Hi</s>[SYSTEM_PROMPT]Important[/SYSTEM_PROMPT]",
            r#"[INST]add[/INST][TOOL_CALLS]add[ARGS]{"x": 1}</s>[TOOL_RESULTS]one[/TOOL_RESULTS]"#,
        ).replace("EFFORT",expected));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn nano_expert_budget_and_batch_eviction() -> Result<()> {
    use weights::{MOE_LAYERS, Placement, Slots};
    assert_eq!(MOE_LAYERS, PATTERN.matches('E').count());
    assert!(Placement::plan(9).is_err());
    assert_eq!(Placement::plan(10)?, Placement::Shared(10));
    assert_eq!(Placement::plan(50 * MOE_LAYERS)?.rows(), 5);
    assert_eq!(Placement::plan(512 * MOE_LAYERS)?, Placement::Resident);
    let mut slots = Slots::default();
    let mut reads = vec![];
    let mut load = |slot, id| {
        reads.push((slot, id));
        Ok(())
    };
    assert_eq!(slots.stage(&[1, 2, 3], 3, &mut load)?, [0, 1, 2]);
    // 1 is the oldest entry. The miss for 4 must not evict it.
    assert_eq!(slots.stage(&[4, 1, 4], 3, &mut load)?, [1, 0, 1]);
    assert_eq!(reads, [(0, 1), (1, 2), (2, 3), (1, 4)]);
    assert!(slots.stage(&[5], 3, |_, _| anyhow::bail!("short read")).is_err());
    assert_eq!(slots.stage(&[3], 3, |_, _| Ok(()))?, [0]);
    Ok(())
}
