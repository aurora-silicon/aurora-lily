use super::*;
use lily::engine::media::ImageSpan;

#[test]
fn call_ids_are_stable_per_request_and_index() {
    assert_eq!(call_id("chatcmpl-1-1", 0), call_id("chatcmpl-1-1", 0));
    assert_ne!(call_id("chatcmpl-1-1", 0), call_id("chatcmpl-1-1", 1));
    assert_ne!(call_id("chatcmpl-1-1", 0), call_id("chatcmpl-1-2", 0));
    assert!(call_id("x", 3).starts_with("call_"));
}

#[test]
fn thinking_defaults_off_where_no_control_can_end_the_block() {
    use dashboard::contract::{SettingSource, SettingValue};
    use dashboard::settings::FlagValue;

    // The vocabulary has </think>: the flag decides, given or not.
    assert!(default_thinking(true, false, true));
    assert!(default_thinking(true, true, true));
    assert!(!default_thinking(false, true, true));
    // No </think> (Gemma 4's GGUF): off by default, on when asked for.
    assert!(!default_thinking(true, false, false));
    assert!(default_thinking(true, true, false));
    assert!(!default_thinking(false, true, false));
    assert!(
        describe_thinking_defaults(&api::ThinkingDefaults::default(), None)
            .contains("chat thinking is off")
    );

    let thinking_row = |given: Option<&str>, controls: bool| {
        let flags = [FlagValue {
            name: "thinking".to_owned(),
            given: given.map(str::to_owned),
            default: Some("true".to_owned()),
        }];
        let mut listing = dashboard::settings::build(&flags, &[]);
        apply_thinking_default(&mut listing, controls);
        listing.into_iter().find(|s| s.name == "thinking").expect("thinking")
    };

    // With </think>, clap's true default stands.
    let with_controls = thinking_row(None, true);
    assert_eq!(with_controls.default, Some(SettingValue::Bool(true)));
    assert_eq!(with_controls.value, Some(SettingValue::Bool(true)));
    assert_eq!(with_controls.source, SettingSource::Default);

    // Without </think> and --thinking omitted, both default and value are false.
    let no_controls_default = thinking_row(None, false);
    assert_eq!(no_controls_default.default, Some(SettingValue::Bool(false)));
    assert_eq!(no_controls_default.flag_value, None);
    assert_eq!(no_controls_default.value, Some(SettingValue::Bool(false)));
    assert_eq!(no_controls_default.source, SettingSource::Default);

    // Explicit --thinking true/false keeps its flag value while showing false default.
    let no_controls_true = thinking_row(Some("true"), false);
    assert_eq!(no_controls_true.default, Some(SettingValue::Bool(false)));
    assert_eq!(no_controls_true.flag_value, Some(SettingValue::Bool(true)));
    assert_eq!(no_controls_true.value, Some(SettingValue::Bool(true)));
    assert_eq!(no_controls_true.source, SettingSource::Flag);

    let no_controls_false = thinking_row(Some("false"), false);
    assert_eq!(no_controls_false.default, Some(SettingValue::Bool(false)));
    assert_eq!(no_controls_false.flag_value, Some(SettingValue::Bool(false)));
    assert_eq!(no_controls_false.value, Some(SettingValue::Bool(false)));
    assert_eq!(no_controls_false.source, SettingSource::Flag);
}

#[test]
fn chunks_carry_the_openai_shape() {
    let c = chunk("id", 7, "m", json!({"content": "hi"}), Some("stop"));
    assert_eq!(c["object"], "chat.completion.chunk");
    assert_eq!(c["choices"][0]["delta"]["content"], "hi");
    assert_eq!(c["choices"][0]["finish_reason"], "stop");
    let t = text_chunk("id", 7, "m", "hi", None);
    assert_eq!(t["object"], "text_completion");
    assert_eq!(t["choices"][0]["text"], "hi");
    assert!(t["choices"][0]["finish_reason"].is_null());
}

#[test]
fn request_budgets_fill_the_context_by_default_and_clamp_to_it() {
    let budget = |prompt, requested, max_seq| {
        api::resolve_budget_for_test(prompt, requested, max_seq)
    };
    let fits = |max_tokens| api::Budget { max_tokens, clamped_from: None };
    assert_eq!(budget(10, None, 100).unwrap(), fits(90));
    assert_eq!(budget(10, Some(20), 100).unwrap(), fits(20));
    assert_eq!(budget(10, Some(90), 100).unwrap(), fits(90));
    // Asking for more than the prompt leaves room for clamps instead of
    // refusing (the response then ends with finish_reason "length").
    assert_eq!(
        budget(10, Some(91), 100).unwrap(),
        api::Budget { max_tokens: 90, clamped_from: Some(91) }
    );
    assert_eq!(
        budget(99_204, Some(32_000), 131_072).unwrap(),
        api::Budget { max_tokens: 131_072 - 99_204, clamped_from: Some(32_000) }
    );
    // Only a prompt that fills the context is refused, with the numbers.
    let error = budget(100, None, 100).unwrap_err().to_string();
    assert!(error.starts_with("prompt exceeds the server context: 100 prompt tokens, 100 tokens of context"), "{error}");
    let error = budget(131_072, Some(1), 131_072).unwrap_err().to_string();
    assert!(error.contains("131072 prompt tokens"), "{error}");
    assert!(budget(101, Some(5), 100).is_err());
    assert!(budget(0, None, 100).is_err());
    assert!(budget(10, Some(0), 100).is_err());
}

#[test]
fn default_cache_budget_leaves_room_for_the_paged_table_and_other_apps() {
    const GB: usize = 1 << 30;
    // The 128 GB machine: 115.4 GB working set, 73.0 GB weights, 32.0 GB
    // paged table. The arithmetic gives 2.4 GB; the floor lifts it to 8 GiB.
    let floor = BUDGET_FLOOR_BF16_BYTES;
    let (budget, floored) =
        derive_cache_budget(115_400_000_000, 73_000_000_000, 32_000_000_000, floor);
    assert_eq!((budget, floored), (8 * GB, true));
    // With q8 caches the floor holds about the same context in 5 GiB.
    let (budget, floored) = derive_cache_budget(
        115_400_000_000,
        73_000_000_000,
        32_000_000_000,
        budget_floor(KvFormat::Q8),
    );
    assert_eq!((budget, floored), (5 * GB, true));
    // With the table resident on the GPU (`--ngram-table resident`) it is in
    // the allocated bytes instead and counts once.
    let (budget, floored) =
        derive_cache_budget(115_400_000_000, 105_000_000_000, 0, floor);
    assert_eq!((budget, floored), (8 * GB, true));
    // A small model on the same machine: working set - allocated - table - headroom.
    let (budget, floored) =
        derive_cache_budget(115_400_000_000, 8_200_000_000, 32_000_000_000, floor);
    assert_eq!(
        (budget, floored),
        (115_400_000_000 - 8_200_000_000 - 32_000_000_000 - 8 * GB, false)
    );
    // No paged weights at all (an in-GPU n-gram table, or none).
    let (budget, floored) =
        derive_cache_budget(115_400_000_000, 20_000_000_000, 0, floor);
    assert_eq!((budget, floored), (115_400_000_000 - 20_000_000_000 - 8 * GB, false));
    // Nothing underflows when the weights alone exceed the working set.
    assert_eq!(derive_cache_budget(10 * GB, 20 * GB, 0, floor), (8 * GB, true));
    assert_eq!((BUDGET_HEADROOM_BYTES, budget_floor(KvFormat::Bf16)), (8 * GB, 8 * GB));
}

/// An explicit option the configuration cannot honour fails the start:
/// bf16 caches or more than one batched request under the expert cache
/// (small-machine mode), a bf16 budget below its floor. Defaults and q8
/// budgets of any size start.
#[test]
fn a_memory_limit_lowers_the_derived_budget_to_what_it_leaves() {
    const GB: usize = 1 << 30;
    let limit = Some(90 * GB as u64);
    assert_eq!(cap_cache_budget(20 * GB, None, 80 * GB), (20 * GB, false));
    assert_eq!(cap_cache_budget(20 * GB, limit, 80 * GB), (10 * GB, true));
    assert_eq!(cap_cache_budget(5 * GB, limit, 80 * GB), (5 * GB, false));
    assert_eq!(cap_cache_budget(5 * GB, limit, 95 * GB), (0, true));
}

#[test]
fn memory_options_the_configuration_cannot_honour_fail_the_start() {
    const GB: usize = 1 << 30;
    let check =
        |f, small, bytes, batch| check_memory_options(f, small, bytes, batch, None);
    use KvFormat::{Bf16, Nvfp4, Nvfp4H, Q8};
    // Small-machine mode.
    assert!(check(Q8, true, None, None).is_ok());
    assert!(check(Q8, true, Some(GB), Some(1)).is_ok());
    assert!(check(Nvfp4, true, None, None).is_ok());
    assert!(check(Nvfp4, true, Some(GB), Some(1)).is_ok());
    assert!(check(Nvfp4H, true, Some(GB), Some(1)).is_ok());
    assert!(check(Bf16, true, None, None).is_err());
    assert!(check(Q8, true, None, Some(2)).is_err());
    // Qwen4 supplies its own cache floor even when experts stream. Passing
    // --cache-bytes must not opt out of its KV and batch restrictions.
    assert!(check_memory_options(Q8, true, Some(GB), Some(1), Some(GB)).is_ok());
    assert!(check_memory_options(Q8, true, Some(GB), Some(2), Some(GB)).is_err());
    assert!(check_memory_options(Bf16, true, Some(GB), Some(1), Some(GB)).is_err());
    // The resident model.
    assert!(check(Q8, false, Some(700 << 20), Some(4)).is_ok());
    assert!(check(Bf16, false, None, Some(4)).is_ok());
    assert!(check(Bf16, false, Some(8 * GB), None).is_ok());
    assert!(check(Bf16, false, Some(8 * GB - 1), None).is_err());
    assert!(check(Bf16, false, Some(2 * GB), None).is_err());
    // A model's own floor (Gemma 4) replaces the format's.
    assert!(check_memory_options(Bf16, false, Some(GB), None, Some(GB)).is_ok());
    assert!(check_memory_options(Bf16, false, Some(GB - 1), None, Some(GB)).is_err());
}

#[test]
fn effective_context_takes_the_smallest_of_flag_kernel_and_checkpoint() {
    use lily::graph_ir::GraphModel;
    let limit = effective_max_seq::<GraphModel>;
    // Glimmer supports 1M tokens. GraphModel advertises that ceiling and
    // reports the tighter window of a loaded checkpoint separately.
    const GRAPH_LIMIT: usize = 1 << 20;
    assert_eq!(GraphModel::KERNEL_CONTEXT, GRAPH_LIMIT);
    assert_eq!(limit(131_072, 262_144), 131_072);
    assert_eq!(limit(300_000, 262_144), 262_144);
    assert_eq!(limit(131_072, 65_536), 65_536);
    assert_eq!(limit(usize::MAX, GRAPH_LIMIT), GRAPH_LIMIT);
    assert_eq!(limit(usize::MAX, GRAPH_LIMIT + 1), GRAPH_LIMIT);
    // An undeclared window (0) only leaves the kernel limit.
    assert_eq!(limit(131_072, 0), 131_072);
    assert_eq!(limit(usize::MAX, 0), GRAPH_LIMIT);
}

#[test]
fn chat_requests_parse_the_agent_surface() {
    let body = br#"{
        "model": "anything",
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        ],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}],
        "tool_choice": "auto",
        "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 5,
        "stream": true, "stream_options": {"include_usage": true},
        "max_completion_tokens": 100, "stop": ["END"],
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": true},
        "prompt_cache_key": "k",
        "user": "ignored", "parallel_tool_calls": true, "logit_bias": {}
    }"#;
    let request: api::ChatRequest = serde_json::from_slice(body).expect("parse");
    assert_eq!(request.messages.len(), 4);
    assert!(request.stream);
    assert_eq!(request.sampling.top_k, Some(40));
    assert_eq!(request.max_completion_tokens, Some(100));
    assert_eq!(request.reasoning_effort.as_deref(), Some("low"));
}

#[test]
fn nano_defaults_follow_the_checkpoint_and_config() {
    let dir =
        std::env::temp_dir().join(format!("lily-nano-sampling-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("params.json"), "{}").unwrap();
    let base = sampling_defaults(&dir, &SamplingOverrides::default()).unwrap();
    assert_eq!((base.top_k, base.top_p, base.min_p), (0, 1.0, 0.005));
    std::fs::write(dir.join("generation_config.json"), r#"{"min_p":0.1}"#).unwrap();
    let configured = sampling_defaults(&dir, &SamplingOverrides::default()).unwrap();
    assert_eq!(configured.min_p, 0.1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sampling_defaults_apply_overrides() {
    let dir =
        std::env::temp_dir().join(format!("lily-serve-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        br#"{"do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95}"#,
    )
    .unwrap();
    let base = sampling_defaults(&dir, &SamplingOverrides::default()).unwrap();
    assert_eq!((base.temperature, base.top_k, base.top_p), (1.0, 20, 0.95));
    let over = sampling_defaults(
        &dir,
        &SamplingOverrides { temperature: Some(0.0), ..Default::default() },
    )
    .unwrap();
    assert!(over.is_greedy());
    std::fs::write(
        dir.join("config.json"),
        br#"{"model_type": "x", "text_config": {"eos_token_id": [1, 2]}}"#,
    )
    .unwrap();
    assert_eq!(checkpoint_eos_ids(&dir).unwrap(), vec![1, 2]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn durations_parse_with_units() {
    assert_eq!(parse_duration_secs("0").unwrap(), 0);
    assert_eq!(parse_duration_secs("45").unwrap(), 45);
    assert_eq!(parse_duration_secs("45s").unwrap(), 45);
    assert_eq!(parse_duration_secs("90m").unwrap(), 5400);
    assert_eq!(parse_duration_secs(" 2h ").unwrap(), 7200);
    assert_eq!(parse_duration_secs("1.5h").unwrap(), 5400);
    assert_eq!(parse_duration_secs("3d").unwrap(), 259_200);
    assert!(parse_duration_secs("30x").is_err());
    assert!(parse_duration_secs("").is_err());
    assert!(parse_duration_secs("m").is_err());
    // At most a year, flags and runtime settings alike.
    assert_eq!(parse_duration_secs("365d").unwrap(), MAX_DURATION_SECS);
    for text in ["366d", "31536001", "9999999999999999999999h"] {
        assert_eq!(
            format!("{:#}", parse_duration_secs(text).unwrap_err()),
            format!("duration {text:?} is longer than the 365-day cap"),
            "{text}"
        );
    }
}

#[test]
fn a_deadline_too_far_for_the_clock_is_no_deadline_never_a_panic() {
    let now = Instant::now();
    assert_eq!(earliest_deadline(now, [None, None]), None);
    assert_eq!(
        earliest_deadline(
            now,
            [Some(Duration::from_secs(5)), None, Some(Duration::from_secs(2))]
        ),
        Some(now + Duration::from_secs(2))
    );
    assert_eq!(earliest_deadline(now, [Some(Duration::MAX)]), None);
    // The keep-alive's own sums saturate the same way.
    let keep_alive = KeepAlive::new(Duration::MAX, now);
    assert_eq!(keep_alive.next_tick(now, Some(Duration::MAX)), None);
    assert_eq!(KeepAlive::new(TICK, now).next_tick(now, Some(Duration::MAX)), None);
}

#[test]
fn health_keeps_ok_and_loading_and_adds_the_state() {
    // Status codes and `status` are what pre-idle-unload clients saw.
    assert_eq!(State::Loading.health(), (503, "loading"));
    assert_eq!(State::Ready.health(), (200, "ok"));
    // Unloaded or reloading: a request would still be served (after a wait).
    assert_eq!(State::Idle.health(), (200, "ok"));
    assert_eq!(State::Reloading.health(), (200, "ok"));
    assert_eq!(State::Stopping.health(), (503, "stopping"));
    // Recovering from a GPU fault: requests are queued for the reload, but
    // the code is 503 so a monitor sees that something went wrong.
    assert_eq!(State::Recovering.health(), (503, "recovering"));
    assert!(State::Recovering.accepting());
    for state in
        [State::Loading, State::Ready, State::Idle, State::Reloading, State::Stopping]
    {
        assert_eq!(state.accepting(), state.health().0 == 200, "{state:?}");
    }
    assert_eq!(State::Idle.as_str(), "idle");
    assert_eq!(State::Reloading.as_str(), "reloading");
    assert_eq!(State::Recovering.as_str(), "recovering");
}

#[test]
fn lifecycle_round_trips_every_state() {
    let lifecycle = Lifecycle::new(State::Loading);
    assert_eq!(lifecycle.get(), State::Loading);
    for state in [
        State::Ready,
        State::Idle,
        State::Reloading,
        State::Stopping,
        State::Recovering,
        State::Loading,
    ] {
        lifecycle.set(state);
        assert_eq!(lifecycle.get(), state);
    }
}

#[test]
fn recovery_budget_allows_three_faults_per_window_then_gives_up() {
    let t0 = Instant::now();
    let m = |minutes: u64| Duration::from_secs(minutes * 60);
    let mut budget = RecoveryBudget::new(3, m(10));
    assert_eq!(budget.record(t0), Some(1));
    assert_eq!(budget.record(t0 + m(1)), Some(2));
    assert_eq!(budget.record(t0 + m(2)), Some(3));
    // The fourth fault within ten minutes is one too many.
    assert_eq!(budget.record(t0 + m(3)), None);
    assert_eq!(budget.faults_in_window(), 4);
    // The window slides: once the early faults age out, recovering resumes.
    let mut budget = RecoveryBudget::new(3, m(10));
    for i in 0..3 {
        assert!(budget.record(t0 + m(i)).is_some());
    }
    assert_eq!(budget.record(t0 + m(10)), Some(3), "the fault at t0 has aged out");
    assert_eq!(budget.record(t0 + m(10) + Duration::from_secs(1)), None);
    // The server's own constants.
    assert_eq!((MAX_RECOVERIES, RECOVERY_WINDOW), (3, Duration::from_secs(600)));
}

#[test]
fn idle_timer_counts_from_the_last_activity() {
    let t0 = Instant::now();
    let s = Duration::from_secs;
    // 0 never expires: nothing to wait for.
    let never = IdleTimer::new(0, t0);
    assert_eq!(never.remaining(t0 + s(1_000_000)), None);
    assert!(!never.expired(t0 + s(1_000_000)));

    let mut timer = IdleTimer::new(120, t0);
    assert_eq!(timer.remaining(t0), Some(s(120)));
    assert_eq!(timer.remaining(t0 + s(50)), Some(s(70)));
    assert!(!timer.expired(t0 + s(119)));
    assert!(timer.expired(t0 + s(120)));
    assert!(timer.expired(t0 + s(500)));
    assert_eq!(timer.remaining(t0 + s(500)), Some(Duration::ZERO));
    // A request at t0+100 pushes the deadline out.
    timer.touch(t0 + s(100));
    assert!(!timer.expired(t0 + s(219)));
    assert_eq!(timer.remaining(t0 + s(219)), Some(s(1)));
    assert!(timer.expired(t0 + s(220)));
    // A clock reading before the last activity never underflows.
    assert_eq!(timer.remaining(t0), Some(s(120)));
}

#[test]
fn seconds_are_described_in_the_largest_exact_unit() {
    assert_eq!(describe_secs(1800), "30m");
    assert_eq!(describe_secs(7200), "2h");
    assert_eq!(describe_secs(90), "90s");
    assert_eq!(describe_secs(3660), "61m");
}

#[test]
fn unspecified_bind_addresses_are_reached_on_loopback() {
    let any: SocketAddr = "0.0.0.0:8000".parse().unwrap();
    assert_eq!(loopback_of(any), "127.0.0.1:8000".parse().unwrap());
    let any6: SocketAddr = "[::]:8000".parse().unwrap();
    assert_eq!(loopback_of(any6), "[::1]:8000".parse().unwrap());
    let local: SocketAddr = "192.168.1.5:8000".parse().unwrap();
    assert_eq!(loopback_of(local), local);
}

/// The placeholder ids of the Qwen3.8 vocabulary (config.json).
const IDS: api::PlaceholderIds = api::PlaceholderIds {
    image_pad: 248056,
    vision_start: 248053,
    vision_end: 248054,
    video_pad: Some(248057),
};

#[test]
fn image_parts_are_read_in_both_shapes_and_text_only_content_flattens_as_before() {
    use api::{Content, ContentItem, template_content};
    let parts: Content = serde_json::from_value(json!([
        {"type": "text", "text": "Look at "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "high"}},
        {"type": "input_text", "text": " and "},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,AA=="},
        {"type": "image_url", "image_url": "data:image/png;base64,AQ=="},
    ]))
    .unwrap();
    let items = parts.into_items().unwrap();
    assert_eq!(
        items,
        vec![
            ContentItem::Text("Look at ".into()),
            ContentItem::Image("data:image/png;base64,AA==".into()),
            ContentItem::Text(" and ".into()),
            ContentItem::Image("data:image/jpeg;base64,AA==".into()),
            ContentItem::Image("data:image/png;base64,AQ==".into()),
        ]
    );
    // With images the template gets structured items, in order.
    assert_eq!(
        template_content(items),
        json!([
            {"type": "text", "text": "Look at "},
            {"type": "image"},
            {"type": "text", "text": " and "},
            {"type": "image"},
            {"type": "image"},
        ])
    );
    // Text-only parts flatten to one string, exactly as before images.
    let text: Content = serde_json::from_value(json!([
        {"type": "text", "text": "a"},
        {"type": "input_text", "text": "b"},
        {"type": "text"},
    ]))
    .unwrap();
    assert_eq!(template_content(text.into_items().unwrap()), json!("ab"));
    let plain: Content = serde_json::from_value(json!("hello")).unwrap();
    assert_eq!(template_content(plain.into_items().unwrap()), json!("hello"));
    // An image part without its URL, and an unknown part type, are refused.
    let missing: Content =
        serde_json::from_value(json!([{"type": "image_url"}])).unwrap();
    assert!(missing.into_items().unwrap_err().to_string().contains("has no image_url"));
    let missing_audio: Content =
        serde_json::from_value(json!([{"type": "input_audio", "text": "x"}])).unwrap();
    let err = missing_audio.into_items().unwrap_err().to_string();
    assert!(err.contains("has no input_audio"), "{err}");
    let unknown: Content =
        serde_json::from_value(json!([{"type": "video_url", "text": "x"}])).unwrap();
    let err = unknown.into_items().unwrap_err().to_string();
    assert!(err.contains("\"video_url\" is not supported"), "{err}");
}

#[test]
fn placeholders_are_expanded_per_image_and_refused_out_of_place() {
    // A rendered prompt with two images: text, marker triple, text, triple, text.
    let prompt = [1, 2, 248053, 248056, 248054, 3, 248053, 248056, 248054, 4];
    // Grids (4, 6) -> 6 placeholders and (2, 4) -> 2.
    let (expanded, spans) =
        api::expand_image_pads(&prompt, &IDS, &[(4, 6), (2, 4)]).unwrap();
    let mut want = vec![1, 2, 248053];
    want.extend(std::iter::repeat_n(248056, 6));
    want.extend([248054, 3, 248053, 248056, 248056, 248054, 4]);
    assert_eq!(expanded, want);
    assert_eq!(
        spans,
        vec![
            ImageSpan { start: 3, len: 6, grid_h: 4, grid_w: 6 },
            ImageSpan { start: 12, len: 2, grid_h: 2, grid_w: 4 },
        ]
    );
    // Fewer or more markers than images (a template that wrote one too many
    // or dropped one): both are refused, never mapped.
    let err = api::expand_image_pads(&prompt, &IDS, &[(4, 6)]).unwrap_err().to_string();
    assert!(err.contains("2 <|image_pad|>, 2 <|vision_start|> and 2 <|vision_end|> tokens for 1 images"), "{err}");
    assert!(err.contains("reserved for image content"), "{err}");
    assert!(api::expand_image_pads(&prompt, &IDS, &[(4, 6), (2, 4), (2, 2)]).is_err());
    // A lone pad (no start/end around it) is caught by the marker counts
    // even when the pad count happens to match.
    let typed = [1, 248056, 2, 248053, 248056, 248054];
    assert!(api::expand_image_pads(&typed, &IDS, &[(2, 2), (2, 2)]).is_err());
    // A text request may carry none of them.
    assert!(api::check_placeholders(&[1, 2, 3], &IDS, 0).is_ok());
    for reserved in [248053, 248054, 248056, 248057] {
        let err = api::check_placeholders(&[1, reserved, 3], &IDS, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("reserved for image content") || err.contains("video input"),
            "{reserved}: {err}"
        );
    }
    // A grid that is not made of 2 x 2 blocks is refused.
    assert!(
        api::expand_image_pads(&[248053, 248056, 248054], &IDS, &[(3, 4)]).is_err()
    );
}

#[test]
fn the_image_digest_covers_the_rows_and_the_grid() {
    let rows = vec![0.5f32; 1536 * 4];
    let a = api::image_digest(&rows, 2, 2);
    assert_eq!(a, api::image_digest(&rows.clone(), 2, 2));
    // The same rows read as another grid are another image.
    assert_ne!(a, api::image_digest(&rows, 4, 1));
    let mut other = rows.clone();
    other[100] = 0.25;
    assert_ne!(a, api::image_digest(&other, 2, 2));
    // Pinned so a change in what is digested is noticed: SHA-256 of the
    // 24 576 little-endian f32 0.5 bytes followed by two u64 2s.
    let mut bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    assert_eq!(a, lily::sha256::sha256(&bytes));
}

/// Warm-up's cost on a load and on a reload in the same process (what an idle
/// unload leads to), printed as the server's own warm-up lines. Needs a
/// checkpoint; the four-layer one is enough and keeps it to a few GB:
/// `LILY_MODEL_DIR_FLASH=<ckpt> cargo test --lib warm_up_on_load_and_reload -- --ignored --nocapture`.
#[test]
#[ignore = "timing only; needs LILY_MODEL_DIR_FLASH"]
fn warm_up_on_load_and_reload() {
    let Ok(dir) = std::env::var("LILY_MODEL_DIR_FLASH") else { return };
    let options = LoadOptions {
        ngram_storage: NgramStorage::Paged,
        mtp_drafts: 2,
        vision: VisionMode::Off,
        expert_slots: None,
        expert_usage: None,
        memory_limit: None,
        expert_usage_out: None,
        session_context: None,
        kv_format: Default::default(),
        cached_states: Default::default(),
        ngram_checkpoint: None,
        mmproj: None,
        dflash2: None,
        loop_sidecar: None,
        session_checkpoints: None,
        repack_q8: false,
        repack_q4k: false,
        lora: None,
    };
    for round in ["load", "reload"] {
        let ctx = MetalContext::new().expect("metal");
        let model = <lily::graph_ir::GraphModel as LanguageModel>::load(
            &ctx,
            Path::new(&dir),
            &options,
        )
        .expect("model");
        let mut scratch = model.new_scratch_with_capacity(&ctx, 8192).expect("scratch");
        eprintln!("{round}, {:.1} GB allocated:", ctx.current_allocated() as f64 / 1e9);
        warm_up(&ctx, &model, &mut scratch).expect("warm-up");
        eprintln!("{round}, once more:");
        warm_up(&ctx, &model, &mut scratch).expect("second warm-up");
    }
}

#[test]
fn engine_queue_limits_jobs_but_not_control_messages() {
    let queue = EngineQueue::new(2);
    assert_eq!(queue.capacity(), 5);
    assert!(queue.admit());
    assert!(queue.admit());
    assert!(!queue.admit(), "a third job exceeds --queue 2");
    queue.left();
    assert!(queue.admit(), "a received job frees its place");
    // One arrival at a time, whatever the jobs do.
    assert!(queue.claim_arrival());
    assert!(!queue.claim_arrival());
    queue.arrival_taken();
    assert!(queue.claim_arrival());
    assert_eq!(EngineQueue::new(0).limit, 1, "the limit is at least one");
}

#[test]
fn a_full_job_queue_still_takes_the_arrival_and_the_stop_wake() {
    let queue = EngineQueue::new(1);
    let (tx, rx) = mpsc::sync_channel::<Cmd>(queue.capacity());
    assert!(queue.claim_arrival());
    tx.try_send(Cmd::Arrival).expect("arrival fits");
    assert!(queue.admit());
    assert!(tx.try_send(Cmd::Wake).is_ok(), "the stop wake fits next to one arrival");
    assert!(!queue.admit());
    // A settings nudge fits too, beside both.
    nudge_engine(&queue, &tx);
    assert!(queue.settings_pending.load(Ordering::Acquire));
    // Draining skips the control messages and refuses no job here (none sent).
    assert_eq!(refuse_queued(&rx, &queue, 503, "stopping"), 0);
    assert!(queue.claim_arrival(), "the drained arrival was released");
    assert!(!queue.settings_pending.load(Ordering::Acquire), "and the nudge");
}

#[test]
fn a_settings_nudge_is_sent_once_until_the_engine_took_it() {
    let queue = EngineQueue::new(1);
    let (tx, rx) = mpsc::sync_channel::<Cmd>(queue.capacity());
    nudge_engine(&queue, &tx);
    nudge_engine(&queue, &tx);
    nudge_engine(&queue, &tx);
    assert!(matches!(rx.try_recv(), Ok(Cmd::Settings)));
    assert!(rx.try_recv().is_err(), "one nudge in the channel at most");
    queue.settings_taken();
    nudge_engine(&queue, &tx);
    assert!(matches!(rx.try_recv(), Ok(Cmd::Settings)));
    // A channel that cannot take it leaves the next nudge free to try.
    let (full, _keep) = mpsc::sync_channel::<Cmd>(0);
    queue.settings_taken();
    nudge_engine(&queue, &full);
    assert!(!queue.settings_pending.load(Ordering::Acquire));
}

#[test]
fn the_idle_timer_reads_its_timeout_at_each_use_and_a_change_re_arms_it() {
    let t0 = Instant::now();
    let s = Duration::from_secs;
    let handle = Arc::new(AtomicU64::new(0));
    let mut timer = IdleTimer::shared(handle.clone(), t0);
    assert_eq!(timer.remaining(t0 + s(10)), None, "never, at first");
    // 0 -> 2m: the delay counts from the last activity, not from the change.
    handle.store(120, Ordering::Release);
    assert_eq!(timer.remaining(t0 + s(10)), Some(s(110)));
    assert_eq!(timer.timeout_secs(), 120);
    timer.touch(t0 + s(60));
    // Shortened below the time already idle: the timer has run out.
    handle.store(30, Ordering::Release);
    assert!(timer.expired(t0 + s(100)));
    // Back to never.
    handle.store(0, Ordering::Release);
    assert!(!timer.expired(t0 + s(100_000)));
}

#[test]
fn keep_alive_ticks_once_an_interval_and_only_inside_the_window() {
    let t0 = Instant::now();
    let s = Duration::from_secs;
    let mut keep_alive = KeepAlive::new(s(1), t0);
    // A closed window (no pin, or the hold is over) never ticks.
    assert_eq!(keep_alive.next_tick(t0, None), None);
    assert_eq!(keep_alive.next_tick(t0, Some(Duration::ZERO)), None);
    // Inside the window: an interval after the last submission.
    assert_eq!(keep_alive.next_tick(t0, Some(s(60))), Some(t0 + s(1)));
    // A submission moves it.
    keep_alive.touch(t0 + s(5));
    assert_eq!(keep_alive.next_tick(t0 + s(5), Some(s(55))), Some(t0 + s(6)));
    // A tick at or after the window's end is not due at all.
    assert_eq!(keep_alive.next_tick(t0 + s(5), Some(s(1))), None);
    assert_eq!(
        keep_alive.next_tick(t0 + s(5), Some(Duration::from_millis(1001))),
        Some(t0 + s(6))
    );
    // A failed tick stops them until the engine submits again.
    keep_alive.stop();
    assert_eq!(keep_alive.next_tick(t0 + s(5), Some(s(55))), None);
    keep_alive.touch(t0 + s(7));
    assert_eq!(keep_alive.next_tick(t0 + s(7), Some(s(53))), Some(t0 + s(8)));
}

const TICK: Duration = Duration::from_millis(50);

/// Runs `recv_keeping_warm` with a 50 ms interval and records the ticks.
fn wait_recording<T>(
    rx: &Receiver<T>,
    deadline: Option<Instant>,
    window: impl Fn(Instant) -> Option<Duration>,
) -> (std::result::Result<T, RecvTimeoutError>, Vec<Instant>) {
    let mut keep_alive = KeepAlive::new(TICK, Instant::now());
    let mut ticks = Vec::new();
    let received = recv_keeping_warm(rx, deadline, &mut keep_alive, window, || {
        ticks.push(Instant::now());
        Ok(())
    });
    (received, ticks)
}

#[test]
fn the_idle_wait_ticks_while_the_window_is_open_and_returns_at_its_deadline() {
    let (_tx, rx) = mpsc::channel::<()>();
    let start = Instant::now();
    let window_end = start + Duration::from_millis(225);
    let deadline = start + Duration::from_millis(400);
    let (received, ticks) = wait_recording(&rx, Some(deadline), |now| {
        Some(window_end.saturating_duration_since(now))
    });
    let returned = Instant::now();
    assert!(matches!(received, Err(RecvTimeoutError::Timeout)));
    assert!(returned >= deadline && returned < deadline + TICK, "on time");
    assert!((3..=4).contains(&ticks.len()), "{} ticks", ticks.len());
    assert!(ticks.iter().all(|&at| at < window_end), "none after the window");
    for pair in ticks.windows(2) {
        assert!(pair[1] - pair[0] >= TICK, "one per interval");
    }
}

#[test]
fn a_request_ends_the_idle_wait_at_once_between_ticks() {
    let (tx, rx) = mpsc::channel::<Instant>();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(130));
        tx.send(Instant::now()).expect("send");
        // Keep the channel open: only the message may end the wait.
        std::thread::sleep(Duration::from_millis(300));
    });
    let (received, ticks) =
        wait_recording(&rx, None, |_| Some(Duration::from_secs(60)));
    let returned = Instant::now();
    let sent = received.expect("the request");
    assert!(returned - sent < Duration::from_millis(20), "{:?}", returned - sent);
    assert!(!ticks.is_empty(), "it ticked before the request");
    assert!(ticks.iter().all(|&at| at <= sent), "and not after it");
    sender.join().expect("sender");
}

#[test]
fn a_stop_wake_ends_the_idle_wait_at_once() {
    let (tx, rx) = mpsc::sync_channel::<Cmd>(2);
    let sent = Instant::now() + Duration::from_millis(80);
    let sender = std::thread::spawn(move || {
        std::thread::sleep(sent.saturating_duration_since(Instant::now()));
        tx.send(Cmd::Wake).expect("send");
        std::thread::sleep(Duration::from_millis(300));
    });
    let (received, _) = wait_recording(&rx, None, |_| Some(Duration::from_secs(60)));
    assert!(matches!(received, Ok(Cmd::Wake)));
    assert!(Instant::now() - sent < Duration::from_millis(20));
    sender.join().expect("sender");
}

#[test]
fn a_released_pin_stops_the_ticks_at_once() {
    let (tx, rx) = mpsc::channel::<()>();
    let pinned = Arc::new(AtomicBool::new(true));
    let released_at = Arc::new(std::sync::Mutex::new(None::<Instant>));
    let sender = {
        let (pinned, released_at) = (pinned.clone(), released_at.clone());
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            // The monitor thread's pressure release, or the hold's end.
            pinned.store(false, Ordering::SeqCst);
            *released_at.lock().expect("lock") = Some(Instant::now());
            std::thread::sleep(Duration::from_millis(300));
            tx.send(()).expect("send");
        })
    };
    let (received, ticks) = wait_recording(&rx, None, |_| {
        pinned.load(Ordering::SeqCst).then_some(Duration::from_secs(60))
    });
    received.expect("the request");
    let released = released_at.lock().expect("lock").expect("released");
    assert!(!ticks.is_empty(), "it ticked while pinned");
    assert!(
        ticks.iter().all(|&at| at < released + Duration::from_millis(5)),
        "no tick after the release"
    );
    sender.join().expect("sender");
}

#[test]
fn without_a_held_pin_the_idle_wait_submits_nothing() {
    // An unpinned engine (`--pin-weights off`, the expert cache's `auto`,
    // a released pin) or an unloaded one: no window, no tick.
    let (_tx, rx) = mpsc::channel::<()>();
    let deadline = Instant::now() + Duration::from_millis(200);
    let (received, ticks) = wait_recording(&rx, Some(deadline), |_| None);
    assert!(matches!(received, Err(RecvTimeoutError::Timeout)));
    assert!(ticks.is_empty());
    assert!(Instant::now() < deadline + TICK);
}

#[test]
fn the_idle_wait_deadline_is_never_delayed_by_ticks() {
    // The idle unload, the pin's release and the write-ahead poll are the
    // deadline; a tick due at or after it yields.
    let (_tx, rx) = mpsc::channel::<()>();
    for after in [TICK, TICK + Duration::from_millis(5), Duration::from_millis(120)] {
        let deadline = Instant::now() + after;
        let (received, ticks) =
            wait_recording(&rx, Some(deadline), |_| Some(Duration::from_secs(60)));
        let returned = Instant::now();
        assert!(matches!(received, Err(RecvTimeoutError::Timeout)));
        assert!(
            returned >= deadline && returned < deadline + Duration::from_millis(20)
        );
        assert!(ticks.iter().all(|&at| at < deadline));
    }
}

#[test]
fn a_closed_window_stays_closed_when_it_later_grows_until_a_request_re_arms_it() {
    // A longer `pin_hold` set long after the last request: the window the
    // pin reports grows again, but the keep-alive stopped when it closed.
    let (tx, rx) = mpsc::sync_channel::<Cmd>(4);
    let mut keep_alive = KeepAlive::new(TICK, Instant::now());
    let window = Arc::new(std::sync::Mutex::new(Some(Duration::ZERO)));
    let read = |w: &Arc<std::sync::Mutex<Option<Duration>>>| *w.lock().unwrap();
    tx.send(Cmd::Settings).unwrap();
    let mut ticks = 0;
    let got = recv_keeping_warm(
        &rx,
        None,
        &mut keep_alive,
        |_| read(&window),
        || {
            ticks += 1;
            Ok(())
        },
    );
    assert!(matches!(got, Ok(Cmd::Settings)));
    assert!(!keep_alive.armed(), "stopped where the window closed");
    // The nudge's wait: the window is open again, minutes of it.
    *window.lock().unwrap() = Some(Duration::from_secs(600));
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(250));
        tx.send(Cmd::Wake).unwrap();
    });
    let got = recv_keeping_warm(
        &rx,
        None,
        &mut keep_alive,
        |_| read(&window),
        || {
            ticks += 1;
            Ok(())
        },
    );
    assert!(matches!(got, Ok(Cmd::Wake)));
    assert_eq!(ticks, 0, "no wake scheduled");
    assert_eq!(
        keep_alive.next_tick(Instant::now(), Some(Duration::from_secs(600))),
        None
    );
    // A request touches it: the ticks are back.
    keep_alive.touch(Instant::now());
    assert!(
        keep_alive.next_tick(Instant::now(), Some(Duration::from_secs(600))).is_some()
    );
    sender.join().unwrap();
}

#[test]
fn the_wait_stops_the_keep_alive_at_the_windows_end_even_between_ticks() {
    // The last tick falls inside the window, the next would not: the wait
    // still wakes at the window's end to stop the ticks there.
    let (tx, rx) = mpsc::sync_channel::<Cmd>(1);
    let start = Instant::now();
    let end = start + Duration::from_millis(80);
    let mut keep_alive = KeepAlive::new(TICK, start);
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        tx.send(Cmd::Wake).unwrap();
    });
    let got = recv_keeping_warm(
        &rx,
        None,
        &mut keep_alive,
        |now| Some(end.saturating_duration_since(now)),
        || Ok(()),
    );
    assert!(matches!(got, Ok(Cmd::Wake)));
    assert!(!keep_alive.armed());
    sender.join().unwrap();
}

#[test]
fn a_failed_tick_is_not_retried_until_the_engine_submits_again() {
    let (_tx, rx) = mpsc::channel::<()>();
    let mut keep_alive = KeepAlive::new(TICK, Instant::now());
    let mut calls = 0;
    let deadline = Instant::now() + Duration::from_millis(300);
    let received = recv_keeping_warm(
        &rx,
        Some(deadline),
        &mut keep_alive,
        |_| Some(Duration::from_secs(60)),
        || {
            calls += 1;
            Err(anyhow::anyhow!("faulted queue"))
        },
    );
    assert!(matches!(received, Err(RecvTimeoutError::Timeout)));
    assert_eq!(calls, 1);
    assert_eq!(
        keep_alive.next_tick(Instant::now(), Some(Duration::from_secs(60))),
        None
    );
}

#[test]
fn the_log_line_says_whether_a_session_was_cut_back_or_forked() {
    assert_eq!(describe_reuse(Some(9_000), false), ", cut back by 9000");
    assert_eq!(describe_reuse(None, true), ", forked");
    assert_eq!(describe_reuse(None, false), "");
}

#[test]
fn the_settings_views_computed_defaults_never_fail_the_start() {
    use dashboard::contract::SettingValue;
    let dir =
        std::env::temp_dir().join(format!("lily-computed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let named = |computed: &[(&str, SettingValue)], name: &str| {
        computed.iter().find(|(n, _)| *n == name).map(|(_, v)| v.clone())
    };
    // No generation_config.json: OpenAI's defaults.
    let computed = computed_defaults(&dir);
    assert_eq!(named(&computed, "temperature"), Some(SettingValue::Number(1.0)));
    // A value the validation refuses is shown as it is, not an error.
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"top_p": 0, "temperature": 0.6}"#,
    )
    .expect("write");
    let computed = computed_defaults(&dir);
    assert_eq!(named(&computed, "top_p"), Some(SettingValue::Number(0.0)));
    assert_eq!(named(&computed, "temperature"), Some(SettingValue::Number(0.6)));
    // Unreadable: logged, the sampling defaults left out, the rest kept.
    std::fs::write(dir.join("generation_config.json"), "{not json").expect("write");
    let computed = computed_defaults(&dir);
    assert_eq!(named(&computed, "temperature"), None);
    assert_eq!(named(&computed, "kv_cache"), Some(SettingValue::Text("q8".into())));
    let _ = std::fs::remove_dir_all(&dir);
}

fn api_request(method: &str, headers: &[(&str, &str)]) -> http::Request {
    http::Request {
        method: method.to_owned(),
        http11: true,
        path: "/v1/chat/completions".to_owned(),
        headers: headers
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        body: Vec::new(),
    }
}

const LOCAL_PEER: Option<SocketAddr> =
    Some(SocketAddr::V4(std::net::SocketAddrV4::new(Ipv4Addr::LOCALHOST, 50_000)));

const LOOPBACK: ApiGate<'static> = ApiGate {
    loopback_listener: true,
    local: Some(SocketAddr::V4(std::net::SocketAddrV4::new(Ipv4Addr::LOCALHOST, 8000))),
    port: 8000,
    api_key: None,
    peer: LOCAL_PEER,
};

/// What the openai SDK and `curl -H 'Content-Type: application/json'` send.
const CLIENT: [(&str, &str); 2] =
    [("Host", "127.0.0.1:8000"), ("Content-Type", "application/json")];

#[test]
fn the_api_on_a_loopback_listener_answers_its_own_host_only() {
    let status = |method: &str, headers: &[(&str, &str)], path: &str| {
        api_guard(&api_request(method, headers), path, &LOOPBACK).map_err(|(s, _)| s)
    };
    assert_eq!(status("POST", &CLIENT, "/v1/chat/completions"), Ok(()));
    for host in ["localhost:8000", "[::1]:8000", "LOCALHOST:8000"] {
        let headers = [("Host", host), ("Content-Type", "application/json")];
        assert_eq!(status("POST", &headers, "/v1/completions"), Ok(()), "{host}");
        assert_eq!(status("GET", &headers[..1], "/v1/models"), Ok(()), "{host}");
    }
    // A foreign host, another port, no port (the port is not 80), nothing.
    for host in ["other.example:8000", "127.0.0.1:9000", "127.0.0.1", ""] {
        let headers = [("Host", host), ("Content-Type", "application/json")];
        for (method, path) in [
            ("POST", "/v1/chat/completions"),
            ("GET", "/v1/models"),
            ("GET", "/v1/timings"),
            ("GET", "/health"),
        ] {
            assert_eq!(status(method, &headers, path), Err(403), "{host} {path}");
        }
    }
    assert_eq!(
        status("POST", &[("Content-Type", "application/json")], "/v1/completions"),
        Err(403),
        "no Host"
    );
    // A listener that is not loopback is reached under the machine's names.
    let lan = ApiGate {
        loopback_listener: false,
        local: "192.168.1.20:8000".parse().ok(),
        port: 8000,
        api_key: Some("k"),
        peer: "192.168.1.30:50000".parse().ok(),
    };
    let headers = [
        ("Host", "studio.lan:8000"),
        ("Content-Type", "application/json"),
        ("Authorization", "Bearer k"),
    ];
    assert_eq!(
        api_guard(&api_request("POST", &headers), "/v1/completions", &lan),
        Ok(())
    );
}

#[test]
fn api_posts_need_json_and_no_foreign_origin() {
    let status = |method: &str, headers: &[(&str, &str)]| {
        api_guard(&api_request(method, headers), "/v1/chat/completions", &LOOPBACK)
            .map_err(|(s, _)| s)
    };
    let host = ("Host", "127.0.0.1:8000");
    // The content types a browser sends to another origin unasked.
    for content_type in
        [None, Some("text/plain"), Some("application/x-www-form-urlencoded")]
    {
        let mut headers = vec![host];
        headers.extend(content_type.map(|c| ("Content-Type", c)));
        assert_eq!(status("POST", &headers), Err(415), "{content_type:?}");
    }
    assert_eq!(
        status("POST", &[host, ("Content-Type", "application/json; charset=utf-8")]),
        Ok(())
    );
    for origin in ["https://example.com", "http://localhost:3000", "null"] {
        let headers = [host, ("Content-Type", "application/json"), ("Origin", origin)];
        assert_eq!(status("POST", &headers), Err(403), "{origin}");
        assert_eq!(status("GET", &[host, ("Origin", origin)]), Err(403), "{origin}");
    }
    let own = [
        host,
        ("Content-Type", "application/json"),
        ("Origin", "http://127.0.0.1:8000"),
    ];
    assert_eq!(status("POST", &own), Ok(()));
}

#[test]
fn an_api_key_is_required_on_every_route_but_health() {
    let gate = ApiGate { api_key: Some("s3cret"), ..LOOPBACK };
    let status = |path: &str, authorization: Option<&str>| {
        let mut headers = CLIENT.to_vec();
        headers.extend(authorization.map(|a| ("Authorization", a)));
        api_guard(&api_request("POST", &headers), path, &gate).map_err(|(s, _)| s)
    };
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/models", "/v1/timings"]
    {
        assert_eq!(status(path, None), Err(401), "{path}");
        assert_eq!(status(path, Some("Bearer wrong")), Err(401), "{path}");
        assert_eq!(status(path, Some("Bearer s3cre")), Err(401), "{path}");
        assert_eq!(status(path, Some("Basic s3cret")), Err(401), "{path}");
        assert_eq!(status(path, Some("Bearer s3cret")), Ok(()), "{path}");
        assert_eq!(status(path, Some("bearer  s3cret ")), Ok(()), "{path}");
    }
    assert_eq!(status("/health", None), Ok(()));
}

#[test]
fn a_loopback_listener_answers_under_the_address_it_is_bound_to() {
    let status = |host: &str, gate: &ApiGate<'_>| {
        api_guard(&api_request("GET", &[("Host", host)]), "/v1/models", gate)
            .map_err(|(s, _)| s)
    };
    // `--bind 127.0.0.2:8000`.
    let other = ApiGate { local: "127.0.0.2:8000".parse().ok(), ..LOOPBACK };
    assert_eq!(status("127.0.0.2:8000", &other), Ok(()));
    assert_eq!(status("localhost:8000", &other), Ok(()));
    assert_eq!(status("127.0.0.3:8000", &other), Err(403));
    assert_eq!(status("127.0.0.2:8001", &other), Err(403));
    assert_eq!(status("127.0.0.2", &other), Err(403), "the port is not 80");
    assert_eq!(
        status("127.0.0.2:8000", &LOOPBACK),
        Err(403),
        "not this listener's address"
    );
    let v6 = ApiGate { local: "[::1]:8000".parse().ok(), ..LOOPBACK };
    assert_eq!(status("[::1]:8000", &v6), Ok(()));
    // Port 80 is the one a client leaves out of `Host`.
    let port_80 = ApiGate { local: "127.0.0.2:80".parse().ok(), port: 80, ..LOOPBACK };
    for host in
        ["127.0.0.1", "localhost", "[::1]", "127.0.0.2", "127.0.0.2:80", "LocalHost"]
    {
        assert_eq!(status(host, &port_80), Ok(()), "{host}");
    }
    assert_eq!(status("other.example", &port_80), Err(403));
    assert_eq!(status("", &port_80), Err(403));
    // The origin a page served from port 80 has carries no port either.
    let same_origin = |origin: &str| {
        let headers = [("Host", "localhost"), ("Origin", origin)];
        api_guard(&api_request("GET", &headers), "/v1/models", &port_80)
            .map_err(|(s, _)| s)
    };
    assert_eq!(same_origin("http://localhost"), Ok(()));
    assert_eq!(same_origin("http://localhost:8000"), Err(403));
    assert_eq!(same_origin("http://other.example"), Err(403));
}

#[test]
fn a_request_with_the_api_key_passes_under_any_host() {
    let gate = ApiGate { api_key: Some("s3cret"), ..LOOPBACK };
    let status = |host: &str, authorization: Option<&str>, path: &str| {
        let mut headers = vec![("Host", host)];
        headers.extend(authorization.map(|a| ("Authorization", a)));
        api_guard(&api_request("GET", &headers), path, &gate).map_err(|(s, _)| s)
    };
    // A forwarded port or a proxy: another name, another port.
    for host in ["127.0.0.1:9000", "gateway.example", "gateway.example:443"] {
        assert_eq!(status(host, Some("Bearer s3cret"), "/v1/models"), Ok(()), "{host}");
        assert_eq!(status(host, Some("Bearer s3cret"), "/health"), Ok(()), "{host}");
        assert_eq!(
            status(host, Some("Bearer wrong"), "/v1/models"),
            Err(403),
            "{host}"
        );
        assert_eq!(status(host, None, "/v1/models"), Err(403), "{host}");
        assert_eq!(status(host, None, "/health"), Err(403), "{host}");
    }
    assert_eq!(status("127.0.0.1:8000", None, "/v1/models"), Err(401));
}

/// The `Origin` test is for requests without a credential: a browser
/// attaches no bearer token by itself, so a page under another name that
/// sends the key (a proxy serving a UI and the API under one name) passes,
/// and the same request without the right key does not.
#[test]
fn a_request_with_the_api_key_passes_under_any_origin() {
    let gate = ApiGate { api_key: Some("s3cret"), ..LOOPBACK };
    let status = |method: &str, host: &str, authorization: Option<&str>| {
        let mut headers = vec![
            ("Host", host),
            ("Origin", "https://gateway.example"),
            ("Content-Type", "application/json"),
        ];
        headers.extend(authorization.map(|a| ("Authorization", a)));
        api_guard(&api_request(method, &headers), "/v1/chat/completions", &gate)
            .map_err(|(s, _)| s)
    };
    for host in ["gateway.example", "127.0.0.1:8000"] {
        for method in ["GET", "POST"] {
            assert_eq!(status(method, host, Some("Bearer s3cret")), Ok(()), "{host}");
            assert_eq!(status(method, host, Some("Bearer wrong")), Err(403), "{host}");
            assert_eq!(status(method, host, None), Err(403), "{host}");
        }
    }
    // The key does not stand in for the content type.
    let untyped = [
        ("Host", "gateway.example"),
        ("Origin", "https://gateway.example"),
        ("Authorization", "Bearer s3cret"),
    ];
    assert_eq!(
        api_guard(&api_request("POST", &untyped), "/v1/chat/completions", &gate)
            .map_err(|(s, _)| s),
        Err(415)
    );
    // Without a configured key nothing a request carries is one.
    let unkeyed = [
        ("Host", "127.0.0.1:8000"),
        ("Origin", "https://gateway.example"),
        ("Authorization", "Bearer s3cret"),
    ];
    assert_eq!(
        api_guard(&api_request("GET", &unkeyed), "/v1/models", &LOOPBACK)
            .map_err(|(s, _)| s),
        Err(403)
    );
}

#[test]
fn a_bind_that_is_not_loopback_needs_an_api_key() {
    let at = |s: &str| s.parse::<SocketAddr>().expect("address");
    for bind in ["127.0.0.1:8000", "[::1]:8000", "127.0.0.2:8000"] {
        assert!(check_bind_auth(at(bind), None).is_ok(), "{bind}");
    }
    for bind in ["0.0.0.0:8000", "[::]:8000", "192.168.1.20:8000"] {
        let error = check_bind_auth(at(bind), None).expect_err(bind);
        assert!(format!("{error:#}").contains("--api-key"), "{error:#}");
        assert!(check_bind_auth(at(bind), Some("k3y")).is_ok(), "{bind}");
    }
    assert!(check_bind_auth(at("0.0.0.0:8000"), Some("")).is_err());
    assert!(check_bind_auth(at("0.0.0.0:8000"), Some("two words")).is_err());
}

/// `--api-key-file`: the key is the file's text without its final line
/// ending; an empty or missing file is an error, and nothing else is cut.
#[test]
fn the_api_key_file_gives_the_key_without_its_line_ending() {
    let dir = std::env::temp_dir().join(format!("lily-api-key-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let file = dir.join("key");
    let read = |text: &str| {
        std::fs::write(&file, text).expect("write");
        ApiKey::from_file(&file)
    };
    for text in ["s3cret-key", "s3cret-key\n", "s3cret-key\r\n"] {
        let key = read(text).expect("a key");
        assert_eq!(key.as_str(), "s3cret-key", "{text:?}");
        assert_eq!(key, ApiKey::new("s3cret-key".to_owned()));
    }
    for text in ["", "\n", "\r\n"] {
        let error = read(text).expect_err("no key");
        assert!(format!("{error:#}").contains("is empty"), "{text:?}: {error:#}");
    }
    // Only the line ending goes: a key with a space in it is still refused
    // as one, not silently shortened.
    let spaced = read("two words \n\n").expect("read as written");
    assert_eq!(spaced.as_str(), "two words \n");
    let at = "0.0.0.0:8000".parse::<SocketAddr>().expect("address");
    assert!(check_bind_auth(at, Some(spaced.as_str())).is_err());
    let missing = ApiKey::from_file(&dir.join("missing")).expect_err("no file");
    assert!(format!("{missing:#}").contains("--api-key-file"), "{missing:#}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The key is not in what `Debug` prints of it or of the options.
#[test]
fn the_api_key_is_not_printed() {
    let key = ApiKey::new("s3cret-key".to_owned());
    assert_eq!(format!("{key:?}"), "ApiKey(set)");
    assert!(!format!("{:?}", Some(&key)).contains("s3cret"));
}

fn image_policy_for_test(available: bool) -> ImagePolicy {
    ImagePolicy {
        limits: ImageLimits::default(),
        available: if available { Ok(()) } else { Err("off".to_owned()) },
        audio_available: Err("off".to_owned()),
        mode: api::MediaMode::Qwen4,
        memo: Default::default(),
    }
}

#[test]
fn the_body_limit_follows_the_images_the_context_holds() {
    let with_images = image_policy_for_test(true);
    // 64 images of 2 048 tokens in 131 072, 4 MiB each, and the text's 32 MiB.
    assert_eq!(max_request_bytes(131_072, &with_images), 288 << 20);
    assert_eq!(max_request_bytes(262_144, &with_images), 544 << 20);
    assert!(max_request_bytes(131_072, &with_images) < 1 << 30);
    // Without images only the text's allowance.
    assert_eq!(max_request_bytes(131_072, &image_policy_for_test(false)), 32 << 20);
    // A tiny image cap fits more images but never passes the ceiling.
    let mut tiny = image_policy_for_test(true);
    tiny.limits.max_pixels = 1;
    assert_eq!(max_request_bytes(262_144, &tiny), BODY_BYTES_CEILING);
}

#[test]
fn connections_past_the_limit_get_no_slot_until_one_is_given_back() {
    assert_eq!(max_connections(32), 128);
    let open = Arc::new(AtomicUsize::new(0));
    let mut slots: Vec<_> =
        (0..3).map(|_| take_connection_slot(&open, 3).expect("a free slot")).collect();
    assert!(take_connection_slot(&open, 3).is_none(), "a fourth connection is refused");
    assert_eq!(open.load(Ordering::Acquire), 3, "a refusal takes nothing");
    slots.pop();
    assert_eq!(
        open.load(Ordering::Acquire),
        2,
        "a finished connection gives its slot back"
    );
    assert!(take_connection_slot(&open, 3).is_some());
}

#[test]
fn a_connection_thread_that_panics_gives_its_slot_back() {
    let open = Arc::new(AtomicUsize::new(0));
    let slot = take_connection_slot(&open, 1).expect("a free slot");
    assert!(take_connection_slot(&open, 1).is_none());
    let thread = std::thread::spawn(move || {
        let _slot = slot;
        std::panic::resume_unwind(Box::new("the handler failed"));
    });
    assert!(thread.join().is_err(), "the thread panicked");
    assert_eq!(open.load(Ordering::Acquire), 0);
    assert!(take_connection_slot(&open, 1).is_some(), "the slot is free again");
}

#[test]
fn the_busy_refusal_logs_a_line_a_second_and_counts_the_rest() {
    let mut log = RefusalLog::default();
    let start = Instant::now();
    assert_eq!(log.due(start), Some(0), "the first refusal is logged");
    assert_eq!(log.due(start + Duration::from_millis(10)), None);
    assert_eq!(log.due(start + Duration::from_millis(999)), None);
    assert_eq!(log.due(start + Duration::from_millis(1000)), Some(2));
    assert_eq!(log.due(start + Duration::from_millis(1500)), None);
    assert_eq!(log.due(start + Duration::from_secs(5)), Some(1));
    assert_eq!(log.due(start + Duration::from_secs(9)), Some(0));
}

#[test]
fn request_bodies_in_flight_are_bounded_and_given_back() {
    let budget = BodyBudget::new(100);
    let mut a = budget.hold();
    assert!(a.grow(30) && a.grow(30), "bytes are taken as they arrive");
    let mut b = budget.hold();
    assert!(!b.grow(41), "past the budget");
    assert_eq!(budget.used(), 60, "a refusal takes nothing");
    assert!(b.grow(40), "fits exactly");
    assert!(!a.grow(1));
    assert!(budget.hold().grow(0), "a request without a body always fits");
    drop(a);
    assert_eq!(budget.used(), 40);
    let mut c = budget.hold();
    assert!(c.grow(60), "a finished request gives its bytes back");
    assert!(!c.grow(usize::MAX), "no overflow");
    drop((b, c));
    assert_eq!(budget.used(), 0);
}

/// A request that has been parsed no longer holds its body or its share of
/// the budget: while it waits in the queue and is answered, others may
/// send theirs.
#[test]
fn a_parsed_request_gives_its_body_and_budget_back() {
    const LENGTH: usize = 200_000;
    let budget = BodyBudget::new(LENGTH);
    let (server, mut client) = socket_pair();
    post_with(&mut client, LENGTH, LENGTH);
    let (mut request, body) = head_of(&server);
    let held =
        read_body(&budget, &mut request, body).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(request.body.len(), LENGTH);
    assert_eq!(budget.used(), LENGTH);
    assert!(!budget.hold().grow(1), "the budget is taken while the body is held");
    release_body(&mut request, held);
    assert_eq!(request.body.capacity(), 0, "the bytes are freed");
    assert_eq!(budget.used(), 0);
    assert!(budget.hold().grow(LENGTH), "the next request's body fits");
}

/// The server's and the client's end of one loopback connection.
fn socket_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let client =
        TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    (server, client)
}

/// A POST's head declaring `length` body bytes, then `sent` of them (from
/// a thread: the server may stop reading part way).
fn post_with(client: &mut TcpStream, length: usize, sent: usize) {
    use std::io::Write as _;
    let head =
        format!("POST /v1/completions HTTP/1.1\r\nContent-Length: {length}\r\n\r\n");
    client.write_all(head.as_bytes()).expect("head");
    let mut client = client.try_clone().expect("clone");
    std::thread::spawn(move || {
        let _ = client.write_all(&vec![b'x'; sent]);
    });
}

/// The head read off `server`, as [`handle`] reads it.
fn head_of(server: &TcpStream) -> (http::Request, http::Body) {
    let deadlines = http::Deadlines {
        head: Duration::from_secs(5),
        total: Duration::from_secs(5),
        body_idle: Duration::from_secs(5),
    };
    http::read_head_within(server, 1 << 20, deadlines).expect("head")
}

#[test]
fn a_declared_body_takes_budget_only_as_its_bytes_arrive() {
    const LENGTH: usize = 300_000;
    let budget = Arc::new(BodyBudget::new(LENGTH + LENGTH / 2));
    // Three connections declare a body and send none of it.
    let idle: Vec<_> = (0..3)
        .map(|_| {
            let (server, mut client) = socket_pair();
            post_with(&mut client, LENGTH, 0);
            let budget = budget.clone();
            let reader = std::thread::spawn(move || {
                let (mut request, body) = head_of(&server);
                read_body(&budget, &mut request, body)
                    .map(drop)
                    .map_err(|(status, ..)| status)
            });
            (client, reader)
        })
        .collect();
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(budget.used(), 0, "nothing arrived, nothing is taken");
    // A request that sends its body still fits.
    let (server, mut client) = socket_pair();
    post_with(&mut client, LENGTH, LENGTH);
    let (mut request, body) = head_of(&server);
    let held = read_body(&budget, &mut request, body)
        .map_err(|(status, _, why)| (status, why))
        .expect("a body that arrives fits beside the declared ones");
    assert_eq!(request.body.len(), LENGTH);
    assert_eq!(budget.used(), LENGTH);
    // A second whole body does not fit beside it: 503, and what it had
    // taken goes back.
    let (server2, mut client2) = socket_pair();
    post_with(&mut client2, LENGTH, LENGTH);
    let (mut request2, body2) = head_of(&server2);
    let refused = read_body(&budget, &mut request2, body2).map(drop);
    assert_eq!(refused.map_err(|(status, ..)| status), Err(503));
    assert_eq!(budget.used(), LENGTH);
    drop(held);
    assert_eq!(budget.used(), 0);
    // The idle ones end when their clients go (400) and held nothing.
    for (client, reader) in idle {
        drop(client);
        assert_eq!(reader.join().expect("reader"), Err(400));
    }
    assert_eq!(budget.used(), 0);
}

#[test]
fn a_body_that_stalls_past_its_deadline_is_a_408() {
    let budget = BodyBudget::new(1 << 20);
    let (server, mut client) = socket_pair();
    post_with(&mut client, 1000, 10);
    let deadlines = http::Deadlines {
        head: Duration::from_secs(5),
        total: Duration::from_millis(300),
        body_idle: Duration::from_secs(5),
    };
    let (mut request, body) =
        http::read_head_within(&server, 1 << 20, deadlines).expect("head");
    let refused = read_body(&budget, &mut request, body).map(drop);
    assert_eq!(refused.map_err(|(status, ..)| status), Err(408));
    assert_eq!(budget.used(), 0);
}

/// A body longer than the limit is a 413, a request past its deadline a
/// 408, anything else that could not be read a 400.
#[test]
fn a_request_that_could_not_be_read_gets_the_status_that_says_why() {
    let too_large = anyhow::Error::from(http::BodyTooLarge { limit: 1 << 20 });
    assert_eq!(unread_status(&too_large), 413);
    assert_eq!(unread_status(&too_large.context("reading the request")), 413);
    let late = anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::TimedOut));
    assert_eq!(unread_status(&late.context("reading request body")), 408);
    assert_eq!(unread_status(&anyhow::anyhow!("malformed header line")), 400);
}

#[test]
fn a_full_queue_is_seen_before_a_request_is_parsed() {
    let queue = EngineQueue::new(2);
    assert!(!queue.full());
    assert!(queue.admit());
    assert!(!queue.full());
    assert!(queue.admit());
    assert!(queue.full(), "the next request would be refused: refuse it unparsed");
    queue.left();
    assert!(!queue.full());
}

#[test]
fn the_timings_of_every_client_answer_this_machine_only() {
    let lan_peer = "192.168.1.30:50000".parse().ok();
    let lan = ApiGate {
        loopback_listener: false,
        local: "192.168.1.20:8000".parse().ok(),
        port: 8000,
        api_key: Some("k"),
        peer: lan_peer,
    };
    let headers = [("Host", "studio.lan:8000"), ("Authorization", "Bearer k")];
    let status = |path: &str, gate: &ApiGate<'_>| {
        api_guard(&api_request("GET", &headers), path, gate).map_err(|(s, _)| s)
    };
    assert_eq!(
        status("/v1/timings", &lan),
        Err(403),
        "a LAN client, even with the key"
    );
    assert_eq!(status("/v1/models", &lan), Ok(()), "the other routes stay open to it");
    assert_eq!(status("/v1/timings", &ApiGate { peer: None, ..lan }), Err(403));
    let local = ApiGate { peer: LOCAL_PEER, ..lan };
    assert_eq!(status("/v1/timings", &local), Ok(()));
    assert!(is_api_route("/v1/embeddings"));
    assert_eq!(status("/v1/embeddings", &lan), Ok(()));
}

#[test]
fn decoded_media_budget_bounds_inflight_and_wakes_on_drop_or_shutdown() {
    let budget = Arc::new(DecodedMediaBudget::new(100));
    let shutdown = Arc::new(Shutdown::default());

    // Multiple requests fitting inside the limit acquire concurrently without blocking.
    let g1 = budget.acquire(40, &shutdown).unwrap();
    let g2 = budget.acquire(50, &shutdown).unwrap();

    // A request pushing past `limit` blocks until a guard drops, then succeeds.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let b_clone = Arc::clone(&budget);
    let s_clone = Arc::clone(&shutdown);
    let t1 = std::thread::spawn(move || {
        let _ = entered_tx.send(());
        let g3 = b_clone.acquire(30, &s_clone);
        let _ = done_tx.send(g3.is_some());
    });
    entered_rx.recv().unwrap();
    assert!(
        done_rx.recv_timeout(Duration::from_millis(40)).is_err(),
        "acquire should block while 90 + 30 > 100"
    );
    drop(g1);
    assert!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap());
    t1.join().unwrap();

    // Oversized single request (> limit) waits for `used == 0`, then succeeds without deadlocking.
    let (done2_tx, done2_rx) = mpsc::channel();
    let b_clone = Arc::clone(&budget);
    let s_clone = Arc::clone(&shutdown);
    let t2 = std::thread::spawn(move || {
        let g_big = b_clone.acquire(250, &s_clone);
        let _ = done2_tx.send(g_big.is_some());
    });
    assert!(done2_rx.recv_timeout(Duration::from_millis(40)).is_err());
    drop(g2);
    assert!(done2_rx.recv_timeout(Duration::from_secs(2)).unwrap());
    t2.join().unwrap();

    // Shutdown wakes blocked waiters and returns None.
    let g_hold = budget.acquire(80, &shutdown).unwrap();
    let (done3_tx, done3_rx) = mpsc::channel();
    let b_clone = Arc::clone(&budget);
    let s_clone = Arc::clone(&shutdown);
    let t3 = std::thread::spawn(move || {
        let res = b_clone.acquire(50, &s_clone);
        let _ = done3_tx.send(res.is_none());
    });
    assert!(done3_rx.recv_timeout(Duration::from_millis(40)).is_err());
    shutdown.requested.store(true, Ordering::Release);
    budget.wake();
    assert!(done3_rx.recv_timeout(Duration::from_secs(2)).unwrap());
    t3.join().unwrap();
    drop(g_hold);
}

/// The marker the durable boundary looks for, in the templates that have one.
#[test]
fn the_user_turn_opener_follows_the_template() {
    let tokenizer = |markers: &[&str]| {
        let mut vocab = serde_json::json!({"u": 0, "s": 1, "e": 2, "r": 3, "\n": 4});
        let mut added = Vec::new();
        for (i, marker) in markers.iter().enumerate() {
            vocab[*marker] = (10 + i).into();
            added.push(serde_json::json!({
                "id": 10 + i, "content": marker, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added, "normalizer": null, "post_processor": null,
            "pre_tokenizer": {
                "type": "Split", "pattern": {"Regex": "[\\s\\S]"},
                "behavior": "Isolated", "invert": false
            },
            "decoder": {"type": "Fuse"},
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "u"}
        });
        let inner = tokenizers::Tokenizer::from_bytes(json.to_string().as_bytes());
        lily::tokenizer::Tokenizer::new(
            inner.expect("tokenizer"),
            &serde_json::Value::Null,
            "{{ messages[0].content }}".to_owned(),
        )
        .expect("template")
    };
    assert_eq!(user_turn_opener(&tokenizer(&["<|im_start|>"])), [10, 0, 1, 2, 3, 4]);
    // Inkling 2 opens a message with one token for its author.
    let inkling = tokenizer(&["<|message_system|>", "<|message_user|>"]);
    assert_eq!(user_turn_opener(&inkling), [11]);
    assert!(user_turn_opener(&tokenizer(&["<|other|>"])).is_empty());
}

#[test]
fn decode_checkpoint_interval_uses_64_token_blocks_by_default_and_honors_explicit_cli()
{
    use dashboard::settings::FlagValue;

    let make_opts = |tokens: usize, flag: Option<FlagValue>| ServeOptions {
        bind: "127.0.0.1:8000".to_owned(),
        max_seq: 4096,
        cache_bytes: None,
        kv_format: None,
        cached_states: None,
        max_sessions: 4,
        ngram_storage: NgramStorage::Paged,
        ngram_checkpoint: None,
        ngram_preload: false,
        ngram_lock: false,
        mtp_drafts: None,
        dflash2: None,
        loop_sidecar: None,
        repack_q8: false,
        repack_q4k: false,
        lora: None,
        memory_limit: None,
        vision: VisionMode::Off,
        mmproj: None,
        image_max_pixels: 0,
        image_min_pixels: 0,
        disk_cache_dir: None,
        disk_cache_bytes: 0,
        disk_cache_daily_writes: 0,
        disk_cache_ttl_secs: 0,
        durable_min_tokens: 0,
        decode_checkpoint_tokens: tokens,
        checkpoints_per_session: CHECKPOINTS_PER_SESSION,
        thinking: false,
        reasoning_effort: None,
        thinking_controls: api::ThinkingDefaults::default(),
        tool_loop_max_repeats: 0,
        thinking_texts: None,
        queue: 4,
        max_batch: None,
        sampling: SamplingOverrides::default(),
        idle_unload_secs: 0,
        pin_weights: pin::PinMode::Off,
        pin_hold_secs: 0,
        inject_metal_fault: None,
        flags: flag.into_iter().collect(),
        stats_db: None,
        machine_stats: machine::MachineStats::Off,
        api_key: None,
    };

    // A native expert reserve always covers three prompt checkpoints,
    // but the store may keep fewer and never adds decode snapshots there.
    for prompt in [1, CHECKPOINTS_PER_SESSION] {
        let mut opts = make_opts(2048, None);
        opts.checkpoints_per_session = prompt;
        assert_eq!(
            checkpoint_plan(&opts, false),
            (prompt + DECODE_CHECKPOINTS_PER_SESSION, Some(disk::PREFIX_BLOCK_TOKENS))
        );
        assert_eq!(checkpoint_plan(&opts, true), (prompt, None));
        opts.decode_checkpoint_tokens = 0;
        assert_eq!(checkpoint_plan(&opts, false), (prompt, None));
        assert_eq!(checkpoint_plan(&opts, true), (prompt, None));
    }

    // Disabled when 0.
    assert_eq!(decode_checkpoint_interval(&make_opts(0, None)), None);

    // Default CLI value (not explicitly given) enables 64-token prefix blocks.
    let default_flag = FlagValue {
        name: "decode_checkpoint_tokens".to_owned(),
        given: None,
        default: Some("2048".to_owned()),
    };
    assert_eq!(
        decode_checkpoint_interval(&make_opts(2048, Some(default_flag))),
        Some(disk::PREFIX_BLOCK_TOKENS)
    );
    assert_eq!(
        decode_checkpoint_interval(&make_opts(2048, None)),
        Some(disk::PREFIX_BLOCK_TOKENS)
    );

    // Explicit CLI flag (even if set to 2048 or a custom value) is preserved.
    let explicit_2048 = FlagValue {
        name: "decode_checkpoint_tokens".to_owned(),
        given: Some("2048".to_owned()),
        default: Some("2048".to_owned()),
    };
    assert_eq!(
        decode_checkpoint_interval(&make_opts(2048, Some(explicit_2048))),
        Some(2048)
    );
    let explicit_512 = FlagValue {
        name: "decode_checkpoint_tokens".to_owned(),
        given: Some("512".to_owned()),
        default: Some("2048".to_owned()),
    };
    assert_eq!(
        decode_checkpoint_interval(&make_opts(512, Some(explicit_512))),
        Some(512)
    );
}

#[test]
fn dashboard_decode_checkpoint_default_shows_prefix_block_size_when_omitted() {
    use dashboard::contract::{SettingSource, SettingValue};
    use dashboard::settings::FlagValue;

    let row = |given: Option<&str>| {
        let flags = [FlagValue {
            name: "decode_checkpoint_tokens".to_owned(),
            given: given.map(str::to_owned),
            default: Some("2048".to_owned()),
        }];
        let mut listing = dashboard::settings::build(&flags, &[]);
        apply_decode_checkpoint_default(&mut listing);
        listing
            .into_iter()
            .find(|s| s.name == "decode_checkpoint_tokens")
            .expect("decode_checkpoint_tokens")
    };

    let omitted = row(None);
    let expected = Some(SettingValue::Int(disk::PREFIX_BLOCK_TOKENS as u64));
    assert_eq!(omitted.default, expected);
    assert_eq!(omitted.flag_value, None);
    assert_eq!(omitted.value, expected);
    assert_eq!(omitted.source, SettingSource::Default);

    let explicit = row(Some("512"));
    assert_eq!(explicit.default, expected);
    assert_eq!(explicit.flag_value, Some(SettingValue::Int(512)));
    assert_eq!(explicit.value, Some(SettingValue::Int(512)));
    assert_eq!(explicit.source, SettingSource::Flag);
}

/// What [`pump`] writes for a scripted run of the engine's messages, where a
/// timeout stands for a silent interval.
fn pumped(script: Vec<Result<Out, RecvTimeoutError>>, events: bool) -> Vec<String> {
    let mut script = script.into_iter();
    let mut written = Vec::new();
    pump(
        || script.next().expect("the response ended"),
        |bytes| {
            written.push(String::from_utf8(bytes.to_vec())?);
            Ok(())
        },
        events,
    )
    .expect("written");
    written
}

#[test]
fn a_silent_event_stream_gets_comments_until_it_ends() {
    let script = || {
        vec![
            Ok(Out::Body(b"data: 1\n\n".to_vec())),
            Err(RecvTimeoutError::Timeout),
            Err(RecvTimeoutError::Timeout),
            Ok(Out::Body(b"data: 2\n\n".to_vec())),
            Ok(Out::End),
        ]
    };
    assert_eq!(
        pumped(script(), true),
        ["data: 1\n\n", ": keepalive\n\n", ": keepalive\n\n", "data: 2\n\n"]
    );
    assert_eq!(pumped(script(), false), ["data: 1\n\n", "data: 2\n\n"], "a JSON body");
}

#[test]
fn a_failed_keepalive_ends_the_relay() {
    let gone = pump(
        || Err(RecvTimeoutError::Timeout),
        |_| Err(anyhow::anyhow!("the client left")),
        true,
    );
    assert!(gone.is_err());
}

#[test]
fn a_client_too_far_behind_is_cancelled_and_reads_no_gap() {
    let (tx, rx) = mpsc::sync_channel(2);
    let cancelled = Arc::new(AtomicBool::new(false));
    let sink = Sink { tx, cancelled, started: true, lineage: None };
    let received = |rx: &Receiver<Out>| match rx.try_recv() {
        Ok(Out::Body(bytes)) => Some(bytes),
        _ => None,
    };
    sink.send(vec![1]);
    sink.send(vec![2]);
    assert!(!sink.cancelled(), "a full queue is still in time");
    sink.send(vec![3]);
    assert!(sink.cancelled());
    // Room again, but the third message is lost: nothing may follow it.
    assert_eq!(received(&rx), Some(vec![1]));
    sink.send(vec![4]);
    assert_eq!(received(&rx), Some(vec![2]));
    assert_eq!(received(&rx), None);
}
