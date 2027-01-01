use super::*;

#[test]
fn usage_reports_reasoning_tokens_for_chat() {
    let u = usage(100, 40, 30, Some(12), None);
    assert_eq!(u["prompt_tokens"], 100);
    assert_eq!(u["completion_tokens"], 30);
    assert_eq!(u["total_tokens"], 130);
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 40);
    assert_eq!(
        u["completion_tokens_details"],
        serde_json::json!({"reasoning_tokens": 12})
    );
    // No reasoning generated still says so rather than leaving the field out.
    let u = usage(100, 0, 5, Some(0), None);
    assert_eq!(u["completion_tokens_details"]["reasoning_tokens"], 0);
}

#[test]
fn usage_keeps_the_prediction_counts_next_to_reasoning() {
    let u = usage(10, 0, 20, Some(7), Some(Speculation { drafted: 9, accepted: 6 }));
    assert_eq!(
        u["completion_tokens_details"],
        serde_json::json!({
            "reasoning_tokens": 7,
            "accepted_prediction_tokens": 6,
            "rejected_prediction_tokens": 3,
        })
    );
    // Text completions have no reasoning block: only the draft counts.
    let u = usage(10, 0, 20, None, Some(Speculation { drafted: 4, accepted: 4 }));
    assert_eq!(
        u["completion_tokens_details"],
        serde_json::json!({"accepted_prediction_tokens": 4, "rejected_prediction_tokens": 0})
    );
    let u = usage(10, 0, 20, None, None);
    assert!(u.get("completion_tokens_details").is_none());
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for (j, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if j <= chunk.len() {
                ALPHABET[(n >> shift & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

/// A 300 x 200 RGB PNG with a gradient seeded by `seed`, as a data URI.
fn png_data_uri(seed: u8) -> String {
    let (w, h) = (300u32, 200u32);
    let data: Vec<u8> = (0..w * h * 3).map(|i| (i as u8).wrapping_mul(seed)).collect();
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&data).unwrap();
    }
    format!("data:image/png;base64,{}", base64(&out))
}

fn identity(n: u8) -> ImageIdentity {
    ImageIdentity { grid_h: n as usize, grid_w: 2, digest: [n; 32] }
}

#[test]
fn the_image_memo_remembers_by_uri_and_drops_the_oldest_past_capacity() {
    let memo = ImageMemo::default();
    let a = ImageMemo::key("data:image/png;base64,AA==");
    assert_ne!(a, ImageMemo::key("data:image/png;base64,AQ=="));
    assert_eq!(memo.get(&a), None);
    memo.insert(a, identity(1));
    assert_eq!(memo.get(&a), Some(identity(1)));
    // Inserting a known key again neither grows the memo nor its order.
    memo.insert(a, identity(1));
    assert_eq!(memo.len(), 1);
    for n in 0..ImageMemo::CAPACITY {
        memo.insert(ImageMemo::key(&n.to_string()), identity(2));
    }
    assert_eq!(memo.len(), ImageMemo::CAPACITY);
    assert_eq!(memo.get(&a), None, "the oldest entry went first");
    assert_eq!(memo.get(&ImageMemo::key("0")), Some(identity(2)));
}

#[test]
fn a_remembered_image_is_not_decoded_and_its_deferred_rows_match() {
    let policy = ImagePolicy {
        limits: ImageLimits::default(),
        available: Ok(()),
        audio_available: Err("off".to_owned()),
        mode: MediaMode::Qwen4,
        memo: Arc::default(),
    };
    let url = png_data_uri(7);
    let (first, id1) = prepare_image(url.clone(), 1, &policy).unwrap();
    let ImagePixels::Ready(rows) = &first else { panic!("a new image is decoded") };
    let (second, id2) = prepare_image(url.clone(), 1, &policy).unwrap();
    assert!(
        matches!(second, ImagePixels::Deferred { .. }),
        "a known image is not decoded"
    );
    assert_eq!(id1, id2);
    let image = |pixels, id: ImageIdentity| PreparedImage {
        pixels,
        span: ImageSpan { start: 0, len: 0, grid_h: id.grid_h, grid_w: id.grid_w },
        digest: id.digest,
    };
    let deferred = image(second, id2);
    assert_eq!(deferred.rows().unwrap().as_ref(), rows.as_slice());
    // A deferred image that preprocesses to another identity is refused.
    let wrong = image(
        ImagePixels::Deferred { url, limits: policy.limits },
        ImageIdentity { digest: [0; 32], ..id1 },
    );
    let err = wrong.rows().unwrap_err().to_string();
    assert!(err.contains("preprocessed differently"), "{err}");
    // Another image is decoded again.
    let (third, _) = prepare_image(png_data_uri(9), 2, &policy).unwrap();
    assert!(matches!(third, ImagePixels::Ready(_)));
    assert_eq!(policy.memo.len(), 2);
}

#[test]
fn thinking_budgets_parse_per_effort_or_for_all() {
    let all = ThinkingBudgets::parse("8000").unwrap();
    assert_eq!(
        all,
        ThinkingBudgets { low: Some(8000), medium: Some(8000), xhigh: Some(8000) }
    );
    let map = ThinkingBudgets::parse("low=4000, medium=8000,high=16000").unwrap();
    assert_eq!(
        map,
        ThinkingBudgets { low: Some(4000), medium: Some(8000), xhigh: Some(16000) }
    );
    let partial = ThinkingBudgets::parse("xhigh=12000").unwrap();
    assert_eq!(partial.at(Some("low")), None);
    assert_eq!(partial.at(None), Some(12000), "the template's default effort is xhigh");
    assert_eq!(map.at(Some("medium")), Some(8000));
    assert_eq!(ThinkingBudgets::parse(" off ").unwrap(), ThinkingBudgets::default());
    assert!(ThinkingBudgets::parse("max=1").is_err());
    assert!(ThinkingBudgets::parse("low=many").is_err());
    assert!(ThinkingBudgets::parse("low").is_err());
}

#[test]
fn a_tool_turn_scales_the_default_budget() {
    let d = ThinkingDefaults {
        budgets: ThinkingBudgets::parse("medium=8000").unwrap(),
        tool_turn_factor: 0.5,
        ..ThinkingDefaults::default()
    };
    assert_eq!(d.budget(Some("medium"), false), Some(8000));
    assert_eq!(d.budget(Some("medium"), true), Some(4000));
    assert_eq!(d.budget(Some("low"), true), None);
    assert_eq!(ThinkingDefaults::default().budget(None, false), None, "off by default");
}

#[test]
fn thinking_fields_override_the_defaults_and_kwargs_win() {
    let defaults = ThinkingDefaults {
        budgets: ThinkingBudgets::parse("8000").unwrap(),
        nudges: true,
        tool_call_ends_thinking: true,
        grace: 64,
        ..ThinkingDefaults::default()
    };
    // Nothing asked: the server's defaults.
    let s = ThinkingFields::default().resolve(&defaults, Some(8000), 5);
    assert_eq!(
        s,
        ThinkingSettings {
            budget: Some(8000),
            grace: 64,
            nudges: true,
            tool_call_ends_thinking: true,
            strict_thinking: false,
            seed: 5
        }
    );
    // A negative budget turns the default off, and the nudges with it.
    let off = ThinkingFields { thinking_budget: Some(-1), ..Default::default() };
    let s = off.resolve(&defaults, Some(8000), 5);
    assert_eq!((s.budget, s.nudges), (None, false));
    // The request's own budget wins over the default.
    let own = ThinkingFields {
        thinking_budget: Some(3000),
        thinking_nudges: Some(false),
        tool_call_ends_thinking: Some(false),
        strict_thinking: Some(true),
    };
    let s = own.resolve(&defaults, Some(8000), 5);
    assert_eq!(
        (s.budget, s.nudges, s.tool_call_ends_thinking, s.strict_thinking),
        (Some(3000), false, false, true)
    );
    // chat_template_kwargs win over the top-level fields.
    let kwargs = serde_json::json!({
        "thinking_budget": 100,
        "tool_call_ends_thinking": true,
        "strict_thinking": false
    });
    let merged = ThinkingFields::from_kwargs(kwargs.as_object().unwrap())
        .unwrap()
        .or(own.clone());
    assert_eq!(merged.thinking_budget, Some(100));
    assert_eq!(merged.tool_call_ends_thinking, Some(true));
    assert_eq!(merged.thinking_nudges, Some(false));
    assert_eq!(merged.strict_thinking, Some(false));
    let bad = serde_json::json!({"thinking_nudges": "yes"});
    assert!(ThinkingFields::from_kwargs(bad.as_object().unwrap()).is_err());
    // Off by default: no control at all.
    let none = ThinkingFields::default().resolve(&ThinkingDefaults::default(), None, 5);
    assert!(!none.any());
}

#[test]
fn thinking_fields_deserialize_from_a_chat_request() {
    let request: ChatRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking_budget": 8000,
        "thinking_nudges": true,
        "tool_call_ends_thinking": true,
        "temperature": 0.6,
    }))
    .unwrap();
    assert_eq!(request.thinking_controls.thinking_budget, Some(8000));
    assert_eq!(request.thinking_controls.thinking_nudges, Some(true));
    assert_eq!(request.thinking_controls.tool_call_ends_thinking, Some(true));
    assert_eq!(request.sampling.temperature, Some(0.6), "both flattened groups");
}

/// A budget of 0 would close the block at the first line end: refused, in
/// the request, in `chat_template_kwargs` and in the server's flag.
#[test]
fn a_thinking_budget_of_zero_is_refused() {
    let zero = ThinkingFields { thinking_budget: Some(0), ..Default::default() };
    assert!(zero.check("").unwrap_err().to_string().contains("positive"));
    let negative = ThinkingFields { thinking_budget: Some(-1), ..Default::default() };
    assert!(negative.check("").is_ok(), "negative turns a default off");
    let kwargs = serde_json::json!({"thinking_budget": 0});
    let err = ThinkingFields::from_kwargs(kwargs.as_object().unwrap()).unwrap_err();
    assert!(err.to_string().contains("chat_template_kwargs.thinking_budget"), "{err}");
    assert!(ThinkingBudgets::parse("0").is_err());
    assert!(ThinkingBudgets::parse("low=0,medium=8000").is_err());
    assert!(ThinkingBudgets::parse("low=1").is_ok());
}

#[test]
fn embedding_request_validation_and_response_encoding() {
    use crate::data_uri::decode_base64;
    use lily::embeddinggemma2::config::{Config, Pooling};

    let cfg = Config {
        n_layer: 2,
        hidden: 512,
        ple_dim: 512,
        embd_out: 768,
        vocab: 1000,
        ff: 2048,
        n_head: 4,
        swa: vec![true, false],
        n_head_kv: vec![2, 1],
        head_dim: 512,
        head_dim_swa: 256,
        window: 1024,
        half_window: 512,
        rope_base: 1e6,
        rope_base_swa: 1e4,
        rms_eps: 1e-6,
        context_length: 8,
        pooling: Pooling::Mean,
        bos: 2,
        eos: 1,
        add_bos: true,
        add_eos: true,
    };

    // Valid single and batch token requests, dimensions, base64 format, plus string inputs.
    let single_text: EmbeddingRequest =
        serde_json::from_value(serde_json::json!({"input": "hello world"})).unwrap();
    assert!(matches!(single_text.input, EmbeddingInput::Single(_)));
    let many_texts: EmbeddingRequest =
        serde_json::from_value(serde_json::json!({"input": ["a", "b"]})).unwrap();
    assert!(matches!(many_texts.input, EmbeddingInput::Many(ref v) if v.len() == 2));

    let req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [[2, 5, 1], [2, 6, 7, 1]],
        "encoding_format": "base64",
        "dimensions": 256,
    }))
    .unwrap();
    let prep = validate_prepared_tokens(req, &cfg).unwrap();
    assert_eq!(prep.len(), 2);
    assert_eq!(prep.prompt_tokens, 7);
    assert_eq!(prep.format, EmbeddingFormat::Base64);
    assert_eq!(prep.dimensions, Some(256));
    assert!(prep.normalize);

    // Invalid cases.
    let bad_dim: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [2, 5, 1],
        "dimensions": 0,
    }))
    .unwrap();
    assert!(validate_prepared_tokens(bad_dim, &cfg).is_err());

    let bad_fmt: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [2, 5, 1],
        "encoding_format": "int8",
    }))
    .unwrap();
    assert!(validate_prepared_tokens(bad_fmt, &cfg).is_err());

    let bad_tok: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [2, 1000, 1],
    }))
    .unwrap();
    assert!(validate_prepared_tokens(bad_tok, &cfg).is_err());

    let too_long: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    }))
    .unwrap();
    assert!(validate_prepared_tokens(too_long, &cfg).is_err());

    let empty_seq: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [[]],
    }))
    .unwrap();
    assert!(validate_prepared_tokens(empty_seq, &cfg).is_err());

    // Float & base64 responses match little-endian f32 bytes identically.
    let v0 = vec![0.5f32, -0.25, 0.125];
    let v1 = vec![-1.0f32, 0.0, 1.0];
    let r_f = embedding_response(
        "embeddinggemma-2",
        vec![v0.clone(), v1.clone()],
        EmbeddingFormat::Float,
        7,
    );
    assert_eq!(r_f["object"], "list");
    assert_eq!(r_f["model"], "embeddinggemma-2");
    assert_eq!(r_f["usage"]["prompt_tokens"], 7);
    assert_eq!(r_f["data"][0]["embedding"], serde_json::json!([0.5, -0.25, 0.125]));

    let r_b = embedding_response(
        "embeddinggemma-2",
        vec![v0.clone()],
        EmbeddingFormat::Base64,
        3,
    );
    let b64 = r_b["data"][0]["embedding"].as_str().unwrap();
    let decoded = decode_base64(b64).unwrap();
    let recovered: &[f32] = bytemuck::cast_slice(&decoded);
    assert_eq!(recovered, v0.as_slice());
}

fn minimal_1x1_png() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, 1, 1);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&[200u8, 100, 50]).unwrap();
    drop(writer);
    buf
}

fn minimal_wav_16k(n_samples: usize) -> Vec<u8> {
    let data_bytes = (n_samples * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&16_000u32.to_le_bytes());
    out.extend_from_slice(&32_000u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..n_samples {
        let s = ((i as f32 * 0.05).sin() * 12000.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn multimodal_embedding_requests_parse_preprocess_and_reject_unsafe_inputs() {
    use crate::data_uri::encode_base64;
    use lily::embeddinggemma2::config::{Config, Pooling};
    use lily::embeddinggemma2::mmproj::{AudioConfig, VisionConfig};
    use lily::embeddinggemma2::multimodal::MultimodalPart;
    use lily::embeddinggemma2::tokenizer::EmbeddingTokenizer;

    let mut cfg = Config {
        n_layer: 2,
        hidden: 512,
        ple_dim: 512,
        embd_out: 768,
        vocab: 262_144,
        ff: 2048,
        n_head: 4,
        swa: vec![true, false],
        n_head_kv: vec![2, 1],
        head_dim: 512,
        head_dim_swa: 256,
        window: 1024,
        half_window: 512,
        rope_base: 1e6,
        rope_base_swa: 1e4,
        rms_eps: 1e-6,
        context_length: 2048,
        pooling: Pooling::Mean,
        bos: 2,
        eos: 1,
        add_bos: true,
        add_eos: true,
    };
    let tok = EmbeddingTokenizer::from_test_vocab(&cfg).unwrap();
    let mm = EmbeddingMmPolicy {
        vision: Ok(VisionConfig::embeddinggemma_2()),
        audio: Ok(AudioConfig::embeddinggemma_2()),
        ..EmbeddingMmPolicy::text_only("enabled below")
    };

    let png_uri =
        format!("data:image/png;base64,{}", encode_base64(&minimal_1x1_png()));
    let wav_b64 = encode_base64(&minimal_wav_16k(16_000));
    let wav_uri = format!("data:audio/wav;base64,{wav_b64}");

    // 1. OpenAI / llama-server `{"content": [...]}` object with image + audio + text.
    let req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": {
            "content": [
                {"type": "text", "text": "describe "},
                {"type": "image_url", "image_url": {"url": png_uri}},
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
            ]
        },
        "normalize": false,
        "image_max_soft_tokens": 16
    }))
    .unwrap();
    let prep = prepare_embedding(req, &tok, &cfg, &mm).unwrap();
    assert!(!prep.normalize);
    assert_eq!(prep.len(), 1);
    let PreparedEmbeddingKind::Multimodal(items) = &prep.kind else {
        panic!("expected multimodal");
    };
    assert_eq!(items[0].parts.len(), 3);
    assert!(matches!(items[0].parts[1], MultimodalPart::Image(_)));
    assert!(matches!(items[0].parts[2], MultimodalPart::Audio(_)));
    assert!(prep.prompt_tokens > 10);

    // 2. Top-level array of parts + audio_url.
    let parts_req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [
            {"type": "input_text", "text": "clip "},
            {"type": "audio_url", "audio_url": {"url": wav_uri}}
        ]
    }))
    .unwrap();
    let p2 = prepare_embedding(parts_req, &tok, &cfg, &mm).unwrap();
    assert!(
        matches!(p2.kind, PreparedEmbeddingKind::Multimodal(ref v) if v.len() == 1)
    );

    // 3. Mixed batch combining text strings, parts array, and content object.
    let mixed_req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": [
            "plain text",
            [{"type": "image_url", "image_url": {"url": png_uri}}],
            {"content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]}
        ]
    }))
    .unwrap();
    let p3 = prepare_embedding(mixed_req, &tok, &cfg, &mm).unwrap();
    assert_eq!(p3.len(), 3);

    // 4. Context limit enforcement across multimodal items.
    cfg.context_length = 4;
    let too_long_req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": {"content": [{"type": "image_url", "image_url": {"url": png_uri}}]}
    }))
    .unwrap();
    assert!(prepare_embedding(too_long_req, &tok, &cfg, &mm).is_err());
    cfg.context_length = 2048;

    // 5. Security: refuse http/https/file URLs and unsupported parts / options / text-only server.
    for bad in [
        serde_json::json!({"input": [{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]}),
        serde_json::json!({"input": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}),
        serde_json::json!({"input": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}),
        serde_json::json!({"input": [{"type": "input_audio", "input_audio": {"data": "http://example.com/a.wav", "format": "wav"}}]}),
        serde_json::json!({"input": [{"type": "video_url", "video_url": {"url": "file:///tmp/v.mp4"}}]}),
        serde_json::json!({"input": "hi", "video_fps": 0.0}),
        serde_json::json!({"input": "hi", "video_max_frames": 0}),
        serde_json::json!({"input": "hi", "image_max_soft_tokens": 0}),
        serde_json::json!({"input": "hi", "image_max_soft_tokens": 10_000_000}),
        serde_json::json!({"input": "hi", "video_fps": 1e9}),
        serde_json::json!({"input": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}],
            "video_max_frames": 128, "video_max_soft_tokens": 1120}),
        serde_json::json!({"input": vec!["a"; 2049]}),
        // Content parts count over the whole request, media parts fewer.
        serde_json::json!({"input": vec![serde_json::json!({"type": "text", "text": "a"}); 2049]}),
        serde_json::json!({"image_max_soft_tokens": 1, "input":
            vec![serde_json::json!({"content": [{"type": "image_url", "image_url": {"url": png_uri}}]}); 129]}),
        serde_json::json!({"input": vec![[2u32]; 2049]}),
        // Media past the per-request token budget stops at the part that crosses it.
        serde_json::json!({"image_max_soft_tokens": 1120, "input":
            vec![serde_json::json!({"content": [{"type": "image_url", "image_url": {"url": png_uri}}]}); 40]}),
    ] {
        let req: EmbeddingRequest = serde_json::from_value(bad).unwrap();
        assert!(prepare_embedding(req, &tok, &cfg, &mm).is_err());
    }

    // Video options a request has no video for do not refuse it.
    let unused: EmbeddingRequest = serde_json::from_value(
        serde_json::json!({"input": "hi", "video_max_soft_tokens": 1120}),
    )
    .unwrap();
    assert!(!unused.may_decode_media());
    prepare_embedding(unused, &tok, &cfg, &mm).unwrap();

    let text_only = EmbeddingMmPolicy::text_only("no mmproj loaded");
    let img_req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": {"content": [{"type": "image_url", "image_url": {"url": png_uri}}]}
    }))
    .unwrap();
    let err = prepare_embedding(img_req, &tok, &cfg, &text_only).unwrap_err();
    assert!(err.to_string().contains("no mmproj"), "{err}");

    // 6. Total-token cap across items in a single request.
    let big_tokens: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": vec![vec![2u32; 1000]; 132]
    }))
    .unwrap();
    let err = prepare_embedding(big_tokens, &tok, &cfg, &mm).unwrap_err();
    assert!(err.to_string().contains("total tokens"), "{err}");

    let big_text: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "input": vec!["a".repeat(1000); 132]
    }))
    .unwrap();
    let err = prepare_embedding(big_text, &tok, &cfg, &mm).unwrap_err();
    assert!(err.to_string().contains("total tokens"), "{err}");

    // 7. Parallel `Many` tokenization (>= 8 items) matches sequential `Single` identically.
    let texts: Vec<String> =
        (0..24).map(|i| format!("sample item {i} hello")).collect();
    let many_req: EmbeddingRequest =
        serde_json::from_value(serde_json::json!({ "input": texts })).unwrap();
    let many_prep = prepare_embedding(many_req, &tok, &cfg, &mm).unwrap();
    assert_eq!(many_prep.decoded_media_bytes(), 0);
    let PreparedEmbeddingKind::Tokens(many_seqs) = many_prep.kind else {
        panic!("expected tokens");
    };
    assert_eq!(many_seqs.len(), texts.len());
    let mut expected_total = 0usize;
    for (text, got) in texts.iter().zip(&many_seqs) {
        let single_req: EmbeddingRequest =
            serde_json::from_value(serde_json::json!({ "input": text })).unwrap();
        let single_prep = prepare_embedding(single_req, &tok, &cfg, &mm).unwrap();
        let PreparedEmbeddingKind::Tokens(single_seqs) = single_prep.kind else {
            panic!("expected single token seq");
        };
        assert_eq!(got, &single_seqs[0]);
        expected_total += got.len();
    }
    assert_eq!(many_prep.prompt_tokens, expected_total);

    // 8. Parallel `MixedBatch` reports non-zero decoded media bytes and preserves item order.
    let batch_req: EmbeddingRequest = serde_json::from_value(serde_json::json!({
        "image_max_soft_tokens": 16,
        "input": [
            "first text",
            [{"type": "image_url", "image_url": {"url": png_uri}}],
            {"content": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]},
            [{"type": "image_url", "image_url": {"url": png_uri}}],
            "last text"
        ]
    }))
    .unwrap();
    let batch_prep = prepare_embedding(batch_req, &tok, &cfg, &mm).unwrap();
    assert_eq!(batch_prep.len(), 5);
    assert!(batch_prep.decoded_media_bytes() > 0);
    let PreparedEmbeddingKind::Multimodal(batch_items) = batch_prep.kind else {
        panic!("expected multimodal batch");
    };
    assert!(
        matches!(batch_items[0].parts[0], MultimodalPart::Text(ref s) if s == "first text")
    );
    assert!(matches!(batch_items[1].parts[0], MultimodalPart::Image(_)));
    assert!(matches!(batch_items[2].parts[0], MultimodalPart::Audio(_)));
    assert!(matches!(batch_items[3].parts[0], MultimodalPart::Image(_)));
    assert!(
        matches!(batch_items[4].parts[0], MultimodalPart::Text(ref s) if s == "last text")
    );
}

#[test]
fn embedding_tokenizer_does_not_parse_special_tokens_in_text() {
    let mut cfg = lily::embeddinggemma2::config::Config::embeddinggemma_2();
    cfg.add_bos = true;
    cfg.add_eos = true;
    let mut vocab = serde_json::Map::new();
    vocab.insert("<pad>".into(), serde_json::json!(0));
    vocab.insert("<eos>".into(), serde_json::json!(cfg.eos));
    vocab.insert("<bos>".into(), serde_json::json!(cfg.bos));
    vocab.insert("<|image|>".into(), serde_json::json!(258_880));
    for (idx, b) in (32u8..=126u8).enumerate() {
        let ch = if b == b' ' { 'Ġ' } else { b as char };
        vocab
            .entry(ch.to_string())
            .or_insert_with(|| serde_json::json!(10 + idx as u32));
    }
    let spec = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": cfg.bos, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": cfg.eos, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 258_880, "content": "<|image|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        }
    });
    let inner = tokenizers::Tokenizer::from_bytes(spec.to_string().as_bytes()).unwrap();
    let tok = lily::embeddinggemma2::tokenizer::EmbeddingTokenizer::from_raw_parts(
        inner, &cfg,
    );

    let raw = tok.encode_raw("<bos><|image|><eos>").unwrap();
    assert!(!raw.contains(&cfg.bos), "raw matched BOS: {raw:?}");
    assert!(!raw.contains(&cfg.eos), "raw matched EOS: {raw:?}");
    assert!(!raw.contains(&258_880), "raw matched <|image|>: {raw:?}");

    let ids = tok.encode("<bos>hi").unwrap();
    assert_eq!(ids.first().copied(), Some(cfg.bos));
    assert_eq!(ids.last().copied(), Some(cfg.eos));
    assert!(!ids[1..ids.len() - 1].contains(&cfg.bos), "body matched BOS: {ids:?}");
}

/// On Qwen4 (`('xhigh', 'high', 'low', 'off')`), CLI default `medium`,
/// top-level `reasoning_effort: "medium"`, and `chat_template_kwargs`
/// `reasoning_effort: "medium"` must all select the `medium` thinking budget
/// while rendering `high` into the prompt.
#[test]
fn qwen4_medium_effort_keeps_medium_budget_across_cli_request_and_kwargs() {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {
                "a": 0, "e": 1, "h": 2, "i": 3, "l": 4, "o": 5, "w": 6,
                "x": 7, "g": 8, "f": 9, " ": 10
            },
            "unk_token": " "
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "."},
            "behavior": "Isolated",
            "invert": false
        },
        "decoder": {"type": "Fuse"}
    })
    .to_string();
    let inner = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let tpl = "{%- set effort = reasoning_effort if reasoning_effort is defined else 'xhigh' -%}\
        {%- if effort not in ('xhigh', 'high', 'low', 'off') -%}\
            {{- raise_exception('bad effort') -}}\
        {%- endif -%}\
        {{- effort -}}"
        .to_string();
    let tok = Tokenizer::new(inner, &serde_json::Value::Null, tpl).unwrap();
    let budgets = ThinkingBudgets::parse("low=4000,medium=8000,xhigh=16000").unwrap();
    let make_defaults = |default_effort: Option<&str>| Defaults {
        sampling: SamplingParams::greedy(),
        thinking: true,
        reasoning_effort: default_effort.map(str::to_string),
        thinking_controls: ThinkingDefaults { budgets, ..ThinkingDefaults::default() },
        tool_loop_max_repeats: 0,
    };
    let images = ImagePolicy::unavailable("none");

    let prep = |body: serde_json::Value, default_effort: Option<&str>| {
        let req: ChatRequest = serde_json::from_value(body).unwrap();
        let p = prepare_chat(
            req,
            &tok,
            &make_defaults(default_effort),
            4096,
            &images,
            &Grammars::new(&[]),
        )
        .unwrap();
        let text = tok.decode(&p.prompt, false).unwrap();
        (p.thinking.budget, text)
    };

    // CLI default medium, request medium, and kwargs medium all agree.
    assert_eq!(
        prep(
            serde_json::json!({"messages": [{"role": "user", "content": "a"}]}),
            Some("medium")
        ),
        (Some(8000), "high".into())
    );
    assert_eq!(
        prep(
            serde_json::json!({"messages": [{"role": "user", "content": "a"}], "reasoning_effort": "medium"}),
            None,
        ),
        (Some(8000), "high".into())
    );
    assert_eq!(
        prep(
            serde_json::json!({"messages": [{"role": "user", "content": "a"}], "chat_template_kwargs": {"reasoning_effort": "medium"}}),
            None,
        ),
        (Some(8000), "high".into())
    );
    // Explicit high and xhigh get the xhigh budget; high renders high, xhigh renders xhigh.
    assert_eq!(
        prep(
            serde_json::json!({"messages": [{"role": "user", "content": "a"}], "reasoning_effort": "high"}),
            None,
        ),
        (Some(16000), "high".into())
    );
    assert_eq!(
        prep(
            serde_json::json!({"messages": [{"role": "user", "content": "a"}], "reasoning_effort": "xhigh"}),
            None,
        ),
        (Some(16000), "xhigh".into())
    );
}

#[test]
fn a_null_field_reads_as_an_unset_one() {
    // Every optional field, so that a new one that refuses null shows up here.
    let shared = [
        "model",
        "max_tokens",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "stop",
        "ignore_eos",
        "n",
        "logprobs",
        "prompt_cache_key",
        "thinking_budget",
        "thinking_nudges",
        "tool_call_ends_thinking",
        "strict_thinking",
    ];
    let chat = [
        "tools",
        "tool_choice",
        "max_completion_tokens",
        "response_format",
        "reasoning_effort",
        "enable_thinking",
        "chat_template_kwargs",
    ];
    let unset = serde_json::json!({"messages": [{"role": "user", "content": "a"}]});
    let expected: ChatRequest = serde_json::from_value(unset.clone()).unwrap();
    for field in shared.iter().chain(&chat) {
        let mut body = unset.clone();
        body[*field] = Value::Null;
        let request: ChatRequest = serde_json::from_slice(body.to_string().as_bytes())
            .unwrap_or_else(|e| panic!("chat {field}: {e}"));
        assert_eq!(format!("{request:?}"), format!("{expected:?}"), "chat {field}");
    }
    let unset = serde_json::json!({"prompt": "a"});
    let expected: CompletionRequest = serde_json::from_value(unset.clone()).unwrap();
    for field in shared.iter().chain(&["echo"]) {
        let mut body = unset.clone();
        body[*field] = Value::Null;
        let request: CompletionRequest =
            serde_json::from_slice(body.to_string().as_bytes())
                .unwrap_or_else(|e| panic!("completion {field}: {e}"));
        assert_eq!(
            format!("{request:?}"),
            format!("{expected:?}"),
            "completion {field}"
        );
    }
    // Null is the only addition: another type is still refused.
    for value in [serde_json::json!("true"), serde_json::json!(1)] {
        for field in ["stream", "ignore_eos"] {
            let mut body = unset.clone();
            body[field] = value.clone();
            assert!(serde_json::from_value::<CompletionRequest>(body).is_err());
        }
    }
}

#[test]
fn empty_stop_strings_are_dropped_on_chat_and_completions() {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"a": 0, " ": 1},
            "unk_token": " "
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "."},
            "behavior": "Isolated",
            "invert": false
        },
        "decoder": {"type": "Fuse"}
    })
    .to_string();
    let inner = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let tok = Tokenizer::new(
        inner,
        &serde_json::Value::Null,
        "{{ messages[0].content }}".into(),
    )
    .unwrap();
    let defaults = Defaults {
        sampling: SamplingParams::greedy(),
        thinking: false,
        reasoning_effort: None,
        thinking_controls: ThinkingDefaults::default(),
        tool_loop_max_repeats: 0,
    };
    let images = ImagePolicy::unavailable("none");

    for (stop, expected) in [
        (serde_json::json!(""), vec![]),
        (serde_json::json!([]), vec![]),
        (serde_json::json!([""]), vec![]),
        (serde_json::json!(["", "END", ""]), vec!["END"]),
        // Only the empty string goes: whitespace is a stop string of its own.
        (serde_json::json!([" ", "\n"]), vec![" ", "\n"]),
    ] {
        let chat: ChatRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "a"}], "stop": stop,
        }))
        .unwrap();
        let chat =
            prepare_chat(chat, &tok, &defaults, 4096, &images, &Grammars::new(&[]))
                .unwrap();
        assert_eq!(chat.stop_strings, expected, "chat {stop}");
        let completion: CompletionRequest =
            serde_json::from_value(serde_json::json!({"prompt": "a", "stop": stop}))
                .unwrap();
        let completion = prepare_completion(completion, &tok, &defaults, 4096).unwrap();
        assert_eq!(completion.stop_strings, expected, "completion {stop}");
    }
}

#[test]
fn ignore_eos_defaults_to_false_and_propagates_on_chat_and_completions() {
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"a": 0, " ": 1},
            "unk_token": " "
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "."},
            "behavior": "Isolated",
            "invert": false
        },
        "decoder": {"type": "Fuse"}
    })
    .to_string();
    let inner = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let tok = Tokenizer::new(
        inner,
        &serde_json::Value::Null,
        "{{ messages[0].content }}".into(),
    )
    .unwrap();
    let defaults = Defaults {
        sampling: SamplingParams::greedy(),
        thinking: false,
        reasoning_effort: None,
        thinking_controls: ThinkingDefaults::default(),
        tool_loop_max_repeats: 0,
    };
    let images = ImagePolicy::unavailable("none");

    let chat_default: ChatRequest = serde_json::from_value(
        serde_json::json!({"messages": [{"role": "user", "content": "a"}]}),
    )
    .unwrap();
    assert!(
        !prepare_chat(
            chat_default,
            &tok,
            &defaults,
            4096,
            &images,
            &Grammars::new(&[])
        )
        .unwrap()
        .ignore_eos
    );

    let chat_true: ChatRequest = serde_json::from_value(serde_json::json!({
        "messages": [{"role": "user", "content": "a"}],
        "ignore_eos": true,
    }))
    .unwrap();
    assert!(
        prepare_chat(chat_true, &tok, &defaults, 4096, &images, &Grammars::new(&[]))
            .unwrap()
            .ignore_eos
    );

    let cmpl_default: CompletionRequest =
        serde_json::from_value(serde_json::json!({"prompt": "a"})).unwrap();
    assert!(
        !prepare_completion(cmpl_default, &tok, &defaults, 4096).unwrap().ignore_eos
    );

    let cmpl_true: CompletionRequest =
        serde_json::from_value(serde_json::json!({"prompt": "a", "ignore_eos": true}))
            .unwrap();
    assert!(prepare_completion(cmpl_true, &tok, &defaults, 4096).unwrap().ignore_eos);
}

#[test]
fn gemma4_audio_parts_parse_and_expand_placeholders() {
    let content: Content = serde_json::from_value(serde_json::json!([
        {"type": "text", "text": "check "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "input_audio", "input_audio": {"data": "AQID", "format": "wav"}},
        {"type": "audio_url", "audio_url": "data:audio/wav;base64,BAUG"},
    ]))
    .unwrap();
    let items = content.into_items().unwrap();
    assert_eq!(items.len(), 4);
    assert!(
        matches!(&items[1], ContentItem::Image(u) if u.starts_with("data:image/png"))
    );
    assert!(
        matches!(&items[2], ContentItem::Audio { data, format } if data == "AQID" && format.as_deref() == Some("wav"))
    );
    assert!(
        matches!(&items[3], ContentItem::Audio { data, format } if data.starts_with("data:audio/wav") && format.is_none())
    );
    let templ = template_content(items);
    assert_eq!(
        templ,
        serde_json::json!([
            {"type": "text", "text": "check "},
            {"type": "image"},
            {"type": "audio"},
            {"type": "audio"},
        ])
    );

    let ids = Gemma4PlaceholderIds {
        boi: 100,
        eoi: 101,
        image_soft: 102,
        boa: Some(200),
        eoa: Some(201),
        audio_soft: Some(202),
        video_soft: Some(300),
    };
    let mut media = vec![
        PreparedGemma4Media {
            payload: Gemma4MediaPayload::Image(
                lily::embeddinggemma2::media::VisionInput {
                    patches: vec![0.0; 9 * 768],
                    pos_x: vec![0; 9],
                    pos_y: vec![0; 9],
                    grid_w: 3,
                    grid_h: 3,
                    n_patches: 9,
                    soft_tokens: 4,
                },
            ),
            spans: Vec::new(),
            digest: [1; 32],
        },
        PreparedGemma4Media {
            payload: Gemma4MediaPayload::Audio(vec![
                lily::embeddinggemma2::media::AudioMelChunk {
                    data: vec![0.0; 128 * 16],
                    n_frames: 16,
                    n_mel: 128,
                    n_out_tokens: 3,
                },
                lily::embeddinggemma2::media::AudioMelChunk {
                    data: vec![0.0; 128 * 16],
                    n_frames: 16,
                    n_mel: 128,
                    n_out_tokens: 2,
                },
            ]),
            spans: Vec::new(),
            digest: [2; 32],
        },
    ];
    let expanded =
        expand_gemma4_placeholders(&[1, 102, 2, 202, 3], &ids, &mut media).unwrap();
    assert_eq!(
        expanded,
        vec![
            1, 100, 102, 102, 102, 102, 101, 2, 200, 202, 202, 202, 201, 200, 202, 202,
            201, 3
        ]
    );
    assert_eq!(
        media[0].spans,
        vec![lily::gemma4::MediaSpan { start: 2, len: 4, non_causal: true }]
    );
    assert_eq!(
        media[1].spans,
        vec![
            lily::gemma4::MediaSpan { start: 9, len: 3, non_causal: false },
            lily::gemma4::MediaSpan { start: 14, len: 2, non_causal: false },
        ]
    );

    // Stray delimiters and video markers are refused.
    assert!(expand_gemma4_placeholders(&[1, 100, 2], &ids, &mut []).is_err());
    assert!(expand_gemma4_placeholders(&[1, 200, 2], &ids, &mut []).is_err());
    assert!(expand_gemma4_placeholders(&[1, 300, 2], &ids, &mut []).is_err());
    assert!(expand_gemma4_placeholders(&[1, 102, 2], &ids, &mut []).is_err());
}

#[test]
fn embedding_output_options_respect_each_projection_width() {
    assert_eq!(
        embedding_options(None, None, None, 128).unwrap(),
        (EmbeddingFormat::Float, None, true)
    );
    assert_eq!(
        embedding_options(Some("base64"), Some(128), Some(false), 128).unwrap(),
        (EmbeddingFormat::Base64, Some(128), false)
    );
    assert!(embedding_options(None, Some(128), None, 64).is_err());
    assert!(embedding_options(None, Some(0), None, 128).is_err());
    assert!(embedding_options(Some("binary"), None, None, 128).is_err());
}
