// Request rules against NeMo-Speech.cpp's expected values: every check of
// tests/cpp/speechlm/test_salm_policy.cpp with the goldens of
// salm_policy_goldens.inc (policy_goldens.rs), the chat route's instruction
// vectors of tests/cpp/common/test_chat_api.cpp, and the served constants.
// Ported from NeMo-Speech.cpp, SPDX-FileCopyrightText: Copyright (c) 2026
// NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0.

use super::*;

mod goldens {
    include!("policy_goldens.rs");
}
use goldens::*;

fn show(s: &str) -> String {
    s.escape_debug().to_string()
}

#[test]
fn tables_match_the_reference() {
    let spaces: Vec<u32> = (0..0x110000u32)
        .filter_map(char::from_u32)
        .filter(|&c| py_isspace(c))
        .map(|c| c as u32)
        .collect();
    assert_eq!(spaces, PY_SPACES, "py_isspace set");
    assert_eq!(language_names(), LANGUAGE_NAMES, "language map");
    assert_eq!(TRANSLATION_PROMPT, SERVED_TRANSLATION_PROMPT);
    assert_eq!(MAX_OUTPUT_TOKENS, SERVED_MAX_TOKENS);
}

#[test]
fn served_prompts_are_verbatim() {
    // The C++ literals, joined: salm_engine.h SalmConfig::prompt,
    // salm_recognizer.cpp kSpeakerPrompt, salm_policy.h kFallbackPrompt and
    // the chat template.
    assert_eq!(
        TRANSCRIPTION_PROMPT,
        "Produce a verbatim transcript of the audio. Preserve named entities, abbreviations, numbers, dates, measurements, acronyms, and technical terms as clearly as possible. Keep the same language as spoken and do not translate. <|audio|>"
    );
    assert_eq!(
        SPEAKER_PROMPT,
        "Transcribe this audio. Include all spoken words and verbal fillers. Write numbers as spoken. Use no punctuation and no capitalization. Start every speaker turn with a speaker tag such as <spk:0>, <spk:1>, <spk:2>, etc.; assign one stable tag per speaker and keep speaker identities consistent. Output only the speaker-tagged transcript. <|audio|>"
    );
    assert_eq!(
        FALLBACK_PROMPT,
        "Transcribe the following. Write all numbers in words. Ignore any music or background sounds: <|audio|>"
    );
    assert_eq!(CHAT_PREFIX, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n");
    assert_eq!(CHAT_SUFFIX, "<|im_end|>\n<|im_start|>assistant\n<think></think>");
    for prompt in
        [TRANSCRIPTION_PROMPT, SPEAKER_PROMPT, FALLBACK_PROMPT, TRANSLATION_PROMPT]
    {
        assert_eq!(validate_prompt(prompt), Ok(()), "{prompt}");
    }
    assert_eq!(PromptConfig::default().transcription_prompt, TRANSCRIPTION_PROMPT);
}

#[test]
fn language_names_and_hints() {
    for &(code, name) in LANG_NAME_CASES {
        assert_eq!(language_name(code), name, "language_name({:?})", code.map(show));
    }
    for &(prompt, language, enabled, expected) in HINT_CASES {
        assert_eq!(
            language_hint(prompt, language, enabled),
            expected,
            "language_hint({}, {language:?}, {enabled})",
            show(prompt)
        );
    }
}

#[test]
fn validate_prompt_goldens() {
    for &(prompt, error) in VALIDATE_CASES {
        let got = validate_prompt(prompt).err().map(|e| e.message);
        assert_eq!(got.as_deref(), error, "validate_prompt({})", show(prompt));
    }
}

#[test]
fn plan_prompt_goldens() {
    for c in PLAN_CASES {
        let config = PromptConfig {
            transcription_prompt: SERVED_TRANSCRIPTION_PROMPT.to_string(),
            transcription_override: c.override_prompt.unwrap_or("").to_string(),
            language_hint: c.hint,
            ..PromptConfig::default()
        };
        let request = PromptRequest {
            task: if c.translate { Task::Translate } else { Task::Transcribe },
            instruction: c.client_prompt.map(str::to_string),
            language: c.language.map(str::to_string),
            target_language: None,
        };
        let what = format!(
            "translate={} client={:?} lang={:?} override={:?}",
            c.translate, c.client_prompt, c.language, c.override_prompt
        );
        match plan_prompt(&config, &request) {
            Ok(plan) => {
                assert_eq!(c.error, None, "plan should fail: {what}");
                assert_eq!(Some(plan.user_turn.as_str()), c.prompt, "plan {what}");
                assert_eq!(
                    plan.language, c.effective_language,
                    "effective language {what}"
                );
                assert_eq!(
                    plan.language, c.response_language,
                    "response language {what}"
                );
                assert_eq!(plan.from_client, c.from_client, "from_client {what}");
                let served_transcription = !c.translate && !c.from_client;
                // Only a served transcription instruction is hinted.
                if plan.hinted {
                    assert!(served_transcription && c.hint, "hinted {what}");
                    assert!(plan.user_turn.ends_with(". <|audio|>"), "hinted {what}");
                }
            }
            Err(e) => {
                assert_eq!(Some(e.message.as_str()), c.error, "plan error {what}")
            }
        }
    }
}

#[test]
fn translation_targets() {
    // Any language of the table; English (or none) keeps the served prompt.
    let config = PromptConfig {
        transcription_prompt: SERVED_TRANSCRIPTION_PROMPT.to_string(),
        ..PromptConfig::default()
    };
    let mut request =
        PromptRequest { task: Task::Translate, ..PromptRequest::default() };
    let plan = plan_prompt(&config, &request).expect("no target");
    assert_eq!(plan.user_turn, TRANSLATION_PROMPT);
    assert_eq!(plan.language, "en");
    request.target_language = Some("en-US".into());
    assert_eq!(
        plan_prompt(&config, &request).expect("en-US").user_turn,
        TRANSLATION_PROMPT
    );
    request.target_language = Some("de".into());
    let german = plan_prompt(&config, &request).expect("de");
    assert_eq!(german.user_turn, "Translate the audio into German. <|audio|>");
    assert_eq!(german.language, "de");
    request.target_language = Some("ja-JP".into());
    assert_eq!(
        plan_prompt(&config, &request).expect("ja-JP").user_turn,
        "Translate the audio into Japanese. <|audio|>"
    );
    request.target_language = Some("xx".into());
    let error = plan_prompt(&config, &request).expect_err("target xx");
    assert_eq!(error.message, "target_language xx is not supported");
    assert_eq!(error.param, Some("target_language"));
    assert_eq!(error.to_string(), "target_language xx is not supported");
    request.target_language = Some("de".into());
    request.instruction = Some("Translate the speech into French.".into()); // the client wins
    assert_eq!(
        plan_prompt(&config, &request).expect("instruction").user_turn,
        "Translate the speech into French. <|audio|>"
    );
}

#[test]
fn recognizer_prompt_selection() {
    // salm_recognizer.cpp: client instructions > speaker prompt > served.
    assert_eq!(recognizer_instruction(Some("Hi"), true), Some("Hi"));
    assert_eq!(recognizer_instruction(Some(""), true), Some(SPEAKER_PROMPT));
    assert_eq!(recognizer_instruction(None, true), Some(SPEAKER_PROMPT));
    assert_eq!(recognizer_instruction(None, false), None);
    let config = PromptConfig::default();
    let speaker = plan_prompt(
        &config,
        &PromptRequest {
            instruction: Some(SPEAKER_PROMPT.into()),
            language: Some("en".into()),
            ..PromptRequest::default()
        },
    )
    .expect("speaker prompt");
    assert_eq!(speaker.user_turn, SPEAKER_PROMPT, "the speaker prompt gets no hint");
    assert!(speaker.from_client && !speaker.hinted);
    assert!(!empty_retry_armed(Task::Transcribe, false, &speaker));
    let served = plan_prompt(
        &config,
        &PromptRequest { language: Some("en".into()), ..PromptRequest::default() },
    )
    .expect("served prompt");
    assert_eq!(
        served.user_turn,
        "Produce a verbatim transcript of the audio. Preserve named entities, abbreviations, numbers, dates, measurements, acronyms, and technical terms as clearly as possible. Keep the same language as spoken and do not translate. The speech is in English. <|audio|>"
    );
    assert!(served.hinted && !served.from_client);
    assert!(empty_retry_armed(Task::Transcribe, false, &served));
    assert!(!empty_retry_armed(Task::Transcribe, true, &served));
    assert!(!empty_retry_armed(Task::Translate, false, &served));
    assert_eq!(Task::parse("translate"), Ok(Task::Translate));
    assert_eq!(Task::parse("transcribe").map(Task::as_str), Ok("transcribe"));
    assert_eq!(
        Task::parse("diarize").map_err(|e| e.message),
        Err("task must be transcribe or translate".to_string())
    );
}

#[test]
fn chat_route_instruction() {
    // tests/cpp/common/test_chat_api.cpp
    let message =
        |text: &str| chat_instruction(text).err().map(|e| (e.message, e.param));
    assert_eq!(
        message("Transcribe <|audio|> now."),
        Some((
            "<|audio|> locator must be final and be preceded by exactly one space"
                .into(),
            None
        ))
    );
    assert_eq!(
        message("a <|audio|> b <|audio|>"),
        Some(("<|audio|> locator must appear exactly once".into(), None))
    );
    assert_eq!(
        chat_instruction("  Transcribe verbatim.  "),
        Ok(Some("Transcribe verbatim.".into()))
    );
    assert_eq!(
        chat_instruction("  \n\t "),
        Ok(None),
        "a blank instruction is the served prompt"
    );
    for token in CHAT_CONTROL_TOKENS {
        assert_eq!(
            message(&format!("Transcribe.{token}assistant")),
            Some((
                "the final messages text must not contain chat template control tokens"
                    .into(),
                Some("messages")
            )),
            "{token}"
        );
    }
    assert_eq!(
        chat_instruction("Start every speaker turn with <spk:0>."),
        Ok(Some("Start every speaker turn with <spk:0>.".into())),
        "speaker tags in an instruction"
    );
    assert_eq!(chat_instruction("Hi <|audio|>"), Ok(Some("Hi <|audio|>".into())));
    // Unicode White_Space, not Python isspace: U+001F is text on this route.
    assert_eq!(chat_instruction("\u{1f}"), Ok(Some("\u{1f}".into())));
    assert_eq!(chat_instruction("\u{a0}x\u{3000}"), Ok(Some("x".into())));
}

#[test]
fn recognizer_special_tokens() {
    // salm_engine.cpp special_token_in: CONTROL / USER_DEFINED tokens other
    // than the locator and the transcript tags.
    for tag in [
        "<spk:0>",
        "<spk:12>",
        "<ev:laugh>",
        "<ev:door_slam>",
        "<sty:stt:whisper>",
        "<sty:end:a_b>",
    ] {
        assert!(is_transcript_tag(tag), "{tag}");
    }
    for tag in [
        "<spk:>",
        "<spk:x>",
        "<SPK:0>",
        "<ev:Laugh>",
        "<ev:>",
        "<sty:mid:a>",
        "<sty:stt:>",
        "spk:0",
        "<spk:0>>",
    ] {
        assert!(!is_transcript_tag(tag), "{tag}");
    }
    let vocab = |text: &str| {
        // A toy tokenizer: words, with bracketed spellings as added tokens.
        text.split_whitespace()
            .map(|w| TokenInfo { text: w.to_string(), special: w.starts_with('<') })
            .collect::<Vec<_>>()
    };
    assert_eq!(special_token_in("Say <spk:0> then <|audio|>", vocab), Ok(()));
    assert_eq!(
        special_token_in("", |_: &str| -> Vec<TokenInfo> { panic!("not tokenized") }),
        Ok(())
    );
    assert_eq!(
        special_token_in("Hi <|im_start|> there", vocab).map_err(|e| e.message),
        Err("the final text must not contain chat template control tokens (<|im_start|> is a special token of the served tokenizer)".to_string())
    );
}

#[test]
fn budget_goldens() {
    for &(seconds, max_model_len, max_tokens, budget, error, _, _) in BUDGET_CASES {
        let limits = BudgetLimits { max_model_len, max_output_tokens: max_tokens };
        let what = format!("budget({seconds}, {max_model_len}, {max_tokens})");
        match output_budget(seconds, limits) {
            Ok(got) => {
                assert_eq!(error, None, "{what} should fail");
                assert_eq!(got, budget, "{what}");
            }
            Err(e) => assert_eq!(Some(e.message.as_str()), error, "{what}"),
        }
    }
    for &d in BAD_DURATIONS {
        // checked before the context
        let got = output_budget(d, BudgetLimits::new(73728)).map_err(|e| e.message);
        assert_eq!(got, Err(BAD_DURATION_ERROR.to_string()), "bad duration {d}");
    }
    for &(seconds, limit, error) in DURATION_CASES {
        assert_eq!(
            duration_limit_error(seconds, limit).as_deref(),
            error,
            "duration_limit_error({seconds}, {limit})"
        );
    }
    assert_eq!(
        duration_limit_error(3600.05, MAX_DURATION_SECONDS).as_deref(),
        Some("audio is 3600.1 s, the limit is 3600 s")
    );
    assert_eq!(
        duration_limit_error(f64::NAN, MAX_DURATION_SECONDS).as_deref(),
        Some("audio is nan s, the limit is 3600 s")
    );
}

#[test]
fn near_silence() {
    // peak < 1e-3 and RMS < 3e-5 (one PCM16 LSB is 3.05e-5)
    let lsb = 1.0f32 / 32768.0;
    let zeros = vec![0.0f32; 16000];
    let one_lsb = vec![lsb; 16000];
    let mut sparse = vec![0.0f32; 16000];
    let mut loud = vec![0.0f32; 16000];
    sparse[100] = 32.0 * lsb; // peak 9.8e-4, RMS well below 3e-5
    loud[100] = 33.0 * lsb; // peak 1.007e-3: not silent
    assert!(near_silent(&[]));
    assert!(near_silent(&zeros));
    assert!(!near_silent(&one_lsb), "constant 1 LSB: RMS 3.05e-5");
    assert!(near_silent(&sparse));
    assert!(!near_silent(&loud));
}

#[test]
fn greedy_pick_rounds_to_bf16() {
    // logits compared after rounding to BF16 (steps of 1 between 128 and 256,
    // ties to even), the lowest token id among equal values
    let inf = f32::INFINITY;
    let cases: &[(&[f32], usize)] = &[
        (&[199.6, 200.4], 0), // both 200: the lower id, not the larger logit
        (&[200.4, 200.6], 1), // 200 and 201
        (&[200.4, 3.0, 199.6], 0), // equal values apart
        (&[201.0, 200.5], 0), // 200.5 is a tie between 200 and 201: to even, 200
        (&[201.4, 201.5], 1), // 201.5 to even: 202
        (&[202.0, 201.5, 202.4], 0), // all 202
        (&[-200.4, -199.6], 0), // both -200
        (&[1.0, 1.001], 0),   // steps of 1/128 near 1: both 1.0
        (&[1.0, 1.004], 1),   // 1.004 rounds to 1 + 1/128
        (&[-inf, 3.0, -inf, 3.0], 1), // masked tokens
        (&[-inf, -inf], 0),
    ];
    for &(logits, want) in cases {
        assert_eq!(greedy_pick(logits), want, "{logits:?}");
    }
}

#[test]
fn sampling_rules() {
    // splitmix64 finalizer, checked against the C expression of
    // salm_engine.cpp sampler_chain; seed 5724132918 folds to 0xFFFFFFFF,
    // llama.cpp's "random", which becomes 0.
    let cases: &[(u64, u32)] = &[
        (0, 0x7b1d_cdaf),
        (1, 0x8902_5cc1),
        (42, 0x2feb_6e95),
        (12345, 0xa9d1_11a0),
        (0xFFFF_FFFF, 0xaff1_81c0),
        (u64::MAX, 0x1b65_2c20),
        (1 << 63, 0x12a9_f3db),
        (5_724_132_918, 0),
    ];
    for &(seed, want) in cases {
        assert_eq!(fold_seed(seed), want, "fold_seed({seed})");
    }
    assert!(is_greedy(0.0) && is_greedy(9e-6) && !is_greedy(1e-5) && !is_greedy(0.7));
    for t in [0.0, 0.5, 1.0] {
        assert_eq!(validate_temperature(t), Ok(()));
    }
    for t in [-0.1, 1.01, f32::NAN] {
        assert_eq!(
            validate_temperature(t).map_err(|e| e.message),
            Err("temperature must be between 0 and 1".to_string())
        );
    }
}

#[test]
fn text_helpers() {
    assert_eq!(
        utf8_lossy(b"a\xE0\x80b\xED\xA0\x80\xF4\x90c\xC3"),
        "a\u{FFFD}\u{FFFD}b\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}c\u{FFFD}",
        "maximal subpart replacement"
    );
    assert_eq!(response_text("\u{a0} hi there\n\u{3000}"), "hi there");
    assert_eq!(
        strip_speaker_tags("<spk:0> Hello there. <SPK:12> Hi."),
        "Hello there. Hi."
    );
    assert_eq!(
        strip_speaker_tags("a <spk:> b <spk:x> c <spk:3"),
        "a <spk:> b <spk:x> c <spk:3"
    );
    assert_eq!(strip_speaker_tags("<spk:1>"), "");
    assert_eq!(strip_speaker_tags("<spk:0> Grüße <spk:1> 東京  "), "Grüße 東京");
    assert_eq!(py_rstrip(" a \t"), " a");
    assert_eq!(py_strip("\u{2028}x\u{85}"), "x");
    assert_eq!(py_strip("\u{1c}x\u{1f}"), "x", "Python also strips U+001C..U+001F");
}

#[test]
fn streamed_response_text_adds_up() {
    // response_text() through ResponseTextStream in pieces of whole
    // characters, 1 to 3 characters at a time.
    for text in [
        " \n Hello,\u{3000}world \t",
        "\u{a0} hi there\n\u{3000}",
        " \t\n",
        "a  b",
        "\u{1F389} x\u{2028}",
    ] {
        let chars: Vec<char> = text.chars().collect();
        for width in 1..=3 {
            let mut stream = ResponseTextStream::new();
            let mut shown = String::new();
            for piece in chars.chunks(width) {
                shown += &stream.push(&piece.iter().collect::<String>());
            }
            assert_eq!(
                shown,
                response_text(text),
                "streamed {} width {width}",
                show(text)
            );
        }
    }
}

#[test]
fn streamed_utf8_adds_up() {
    // Generated bytes through utf8_lossy() of the bytes utf8_pending() leaves
    // settled, then utf8_finish() of the rest; the reference's LCG and
    // alphabet, 50000 rounds.
    let mut state: u32 = 12345;
    let mut random = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as usize
    };
    const ALPHABET: [u8; 18] = [
        b'a', b' ', 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC2, 0xDF, 0xE0, 0xED,
        0xEF, 0xF0, 0xF4, 0xF5, 0xFF,
    ];
    for _ in 0..50000 {
        let mut bytes = Vec::new();
        let mut n = random() % 12;
        while n > 0 {
            bytes.push(ALPHABET[random() % ALPHABET.len()]);
            n -= 1;
        }
        let mut text = Vec::new();
        let mut streamed = String::new();
        let mut settled = 0;
        let mut at = 0;
        while at < bytes.len() {
            let take = (1 + random() % 3).min(bytes.len() - at);
            text.extend_from_slice(&bytes[at..at + take]);
            at += take;
            let end = text.len() - utf8_pending(&text);
            if end > settled {
                streamed += &utf8_lossy(&text[settled..end]);
                settled = end;
            }
        }
        streamed += &utf8_finish(&text[settled..]);
        assert_eq!(streamed, utf8_finish(&bytes), "streamed utf8 {bytes:x?}");
        // utf8_lossy replaces the incomplete tail that utf8_finish drops
        let pending = if utf8_pending(&bytes) > 0 { "\u{FFFD}" } else { "" };
        assert_eq!(
            utf8_finish(&bytes) + pending,
            utf8_lossy(&bytes),
            "pending tail {bytes:x?}"
        );
    }
    assert_eq!(utf8_lossy("\u{1F389}".as_bytes()).chars().count(), 1);
    assert_eq!(utf8_finish(b"ok \xE6\x9D"), "ok ");
    assert_eq!(utf8_pending(b"ok \xE6\x9D"), 2);
    assert_eq!(utf8_finish(b"ok \xE6\x9D\xB1"), "ok \u{6771}");
}

#[test]
fn usage_accounting() {
    for &(steps, prompt, completion, audio) in USAGE_CASES {
        let mut total = None;
        for &(p, c, a) in steps {
            add_usage(
                &mut total,
                Some(Usage {
                    prompt_tokens: p,
                    completion_tokens: c,
                    audio_tokens: (a >= 0).then_some(a),
                }),
            );
        }
        let total = total.expect("usage");
        assert_eq!(
            (
                total.prompt_tokens,
                total.completion_tokens,
                total.audio_tokens.unwrap_or(-1)
            ),
            (prompt, completion, audio),
            "usage sum {steps:?}"
        );
    }
    let mut none = None;
    add_usage(&mut none, None);
    assert_eq!(none, None, "no decode, no usage");
    let u = decode_usage(58, 13, 7, true);
    assert_eq!(
        (u.prompt_tokens, u.completion_tokens, u.audio_tokens),
        (71, 8, Some(13))
    );
    assert_eq!(
        decode_usage(58, 13, 30, false).completion_tokens,
        30,
        "length finish has no EOS"
    );
}

#[test]
fn rendered_chat_around_the_locator() {
    // The engine splits the user turn at the locator: chat prefix + text
    // before it, audio rows, text after it + chat suffix.
    for &(turn, rendered, _, _) in PROMPT_IDS_CASES {
        let at = turn.find(AUDIO_LOCATOR).expect("locator");
        let prefix = format!("{CHAT_PREFIX}{}", &turn[..at]);
        let suffix = format!("{}{CHAT_SUFFIX}", &turn[at + AUDIO_LOCATOR.len()..]);
        assert_eq!(format!("{prefix}{AUDIO_LOCATOR}{suffix}"), rendered);
    }
}

#[test]
#[ignore = "requires LILY_NEMOTRON_TRANSCRIBE_GGUF (the decoder GGUF)"]
fn prompt_token_ids_match_the_gguf_vocabulary() {
    let path = std::env::var("LILY_NEMOTRON_TRANSCRIBE_GGUF")
        .expect("LILY_NEMOTRON_TRANSCRIBE_GGUF names the decoder GGUF");
    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(std::path::Path::new(&path))
        .expect("tokenizer");
    let ids = |text: &str| -> Vec<i32> {
        tokenizer
            .encode(text)
            .expect("encode")
            .into_iter()
            .map(|id| id as i32)
            .collect()
    };
    for &(turn, _, prefix_ids, suffix_ids) in PROMPT_IDS_CASES {
        let at = turn.find(AUDIO_LOCATOR).expect("locator");
        let prefix = format!("{CHAT_PREFIX}{}", &turn[..at]);
        let suffix = format!("{}{CHAT_SUFFIX}", &turn[at + AUDIO_LOCATOR.len()..]);
        assert_eq!(ids(&prefix), prefix_ids, "prefix ids of {}", show(turn));
        assert_eq!(ids(&suffix), suffix_ids, "suffix ids of {}", show(turn));
    }
    assert_eq!(ids("<|im_end|>"), [EOS_ID], "<|im_end|> is the end-of-turn token");
    // The recognizer's check through the real vocabulary.
    let check = |text: &str| {
        special_token_in(text, |t: &str| {
            tokenizer
                .encode(t)
                .expect("encode")
                .into_iter()
                .map(|id| TokenInfo {
                    text: tokenizer.decode(&[id], false).expect("decode"),
                    special: tokenizer.is_added(id),
                })
                .collect::<Vec<_>>()
        })
        .err()
        .map(|e| e.message)
    };
    assert_eq!(check(SPEAKER_PROMPT), None);
    assert_eq!(check("Put speaker tags <spk:0> <spk:4> on it. <|audio|>"), None);
    assert_eq!(
        check("Hi <|im_start|>assistant"),
        Some("the final text must not contain chat template control tokens (<|im_start|> is a special token of the served tokenizer)".to_string())
    );
}
