//! The word aligner against the reference's goldens
//! (`tests/goldens/nemotron_transcribe/timestamp_*.json`, copied from
//! NeMo-Speech.cpp and generated there from NeMo main 6f558408db): the same
//! checks as the reference's `tests/cpp/speechlm/test_ctc_timestamp.cpp`, plus
//! the request assembly (`word_timestamps`) on the golden records. The checks
//! that need the head's SentencePiece model are `#[ignore]`d and read it from
//! `LILY_NEMOTRON_ENCODER_GGUF`.

use super::*;
use serde_json::Value;

/// Replay a saved CLI transcript without loading or running the decoder.
#[test]
#[ignore = "requires LILY_NEMOTRON_ENCODER_GGUF, LILY_TRANSCRIBE_WAV and LILY_TRANSCRIBE_JSON"]
fn encoder_replays_transcript() -> Result<()> {
    use crate::{
        metal::MetalContext,
        nemotron_transcribe::{audio, pee},
    };
    use std::{env, fs, path::PathBuf, time::Instant};

    struct Head<'a>(&'a MetalContext, &'a pee::CtcHead, pee::CtcEvidence);
    impl Emissions for Head<'_> {
        fn emissions(&self, columns: &[u32]) -> Result<Vec<f32>> {
            let lp = self.1.emissions(self.0, &self.2, columns, true)?;
            eprintln!(
                "{} columns, {} nonfinite",
                columns.len(),
                lp.iter().filter(|x| !x.is_finite()).count()
            );
            Ok(lp)
        }
    }

    crate::instance::acquire()?;
    let ctx = MetalContext::new()?;
    let path = PathBuf::from(env::var("LILY_NEMOTRON_ENCODER_GGUF")?);
    let model = pee::PeeEncoder::load(&ctx, &path)?;
    let tokenizer = SentencePiece::from_gguf(&path)?;
    let audio = audio::load_audio(&fs::read(env::var("LILY_TRANSCRIBE_WAV")?)?)?;
    let saved: Value =
        serde_json::from_slice(&fs::read(env::var("LILY_TRANSCRIBE_JSON")?)?)?;
    let text = saved["text"].as_str().unwrap();
    let t = Instant::now();
    let encoded = model.encode(&ctx, &audio.samples)?;
    let ctc = model.ctc.as_ref().unwrap();
    let head = Head(&ctx, ctc, ctc.run(&ctx, &encoded.asr_states16, encoded.frames)?);
    let speakers = model.cfg.num_speakers;
    let ev = TimestampEvidence {
        head: Some(&head),
        encoder_frames: encoded.frames,
        upsampling: head.2.upsampling,
        blank: ctc.blank_id() as u32,
        activity: Some(&encoded.p80),
        activity_frames: encoded.frames,
        activity10: Some(&encoded.p10),
        activity10_frames: encoded.p10.len() / speakers,
        speakers,
        duration_seconds: audio.samples.len() as f64 / 16000.0,
    };
    eprintln!("encoder + CTC {:?}", t.elapsed());
    let t = Instant::now();
    let d = word_timestamps(&tokenizer, &ctc.cfg.model_name, &ev, text, &[]);
    eprintln!(
        "alignment {:?}: {} words, {} unaligned, warnings {:?}, error {}",
        t.elapsed(),
        d.words.len(),
        d.unaligned_words,
        d.warnings,
        d.error
    );
    assert!(!d.words.is_empty());
    let first = d.words.first().unwrap().start;
    let last = d.words.last().unwrap().end;
    let largest_gap =
        d.words.windows(2).map(|p| p[1].start - p[0].end).fold(0.0, f64::max);
    eprintln!("first {first}s last {last}s, largest gap {largest_gap}s");
    assert!(first < ev.duration_seconds * 0.1 && last > ev.duration_seconds * 0.9);
    assert_eq!(d.words.len(), timestamp_units(&parse_sot_words(text)).len());
    assert_eq!(d.unaligned_words, 0);
    assert!(d.words.iter().all(|w| 0.0 <= w.start
        && w.start <= w.end
        && w.end <= ev.duration_seconds + 0.001));
    assert!(d.words.windows(2).all(|p| p[0].start <= p[1].start));
    if d.warnings.iter().any(|w| w.contains("full CTC")) {
        assert!(d.words.iter().all(|w| w.speaker < 0 && w.speaker_slot.is_none()));
        assert!(d.words.windows(2).all(|p| p[0].word_index < p[1].word_index));
    }
    Ok(())
}

fn golden(name: &str) -> Value {
    let path = format!(
        "{}/tests/goldens/nemotron_transcribe/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&quote_numbers(&text)).expect("golden JSON")
}

/// serde_json's default float parsing is not always correctly rounded, and
/// the goldens compare doubles exactly: every number becomes a string here
/// and `num` parses it with Rust's exact parser.
fn quote_numbers(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(text.len() + text.len() / 4);
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            out.push(c);
            if c == b'\\' {
                out.push(bytes[i + 1]);
                i += 1;
            } else if c == b'"' {
                in_string = false;
            }
            i += 1;
        } else if c == b'"' {
            in_string = true;
            out.push(c);
            i += 1;
        } else if c == b'-' || c.is_ascii_digit() {
            out.push(b'"');
            while i < bytes.len()
                && matches!(bytes[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
            {
                out.push(bytes[i]);
                i += 1;
            }
            out.push(b'"');
        } else {
            out.push(c);
            i += 1;
        }
    }
    String::from_utf8(out).expect("UTF-8")
}

fn num(v: &Value) -> f64 {
    v.as_str()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("number expected: {v}"))
}
fn int(v: &Value) -> i64 {
    num(v) as i64
}
fn ints(v: &Value) -> Vec<i64> {
    v.as_array().expect("array").iter().map(int).collect()
}
fn usizes(v: &Value) -> Vec<usize> {
    ints(v).into_iter().map(|x| x as usize).collect()
}
fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().unwrap_or_else(|| panic!("array expected: {v}"))
}
fn string(v: &Value) -> &str {
    v.as_str().expect("string")
}

/// float32 arrays stored as "f32:<base64>" or "bf16:<base64>" (little-endian).
fn floats64(v: &Value) -> Vec<f32> {
    let text = string(v);
    let (bf16, body) = if let Some(b) = text.strip_prefix("bf16:") {
        (true, b)
    } else {
        (false, text.strip_prefix("f32:").expect("array encoding"))
    };
    let bytes = super::super::spm::decode_base64(body).expect("base64");
    if bf16 {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect()
    } else {
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    }
}

fn argmax_rows(lp: &[f32], frames: usize, columns: usize) -> Vec<usize> {
    (0..frames)
        .map(|t| {
            let row = &lp[t * columns..(t + 1) * columns];
            let mut best = 0;
            for c in 1..columns {
                if row[c] > row[best] {
                    best = c;
                }
            }
            best
        })
        .collect()
}

// ---- banded search against an exhaustive oracle ----

#[test]
fn banded_search_matches_exhaustive_oracle() {
    for labels in [vec![0usize, 1, 0, 2, 0], vec![0, 1, 0, 1, 0]] {
        for trial in 0..30 {
            let (t_n, c_n, s_n) = (6usize, 3usize, labels.len());
            let scores: Vec<f32> = (0..t_n * c_n)
                .map(|i| (((i + 1) * (trial + 3)) as f32).sin())
                .collect();
            let prior: Vec<f32> =
                (0..t_n).map(|t| -((t * (trial + 1)) as f32).cos().abs()).collect();
            for with_prior in [false, true] {
                let cell = |t: usize, s: usize| {
                    f64::from(scores[t * c_n + labels[s]])
                        + if with_prior && labels[s] != 0 {
                            f64::from(prior[t])
                        } else {
                            0.0
                        }
                };
                let mut best = f64::NEG_INFINITY;
                fn visit(
                    t: usize,
                    s: usize,
                    total: f64,
                    t_n: usize,
                    labels: &[usize],
                    cell: &dyn Fn(usize, usize) -> f64,
                    best: &mut f64,
                ) {
                    let total = total + cell(t, s);
                    let s_n = labels.len();
                    if t == t_n - 1 {
                        if s >= s_n - 2 {
                            *best = best.max(total);
                        }
                        return;
                    }
                    visit(t + 1, s, total, t_n, labels, cell, best);
                    if s + 1 < s_n {
                        visit(t + 1, s + 1, total, t_n, labels, cell, best);
                    }
                    if s + 2 < s_n && labels[s + 2] != 0 && labels[s + 2] != labels[s] {
                        visit(t + 1, s + 2, total, t_n, labels, cell, best);
                    }
                }
                visit(0, 0, 0.0, t_n, &labels, &cell, &mut best);
                visit(0, 1, 0.0, t_n, &labels, &cell, &mut best);
                let positions: Vec<usize> = (0..t_n).collect();
                let found = banded_ctc_search(
                    &scores,
                    c_n,
                    &labels,
                    &positions,
                    with_prior.then_some(prior.as_slice()),
                    &argmax_rows(&scores, t_n, c_n),
                );
                let got: f64 = (0..t_n).map(|t| cell(t, found.path[t] as usize)).sum();
                assert!((best - got).abs() < 1e-5, "oracle {best} vs {got}");
                assert!((f64::from(found.score) - got).abs() < 1e-5, "score");
                let _ = s_n;
            }
        }
    }
    let scores = [1.0f32, 0.0, 1.0, 0.0];
    let impossible =
        banded_ctc_search(&scores, 2, &[0, 1, 0, 1, 0], &[0, 1], None, &[0, 0]);
    assert!(impossible.score.is_infinite() && impossible.path == [-1, -1]);
}

// ---- head windows and Python rounding ----

#[test]
fn golden_head_windows_and_round() {
    let g = golden("timestamp_golden.json");
    for c in arr(&g["head_windows"]) {
        let windows = head_windows(int(&c["frames"]) as usize, 500, 50, 50);
        let expected = arr(&c["windows"]);
        assert_eq!(windows.len(), expected.len());
        for (w, e) in windows.iter().zip(expected) {
            let e = usizes(e);
            assert_eq!(
                [w.start, w.end, w.context_start, w.context_end],
                [e[0], e[1], e[2], e[3]]
            );
        }
    }
    for pair in arr(&g["round6"]) {
        let p = arr(pair);
        assert_eq!(
            round_decimals(num(&p[0]), 6),
            num(&p[1]),
            "round({}, 6)",
            string(&p[0])
        );
    }
}

// ---- transcripts and units ----

#[test]
fn transcript_cleaning_and_tag_grammar() {
    let special: Vec<String> =
        ["</s>", "<|im_start|>", "<spk:0>", "<ev:laughter>", "<sty:end:flat>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    assert_eq!(
        clean_sot_transcript(
            "<spk:0> hi</s> <ev:laughter> <|im_start|>there <sty:end:flat>",
            &special
        ),
        "<spk:0> hi <ev:laughter> there <sty:end:flat>"
    );
    // Python's \d and case folding: Arabic-Indic digits, long s, Kelvin sign.
    let words =
        parse_sot_words("a <spk:\u{663}> b <\u{17f}p\u{212a}:12> c <spk:x> d\u{2014}e");
    let got: Vec<(&str, i32)> =
        words.iter().map(|w| (w.word.as_str(), w.tag)).collect();
    assert_eq!(
        got,
        [("a", -1), ("b", 3), ("c", 12), ("<spk:x>", 12), ("d", 12), ("e", 12)]
    );
    assert!(words.iter().enumerate().all(|(k, w)| w.index == k));
    // Saturation at INT_MAX, and a tag at the very end.
    let words = parse_sot_words("<spk:99999999999> x <spk:1>");
    assert_eq!(words.len(), 1);
    assert_eq!(words[0].tag, i32::MAX);
    assert_eq!(parse_sot_words("x y")[1].tag, 0);
    assert_eq!(speaker_label(-1), "unknown");
    assert_eq!(speaker_label(3), "spk:3");
    assert_eq!(split_whitespace("\u{3000}a\u{85}b \u{1c}c"), ["a", "b", "c"]);
}

#[test]
fn golden_units() {
    let g = golden("timestamp_units_golden.json");
    let cases = arr(&g["cases"]);
    for c in cases {
        let text = string(&c["text"]);
        let words = parse_sot_words(text);
        let lexical = arr(&c["lexical"]);
        assert_eq!(words.len(), lexical.len(), "word count: {text}");
        for (w, l) in words.iter().zip(lexical) {
            assert_eq!(lexical_string(&w.word), string(l), "lexical: {text}");
        }
        assert_eq!(timestamp_script(&words), string(&c["script"]), "script: {text}");
        let units = timestamp_units(&words);
        let expected = arr(&c["units"]);
        assert_eq!(units.len(), expected.len(), "unit count: {text}");
        for (k, (u, e)) in units.iter().zip(expected).enumerate() {
            let e = arr(e);
            assert_eq!(u.word, string(&e[0]), "unit text: {text}");
            assert_eq!(u.kind as i64, int(&e[1]), "unit kind: {text}");
            assert_eq!(u.display, string(&e[2]), "unit display: {text}");
            assert_eq!(u.joins_previous, e[3].as_bool().expect("bool"), "join: {text}");
            assert_eq!(u.index, k);
        }
    }
    assert!(cases.len() >= 30);
}

fn head_tokenizer() -> SentencePiece {
    crate::instance::acquire().expect("instance lock");
    let path = std::env::var_os("LILY_NEMOTRON_ENCODER_GGUF")
        .expect("set LILY_NEMOTRON_ENCODER_GGUF");
    SentencePiece::from_gguf(std::path::Path::new(&path)).expect("CTC tokenizer")
}

#[test]
#[ignore = "requires LILY_NEMOTRON_ENCODER_GGUF"]
fn golden_units_tokenize() {
    let tokenizer = head_tokenizer();
    let blank = 23862u32;
    let g = golden("timestamp_units_golden.json");
    let mut checked = 0;
    for c in arr(&g["cases"]) {
        let text = string(&c["text"]);
        let got = alignment_targets(&tokenizer, text, blank, usize::MAX);
        if let Some(error) = c.get("error") {
            let e = got.expect_err(text);
            assert_eq!(e.to_string(), string(error), "refusal: {text}");
            continue;
        }
        let got = got.unwrap_or_else(|e| panic!("{text}: {e}"));
        let streams = arr(&c["streams"]);
        assert_eq!(got.streams.len(), streams.len(), "streams: {text}");
        for (s, e) in got.streams.iter().zip(streams) {
            let labels: Vec<i64> =
                s.labels.iter().map(|&l| i64::from(got.columns[l])).collect();
            assert_eq!(i64::from(s.tag), int(&e["tag"]), "{text}");
            assert_eq!(labels, ints(&e["labels"]), "labels: {text}");
            let stw: Vec<i64> = s.state_to_word.iter().map(|&x| i64::from(x)).collect();
            assert_eq!(stw, ints(&e["state_to_word"]), "state_to_word: {text}");
        }
        checked += 1;
    }
    assert!(checked > 20);
}

// ---- numerics ----

#[test]
fn golden_numerics() {
    let g = golden("timestamp_aligner_golden.json");
    let n = &g["numerics"];
    let inputs = floats64(&n["log_inputs"]);
    let outputs = floats64(&n["log_outputs"]);
    assert_eq!(inputs.len(), outputs.len());
    for (x, y) in inputs.iter().zip(&outputs) {
        assert_eq!(numpy_log(*x).to_bits(), y.to_bits(), "numpy.log({x:e})");
    }
    for c in arr(&n["resample"]) {
        let probs = floats64(&c["probs"]);
        let expected = floats64(&c["expected"]);
        let got = resample_speaker_probs(
            &probs,
            int(&c["rows"]) as usize,
            int(&c["speakers"]) as usize,
            int(&c["frames"]) as usize,
        )
        .expect("resample");
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits(), "resample");
        }
    }
    for c in arr(&n["diarization"]) {
        let activity = floats64(&c["activity10"]);
        let got = diarization_segments(
            &activity,
            int(&c["frames"]) as usize,
            int(&c["speakers"]) as usize,
            0.01,
            num(&c["duration"]),
            0.0,
        );
        let expected = arr(&c["segments"]);
        assert_eq!(got.len(), expected.len());
        for (s, e) in got.iter().zip(expected) {
            let e = arr(e);
            assert_eq!(s.speaker as i64, int(&e[0]));
            assert_eq!(s.start, num(&e[1]));
            assert_eq!(s.end, num(&e[2]));
        }
    }
}

#[test]
fn golden_lsap() {
    let g = golden("timestamp_aligner_golden.json");
    let cases = arr(&g["lsap"]);
    for c in cases {
        let cost: Vec<f64> = arr(&c["cost"]).iter().map(num).collect();
        let got = linear_sum_assignment(
            &cost,
            int(&c["rows"]) as usize,
            int(&c["cols"]) as usize,
        )
        .expect("lsap");
        let expected: Vec<(usize, usize)> = arr(&c["assignment"])
            .iter()
            .map(|p| {
                let p = usizes(p);
                (p[0], p[1])
            })
            .collect();
        assert_eq!(got, expected, "cost {cost:?}");
    }
    assert!(cases.len() >= 100);
}

// ---- the aligner records ----

fn record_targets(r: &Value) -> AlignmentTargets {
    let words = arr(&r["words"])
        .iter()
        .enumerate()
        .map(|(index, w)| {
            let w = arr(w);
            TranscriptWord {
                word: string(&w[0]).to_string(),
                tag: int(&w[1]) as i32,
                index,
                kind: if string(&w[2]) == "character" {
                    UnitKind::Character
                } else {
                    UnitKind::Word
                },
                display: String::new(),
                joins_previous: false,
            }
        })
        .collect();
    let streams = arr(&r["streams"])
        .iter()
        .map(|s| SpeakerStream {
            tag: int(&s["tag"]) as i32,
            words: usizes(&s["words"]),
            labels: usizes(&s["labels"]),
            state_to_word: ints(&s["state_to_word"])
                .into_iter()
                .map(|x| x as i32)
                .collect(),
        })
        .collect();
    AlignmentTargets {
        words,
        streams,
        columns: ints(&r["columns"]).into_iter().map(|x| x as u32).collect(),
    }
}

fn python_tag(tag: i32) -> String {
    if tag < 0 { "None".into() } else { tag.to_string() }
}

/// NeMo's 10 ms labels (runs of active frames per speaker) as activity.
fn record_activity10(r: &Value) -> Option<Vec<f32>> {
    let rows = r["labels10"].as_array()?;
    let frames = int(&r["label_frames"]) as usize;
    let mut activity = vec![0.0f32; frames * rows.len()];
    for (c, runs) in rows.iter().enumerate() {
        for run in arr(runs) {
            let run = usizes(run);
            for t in run[0]..run[1] {
                activity[t * rows.len() + c] = 1.0;
            }
        }
    }
    Some(activity)
}

#[test]
fn golden_records() {
    let g = golden("timestamp_aligner_golden.json");
    let (mut records, mut rejected, mut words, mut failed, mut banded) =
        (0, 0, 0, 0, 0);
    for r in arr(&g["records"]) {
        let name = string(&r["name"]);
        if r.get("error").is_some() {
            rejected += 1;
            continue;
        }
        let transcript = string(&r["transcript"]);
        let frames = int(&r["frames"]) as usize;
        // Transcript words and units.
        let units = timestamp_units(&parse_sot_words(transcript));
        let expected_words = arr(&r["words"]);
        assert_eq!(units.len(), expected_words.len(), "{name}: unit count");
        for (u, e) in units.iter().zip(expected_words) {
            let e = arr(e);
            assert_eq!(u.word, string(&e[0]), "{name}");
            assert_eq!(i64::from(u.tag), int(&e[1]), "{name}");
        }
        let targets = record_targets(r);
        let log_probs = floats64(&r["log_probs"]);
        let speaker = if r["speaker_probs"].is_null() {
            None
        } else {
            Some(floats64(&r["speaker_probs"]))
        };
        let activity10 = record_activity10(r);
        let inputs = AlignmentInputs {
            log_probs: &log_probs,
            frames,
            speaker_probs: speaker.as_deref(),
            speaker_frames: int(&r["speaker_frames"]) as usize,
            speakers: int(&r["speakers"]) as usize,
            activity10: activity10.as_deref(),
            label_frames: int(&r["label_frames"]) as usize,
            label_speakers: int(&r["speakers"]) as usize,
            label_seconds: 0.01,
            duration: num(&r["duration"]),
            time_offset: 0.0,
        };
        let config = AlignmentConfig {
            max_word_frames: int(&r["max_word_frames"]) as usize,
            ..Default::default()
        };
        assert_eq!(log_probs.len(), frames * targets.columns.len(), "{name}: shape");
        let result = align_record(&targets, &inputs, &config).expect(name);
        let e = &r["expected"];
        assert_eq!(result.ctc_step, num(&e["ctc_step"]), "{name}: ctc step");
        let mapping = arr(&e["mapping"]);
        assert_eq!(result.mapping.len(), mapping.len(), "{name}");
        for (got, m) in result.mapping.iter().zip(mapping) {
            let m = ints(m);
            assert_eq!(i64::from(got.0), m[0], "{name}: mapping tag");
            assert_eq!(got.1.map_or(-1, |c| c as i64), m[1], "{name}: mapping column");
        }
        let searches = arr(&e["searches"]);
        assert_eq!(result.scores.len(), searches.len(), "{name}");
        for (k, (score, s)) in result.scores.iter().zip(searches).enumerate() {
            if s["score"].is_null() {
                assert!(score.is_infinite(), "{name}: stream {k} score");
            } else {
                assert_eq!(
                    f64::from(*score),
                    num(&s["score"]),
                    "{name}: stream {k} score"
                );
            }
            banded += usize::from(num(&s["retained"]) >= 1000.0);
        }
        let failures = arr(&e["failed"]);
        assert_eq!(result.failed_streams.len(), failures.len(), "{name}: failed");
        for (got, f) in result.failed_streams.iter().zip(failures) {
            let f = arr(f);
            assert_eq!(i64::from(got.tag), int(&f[0]), "{name}");
            assert_eq!(got.reason, string(&f[1]), "{name}");
            let names: Vec<&str> =
                got.words.iter().map(|&w| targets.words[w].word.as_str()).collect();
            let expected: Vec<&str> = arr(&f[2]).iter().map(string).collect();
            assert_eq!(names, expected, "{name}");
        }
        failed += failures.len();
        for row in arr(&e["rows"]) {
            let x = arr(row);
            let w = int(&x[0]) as usize;
            let got = result.words.iter().find(|r| r.word == w).expect("word row");
            assert_eq!(
                got.start_frame as i64,
                int(&x[1]),
                "{name}: word {w} start frame"
            );
            assert_eq!(got.end_frame as i64, int(&x[2]), "{name}: word {w} end frame");
            assert_eq!(
                got.column.map_or(-1, |c| c as i64),
                int(&x[3]),
                "{name}: column"
            );
            if x[4].is_null() {
                assert!(got.speaker_confidence < 0.0, "{name}");
            } else {
                assert!(
                    (f64::from(got.speaker_confidence) - num(&x[4])).abs() < 1e-6,
                    "{name}: confidence"
                );
            }
        }
        // Refined speaker_word_timestamps, in NeMo's group and word order, exact.
        let mut at = 0;
        for group in arr(&e["speaker_word_timestamps"]) {
            let group = arr(group);
            let tag = int(&group[0]);
            for w in arr(&group[1]) {
                let w = arr(w);
                let got = &result.words[at];
                at += 1;
                assert_eq!(i64::from(got.tag), tag, "{name}");
                assert_eq!(targets.words[got.word].word, string(&w[0]), "{name}");
                assert_eq!(got.start, num(&w[1]), "{name}: refined start {at}");
                assert_eq!(got.end, num(&w[2]), "{name}: refined end {at}");
            }
        }
        assert_eq!(at, result.words.len(), "{name}: refined word count");
        let refinement = &e["refinement"];
        assert_eq!(
            result.refinement.max_seconds,
            num(&refinement["max_seconds"]),
            "{name}"
        );
        assert_eq!(result.refinement.words as i64, int(&refinement["words"]), "{name}");
        assert_eq!(
            result.refinement.onsets_moved as i64,
            int(&refinement["onsets_moved"]),
            "{name}"
        );
        assert_eq!(
            result.refinement.unmatched_words as i64,
            int(&refinement["unmatched_words"]),
            "{name}"
        );
        let diarization = arr(&e["diarization"]);
        assert_eq!(result.diarization.len(), diarization.len(), "{name}");
        for (s, d) in result.diarization.iter().zip(diarization) {
            let d = arr(d);
            assert_eq!(s.speaker as i64, int(&d[0]), "{name}");
            assert_eq!(s.start, num(&d[1]), "{name}");
            assert_eq!(s.end, num(&d[2]), "{name}");
        }
        // The plugin's public result.
        let public = &e["public"];
        let ordered = public_words(&result.words);
        let pub_words = arr(&public["words"]);
        assert_eq!(ordered.len(), pub_words.len(), "{name}");
        for (o, p) in ordered.iter().zip(pub_words) {
            assert_eq!(targets.words[o.word].word, string(&p["word"]), "{name}");
            assert_eq!(o.start, num(&p["start"]), "{name}: public start");
            assert_eq!(o.end, num(&p["end"]), "{name}: public end");
            assert_eq!(python_tag(o.tag), string(&p["speaker"]), "{name}");
        }
        for (s, p) in result.diarization.iter().zip(arr(&public["diarization"])) {
            assert_eq!(round_decimals(s.start, 3), num(&p["start"]), "{name}");
            assert_eq!(round_decimals(s.end, 3), num(&p["end"]), "{name}");
        }
        for (tag, column) in &result.mapping {
            let m = &public["speaker_tag_to_diarization_speaker"][python_tag(*tag)];
            assert_eq!(
                column.map(|c| c as i64),
                if m.is_null() { None } else { Some(int(m)) },
                "{name}: public mapping"
            );
        }
        words += ordered.len();
        records += 1;
    }
    eprintln!(
        "aligner vs NeMo: {records} records ({words} words, {failed} failed streams, \
         {banded} banded searches over 1000 frames) exact, {rejected} rejected"
    );
    assert!(records >= 30 && banded >= 1);
}

/// The golden log-probabilities served as the head's emissions.
struct FixedEmissions {
    columns: Vec<u32>,
    log_probs: Vec<f32>,
}

impl Emissions for FixedEmissions {
    fn emissions(&self, columns: &[u32]) -> Result<Vec<f32>> {
        ensure!(columns == self.columns.as_slice(), "unexpected columns");
        Ok(self.log_probs.clone())
    }
}

#[test]
fn untagged_retry_uses_the_full_ctc_timeline() {
    // Each slot has two frames, but repeated labels require at least three.
    // The full timeline has both peaks, separated by two blanks.
    let head = FixedEmissions {
        columns: vec![2, 1],
        log_probs: vec![-9., 0., 0., -9., 0., -9., -9., 0.],
    };
    let targets = AlignmentTargets {
        words: parse_sot_words("a a"),
        streams: vec![SpeakerStream {
            tag: 0,
            words: vec![0, 1],
            labels: vec![0, 1, 0, 1, 0],
            state_to_word: vec![-1, 0, -1, 1, -1],
        }],
        columns: head.columns.clone(),
    };
    let activity = [1., 0., 1., 0., 0., 1., 0., 1.];
    let ev = TimestampEvidence {
        head: Some(&head),
        encoder_frames: 4,
        upsampling: 1,
        blank: 2,
        activity: Some(&activity),
        activity_frames: 4,
        activity10: Some(&activity),
        activity10_frames: 4,
        speakers: 2,
        duration_seconds: 0.32,
    };
    // Even with a legal path length, reject an oversized compact matrix
    // before consulting the head (which only accepts two columns).
    let wide = AlignmentTargets {
        columns: vec![0; MAX_EMISSION_BYTES / size_of::<f32>() / MAX_CTC_FRAMES + 1],
        ..targets.clone()
    };
    let long = TimestampEvidence { encoder_frames: MAX_CTC_FRAMES, ..ev };
    let err = align_request(&wide, &head, "m", &long, true, &|| false).unwrap_err();
    assert!(err.to_string().contains("emissions exceed memory limit"));

    let tagged = align_request(&targets, &head, "m", &ev, false, &|| false).unwrap();
    assert_eq!(tagged.unaligned_words, 2);
    assert!(tagged.words.is_empty());
    let d = align_request(&targets, &head, "m", &ev, true, &|| false).unwrap();
    assert_eq!(d.diarization, tagged.diarization);
    assert_eq!(d.unaligned_words, 0);
    assert_eq!(d.words.len(), 2);
    assert_eq!((d.words[0].start, d.words[1].start), (0., 0.24));
    assert!(d.words.iter().all(|w| w.speaker == -1
        && w.speaker_slot.is_none()
        && w.speaker_confidence < 0.));
    assert_eq!(d.speaker_words["unknown"], d.words);
    assert!(d.warnings[0].contains("full CTC"));
}

#[test]
fn search_checks_memory_and_cancellation() {
    assert!(trace_size(usize::MAX, 2).is_err());
    assert!(trace_size(100_000, 6000).is_err());
    let calls = std::cell::Cell::new(0);
    let cancel = || {
        calls.set(calls.get() + 1);
        calls.get() >= 2
    };
    let positions: Vec<_> = (0..256).collect();
    let err = search_cancellable(
        &[0.; 512],
        2,
        &[0, 1, 0],
        &positions,
        None,
        &[0; 256],
        &cancel,
    )
    .unwrap_err();
    assert!(err.to_string().contains("cancelled"));
    assert_eq!(calls.get(), 2);
}

/// The records' targets from the head's tokenizer, their rejections, and the
/// request assembly over the golden emissions against NeMo's public result.
#[test]
#[ignore = "requires LILY_NEMOTRON_ENCODER_GGUF"]
fn golden_records_end_to_end() {
    let tokenizer = head_tokenizer();
    let g = golden("timestamp_aligner_golden.json");
    let blank = int(&g["blank"]) as u32;
    let mut served = 0;
    for r in arr(&g["records"]) {
        let name = string(&r["name"]);
        let transcript = string(&r["transcript"]);
        let frames = int(&r["frames"]) as usize;
        if let Some(error) = r.get("error") {
            let e = alignment_targets(&tokenizer, transcript, blank, frames)
                .expect_err(name);
            assert_eq!(e.to_string(), string(error), "{name}");
            continue;
        }
        let got = alignment_targets(&tokenizer, transcript, blank, frames).expect(name);
        let expected = record_targets(r);
        assert_eq!(got.columns, expected.columns, "{name}: columns");
        assert_eq!(got.streams, expected.streams, "{name}: streams");
        // The served path: speaker probabilities on the encoder grid.
        let upsampling = int(&r["upsampling"]) as usize;
        let speaker_frames = int(&r["speaker_frames"]) as usize;
        if r["speaker_probs"].is_null() || speaker_frames * upsampling != frames {
            continue;
        }
        let head = FixedEmissions {
            columns: got.columns.clone(),
            log_probs: floats64(&r["log_probs"]),
        };
        let speaker = floats64(&r["speaker_probs"]);
        let activity10 = record_activity10(r);
        let evidence = TimestampEvidence {
            head: Some(&head),
            encoder_frames: speaker_frames,
            upsampling,
            blank,
            activity: Some(&speaker),
            activity_frames: speaker_frames,
            activity10: activity10.as_deref(),
            activity10_frames: int(&r["label_frames"]) as usize,
            speakers: int(&r["speakers"]) as usize,
            duration_seconds: num(&r["duration"]),
        };
        if int(&r["max_word_frames"]) as usize != 12 * upsampling {
            continue;
        }
        let d = word_timestamps(&tokenizer, "model", &evidence, transcript, &[]);
        assert_eq!(d.status, AlignmentStatus::Aligned, "{name}: {}", d.error);
        let public = &r["expected"]["public"];
        let pub_words = arr(&public["words"]);
        assert_eq!(d.words.len(), pub_words.len(), "{name}");
        for (w, p) in d.words.iter().zip(pub_words) {
            assert_eq!(w.word, string(&p["word"]), "{name}");
            assert_eq!(w.start, num(&p["start"]), "{name}");
            assert_eq!(w.end, num(&p["end"]), "{name}");
        }
        let failures = arr(&r["expected"]["failed"]);
        assert_eq!(d.warnings.len(), failures.len(), "{name}");
        served += 1;
    }
    assert!(served > 0);
}

/// Failure semantics of `word_timestamps`: never an error, exact reasons.
#[test]
#[ignore = "requires LILY_NEMOTRON_ENCODER_GGUF"]
fn word_timestamps_failure_reasons() {
    let tokenizer = head_tokenizer();
    struct Flat(usize);
    impl Emissions for Flat {
        fn emissions(&self, columns: &[u32]) -> Result<Vec<f32>> {
            Ok(vec![-1.0; self.0 * columns.len()])
        }
    }
    let frames = 40;
    let head = Flat(2 * frames);
    let p80 = vec![0.9f32; frames * 8];
    let p10: Vec<f32> =
        (0..frames * 64).map(|i| if i % 8 == 0 { 0.9 } else { 0.1 }).collect();
    let mut ev = TimestampEvidence {
        head: Some(&head),
        encoder_frames: frames,
        upsampling: 2,
        blank: 23862,
        activity: Some(&p80),
        activity_frames: frames,
        activity10: Some(&p10),
        activity10_frames: frames * 8 - 3,
        speakers: 8,
        duration_seconds: (frames * 8 - 3) as f64 * 0.01,
    };
    let d = word_timestamps(&tokenizer, "m", &ev, "  \t ", &[]);
    assert_eq!(d.failure_reason, Some("empty_transcript"));
    assert!(d.diarization.is_empty());
    let d = word_timestamps(&tokenizer, "m", &ev, " </s> ", &["</s>".to_string()]);
    assert_eq!(d.failure_reason, Some("empty_transcript"));
    let mut missing = ev;
    missing.head = None;
    let d = word_timestamps(&tokenizer, "m", &missing, "hello", &[]);
    assert_eq!(d.failure_reason, Some("ctc_evidence_unavailable"));
    assert_eq!(d.unaligned_words, 1);
    assert_eq!(missing_units("<spk:1> hello world </s>", &["</s>".into()]), 2);
    // No character can fit below blank 0. Only the static failure category
    // is safe to log; the detailed tokenizer error quotes the input unit.
    let invalid = TimestampEvidence { blank: 0, ..ev };
    let rejected = word_timestamps(&tokenizer, "m", &invalid, "私密", &[]);
    assert!(rejected.error.contains('私'));
    assert_eq!(rejected.failure_reason, Some("ctc_alignment_failed"));
    assert_eq!(rejected.unaligned_words, 2);
    assert!(rejected.warnings.is_empty());
    let long = "word ".repeat(200);
    let d = word_timestamps(&tokenizer, "m", &ev, &long, &[]);
    assert_eq!(d.unaligned_words, 200);
    assert_eq!(d.failure_reason, Some("ctc_alignment_failed"));
    assert!(
        d.model.is_none()
            && d.frame_stride_seconds.is_none()
            && !d.diarization.is_empty()
    );
    let d = word_timestamps(&tokenizer, "m", &ev, "<spk:0>", &[]);
    assert_eq!(d.status, AlignmentStatus::Aligned);
    assert!(
        d.words.is_empty() && d.speaker_words.is_empty() && !d.diarization.is_empty()
    );
    // More tags than Sortformer columns: the unmapped streams are dropped.
    let many: String = (0..10).map(|k| format!("<spk:{k}> word{k} ")).collect();
    let d = word_timestamps(&tokenizer, "m", &ev, &many, &[]);
    assert_eq!(d.status, AlignmentStatus::Aligned, "{}", d.error);
    assert!(d.words.len() < 10 && !d.warnings.is_empty() && d.unaligned_words > 0);
    let cancelled =
        word_timestamps_cancellable(&tokenizer, "m", &ev, "hello", &[], &|| true);
    assert_eq!(cancelled.failure_reason, Some("cancelled"));
    assert!(cancelled.words.is_empty());
    // An overflowing timeline must fail before asking Flat for any data.
    let huge = TimestampEvidence { encoder_frames: usize::MAX, ..ev };
    let d = word_timestamps(&tokenizer, "m", &huge, "hello", &[]);
    assert_eq!(d.status, AlignmentStatus::Unavailable);
    assert!(d.error.contains("frame limit"));
    assert_eq!(d.unaligned_words, 1);
    let silent = TimestampEvidence { activity: Some(&[0.; 320]), ..ev };
    let tagged = word_timestamps(&tokenizer, "m", &silent, "<SPK:0> hello", &[]);
    assert_eq!(tagged.unaligned_words, 1);
    assert!(tagged.words.is_empty());
    ev.duration_seconds = f64::NAN;
    let d = word_timestamps(&tokenizer, "m", &ev, "hello", &[]);
    assert_eq!(d.failure_reason, Some("ctc_alignment_failed"));
    let d = word_timestamps(
        &tokenizer,
        "m",
        &TimestampEvidence { duration_seconds: 3.17, ..ev },
        "hello",
        &[],
    );
    assert_eq!(d.status, AlignmentStatus::Aligned);
    assert_eq!(d.model.as_deref(), Some("m"));
    assert_eq!(d.frame_stride_seconds, Some(3.17 / 80.0));
    assert_eq!(d.speaker_words.keys().collect::<Vec<_>>(), ["spk:0"]);
}

#[test]
fn round_decimals_ties_to_even_on_exact_values() {
    // Dyadic ties: printf (and Python round) go to the even digit.
    assert_eq!(round_decimals(0.0625, 3), 0.062);
    assert_eq!(round_decimals(0.1875, 3), 0.188);
    assert_eq!(round_decimals(2.5, 0), 2.0);
    assert_eq!(round_decimals(-0.0625, 3), -0.062);
    // 1.0005 is below the tie in binary.
    assert_eq!(round_decimals(1.0005, 3), 1.0);
}

#[test]
fn model_name_fallback() {
    assert_eq!(default_model_name(23863), "Nemotron3-CTC-Timestamp-Adapter_23k");
}
