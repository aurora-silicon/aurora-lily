//! Subtitle builders against the reference's
//! `tests/cpp/common/test_subtitles.cpp` (NeMo-Speech.cpp, Apache-2.0), case
//! for case, plus the transcript helpers of the transcription routes.

use super::*;

fn characters(text: &str) -> usize {
    text.chars().count()
}

fn lines(text: &str) -> Vec<&str> {
    match text.split_once('\n') {
        Some((a, b)) => vec![a, b],
        None => vec![text],
    }
}

fn w(text: &str, start: i32, end: i32) -> Word {
    Word::new(text, start, end, 0)
}

fn spoken(text: &str, start: i32, end: i32, speaker: i32) -> Word {
    Word::new(text, start, end, speaker)
}

#[test]
fn clause_wrapping_and_readable_duration() {
    let words = [
        w("When", 0, 300),
        w("we", 300, 500),
        w("arrived,", 500, 900),
        w("the", 900, 1100),
        w("station", 1100, 1500),
        w("was", 1500, 1700),
        w("already", 1700, 2100),
        w("closed.", 2100, 2500),
    ];
    let cues = make_cues(&words, "", 4000);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "When we arrived,\nthe station was already closed.");
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (0, 2667), "180 WPM display time");
}

#[test]
fn sentence_and_pause_boundaries() {
    let words = [
        w("First", 0, 300),
        w("sentence.", 300, 600),
        w("After", 1600, 1900),
        w("a", 1900, 2000),
        w("pause", 2000, 2300),
    ];
    let cues = make_cues(&words, "", 3000);
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].text, "First sentence.");
    assert!(cues[0].end_ms <= cues[1].start_ms);
}

#[test]
fn adjacent_short_sentences_share_a_cue() {
    let cues = make_cues(&[w("Yes.", 0, 250), w("No.", 250, 1000)], "", 1000);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "Yes. No.");
    assert!(cues[0].end_ms - cues[0].start_ms >= 834);
}

#[test]
fn short_sentence_with_time_stays_separate() {
    let cues = make_cues(&[w("Yes.", 0, 250), w("No.", 900, 1200)], "", 1800);
    assert_eq!(cues.len(), 2);
    assert_eq!((cues[0].text.as_str(), cues[0].end_ms), ("Yes.", 834));
    assert_eq!((cues[1].start_ms, cues[1].end_ms), (900, 1734));
}

#[test]
fn title_abbreviation_does_not_split_sentence() {
    let cues = make_cues(
        &[w("Dr.", 0, 220), w("Smith", 220, 600), w("arrived.", 600, 1054)],
        "",
        1054,
    );
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "Dr. Smith arrived.");
}

#[test]
fn character_units_keep_running_text() {
    let mut words = vec![
        w("我", 0, 200),
        w("爱", 200, 400),
        w("北", 400, 600),
        w("京", 600, 900),
        w("你", 2500, 2700),
        w("好", 2700, 3000),
    ];
    words[3].display = "京。".into();
    words[5].display = "好！".into();
    for i in [1, 2, 3, 5] {
        words[i].joins_previous = true;
    }
    let cues = make_cues(&words, "", 4000);
    assert_eq!(cues.len(), 2);
    assert_eq!(
        (cues[0].text.as_str(), cues[1].text.as_str()),
        ("我爱北京。", "你好！")
    );
    words[4].speaker = 1;
    words[5].speaker = 1;
    let turns = make_speaker_turns(&words);
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].text, "我爱北京。");
}

#[test]
fn suffix_abbreviation_can_end_sentence() {
    let cues = make_cues(
        &[
            w("John", 0, 220),
            w("Jr.", 220, 450),
            w("He", 900, 1050),
            w("left.", 1050, 1400),
        ],
        "",
        1800,
    );
    assert_eq!(cues.len(), 2);
    assert_eq!(
        (cues[0].text.as_str(), cues[1].text.as_str()),
        ("John Jr.", "He left.")
    );
}

#[test]
fn two_lines_and_utf8_character_count() {
    let words = [
        w("Друзья,", 0, 300),
        w("сегодня", 300, 600),
        w("мы", 600, 800),
        w("обсуждаем", 800, 1200),
        w("современное", 1200, 1600),
        w("образование", 1600, 2000),
        w("и", 2000, 2100),
        w("его", 2100, 2300),
        w("будущее.", 2300, 2700),
    ];
    let cues = make_cues(&words, "", 3500);
    assert_eq!(cues.len(), 1);
    let wrapped = lines(&cues[0].text);
    assert_eq!(wrapped.len(), 2);
    assert!(characters(wrapped[0]) <= 42 && characters(wrapped[1]) <= 42);
}

#[test]
fn duration_and_length_split_are_ordered() {
    let words: Vec<Word> = (0..30)
        .map(|i| Word::new(&format!("word{i}"), i * 400, i * 400 + 300, 0))
        .collect();
    let cues = make_cues(&words, "", 12500);
    assert!(cues.len() >= 2);
    let mut previous_end = 0;
    for cue in &cues {
        assert!(cue.start_ms >= previous_end);
        assert!(cue.end_ms > cue.start_ms);
        assert!(cue.end_ms - cue.start_ms <= 7000);
        assert!(lines(&cue.text).len() <= 2);
        previous_end = cue.end_ms;
    }
}

#[test]
fn fallback_text() {
    let cues = make_cues(&[], "Fallback transcript.", 1200);
    assert_eq!(
        cues,
        [Cue {
            start_ms: 0,
            end_ms: 1200,
            text: "Fallback transcript.".into(),
            speaker: 0
        }]
    );
    assert!(make_cues(&[], "", 1200).is_empty());
    assert_eq!(make_cues(&[], "x", 0)[0].end_ms, 1);
}

#[test]
fn speaker_turns() {
    let words = [
        spoken("Hello", 0, 200, 1),
        spoken("there", 200, 400, 1),
        spoken(".", 400, 450, 2),
        spoken("How", 700, 900, 2),
        spoken("are", 900, 1050, 2),
        spoken("you?", 1050, 1300, 2),
    ];
    let turns = make_speaker_turns(&words);
    assert_eq!(turns.len(), 2);
    assert_eq!(
        turns[0],
        SpeakerTurn {
            speaker: 1,
            start_ms: 0,
            end_ms: 450,
            text: "Hello there.".into()
        }
    );
    assert_eq!(
        turns[1],
        SpeakerTurn {
            speaker: 2,
            start_ms: 700,
            end_ms: 1300,
            text: "How are you?".into()
        }
    );
}

fn assert_ordered(cues: &[Cue], minimum_ms: i32) {
    for (i, cue) in cues.iter().enumerate() {
        assert!(cue.end_ms - cue.start_ms >= minimum_ms, "{cues:?}");
        assert!(i + 1 == cues.len() || cue.end_ms <= cues[i + 1].start_ms, "{cues:?}");
    }
}

#[test]
fn untagged_subtitles_are_unchanged() {
    let mut words = Vec::new();
    let mut start = 0;
    for text in [
        "When",
        "we",
        "arrived,",
        "the",
        "station",
        "was",
        "already",
        "closed,",
        "so",
        "we",
        "walked",
        "back",
        "along",
        "the",
        "river",
        "to",
        "the",
        "old",
        "town.",
        "Nobody",
        "answered.",
    ] {
        words.push(spoken(text, start, start + 240, 0));
        start += 320;
    }
    words.push(spoken("Later", start + 1500, start + 1800, 0));
    assert_eq!(
        render_cues(&make_cues(&words, "", 10000), false),
        "1\n00:00:00,000 --> 00:00:02,560\nWhen we arrived,\nthe station was already closed,\n\n\
         2\n00:00:02,560 --> 00:00:06,080\nso we walked back along\nthe river to the old town.\n\n\
         3\n00:00:06,080 --> 00:00:06,914\nNobody answered.\n\n\
         4\n00:00:08,220 --> 00:00:09,054\nLater\n\n"
    );
}

#[test]
fn cue_never_spans_a_speaker_change() {
    let mut words = Vec::new();
    let mut start = 57040;
    for text in [
        "speech",
        "recognition",
        "is",
        "most",
        "important",
        "as",
        "far",
        "as",
        "your",
        "concerned",
        "this",
        "could",
    ] {
        let speaker = if words.len() < 10 { 1 } else { 2 };
        words.push(spoken(text, start, start + 250, speaker));
        start += 300;
    }
    let cues = make_cues(&words, "", 61000);
    assert_eq!(cues.len(), 2);
    assert_eq!((cues[0].speaker, cues[1].speaker), (1, 2));
    assert_eq!((cues[1].text.as_str(), cues[1].start_ms), ("this could", 60040));
    assert_ordered(&cues, 1);
    let wrapped = lines(&cues[0].text);
    assert_eq!(wrapped.len(), 2);
    assert!(characters(&format!("Speaker 1: {}", wrapped[0])) <= 37);
    assert_eq!(
        format!("{} {}", wrapped[0], wrapped[1]),
        "speech recognition is most important as far as your concerned"
    );
}

#[test]
fn speaker_labels_in_subtitles_and_text() {
    let words = [
        spoken("Hello", 0, 400, 1),
        spoken("there.", 400, 900, 1),
        spoken("Hi.", 1000, 1400, 2),
        spoken("um", 3000, 3200, 0),
    ];
    let cues = make_cues(&words, "", 4000);
    assert_eq!(
        render_cues(&cues, false),
        "1\n00:00:00,000 --> 00:00:00,900\nSpeaker 1: Hello there.\n\n\
         2\n00:00:01,000 --> 00:00:01,834\nSpeaker 2: Hi.\n\n\
         3\n00:00:03,000 --> 00:00:03,834\num\n\n"
    );
    assert_eq!(
        render_cues(&cues, true),
        "WEBVTT\n\n00:00:00.000 --> 00:00:00.900\n<v Speaker 1>Hello there.\n\n\
         00:00:01.000 --> 00:00:01.834\n<v Speaker 2>Hi.\n\n\
         00:00:03.000 --> 00:00:03.834\num\n\n"
    );
    assert_eq!(
        render_speaker_turns(&make_speaker_turns(&words)),
        "Speaker 1: Hello there.\n\nSpeaker 2: Hi.\n\num\n"
    );
}

#[test]
fn untagged_words_between_speakers() {
    let words = [
        spoken("so", 0, 200, 0),
        spoken("we", 200, 400, -1),
        spoken("start", 400, 700, 1),
        spoken(".", 700, 720, 0),
        spoken("okay", 800, 1000, 0),
    ];
    let turns = make_speaker_turns(&words);
    assert_eq!(turns.len(), 3);
    assert_eq!((turns[0].speaker, turns[0].text.as_str()), (0, "so we"));
    assert_eq!((turns[1].speaker, turns[1].text.as_str()), (1, "start."));
    assert_eq!(turns[2].speaker, 0);
    let cues = make_cues(&words, "", 2000);
    assert_eq!(cues.len(), 3);
    assert_eq!((cues[0].speaker, cues[0].text.as_str()), (0, "so we"));
    assert_eq!((cues[1].speaker, cues[1].text.as_str()), (1, "start."));
    assert_eq!(cues[2].text, "okay");
    assert_ordered(&cues, 1);
    assert_eq!(render_speaker_turns(&turns), "so we\n\nSpeaker 1: start.\n\nokay\n");
}

#[test]
fn identical_word_times() {
    let mut words: Vec<Word> =
        (0..12).map(|i| spoken(&format!("abcdefghi{}", i % 10), 560, 640, 0)).collect();
    let cues = make_cues(&words, "", 640);
    assert_eq!(cues.len(), 1);
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (560, 640));
    assert_eq!(lines(&cues[0].text).len(), 2);

    words.push(spoken("later", 2000, 2300, 0));
    let cues = make_cues(&words, "", 3000);
    assert_eq!(cues.len(), 2);
    assert_eq!((cues[0].end_ms, cues[1].start_ms), (2000, 2000));

    // Zero-length words at the end of the audio stay with the cue before them.
    let mut tail: Vec<Word> = (0..5)
        .map(|i| spoken(&format!("wordnumbr{i}"), i * 600, i * 600 + 300, 1))
        .collect();
    tail.extend((0..6).map(|i| spoken(&format!("clampedwr{i}"), 3000, 3000, 1)));
    let cues = make_cues(&tail, "", 3000);
    assert_eq!(cues.len(), 1);
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (0, 3000));

    // Across a speaker change a cue that only its start time places waits for
    // the minimum display time of the one before.
    let cues = make_cues(
        &[
            spoken("Yes.", 560, 640, 1),
            spoken("No.", 560, 640, 2),
            spoken("Maybe.", 600, 640, 1),
        ],
        "",
        640,
    );
    assert_eq!(cues.len(), 3);
    assert_eq!(
        (cues[0].start_ms, cues[1].start_ms, cues[2].start_ms),
        (560, 1394, 2228)
    );
    assert_ordered(&cues, 834);
    let cues = make_cues(
        &[spoken("Thanks", 0, 500, 1), spoken("bye", 1000, 1000, 2)],
        "",
        1000,
    );
    assert_eq!(cues.len(), 2);
    assert_eq!((cues[1].start_ms, cues[1].end_ms), (1000, 1834));
    assert_ordered(&cues, 834);
}

// ---- B ----

fn tw(text: &str, start: f64, end: f64) -> TimedWord {
    TimedWord::new(text, start, end)
}

#[test]
fn word_cues_short_phrase_and_renders() {
    let cues = word_cues(&[tw("Hello", 0.42, 0.81), tw("world.", 0.88, 1.31)]).unwrap();
    assert_eq!(cues.len(), 1);
    assert_eq!((cues[0].first_word, cues[0].last_word), (0, 1));
    assert_eq!((cues[0].start, cues[0].end), (0.42, 1.31));
    assert_eq!(cues[0].text, "Hello world.");
    assert_eq!(
        render_word_cues(&cues, "srt").unwrap(),
        "1\n00:00:00,420 --> 00:00:01,310\nHello world.\n\n"
    );
    assert_eq!(
        render_word_cues(&cues, "vtt").unwrap(),
        "WEBVTT\n\n00:00:00.420 --> 00:00:01.310\nHello world.\n\n"
    );
    assert_eq!(render_word_cues(&[], "srt").unwrap(), "");
    assert_eq!(render_word_cues(&[], "vtt").unwrap(), "WEBVTT\n\n");
}

#[test]
fn word_cues_two_lines_by_graphemes() {
    let words = [
        tw("cafe\u{301}", 0.0, 0.3),
        tw("characters", 0.31, 0.7),
        tw("remain", 0.71, 1.1),
        tw("whole", 1.11, 1.4),
        tw("while", 1.41, 1.7),
        tw("caption", 1.71, 2.0),
        tw("lines", 2.01, 2.3),
        tw("stay", 2.31, 2.6),
        tw("readable.", 2.61, 3.0),
    ];
    let cues = word_cues(&words).unwrap();
    assert_eq!(cues.len(), 1);
    let (a, b) = cues[0].text.split_once('\n').expect("two lines");
    assert!(grapheme_count(a) <= 42 && grapheme_count(b) <= 42);
    // 63 graphemes: splits after "whole" (28 | 34) and "while" (34 | 28) tie on
    // balance; the byte-wise greater first line wins.
    assert_eq!(
        cues[0].text,
        "cafe\u{301} characters remain whole while\ncaption lines stay readable."
    );
}

#[test]
fn word_cues_sentence_break_and_duration() {
    let words = [
        tw("Hi.", 0.0, 0.3),
        tw("How", 0.4, 0.6),
        tw("are", 0.6, 0.8),
        tw("you?", 0.8, 1.0),
        tw("Fine", 1.2, 1.5),
        tw("thanks.", 1.5, 1.9),
        tw("Long", 8.0, 8.5),
        tw("pause", 9.0, 15.0),
        tw("after", 15.6, 16.0),
    ];
    let cues = word_cues(&words).unwrap();
    assert_eq!(cues.len(), 3);
    assert_eq!((cues[0].first_word, cues[0].last_word), (0, 5));
    assert_eq!(cues[0].text, "Hi. How are you? Fine thanks.");
    assert_eq!((cues[1].first_word, cues[1].last_word, cues[1].end), (6, 7, 15.0));
    assert_eq!(cues[2].first_word, 8);
}

#[test]
fn word_cues_oversized_word() {
    let long_word = "a".repeat(60);
    let cues = word_cues(&[
        tw("hello", 0.0, 0.4),
        tw(&long_word, 0.5, 9.0),
        tw("world", 9.1, 9.5),
    ])
    .unwrap();
    assert_eq!(cues.len(), 3);
    assert_eq!((cues[1].first_word, cues[1].last_word), (1, 1));
    assert_eq!(cues[1].text, long_word);
    assert_eq!(cues[2].text, "world");
}

#[test]
fn word_cues_render_rounding_and_hours() {
    let cues = word_cues(&[
        tw("One.", 0.9995, 1.25),
        tw("Two?", 59.9995, 60.25),
        tw("Three!", 299.9995, 300.25),
    ])
    .unwrap();
    assert_eq!(
        render_word_cues(&cues, "srt").unwrap(),
        "1\n00:00:01,000 --> 00:00:01,250\nOne.\n\n2\n00:01:00,000 --> 00:01:00,250\nTwo?\n\n\
         3\n00:05:00,000 --> 00:05:00,250\nThree!\n\n"
    );
    let hour = word_cues(&[tw("Later.", 3600.42, 3601.31)]).unwrap();
    assert!(
        render_word_cues(&hour, "srt")
            .unwrap()
            .contains("01:00:00,420 --> 01:00:01,310")
    );
    assert!(
        render_word_cues(&hour, "vtt")
            .unwrap()
            .contains("01:00:00.420 --> 01:00:01.310")
    );
}

#[test]
fn word_cues_overlap_and_joined_text() {
    let cues = word_cues(&[
        tw("Hello", 0.40, 0.90),
        tw("Yes.", 0.60, 1.00),
        tw("there.", 0.95, 0.95),
        tw("Fine.", 1.10, 1.50),
    ])
    .unwrap();
    assert_eq!(cues.len(), 1);
    assert_eq!((cues[0].last_word, cues[0].end), (3, 1.5));
    assert_eq!(cues[0].text, "Hello Yes. there. Fine.");
    let nested = word_cues(&[tw("Hello", 0.4, 9.0), tw("Yes.", 1.0, 1.0005)]).unwrap();
    assert_eq!(
        render_word_cues(&nested, "srt").unwrap(),
        "1\n00:00:00,400 --> 00:00:09,000\nHello\n\n2\n00:00:01,000 --> 00:00:01,001\nYes.\n\n"
    );
    let mut joined_word = tw("好。", 0.2, 0.4);
    joined_word.joins_previous = true;
    let joined =
        word_cues(&[tw("你", 0.0, 0.2), joined_word, tw("OK.", 0.5, 0.9)]).unwrap();
    assert_eq!(joined.len(), 1);
    assert_eq!(joined[0].text, "你好。 OK.");
}

#[test]
fn word_cues_rejections() {
    let message = |r: Result<Vec<WordCue>>| r.expect_err("error").to_string();
    assert_eq!(
        message(word_cues(&[tw("a", 0.0, 0.5), tw(" \t", 0.5, 1.0)])),
        "word 1 has empty display text"
    );
    assert_eq!(
        message(word_cues(&[tw("a", 0.5, 0.4)])),
        "word 0 has invalid timestamps"
    );
    assert_eq!(
        message(word_cues(&[tw("a", 0.5, 0.6), tw("b", 0.4, 1.0)])),
        "word 1 starts before the preceding word"
    );
    assert_eq!(
        message(word_cues(&[tw("a", f64::NAN, 0.6)])),
        "word 0 has invalid timestamps"
    );
    let unsafe_cue = word_cues(&[tw("unsafe --> cue", 0.0, 0.5)]).unwrap();
    assert_eq!(
        render_word_cues(&unsafe_cue, "vtt").unwrap_err().to_string(),
        "WebVTT cue text contains an invalid separator"
    );
    assert!(render_word_cues(&unsafe_cue, "srt").unwrap().contains("unsafe --> cue"));
    assert!(
        render_word_cues(&unsafe_cue, "txt")
            .unwrap_err()
            .to_string()
            .contains("srt or vtt")
    );
}

#[test]
fn grapheme_counts_match_icu() {
    // Expected counts from ICU 74's character break iterator (the reference's
    // test cases).
    let cases: [(&str, usize); 20] = [
        ("plain ascii words", 17),
        ("cafe\u{301} characters", 15),
        ("a\r\nb\rc\nd", 7),
        ("tab\there\u{1}ctl", 12),
        ("\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467} family", 8),
        ("\u{1f1fa}\u{1f1f8}\u{1f1ec}\u{1f1e7} flags", 8),
        ("\u{1f1fa}\u{1f1f8}\u{1f1ec} odd", 6),
        ("\u{1f44d}\u{1f3fd} thumbs", 8),
        ("1\u{fe0f}\u{20e3} keycap", 8),
        ("\u{1100}\u{1161}\u{11a8} jamo \u{ac00}\u{11a8} lvt", 12),
        ("\u{915}\u{93f} spacing", 9),
        ("\u{600}\u{661} prepend", 9),
        ("a\u{200d}b zwj", 6),
        ("\u{2764}\u{fe0f} heart", 7),
        ("\u{e01}\u{e33} thai", 6),
        ("e\u{301}\u{302}\u{303} stacked", 9),
        ("\u{e9}t\u{e9} precomposed", 15),
        (" \u{301} lone mark after space", 23),
        ("\u{1f600}\u{200d}\u{200d}\u{1f600} double zwj", 13),
        ("\u{1f3f3}\u{fe0f}\u{200d}\u{1f308} rainbow flag", 14),
    ];
    for (text, expected) in cases {
        assert_eq!(grapheme_count(text), expected, "{text:?}");
    }
    // GB9c is not applied: a Devanagari conjunct stays two clusters.
    assert_eq!(grapheme_count("\u{915}\u{94d}\u{937}"), 2);
}

// ---- transcript helpers ----

#[test]
fn punctuation_spacing() {
    assert_eq!(sanitize_punctuation_spacing("Hello , world !"), "Hello, world!");
    assert_eq!(sanitize_punctuation_spacing("( a ) [ b ] 50 %"), "(a) [b] 50%");
    assert_eq!(sanitize_punctuation_spacing("well - known"), "well-known");
    assert_eq!(sanitize_punctuation_spacing("你好 。 x"), "你好 。 x");
    assert_eq!(sanitize_punctuation_spacing("  .a"), ".a");
    assert_eq!(sanitize_punctuation_spacing(""), "");
}

fn aligned(
    word: &str,
    index: usize,
    start: f64,
    end: f64,
    speaker: i32,
) -> SpeechLmWord {
    SpeechLmWord {
        word: word.into(),
        display: String::new(),
        joins_previous: false,
        word_index: index,
        start,
        end,
        speaker,
        speaker_slot: None,
        speaker_confidence: -1.0,
    }
}

#[test]
fn aligned_transcript_runs_and_order() {
    // Two overlapping speakers: words come in time order, the text in the
    // decoder's order, one run per contiguous speaker.
    let words = [
        aligned("Hi", 0, 0.0, 0.3, 0),
        aligned("yes", 3, 0.2, 0.4, 1),
        aligned("there", 1, 0.3, 0.5, 0),
        aligned(",", 2, 0.5, 0.5, 0),
        aligned("ok", 4, 0.6, 0.8, 0),
    ];
    let out = aligned_transcript(&words, true, &sanitize_punctuation_spacing);
    assert_eq!(out.transcript, "Hi there, yes ok");
    let tags: Vec<(String, i64, i32)> =
        out.words.iter().map(|w| (w.word.clone(), w.start_ms, w.speaker_tag)).collect();
    assert_eq!(
        tags,
        [
            ("Hi".to_string(), 0, 1),
            ("yes".to_string(), 200, 2),
            ("there".to_string(), 300, 1),
            (",".to_string(), 500, 1),
            ("ok".to_string(), 600, 1)
        ]
    );
    // Without diarization: one run, no speaker tags.
    let out = aligned_transcript(&words, false, &|t| t.to_string());
    assert_eq!(out.transcript, "Hi there , yes ok");
    assert!(out.words.iter().all(|w| w.speaker_tag == 0));
    // Character units join without spaces and show their display text.
    let mut cjk = [aligned("你", 0, 0.0, 0.2, 0), aligned("好", 1, 0.2, 0.4, 0)];
    cjk[1].display = "好。".into();
    cjk[1].joins_previous = true;
    let out = aligned_transcript(&cjk, false, &sanitize_punctuation_spacing);
    assert_eq!(out.transcript, "你好。");
    // llround: half away from zero (62.5 ms is exact in binary).
    let out =
        aligned_transcript(&[aligned("a", 0, 0.0625, 1.2346, 0)], false, &|t| t.into());
    assert_eq!((out.words[0].start_ms, out.words[0].end_ms), (63, 1235));
}

#[test]
fn timed_and_subtitle_words() {
    let mut a = aligned("京", 0, 0.5, 0.9, 2);
    a.display = "京。".into();
    a.joins_previous = true;
    let t = timed_words(std::slice::from_ref(&a));
    assert_eq!(t[0].text, "京。");
    assert!(t[0].joins_previous);
    let asr = aligned_transcript(&[a], true, &|s| s.into());
    let s = subtitle_words(&asr.words);
    assert_eq!((s[0].start_ms, s[0].end_ms, s[0].speaker), (500, 900, 3));
    assert_eq!(s[0].display, "京。");
}

/// The reference CLI's own words (its JSON output) through `make_cues` give
/// its SRT output byte for byte (`tests/goldens/nemotron_transcribe/
/// e2e_reference.json`: jfk and the AMI meeting, with and without speakers).
#[test]
fn reference_cli_srt_from_its_words() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/goldens/nemotron_transcribe/e2e_reference.json"
    );
    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("golden"))
            .expect("json");
    let cases = golden["cases"].as_array().expect("cases");
    for case in cases {
        let json = &case["json"];
        let words: Vec<Word> = json["words"]
            .as_array()
            .expect("words")
            .iter()
            .map(|w| {
                let ms = |key: &str| {
                    (w[key].as_f64().expect("time") * 1000.0).round() as i32
                };
                Word::new(
                    w["word"].as_str().expect("word"),
                    ms("start"),
                    ms("end"),
                    w["speaker"].as_i64().unwrap_or(0) as i32,
                )
            })
            .collect();
        let audio_ms = (json["duration"].as_f64().expect("duration") * 1000.0) as i32;
        let srt = render_cues(
            &make_cues(&words, json["text"].as_str().expect("text"), audio_ms),
            false,
        );
        assert_eq!(srt, case["srt"].as_str().expect("srt"), "{}", case["audio"]);
    }
    assert_eq!(cases.len(), 4);
}
