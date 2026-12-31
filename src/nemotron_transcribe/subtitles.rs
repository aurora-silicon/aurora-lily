//! Subtitles and transcript text from aligned words, ported from
//! NeMo-Speech.cpp (`src/common/subtitles.cpp`, the SALM branch of
//! `to_asr_result` in `src/speechlm/salm_recognizer.cpp` and
//! `sanitize_punctuation_spacing` in `src/asr/postproc/pipeline.cpp`). Two
//! subtitle algorithms live side by side, as in the reference, because two
//! routes return them:
//!
//! - **A** (`make_cues` / `render_cues`): `/v1/audio/transcriptions` with
//!   `response_format` srt or vtt. Integer milliseconds, BBC/Netflix limits
//!   (37-character lines, 74 per cue, 7 s, 834 ms minimum, 800 ms pause
//!   boundary, 180 words per minute), `Speaker N: ` labels, cues that never
//!   overlap.
//! - **B** (`word_cues` / `render_word_cues`): the chat route's
//!   `subtitle_cues`. Seconds, two lines of at most 42 extended grapheme
//!   clusters (UAX #29 with the reference's Unicode 15.1 tables, without the
//!   GB9c Indic conjunct rule), 7 s, sentence breaks once a cue lasts 0.833 s;
//!   cues of overlapping speakers may overlap.
//!
//! Character counts, comparisons and tie-breaks follow the C++ byte for byte,
//! so a cue boundary or line split never differs from the reference's.

use anyhow::{Result, bail, ensure};

use super::align::SpeechLmWord;

#[path = "subtitles_graphemes.rs"]
mod graphemes;

// ---- A: /v1/audio/transcriptions srt / vtt ----

/// BBC broadcast subtitles target two 37-character lines and 180 words per
/// minute; Netflix permits cue durations from 5/6 second through 7 seconds.
const TARGET_LINE_CHARACTERS: usize = 37;
const MAXIMUM_CUE_CHARACTERS: usize = 2 * TARGET_LINE_CHARACTERS;
const MAXIMUM_CUE_DURATION_MS: i32 = 7000;
const MINIMUM_CUE_DURATION_MS: i32 = 834;
const PAUSE_BOUNDARY_MS: i32 = 800;
const WORDS_PER_MINUTE: i32 = 180;

/// A timed word of algorithm A.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Word {
    pub text: String,
    pub start_ms: i32,
    pub end_ms: i32,
    pub confidence: f32,
    /// 1-based speaker; 0 (or negative) when untagged.
    pub speaker: i32,
    /// Running text when it differs from `text` (a Chinese, Japanese or Thai
    /// character keeps the punctuation around it).
    pub display: String,
    /// Follows the previous word without a space.
    pub joins_previous: bool,
}

impl Word {
    pub fn new(text: &str, start_ms: i32, end_ms: i32, speaker: i32) -> Self {
        Self { text: text.to_string(), start_ms, end_ms, speaker, ..Default::default() }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cue {
    pub start_ms: i32,
    pub end_ms: i32,
    pub text: String,
    /// Speaker of every word in the cue; 0 when untagged.
    pub speaker: i32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeakerTurn {
    pub speaker: i32,
    pub start_ms: i32,
    pub end_ms: i32,
    pub text: String,
}

fn starts_with_any(value: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| value.starts_with(p))
}

fn ends_with_any(value: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|s| value.ends_with(s))
}

/// Punctuation that joins the preceding token.
pub fn attaches_to_previous(text: &str) -> bool {
    starts_with_any(
        text,
        &[
            ".", ",", "!", "?", ";", ":", "%", ")", "]", "}", "\u{201d}", "\u{2019}",
            "。", "，", "！", "？", "；", "：", "）", "】", "》",
        ],
    )
}

fn is_title_abbreviation(word: &str) -> bool {
    const TITLES: [&str; 15] = [
        "capt.", "cmdr.", "col.", "dr.", "gen.", "gov.", "lt.", "mr.", "mrs.", "ms.",
        "prof.", "rep.", "rev.", "sen.", "sgt.",
    ];
    // std::tolower in the C locale: ASCII only.
    let lower = word.to_ascii_lowercase();
    TITLES.contains(&lower.as_str())
}

fn sentence_end(word: &str) -> bool {
    !is_title_abbreviation(word)
        && ends_with_any(word, &[".", "!", "?", "\u{2026}", "。", "！", "？"])
}

fn clause_end(word: &str) -> bool {
    ends_with_any(word, &[",", ";", ":", "\u{2014}", "\u{2013}", "，", "；", "："])
}

/// Code points (the C++ counts the bytes that are not continuation bytes).
fn character_count(text: &str) -> usize {
    text.chars().count()
}

fn shown(word: &Word) -> &str {
    if word.display.is_empty() { &word.text } else { &word.display }
}

fn join_words(words: &[Word], begin: usize, end: usize) -> String {
    let mut out = String::new();
    for word in &words[begin..end] {
        if !out.is_empty() && !word.joins_previous && !attaches_to_previous(shown(word))
        {
            out.push(' ');
        }
        out.push_str(shown(word));
    }
    out
}

/// One line, or the best two-line split: least overflow beyond 37 characters,
/// then a split after punctuation, then balance. `prefix` counts towards the
/// first line (the speaker label).
fn format_lines(words: &[Word], begin: usize, end: usize, prefix: usize) -> String {
    let text = join_words(words, begin, end);
    if end - begin <= 1 || prefix + character_count(&text) <= TARGET_LINE_CHARACTERS {
        return text;
    }
    let mut best_break = begin + 1;
    let mut best_punctuation = false;
    let mut best_overflow = usize::MAX;
    let mut best_imbalance = usize::MAX;
    for split in begin + 1..end {
        let left_length = prefix + character_count(&join_words(words, begin, split));
        let right_length = character_count(&join_words(words, split, end));
        let overflow = left_length.saturating_sub(TARGET_LINE_CHARACTERS)
            + right_length.saturating_sub(TARGET_LINE_CHARACTERS);
        let previous = shown(&words[split - 1]);
        let punctuation = sentence_end(previous) || clause_end(previous);
        let imbalance = left_length.abs_diff(right_length);
        if overflow < best_overflow
            || (overflow == best_overflow && punctuation && !best_punctuation)
            || (overflow == best_overflow
                && punctuation == best_punctuation
                && imbalance < best_imbalance)
        {
            best_break = split;
            best_punctuation = punctuation;
            best_overflow = overflow;
            best_imbalance = imbalance;
        }
    }
    format!(
        "{}\n{}",
        join_words(words, begin, best_break),
        join_words(words, best_break, end)
    )
}

fn has_minimum_display_time(
    words: &[Word],
    begin: usize,
    end: usize,
    audio_ms: i32,
) -> bool {
    let cue_start = words[begin].start_ms.max(0);
    let available_end = if end < words.len() {
        words[end].start_ms
    } else {
        words[end - 1].end_ms.max(audio_ms)
    };
    available_end - cue_start >= MINIMUM_CUE_DURATION_MS
}

/// Each word's speaker: untagged is 0, and punctuation shown with the
/// previous word keeps its speaker.
fn word_speakers(words: &[Word]) -> Vec<i32> {
    let mut speakers: Vec<i32> = Vec::with_capacity(words.len());
    for word in words {
        let speaker = match speakers.last() {
            Some(&last) if word.joins_previous || attaches_to_previous(shown(word)) => {
                last
            }
            _ => word.speaker.max(0),
        };
        speakers.push(speaker);
    }
    speakers
}

/// `"Speaker N"` for a 1-based speaker tag; empty for an untagged word.
pub fn speaker_label(speaker: i32) -> String {
    if speaker > 0 { format!("Speaker {speaker}") } else { String::new() }
}

/// What a speaker's cue shows before its text in SRT: `"Speaker N: "`.
fn cue_label(speaker: i32) -> String {
    if speaker > 0 { format!("{}: ", speaker_label(speaker)) } else { String::new() }
}

fn timecode(milliseconds: i32, vtt: bool) -> String {
    let ms = milliseconds.max(0);
    format!(
        "{:02}:{:02}:{:02}{}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        if vtt { '.' } else { ',' },
        ms % 1000
    )
}

/// Consecutive words of one speaker; untagged words form turns of speaker 0.
pub fn make_speaker_turns(words: &[Word]) -> Vec<SpeakerTurn> {
    let speakers = word_speakers(words);
    let mut turns: Vec<SpeakerTurn> = Vec::new();
    for (word, &speaker) in words.iter().zip(&speakers) {
        if turns.last().is_none_or(|t| t.speaker != speaker) {
            turns.push(SpeakerTurn {
                speaker,
                start_ms: word.start_ms,
                end_ms: word.end_ms,
                text: String::new(),
            });
        }
        let turn = turns.last_mut().expect("a turn");
        if !turn.text.is_empty()
            && !word.joins_previous
            && !attaches_to_previous(shown(word))
        {
            turn.text.push(' ');
        }
        turn.text.push_str(shown(word));
        turn.end_ms = turn.end_ms.max(word.end_ms);
    }
    turns
}

/// Cues of algorithm A. A cue never spans a speaker change and its speaker's
/// label counts towards the first line; words that start together share a
/// cue; a cue whose words start no later than the previous cue's waits until
/// that cue has been shown for the minimum duration. Without words, one cue
/// `[0, max(1, audio_ms)]` holds `fallback_text` (none when it is empty).
pub fn make_cues(words: &[Word], fallback_text: &str, audio_ms: i32) -> Vec<Cue> {
    if words.is_empty() {
        if fallback_text.is_empty() {
            return Vec::new();
        }
        return vec![Cue {
            start_ms: 0,
            end_ms: audio_ms.max(1),
            text: fallback_text.to_string(),
            speaker: 0,
        }];
    }
    struct Group {
        begin: usize,
        end: usize,
        cue: Cue,
    }
    let speakers = word_speakers(words);
    let timeline_end = words.iter().fold(audio_ms, |acc, w| acc.max(w.end_ms));
    let mut groups: Vec<Group> = Vec::new();
    let mut begin = 0;
    while begin < words.len() {
        let speaker = speakers[begin];
        let label = character_count(&cue_label(speaker));
        // A cue closed for length keeps some display time, and the words after
        // it get some before the audio ends; words that start together stay
        // together.
        let can_split_before = |word: usize| {
            words[word].start_ms > words[begin].start_ms
                && words[word].start_ms < timeline_end
        };
        let mut end = begin + 1;
        let mut last_clause = begin;
        let mut has_clause = false;
        while end <= words.len() {
            let current = end - 1;
            if end > begin + 1 {
                if speakers[current] != speaker {
                    end -= 1;
                    break;
                }
                let pause = words[current].start_ms - words[current - 1].end_ms
                    > PAUSE_BOUNDARY_MS;
                let too_long = words[current].end_ms - words[begin].start_ms
                    > MAXIMUM_CUE_DURATION_MS;
                let too_many_characters = label
                    + character_count(&join_words(words, begin, end))
                    > MAXIMUM_CUE_CHARACTERS;
                if pause {
                    end -= 1;
                    break;
                }
                if too_long || too_many_characters {
                    if has_clause && can_split_before(last_clause) {
                        end = last_clause;
                        break;
                    }
                    if can_split_before(current) {
                        end = current;
                        break;
                    }
                }
            }
            if clause_end(shown(&words[current])) {
                last_clause = end;
                has_clause = true;
            }
            if sentence_end(shown(&words[current]))
                && has_minimum_display_time(words, begin, end, audio_ms)
            {
                break;
            }
            end += 1;
        }
        let end = end.max(begin + 1).min(words.len());
        groups.push(Group {
            begin,
            end,
            cue: Cue {
                start_ms: words[begin].start_ms.max(0),
                end_ms: words[end - 1]
                    .end_ms
                    .min(words[begin].start_ms + MAXIMUM_CUE_DURATION_MS),
                text: format_lines(words, begin, end, label),
                speaker,
            },
        });
        begin = end;
    }
    // A cue whose words start no later than the previous cue's, or that
    // follows a delayed cue too closely, waits until the previous cue has been
    // shown for the minimum duration.
    let mut starts = vec![0i32; groups.len()];
    for i in 0..groups.len() {
        starts[i] = groups[i].cue.start_ms;
        if i == 0 {
            continue;
        }
        let previous_delayed = starts[i - 1] > groups[i - 1].cue.start_ms;
        if starts[i] <= starts[i - 1]
            || (previous_delayed && starts[i] < starts[i - 1] + MINIMUM_CUE_DURATION_MS)
        {
            starts[i] = starts[i - 1] + MINIMUM_CUE_DURATION_MS;
        }
    }
    let n = groups.len();
    let mut cues = Vec::with_capacity(n);
    for (i, group) in groups.into_iter().enumerate() {
        let mut cue = group.cue;
        let delayed = starts[i] > cue.start_ms;
        cue.start_ms = starts[i];
        let mut available_end =
            if i + 1 < n { starts[i + 1] } else { cue.end_ms.max(audio_ms) };
        // The last cue may run past the audio rather than flash when its words
        // start at its end.
        if i + 1 == n && (delayed || available_end <= cue.start_ms) {
            available_end = available_end.max(cue.start_ms + MINIMUM_CUE_DURATION_MS);
        }
        let words_in_cue = (group.end - group.begin) as i32;
        let readable_ms = MINIMUM_CUE_DURATION_MS
            .max((words_in_cue * 60_000 + WORDS_PER_MINUTE - 1) / WORDS_PER_MINUTE);
        let desired_end = cue.start_ms + readable_ms.min(MAXIMUM_CUE_DURATION_MS);
        cue.end_ms = cue
            .end_ms
            .max(desired_end)
            .min(available_end.min(cue.start_ms + MAXIMUM_CUE_DURATION_MS));
        if cue.end_ms <= cue.start_ms {
            cue.end_ms = cue.start_ms + 1;
        }
        cues.push(cue);
    }
    cues
}

/// SRT (`vtt` false) or WebVTT text of `make_cues` cues: a speaker's cue
/// starts with `Speaker N: ` in SRT and a `<v Speaker N>` voice span in VTT.
pub fn render_cues(cues: &[Cue], vtt: bool) -> String {
    let mut output = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    for (i, cue) in cues.iter().enumerate() {
        if !vtt {
            output.push_str(&format!("{}\n", i + 1));
        }
        output.push_str(&format!(
            "{} --> {}\n",
            timecode(cue.start_ms, vtt),
            timecode((cue.start_ms + 1).max(cue.end_ms), vtt)
        ));
        if cue.speaker > 0 {
            if vtt {
                output.push_str(&format!("<v {}>", speaker_label(cue.speaker)));
            } else {
                output.push_str(&cue_label(cue.speaker));
            }
        }
        output.push_str(&cue.text);
        output.push_str("\n\n");
    }
    output
}

/// Plain text of speaker turns: one paragraph per turn, `Speaker N: ` before
/// its text (nothing before an untagged turn), a blank line between turns.
pub fn render_speaker_turns(turns: &[SpeakerTurn]) -> String {
    let mut output = String::new();
    for turn in turns {
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str(&cue_label(turn.speaker));
        output.push_str(&turn.text);
        output.push('\n');
    }
    output
}

// ---- B: the chat route's subtitle cues ----

const MAX_CUE_SECONDS: f64 = 7.0;
const MAX_LINE_GRAPHEMES: usize = 42;
const MIN_SENTENCE_BREAK_SECONDS: f64 = 0.833;

/// A timed word of algorithm B: the text as shown (the running text), times
/// in seconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub joins_previous: bool,
}

impl TimedWord {
    pub fn new(text: &str, start: f64, end: f64) -> Self {
        Self { text: text.to_string(), start, end, joins_previous: false }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WordCue {
    /// Inclusive positions in the word list.
    pub first_word: usize,
    pub last_word: usize,
    /// Seconds: the first word's start, its words' latest end.
    pub start: f64,
    pub end: f64,
    /// One line, or two joined by `'\n'`.
    pub text: String,
}

/// Grapheme_Cluster_Break classes of the table.
const CR: u8 = 1;
const LF: u8 = 2;
const CONTROL: u8 = 3;
const EXTEND: u8 = 4;
const ZWJ: u8 = 5;
const REGIONAL_INDICATOR: u8 = 6;
const PREPEND: u8 = 7;
const SPACING_MARK: u8 = 8;
const L: u8 = 9;
const V: u8 = 10;
const T: u8 = 11;
const LV: u8 = 12;
const LVT: u8 = 13;

/// Break class of a code point, | 0x80 for Extended_Pictographic.
fn break_value(cp: u32) -> u8 {
    let table = graphemes::BREAK_RANGES;
    let lo = table.partition_point(|&(_, last, _)| last < cp);
    match table.get(lo) {
        Some(&(first, _, value)) if first <= cp => value,
        _ => 0,
    }
}

/// Extended grapheme clusters (UAX #29 rules GB1-GB13 over the reference's
/// ICU 74 tables; the Unicode 15.1 Indic conjunct rule GB9c is not applied).
// One branch per UAX #29 rule, in the reference's order, even where two give
// the same answer.
#[allow(clippy::if_same_then_else)]
pub fn grapheme_count(text: &str) -> usize {
    let mut clusters = 0;
    let mut previous = 0u8;
    let mut previous_is_zwj_after_pictographic = false; // GB11: ExtPict Extend* ZWJ
    let mut in_pictographic_run = false; // ExtPict Extend* seen so far
    let mut regional_run = 0usize; // RIs ending at the previous code point
    for (k, c) in text.chars().enumerate() {
        let value = break_value(c as u32);
        let cls = value & 0x7f;
        let pictographic = value & 0x80 != 0;
        let mut boundary = true;
        if k > 0 {
            let prev = previous & 0x7f;
            boundary = if prev == CR && cls == LF {
                false // GB3
            } else if prev == CONTROL || prev == CR || prev == LF {
                true // GB4
            } else if cls == CONTROL || cls == CR || cls == LF {
                true // GB5
            } else if prev == L && matches!(cls, L | V | LV | LVT) {
                false // GB6
            } else if (prev == LV || prev == V) && (cls == V || cls == T) {
                false // GB7
            } else if (prev == LVT || prev == T) && cls == T {
                false // GB8
            } else if cls == EXTEND || cls == ZWJ {
                false // GB9
            } else if cls == SPACING_MARK {
                false // GB9a
            } else if prev == PREPEND {
                false // GB9b
            } else if previous_is_zwj_after_pictographic && pictographic {
                false // GB11
            } else {
                // GB12/GB13
                !(prev == REGIONAL_INDICATOR
                    && cls == REGIONAL_INDICATOR
                    && regional_run % 2 == 1)
            };
        }
        if boundary {
            clusters += 1;
        }
        previous_is_zwj_after_pictographic = cls == ZWJ && in_pictographic_run;
        if pictographic {
            in_pictographic_run = true;
        } else if cls != EXTEND {
            in_pictographic_run = false;
        }
        regional_run = if cls == REGIONAL_INDICATOR { regional_run + 1 } else { 0 };
        previous = value;
    }
    clusters
}

/// Unicode White_Space (Rust's `char::is_whitespace`, which the reference
/// mirrors).
fn blank(text: &str) -> bool {
    text.chars().all(char::is_whitespace)
}

/// The last character after trailing whitespace is one of `. ! ? …`.
fn cue_sentence_end(text: &str) -> bool {
    text.trim_end_matches(char::is_whitespace)
        .chars()
        .next_back()
        .is_some_and(|c| matches!(c, '.' | '!' | '?' | '\u{2026}'))
}

fn join_texts(words: &[TimedWord], begin: usize, end: usize) -> String {
    let mut out = String::new();
    for (k, word) in words[begin..end].iter().enumerate() {
        if k > 0 && !word.joins_previous {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

/// One line when it fits, else the best two-line split (a sentence end at the
/// split first, then balance, then the byte-wise greater first line, then
/// second line); `None` when nothing fits.
fn cue_layout(
    words: &[TimedWord],
    begin: usize,
    end_inclusive: usize,
) -> Option<String> {
    let end = end_inclusive + 1;
    let single = join_texts(words, begin, end);
    if grapheme_count(&single) <= MAX_LINE_GRAPHEMES {
        return Some(single);
    }
    let mut best: Option<(bool, usize, String, String)> = None;
    for split in begin + 1..end {
        let first = join_texts(words, begin, split);
        let second = join_texts(words, split, end);
        let (first_length, second_length) =
            (grapheme_count(&first), grapheme_count(&second));
        if first_length > MAX_LINE_GRAPHEMES || second_length > MAX_LINE_GRAPHEMES {
            continue;
        }
        let candidate = (
            cue_sentence_end(&words[split - 1].text),
            usize::MAX - first_length.abs_diff(second_length),
            first,
            second,
        );
        if best.as_ref().is_none_or(|b| candidate > *b) {
            best = Some(candidate);
        }
    }
    best.map(|(_, _, first, second)| format!("{first}\n{second}"))
}

/// Cues of algorithm B over words in the order of their starts (NeMo's
/// aligner order: a word can have no duration, speakers overlap). Each word
/// needs non-blank text and finite times with end >= start >= 0.
pub fn word_cues(words: &[TimedWord]) -> Result<Vec<WordCue>> {
    for (index, word) in words.iter().enumerate() {
        ensure!(!blank(&word.text), "word {index} has empty display text");
        ensure!(
            word.start.is_finite()
                && word.end.is_finite()
                && word.start >= 0.0
                && word.end >= word.start,
            "word {index} has invalid timestamps"
        );
        ensure!(
            index == 0 || word.start >= words[index - 1].start,
            "word {index} starts before the preceding word"
        );
    }
    // Another speaker's word can end after the last word of a cue.
    let latest_end = |begin: usize, end_inclusive: usize| {
        words[begin + 1..=end_inclusive]
            .iter()
            .fold(words[begin].end, |acc, w| acc.max(w.end))
    };
    let mut cues = Vec::new();
    let mut first = 0;
    while first < words.len() {
        let mut last_valid: Option<usize> = None;
        let mut last_sentence: Option<usize> = None;
        let mut end = words[first].end;
        for candidate in first..words.len() {
            end = end.max(words[candidate].end);
            let duration = end - words[first].start;
            if duration > MAX_CUE_SECONDS {
                break;
            }
            if cue_layout(words, first, candidate).is_none() {
                break;
            }
            last_valid = Some(candidate);
            if duration >= MIN_SENTENCE_BREAK_SECONDS
                && cue_sentence_end(&words[candidate].text)
            {
                last_sentence = Some(candidate);
            }
        }
        let (last_word, text) = match last_sentence.or(last_valid) {
            Some(last) => (
                last,
                cue_layout(words, first, last).expect("a layout that fitted before"),
            ),
            // A single word that cannot meet the layout or duration bounds is
            // its own cue.
            None => (first, words[first].text.clone()),
        };
        cues.push(WordCue {
            first_word: first,
            last_word,
            start: words[first].start,
            end: latest_end(first, last_word),
            text,
        });
        first = last_word + 1;
    }
    Ok(cues)
}

fn subtitle_milliseconds(seconds: f64) -> Result<u64> {
    ensure!(
        seconds.is_finite() && seconds >= 0.0,
        "subtitle cue times must be finite and non-negative"
    );
    let milliseconds = (seconds * 1000.0).round();
    ensure!(
        milliseconds <= u64::MAX as f64,
        "subtitle cue time is outside the supported range"
    );
    Ok(milliseconds as u64)
}

fn format_milliseconds(ms: u64, separator: char) -> String {
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1000) % 60,
        ms % 1000
    )
}

/// `format` "srt" or "vtt". A cue that rounds to no duration ends 1 ms after
/// its start. Errors for an unknown format, an empty cue, or (vtt) cue text
/// with `-->` or an empty line.
pub fn render_word_cues(cues: &[WordCue], format: &str) -> Result<String> {
    let vtt = format == "vtt";
    if !vtt && format != "srt" {
        bail!("subtitle format must be srt or vtt");
    }
    let separator = if vtt { '.' } else { ',' };
    let mut body = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    for (index, cue) in cues.iter().enumerate() {
        let text = &cue.text;
        ensure!(!blank(text), "subtitle cue {index} has empty text");
        if vtt {
            let empty_line =
                text.starts_with('\n') || text.ends_with('\n') || text.contains("\n\n");
            ensure!(
                !text.contains("-->") && !empty_line,
                "WebVTT cue text contains an invalid separator"
            );
        } else {
            body.push_str(&format!("{}\n", index + 1));
        }
        let start = subtitle_milliseconds(cue.start)?;
        let end = (start + 1).max(subtitle_milliseconds(cue.end)?);
        body.push_str(&format_milliseconds(start, separator));
        body.push_str(" --> ");
        body.push_str(&format_milliseconds(end, separator));
        body.push('\n');
        body.push_str(text);
        body.push_str("\n\n");
    }
    Ok(body)
}

/// Algorithm B's words from aligned words: the running text (`display` when
/// set), start order as the aligner gives them.
pub fn timed_words(words: &[SpeechLmWord]) -> Vec<TimedWord> {
    words
        .iter()
        .map(|w| TimedWord {
            text: if w.display.is_empty() { w.word.clone() } else { w.display.clone() },
            start: w.start,
            end: w.end,
            joins_previous: w.joins_previous,
        })
        .collect()
}

// ---- transcript text of the transcription routes ----

/// The postprocessor's punctuation spacing, always on for SALM (automatic
/// punctuation is forced): no space before `. , ? ! ; : % ) ] } -`, none
/// after `( [ { -`. Bytes, as the reference: only ASCII is touched.
pub fn sanitize_punctuation_spacing(text: &str) -> String {
    const ATTACH_LEFT: &[u8] = b".,?!;:%)]}-";
    const ATTACH_RIGHT: &[u8] = b"([{-";
    let input = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let c = input[i];
        if ATTACH_LEFT.contains(&c) {
            while out.last() == Some(&b' ') {
                out.pop();
            }
        }
        out.push(c);
        if ATTACH_RIGHT.contains(&c) {
            while i + 1 < input.len() && input[i + 1] == b' ' {
                i += 1;
            }
        }
        i += 1;
    }
    // Only ASCII bytes and spaces were removed: still UTF-8.
    String::from_utf8(out)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// A word of the transcription routes (the reference's `asr::Word`), times in
/// integer milliseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct AsrWord {
    pub word: String,
    pub display: String,
    pub joins_previous: bool,
    pub start_ms: i64,
    pub end_ms: i64,
    /// 1-based speaker with diarization, 0 otherwise.
    pub speaker_tag: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AsrText {
    pub transcript: String,
    /// Ordered by (start, end).
    pub words: Vec<AsrWord>,
}

/// The aligned branch of `to_asr_result`: the transcript keeps the decoder's
/// order (`word_index`), each contiguous speaker run (with `diarize`; the
/// whole transcript otherwise) joined with spaces (none before a word that
/// `joins_previous`, `display` when set) and post-processed on its own, the
/// runs joined with a space; the words go back to time order on an integer
/// millisecond grid. `postprocess` is the postprocessor (for SALM by default
/// `sanitize_punctuation_spacing`: no ITN grammar, no profanity list, so the
/// words are never masked).
///
/// The caller keeps the decoded text instead (with speaker tags stripped when
/// diarizing) when no word timings were requested, when `words` is empty, or
/// when the alignment left words unaligned (`unaligned_words > 0`); the words
/// stay the aligned ones in that last case.
pub fn aligned_transcript(
    words: &[SpeechLmWord],
    diarize: bool,
    postprocess: &dyn Fn(&str) -> String,
) -> AsrText {
    let mut ordered: Vec<&SpeechLmWord> = words.iter().collect();
    ordered.sort_by_key(|w| w.word_index); // stable
    let mut transcript = String::new();
    let mut out_words = Vec::with_capacity(words.len());
    let mut begin = 0;
    while begin < ordered.len() {
        let speaker = ordered[begin].speaker;
        let mut end = begin + 1;
        while end < ordered.len() && (!diarize || ordered[end].speaker == speaker) {
            end += 1;
        }
        let mut text = String::new();
        for w in &ordered[begin..end] {
            if !text.is_empty() && !w.joins_previous {
                text.push(' ');
            }
            text.push_str(if w.display.is_empty() { &w.word } else { &w.display });
            out_words.push(AsrWord {
                word: w.word.clone(),
                display: w.display.clone(),
                joins_previous: w.joins_previous,
                start_ms: (w.start * 1000.0).round() as i64,
                end_ms: (w.end * 1000.0).round() as i64,
                speaker_tag: if diarize && speaker >= 0 { speaker + 1 } else { 0 },
            });
        }
        let text = postprocess(&text);
        if !transcript.is_empty() && !text.is_empty() {
            transcript.push(' ');
        }
        transcript.push_str(&text);
        begin = end;
    }
    out_words.sort_by(|a, b| a.start_ms.cmp(&b.start_ms).then(a.end_ms.cmp(&b.end_ms)));
    AsrText { transcript, words: out_words }
}

/// Algorithm A's words from the transcription words.
pub fn subtitle_words(words: &[AsrWord]) -> Vec<Word> {
    words
        .iter()
        .map(|w| Word {
            text: w.word.clone(),
            start_ms: w.start_ms as i32,
            end_ms: w.end_ms as i32,
            confidence: 0.0,
            speaker: w.speaker_tag,
            display: w.display.clone(),
            joins_previous: w.joins_previous,
        })
        .collect()
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/subtitles.rs"]
mod tests;
