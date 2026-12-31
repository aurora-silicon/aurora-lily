//! Word timestamps and speaker labels after decoding: the host side of the
//! CTC timestamp head, ported from NeMo-Speech.cpp
//! (`src/speechlm/pee/timestamp_alignment.cpp` and the request assembly of
//! `ctc_timestamp.cpp`), itself a port of NeMo's
//! `MultiSpeakerSOTWordTimestampAligner` (`ctc_timestamp_utils.py`, main
//! 6f558408db) and the vLLM plugin's public result.
//!
//! The flow for one request (`word_timestamps`):
//!
//! 1. the decoded transcript is cleaned (`clean_sot_transcript`) and split
//!    into words with their `<spk:N>` tags (`parse_sot_words`); a Chinese,
//!    Japanese or Thai transcript is split further into character units
//!    (`timestamp_units`);
//! 2. each speaker stream is tokenized with the head's SentencePiece model
//!    and blank-expanded into a CTC target over a compact set of columns
//!    (`alignment_targets`);
//! 3. the caller's `Emissions` give the head's log-probabilities of those
//!    columns (bf16-rounded, one row per 40 ms CTC frame);
//! 4. `align_record` maps each stream to a Sortformer column by token
//!    statistics and a SciPy-compatible linear assignment, runs a banded
//!    max-sum CTC search per stream over the frames where its column is
//!    active, turns the path into word rows, builds the 10 ms diarization
//!    segments and refines the word times with them;
//! 5. `public_words` rounds to milliseconds and orders by time.
//!
//! The reference reproduces NumPy, PyTorch and SciPy bit for bit (float32
//! DP, NumPy's `log`, PyTorch's float32 `linspace`, NumPy pairwise sums,
//! OpenBLAS dot order, SciPy's LSAP tie order, Python `round`), and so does
//! this port: the goldens in `tests/goldens/nemotron_transcribe` (copied from
//! the reference) compare scores, frames and times exactly. Rust never
//! contracts float expressions, which matches the reference's
//! `-ffp-contract=off`; its explicit `fma`s are `mul_add` here.
//!
//! One extension to the reference: if speaker masking leaves an untagged
//! transcript without a legal path, retry on the full CTC timeline and
//! mark the words' speaker unknown. Both passes share the same emissions.
//! Resource limits or cancellation make timings unavailable, not estimated.
//!
//! Text is `&str`: the decoder's text reaches this module as valid UTF-8, on
//! which the reference's byte-level decoding equals `chars()`.

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};

use super::spm::SentencePiece;

#[path = "align_tables.rs"]
mod tables;

// ---- text helpers ----

/// Python `str.isspace()`.
fn python_space(c: char) -> bool {
    let cp = c as u32;
    (0x09..=0x0d).contains(&cp)
        || (0x1c..=0x20).contains(&cp)
        || cp == 0x85
        || cp == 0xa0
        || cp == 0x1680
        || (0x2000..=0x200a).contains(&cp)
        || cp == 0x2028
        || cp == 0x2029
        || cp == 0x202f
        || cp == 0x205f
        || cp == 0x3000
}

/// Python `str.split()`: runs of Unicode whitespace separate words.
pub fn split_whitespace(text: &str) -> Vec<&str> {
    text.split(python_space).filter(|w| !w.is_empty()).collect()
}

/// The digit zeros of Unicode 15.0 general category Nd (Python's `\d` and
/// `int()`); each starts a run of ten digits.
const DIGIT_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6,
    0xd66, 0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0,
    0x1a80, 0x1a90, 0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0,
    0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136,
    0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950,
    0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8,
    0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0,
];

/// The decimal value of a Unicode digit.
fn digit_value(c: char) -> Option<u32> {
    let cp = c as u32;
    let k = DIGIT_ZEROS.partition_point(|&z| z <= cp);
    let zero = *DIGIT_ZEROS.get(k.checked_sub(1)?)?;
    (cp - zero < 10).then_some(cp - zero)
}

/// NeMo's `_SPEAKER_TAG_RE` (`<spk:(\d+)>`, `re.IGNORECASE`) at byte `i` of
/// `text`: Python folds `s` with U+017F and `k` with U+212A (KELVIN SIGN). The
/// end byte and the tag number, saturated at `i32::MAX`.
fn speaker_tag_at(text: &str, i: usize) -> Option<(usize, i32)> {
    if text.as_bytes().get(i) != Some(&b'<') {
        return None;
    }
    let mut chars = text[i + 1..].char_indices().peekable();
    let mut expect =
        |ok: &dyn Fn(char) -> bool| chars.next().filter(|&(_, c)| ok(c)).map(|_| ());
    expect(&|c| matches!(c, 's' | 'S' | '\u{17f}'))?;
    expect(&|c| matches!(c, 'p' | 'P'))?;
    expect(&|c| matches!(c, 'k' | 'K' | '\u{212a}'))?;
    expect(&|c| c == ':')?;
    let mut value: i64 = 0;
    let mut digits = 0;
    let mut end = text.len();
    for (offset, c) in chars {
        match digit_value(c) {
            Some(d) => {
                value = (value * 10 + i64::from(d)).min(i64::from(i32::MAX));
                digits += 1;
            }
            None => {
                end = i + 1 + offset;
                break;
            }
        }
    }
    if digits == 0 || text.as_bytes().get(end) != Some(&b'>') {
        return None;
    }
    Some((end + 1, value as i32))
}

fn speaker_tag_token(token: &str) -> bool {
    !token.is_empty()
        && speaker_tag_at(token, 0).is_some_and(|(end, _)| end == token.len())
}

/// `<(?:ev|sty):[^<>]*>` over the whole token.
fn event_or_style_token(token: &str) -> bool {
    let prefix = if token.starts_with("<ev:") {
        4
    } else if token.starts_with("<sty:") {
        5
    } else {
        return false;
    };
    token.len() > prefix
        && token.ends_with('>')
        && token[prefix..].find(['<', '>']) == Some(token.len() - prefix - 1)
}

/// NeMo's event tag: `<[^<>]+>` over the whole word.
fn event_tag(word: &str) -> bool {
    word.len() >= 3
        && word.starts_with('<')
        && word.ends_with('>')
        && word[1..].find(['<', '>']) == Some(word.len() - 2)
}

// ---- transcript ----

/// What a timestamped word is: a whitespace word, one character of a Chinese
/// or Japanese transcript, or one character of a Thai transcript with its
/// combining marks. The discriminants are the reference's (goldens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitKind {
    Word = 0,
    Character = 1,
    Cluster = 2,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptWord {
    pub word: String,
    /// `<spk:N>` number in force, -1 = none (NeMo's speaker_tag None).
    pub tag: i32,
    /// Position in the transcript's word (or unit) list.
    pub index: usize,
    pub kind: UnitKind,
    /// The unit in running text when it differs from `word` (a character
    /// keeps the punctuation around it); empty otherwise.
    pub display: String,
    /// Follows the previous unit without a space (one word's characters).
    pub joins_previous: bool,
}

impl TranscriptWord {
    fn new(word: String, tag: i32, index: usize) -> Self {
        Self {
            word,
            tag,
            index,
            kind: UnitKind::Word,
            display: String::new(),
            joins_previous: false,
        }
    }
}

/// NeMo's `clean_sot_transcript`: every special token of the decoding
/// tokenizer except speaker, event and style tags becomes a space, then the
/// words are joined by single spaces. SALM passes no special tokens.
pub fn clean_sot_transcript(transcript: &str, special_tokens: &[String]) -> String {
    let mut text = transcript.to_string();
    for token in special_tokens {
        if token.is_empty() || speaker_tag_token(token) || event_or_style_token(token) {
            continue;
        }
        text = text.replace(token.as_str(), " ");
    }
    split_whitespace(&text).join(" ")
}

/// NeMo's `parse_sot_words`: em dashes (U+2014) separate words; each `<spk:N>`
/// tag starts a speaker turn. Without a tag every word has tag 0; with tags,
/// words before the first one have none (-1). Malformed tags are words.
pub fn parse_sot_words(transcript: &str) -> Vec<TranscriptWord> {
    let text = transcript.replace('\u{2014}', " ");
    // re.split: the parts between tags, each with the tag in force after it.
    let mut parts: Vec<(&str, Option<i32>)> = Vec::new();
    let mut cursor = 0;
    let mut i = 0;
    while i < text.len() {
        if let Some((end, tag)) = speaker_tag_at(&text, i) {
            parts.push((&text[cursor..i], Some(tag)));
            cursor = end;
            i = end;
        } else {
            i += 1;
        }
    }
    parts.push((&text[cursor..], None));
    let mut tag = if parts.len() == 1 { 0 } else { -1 };
    let mut words = Vec::new();
    for (part, next) in parts {
        for w in split_whitespace(part) {
            let index = words.len();
            words.push(TranscriptWord::new(w.to_string(), tag, index));
        }
        if let Some(next) = next {
            tag = next;
        }
    }
    words
}

/// `"spk:N"`, or `"unknown"` for tag < 0.
pub fn speaker_label(tag: i32) -> String {
    if tag < 0 { "unknown".to_string() } else { format!("spk:{tag}") }
}

// ---- alignment units ----

fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    let k = table.partition_point(|&(first, _)| first <= cp);
    k > 0 && cp <= table[k - 1].1
}

/// NeMo's `_lexical_characters`: the code points of general category L*, M*
/// or N*.
pub fn lexical_characters(text: &str) -> Vec<char> {
    text.chars().filter(|&c| in_ranges(tables::LEXICAL, c)).collect()
}

fn lexical_string(text: &str) -> String {
    lexical_characters(text).into_iter().collect()
}

/// NeMo's script detection over the words that are not event tags: `"ko"`
/// with any Hangul, else `"ja"` with kana, `"zh"` with CJK ideographs, `"th"`
/// with Thai, else `""`.
pub fn timestamp_script(words: &[TranscriptWord]) -> &'static str {
    let (mut ko, mut ja, mut zh, mut th) = (false, false, false, false);
    for w in words.iter().filter(|w| !event_tag(&w.word)) {
        for c in w.word.chars() {
            ko |= in_ranges(tables::HANGUL, c);
            ja |= in_ranges(tables::KANA, c);
            zh |= in_ranges(tables::HAN, c);
            th |= in_ranges(tables::THAI, c);
        }
    }
    if ko {
        "ko"
    } else if ja {
        "ja"
    } else if zh {
        "zh"
    } else if th {
        "th"
    } else {
        ""
    }
}

/// NeMo's `_timestamp_units`: in a Chinese or Japanese transcript every
/// lexical character of every word is a unit (punctuation is not), event tags
/// stay whole; a Thai transcript has character units each with its combining
/// marks; any other transcript keeps its words. Units are renumbered and carry
/// their running text in `display`.
pub fn timestamp_units(words: &[TranscriptWord]) -> Vec<TranscriptWord> {
    let script = timestamp_script(words);
    if !matches!(script, "zh" | "ja" | "th") {
        return words.to_vec();
    }
    let kind = if script == "th" { UnitKind::Cluster } else { UnitKind::Character };
    let mut out: Vec<TranscriptWord> = Vec::new();
    // Running text of words without units, before the first unit.
    let mut pending = String::new();
    let start_unit = |out: &mut Vec<TranscriptWord>,
                      pending: &mut String,
                      mut unit: TranscriptWord| {
        if !pending.is_empty() {
            unit.display = format!("{pending} {}", unit.display);
        }
        pending.clear();
        unit.index = out.len();
        out.push(unit);
    };
    for word in words {
        if event_tag(&word.word) {
            let mut tag = word.clone();
            tag.kind = UnitKind::Word;
            tag.display = word.word.clone();
            start_unit(&mut out, &mut pending, tag);
            continue;
        }
        let first = out.len();
        let mut prefix = String::new(); // punctuation before the word's first unit
        for c in word.word.chars() {
            if kind == UnitKind::Cluster
                && out.len() > first
                && in_ranges(tables::MARK, c)
            {
                let last = out.last_mut().expect("a unit of this word");
                last.word.push(c);
                last.display.push(c);
            } else if in_ranges(tables::LEXICAL, c) {
                let unit = TranscriptWord {
                    word: c.to_string(),
                    tag: word.tag,
                    index: 0,
                    kind,
                    display: format!("{prefix}{c}"),
                    joins_previous: out.len() > first,
                };
                prefix.clear();
                start_unit(&mut out, &mut pending, unit);
            } else if out.len() > first {
                out.last_mut().expect("a unit of this word").display.push(c);
            } else {
                prefix.push(c);
            }
        }
        if out.len() == first {
            // No lexical character: the text follows the previous unit.
            match out.last_mut() {
                None => {
                    if !pending.is_empty() {
                        pending.push(' ');
                    }
                    pending.push_str(&prefix);
                }
                Some(last) => {
                    last.display.push(' ');
                    last.display.push_str(&prefix);
                }
            }
        }
    }
    for unit in &mut out {
        if unit.display == unit.word {
            unit.display.clear();
        }
    }
    out
}

/// NeMo's `_character_token_ids`: the unit's own piece, else its encoding
/// without bare U+2581 pieces; the ids must be known, below `blank` and
/// decode to the unit. `normalized` compares both sides after the tokenizer's
/// normalization (Thai SARA AM decomposes under NFKC).
pub fn character_token_ids(
    tokenizer: &SentencePiece,
    unit: &str,
    blank: u32,
    normalized: bool,
) -> Result<Vec<u32>> {
    let unk = tokenizer.unk_id();
    let own = tokenizer.piece_to_id(unit);
    let ids: Vec<u32> = if own != unk {
        vec![own]
    } else {
        tokenizer
            .encode(unit)
            .into_iter()
            .filter(|&id| tokenizer.id_to_piece(id) != Some(super::spm::SPACE_SYMBOL))
            .collect()
    };
    let mut ok =
        !ids.is_empty() && !ids.contains(&unk) && ids.iter().all(|&id| id < blank);
    let mut decoded = String::new();
    let mut expected = unit.to_string();
    if ok {
        match tokenizer.decode(&ids) {
            Ok(text) => decoded = text,
            Err(_) => ok = false,
        }
    }
    if ok && normalized {
        expected = lexical_string(&tokenizer.normalize(unit));
    }
    if !ok || lexical_string(&decoded) != expected {
        bail!("Unrepresentable character: '{unit}'");
    }
    Ok(ids)
}

// ---- CTC targets ----

/// One speaker's words and their blank-expanded CTC target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeakerStream {
    pub tag: i32,
    /// Unit indices, transcript order.
    pub words: Vec<usize>,
    /// Compact columns (blank = 0): blank, tok, blank, ..., blank.
    pub labels: Vec<usize>,
    /// Position in `words` per state, -1 for blank states.
    pub state_to_word: Vec<i32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AlignmentTargets {
    pub words: Vec<TranscriptWord>,
    /// In first-appearance order of the tags.
    pub streams: Vec<SpeakerStream>,
    /// The CTC classes the alignment reads (vocabulary ids): blank, then every
    /// stream token ascending. The streams' labels index this list.
    pub columns: Vec<u32>,
}

/// NeMo's `_tokenize_word_stream` over the units `members` of one stream.
fn tokenize_stream(
    tokenizer: &SentencePiece,
    units: &[TranscriptWord],
    members: &[usize],
    blank: u32,
) -> Result<Vec<Vec<u32>>> {
    if members.iter().any(|&w| units[w].kind != UnitKind::Word) {
        let mut ids_by_word = Vec::with_capacity(members.len());
        for &w in members {
            ids_by_word.push(if units[w].kind != UnitKind::Word {
                character_token_ids(
                    tokenizer,
                    &units[w].word,
                    blank,
                    units[w].kind == UnitKind::Cluster,
                )?
            } else {
                tokenize_stream(tokenizer, units, &[w], blank)?.remove(0)
            });
        }
        return Ok(ids_by_word);
    }
    let words: Vec<&str> = members.iter().map(|&w| units[w].word.as_str()).collect();
    let stream = tokenizer.encode(&words.join(" "));
    if stream.is_empty() || stream.iter().any(|&id| id >= blank) {
        bail!("Tokenizer produced IDs outside the non-blank CTC vocabulary.");
    }
    let mut ids_by_word = Vec::with_capacity(words.len());
    let mut flat = Vec::with_capacity(stream.len());
    for word in &words {
        let ids = tokenizer.encode(word);
        if ids.is_empty() {
            bail!("SentencePiece produced an empty word tokenization.");
        }
        flat.extend_from_slice(&ids);
        ids_by_word.push(ids);
    }
    if flat != stream {
        bail!("Per-word and full-stream SentencePiece tokenization disagree.");
    }
    Ok(ids_by_word)
}

/// One frame per token plus one per repeated adjacent token.
pub fn minimum_frames(labels: &[usize]) -> usize {
    let mut frames = 0;
    let mut s = 1;
    while s < labels.len() {
        frames += 1;
        if s >= 3 && labels[s] == labels[s - 2] {
            frames += 1;
        }
        s += 2;
    }
    frames
}

/// NeMo's `_prepare` for one transcript: units, speaker streams, each
/// tokenized on its own and blank-expanded, the minimum-frames check of every
/// stream against `ctc_frames`, and the compact columns. Errors carry NeMo's
/// messages; NeMo rejects the whole transcript then.
pub fn alignment_targets(
    tokenizer: &SentencePiece,
    transcript: &str,
    blank: u32,
    ctc_frames: usize,
) -> Result<AlignmentTargets> {
    let mut out = AlignmentTargets {
        words: timestamp_units(&parse_sot_words(transcript)),
        ..Default::default()
    };
    for (w, word) in out.words.iter().enumerate() {
        match out.streams.iter_mut().find(|s| s.tag == word.tag) {
            Some(stream) => stream.words.push(w),
            None => out.streams.push(SpeakerStream {
                tag: word.tag,
                words: vec![w],
                ..Default::default()
            }),
        }
    }
    // Every stream is tokenized before any target is built (NeMo's
    // _tokenize_words), so the first error is the first stream's.
    let mut ids = Vec::with_capacity(out.streams.len());
    for stream in &out.streams {
        ids.push(tokenize_stream(tokenizer, &out.words, &stream.words, blank)?);
    }
    let blank_label = blank as usize;
    let mut tokens: Vec<u32> = Vec::new();
    for (stream, ids) in out.streams.iter_mut().zip(&ids) {
        stream.labels = vec![blank_label];
        stream.state_to_word = vec![-1];
        for (w, word_ids) in ids.iter().enumerate() {
            for &id in word_ids {
                stream.labels.extend([id as usize, blank_label]);
                stream.state_to_word.extend([w as i32, -1]);
                tokens.push(id);
            }
        }
        if minimum_frames(&stream.labels) > ctc_frames {
            let tag = if stream.tag < 0 {
                "None".to_string()
            } else {
                stream.tag.to_string()
            };
            bail!("Speaker {tag} transcript is too long for the CTC timeline.");
        }
    }
    tokens.sort_unstable();
    tokens.dedup();
    tokens.retain(|&t| t != blank);
    out.columns = std::iter::once(blank).chain(tokens.iter().copied()).collect();
    for stream in &mut out.streams {
        for label in &mut stream.labels {
            *label = if *label == blank_label {
                0
            } else {
                1 + tokens.partition_point(|&t| (t as usize) < *label)
            };
        }
    }
    Ok(out)
}

// ---- CTC head windows ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadWindow {
    /// Frames kept from this window.
    pub start: usize,
    pub end: usize,
    /// Frames the head reads.
    pub context_start: usize,
    pub context_end: usize,
}

/// Head windows over `frames` joined encoder states: one window when
/// `frames <= core` (or `core == 0`), else cores of `core` frames with
/// `left` / `right` context frames, clipped. The default is 500 / 50 / 50.
pub fn head_windows(
    frames: usize,
    core: usize,
    left: usize,
    right: usize,
) -> Vec<HeadWindow> {
    if frames == 0 {
        return Vec::new();
    }
    if core == 0 || frames <= core {
        return vec![HeadWindow {
            start: 0,
            end: frames,
            context_start: 0,
            context_end: frames,
        }];
    }
    (0..frames)
        .step_by(core)
        .map(|start| {
            let end = (start + core).min(frames);
            HeadWindow {
                start,
                end,
                context_start: start.saturating_sub(left),
                context_end: (end + right).min(frames),
            }
        })
        .collect()
}

// ---- numerics of NeMo's libraries ----

/// `numpy.log` of a float32 (NumPy 2.x SIMD kernel: x = m * 2^k with m in
/// (sqrt(1/2), sqrt(2)], log(m) = P(m-1)/Q(m-1) in Horner form with FMA, plus
/// k * ln 2); equal to NumPy's for every float32.
// The coefficients are NumPy's, digit for digit (they round to the same
// float32 either way).
#[allow(clippy::excessive_precision)]
pub fn numpy_log(x: f32) -> f32 {
    const P: [f32; 6] = [
        0.0,
        9.999999999999998702521e-01,
        2.112677543073053063722e+00,
        1.480000633576506585156e+00,
        3.808837741388407920751e-01,
        2.589979117907922693523e-02,
    ];
    const Q: [f32; 6] = [
        1.0,
        2.612677543073109236779e+00,
        2.453006071784736363091e+00,
        9.864942958519418960339e-01,
        1.546476374983906719538e-01,
        5.875095259e-03,
    ];
    const LN2: f32 = std::f32::consts::LN_2;
    const SQRT_HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return -f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let denormal = x < f32::MIN_POSITIVE;
    let x = if denormal {
        x * f32::from_bits(0x7180_0000) // 2^100
    } else {
        x
    };
    let mut exponent = ((x.to_bits() >> 23) as i32 - 0x7e) as f32;
    if denormal {
        exponent -= 100.0;
    }
    let mut m = f32::from_bits((x.to_bits() & 0x7f_ffff) | (126 << 23)); // [0.5, 1)
    if m <= SQRT_HALF {
        m = m + m;
        exponent -= 1.0;
    }
    m -= 1.0;
    let mut num = P[5].mul_add(m, P[4]);
    let mut den = Q[5].mul_add(m, Q[4]);
    for k in (0..4).rev() {
        num = num.mul_add(m, P[k]);
        den = den.mul_add(m, Q[k]);
    }
    exponent.mul_add(LN2, num / den)
}

/// `torch.linspace(start, end, steps)[idx]` in float32 as PyTorch's CPU
/// kernel computes it: the lower half from the start, the upper half fused
/// from the end.
fn torch_linspace(start: f32, end: f32, steps: usize, idx: usize) -> f32 {
    if steps == 1 {
        return start;
    }
    let step = (end - start) / (steps - 1) as f32;
    if idx < steps / 2 {
        start + step * idx as f32
    } else {
        (-step).mul_add((steps - idx - 1) as f32, end)
    }
}

/// NumPy's pairwise summation (`add.reduce` over a contiguous axis).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |acc, &v| acc + v);
    }
    if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// A dot product as OpenBLAS's Haswell dgemm accumulates it: one FMA chain per
/// K block of 256, a remainder under 512 split in halves rounded up to 4, the
/// blocks added in order.
fn blas_dot(a: &[f64], b: &[f64]) -> f64 {
    const Q: usize = 256;
    const UNROLL: usize = 4;
    let n = a.len();
    let mut c = 0.0;
    let mut ls = 0;
    while ls < n {
        let mut block = n - ls;
        if block >= 2 * Q {
            block = Q;
        } else if block > Q {
            block = (block / 2).div_ceil(UNROLL) * UNROLL;
        }
        let mut acc = 0.0f64;
        for k in ls..ls + block {
            acc = a[k].mul_add(b[k], acc);
        }
        c = if ls > 0 { c + acc } else { acc };
        ls += block;
    }
    c
}

/// `std::min(std::max(v, lo), hi)` with the C++ NaN behaviour (NaN kept).
fn clamp_keep_nan(v: f32, lo: f32, hi: f32) -> f32 {
    let v = if v < lo { lo } else { v };
    if hi < v { hi } else { v }
}

/// NeMo's `_resample_speaker_probs` over probabilities clamped to [0, 1]
/// (rows x speakers): unchanged with `frames` rows, repeated from one row,
/// else linearly interpolated at `torch.linspace(0, rows - 1, frames)` in
/// float32.
pub fn resample_speaker_probs(
    probs: &[f32],
    rows: usize,
    speakers: usize,
    frames: usize,
) -> Result<Vec<f32>> {
    ensure!(
        rows >= 1 && probs.len() >= rows * speakers,
        "resample_speaker_probs: invalid shape"
    );
    let clamped: Vec<f32> =
        probs[..rows * speakers].iter().map(|&v| clamp_keep_nan(v, 0.0, 1.0)).collect();
    if rows == frames {
        return Ok(clamped);
    }
    let mut out = vec![0.0f32; frames * speakers];
    for t in 0..frames {
        let position = torch_linspace(0.0, (rows - 1) as f32, frames, t);
        let (lower_f, upper_f) = (position.floor(), position.ceil());
        let fraction = position - lower_f;
        let (lower, upper) = (lower_f as usize, upper_f as usize);
        for c in 0..speakers {
            out[t * speakers + c] = if rows == 1 {
                clamped[c]
            } else {
                clamped[lower * speakers + c] * (1.0 - fraction)
                    + clamped[upper * speakers + c] * fraction
            };
        }
    }
    Ok(out)
}

/// SciPy's `linear_sum_assignment` (rectangular shortest augmenting path,
/// Crouse; port of `scipy/optimize/rectangular_lsap/rectangular_lsap.cpp`,
/// BSD 3-Clause) of a rows x cols cost matrix: the assigned (row, column)
/// pairs, rows ascending. Ties resolve as in SciPy.
// Index loops kept as in SciPy's C++, which this follows line for line.
#[allow(clippy::needless_range_loop)]
pub fn linear_sum_assignment(
    cost_in: &[f64],
    rows: usize,
    cols: usize,
) -> Result<Vec<(usize, usize)>> {
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    ensure!(cost_in.len() == rows * cols, "linear_sum_assignment: cost size");
    let transpose = cols < rows;
    let (nr, nc) = if transpose { (cols, rows) } else { (rows, cols) };
    let mut cost = cost_in.to_vec();
    if transpose {
        for i in 0..rows {
            for j in 0..cols {
                cost[j * rows + i] = cost_in[i * cols + j];
            }
        }
    }
    ensure!(
        !cost.iter().any(|v| v.is_nan() || *v == f64::NEG_INFINITY),
        "matrix contains invalid numeric entries"
    );
    let inf = f64::INFINITY;
    let mut u = vec![0.0f64; nr];
    let mut v = vec![0.0f64; nc];
    let mut shortest = vec![inf; nc];
    let mut path = vec![usize::MAX; nc];
    let mut col4row = vec![usize::MAX; nr];
    let mut row4col = vec![usize::MAX; nc];
    let mut remaining = vec![0usize; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    for cur in 0..nr {
        let mut min_val = 0.0f64;
        let mut i = cur;
        let mut sink = usize::MAX;
        let mut num_remaining = nc;
        for (it, r) in remaining.iter_mut().enumerate() {
            *r = nc - it - 1;
        }
        sr.fill(false);
        sc.fill(false);
        shortest.fill(inf);
        while sink == usize::MAX {
            let mut index = usize::MAX;
            let mut lowest = inf;
            sr[i] = true;
            for it in 0..num_remaining {
                let j = remaining[it];
                let r = min_val + cost[i * nc + j] - u[i] - v[j];
                if r < shortest[j] {
                    path[j] = i;
                    shortest[j] = r;
                }
                if shortest[j] < lowest
                    || (shortest[j] == lowest && row4col[j] == usize::MAX)
                {
                    lowest = shortest[j];
                    index = it;
                }
            }
            min_val = lowest;
            if min_val == inf {
                bail!("cost matrix is infeasible");
            }
            let j = remaining[index];
            if row4col[j] == usize::MAX {
                sink = j;
            } else {
                i = row4col[j];
            }
            sc[j] = true;
            num_remaining -= 1;
            remaining[index] = remaining[num_remaining];
        }
        u[cur] += min_val;
        for r in 0..nr {
            if sr[r] && r != cur {
                u[r] += min_val - shortest[col4row[r]];
            }
        }
        for c in 0..nc {
            if sc[c] {
                v[c] -= min_val - shortest[c];
            }
        }
        let mut j = sink;
        loop {
            let r = path[j];
            row4col[j] = r;
            std::mem::swap(&mut col4row[r], &mut j);
            if r == cur {
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(nr);
    if transpose {
        // argsort of col4row: original rows ascending.
        let mut order: Vec<usize> = (0..nr).collect();
        order.sort_by_key(|&k| col4row[k]);
        for k in order {
            out.push((col4row[k], k));
        }
    } else {
        for (r, &c) in col4row.iter().enumerate() {
            out.push((r, c));
        }
    }
    Ok(out)
}

// ---- alignment ----

#[derive(Clone, Debug)]
pub struct AlignmentConfig {
    pub speaker_activity_threshold: f32,
    pub speaker_logprob_weight: f32,
    /// Seconds.
    pub maximum_token_len: f64,
    /// Refinement cap in CTC frames: 12 encoder frames times the head's
    /// upsampling factor.
    pub max_word_frames: usize,
    pub epsilon: f32,
}

impl Default for AlignmentConfig {
    fn default() -> Self {
        Self {
            speaker_activity_threshold: 0.5,
            speaker_logprob_weight: 1.0,
            maximum_token_len: 1.0,
            max_word_frames: 12,
            epsilon: 1.0e-6,
        }
    }
}

/// NeMo's `_one_pass_speaker_mapping`: greedy token onsets counted per active
/// speaker column, matched to each stream's target tokens (IDF-weighted cosine
/// of square-root counts minus a penalty on the log ratio of the totals) by
/// linear assignment. `greedy` is the per-frame argmax column, `speaker`
/// frames x speakers on the CTC grid. A column per stream, `None` = none.
pub fn speaker_mapping(
    greedy: &[usize],
    columns: usize,
    streams: &[SpeakerStream],
    speaker: &[f32],
    speakers: usize,
    threshold: f32,
) -> Result<Vec<Option<usize>>> {
    let n = streams.len();
    let mut mapping = vec![None; n];
    if n == 0 || speakers == 0 {
        return Ok(mapping);
    }
    let (c_n, s_n) = (columns, speakers);
    let mut observed = vec![0i64; s_n * c_n];
    let mut expected = vec![0i64; n * c_n];
    for (t, &g) in greedy.iter().enumerate() {
        if g == 0 || (t > 0 && g == greedy[t - 1]) {
            continue;
        }
        for c in 0..s_n {
            if speaker[t * s_n + c] >= threshold {
                observed[c * c_n + g] += 1;
            }
        }
    }
    for (s, stream) in streams.iter().enumerate() {
        for k in (1..stream.labels.len()).step_by(2) {
            expected[s * c_n + stream.labels[k]] += 1;
        }
    }
    let idf: Vec<f64> = (0..c_n)
        .map(|k| {
            let present =
                (0..s_n).filter(|&c| observed[c * c_n + k] > 0).count() as i64;
            (s_n as f64 / (1 + present) as f64).ln_1p()
        })
        .collect();
    let a: Vec<f64> =
        (0..n * c_n).map(|i| (expected[i] as f64 * idf[i % c_n]).sqrt()).collect();
    let b: Vec<f64> =
        (0..s_n * c_n).map(|i| (observed[i] as f64 * idf[i % c_n]).sqrt()).collect();
    let norm = |row: &[f64]| {
        let squares: Vec<f64> = row.iter().map(|v| v * v).collect();
        pairwise_sum(&squares).sqrt()
    };
    let norm_b: Vec<f64> = (0..s_n).map(|c| norm(&b[c * c_n..(c + 1) * c_n])).collect();
    let total_b: Vec<i64> =
        (0..s_n).map(|c| observed[c * c_n..(c + 1) * c_n].iter().sum()).collect();
    let mut cost = vec![0.0f64; n * s_n];
    for s in 0..n {
        let row_a = &a[s * c_n..(s + 1) * c_n];
        let norm_a = norm(row_a);
        let total_a: i64 = expected[s * c_n..(s + 1) * c_n].iter().sum();
        for c in 0..s_n {
            let mut similarity = blas_dot(row_a, &b[c * c_n..(c + 1) * c_n])
                / 1e-8f64.max(norm_a * norm_b[c]);
            similarity -=
                0.1 * ((total_a + 1) as f64 / (total_b[c] + 1) as f64).ln().abs();
            cost[s * s_n + c] = -similarity;
        }
    }
    for (row, column) in linear_sum_assignment(&cost, n, s_n)? {
        mapping[row] = Some(column);
    }
    Ok(mapping)
}

/// First position and count of every token trigram.
fn trigram_positions(tokens: &[usize]) -> BTreeMap<[usize; 3], (usize, usize)> {
    let mut table: BTreeMap<[usize; 3], (usize, usize)> = BTreeMap::new();
    for i in 0..tokens.len().saturating_sub(2) {
        table.entry([tokens[i], tokens[i + 1], tokens[i + 2]]).or_insert((i, 0)).1 += 1;
    }
    table
}

/// NeMo's `_ctc_anchor_band_starts`.
fn anchor_band_starts(
    greedy: &[usize],
    target: &[usize],
    states: i64,
    half: i64,
    width: i64,
) -> Vec<i64> {
    let frames = greedy.len() as i64;
    let mut observed = Vec::new();
    let mut times = Vec::new();
    for (i, &g) in greedy.iter().enumerate() {
        if g != 0 && (i == 0 || g != greedy[i - 1]) {
            observed.push(g);
            times.push(i as i64);
        }
    }
    let left = trigram_positions(&observed);
    let right = trigram_positions(target);
    let mut pairs: Vec<(i64, i64)> = Vec::new();
    for (key, &(position, count)) in &left {
        if count != 1 {
            continue;
        }
        if let Some(&(target_position, 1)) = right.get(key) {
            pairs.push((times[position + 1], 2 * (target_position as i64 + 1) + 1));
        }
    }
    pairs.sort_unstable();
    // Longest chain increasing in state (patience sort with parents).
    let mut tails: Vec<i64> = Vec::new();
    let mut tail_ids: Vec<usize> = Vec::new();
    let mut parent: Vec<Option<usize>> = Vec::new();
    for (i, &(_, s)) in pairs.iter().enumerate() {
        let j = tails.partition_point(|&t| t < s);
        parent.push(if j > 0 { Some(tail_ids[j - 1]) } else { None });
        if j == tails.len() {
            tails.push(s);
            tail_ids.push(i);
        } else {
            tails[j] = s;
            tail_ids[j] = i;
        }
    }
    let mut chosen = Vec::new();
    let mut k = tail_ids.last().copied();
    while let Some(i) = k {
        chosen.push(pairs[i]);
        k = parent[i];
    }
    chosen.reverse();
    let mut xs = vec![0.0f64];
    let mut ys = vec![0.0f64];
    for &(t, s) in &chosen {
        if 0 < t && t < frames - 1 {
            xs.push(t as f64);
            ys.push(s as f64);
        }
    }
    xs.push((frames - 1) as f64);
    ys.push((states - 1) as f64);
    // np.interp at 0..frames-1, then rint, clip and the reachability limits.
    let n = xs.len();
    let mut starts = vec![0i64; frames as usize];
    for t in 0..frames {
        let x = t as f64;
        let j = xs.partition_point(|&v| v <= x) - 1;
        let center = if j == n - 1 || xs[j] == x {
            ys[j]
        } else {
            (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]) * (x - xs[j]) + ys[j]
        };
        let start = center.round_ties_even() as i64 - half;
        starts[t as usize] = start.max(0).min(states - width);
    }
    let mut running = i64::MAX;
    for t in 0..frames {
        let s = &mut starts[t as usize];
        running = running.min(*s - 2 * t);
        *s = (running + 2 * t).max(0.max(states - width - 2 * (frames - 1 - t)));
    }
    starts
}

#[derive(Clone, Debug, PartialEq)]
pub struct BandedPath {
    /// Target state per searched frame, all -1 when no path exists;
    /// empty if a resource limit prevented searching.
    pub path: Vec<i32>,
    /// `-inf` when no path exists.
    pub score: f32,
}

// Limit the dense host arrays independently. A frame bound also covers the
// linear path, anchor and row scratch even with a tiny compact vocabulary.
const MAX_CTC_FRAMES: usize = 1 << 20;
const MAX_EMISSION_BYTES: usize = 1 << 30;
const MAX_TRACE_BYTES: usize = 512 << 20;

fn trace_size(frames: usize, row_bytes: usize) -> Result<usize> {
    frames
        .checked_mul(row_bytes)
        .filter(|&n| n <= MAX_TRACE_BYTES)
        .ok_or_else(|| anyhow::anyhow!("CTC traceback exceeds memory limit"))
}

/// NeMo's `_banded_ctc_search`: max-sum CTC over `positions` (indices of the
/// searched frames of `log_probs`, frames x columns, blank column 0) in a band
/// of states (every state under 1000 searched frames, else a half-width of
/// ceil(0.1 * states + 100)) centered through unique trigram anchors of the
/// greedy onsets and the target. `prior` (per frame) is added to non-blank
/// states; ties prefer stay, step, skip; float32 throughout.
pub fn banded_ctc_search(
    log_probs: &[f32],
    columns: usize,
    labels: &[usize],
    positions: &[usize],
    prior: Option<&[f32]>,
    greedy: &[usize],
) -> BandedPath {
    search_cancellable(log_probs, columns, labels, positions, prior, greedy, &|| false)
        .unwrap_or_else(|_| BandedPath { path: Vec::new(), score: f32::NEG_INFINITY })
}

fn search_cancellable(
    log_probs: &[f32],
    columns: usize,
    labels: &[usize],
    positions: &[usize],
    prior: Option<&[f32]>,
    greedy: &[usize],
    cancelled: &dyn Fn() -> bool,
) -> Result<BandedPath> {
    ensure!(positions.len() <= MAX_CTC_FRAMES, "CTC path exceeds frame limit");
    let frames = positions.len() as i64;
    let states = labels.len() as i64;
    let mut out =
        BandedPath { path: vec![-1; positions.len()], score: f32::NEG_INFINITY };
    let half = if frames < 1000 {
        states
    } else {
        states.min((0.10 * states as f64 + 100.0).ceil() as i64)
    };
    let width = states.min(2 * half + 1);
    if positions.len() < minimum_frames(labels) || frames == 0 || states == 0 {
        return Ok(out);
    }
    let w = width as usize;
    let row_bytes = w.div_ceil(4);
    let bytes = trace_size(positions.len(), row_bytes)?;
    let target: Vec<usize> = labels.iter().skip(1).step_by(2).copied().collect();
    let searched: Vec<usize> = positions.iter().map(|&p| greedy[p]).collect();
    let starts = anchor_band_starts(&searched, &target, states, half, width);
    let row =
        |t: usize| &log_probs[positions[t] * columns..(positions[t] + 1) * columns];
    let mut previous = vec![f32::NEG_INFINITY; w];
    let mut padded = vec![f32::NEG_INFINITY; w + 4];
    ensure!(!cancelled(), "alignment cancelled");
    let mut pointers = vec![0u8; bytes];
    for i in 0..w.min(2) {
        previous[i] = row(0)[labels[i]];
        if let Some(prior) = prior {
            previous[i] += if labels[i] != 0 { prior[positions[0]] } else { 0.0 };
        }
    }
    let can_skip: Vec<bool> = (0..states as usize)
        .map(|s| s >= 2 && labels[s] != 0 && labels[s] != labels[s - 2])
        .collect();
    let at = |padded: &[f32], k: i64| {
        if k >= 0 && (k as usize) < padded.len() {
            padded[k as usize]
        } else {
            f32::NEG_INFINITY
        }
    };
    for t in 1..frames as usize {
        if t % 64 == 0 {
            ensure!(!cancelled(), "alignment cancelled");
        }
        let start = starts[t];
        let delta = start - starts[t - 1];
        padded[2..2 + w].copy_from_slice(&previous);
        let emissions = row(t);
        let p = prior.map_or(0.0, |prior| prior[positions[t]]);
        let back = &mut pointers[t * row_bytes..(t + 1) * row_bytes];
        for i in 0..w {
            let ii = i as i64;
            let mut best = at(&padded, 2 + delta + ii);
            let mut mv = 0u8;
            let step = at(&padded, 1 + delta + ii);
            if step > best {
                best = step;
                mv = 1;
            }
            let skip = at(&padded, delta + ii);
            let state = (start + ii) as usize;
            if skip > best && can_skip[state] {
                best = skip;
                mv = 2;
            }
            let label = labels[state];
            let mut score = best + emissions[label];
            if prior.is_some() {
                score += if label != 0 { p } else { 0.0 };
            }
            previous[i] = score;
            back[i >> 2] |= mv << (2 * (i & 3));
        }
    }
    // Backtrace from the better terminal state (the last blank on a tie).
    let mut end_state: i64 = -1;
    for candidate in [states - 1, states - 2] {
        let local = candidate - starts[frames as usize - 1];
        if local < 0 || local >= width {
            continue;
        }
        if end_state < 0 || previous[local as usize] > out.score {
            end_state = candidate;
            out.score = previous[local as usize];
        }
    }
    if end_state < 0 || !out.score.is_finite() {
        out.score = f32::NEG_INFINITY;
        return Ok(out);
    }
    let mut state = end_state;
    for t in (0..frames as usize).rev() {
        if t % 4096 == 0 {
            ensure!(!cancelled(), "alignment cancelled");
        }
        out.path[t] = state as i32;
        if t > 0 {
            let i = (state - starts[t]) as usize;
            state -=
                i64::from((pointers[t * row_bytes + (i >> 2)] >> (2 * (i & 3))) & 3);
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct WordRow {
    /// Unit index.
    pub word: usize,
    pub tag: i32,
    /// Seconds.
    pub start: f64,
    pub end: f64,
    pub start_frame: usize,
    pub end_frame: usize,
    /// Sortformer column of the tag.
    pub column: Option<usize>,
    /// Mean column activity over the word's frames, < 0 = none.
    pub speaker_confidence: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamFailure {
    pub tag: i32,
    /// `"no_legal_path_in_anchor_band"`.
    pub reason: String,
    pub words: Vec<usize>,
}

/// A 10 ms diarization segment; `speaker` is the Sortformer column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub speaker: usize,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RefinementStats {
    pub max_seconds: f64,
    pub words: usize,
    pub onsets_moved: usize,
    pub unmatched_words: usize,
}

#[derive(Clone, Debug, Default)]
pub struct AlignmentResult {
    /// Seconds per CTC frame: duration / frames.
    pub ctc_step: f64,
    /// Tag -> Sortformer column, one per stream in stream order.
    pub mapping: Vec<(i32, Option<usize>)>,
    /// Path score per stream; `-inf` for a failed stream.
    pub scores: Vec<f32>,
    pub failed_streams: Vec<StreamFailure>,
    /// After refinement: the aligned streams in stream order, each stream's
    /// words by start time.
    pub words: Vec<WordRow>,
    pub diarization: Vec<Segment>,
    pub refinement: RefinementStats,
}

/// The inputs of one record's alignment.
#[derive(Clone, Copy, Debug)]
pub struct AlignmentInputs<'a> {
    /// frames x columns, frame-major.
    pub log_probs: &'a [f32],
    /// CTC frames.
    pub frames: usize,
    /// Sortformer probabilities (speaker_frames x speakers); `None` aligns
    /// without speakers.
    pub speaker_probs: Option<&'a [f32]>,
    pub speaker_frames: usize,
    pub speakers: usize,
    /// 10 ms speaker activity (label_frames x label_speakers), active above
    /// 0.5; `None` = no diarization segments.
    pub activity10: Option<&'a [f32]>,
    pub label_frames: usize,
    pub label_speakers: usize,
    pub label_seconds: f64,
    /// Audio seconds.
    pub duration: f64,
    pub time_offset: f64,
}

/// NeMo's `diarization_labels` (10 ms activity > 0.5) as
/// `diarization_segments`: per speaker the contiguous active runs, ends
/// clipped to the duration, empty ones dropped, sorted by (start, end,
/// speaker).
pub fn diarization_segments(
    activity10: &[f32],
    frames: usize,
    speakers: usize,
    frame_seconds: f64,
    duration: f64,
    time_offset: f64,
) -> Vec<Segment> {
    let mut segments = Vec::new();
    if frames == 0 || speakers == 0 || activity10.len() / speakers < frames {
        return segments;
    }
    for c in 0..speakers {
        let mut begin: Option<usize> = None;
        for t in 0..=frames {
            let active = t < frames && activity10[t * speakers + c] > 0.5;
            if active && begin.is_none() {
                begin = Some(t);
            }
            if let (false, Some(b)) = (active, begin) {
                let start = time_offset + b as f64 * frame_seconds;
                let end = (time_offset + t as f64 * frame_seconds)
                    .min(time_offset + duration);
                if end > start {
                    segments.push(Segment { speaker: c, start, end });
                }
                begin = None;
            }
        }
    }
    segments.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then(a.end.total_cmp(&b.end))
            .then(a.speaker.cmp(&b.speaker))
    });
    segments
}

/// NeMo's `_refine_word_timestamps` over `words` (stream groups as in
/// `AlignmentResult::words`): a stream's first word in a diarization segment
/// of its column starts at the segment's onset when that is at most `limit`
/// earlier, and every word ends at the next word's start, its segment's end
/// or `limit` after its start, whichever comes first.
pub fn refine_word_timestamps(
    words: &mut [WordRow],
    mapping: &[(i32, Option<usize>)],
    diarization: &[Segment],
    ctc_step: f64,
    max_frames: usize,
) -> Result<RefinementStats> {
    ensure!(max_frames >= 1, "max_frames must be a positive integer");
    ensure!(
        ctc_step.is_finite() && ctc_step > 0.0,
        "ctc_frame_seconds must be positive and finite"
    );
    let limit = max_frames as f64 * ctc_step.min(0.08);
    let mut stats = RefinementStats { max_seconds: limit, ..Default::default() };
    let mut segments: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
    for s in diarization.iter().filter(|s| s.end > s.start) {
        segments.entry(s.speaker).or_default().push((s.start, s.end));
    }
    for intervals in segments.values_mut() {
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    }
    let none: Vec<(f64, f64)> = Vec::new();
    let mut first = 0;
    while first < words.len() {
        let tag = words[first].tag;
        let mut last = first;
        while last < words.len() && words[last].tag == tag {
            last += 1;
        }
        // Stable sort by start (slice::sort_by is stable).
        words[first..last].sort_by(|a, b| {
            if a.start < b.start {
                std::cmp::Ordering::Less
            } else if b.start < a.start {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        let mut column = None;
        for &(t, mapped) in mapping {
            if t == tag {
                column = mapped;
            }
        }
        let intervals = column.and_then(|c| segments.get(&c)).unwrap_or(&none);
        let n = last - first;
        let member: Vec<Option<usize>> = (0..n)
            .map(|k| {
                let start = words[first + k].start;
                let count = intervals.partition_point(|iv| iv.0 <= start);
                count.checked_sub(1).filter(|&index| start < intervals[index].1)
            })
            .collect();
        let mut seen = vec![false; intervals.len()];
        for k in 0..n {
            let word = &mut words[first + k];
            match member[k] {
                None => stats.unmatched_words += 1,
                Some(m) if !seen[m] => {
                    let onset = intervals[m].0;
                    if 0.0 < word.start - onset && word.start - onset <= limit {
                        word.start = onset;
                        stats.onsets_moved += 1;
                    }
                    seen[m] = true;
                }
                Some(_) => {}
            }
        }
        for k in 0..n {
            let next_start = (k + 1 < n).then(|| words[first + k + 1].start);
            let word = &mut words[first + k];
            let stop = match member[k] {
                None => next_start.unwrap_or(word.end),
                Some(m) if k + 1 < n && member[k + 1] == Some(m) => {
                    next_start.expect("a next word")
                }
                Some(m) => intervals[m].1,
            };
            word.end = word.start.max(stop.min(word.start + limit));
        }
        stats.words += n;
        first = last;
    }
    Ok(stats)
}

/// `std::max(a, b)` for floats as the C++ evaluates it (`a < b ? b : a`).
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// NeMo's `_align_banded_ctc` for one record: speaker mapping, one banded
/// search per stream over the frames where its column's activity is at least
/// 0.01 with the log activity as the prior, word rows, the diarization
/// segments and `_refine_word_timestamps`. A stream without a legal path is
/// reported in `failed_streams` and its words are left out.
pub fn align_record(
    targets: &AlignmentTargets,
    inputs: &AlignmentInputs,
    config: &AlignmentConfig,
) -> Result<AlignmentResult> {
    align_record_cancellable(targets, inputs, config, &|| false)
}

fn align_record_cancellable(
    targets: &AlignmentTargets,
    inputs: &AlignmentInputs,
    config: &AlignmentConfig,
    cancelled: &dyn Fn() -> bool,
) -> Result<AlignmentResult> {
    let frames = inputs.frames;
    let c_n = targets.columns.len();
    ensure!(
        (1..=MAX_CTC_FRAMES).contains(&frames)
            && c_n >= 1
            && inputs.log_probs.len() / c_n >= frames
            && inputs.duration > 0.0,
        "align_record: invalid CTC inputs"
    );
    let mut result = AlignmentResult {
        ctc_step: inputs.duration / frames as f64,
        ..Default::default()
    };
    // Greedy column per frame (first maximum, as numpy.argmax; NaN wins).
    let mut greedy = Vec::with_capacity(frames);
    for t in 0..frames {
        if t % 256 == 0 {
            ensure!(!cancelled(), "alignment cancelled");
        }
        let row = &inputs.log_probs[t * c_n..(t + 1) * c_n];
        let mut best = 0;
        let mut c = 0;
        while c < c_n && !row[best].is_nan() {
            if row[c].is_nan() || row[c] > row[best] {
                best = c;
            }
            c += 1;
        }
        greedy.push(best);
    }
    let s_n = if inputs.speaker_probs.is_some() { inputs.speakers } else { 0 };
    let mut speaker = Vec::new();
    let mut mapping = vec![None; targets.streams.len()];
    if let Some(probs) = inputs.speaker_probs {
        speaker = resample_speaker_probs(probs, inputs.speaker_frames, s_n, frames)?;
        mapping = speaker_mapping(
            &greedy,
            c_n,
            &targets.streams,
            &speaker,
            s_n,
            config.speaker_activity_threshold,
        )?;
    }
    let mut positions = Vec::with_capacity(frames);
    let mut prior = vec![0.0f32; frames];
    for (s, stream) in targets.streams.iter().enumerate() {
        ensure!(!cancelled(), "alignment cancelled");
        let column = mapping[s];
        result.mapping.push((stream.tag, column));
        positions.clear();
        for t in 0..frames {
            let activity = match (inputs.speaker_probs, column) {
                (None, _) => 1.0f32,
                (Some(_), None) => 0.0,
                (Some(_), Some(c)) => speaker[t * s_n + c],
            };
            if activity >= 0.01 {
                positions.push(t);
            }
            prior[t] = config.speaker_logprob_weight
                * numpy_log(cpp_max(activity, config.epsilon));
        }
        ensure!(!cancelled(), "alignment cancelled");
        let searched = search_cancellable(
            inputs.log_probs,
            c_n,
            &stream.labels,
            &positions,
            inputs.speaker_probs.map(|_| prior.as_slice()),
            &greedy,
            cancelled,
        )?;
        result.scores.push(searched.score);
        if !searched.score.is_finite() {
            result.failed_streams.push(StreamFailure {
                tag: stream.tag,
                reason: "no_legal_path_in_anchor_band".to_string(),
                words: stream.words.clone(),
            });
            continue;
        }
        let mut path = vec![-1i32; frames];
        for (k, &p) in positions.iter().enumerate() {
            path[p] = searched.path[k];
        }
        // NeMo's _word_rows_from_path.
        let mut word_frames: Vec<Vec<usize>> = vec![Vec::new(); stream.words.len()];
        for (t, &state) in path.iter().enumerate() {
            if state >= 0 {
                let w = stream.state_to_word[state as usize];
                if w >= 0 {
                    word_frames[w as usize].push(t);
                }
            }
        }
        for (w, f) in word_frames.iter().enumerate() {
            let (Some(&f_first), Some(&f_last)) = (f.first(), f.last()) else {
                bail!(
                    "CTC path did not visit word '{}'.",
                    targets.words[stream.words[w]].word
                );
            };
            let start = inputs.time_offset + f_first as f64 * result.ctc_step;
            let end = (inputs.time_offset + (f_last + 1) as f64 * result.ctc_step)
                .min(start + config.maximum_token_len);
            let ceil_frame =
                ((end - inputs.time_offset) / result.ctc_step).ceil() as i64 - 1;
            let end_frame =
                (f_last as i64).min((f_first as i64).max(ceil_frame)) as usize;
            let speaker_confidence = match (inputs.speaker_probs, column) {
                (Some(_), Some(c)) => {
                    let sum: f64 =
                        f.iter().map(|&t| f64::from(speaker[t * s_n + c])).sum();
                    (sum / f.len() as f64) as f32
                }
                _ => -1.0,
            };
            result.words.push(WordRow {
                word: stream.words[w],
                tag: stream.tag,
                start,
                end,
                start_frame: f_first,
                end_frame,
                column,
                speaker_confidence,
            });
        }
    }
    result.diarization = match inputs.activity10 {
        Some(activity) => diarization_segments(
            activity,
            inputs.label_frames,
            inputs.label_speakers,
            inputs.label_seconds,
            inputs.duration,
            inputs.time_offset,
        ),
        None => Vec::new(),
    };
    result.refinement = refine_word_timestamps(
        &mut result.words,
        &result.mapping,
        &result.diarization,
        result.ctc_step,
        config.max_word_frames,
    )?;
    Ok(result)
}

/// Python `round(x, decimals)`: the decimal value nearest the exact binary
/// value, ties to even, as the reference's printf-then-strtod.
pub fn round_decimals(x: f64, decimals: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    // Rust's fixed-precision formatting is exact and rounds ties to even,
    // like glibc's printf.
    format!("{x:.decimals$}").parse().unwrap_or(x)
}

/// The plugin's `_public_result` order: every word with its times rounded to
/// milliseconds, sorted by (start, end), stable over the stream groups.
pub fn public_words(words: &[WordRow]) -> Vec<WordRow> {
    let mut out: Vec<WordRow> = words
        .iter()
        .map(|w| WordRow {
            start: round_decimals(w.start, 3),
            end: round_decimals(w.end, 3),
            ..w.clone()
        })
        .collect();
    out.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.end.partial_cmp(&b.end).unwrap_or(std::cmp::Ordering::Equal))
    });
    out
}

// ---- one request ----

/// The CTC head's log-probabilities of a set of classes: the transcript
/// decides which classes (`AlignmentTargets::columns`), so the head's
/// transcript-independent evidence answers this once per request.
pub trait Emissions {
    /// frames x columns.len() log-probabilities, frame-major, already rounded
    /// to bfloat16 as the reference does (`bf16_emissions = true`).
    fn emissions(&self, columns: &[u32]) -> Result<Vec<f32>>;
}

/// One request's encoder evidence for the alignment.
#[derive(Clone, Copy)]
pub struct TimestampEvidence<'a> {
    /// `None`: the head did not run (`ctc_evidence_unavailable`).
    pub head: Option<&'a dyn Emissions>,
    /// Encoder frames on the 80 ms grid, ceil(T_mel / 8).
    pub encoder_frames: usize,
    /// CTC frames per encoder frame (2 for the released head).
    pub upsampling: usize,
    /// Vocabulary size minus one (23862).
    pub blank: u32,
    /// Speaker activity on the 80 ms grid (activity_frames x speakers).
    pub activity: Option<&'a [f32]>,
    pub activity_frames: usize,
    /// 10 ms speaker activity of the valid mel frames (activity10_frames x
    /// speakers).
    pub activity10: Option<&'a [f32]>,
    pub activity10_frames: usize,
    pub speakers: usize,
    /// Audio seconds (16 kHz samples / 16000).
    pub duration_seconds: f64,
}

impl TimestampEvidence<'_> {
    pub fn ctc_frames(&self) -> usize {
        self.encoder_frames.saturating_mul(self.upsampling)
    }
}

/// NeMo's `diarization_frame_seconds`.
pub const LABEL_SECONDS: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignmentStatus {
    Aligned,
    Unavailable,
}

impl AlignmentStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Aligned => "aligned",
            Self::Unavailable => "unavailable",
        }
    }
}

/// One aligned word (the reference's `SpeechLmWord`); times in seconds,
/// rounded to milliseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechLmWord {
    pub word: String,
    pub display: String,
    pub joins_previous: bool,
    pub word_index: usize,
    pub start: f64,
    pub end: f64,
    /// Inline `<spk:N>` tag, 0-based; -1 = none.
    pub speaker: i32,
    /// Sortformer column of the speaker's stream.
    pub speaker_slot: Option<usize>,
    /// Mean slot activity over the word; < 0 = none.
    pub speaker_confidence: f32,
}

/// The alignment fields of the reference's `SpeechLmDetails`.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignmentDetails {
    pub status: AlignmentStatus,
    pub model: Option<String>,
    pub failure_reason: Option<&'static str>,
    pub frame_stride_seconds: Option<f64>,
    /// Every aligned word, ordered by (start, end).
    pub words: Vec<SpeechLmWord>,
    /// Words of speaker streams without a legal alignment: in the transcript,
    /// not in `words`.
    pub unaligned_words: usize,
    /// `"spk:N"` / `"unknown"` -> words, byte order of the keys.
    pub speaker_words: BTreeMap<String, Vec<SpeechLmWord>>,
    pub diarization: Vec<Segment>,
    pub diarization_frame_seconds: Option<f64>,
    pub warnings: Vec<String>,
    /// The reason for the log when not aligned (empty when aligned).
    pub error: String,
}

/// Count the same units as alignment_targets even when CTC never ran.
pub(super) fn missing_units(text: &str, special: &[String]) -> usize {
    let clean = clean_sot_transcript(text, special);
    timestamp_units(&parse_sot_words(&clean)).len()
}

impl AlignmentDetails {
    fn unavailable(reason: &'static str, error: String) -> Self {
        Self {
            status: AlignmentStatus::Unavailable,
            model: None,
            failure_reason: Some(reason),
            frame_stride_seconds: None,
            words: Vec::new(),
            unaligned_words: 0,
            speaker_words: BTreeMap::new(),
            diarization: Vec::new(),
            diarization_frame_seconds: None,
            warnings: Vec::new(),
            error,
        }
    }
}

/// Fills the diarization fields: `segments` (the alignment's) or the
/// request's own 10 ms segments, rounded to milliseconds.
fn set_diarization(
    d: &mut AlignmentDetails,
    ev: &TimestampEvidence,
    segments: Option<&[Segment]>,
) {
    let labels = ev.activity10.is_some() && ev.speakers > 0 && ev.activity10_frames > 0;
    let own = match (labels, segments, ev.activity10) {
        (true, None, Some(activity)) => diarization_segments(
            activity,
            ev.activity10_frames,
            ev.speakers,
            LABEL_SECONDS,
            ev.duration_seconds,
            0.0,
        ),
        _ => Vec::new(),
    };
    d.diarization = segments
        .unwrap_or(&own)
        .iter()
        .map(|s| Segment {
            speaker: s.speaker,
            start: round_decimals(s.start, 3),
            end: round_decimals(s.end, 3),
        })
        .collect();
    d.diarization_frame_seconds = labels.then_some(LABEL_SECONDS);
}

/// Word timestamps, speaker attribution and diarization segments of one
/// request (the reference's `CtcTimestampModel::word_timestamps`): never
/// fails; the status says what happened. `model_name` is reported when
/// aligned.
pub fn word_timestamps(
    tokenizer: &SentencePiece,
    model_name: &str,
    evidence: &TimestampEvidence,
    transcript: &str,
    special_tokens: &[String],
) -> AlignmentDetails {
    word_timestamps_cancellable(
        tokenizer,
        model_name,
        evidence,
        transcript,
        special_tokens,
        &|| false,
    )
}

/// Like [`word_timestamps`], but discard partial results if cancellation is
/// requested. The caller can stop between stages and during the CPU search.
pub fn word_timestamps_cancellable(
    tokenizer: &SentencePiece,
    model_name: &str,
    evidence: &TimestampEvidence,
    transcript: &str,
    special_tokens: &[String],
    cancelled: &dyn Fn() -> bool,
) -> AlignmentDetails {
    let stopped =
        || AlignmentDetails::unavailable("cancelled", "alignment cancelled".into());
    if cancelled() {
        return stopped();
    }
    let failed = |error: anyhow::Error| {
        if cancelled() {
            return stopped();
        }
        let mut d =
            AlignmentDetails::unavailable("ctc_alignment_failed", format!("{error:#}"));
        d.unaligned_words = missing_units(transcript, special_tokens);
        set_diarization(&mut d, evidence, None);
        d
    };
    let transcript = clean_sot_transcript(transcript, special_tokens);
    if transcript.is_empty() {
        return AlignmentDetails::unavailable(
            "empty_transcript",
            "empty transcript".into(),
        );
    }
    let Some(head) = evidence.head else {
        let mut d = AlignmentDetails::unavailable(
            "ctc_evidence_unavailable",
            "no ASR states".into(),
        );
        d.unaligned_words = timestamp_units(&parse_sot_words(&transcript)).len();
        return d;
    };
    let prepared = (|| -> Result<AlignmentTargets> {
        ensure!(evidence.ctc_frames() >= 1, "no CTC frames to align");
        ensure!(
            evidence.duration_seconds > 0.0 && evidence.duration_seconds.is_finite(),
            "invalid audio duration"
        );
        alignment_targets(tokenizer, &transcript, evidence.blank, evidence.ctc_frames())
    })();
    let targets = match prepared {
        Ok(targets) => targets,
        Err(e) => return failed(e),
    };
    // Parsing gives both an untagged transcript and explicit <spk:0> the
    // same stream id. Only the former may span multiple acoustic speakers.
    let untagged = targets.streams.len() == 1
        && !transcript
            .match_indices('<')
            .any(|(i, _)| speaker_tag_at(&transcript, i).is_some());
    match align_request(&targets, head, model_name, evidence, untagged, cancelled) {
        Ok(_) if cancelled() => stopped(),
        Ok(d) => d,
        Err(e) => failed(e),
    }
}

fn align_request(
    targets: &AlignmentTargets,
    head: &dyn Emissions,
    model_name: &str,
    ev: &TimestampEvidence,
    untagged: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<AlignmentDetails> {
    ensure!(!cancelled(), "alignment cancelled");
    let frames = ev.ctc_frames();
    ensure!(frames <= MAX_CTC_FRAMES, "CTC path exceeds frame limit");
    // The head allocates the entire compact matrix before returning to us.
    let cells = frames
        .checked_mul(targets.columns.len())
        .filter(|&n| n <= MAX_EMISSION_BYTES / size_of::<f32>())
        .ok_or_else(|| anyhow::anyhow!("CTC emissions exceed memory limit"))?;
    // A transcript of tags only has no streams: no head pass, only blanks.
    let log_probs = if targets.streams.is_empty() {
        vec![0.0f32; frames]
    } else {
        let lp = head.emissions(&targets.columns)?;
        ensure!(lp.len() == cells, "CTC evidence frames do not match");
        lp
    };
    ensure!(!cancelled(), "alignment cancelled");
    // The speaker probabilities on the encoder grid, as NeMo's encoder aligns
    // them (_align_diar_frames: the last row repeated, or cut).
    let mut speaker = Vec::new();
    if let (Some(activity), true, true) =
        (ev.activity, ev.speakers > 0, ev.activity_frames > 0)
    {
        let row = ev.speakers;
        ensure!(activity.len() / row >= ev.activity_frames, "speaker activity shape");
        ensure!(
            row <= MAX_EMISSION_BYTES / size_of::<f32>() / frames,
            "CTC speaker grid exceeds memory limit"
        );
        speaker.reserve(ev.encoder_frames * row);
        for t in 0..ev.encoder_frames {
            let r = t.min(ev.activity_frames - 1);
            speaker.extend_from_slice(&activity[r * row..(r + 1) * row]);
        }
    }
    let inputs = AlignmentInputs {
        log_probs: &log_probs,
        frames,
        speaker_probs: (!speaker.is_empty()).then_some(speaker.as_slice()),
        speaker_frames: ev.encoder_frames,
        speakers: ev.speakers,
        activity10: ev.activity10,
        label_frames: if ev.activity10.is_some() { ev.activity10_frames } else { 0 },
        label_speakers: ev.speakers,
        label_seconds: LABEL_SECONDS,
        duration: ev.duration_seconds,
        time_offset: 0.0,
    };
    let config =
        AlignmentConfig { max_word_frames: 12 * ev.upsampling, ..Default::default() };
    let mut result = align_record_cancellable(targets, &inputs, &config, cancelled)?;
    // A plain transcript may cover many voices. If forcing it into one
    // Sortformer slot failed, search the same emissions across the full
    // timeline without a speaker mask or prior. Keep independent diarization.
    let retry =
        untagged && inputs.speaker_probs.is_some() && !result.failed_streams.is_empty();
    if retry {
        result = align_record_cancellable(
            targets,
            &AlignmentInputs { speaker_probs: None, ..inputs },
            &config,
            cancelled,
        )?;
    }
    let mut d = AlignmentDetails {
        status: AlignmentStatus::Aligned,
        model: Some(model_name.to_string()),
        failure_reason: None,
        frame_stride_seconds: Some(result.ctc_step),
        words: Vec::new(),
        unaligned_words: 0,
        speaker_words: BTreeMap::new(),
        diarization: Vec::new(),
        diarization_frame_seconds: None,
        warnings: Vec::new(),
        error: String::new(),
    };
    if retry && result.failed_streams.is_empty() {
        d.warnings.push("word timestamps: retried untagged transcript on full CTC timeline without speaker attribution".into());
    }
    ensure!(!cancelled(), "alignment cancelled");
    for row in public_words(&result.words) {
        let unit = &targets.words[row.word];
        let out = SpeechLmWord {
            word: unit.word.clone(),
            display: unit.display.clone(),
            joins_previous: unit.joins_previous,
            word_index: unit.index,
            start: row.start,
            end: row.end,
            speaker: if retry { -1 } else { row.tag },
            speaker_slot: row.column,
            speaker_confidence: row.speaker_confidence,
        };
        d.speaker_words
            .entry(speaker_label(out.speaker))
            .or_default()
            .push(out.clone());
        d.words.push(out);
    }
    for failure in &result.failed_streams {
        d.unaligned_words += failure.words.len();
        d.warnings.push(format!(
            "word timestamps: {} words of {} not aligned ({})",
            failure.words.len(),
            speaker_label(failure.tag),
            failure.reason
        ));
    }
    set_diarization(&mut d, ev, Some(&result.diarization));
    Ok(d)
}

/// The CTC head's model name when the GGUF has no `ctc.model_name`:
/// `"Nemotron3-CTC-Timestamp-Adapter_" + (vocab - 1) / 1024 + "k"`.
pub fn default_model_name(vocab: usize) -> String {
    format!("Nemotron3-CTC-Timestamp-Adapter_{}k", vocab.saturating_sub(1) / 1024)
}

#[cfg(test)]
#[path = "../../tests/unit/nemotron_transcribe/align.rs"]
mod tests;
