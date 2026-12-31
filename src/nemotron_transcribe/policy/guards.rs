//! Decoding guards: the loop guard that ends runaway output, and the
//! Latin-script guard (a token mask the reference applies on its batched CUDA
//! path). Port of NeMo-Speech.cpp `salm_guards.cpp` (Apache-2.0, NVIDIA).

use std::collections::{HashSet, VecDeque};

use super::letter_mark::LETTER_MARK;

/// Latin-script letters and marks; every other letter or mark is another
/// script.
const LATIN: [(u32, u32); 11] = [
    (0x41, 0x5A),
    (0x61, 0x7A),
    (0xAA, 0xAA),
    (0xBA, 0xBA),
    (0xC0, 0x24F),
    (0x250, 0x2AF),
    (0x1E00, 0x1EFF),
    (0x2C60, 0x2C7F),
    (0xA720, 0xA7FF),
    (0xAB30, 0xAB6F),
    (0xFB00, 0xFB06),
];

/// Primary subtags of the languages written in Latin script.
const LATIN_LANGUAGES: [&str; 29] = [
    "en", "fr", "de", "it", "es", "pt", "nl", "pl", "tr", "sv", "da", "fi", "nb", "nn",
    "no", "cs", "hr", "sk", "sl", "et", "lv", "lt", "hu", "ro", "mt", "id", "vi", "tl",
    "fil",
];

fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    let at = ranges.partition_point(|&(first, _)| first <= cp);
    at > 0 && cp <= ranges[at - 1].1
}

/// Language tags whose transcripts are written in Latin script (`en`,
/// `en-US`, `pt_BR`, `FIL` ...): the script guard applies. More than two
/// subtags never match. Unlike `language_name`, nothing is stripped.
pub fn latin_script_language(language: &str) -> bool {
    let tag: String = language
        .chars()
        .map(|c| if c == '_' { '-' } else { c.to_ascii_lowercase() })
        .collect();
    let mut parts = tag.splitn(3, '-');
    let primary = parts.next().unwrap_or("");
    let _region = parts.next();
    if parts.next().is_some() {
        return false; // > 2 subtags
    }
    !primary.is_empty() && LATIN_LANGUAGES.contains(&primary)
}

/// Whether a request's decode keeps to Latin script: its output language is
/// written in Latin script and a served prompt (transcription, translation or
/// speaker tags) asks for it. A client's instruction sets the output language
/// itself ("translate into Japanese"), so it never does.
pub fn script_guard(output_language: &str, client_instruction: bool) -> bool {
    !client_instruction && latin_script_language(output_language)
}

/// True when every letter and mark of the UTF-8 bytes is Latin (digits,
/// punctuation, symbols and spaces pass); false for invalid or incomplete
/// UTF-8 (a token holding part of a character) and for U+FFFD.
pub fn is_latin_script(utf8: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(utf8) else {
        return false;
    };
    text.chars().all(|c| {
        let cp = c as u32;
        cp != 0xFFFD && !(in_ranges(&LETTER_MARK, cp) && !in_ranges(&LATIN, cp))
    })
}

const PERIOD_MAX: usize = 32;
const SPAN: usize = 32;
const MIN_REPEATS: usize = 4;
// Four repeats for short phrases: speech repeats a phrase three times ("I'm
// like X, I'm like X, I'm like X"), a loop does not stop.
const SHORT_PERIOD_MIN: usize = 4;
const SHORT_PERIOD_MAX: usize = 12;
const SHORT_SPAN: usize = 15;
const SHORT_MIN_REPEATS: usize = 4;
const MIN_WINDOW: usize = SHORT_SPAN;
const EVERY: usize = 4;
const REPLAY_NGRAM: usize = 16;
const REPLAY_WINDOW: usize = 256;
const REPLAY_FRACTION: f64 = 0.9;

fn periodic(t: &[i32], base: usize, n: usize, p: usize) -> bool {
    (base..n - p).all(|i| t[i] == t[i + p])
}

/// The smallest period p (1..=32) the first `n` tokens end repeating with,
/// over the window p needs, else 0. Periods 4-12 need `max(15, 4p)` tokens (a
/// phrase said four times) unless a divisor period explains the window; the
/// others need `max(32, 4p)`.
pub fn loop_period(t: &[i32], n: usize) -> usize {
    if n < MIN_WINDOW {
        return 0;
    }
    let last = t[n - 1];
    for p in 1..=PERIOD_MAX {
        let short_rule = (SHORT_PERIOD_MIN..=SHORT_PERIOD_MAX).contains(&p);
        let need = if short_rule {
            SHORT_SPAN.max(p * SHORT_MIN_REPEATS)
        } else {
            SPAN.max(p * MIN_REPEATS)
        };
        if n < need || t[n - 1 - p] != last {
            continue;
        }
        let base = n - need;
        if !periodic(t, base, n, p) {
            continue;
        }
        // A shorter period explains the window and its own rule declined it.
        if short_rule && (1..p).any(|q| p % q == 0 && periodic(t, base, n, q)) {
            continue;
        }
        return p;
    }
    0
}

/// One sequence's loop guard. Fires when the output repeats with a short
/// period (checked every 4 tokens from the 15th) or when at least 90% of the
/// last 256 16-token n-grams already appeared earlier in the output. The
/// looping token that fires it stays in the text: nothing is trimmed.
#[derive(Debug, Default, Clone)]
pub struct LoopGuard {
    tokens: Vec<i32>,
    last_check: usize,
    fired: bool,
    // replay
    hashes: Vec<u64>,
    seen: HashSet<u64>,
    recent: VecDeque<bool>,
    repeats: usize,
    scanned: usize,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Commit token `t`; true when the sequence must end after it. The check
    /// covers the tokens before `t`, so the newest token is kept, and the
    /// guard stays fired.
    pub fn push(&mut self, t: i32) -> bool {
        if !self.fired {
            self.fired = self.fires(self.tokens.len());
        }
        self.tokens.push(t);
        self.fired
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn fires(&mut self, n: usize) -> bool {
        if n > self.scanned && self.replay(n) {
            return true;
        }
        if n < MIN_WINDOW || n - self.last_check < EVERY {
            return false;
        }
        self.last_check = n;
        loop_period(&self.tokens, n) > 0
    }

    fn replay(&mut self, n: usize) -> bool {
        for i in self.scanned..n {
            if i + 1 < REPLAY_NGRAM {
                self.hashes.push(0);
                continue;
            }
            // FNV-1a over the n-gram's token ids
            let mut h: u64 = 1469598103934665603;
            for &tok in &self.tokens[i + 1 - REPLAY_NGRAM..=i] {
                h ^= u64::from(tok as u32);
                h = h.wrapping_mul(1099511628211);
            }
            self.hashes.push(h);
            // the newest n-gram not overlapping this one
            if i >= REPLAY_NGRAM && i + 1 - REPLAY_NGRAM >= REPLAY_NGRAM {
                self.seen.insert(self.hashes[i - REPLAY_NGRAM]);
            }
            let flag = self.seen.contains(&h);
            self.recent.push_back(flag);
            self.repeats += usize::from(flag);
            if self.recent.len() > REPLAY_WINDOW
                && self.recent.pop_front() == Some(true)
            {
                self.repeats -= 1;
            }
        }
        self.scanned = self.scanned.max(n);
        self.recent.len() >= REPLAY_WINDOW
            && self.repeats as f64 / REPLAY_WINDOW as f64 >= REPLAY_FRACTION
    }
}
