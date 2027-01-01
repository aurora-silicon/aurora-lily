//! Draft vocabulary policy shared by graphs using the Qwen3.8 tokenizer.

/// The draft head's narrow LM head: Qwen3.8's ids below this and from
/// [`DRAFT_SPECIAL_FROM`] on (the tokenizer's added tokens: turn, tool and
/// thinking markers). On English prose, code and lily's own sources 99.8 to
/// 100% of the tokens are among them (2026-11-15); its multilingual ids
/// (151 643 up) are not, and Italian text draws 14% of its tokens there.
/// The rows read per proposal drop from 248 320 to 98 580 (Q2 file: 1.2 to
/// 0.5 ms). The trunk draws every emitted token with the whole LM head, so
/// greedy output is unchanged; under a sampler, speculative sampling still
/// draws from the trunk's distribution, but with other proposals a given
/// seed may draw other tokens.
pub(crate) const DRAFT_LOW_ROWS: usize = 98_304;
pub(crate) const DRAFT_SPECIAL_FROM: usize = 248_044;
pub(crate) const QWEN38_VOCAB: usize = 248_320;
/// Drafts take the whole LM head while at least [`WIDE_HITS`] of the last
/// `WINDOW` fed tokens are outside the narrow head: 2 of 128, 1.6%. With the
/// Qwen3.6 tokenizer (same vocabulary, 2026-12-30) Polish, German and Italian
/// draw 16 to 22% of their tokens there and meet the second one within a few
/// tokens; English articles draw 0.1 to 0.4%, mostly pieces of rare words and
/// names (dashes, arrows and most emoji are in the narrow head).
/// Widening for 96 positions after each one would cover 10 to 26% of those
/// articles, two in the window cover 3 to 10%. A count over the whole session
/// would react too late when a long English one turns Polish.
const WINDOW: usize = u128::BITS as usize;
const WIDE_HITS: u32 = 2;

/// `LILY_DRAFT_HEAD=full`: the draft head always takes the whole LM head.
pub(crate) use crate::spec::control::narrow_head_env;

pub(crate) fn in_narrow_head(token: u32) -> bool {
    let t = token as usize;
    !(DRAFT_LOW_ROWS..DRAFT_SPECIAL_FROM).contains(&t)
}

/// Which LM head the draft head takes, from the positions of the recently
/// fed tokens outside the narrow head. Positions, not a countdown or a pair
/// of counters, so it is the same whatever pieces the tokens were fed in (the
/// server prefills a prompt up to its last token, then that token; a cached
/// prefix feeds only the suffix), a token noted twice counts once, and it
/// travels with a snapshot to restores and forks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftVocab {
    /// One past the position that bit 0 of `hits` stands for.
    end: usize,
    /// Bit `i`: the token at `end - 1 - i` is outside the narrow head.
    hits: u128,
}

impl DraftVocab {
    /// `tokens` fed at positions `pos0..`.
    pub fn note(&mut self, pos0: usize, tokens: &[u32]) {
        for (i, &token) in tokens.iter().enumerate() {
            if !in_narrow_head(token) {
                self.hit(pos0 + i);
            }
        }
    }

    fn hit(&mut self, pos: usize) {
        if pos >= self.end {
            self.hits = older(self.hits, pos + 1 - self.end);
            self.end = pos + 1;
        }
        self.hits |= older(1, self.end - 1 - pos);
    }

    /// Whether drafts at state position `pos` take the whole LM head.
    pub fn wide(&self, pos: usize) -> bool {
        let quiet = (pos + 1).saturating_sub(self.end);
        older(self.hits, quiet).count_ones() >= WIDE_HITS
    }

    /// Kept for a snapshot at `pos`: nothing past it.
    pub fn at(self, pos: usize) -> Self {
        let dropped = self.end.saturating_sub(pos);
        Self {
            end: self.end - dropped,
            hits: if dropped < WINDOW { self.hits >> dropped } else { 0 },
        }
    }

    /// A state read back from the disk tier, whose layout does not carry
    /// the history: taken as if the tokens before `pos` were outside the
    /// narrow head (the whole head for the first drafts, never a narrow
    /// head the history would not have allowed).
    pub fn after_disk_restore(pos: usize) -> Self {
        Self { end: pos, hits: (1 << WIDE_HITS) - 1 }
    }
}

/// `hits` seen from `by` positions later: what leaves the window is gone.
fn older(hits: u128, by: usize) -> u128 {
    if by < WINDOW { hits << by } else { 0 }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/draft_vocab.rs"]
mod tests;
