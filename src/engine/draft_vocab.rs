//! Draft vocabulary policy shared by graphs using the Qwen3.8 tokenizer.

use anyhow::{Result, ensure};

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
/// Positions after a fed token outside the narrow head during which drafts
/// take the whole LM head: text in another script keeps drafting at full
/// acceptance.
const WIDE_WINDOW: usize = 96;

/// `LILY_DRAFT_HEAD=full`: the draft head always takes the whole LM head.
pub(crate) fn narrow_head_env() -> bool {
    !std::env::var("LILY_DRAFT_HEAD").is_ok_and(|v| v == "full")
}

pub(crate) fn in_narrow_head(token: u32) -> bool {
    let t = token as usize;
    t < DRAFT_LOW_ROWS || t >= DRAFT_SPECIAL_FROM
}

/// Which LM head the draft head takes, from the position of the last fed
/// token outside the narrow head. A position, not a countdown, so it is the
/// same whatever pieces the tokens were fed in (the server prefills a
/// prompt up to its last token, then that token; a cached prefix feeds only
/// the suffix) and it travels with a snapshot to restores and forks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftVocab {
    last_wide: Option<usize>,
}

impl DraftVocab {
    /// `tokens` fed at positions `pos0..`.
    pub fn note(&mut self, pos0: usize, tokens: &[u32]) {
        if let Some(i) = tokens.iter().rposition(|&t| !in_narrow_head(t)) {
            self.last_wide = Some(pos0 + i);
        }
    }

    /// Whether drafts at state position `pos` take the whole LM head.
    pub fn wide(&self, pos: usize) -> bool {
        self.last_wide.is_some_and(|at| pos < at + WIDE_WINDOW)
    }

    /// Kept for a snapshot at `pos`: nothing past it.
    pub fn at(self, pos: usize) -> Self {
        Self { last_wide: self.last_wide.filter(|&at| at < pos) }
    }

    /// Checkpoints that carry the exact narrow-head history encode the
    /// last wide position plus one, leaving zero for no such token.
    pub(crate) fn disk_position(self) -> usize {
        self.last_wide.map_or(0, |at| at + 1)
    }

    pub(crate) fn from_disk_position(pos: usize, encoded: usize) -> Result<Self> {
        ensure!(encoded <= pos, "draft vocabulary history past the checkpoint");
        Ok(Self { last_wide: encoded.checked_sub(1) })
    }

    /// A state read back from the disk tier, whose layout does not carry
    /// the history: taken as if the token before `pos` were outside the
    /// narrow head (the whole head for the first drafts, never a narrow
    /// head the history would not have allowed).
    pub fn after_disk_restore(pos: usize) -> Self {
        Self { last_wide: Some(pos.saturating_sub(1)) }
    }
}
