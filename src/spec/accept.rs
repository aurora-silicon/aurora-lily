//! Shared host-side speculative acceptance, stop-token truncation, draft-vocab
//! narrowing tracking, and rollback bookkeeping helpers.
//!
//! Each model provides its own forward/draft/GPU-rollback hooks while reusing
//! [`VerifiedStep`], [`RollbackState`], [`SpecSession`], and [`apply_rollback`]
//! instead of repeating identical position, penalty-uncount, and staged-buffer
//! bookkeeping across every architecture.

use anyhow::{Result, ensure};

use super::control::kept_rows;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use crate::engine::draft_vocab::DraftVocab;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use crate::kernels::sample::{SamplerScratch, SamplingParams};

/// Platform-neutral pending speculative verification record shared across
/// models (`qwen36`, `glm53`, `mistral5`, `glimmer`).
#[derive(Clone, Debug)]
pub struct VerifiedStep {
    pub pos: usize,
    pub rows: usize,
    pub draws: Vec<u32>,
    pub next_drafts: usize,
    pub step0: usize,
    pub verified_dflash2: bool,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub params: SamplingParams,
}

impl VerifiedStep {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn new(
        pos: usize,
        rows: usize,
        draws: Vec<u32>,
        next_drafts: usize,
        params: SamplingParams,
        step0: usize,
        verified_dflash2: bool,
    ) -> Self {
        Self { pos, rows, draws, next_drafts, step0, verified_dflash2, params }
    }

    /// Computes host-side rollback state for `accepted` confirmed drafts.
    pub fn finish_host(&self, accepted: usize) -> Result<RollbackState> {
        RollbackState::from_step(self.pos, self.rows, self.step0, &self.draws, accepted)
    }
}

/// Host-side rollback outcome computed when completing a verify pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackState {
    pub pos_before: usize,
    pub rows: usize,
    pub accepted: usize,
    /// Number of verified rows retained (`accepted + 1`).
    pub kept: usize,
    /// New session position (`pos_before + kept`).
    pub new_pos: usize,
    /// True when at least one verified row was rejected (`kept < rows`).
    pub rollback: bool,
    /// True when recurrent state must replay rows `1..=accepted` after snapshot rollback.
    pub need_replay: bool,
    /// Fresh bonus token starting the next step (`draws[accepted]`).
    pub bonus_token: u32,
    /// Draw step index for the next step (`step0 + kept`).
    pub next_step: usize,
}

impl RollbackState {
    pub fn from_step(
        pos_before: usize,
        rows: usize,
        step0: usize,
        draws: &[u32],
        accepted: usize,
    ) -> Result<Self> {
        let kept = kept_rows(accepted, rows)?;
        ensure!(
            accepted < draws.len(),
            "accepted {accepted} out of bounds for {} draws",
            draws.len()
        );
        let rollback = kept < rows;
        Ok(Self {
            pos_before,
            rows,
            accepted,
            kept,
            new_pos: pos_before + kept,
            rollback,
            need_replay: rollback && accepted > 0,
            bonus_token: draws[accepted],
            next_step: step0 + kept,
        })
    }

    /// Uncounts rejected token draws from the sampler penalty histogram when
    /// repetition/presence/frequency penalties are active.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn uncount_if_penalized(
        &self,
        params: &SamplingParams,
        draws: &[u32],
        sampler: &SamplerScratch,
    ) {
        if params.uses_penalties() {
            sampler.uncount_rejected(draws, self.kept);
        }
    }
}

/// Host-side session state mutated uniformly when completing a speculative step.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub trait SpecSession {
    fn spec_pos(&self) -> usize;
    fn set_spec_pos(&mut self, pos: usize);
    fn set_last_verified_dflash2(&mut self, dflash2: bool) {
        let _ = dflash2;
    }
    fn draft_vocab_mut(&mut self) -> Option<&mut DraftVocab> {
        None
    }
    fn clear_staged_drafts(&mut self) {}
}

/// Performs all common host-side rollback and bookkeeping updates for a
/// completed verification step:
/// 1. Validates `accepted` and computes [`RollbackState`].
/// 2. Updates `session.pos` to `pos_before + kept`.
/// 3. Records `last_verified_dflash2`.
/// 4. Notes `draws[..=accepted]` in `DraftVocab` (when present).
/// 5. Clears staged draft/copy buffers.
/// 6. Uncounts rejected penalty histogram entries when `params.uses_penalties()`.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn apply_rollback<S: SpecSession>(
    session: &mut S,
    step: &VerifiedStep,
    accepted: usize,
    sampler: &SamplerScratch,
    copy_drafts: &mut Vec<u32>,
) -> Result<RollbackState> {
    let rb = step.finish_host(accepted)?;
    session.set_spec_pos(rb.new_pos);
    session.set_last_verified_dflash2(step.verified_dflash2);
    if let Some(dv) = session.draft_vocab_mut() {
        dv.note(step.pos + 1, &step.draws[..=accepted]);
    }
    session.clear_staged_drafts();
    copy_drafts.clear();
    rb.uncount_if_penalized(&step.params, &step.draws, sampler);
    Ok(rb)
}

/// Truncates a confirmed prefix `draws[..=confirmed]` at the first stop token
/// or when `max_remaining` tokens have been accepted.
///
/// Returns `(accepted_drafts, hit_stop)` where `accepted_drafts` is the index
/// of the last emitted token (`0..=confirmed`).
pub fn truncate_prefix_at_stop(
    draws: &[u32],
    confirmed: usize,
    max_remaining: Option<usize>,
    mut is_stop: impl FnMut(u32) -> bool,
) -> (usize, bool) {
    let end = confirmed.min(draws.len().saturating_sub(1));
    let mut limit = end;
    if let Some(rem) = max_remaining {
        limit = limit.min(rem.saturating_sub(1));
    }
    for (j, &tok) in draws[..=limit].iter().enumerate() {
        if is_stop(tok) {
            return (j, true);
        }
    }
    (limit, false)
}

/// Whether exact Leviathan–Chen speculative sampling should be enabled for
/// `drafts`: requires non-greedy sampling, non-empty `drafts`, and a matching
/// prefix in either the neural drafter's kept distributions or staged
/// `ContextCopy` point-mass distributions.
pub fn use_spec_sampling(
    samples_enabled: bool,
    drafts: &[u32],
    last_model_drafts: &[u32],
    copy_drafts: &[u32],
) -> bool {
    if !samples_enabled || drafts.is_empty() {
        return false;
    }
    let model_match = drafts.len() <= last_model_drafts.len()
        && drafts == &last_model_drafts[..drafts.len()];
    let copy_match =
        drafts.len() <= copy_drafts.len() && drafts == &copy_drafts[..drafts.len()];
    model_match || copy_match
}

/// Validates a slice of external `ContextCopy` draft tokens against the
/// model's verify limit and vocabulary size before writing point-mass
/// distributions.
pub fn validate_copy_drafts(
    drafts: &[u32],
    max_copy: usize,
    vocab: usize,
) -> Result<()> {
    ensure!(
        drafts.len() <= max_copy,
        "{} ContextCopy drafts exceed verify limit {max_copy}",
        drafts.len()
    );
    for &t in drafts {
        ensure!(
            (t as usize) < vocab,
            "ContextCopy draft token {t} exceeds vocab {vocab}"
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/spec/accept.rs"]
mod tests;
