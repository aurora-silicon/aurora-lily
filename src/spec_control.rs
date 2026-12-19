//! Dynamic speculative decoding control: cost-aware adaptive draft depth and
//! zero-compute n-gram context-copy suffix drafting.
//!
//! Both components sit above [`crate::engine::LanguageModel`] so every
//! speculative architecture (`qwen4exp`, `qwen36`, `glm53`, `deepseek4`,
//! `inkling2`, `gemma4`) gets closed-loop depth adaptation and verbatim
//! prompt/output span drafting without changing target distributions.
//!
//! - [`AdaptiveDepth`] models expected tokens per second across depths
//!   `1..=max_drafts` from a geometric-truncation acceptance EWMA and online
//!   per-depth wall-clock timings, automatically scaling up on predictable
//!   code/JSON and throttling down on high-entropy prose or tighter hardware.
//!   Where the model allows it ([`AdaptiveDepth::with_plain_steps`]), depth 0
//!   (a plain one-row step) is one of the choices: on a GPU where each verify
//!   row is expensive, drafting at low acceptance costs more than it gains.
//! - [`ContextCopy`] maintains a compact two-way rolling 3-gram/4-gram suffix
//!   table over the prompt and generated tokens, proposing verbatim
//!   continuations on edit-heavy or repetitive turns at zero GPU draft cost.

/// A verifier can shorten the proposal at the context boundary. The last
/// row always supplies a fresh draw, even if it happens to equal the first
/// proposal that did not fit. Only the preceding rows can confirm drafts.
pub(crate) struct VerifiedPrefix {
    pub verified: usize,
    pub confirmed: usize,
}

pub(crate) fn verified_prefix(
    proposals: &[u32],
    draws: &[u32],
) -> anyhow::Result<VerifiedPrefix> {
    anyhow::ensure!(
        !draws.is_empty() && draws.len() - 1 <= proposals.len(),
        "verify returned {} draws for {} proposals",
        draws.len(),
        proposals.len()
    );
    let verified = draws.len() - 1;
    let confirmed = proposals[..verified]
        .iter()
        .zip(draws)
        .take_while(|(draft, draw)| draft == draw)
        .count();
    Ok(VerifiedPrefix { verified, confirmed })
}

/// The pending input and one row per accepted draft stay fed. Their draws
/// include the token that starts the next step. An early stop can shorten
/// this prefix further than the first mismatch.
pub(crate) fn kept_rows(accepted: usize, rows: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(accepted < rows, "{accepted} drafts accepted in {rows} rows");
    Ok(accepted + 1)
}

/// Whether dynamic adaptive depth is enabled by environment (`LILY_ADAPTIVE_DEPTH`).
/// Enabled by default; set `LILY_ADAPTIVE_DEPTH=0` (or `off`/`false`) for fixed depth.
pub fn adaptive_depth_env() -> bool {
    !std::env::var("LILY_ADAPTIVE_DEPTH")
        .is_ok_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "OFF" | "FALSE"))
}

/// Whether context-copy n-gram suffix drafting is enabled by environment
/// (`LILY_CONTEXT_COPY`). Enabled by default; set `LILY_CONTEXT_COPY=0` to disable.
pub fn context_copy_env() -> bool {
    !std::env::var("LILY_CONTEXT_COPY")
        .is_ok_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "OFF" | "FALSE"))
}

/// Plain steps between two probes of drafting at the start of a plain stretch,
/// and the fewest timed plain steps before their measured cost may end one.
const PLAIN_INTERVAL_MIN: usize = 16;
/// The longest interval: each probe that ends back at depth 0 doubles it. A
/// stretch cannot see the text turn predictable before its probe, so this caps
/// what such a turn costs. In simulations of this controller with the base
/// M5's step times (as in `tests/unit/spec_control.rs`), the 300 steps after a
/// turn from an
/// acceptance of 0.15 to 0.85 lost 1.2% in the median with 64 and 3.9% with
/// 128, which gained one point on the low-acceptance text.
const PLAIN_INTERVAL_MAX: usize = 64;
/// Drafting steps a probe takes before depth 0 may be chosen again.
const PROBE_STEPS: usize = 4;
/// Weight, in trials, the frozen acceptance estimate keeps when a probe
/// starts, so that the probe's own steps decide: at the full weight (about six
/// trials) four steps moved the estimate only half way to the new text.
const PROBE_PRIOR_TRIALS: f64 = 2.0;
/// Decay of the slow acceptance estimate that must also favour depth 0 before
/// a plain stretch starts. A stretch lasts at least [`PLAIN_INTERVAL_MIN`]
/// steps, so it is decided over a similar window (about 33 trials, which are
/// steps at depth 1) rather than the six or so of the depth choice: alone,
/// that one's chance dips cost 2.8% at an acceptance of 0.6 in the same
/// simulations with 4% timing noise.
const LONG_DECAY: f64 = 0.97;

/// Per-sequence cost-aware adaptive draft-depth controller.
///
/// Tracks:
/// 1. An EWMA of per-token acceptance probability `alpha`, updated with the
///    geometric-truncation MLE (`accepted / (accepted + 1)` on rejection, and a
///    smooth climb toward `1.0` when all `k` drafts are accepted).
/// 2. Online EWMA step wall-clock latency `step_ms[k]` per active draft depth,
///    interpolating unmeasured depths via a live marginal-cost slope.
///
/// Depth switches require a 2% expected-TPS advantage and a short cooldown so
/// `VerifyAhead` command-buffer caching stays hot, while consecutive full-chain
/// acceptances probe upward and consecutive zero-accept steps step down
/// immediately.
///
/// With plain steps allowed, depth 0 competes on the same expected-TPS terms
/// (one token per plain step). It must beat every drafting depth by the 2%
/// margin under both the acceptance estimate and a slower one
/// ([`LONG_DECAY`]). Its cost is the measured plain step once there is one,
/// and before that the line through the two lowest measured depths continued
/// to depth 0, but no less than the lower depth's time per verify row. Where
/// an extra verify row costs 5% of a step, depth 0 wins only below an
/// acceptance of about 0.03, where the two are within the timing noise; with
/// exact timings the estimate's 0.05 floor keeps it out altogether. A plain
/// step measures no acceptance: after [`PLAIN_INTERVAL_MIN`] plain steps the
/// controller drafts again for [`PROBE_STEPS`] steps, and each probe that ends
/// back at 0 doubles the interval, up to [`PLAIN_INTERVAL_MAX`]. A stretch
/// also ends once its measured plain steps, at least [`PLAIN_INTERVAL_MIN`]
/// of them, are slower than drafting by the margin.
#[derive(Clone, Debug)]
pub struct AdaptiveDepth {
    enabled: bool,
    min_drafts: usize,
    max_drafts: usize,
    current: usize,
    serial_ramp: bool,
    alpha: f64,
    /// Discounted cumulative accepted tokens and conditional Bernoulli trials
    /// (`accepted + 1` on rejection, `proposed` on full-chain acceptance). By
    /// Wald's identity `E[accepted] / E[trials] == alpha` unbiasedly at every
    /// truncation depth `k`.
    ewma_acc: f64,
    ewma_trials: f64,
    /// Separate acceptance estimate for neural MTP steps only (excluding
    /// context-copy steps), used by [`ContextCopy`] to decide whether neural
    /// predictions outperform prompt copying.
    mtp_alpha: f64,
    mtp_ewma_acc: f64,
    mtp_ewma_trials: f64,
    /// A slower acceptance estimate over the same steps as `alpha`
    /// ([`LONG_DECAY`]), which must also favour depth 0 before a plain stretch.
    long_alpha: f64,
    long_ewma_acc: f64,
    long_ewma_trials: f64,
    step_ms: Vec<Option<f64>>,
    /// Marginal fractional cost per additional draft token relative to a
    /// 1-draft step, refined online as multiple depths are observed.
    slope: f64,
    steps_since_change: usize,
    zero_streak: usize,
    full_streak: usize,
    /// Whether depth 0 (a plain step without drafts) is one of the choices.
    plain: bool,
    /// Plain steps in the current plain stretch (or in the last one, while
    /// its probe runs), and how many a stretch takes before its probe.
    plain_steps: usize,
    plain_interval: usize,
    /// Drafting steps left in the current probe, during which depth 0 is not
    /// chosen.
    probe_left: usize,
}

impl AdaptiveDepth {
    /// Creates a controller with ceiling `max_drafts`. When `enabled` is false
    /// or `max_drafts <= 1`, [`Self::depth`] stays pinned at `max_drafts.max(1)`.
    pub fn new(max_drafts: usize, enabled: bool) -> Self {
        let max_drafts = max_drafts.max(1);
        let enabled = enabled && max_drafts > 1;
        // Start at 3 for deep ceilings (4..7) so step 0 does not pay a wide
        // verify pass on unknown text; ramp up within 2-3 high-acceptance steps.
        let current = if enabled && max_drafts > 3 { 3 } else { max_drafts };
        Self {
            enabled,
            min_drafts: 1,
            max_drafts,
            current,
            serial_ramp: false,
            alpha: 0.78,
            ewma_acc: 3.12,
            ewma_trials: 4.0,
            mtp_alpha: 0.78,
            mtp_ewma_acc: 3.12,
            mtp_ewma_trials: 4.0,
            long_alpha: 0.78,
            long_ewma_acc: 3.12,
            long_ewma_trials: 4.0,
            step_ms: vec![None; max_drafts + 1],
            slope: 0.12,
            steps_since_change: 0,
            zero_streak: 0,
            full_streak: 0,
            plain: false,
            plain_steps: 0,
            plain_interval: PLAIN_INTERVAL_MIN,
            probe_left: 0,
        }
    }

    /// Lets the controller choose depth 0, a plain step without drafts, where
    /// drafting is expected to emit fewer tokens per second. Only for models
    /// whose `verify` takes such a step and keeps the drafter's context
    /// ([`crate::engine::Speculation::verifies_plain_steps`]); no effect when
    /// the controller is disabled.
    pub fn with_plain_steps(mut self, plain: bool) -> Self {
        self.plain = plain && self.enabled;
        self
    }

    pub(crate) fn with_serial_ramp(mut self, enabled: bool) -> Self {
        self.serial_ramp = enabled && self.enabled && self.max_drafts > 2;
        if self.serial_ramp {
            self.current = 2;
        }
        self
    }

    /// Creates a controller honoring `LILY_ADAPTIVE_DEPTH`.
    pub fn from_env(max_drafts: usize) -> Self {
        Self::new(max_drafts, adaptive_depth_env())
    }

    /// Currently active draft depth (`1..=max_drafts`, or 0 for a plain step
    /// when [`Self::with_plain_steps`] allows it).
    pub fn depth(&self) -> usize {
        self.current
    }

    /// Current per-token acceptance probability estimate (`0.0..=1.0`).
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Current per-token acceptance probability estimate for neural MTP steps
    /// only (`0.0..=1.0`), unaffected by context-copy hits.
    pub fn mtp_alpha(&self) -> f64 {
        self.mtp_alpha
    }

    /// Expected emitted tokens per verify step for `k` drafts at acceptance `alpha`:
    /// `1 + alpha + alpha^2 + ... + alpha^k`.
    pub fn expected_tokens(k: usize, alpha: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        if (1.0 - a).abs() < 1e-6 {
            (k + 1) as f64
        } else {
            (1.0 - a.powi((k + 1) as i32)) / (1.0 - a)
        }
    }

    /// Estimated wall-clock step time (ms) at depth `k`, using the measured
    /// EWMA if available or scaling from the nearest measured drafting depth via
    /// `slope`; depth 0 (a plain step) uses [`Self::plain_ms`] and is infinite
    /// before two drafting depths have been timed.
    pub fn estimated_ms(&self, k: usize) -> f64 {
        if let Some(Some(ms)) = self.step_ms.get(k) {
            return *ms;
        }
        if k == 0 {
            return self.plain_ms().unwrap_or(f64::INFINITY);
        }
        // Find nearest measured drafting depth as anchor (a plain step does not
        // follow the per-draft slope).
        let anchor = self
            .step_ms
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(i, v)| v.map(|ms| (i, ms)))
            .min_by_key(|&(i, _)| i.abs_diff(k));
        match anchor {
            Some((ref_k, ref_ms)) => {
                let ref_factor = 1.0 + self.slope * ref_k.saturating_sub(1) as f64;
                let k_factor = 1.0 + self.slope * k.saturating_sub(1) as f64;
                (ref_ms * (k_factor / ref_factor)).max(0.05)
            }
            None => 1.0 + self.slope * k.saturating_sub(1) as f64,
        }
    }

    /// Estimated plain step time (ms): the measured one, else the line through
    /// the two lowest measured drafting depths continued to depth 0, but no
    /// less than the lower depth's time per verify row (a cold first sample
    /// can tilt the line toward zero). `None` before two drafting depths have
    /// been timed.
    fn plain_ms(&self) -> Option<f64> {
        if let Some(ms) = self.step_ms[0] {
            return Some(ms);
        }
        let mut measured = self
            .step_ms
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(k, v)| v.map(|ms| (k as f64, ms)));
        let (k1, t1) = measured.next()?;
        let (k2, t2) = measured.next()?;
        let per_draft = (t2 - t1) / (k2 - k1);
        Some((t1 - k1 * per_draft).max(t1 / (k1 + 1.0)))
    }

    /// Expected tokens per millisecond at depth `k` (one token per plain step).
    fn expected_tps(&self, k: usize) -> f64 {
        self.expected_tps_at(k, self.alpha)
    }

    /// Expected tokens per millisecond at depth `k` for acceptance `alpha`.
    fn expected_tps_at(&self, k: usize, alpha: f64) -> f64 {
        Self::expected_tokens(k, alpha) / self.estimated_ms(k)
    }

    /// The best expected tokens per millisecond of any drafting depth under
    /// either acceptance estimate.
    fn drafting_tps(&self) -> f64 {
        (self.min_drafts..=self.max_drafts)
            .flat_map(|k| {
                [self.expected_tps(k), self.expected_tps_at(k, self.long_alpha)]
            })
            .fold(0.0, f64::max)
    }

    /// Records one completed speculative step (`proposed` drafts verified,
    /// `accepted` confirmed, taking `step_ms` milliseconds) and returns the
    /// draft depth to request for the next step.
    pub fn observe(&mut self, proposed: usize, accepted: usize, step_ms: f64) -> usize {
        self.observe_step(proposed, accepted, step_ms, false)
    }

    /// Resets adaptive depth, latency, and acceptance EWMAs to a clean baseline
    /// when a hybrid session hands off from a self-gating drafter (DFlash2) to
    /// an adaptive-depth drafter (MTP) so a DFlash2 low-acceptance stretch does
    /// not bias MTP's initial probe depth.
    pub fn reset_for_drafter_switch(&mut self) {
        *self = Self::new(self.max_drafts, self.enabled)
            .with_plain_steps(self.plain)
            .with_serial_ramp(self.serial_ramp);
    }

    /// Updates only the per-token acceptance estimates (`alpha`, its slower
    /// twin and `mtp_alpha`) for [`ContextCopy`] without mutating adaptive
    /// depth or latency state
    /// (used while a self-gating drafter such as DFlash2 manages verify depth).
    pub fn observe_alpha_only(
        &mut self,
        proposed: usize,
        accepted: usize,
        from_copy: bool,
    ) {
        if proposed == 0 {
            return;
        }
        self.update_acceptance(proposed, accepted, from_copy);
    }

    /// Updates the acceptance estimates for one step of `proposed` drafts with
    /// `accepted` confirmed and returns both clamped to `max_drafts`.
    fn update_acceptance(
        &mut self,
        proposed: usize,
        accepted: usize,
        from_copy: bool,
    ) -> (usize, usize) {
        let proposed_clamped = proposed.min(self.max_drafts);
        let accepted = accepted.min(proposed_clamped);
        // Exact truncated-geometric MLE (Wald's identity): every conditionally
        // tested position is an independent Bernoulli(alpha) trial (`accepted +
        // 1` trials on a rejection, `proposed_clamped` trials on a full-chain
        // acceptance), so `ewma_acc / ewma_trials` converges unbiasedly to true
        // `alpha` at any k.
        let trials = if accepted < proposed_clamped {
            (accepted + 1) as f64
        } else {
            proposed_clamped as f64
        };
        const DECAY: f64 = 0.84;
        self.ewma_acc = DECAY * self.ewma_acc + accepted as f64;
        self.ewma_trials = DECAY * self.ewma_trials + trials;
        self.alpha = (self.ewma_acc / self.ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        self.long_ewma_acc = LONG_DECAY * self.long_ewma_acc + accepted as f64;
        self.long_ewma_trials = LONG_DECAY * self.long_ewma_trials + trials;
        self.long_alpha =
            (self.long_ewma_acc / self.long_ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        if !from_copy {
            self.mtp_ewma_acc = DECAY * self.mtp_ewma_acc + accepted as f64;
            self.mtp_ewma_trials = DECAY * self.mtp_ewma_trials + trials;
            self.mtp_alpha =
                (self.mtp_ewma_acc / self.mtp_ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        }
        (proposed_clamped, accepted)
    }

    /// Folds one step time into the EWMA of depth `k` (ignoring outliers above
    /// 4x the estimate).
    fn record_ms(&mut self, k: usize, step_ms: f64) {
        if step_ms.is_finite() && step_ms > 0.01 {
            let slot = &mut self.step_ms[k];
            match slot {
                Some(prev) => {
                    let clamped = step_ms.min(*prev * 4.0);
                    *prev = 0.75 * *prev + 0.25 * clamped;
                }
                None => *slot = Some(step_ms),
            }
        }
    }

    /// Like [`Self::observe`], distinguishing context-copy steps (`from_copy`)
    /// from neural MTP steps: copy steps still update overall acceptance,
    /// latency estimates and depth scaling (so sustained verbatim copies climb
    /// to `max_drafts`), while leaving [`Self::mtp_alpha`] unpolluted.
    pub fn observe_step(
        &mut self,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) -> usize {
        if proposed == 0 {
            if self.plain && self.current == 0 {
                self.observe_plain(step_ms);
            }
            return self.current;
        }
        // 1. Update per-token geometric acceptance.
        let (proposed_clamped, accepted) =
            self.update_acceptance(proposed, accepted, from_copy);

        if !self.enabled {
            return self.current;
        }

        // 2. Update per-depth step latency EWMA (ignoring outliers > 4x anchor).
        if step_ms.is_finite() && step_ms > 0.01 {
            self.record_ms(proposed_clamped, step_ms);
            self.update_slope();
        }

        // 3. Track streaks for fast step-down and upward exploration.
        self.steps_since_change += 1;
        if self.probe_left > 0 {
            self.probe_left -= 1;
        }
        if accepted == 0 {
            self.zero_streak += 1;
            self.full_streak = 0;
        } else if accepted == proposed_clamped && proposed_clamped == self.current {
            self.full_streak += 1;
            self.zero_streak = 0;
        } else {
            self.zero_streak = 0;
            self.full_streak = 0;
        }

        // Serial MTP pays an indirect launch chain even when confidence
        // cuts it short. Judge the proposals actually verified, since
        // the chain prepared in parallel may already be longer.
        if self.serial_ramp && self.current > 2 && accepted < proposed_clamped {
            self.current = 2;
            self.steps_since_change = 0;
            return self.current;
        }

        // Fast downward protection when high-entropy text causes back-to-back misses.
        if self.zero_streak >= 2 && self.current > self.min_drafts {
            self.current = (self.current / 2).max(self.min_drafts);
            self.steps_since_change = 0;
            self.zero_streak = 0;
            return self.current;
        }

        // Probe one step deeper when the current chain saturates repeatedly and
        // higher depths have not yet been timed.
        if self.full_streak >= 3 && self.current < self.max_drafts {
            let next_k = (self.current + 1).min(self.max_drafts);
            let cur_tps = Self::expected_tokens(self.current, self.alpha)
                / self.estimated_ms(self.current);
            let next_tps =
                Self::expected_tokens(next_k, self.alpha) / self.estimated_ms(next_k);
            if self.step_ms[next_k].is_none() || next_tps >= cur_tps * 0.99 {
                self.current = next_k;
                self.steps_since_change = 0;
                self.full_streak = 0;
                return self.current;
            }
        }

        // Cooldown keeps VerifyAhead command-buffer caching hot.
        if self.steps_since_change < 2 {
            return self.current;
        }

        // 4. Pick the depth maximizing expected tokens per second. Depth 0, when
        // plain steps are allowed and no probe is running, must beat every
        // drafting depth by the same 2% margin under both acceptance estimates.
        let mut best_k = self.current;
        let cur_tps = self.expected_tps(self.current);
        let mut best_tps = cur_tps;
        for k in self.min_drafts..=self.max_drafts {
            let tps = self.expected_tps(k);
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        if self.plain && self.probe_left == 0 {
            let plain_tps = self.expected_tps(0);
            if plain_tps > best_tps.max(self.drafting_tps()) * 1.02 {
                best_tps = plain_tps;
                best_k = 0;
            }
        }
        if self.serial_ramp
            && best_k > 2
            && best_k > self.current
            && self.full_streak < 2
        {
            return self.current;
        }
        // Require a 2% expected-TPS margin to avoid oscillating between neighbors.
        if best_k != self.current && best_tps > cur_tps * 1.02 {
            // Move at most +2 upward per transition so unmeasured wide passes are
            // approached smoothly; step down immediately to the optimal depth.
            self.current = if best_k > self.current {
                best_k.min(self.current + 2)
            } else {
                best_k
            };
            self.steps_since_change = 0;
            if self.current == 0 {
                self.plain_steps = 0;
            }
        }
        // A probe that ends drafting, at its own depth or another, ends the
        // plain stretch.
        if self.plain
            && self.probe_left == 0
            && self.plain_steps > 0
            && self.current != 0
        {
            self.plain_steps = 0;
            self.plain_interval = PLAIN_INTERVAL_MIN;
        }
        self.current
    }

    /// One plain step at depth 0: times it and starts a probe after the
    /// interval, or once at least [`PLAIN_INTERVAL_MIN`] measured plain steps
    /// make drafting faster by the margin after all (one slow first step must
    /// not end plain steps for the rest of the request).
    fn observe_plain(&mut self, step_ms: f64) {
        self.record_ms(0, step_ms);
        self.plain_steps += 1;
        let slower = self.plain_steps >= PLAIN_INTERVAL_MIN
            && self.drafting_tps() > self.expected_tps(0) * 1.02;
        if slower {
            self.plain_interval = PLAIN_INTERVAL_MIN;
        } else if self.plain_steps < self.plain_interval {
            return;
        } else {
            self.plain_interval = (self.plain_interval * 2).min(PLAIN_INTERVAL_MAX);
        }
        self.current = self.min_drafts;
        self.probe_left = PROBE_STEPS;
        self.steps_since_change = 0;
        self.zero_streak = 0;
        self.full_streak = 0;
        // Let the probe's own steps decide: keep the frozen estimates' value
        // but only a weight of `PROBE_PRIOR_TRIALS` trials.
        for (acc, trials) in [
            (&mut self.ewma_acc, &mut self.ewma_trials),
            (&mut self.mtp_ewma_acc, &mut self.mtp_ewma_trials),
        ] {
            if *trials > PROBE_PRIOR_TRIALS {
                *acc *= PROBE_PRIOR_TRIALS / *trials;
                *trials = PROBE_PRIOR_TRIALS;
            }
        }
    }

    fn update_slope(&mut self) {
        let mut lo: Option<(usize, f64)> = None;
        let mut hi: Option<(usize, f64)> = None;
        for (k, v) in self.step_ms.iter().enumerate().skip(1) {
            if let Some(ms) = *v {
                if lo.is_none() {
                    lo = Some((k, ms));
                }
                hi = Some((k, ms));
            }
        }
        if let (Some((k1, t1)), Some((k2, t2))) = (lo, hi)
            && k2 > k1
            && t1 > 0.05
        {
            // Solve (t2 / t1) = (1 + s*(k2 - 1)) / (1 + s*(k1 - 1)) for s.
            let ratio = t2 / t1;
            let num = ratio - 1.0;
            let den = (k2 - 1) as f64 - ratio * (k1 - 1) as f64;
            if den > 1e-4 {
                let s = (num / den).clamp(0.02, 0.60);
                self.slope = 0.70 * self.slope + 0.30 * s;
            }
        }
    }
}

use std::collections::HashMap;

/// Zero-compute n-gram suffix drafter over the prompt and generated tokens.
///
/// Combines two lookup mechanisms:
/// 1. **Longest-suffix lookup** (exact 3-gram bucketed index over up to 32
///    most-recent occurrences, scanning backward up to 64 tokens): activates at
///    `>= 12`-token exact matches, proposing up to 7 tokens (narrow) or up to
///    15 tokens (`MAX_COPY`) on wide-window targets once a full 64-token match
///    is confirmed verbatim. Works for both greedy and exact Leviathan–Chen
///    sampled (`T > 0`) decoding via point-mass draft distributions.
/// 2. **Short 4-gram/3-gram extension** (open-addressed two-slot hash tables):
///    used in greedy mode when no >=12-token suffix match exists, extending
///    agreed MTP prefixes without overwriting strong neural predictions.
pub struct ContextCopy {
    enabled: bool,
    wide_window: bool,
    history: Vec<u32>,
    /// Two most recent 1-based end positions `[latest, previous]` per hash bucket.
    table4: Vec<[u32; 2]>,
    table3: Vec<[u32; 2]>,
    /// Recent end indices (0-based) per packed 3-gram key, capped per bucket.
    buckets3: HashMap<u64, Vec<u32>>,
    prev_full_copy: bool,
    miss_streak: usize,
    cooldown: usize,
    copy_alpha: f64,
    copy_steps: usize,
}

const TABLE_SIZE: usize = 1 << 16;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const MAX_HISTORY: usize = 131_072;
/// Minimum exact backward suffix match length to override MTP with a copy.
pub const SUFFIX_ENTER_MATCH: usize = 12;
/// Maximum backward suffix scan length; hitting it unlocks wide 15-token copies.
pub const SUFFIX_MAX_MATCH: usize = 64;
/// Maximum recent candidate occurrences checked per 3-gram.
const SUFFIX_CANDIDATES: usize = 32;
/// Maximum stored end indices per 3-gram bucket (keeps memory bounded).
const BUCKET_CAP: usize = 64;
/// Standard suffix-copy burst length (fits in an 8-row verify window).
pub const NARROW_COPY: usize = 7;
/// Wide verbatim copy burst length (fits in a 16-row verify window).
pub const MAX_COPY: usize = 15;
const MIN_COPY: usize = 2;

#[inline]
fn key3(a: u32, b: u32, c: u32) -> u64 {
    const MASK: u64 = (1u64 << 21) - 1;
    (((a as u64) & MASK) << 42) | (((b as u64) & MASK) << 21) | ((c as u64) & MASK)
}

#[inline]
fn hash3(a: u32, b: u32, c: u32) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 32)) as usize) & TABLE_MASK
}

#[inline]
fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= (d as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    ((h ^ (h >> 32)) as usize) & TABLE_MASK
}

impl ContextCopy {
    /// Creates an empty context-copy index (narrow window). When `enabled` is
    /// false, tables are not allocated and all operations are cheap no-ops.
    pub fn new(enabled: bool) -> Self {
        Self::with_wide_window(enabled, false)
    }

    /// Creates an empty context-copy index, optionally enabling 15-token wide
    /// verbatim copy windows (`MAX_COPY`) for targets with 16-row verify passes.
    pub fn with_wide_window(enabled: bool, wide_window: bool) -> Self {
        if !enabled {
            return Self {
                enabled: false,
                wide_window: false,
                history: Vec::new(),
                table4: Vec::new(),
                table3: Vec::new(),
                buckets3: HashMap::new(),
                prev_full_copy: false,
                miss_streak: 0,
                cooldown: 0,
                copy_alpha: 0.80,
                copy_steps: 0,
            };
        }
        Self {
            wide_window,
            table4: vec![[0, 0]; TABLE_SIZE],
            table3: vec![[0, 0]; TABLE_SIZE],
            ..Self::suffix_only()
        }
    }

    /// Shared verification only proposes exact suffixes. Omit the two
    /// short-match tables and their per-token writes, saving 1 MiB per request.
    pub(crate) fn suffix_only() -> Self {
        Self {
            enabled: true,
            wide_window: false,
            history: Vec::with_capacity(4096),
            table4: Vec::new(),
            table3: Vec::new(),
            buckets3: HashMap::with_capacity(4096),
            prev_full_copy: false,
            miss_streak: 0,
            cooldown: 0,
            copy_alpha: 0.80,
            copy_steps: 0,
        }
    }

    /// Creates an index honoring `LILY_CONTEXT_COPY`.
    pub fn from_env() -> Self {
        Self::new(context_copy_env())
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// True when the drafter is locked onto a wide verbatim suffix streak so
    /// the caller can skip neural MTP chaining (`next_k = 0`) on the next step.
    pub fn in_verbatim_streak(&self) -> bool {
        self.enabled && self.wide_window && self.prev_full_copy && self.cooldown == 0
    }

    /// Index the new suffixes and any short matches needed by greedy drafting.
    pub fn ingest(&mut self, tokens: &[u32]) {
        if !self.enabled || tokens.is_empty() {
            return;
        }
        // Keep only the trailing MAX_HISTORY window when seeding very long prompts.
        let slice = if tokens.len() > MAX_HISTORY {
            &tokens[tokens.len() - MAX_HISTORY..]
        } else {
            tokens
        };
        let mut start = self.history.len();
        if start + slice.len() > 2 * MAX_HISTORY {
            let keep = MAX_HISTORY.saturating_sub(slice.len());
            self.history.drain(..start.saturating_sub(keep));
            // Rebuild the retained prefix and the appended tokens together.
            self.table3.fill([0, 0]);
            self.table4.fill([0, 0]);
            self.buckets3.clear();
            start = 0;
        }
        self.history.extend_from_slice(slice);
        // Choose the index once per chunk to keep this check out of the token loop.
        if self.table3.is_empty() {
            for end in start..self.history.len() {
                self.index_at::<false>(end);
            }
        } else {
            for end in start..self.history.len() {
                self.index_at::<true>(end);
            }
        }
    }

    #[inline]
    fn index_at<const SHORT: bool>(&mut self, end: usize) {
        let pos1 = (end + 1) as u32;
        if end >= 2 {
            let (a, b, c) =
                (self.history[end - 2], self.history[end - 1], self.history[end]);
            if SHORT {
                let slot = &mut self.table3[hash3(a, b, c)];
                if slot[0] != pos1 {
                    slot[1] = slot[0];
                    slot[0] = pos1;
                }
            }
            let entry = self.buckets3.entry(key3(a, b, c)).or_default();
            if entry.last().copied() != Some(end as u32) {
                if entry.len() >= BUCKET_CAP {
                    entry.drain(..BUCKET_CAP / 2);
                }
                entry.push(end as u32);
            }
        }
        if SHORT && end >= 3 {
            let b = hash4(
                self.history[end - 3],
                self.history[end - 2],
                self.history[end - 1],
                self.history[end],
            );
            let slot = &mut self.table4[b];
            if slot[0] != pos1 {
                slot[1] = slot[0];
                slot[0] = pos1;
            }
        }
    }

    /// Finds the longest exact earlier match (up to [`SUFFIX_MAX_MATCH`] = 64
    /// tokens, scanning up to 32 recent 3-gram occurrences) of the current
    /// history tail. Returns continuation tokens + match length when the match
    /// reaches [`SUFFIX_ENTER_MATCH`] (12 tokens).
    ///
    /// Proposes up to `wide_limit.min(NARROW_COPY)` (7) tokens normally, or
    /// `wide_limit.min(MAX_COPY)` (15) tokens when `wide_window` is enabled,
    /// the previous copy was accepted whole, and the match spans all 64 tokens.
    pub fn propose_suffix(&self, wide_limit: usize) -> Option<(Vec<u32>, usize)> {
        if !self.enabled || self.cooldown > 0 || wide_limit < MIN_COPY {
            return None;
        }
        let n = self.history.len();
        if n <= SUFFIX_ENTER_MATCH {
            return None;
        }
        let tail = n - 1;
        let k =
            key3(self.history[tail - 2], self.history[tail - 1], self.history[tail]);
        let candidates = self.buckets3.get(&k)?;
        let mut best_end: Option<usize> = None;
        let mut best_len = 0usize;
        let mut checked = 0usize;
        for &end_u32 in candidates.iter().rev() {
            let end = end_u32 as usize;
            if end >= tail || end < 2 {
                continue;
            }
            if checked >= SUFFIX_CANDIDATES {
                break;
            }
            checked += 1;
            if self.history[end] != self.history[tail]
                || self.history[end - 1] != self.history[tail - 1]
                || self.history[end - 2] != self.history[tail - 2]
            {
                continue;
            }
            let cap = SUFFIX_MAX_MATCH.min(end + 1);
            let mut len = 3usize;
            while len < cap && self.history[end - len] == self.history[tail - len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_end = Some(end);
                if len == SUFFIX_MAX_MATCH {
                    break;
                }
            }
        }
        if best_len < SUFFIX_ENTER_MATCH {
            return None;
        }
        let end = best_end?;
        let verbatim =
            self.wide_window && self.prev_full_copy && best_len == SUFFIX_MAX_MATCH;
        let take = if verbatim {
            wide_limit.min(MAX_COPY)
        } else {
            wide_limit.min(NARROW_COPY)
        };
        let avail = n - (end + 1);
        let len = take.min(avail);
        if len < MIN_COPY {
            return None;
        }
        Some((self.history[end + 1..end + 1 + len].to_vec(), best_len))
    }

    /// Looks up the most recent earlier match of the current trailing 4-gram
    /// (falling back to 3-gram when `allow_trigram` is true) and returns up to
    /// `max_len` continuation tokens along with the matched n-gram order (4 or 3).
    pub fn propose(
        &self,
        max_len: usize,
        allow_trigram: bool,
    ) -> Option<(Vec<u32>, usize)> {
        if self.table3.is_empty() || self.cooldown > 0 || max_len == 0 {
            return None;
        }
        let n = self.history.len();
        if n >= 4 {
            let b = hash4(
                self.history[n - 4],
                self.history[n - 3],
                self.history[n - 2],
                self.history[n - 1],
            );
            for &pos1 in &self.table4[b] {
                let m = pos1 as usize;
                // pos1 is 1-based end index; require strictly earlier than n - 1
                // and at least 1 token following it.
                if m < 4 || m >= n {
                    continue;
                }
                let end = m - 1;
                if self.history[end - 3..=end] == self.history[n - 4..n] {
                    return Some((self.copy_span(end + 1, n, max_len), 4));
                }
            }
        }
        if allow_trigram && n >= 3 {
            let b =
                hash3(self.history[n - 3], self.history[n - 2], self.history[n - 1]);
            for &pos1 in &self.table3[b] {
                let m = pos1 as usize;
                if m < 3 || m >= n {
                    continue;
                }
                let end = m - 1;
                if self.history[end - 2..=end] == self.history[n - 3..n] {
                    return Some((self.copy_span(end + 1, n, max_len), 3));
                }
            }
        }
        None
    }

    fn copy_span(&self, start: usize, n: usize, max_len: usize) -> Vec<u32> {
        let period = n - start;
        let mut out = Vec::with_capacity(max_len);
        for i in 0..max_len {
            let idx = start + (i % period);
            out.push(self.history[idx]);
        }
        out
    }

    /// Combines MTP head proposals with a context-copy match (greedy mode),
    /// defaulting to `mtp_alpha = 0.0` (unconditional 4-gram override when
    /// `copy` agrees on slot 0).
    pub fn merge_greedy(&self, mtp: &[u32], max_len: usize) -> (Vec<u32>, bool) {
        self.merge_greedy_with_alpha(mtp, max_len, 0.0)
    }

    /// Combines neural MTP head proposals with a zero-compute context-copy
    /// match (greedy mode), respecting the live MTP acceptance rate `mtp_alpha`:
    ///
    /// - Always fills when `mtp` is empty (4-gram match).
    /// - Always extends when `copy` agrees with every token in `mtp` and
    ///   extends past `mtp.len()` (zero neural predictions overwritten).
    /// - Only overrides `mtp[1..]` with `copy[1..]` (on a 4-gram match that
    ///   agrees on `mtp[0]`) when the MTP head is weak (`mtp_alpha < 0.65`) or
    ///   copy drafting has empirically outperformed MTP (`copy_alpha > mtp_alpha + 0.05`).
    pub fn merge_greedy_with_alpha(
        &self,
        mtp: &[u32],
        max_len: usize,
        mtp_alpha: f64,
    ) -> (Vec<u32>, bool) {
        self.merge_with_alpha(mtp, max_len, max_len, mtp_alpha, true)
    }

    /// Combines neural MTP head proposals with `ContextCopy` for both greedy
    /// and sampled (`T > 0`) decoding:
    ///
    /// - First checks [`Self::propose_suffix`] for an exact `>= 12`-token
    ///   earlier suffix match (up to `wide_limit`, 7 narrow / 15 wide verbatim),
    ///   which replaces MTP for both greedy and sampled requests.
    /// - Otherwise, when `allow_short_greedy` is true, applies the short
    ///   4-gram/3-gram greedy extension logic without overwriting strong MTP
    ///   heads (`mtp_alpha >= 0.65`).
    pub fn merge_with_alpha(
        &self,
        mtp: &[u32],
        mtp_limit: usize,
        wide_limit: usize,
        mtp_alpha: f64,
        allow_short_greedy: bool,
    ) -> (Vec<u32>, bool) {
        let mtp_capped = &mtp[..mtp.len().min(mtp_limit)];
        if !self.enabled || self.cooldown > 0 || (mtp_limit == 0 && wide_limit == 0) {
            return (mtp_capped.to_vec(), false);
        }
        if let Some((suffix_copy, _match_len)) = self.propose_suffix(wide_limit) {
            return (suffix_copy, true);
        }
        if !allow_short_greedy || mtp_limit == 0 {
            return (mtp_capped.to_vec(), false);
        }
        let Some((copy, order)) = self.propose(mtp_limit, true) else {
            return (mtp_capped.to_vec(), false);
        };
        if copy.is_empty() {
            return (mtp_capped.to_vec(), false);
        }
        let full_prefix_agrees = !mtp_capped.is_empty()
            && copy.len() > mtp_capped.len()
            && copy.starts_with(mtp_capped);
        if full_prefix_agrees {
            return (copy, true);
        }
        if mtp_capped.is_empty() && order == 4 {
            return (copy, true);
        }
        let weak_mtp = mtp_alpha < 0.65
            || (self.copy_steps >= 2 && self.copy_alpha > mtp_alpha + 0.05);
        if weak_mtp && order == 4 {
            let agrees0 = mtp_capped.first().is_some_and(|&t| t == copy[0]);
            if agrees0 || (copy.len() >= 2 && copy.len() > mtp_capped.len()) {
                return (copy, true);
            }
        }
        (mtp_capped.to_vec(), false)
    }

    /// Records the verify outcome so spurious matches cool down cleanly.
    pub fn note_outcome(&mut self, used_copy: bool, accepted: usize) {
        self.note_outcome_with_mtp(used_copy, accepted.max(1), accepted, 0.0);
    }

    /// Like [`Self::note_outcome`], tracking full verbatim copy acceptance to
    /// unlock 15-token wide copies and cooling down after repeated misses.
    pub fn note_outcome_with_mtp(
        &mut self,
        used_copy: bool,
        drafted: usize,
        accepted: usize,
        mtp_alpha: f64,
    ) {
        if !self.enabled {
            return;
        }
        self.prev_full_copy =
            used_copy && drafted >= NARROW_COPY && accepted == drafted;
        if used_copy {
            // When only the pending input fit, no copy was tested.
            if drafted == 0 {
                return;
            }
            let obs = (accepted as f64 / drafted as f64).clamp(0.0, 1.0);
            self.copy_alpha = 0.70 * self.copy_alpha + 0.30 * obs;
            self.copy_steps += 1;
            if accepted == 0 {
                self.miss_streak += 1;
                if self.miss_streak >= 2 {
                    self.cooldown = 4;
                    self.miss_streak = 0;
                }
            } else {
                self.miss_streak = 0;
                if self.copy_steps >= 3
                    && !self.prev_full_copy
                    && mtp_alpha > 0.0
                    && self.copy_alpha + 0.12 < mtp_alpha
                {
                    self.cooldown = 8;
                    self.copy_steps = 0;
                }
            }
        } else if self.cooldown > 0 {
            self.cooldown -= 1;
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/spec_control.rs"]
mod tests;
