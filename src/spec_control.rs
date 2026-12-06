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
//! - [`ContextCopy`] maintains a compact two-way rolling 3-gram/4-gram suffix
//!   table over the prompt and generated tokens, proposing verbatim
//!   continuations on edit-heavy or repetitive turns at zero GPU draft cost.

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
#[derive(Clone, Debug)]
pub struct AdaptiveDepth {
    enabled: bool,
    min_drafts: usize,
    max_drafts: usize,
    current: usize,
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
    step_ms: Vec<Option<f64>>,
    /// Marginal fractional cost per additional draft token relative to a
    /// 1-draft step, refined online as multiple depths are observed.
    slope: f64,
    steps_since_change: usize,
    zero_streak: usize,
    full_streak: usize,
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
            alpha: 0.78,
            ewma_acc: 3.12,
            ewma_trials: 4.0,
            mtp_alpha: 0.78,
            mtp_ewma_acc: 3.12,
            mtp_ewma_trials: 4.0,
            step_ms: vec![None; max_drafts + 1],
            slope: 0.12,
            steps_since_change: 0,
            zero_streak: 0,
            full_streak: 0,
        }
    }

    /// Creates a controller honoring `LILY_ADAPTIVE_DEPTH`.
    pub fn from_env(max_drafts: usize) -> Self {
        Self::new(max_drafts, adaptive_depth_env())
    }

    /// Currently active draft depth (`1..=max_drafts`).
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
    /// EWMA if available or scaling from the nearest measured depth via `slope`.
    pub fn estimated_ms(&self, k: usize) -> f64 {
        if let Some(Some(ms)) = self.step_ms.get(k) {
            return *ms;
        }
        // Find nearest measured depth as anchor.
        let anchor = self
            .step_ms
            .iter()
            .enumerate()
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

    /// Records one completed speculative step (`proposed` drafts verified,
    /// `accepted` confirmed, taking `step_ms` milliseconds) and returns the
    /// draft depth to request for the next step.
    pub fn observe(&mut self, proposed: usize, accepted: usize, step_ms: f64) -> usize {
        self.observe_step(proposed, accepted, step_ms, false)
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
            return self.current;
        }
        let proposed_clamped = proposed.min(self.max_drafts);
        let accepted = accepted.min(proposed_clamped);

        // 1. Update per-token geometric acceptance via exact truncated-geometric
        // MLE (Wald's identity): every conditionally tested position is an
        // independent Bernoulli(alpha) trial (`accepted + 1` trials on a
        // rejection, `proposed_clamped` trials on a full-chain acceptance), so
        // `ewma_acc / ewma_trials` converges unbiasedly to true `alpha` at any k.
        let trials = if accepted < proposed_clamped {
            (accepted + 1) as f64
        } else {
            proposed_clamped as f64
        };
        const DECAY: f64 = 0.84;
        self.ewma_acc = DECAY * self.ewma_acc + accepted as f64;
        self.ewma_trials = DECAY * self.ewma_trials + trials;
        self.alpha = (self.ewma_acc / self.ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        if !from_copy {
            self.mtp_ewma_acc = DECAY * self.mtp_ewma_acc + accepted as f64;
            self.mtp_ewma_trials = DECAY * self.mtp_ewma_trials + trials;
            self.mtp_alpha =
                (self.mtp_ewma_acc / self.mtp_ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        }

        if !self.enabled {
            return self.current;
        }

        // 2. Update per-depth step latency EWMA (ignoring outliers > 4x anchor).
        if step_ms.is_finite() && step_ms > 0.01 {
            let slot = &mut self.step_ms[proposed_clamped];
            match slot {
                Some(prev) => {
                    let clamped = step_ms.min(*prev * 4.0);
                    *prev = 0.75 * *prev + 0.25 * clamped;
                }
                None => *slot = Some(step_ms),
            }
            self.update_slope();
        }

        // 3. Track streaks for fast step-down and upward exploration.
        self.steps_since_change += 1;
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

        // 4. Pick the depth maximizing expected tokens per second.
        let mut best_k = self.current;
        let cur_tps = Self::expected_tokens(self.current, self.alpha)
            / self.estimated_ms(self.current);
        let mut best_tps = cur_tps;
        for k in self.min_drafts..=self.max_drafts {
            let tps = Self::expected_tokens(k, self.alpha) / self.estimated_ms(k);
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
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
        }
        self.current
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

/// Zero-compute n-gram suffix drafter over the prompt and generated tokens.
///
/// Uses fixed-size two-slot open-addressed tables for 4-grams and 3-grams so
/// lookups are O(1) with zero per-step allocations and never match the current
/// suffix against itself. Every candidate match is verified by exact token
/// comparison before proposing continuations.
pub struct ContextCopy {
    enabled: bool,
    history: Vec<u32>,
    /// Two most recent 1-based end positions `[latest, previous]` per hash bucket.
    table4: Vec<[u32; 2]>,
    table3: Vec<[u32; 2]>,
    miss_streak: usize,
    cooldown: usize,
    copy_alpha: f64,
    copy_steps: usize,
}

const TABLE_SIZE: usize = 1 << 16;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const MAX_HISTORY: usize = 65_536;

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
    /// Creates an empty context-copy index. When `enabled` is false, tables are
    /// not allocated and all operations are cheap no-ops.
    pub fn new(enabled: bool) -> Self {
        if !enabled {
            return Self {
                enabled: false,
                history: Vec::new(),
                table4: Vec::new(),
                table3: Vec::new(),
                miss_streak: 0,
                cooldown: 0,
                copy_alpha: 0.80,
                copy_steps: 0,
            };
        }
        Self {
            enabled: true,
            history: Vec::with_capacity(4096),
            table4: vec![[0, 0]; TABLE_SIZE],
            table3: vec![[0, 0]; TABLE_SIZE],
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

    /// Appends `tokens` to the history window and indexes every new 3-gram and
    /// 4-gram.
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
        if self.history.len() + slice.len() > 2 * MAX_HISTORY {
            let keep = MAX_HISTORY.saturating_sub(slice.len());
            let drain = self.history.len().saturating_sub(keep);
            self.history.drain(..drain);
            self.rebuild_tables();
        }
        let start = self.history.len();
        self.history.extend_from_slice(slice);
        for end in start..self.history.len() {
            self.index_at(end);
        }
    }

    fn rebuild_tables(&mut self) {
        self.table3.fill([0, 0]);
        self.table4.fill([0, 0]);
        for end in 0..self.history.len() {
            self.index_at(end);
        }
    }

    #[inline]
    fn index_at(&mut self, end: usize) {
        let pos1 = (end + 1) as u32;
        if end >= 2 {
            let b =
                hash3(self.history[end - 2], self.history[end - 1], self.history[end]);
            let slot = &mut self.table3[b];
            if slot[0] != pos1 {
                slot[1] = slot[0];
                slot[0] = pos1;
            }
        }
        if end >= 3 {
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

    /// Looks up the most recent earlier match of the current trailing 4-gram
    /// (falling back to 3-gram when `allow_trigram` is true) and returns up to
    /// `max_len` continuation tokens along with the matched n-gram order (4 or 3).
    pub fn propose(
        &self,
        max_len: usize,
        allow_trigram: bool,
    ) -> Option<(Vec<u32>, usize)> {
        if !self.enabled || self.cooldown > 0 || max_len == 0 {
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
        if !self.enabled || self.cooldown > 0 || max_len == 0 {
            return (mtp.iter().copied().take(max_len).collect(), false);
        }
        let Some((copy, order)) = self.propose(max_len, true) else {
            return (mtp.iter().copied().take(max_len).collect(), false);
        };
        if copy.is_empty() {
            return (mtp.iter().copied().take(max_len).collect(), false);
        }
        let mtp_capped = &mtp[..mtp.len().min(max_len)];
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

    /// Like [`Self::note_outcome`], comparing live copy acceptance against the
    /// neural MTP head's acceptance EWMA (`mtp_alpha`): when a strong MTP head
    /// outperforms blind prompt copying (e.g. symbol renames during edits),
    /// backs off cleanly so copy drafting never regresses strong MTP heads.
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
        if used_copy {
            let obs = if drafted > 0 {
                (accepted as f64 / drafted as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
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
