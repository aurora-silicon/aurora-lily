//! Dynamic speculative decoding control: shared environment parsing,
//! cost-aware adaptive draft budgeting, acceptance tracking, draft policies,
//! hybrid DFlash2/MTP switching, confidence gating, and zero-compute n-gram
//! context-copy suffix drafting.
//!
//! - [`AcceptanceTracker`] tracks the truncated-geometric Wald-identity
//!   acceptance EWMA (`alpha`, a slower twin `long_alpha`, and neural-only
//!   `mtp_alpha`).
//! - [`AdaptiveDepth`] (aliased as [`AdaptiveDraftBudget`]) models expected
//!   tokens per second across depths `1..=max_drafts` (and optionally depth 0)
//!   using [`AcceptanceTracker`] and online per-depth step wall-clock timings.
//! - [`DraftPolicy`] summarizes the active drafting strategy (none, MTP,
//!   DFlash2, hybrid, or context-copy) without duplicating flags per model.
//! - [`HybridDrafter`] performs reactive switching between sliding-window
//!   DFlash2 and full-context MTP with hysteresis cooldown.
//! - [`ContextCopy`] maintains a compact two-way rolling 3-gram/4-gram suffix
//!   table over the prompt and generated tokens. It proposes copies and
//!   repeated one-token edits at zero GPU draft cost, and reads tool output
//!   through its JSON escapes and line numbers ([`TextCodec`]).

use std::cell::Cell;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Shared environment parsing
// ---------------------------------------------------------------------------

/// Parses a boolean env var that defaults to `true` when unset. Values `"0"`,
/// `"off"`, and `"false"` (case-insensitive for the common spellings) disable it.
pub fn parse_env_bool_default_on(name: &str) -> bool {
    !std::env::var(name)
        .is_ok_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "OFF" | "FALSE"))
}

/// Whether dynamic adaptive depth is enabled by environment (`LILY_ADAPTIVE_DEPTH`).
/// Enabled by default; set `LILY_ADAPTIVE_DEPTH=0` (or `off`/`false`) for fixed depth.
pub fn adaptive_depth_env() -> bool {
    parse_env_bool_default_on("LILY_ADAPTIVE_DEPTH")
}

/// Whether context-copy n-gram suffix drafting is enabled by environment
/// (`LILY_CONTEXT_COPY`). Enabled by default; set `LILY_CONTEXT_COPY=0` to disable.
pub fn context_copy_env() -> bool {
    parse_env_bool_default_on("LILY_CONTEXT_COPY")
}

/// Optional ceiling override for wide `ContextCopy` bursts
/// (`LILY_CONTEXT_COPY_MAX`). Defaults to [`CONTEXT_COPY_WIDE_MAX`].
pub fn context_copy_max_env() -> usize {
    std::env::var("LILY_CONTEXT_COPY_MAX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map_or(CONTEXT_COPY_WIDE_MAX, |v| v.clamp(MIN_COPY, CONTEXT_COPY_WIDE_MAX))
}

/// Whether draft confidence gating is enabled by environment (`LILY_DRAFT_GATE`).
/// Enabled by default; set `LILY_DRAFT_GATE=0` to verify every proposal.
pub fn draft_gate_env() -> bool {
    std::env::var("LILY_DRAFT_GATE").map_or(true, |v| v != "0")
}

/// Whether hybrid DFlash2/MTP fallback is enabled (`LILY_DFLASH2_HYBRID`).
/// Enabled by default; set `LILY_DFLASH2_HYBRID=0` to disable.
pub fn dflash2_hybrid_env() -> bool {
    std::env::var("LILY_DFLASH2_HYBRID").map_or(true, |v| v != "0")
}

/// Whether the user explicitly forced hybrid DFlash2/MTP fallback on via
/// `LILY_DFLASH2_HYBRID=1` (or `true`/`on`).
pub fn dflash2_hybrid_forced_env() -> bool {
    std::env::var("LILY_DFLASH2_HYBRID")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on" | "TRUE" | "ON"))
}

/// Why a checkpoint's built-in MTP head weights were skipped at load (oMLX #6852).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpSkipReason {
    /// Checkpoint carries no MTP head.
    NoMtpInCheckpoint,
    /// Drafting disabled (`--mtp-drafts 0`).
    DraftsDisabled,
    /// Superseded by `--dflash2` with hybrid fallback disabled (`LILY_DFLASH2_HYBRID=0`).
    SupersededByDFlash2HybridOff,
    /// Superseded by `--dflash2` under a memory limit (VRAM reserved for trunk/cache).
    SupersededByDFlash2MemoryLimit,
    /// Superseded by `--dflash2` and `max_seq <= dflash2_window`, so
    /// [`HybridDrafter`] can never trigger an MTP probe.
    SupersededByDFlash2FitsWindow,
}

impl MtpSkipReason {
    pub fn describe(self) -> &'static str {
        match self {
            Self::NoMtpInCheckpoint => "checkpoint has no MTP head",
            Self::DraftsDisabled => "--mtp-drafts 0",
            Self::SupersededByDFlash2HybridOff => {
                "superseded by --dflash2 (LILY_DFLASH2_HYBRID=0)"
            }
            Self::SupersededByDFlash2MemoryLimit => {
                "superseded by --dflash2 under memory limit"
            }
            Self::SupersededByDFlash2FitsWindow => {
                "superseded by --dflash2 (context fits within sliding window)"
            }
        }
    }
}

/// Decides whether to load a checkpoint's built-in MTP head weights or skip
/// them to save VRAM and startup time (oMLX #6852).
///
/// Preserves MTP whenever `--mtp-drafts > 0` without `--dflash2`, and preserves
/// hybrid DFlash2+MTP fallback when `--dflash2` is unconstrained, hybrid mode
/// is enabled, and either `max_seq` exceeds DFlash2's sliding window or the
/// user explicitly forced `LILY_DFLASH2_HYBRID=1`.
#[allow(clippy::too_many_arguments)]
pub fn decide_mtp_load(
    has_mtp_in_checkpoint: bool,
    with_mtp: bool,
    has_dflash2: bool,
    memory_limited: bool,
    dflash2_window: Option<usize>,
    max_seq: usize,
    hybrid_enabled: bool,
    hybrid_forced: bool,
) -> Result<bool, MtpSkipReason> {
    if !has_mtp_in_checkpoint {
        return Err(MtpSkipReason::NoMtpInCheckpoint);
    }
    if !with_mtp {
        return Err(MtpSkipReason::DraftsDisabled);
    }
    if !has_dflash2 {
        return Ok(false);
    }
    if !hybrid_enabled {
        return Err(MtpSkipReason::SupersededByDFlash2HybridOff);
    }
    if memory_limited {
        return Err(MtpSkipReason::SupersededByDFlash2MemoryLimit);
    }
    if !hybrid_forced && dflash2_window.is_some_and(|win| max_seq <= win) {
        return Err(MtpSkipReason::SupersededByDFlash2FitsWindow);
    }
    Ok(true)
}

/// Whether the narrow draft vocabulary head is enabled (`LILY_DRAFT_HEAD`).
/// Set `LILY_DRAFT_HEAD=full` to force the whole LM head.
pub fn narrow_head_env() -> bool {
    narrow_head_from(std::env::var("LILY_DRAFT_HEAD").ok().as_deref())
}

/// [`narrow_head_env`] for a given value of the variable.
pub(crate) fn narrow_head_from(value: Option<&str>) -> bool {
    value != Some("full")
}

/// Whether speculative decoding trace logging is enabled (`LILY_TRACE_SPEC`).
pub fn trace_spec_env() -> bool {
    std::env::var_os("LILY_TRACE_SPEC").is_some()
}

/// Whether a tree-speculation env var (e.g. `LILY_GLIMMER_TREE`) is enabled.
/// Enabled by default; set `<name>=0` to disable.
pub fn tree_enabled_env(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| v != "0")
}

/// Parses an optional bounded `usize` tree-speculation env var, clamped into
/// `[min, max]`.
pub fn tree_usize_env(name: &str, min: usize, max: usize) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(min, max))
}

/// Parses an optional probability threshold `(0, 1)` from `name` and returns
/// its natural log (`min_logp`).
pub fn tree_min_logp_env(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|&v| v > 0.0 && v < 1.0)
        .map(f32::ln)
}

// ---------------------------------------------------------------------------
// Verified prefix & kept rows
// ---------------------------------------------------------------------------

/// A verifier can shorten the proposal at the context boundary. The last
/// row always supplies a fresh draw, even if it happens to equal the first
/// proposal that did not fit. Only the preceding rows can confirm drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedPrefix {
    pub verified: usize,
    pub confirmed: usize,
}

pub fn verified_prefix(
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
pub fn kept_rows(accepted: usize, rows: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(accepted < rows, "{accepted} drafts accepted in {rows} rows");
    Ok(accepted + 1)
}

// ---------------------------------------------------------------------------
// Acceptance tracking
// ---------------------------------------------------------------------------

/// Decay of the slow acceptance estimate that must also favour depth 0 before
/// a plain stretch starts. A stretch lasts at least [`PLAIN_INTERVAL_MIN`]
/// steps, so it is decided over a similar window (about 33 trials, which are
/// steps at depth 1) rather than the six or so of the depth choice: alone,
/// that one's chance dips cost 2.8% at an acceptance of 0.6 in the same
/// simulations with 4% timing noise.
const LONG_DECAY: f64 = 0.97;
const FAST_DECAY: f64 = 0.84;

/// Truncated-geometric acceptance estimator shared across adaptive draft
/// controllers.
///
/// Tracks discounted cumulative accepted tokens and conditional Bernoulli
/// trials (`accepted + 1` on rejection, `proposed` on full-chain acceptance).
/// By Wald's identity, `E[accepted] / E[trials] == alpha` unbiasedly at every
/// truncation depth `k`.
#[derive(Clone, Debug)]
pub struct AcceptanceTracker {
    alpha: f64,
    ewma_acc: f64,
    ewma_trials: f64,
    /// Separate estimate for neural steps only (excluding context-copy steps).
    mtp_alpha: f64,
    mtp_ewma_acc: f64,
    mtp_ewma_trials: f64,
    /// Slower twin over the same steps as `alpha` (`LONG_DECAY`).
    long_alpha: f64,
    long_ewma_acc: f64,
    long_ewma_trials: f64,
}

impl Default for AcceptanceTracker {
    fn default() -> Self {
        Self::new(0.78, 4.0)
    }
}

impl AcceptanceTracker {
    pub fn new(prior_alpha: f64, prior_trials: f64) -> Self {
        let p = prior_alpha.clamp(0.05, 0.99);
        let t = prior_trials.max(1e-6);
        let acc = p * t;
        Self {
            alpha: p,
            ewma_acc: acc,
            ewma_trials: t,
            mtp_alpha: p,
            mtp_ewma_acc: acc,
            mtp_ewma_trials: t,
            long_alpha: p,
            long_ewma_acc: acc,
            long_ewma_trials: t,
        }
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn mtp_alpha(&self) -> f64 {
        self.mtp_alpha
    }

    pub fn long_alpha(&self) -> f64 {
        self.long_alpha
    }

    /// Updates all acceptance estimates from one verified step and returns
    /// `(proposed_clamped, accepted_clamped)`.
    pub fn update(
        &mut self,
        proposed: usize,
        accepted: usize,
        max_drafts: usize,
        from_copy: bool,
    ) -> (usize, usize) {
        let proposed_clamped = proposed.min(max_drafts);
        let accepted = accepted.min(proposed_clamped);
        let trials = if accepted < proposed_clamped {
            (accepted + 1) as f64
        } else {
            proposed_clamped as f64
        };
        self.ewma_acc = FAST_DECAY * self.ewma_acc + accepted as f64;
        self.ewma_trials = FAST_DECAY * self.ewma_trials + trials;
        self.alpha = (self.ewma_acc / self.ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        self.long_ewma_acc = LONG_DECAY * self.long_ewma_acc + accepted as f64;
        self.long_ewma_trials = LONG_DECAY * self.long_ewma_trials + trials;
        self.long_alpha =
            (self.long_ewma_acc / self.long_ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        if !from_copy {
            self.mtp_ewma_acc = FAST_DECAY * self.mtp_ewma_acc + accepted as f64;
            self.mtp_ewma_trials = FAST_DECAY * self.mtp_ewma_trials + trials;
            self.mtp_alpha =
                (self.mtp_ewma_acc / self.mtp_ewma_trials.max(1e-6)).clamp(0.05, 0.99);
        }
        (proposed_clamped, accepted)
    }

    /// Shrinks the fast and neural estimates' effective weight to `prior_trials`
    /// while keeping their current ratio so a short probe can move them quickly.
    pub fn rescale_for_probe(&mut self, prior_trials: f64) {
        for (acc, trials) in [
            (&mut self.ewma_acc, &mut self.ewma_trials),
            (&mut self.mtp_ewma_acc, &mut self.mtp_ewma_trials),
        ] {
            if *trials > prior_trials {
                *acc *= prior_trials / *trials;
                *trials = prior_trials;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Draft policy & confidence gating
// ---------------------------------------------------------------------------

/// Active speculative drafter when both DFlash2 and full-context MTP are loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    DFlash2,
    Mtp,
}

impl DrafterKind {
    pub fn other(self) -> Self {
        match self {
            Self::DFlash2 => Self::Mtp,
            Self::Mtp => Self::DFlash2,
        }
    }
}

/// Declarative summary of the drafting mechanism configured for a model or
/// session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPolicy {
    None,
    Mtp {
        max_drafts: usize,
        gated: bool,
        narrow_head: bool,
        serial_ramp: bool,
    },
    DFlash2 {
        max_drafts: usize,
        gated: bool,
        tree_enabled: bool,
    },
    Hybrid {
        max_drafts: usize,
        mtp_max_drafts: usize,
        gated: bool,
        narrow_head: bool,
        window: usize,
    },
    ContextCopy {
        max_drafts: usize,
        sampled: bool,
        wide_window: bool,
    },
}

impl DraftPolicy {
    pub fn max_drafts(self) -> usize {
        match self {
            Self::None => 0,
            Self::Mtp { max_drafts, .. }
            | Self::DFlash2 { max_drafts, .. }
            | Self::Hybrid { max_drafts, .. }
            | Self::ContextCopy { max_drafts, .. } => max_drafts,
        }
    }

    pub fn is_gated(self) -> bool {
        match self {
            Self::Mtp { gated, .. }
            | Self::DFlash2 { gated, .. }
            | Self::Hybrid { gated, .. } => gated,
            Self::None | Self::ContextCopy { .. } => false,
        }
    }

    pub fn uses_dflash2(self) -> bool {
        matches!(self, Self::DFlash2 { .. } | Self::Hybrid { .. })
    }

    pub fn uses_mtp(self) -> bool {
        matches!(self, Self::Mtp { .. } | Self::Hybrid { .. })
    }

    pub fn effective_draft_cap(self, active: DrafterKind) -> usize {
        match (self, active) {
            (Self::Hybrid { max_drafts, .. }, DrafterKind::DFlash2) => max_drafts,
            (Self::Hybrid { mtp_max_drafts, .. }, DrafterKind::Mtp) => mtp_max_drafts,
            (other, _) => other.max_drafts(),
        }
    }
}

/// Default DFlash2 verify cost curve (matching `engine::calibration::VerifyCost::DEFAULT`).
const DEFAULT_FIRST_STEP_COST: f32 = 1.16;
const DEFAULT_MARGINAL_SLOPE: f32 = 0.16;

/// Truncates a DFlash2 proposal sequence (`tokens`, paired with top-1 selector
/// softmax probabilities `probs`) to the prefix maximizing expected emitted
/// tokens per verify step (`exp_tok / cost(k)`).
///
/// `cost(0) = 1.0`, `cost(1) = first_step_cost`, and
/// `cost(k) = first_step_cost + marginal_slope * (k - 1)` for `k >= 1`. When
/// `allow_zero` is `true`, low-confidence steps where `exp_tok(1) / cost(1) < 1.0`
/// drop to `0` proposals to avoid paying a steep `m = 1 -> 2` verify jump.
pub fn gate_dflash2_proposals_with_cost(
    mut tokens: Vec<u32>,
    probs: &[f32],
    first_step_cost: f32,
    marginal_slope: f32,
    allow_zero: bool,
) -> Vec<u32> {
    if tokens.is_empty() || probs.is_empty() || (!allow_zero && tokens.len() <= 1) {
        return tokens;
    }
    const CAL: f32 = 0.85;
    let n = tokens.len().min(probs.len());
    let mut cum_p = 1.0f32;
    let mut exp_tok = 1.0f32;
    let mut best_k = if allow_zero { 0usize } else { 1usize };
    let mut best_score = if allow_zero { 1.0f32 } else { 0.0f32 };
    for (i, &p) in probs[..n].iter().enumerate() {
        let k = i + 1;
        cum_p *= (p.clamp(0.0, 1.0) * CAL).min(1.0);
        exp_tok += cum_p;
        let cost = first_step_cost + marginal_slope * ((k - 1) as f32);
        let score = exp_tok / cost;
        if (!allow_zero && k == 1) || score > best_score {
            best_score = score;
            best_k = k;
        }
    }
    tokens.truncate(best_k);
    tokens
}

/// Default DFlash2 proposal gate (`first = 1.16`, `marginal = 0.16`, `min_k = 1`).
pub fn gate_dflash2_proposals(tokens: Vec<u32>, probs: &[f32]) -> Vec<u32> {
    gate_dflash2_proposals_with_cost(
        tokens,
        probs,
        DEFAULT_FIRST_STEP_COST,
        DEFAULT_MARGINAL_SLOPE,
        false,
    )
}

/// Confidence-budgeted allocation of `total_spare` speculative verify rows
/// across concurrent requests in a batch (oMLX #6913).
///
/// Each request `r` provides its top-1 proposal probability chain `probs[r]`
/// and per-request ceiling `caps[r]`. Because expected accepted tokens
/// `E_r(k_r) = 1 + sum_{j=1}^{k_r} prod_{i<j} (p_{r,i} * CAL)` is separable
/// and strictly concave in `k_r` while verify step cost grows linearly with
/// total extra rows (`1.0` for 0 extra rows,
/// `first_step_cost + marginal_slope * (extra - 1)` for `extra >= 1`), greedily awarding the next row to the
/// request with the largest conditional acceptance probability maximizes total
/// expected emitted tokens at every budget level. Stops early once adding a
/// row would lower aggregate expected tokens per unit step cost (unless
/// `first_step_cost <= 0.0` or `marginal_slope < 0.0`, in which case all
/// positive-gain proposals up to `total_spare` and the per-request caps are
/// assigned). Non-finite or non-positive probabilities contribute zero gain
/// and are never assigned.
///
/// Pure policy helper alongside [`gate_dflash2_proposals_with_cost`], ready for
/// batched DFlash2 verify once `draft_initial_batch` surfaces per-proposal
/// probabilities.
pub fn allocate_batched_dflash2_budget(
    prob_chains: &[&[f32]],
    caps: &[usize],
    total_spare: usize,
    first_step_cost: f32,
    marginal_slope: f32,
) -> Vec<usize> {
    let n = prob_chains.len().min(caps.len());
    let mut alloc = vec![0usize; prob_chains.len()];
    if n == 0 || total_spare == 0 {
        return alloc;
    }
    const CAL: f32 = 0.85;
    let mut cum_p = vec![1.0f32; n];
    let mut used = 0usize;
    let mut total_exp = n as f32;
    let cost_for = |extra: usize| -> f32 {
        if extra == 0 {
            1.0
        } else {
            first_step_cost + marginal_slope * ((extra - 1) as f32)
        }
    };
    while used < total_spare {
        let mut best: Option<(usize, f32)> = None;
        for r in 0..n {
            let k = alloc[r];
            if k >= caps[r] || k >= prob_chains[r].len() {
                continue;
            }
            let raw = prob_chains[r][k];
            let p = if raw.is_finite() { raw.clamp(0.0, 1.0) } else { 0.0 };
            let next_p = cum_p[r] * p * CAL;
            if next_p <= 0.0 {
                continue;
            }
            if best.is_none_or(|(_, bp)| next_p > bp) {
                best = Some((r, next_p));
            }
        }
        let Some((r, gain)) = best else { break };
        if gain <= 0.0 {
            break;
        }
        if first_step_cost > 0.0 && marginal_slope >= 0.0 {
            let cur_score = total_exp / cost_for(used).max(1e-6);
            let next_score = (total_exp + gain) / cost_for(used + 1).max(1e-6);
            if next_score <= cur_score {
                break;
            }
        }
        alloc[r] += 1;
        cum_p[r] = gain;
        total_exp += gain;
        used += 1;
    }
    alloc
}

/// Truncates an MTP proposal sequence using per-position raw softmax confidence
/// thresholds (`thresholds[i]` is the minimum probability required to keep
/// proposal `i`). Always stops at the first position below its threshold.
pub fn gate_mtp_proposals(
    mut tokens: Vec<u32>,
    probs: &[f32],
    thresholds: &[f32],
) -> Vec<u32> {
    let keep =
        probs.iter().zip(thresholds.iter()).take_while(|(p, min)| **p >= **min).count();
    tokens.truncate(keep);
    tokens
}

// ---------------------------------------------------------------------------
// Hybrid DFlash2 <-> MTP switcher
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum HybridMode {
    Locked {
        steps: usize,
        ewma_acc: f64,
        ewma_tok: f64,
        ewma_ms: f64,
        ewma_w: f64,
        cooldown: usize,
    },
    Probing {
        baseline_tps: f64,
        steps: usize,
        tok_sum: usize,
        ms_sum: f64,
        acc_sum: usize,
    },
}

/// Reactive per-session drafter selector between DFlash2 (fast inside its
/// `sliding_window`, e.g. 2048 tokens) and the checkpoint's full-context MTP
/// layer (higher acceptance when recalling evicted prompt prefix).
///
/// Starts on DFlash2. While `pos <= window`, stays on DFlash2 with zero
/// switching overhead. Past `window`, if rolling accepted drafts per neural
/// step drops below [`Self::TRIGGER_ACC_PER_STEP`], probes the alternate
/// drafter for [`Self::PROBE_STEPS`] steps and locks onto whichever delivers
/// higher measured `tok/s` with hysteresis cooldown.
#[derive(Clone, Debug)]
pub struct HybridDrafter {
    active: DrafterKind,
    window: usize,
    /// `false` if this session executed a plain-decode (`drafts = 0`) stretch
    /// that advanced DFlash2's ring without updating MTP's caches; while
    /// `false`, the switcher stays permanently on DFlash2 until reset.
    mtp_valid: Cell<bool>,
    /// Monotonic proposal RNG counter for MTP drafts in hybrid mode so varying
    /// verify widths across DFlash2 <-> MTP handoffs never reuse a draw index
    /// inside MTP's `0x4000_0000..=0x7FFF_FFFF` RNG namespace.
    mtp_rng_counter: Cell<u32>,
    mode: HybridMode,
}

impl HybridDrafter {
    const DECAY: f64 = 0.88;
    const MIN_DECIDE_STEPS: usize = 8;
    const PROBE_STEPS: usize = 6;
    const TRIGGER_ACC_PER_STEP: f64 = 1.35;
    const TRIGGER_FRAC_OF_MAX_DRAFTS: f64 = 0.65;
    const WIN_RATIO: f64 = 1.03;
    const COOLDOWN_STEPS: usize = 24;

    pub fn new(window: usize) -> Self {
        Self {
            active: DrafterKind::DFlash2,
            window,
            mtp_valid: Cell::new(true),
            mtp_rng_counter: Cell::new(0),
            mode: Self::fresh_locked(0),
        }
    }

    /// Allocates `count` fresh MTP proposal RNG slots monotonically within a
    /// hybrid generation so shrinking verify widths across DFlash2 -> MTP
    /// handoffs never reuse a proposal draw.
    pub fn next_mtp_rng_step(&self, count: usize) -> usize {
        let cur = self.mtp_rng_counter.get();
        let next = cur.wrapping_add(count as u32) & 0x3FFF_FFFF;
        self.mtp_rng_counter.set(next);
        cur as usize
    }

    fn fresh_locked(cooldown: usize) -> HybridMode {
        HybridMode::Locked {
            steps: 0,
            ewma_acc: 0.0,
            ewma_tok: 0.0,
            ewma_ms: 0.0,
            ewma_w: 0.0,
            cooldown,
        }
    }

    pub fn active(&self) -> DrafterKind {
        if !self.mtp_valid.get() {
            return DrafterKind::DFlash2;
        }
        self.active
    }

    pub fn mtp_valid(&self) -> bool {
        self.mtp_valid.get()
    }

    pub fn set_mtp_valid(&self, valid: bool) {
        self.mtp_valid.set(valid);
    }

    /// Marks MTP caches stale after a plain-decode (`drafts = 0`) step so
    /// subsequent speculative resumes stay on DFlash2.
    pub fn invalidate_mtp(&self) {
        self.mtp_valid.set(false);
    }

    pub fn reset(&mut self) {
        self.active = DrafterKind::DFlash2;
        self.mtp_valid.set(true);
        self.mtp_rng_counter.set(0);
        self.mode = Self::fresh_locked(0);
    }

    /// Resets switching state at the start of a new generation on an existing
    /// prefix-cached session while preserving `mtp_valid`.
    pub fn reset_for_generation(&mut self) {
        self.active = DrafterKind::DFlash2;
        self.mtp_rng_counter.set(0);
        self.mode = Self::fresh_locked(0);
    }

    /// Observes one completed speculative verify step whose proposals were
    /// produced by `verified` (`max_drafts` is the configured ceiling;
    /// `from_copy` excludes context-copy steps). Returns the active drafter to
    /// queue for the next verify step.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        pos: usize,
        verified: DrafterKind,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) -> DrafterKind {
        if !self.mtp_valid.get() {
            self.active = DrafterKind::DFlash2;
            return DrafterKind::DFlash2;
        }
        if from_copy || proposed == 0 || !step_ms.is_finite() || step_ms <= 0.01 {
            return self.active;
        }
        // Skip the 1-step pipeline handoff whose verified proposals came from
        // the previous drafter so probe metrics are never cross-contaminated.
        if verified != self.active {
            return self.active;
        }
        if pos <= self.window && self.active == DrafterKind::DFlash2 {
            return self.active;
        }
        let trigger = Self::TRIGGER_ACC_PER_STEP
            .min(Self::TRIGGER_FRAC_OF_MAX_DRAFTS * max_drafts.max(1) as f64);
        let emitted = (accepted + 1) as f64;
        match &mut self.mode {
            HybridMode::Locked {
                steps,
                ewma_acc,
                ewma_tok,
                ewma_ms,
                ewma_w,
                cooldown,
            } => {
                *ewma_acc = Self::DECAY * *ewma_acc + accepted as f64;
                *ewma_tok = Self::DECAY * *ewma_tok + emitted;
                *ewma_ms = Self::DECAY * *ewma_ms + step_ms;
                *ewma_w = Self::DECAY * *ewma_w + 1.0;
                *steps += 1;
                if *cooldown > 0 {
                    *cooldown -= 1;
                    return self.active;
                }
                if *steps >= Self::MIN_DECIDE_STEPS {
                    let mean_acc = *ewma_acc / ewma_w.max(1e-6);
                    if mean_acc < trigger {
                        let baseline_tps = (*ewma_tok / ewma_ms.max(1e-3)) * 1000.0;
                        let next = self.active.other();
                        if trace_spec_env()
                            || std::env::var_os("LILY_PROFILE").is_some()
                        {
                            eprintln!(
                                "hybrid drafter: pos={pos} {:?} acc/step={mean_acc:.2} ({baseline_tps:.1} tok/s) -> probing {:?}",
                                self.active, next
                            );
                        }
                        self.active = next;
                        self.mode = HybridMode::Probing {
                            baseline_tps,
                            steps: 0,
                            tok_sum: 0,
                            ms_sum: 0.0,
                            acc_sum: 0,
                        };
                    }
                }
            }
            HybridMode::Probing { baseline_tps, steps, tok_sum, ms_sum, acc_sum } => {
                *steps += 1;
                *tok_sum += accepted + 1;
                *ms_sum += step_ms;
                *acc_sum += accepted;
                if *steps >= Self::PROBE_STEPS {
                    let probe_tps = (*tok_sum as f64 / ms_sum.max(1e-3)) * 1000.0;
                    let won = probe_tps >= *baseline_tps * Self::WIN_RATIO;
                    if trace_spec_env() || std::env::var_os("LILY_PROFILE").is_some() {
                        eprintln!(
                            "hybrid drafter: probe {:?} {:.1} tok/s vs baseline {:.1} tok/s -> {}",
                            self.active,
                            probe_tps,
                            *baseline_tps,
                            if won { "keep" } else { "revert" }
                        );
                    }
                    if won {
                        let n = *steps as f64;
                        self.mode = HybridMode::Locked {
                            steps: 1,
                            ewma_acc: *acc_sum as f64 / n,
                            ewma_tok: *tok_sum as f64 / n,
                            ewma_ms: *ms_sum / n,
                            ewma_w: 1.0,
                            cooldown: Self::COOLDOWN_STEPS,
                        };
                    } else {
                        self.active = self.active.other();
                        self.mode = Self::fresh_locked(Self::COOLDOWN_STEPS);
                    }
                }
            }
        }
        self.active
    }
}

// ---------------------------------------------------------------------------
// Adaptive draft budget (depth controller)
// ---------------------------------------------------------------------------

/// Plain steps between two probes of drafting at the start of a plain stretch,
/// and the fewest timed plain steps before their measured cost may end one.
const PLAIN_INTERVAL_MIN: usize = 16;
/// The longest interval: each probe that ends back at depth 0 doubles it.
const PLAIN_INTERVAL_MAX: usize = 64;
/// Drafting steps a probe takes before depth 0 may be chosen again.
const PROBE_STEPS: usize = 4;
/// Weight, in trials, the frozen acceptance estimate keeps when a probe starts.
const PROBE_PRIOR_TRIALS: f64 = 2.0;

/// Alias for [`AdaptiveDepth`] reflecting its role as the unified per-sequence
/// adaptive draft budget controller.
pub type AdaptiveDraftBudget = AdaptiveDepth;

/// Per-sequence cost-aware adaptive draft-depth controller.
///
/// Tracks:
/// 1. An [`AcceptanceTracker`] EWMA of per-token acceptance probability
///    `alpha`, updated with the geometric-truncation MLE.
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
    serial_ramp: bool,
    acc: AcceptanceTracker,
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
            acc: AcceptanceTracker::default(),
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
    /// drafting is expected to emit fewer tokens per second.
    pub fn with_plain_steps(mut self, plain: bool) -> Self {
        self.plain = plain && self.enabled;
        self
    }

    pub fn with_serial_ramp(mut self, enabled: bool) -> Self {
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
        self.acc.alpha()
    }

    /// Current per-token acceptance probability estimate for neural MTP steps
    /// only (`0.0..=1.0`), unaffected by context-copy hits.
    pub fn mtp_alpha(&self) -> f64 {
        self.acc.mtp_alpha()
    }

    /// Read-only view of the underlying [`AcceptanceTracker`].
    pub fn acceptance(&self) -> &AcceptanceTracker {
        &self.acc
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
    /// `slope`; depth 0 uses [`Self::plain_ms`] and is infinite before two
    /// drafting depths have been timed.
    pub fn estimated_ms(&self, k: usize) -> f64 {
        if let Some(Some(ms)) = self.step_ms.get(k) {
            return *ms;
        }
        if k == 0 {
            return self.plain_ms().unwrap_or(f64::INFINITY);
        }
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

    fn expected_tps(&self, k: usize) -> f64 {
        self.expected_tps_at(k, self.acc.alpha())
    }

    fn expected_tps_at(&self, k: usize, alpha: f64) -> f64 {
        Self::expected_tokens(k, alpha) / self.estimated_ms(k)
    }

    fn drafting_tps(&self) -> f64 {
        let long = self.acc.long_alpha();
        (self.min_drafts..=self.max_drafts)
            .flat_map(|k| [self.expected_tps(k), self.expected_tps_at(k, long)])
            .fold(0.0, f64::max)
    }

    /// Records one completed speculative step and returns the next depth.
    pub fn observe(&mut self, proposed: usize, accepted: usize, step_ms: f64) -> usize {
        self.observe_step(proposed, accepted, step_ms, false)
    }

    /// Resets adaptive depth, latency, and acceptance EWMAs to a clean baseline
    /// when a hybrid session hands off from DFlash2 to MTP.
    pub fn reset_for_drafter_switch(&mut self) {
        self.reset_for_drafter_switch_with_ramp(self.serial_ramp);
    }

    /// Like [`Self::reset_for_drafter_switch`], also configuring `serial_ramp`
    /// for the newly active drafter (for example when switching from
    /// self-gating DFlash2 to serial-ramped native MTP).
    pub fn reset_for_drafter_switch_with_ramp(&mut self, serial_ramp: bool) {
        *self = Self::new(self.max_drafts, self.enabled)
            .with_plain_steps(self.plain)
            .with_serial_ramp(serial_ramp);
    }

    /// Updates only the acceptance estimates for [`ContextCopy`] without
    /// mutating adaptive depth or latency state.
    pub fn observe_alpha_only(
        &mut self,
        proposed: usize,
        accepted: usize,
        from_copy: bool,
    ) {
        if proposed == 0 {
            return;
        }
        self.acc.update(proposed, accepted, self.max_drafts, from_copy);
    }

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
    /// from neural MTP steps.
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
        let (proposed_clamped, accepted) =
            self.acc.update(proposed, accepted, self.max_drafts, from_copy);

        if !self.enabled {
            return self.current;
        }

        if step_ms.is_finite() && step_ms > 0.01 {
            self.record_ms(proposed_clamped, step_ms);
            self.update_slope();
        }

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

        if self.serial_ramp && self.current > 2 && accepted < proposed_clamped {
            self.current = 2;
            self.steps_since_change = 0;
            return self.current;
        }

        if self.zero_streak >= 2 && self.current > self.min_drafts {
            self.current = (self.current / 2).max(self.min_drafts);
            self.steps_since_change = 0;
            self.zero_streak = 0;
            return self.current;
        }

        if self.full_streak >= 3 && self.current < self.max_drafts {
            let next_k = (self.current + 1).min(self.max_drafts);
            let alpha = self.acc.alpha();
            let cur_tps = Self::expected_tokens(self.current, alpha)
                / self.estimated_ms(self.current);
            let next_tps =
                Self::expected_tokens(next_k, alpha) / self.estimated_ms(next_k);
            if self.step_ms[next_k].is_none() || next_tps >= cur_tps * 0.99 {
                self.current = next_k;
                self.steps_since_change = 0;
                self.full_streak = 0;
                return self.current;
            }
        }

        if self.steps_since_change < 2 {
            return self.current;
        }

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
        if best_k != self.current && best_tps > cur_tps * 1.02 {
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
        self.acc.rescale_for_probe(PROBE_PRIOR_TRIALS);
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

// ---------------------------------------------------------------------------
// Zero-compute n-gram context-copy suffix drafting
// ---------------------------------------------------------------------------

/// Zero-compute n-gram suffix drafter over the prompt and generated tokens.
///
/// Tracks an active continuation cursor so verbatim copies stay locked onto
/// the exact source occurrence across duplicate boilerplate lines, breaks
/// ties up to [`SUFFIX_DEEP_MATCH`] tokens, and escalates through the wide
/// burst ladder (`15 -> 63 -> 255 -> 511`, clamped by the caller's verify
/// limit and `LILY_CONTEXT_COPY_MAX`) on sustained full-copy streaks.
///
/// A file quoted in a tool result is often JSON-escaped or line-numbered, so
/// its tokens differ from the code a model writes back and exact matches end
/// with each line. [`Self::index_tool_text`] keeps a second index of such
/// prompt blocks as plain text, built only after a short exact match.
pub struct ContextCopy {
    enabled: bool,
    wide_window: bool,
    max_copy_cap: usize,
    history: Vec<u32>,
    /// Two most recent 1-based end positions `[latest, previous]` per hash bucket.
    table4: Vec<[u32; 2]>,
    table3: Vec<[u32; 2]>,
    /// Recent end indices (0-based) per packed 3-gram key, capped per bucket.
    buckets3: HashMap<u64, Vec<u32>>,
    /// Active continuation cursor (0-based end index of the matched occurrence).
    cursor_end: Option<usize>,
    substitute: bool,
    /// Source and output positions of the latest repeated substitution.
    edit: Option<(usize, usize)>,
    /// End index from the most recent `propose_suffix` call.
    last_proposed_end: Cell<Option<usize>>,
    /// Consecutive full-copy acceptances driving the escalating wide ladder.
    whole_copies: usize,
    prev_full_copy: bool,
    /// True right after a wide verbatim copy streak ended on a partial/zero
    /// acceptance while neural drafting was suppressed (`next_k == 0`), so
    /// [`Self::merge_with_alpha`] hands off immediately to a fresh neural
    /// (DFlash2/MTP) draft instead of hijacking the exit with a low-confidence
    /// 4-gram fallback (oMLX #6876).
    exited_verbatim_streak: bool,
    /// True after a verbatim wide copy succeeded; enables fast re-entry after
    /// a brief edit without slowly re-climbing from [`NARROW_COPY`].
    proven_wide: bool,
    miss_streak: usize,
    poor_copy_streak: usize,
    cooldown: usize,
    copy_alpha: f64,
    copy_steps: usize,
    unescape: bool,
    /// End of the first ingest. Later tokens are the model's own output.
    prompt_end: usize,
    /// Prompt block to normalize next, set by a short exact match in it.
    text_wanted: Cell<Option<usize>>,
    /// Bit per [`TEXT_BLOCK`] of `history` that was already looked at.
    text_seen: u64,
    /// Normalized blocks in the order they were needed, and their 3-grams.
    text: Vec<u32>,
    text_buckets: HashMap<u64, Vec<u32>>,
    /// `cursor_end` and `last_proposed_end` for copies out of `text`.
    text_cursor: Option<usize>,
    last_text_end: Cell<Option<usize>>,
}

/// Token/text conversion for [`ContextCopy::index_tool_text`]. `None` skips
/// the block.
pub trait TextCodec {
    fn to_text(&self, ids: &[u32]) -> Option<String>;
    fn to_ids(&self, text: &str) -> Option<Vec<u32>>;
}

const TABLE_SIZE: usize = 1 << 16;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const MAX_HISTORY: usize = 131_072;
/// Minimum exact backward suffix match length to override MTP with a copy.
pub const SUFFIX_ENTER_MATCH: usize = 12;
/// Fast backward suffix scan cap for normal non-cursor lookup.
pub const SUFFIX_MAX_MATCH: usize = 64;
/// Extended backward suffix tie-break cap for repeated code/boilerplate blocks.
pub const SUFFIX_DEEP_MATCH: usize = 512;
/// Maximum recent candidate occurrences checked per 3-gram.
const SUFFIX_CANDIDATES: usize = 32;
/// Maximum stored end indices per 3-gram bucket (keeps memory bounded).
const BUCKET_CAP: usize = 64;
/// Standard suffix-copy burst length (fits in an 8-row verify window).
pub const NARROW_COPY: usize = 7;
/// Wide verbatim copy burst length (fits in a 16-row verify window).
pub const MAX_COPY: usize = 15;
/// Ceiling for escalating wide verbatim bursts when the verifier supports them.
pub const CONTEXT_COPY_WIDE_MAX: usize = 511;
const MIN_COPY: usize = 2;
/// Tokens of tool output normalized at once. `text_seen` has a bit for each
/// block of the longest history.
const TEXT_BLOCK: usize = 8192;
const _: () = assert!(2 * MAX_HISTORY / TEXT_BLOCK <= u64::BITS as usize);
/// Shortest exact match that makes a block worth decoding.
const TEXT_ENTER_MATCH: usize = 8;
/// Check nearby alignments before inferring a single-token substitution.
const ALIGNMENT_SEARCH: usize = 4;
const REJOIN_MATCH: usize = 4;
/// `(minimum_match_len, burst_width)` ladder indexed by `whole_copies`.
const WIDE_LADDER: [(usize, usize); 4] =
    [(MAX_COPY, MAX_COPY), (30, 63), (64, 255), (64, CONTEXT_COPY_WIDE_MAX)];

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

#[inline]
fn index_trigram(buckets: &mut HashMap<u64, Vec<u32>>, ids: &[u32], end: usize) {
    let entry = buckets.entry(key3(ids[end - 2], ids[end - 1], ids[end])).or_default();
    if entry.last().copied() != Some(end as u32) {
        if entry.len() >= BUCKET_CAP {
            entry.drain(..BUCKET_CAP / 2);
        }
        entry.push(end as u32);
    }
}

#[inline]
fn match_len_back(
    source: &[u32],
    end: usize,
    history: &[u32],
    max_match: usize,
) -> usize {
    source[..=end]
        .iter()
        .rev()
        .zip(history.iter().rev())
        .take(max_match)
        .take_while(|(a, b)| a == b)
        .count()
}

/// End and length of the longest match of the tail of `history` in `source`
/// that ends before `limit`. Checks the continuation cursor first (O(1) on
/// active verbatim copies) and breaks ties among repeated blocks up to
/// [`SUFFIX_DEEP_MATCH`].
fn longest_suffix(
    source: &[u32],
    limit: usize,
    buckets: &HashMap<u64, Vec<u32>>,
    cursor: Option<usize>,
    history: &[u32],
) -> Option<(usize, usize)> {
    let &[.., a, b, c] = history else { return None };
    let mut best: Option<(usize, usize)> = None;
    // Continuation cursor fast path: stays locked on the exact occurrence
    // being copied even across repeated boilerplate lines.
    if let Some(cur) = cursor
        && (2..limit).contains(&cur)
    {
        let len = match_len_back(source, cur, history, SUFFIX_DEEP_MATCH);
        if len >= SUFFIX_ENTER_MATCH {
            best = Some((cur, len));
            if len >= SUFFIX_MAX_MATCH {
                return best;
            }
        }
    }
    let mut checked = 0usize;
    let ends = buckets.get(&key3(a, b, c)).map_or(&[][..], Vec::as_slice);
    for &end in ends.iter().rev() {
        let end = end as usize;
        if end >= limit || end < 2 || best.is_some_and(|(e, _)| e == end) {
            continue;
        }
        if checked >= SUFFIX_CANDIDATES {
            break;
        }
        checked += 1;
        let mut len = match_len_back(source, end, history, SUFFIX_MAX_MATCH);
        if len < 3 {
            continue;
        }
        // Tie at SUFFIX_MAX_MATCH: extend both up to SUFFIX_DEEP_MATCH to
        // disambiguate duplicate code blocks.
        if len == SUFFIX_MAX_MATCH
            && let Some((cur, best_len)) = &mut best
            && *best_len >= SUFFIX_MAX_MATCH
        {
            if *best_len == SUFFIX_MAX_MATCH {
                *best_len = match_len_back(source, *cur, history, SUFFIX_DEEP_MATCH);
            }
            len = match_len_back(source, end, history, SUFFIX_DEEP_MATCH);
        }
        if best.is_none_or(|(_, best_len)| len > best_len) {
            best = Some((end, len));
        }
        if best.is_some_and(|(_, best_len)| best_len >= SUFFIX_DEEP_MATCH) {
            break;
        }
    }
    best
}

/// `line` without the number a file viewer put in front of it: `12<tab>`,
/// `12→`, `12: `, `12 | ` or `12|`.
fn strip_line_number(line: &str) -> Option<&str> {
    let body = line.trim_start_matches(' ');
    let digits = body.bytes().take_while(u8::is_ascii_digit).count();
    if !(1..=7).contains(&digits) {
        return None;
    }
    let rest = &body[digits..];
    if let Some(code) =
        ["\t", "→", ": ", " | ", "|"].iter().find_map(|sep| rest.strip_prefix(sep))
    {
        return Some(code);
    }
    // An empty line may have lost the space after its separator.
    let bare = rest.trim_end_matches(['\r', '\n']);
    matches!(bare, ":" | " |").then(|| &rest[bare.len()..])
}

/// The character of a `\uXXXX` escape (a surrogate pair takes two) and how
/// many bytes it has after the first `\u`.
fn unicode_escape(text: &str) -> Option<(char, usize)> {
    let hex4 = |at: usize| {
        let digits = text.get(at..at + 4)?;
        let hex = digits.bytes().all(|b| b.is_ascii_hexdigit());
        hex.then(|| u32::from_str_radix(digits, 16).ok()).flatten()
    };
    let high = hex4(0)?;
    if !(0xD800..0xDC00).contains(&high) {
        return Some((char::from_u32(high)?, 4));
    }
    let low = text.get(4..6).filter(|&u| u == "\\u").and_then(|_| hex4(6))?;
    let low = low.checked_sub(0xDC00).filter(|&low| low < 0x400)?;
    Some((char::from_u32(0x1_0000 + ((high - 0xD800) << 10) + low)?, 10))
}

/// Undoes one level of JSON string escapes. Malformed ones stay as they are.
fn unescape_json(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        let (c, used) = match rest.as_bytes().first() {
            Some(b'n') => ('\n', 1),
            Some(b't') => ('\t', 1),
            Some(b'r') => ('\r', 1),
            Some(b'b') => ('\u{8}', 1),
            Some(b'f') => ('\u{c}', 1),
            Some(&c @ (b'"' | b'\\' | b'/')) => (c as char, 1),
            Some(b'u') => {
                unicode_escape(&rest[1..]).map_or(('\\', 0), |(c, n)| (c, n + 1))
            }
            _ => ('\\', 0),
        };
        out.push(c);
        rest = &rest[used..];
    }
    out.push_str(rest);
    out
}

/// Tool output as the plain text it quotes, or `None` if it is that already.
/// A numbered line is not JSON, so escapes in its code are the code's own.
fn plain_tool_text(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if let Some(code) = strip_line_number(line) {
            out.push_str(code);
        } else if line.contains('\\') {
            for line in unescape_json(line).split_inclusive('\n') {
                out.push_str(strip_line_number(line).unwrap_or(line));
            }
        } else {
            out.push_str(line);
        }
    }
    (out != text).then_some(out)
}

impl ContextCopy {
    /// Creates an empty context-copy index (narrow window).
    pub fn new(enabled: bool) -> Self {
        Self::with_wide_window(enabled, false)
    }

    /// Creates an empty context-copy index, optionally enabling wide verbatim
    /// copy windows (`MAX_COPY` and escalating bursts up to `LILY_CONTEXT_COPY_MAX`).
    pub fn with_wide_window(enabled: bool, wide_window: bool) -> Self {
        if !enabled {
            return Self {
                enabled: false,
                wide_window: false,
                max_copy_cap: context_copy_max_env(),
                history: Vec::new(),
                table4: Vec::new(),
                table3: Vec::new(),
                buckets3: HashMap::new(),
                cursor_end: None,
                substitute: false,
                edit: None,
                last_proposed_end: Cell::new(None),
                whole_copies: 0,
                prev_full_copy: false,
                exited_verbatim_streak: false,
                proven_wide: false,
                miss_streak: 0,
                poor_copy_streak: 0,
                cooldown: 0,
                copy_alpha: 0.80,
                copy_steps: 0,
                unescape: false,
                prompt_end: 0,
                text_wanted: Cell::new(None),
                text_seen: 0,
                text: Vec::new(),
                text_buckets: HashMap::new(),
                text_cursor: None,
                last_text_end: Cell::new(None),
            };
        }
        Self {
            wide_window,
            substitute: wide_window
                && parse_env_bool_default_on("LILY_CONTEXT_COPY_SUBSTITUTE"),
            unescape: parse_env_bool_default_on("LILY_CONTEXT_COPY_UNESCAPE"),
            table4: vec![[0, 0]; TABLE_SIZE],
            table3: vec![[0, 0]; TABLE_SIZE],
            ..Self::suffix_only()
        }
    }

    /// Shared verification only proposes exact suffixes. Omit the two
    /// short-match tables and their per-token writes, saving 1 MiB per request.
    pub fn suffix_only() -> Self {
        Self {
            enabled: true,
            wide_window: false,
            max_copy_cap: context_copy_max_env(),
            history: Vec::with_capacity(4096),
            table4: Vec::new(),
            table3: Vec::new(),
            buckets3: HashMap::with_capacity(4096),
            cursor_end: None,
            substitute: false,
            edit: None,
            last_proposed_end: Cell::new(None),
            whole_copies: 0,
            prev_full_copy: false,
            exited_verbatim_streak: false,
            proven_wide: false,
            miss_streak: 0,
            poor_copy_streak: 0,
            cooldown: 0,
            copy_alpha: 0.80,
            copy_steps: 0,
            unescape: false,
            prompt_end: 0,
            text_wanted: Cell::new(None),
            text_seen: 0,
            text: Vec::new(),
            text_buckets: HashMap::new(),
            text_cursor: None,
            last_text_end: Cell::new(None),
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
    /// the caller can skip neural drafting (`next_k = 0`) on the next step.
    pub fn in_verbatim_streak(&self) -> bool {
        self.enabled && self.wide_window && self.prev_full_copy && self.cooldown == 0
    }

    /// True immediately after a wide verbatim copy streak exited with a
    /// partial or zero acceptance, indicating that neural drafting (DFlash2 or
    /// MTP) should resume immediately without a wasted fallback verify step.
    pub fn exited_verbatim_streak(&self) -> bool {
        self.exited_verbatim_streak
    }

    /// Index the new suffixes and any short matches needed by greedy drafting.
    /// The first call brings the prompt.
    pub fn ingest(&mut self, tokens: &[u32]) {
        if !self.enabled || tokens.is_empty() {
            return;
        }
        let slice = if tokens.len() > MAX_HISTORY {
            &tokens[tokens.len() - MAX_HISTORY..]
        } else {
            tokens
        };
        let mut start = self.history.len();
        if start + slice.len() > 2 * MAX_HISTORY {
            let keep = MAX_HISTORY.saturating_sub(slice.len());
            let dropped = start.saturating_sub(keep);
            self.history.drain(..dropped);
            self.prompt_end = self.prompt_end.saturating_sub(dropped);
            self.text_wanted.set(None);
            self.text_seen = 0;
            self.text.clear();
            self.text_buckets.clear();
            self.text_cursor = None;
            self.last_text_end.set(None);
            self.table3.fill([0, 0]);
            self.table4.fill([0, 0]);
            self.buckets3.clear();
            self.cursor_end = None;
            self.edit = None;
            self.last_proposed_end.set(None);
            start = 0;
        }
        if self.history.is_empty() {
            self.prompt_end = slice.len();
        }
        self.history.extend_from_slice(slice);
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
            index_trigram(&mut self.buckets3, &self.history, end);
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

    /// Normalizes the prompt block that the last lookup asked for, if any.
    /// Each block is decoded at most once and encoded again only if it holds
    /// escapes or line numbers, so other prompts pay for one decode a block.
    pub fn index_tool_text(&mut self, codec: &dyn TextCodec) {
        let Some(block) = self.text_wanted.take() else { return };
        self.text_seen |= 1 << block;
        let start = block * TEXT_BLOCK;
        let end = (start + TEXT_BLOCK).min(self.prompt_end);
        let Some(ids) = codec
            .to_text(&self.history[start..end])
            .and_then(|text| plain_tool_text(&text))
            .and_then(|plain| codec.to_ids(&plain))
        else {
            return;
        };
        let from = self.text.len().max(2);
        self.text.extend_from_slice(&ids);
        for end in from..self.text.len() {
            index_trigram(&mut self.text_buckets, &self.text, end);
        }
        if trace_spec_env() {
            eprintln!(
                "trace context_copy tool text block={block} tokens={}",
                ids.len()
            );
        }
    }

    /// Finds the longest exact earlier match of the current history tail, or
    /// a longer one in the normalized tool output ([`Self::index_tool_text`]).
    pub fn propose_suffix(&self, wide_limit: usize) -> Option<(Vec<u32>, usize)> {
        let mut out = Vec::new();
        let best_len = self.propose_suffix_into(wide_limit, &mut out)?;
        Some((out, best_len))
    }

    /// Zero-allocation variant of [`Self::propose_suffix`] that writes the
    /// proposed continuation into `out` (reusing its capacity) and returns the
    /// backward suffix match length.
    pub fn propose_suffix_into(
        &self,
        wide_limit: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        self.last_proposed_end.set(None);
        self.last_text_end.set(None);
        if !self.enabled || self.cooldown > 0 || wide_limit < MIN_COPY {
            return None;
        }
        let n = self.history.len();
        if n <= SUFFIX_ENTER_MATCH {
            return None;
        }
        let exact = longest_suffix(
            &self.history,
            n - 1,
            &self.buckets3,
            self.cursor_end,
            &self.history,
        );
        let exact_len = exact.map_or(0, |(_, len)| len);
        if self.unescape
            && (TEXT_ENTER_MATCH..SUFFIX_MAX_MATCH).contains(&exact_len)
            && let Some((end, _)) = exact
            && end < self.prompt_end
            && self.text_seen & (1 << (end / TEXT_BLOCK)) == 0
        {
            self.text_wanted.set(Some(end / TEXT_BLOCK));
        }
        let plain = if self.text.is_empty() || exact_len >= SUFFIX_MAX_MATCH {
            None
        } else {
            longest_suffix(
                &self.text,
                self.text.len().saturating_sub(MIN_COPY),
                &self.text_buckets,
                self.text_cursor,
                &self.history,
            )
            .filter(|&(_, len)| len > exact_len)
        };
        let source = if plain.is_some() { &self.text } else { &self.history };
        let (end, best_len) = plain.or(exact)?;
        if best_len < SUFFIX_ENTER_MATCH {
            return None;
        }
        let effective_wide = wide_limit.min(self.max_copy_cap);
        let take = if self.wide_window
            && ((self.whole_copies > 0 && best_len >= MAX_COPY)
                || (self.proven_wide && best_len >= MAX_COPY)
                || (self.prev_full_copy && best_len >= SUFFIX_MAX_MATCH))
        {
            let steps = self.whole_copies.clamp(1, WIDE_LADDER.len());
            let ladder_w = WIDE_LADDER[..steps]
                .iter()
                .filter(|&&(need, _)| best_len >= need)
                .map(|&(_, w)| w)
                .max()
                .unwrap_or(NARROW_COPY);
            effective_wide.min(ladder_w)
        } else {
            effective_wide.min(NARROW_COPY)
        };
        let avail = source.len() - (end + 1);
        let len = take.min(avail);
        if len < MIN_COPY {
            return None;
        }
        if plain.is_some() {
            self.last_text_end.set(Some(end));
        } else {
            self.last_proposed_end.set(Some(end));
        }
        out.clear();
        out.extend_from_slice(&source[end + 1..end + 1 + len]);
        Some(best_len)
    }

    /// Looks up the most recent earlier match of the current trailing 4-gram
    /// (falling back to 3-gram when `allow_trigram` is true).
    pub fn propose(
        &self,
        max_len: usize,
        allow_trigram: bool,
    ) -> Option<(Vec<u32>, usize)> {
        let mut out = Vec::new();
        let order = self.propose_into(max_len, allow_trigram, &mut out)?;
        Some((out, order))
    }

    /// Zero-allocation variant of [`Self::propose`] that writes the matched
    /// span into `out` (reusing its capacity) and returns the matched n-gram
    /// order (`4` or `3`).
    pub fn propose_into(
        &self,
        max_len: usize,
        allow_trigram: bool,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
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
                if m < 4 || m >= n {
                    continue;
                }
                let end = m - 1;
                if self.history[end - 3..=end] == self.history[n - 4..n] {
                    self.copy_span_into(end + 1, n, max_len, out);
                    return Some(4);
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
                    self.copy_span_into(end + 1, n, max_len, out);
                    return Some(3);
                }
            }
        }
        None
    }

    fn copy_span_into(
        &self,
        start: usize,
        n: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) {
        let period = n - start;
        out.clear();
        out.reserve(max_len);
        for i in 0..max_len {
            let idx = start + (i % period);
            out.push(self.history[idx]);
        }
    }

    /// A single correction often applies only once. Require the previous
    /// mismatch on the same alignment to be the very same replacement.
    fn repeated_edit(&self, source: usize, tail: usize) -> bool {
        self.history[..source]
            .iter()
            .rev()
            .zip(self.history[..tail].iter().rev())
            .take(256)
            .find(|(a, b)| a != b)
            == Some((&self.history[source], &self.history[tail]))
    }

    /// A copied span interrupted by a one-token substitution may repeat
    /// that edit. Confirm the alignment from committed text on both sides,
    /// then propose the same substitution while the original span lasts.
    /// Every proposed token still goes through the target verifier.
    fn substitute_into(&self, wide_limit: usize, out: &mut Vec<u32>) -> bool {
        let Some((source, committed)) = self.edit else { return false };
        let recent = &self.history[committed..];
        let old = &self.history[source..committed];
        let offset = recent.len();
        if !self.proven_wide
            || offset <= REJOIN_MATCH
            || old.len() < offset + MIN_COPY
            || old[1..=REJOIN_MATCH] != recent[1..=REJOIN_MATCH]
        {
            return false;
        }
        // The first matching continuation establishes the mapping. After
        // that, only extend the same source cursor on fully accepted bursts.
        let continuing =
            self.prev_full_copy && self.cursor_end == Some(source + offset - 1);
        let width = if continuing {
            let steps = self.whole_copies.clamp(1, WIDE_LADDER.len());
            WIDE_LADDER[steps - 1].1
        } else {
            if offset > MAX_COPY
                || old[1..offset] != recent[1..]
                || (0..=ALIGNMENT_SEARCH)
                    .any(|i| i != 1 && old.get(i..i + offset - 1) == Some(&recent[1..]))
            {
                return false;
            }
            MAX_COPY
        };
        let take = width.min(wide_limit).min(self.max_copy_cap).min(old.len() - offset);
        if take < MIN_COPY {
            return false;
        }
        self.last_proposed_end.set(Some(source + offset - 1));
        out.clear();
        out.extend(
            old[offset..offset + take]
                .iter()
                .map(|&token| if token == old[0] { recent[0] } else { token }),
        );
        if trace_spec_env() {
            eprintln!("trace context_copy substitution drafts={take}");
        }
        true
    }

    /// Combines MTP head proposals with a context-copy match (greedy mode).
    pub fn merge_greedy(&self, mtp: &[u32], max_len: usize) -> (Vec<u32>, bool) {
        self.merge_greedy_with_alpha(mtp, max_len, 0.0)
    }

    /// Combines neural MTP head proposals with a zero-compute context-copy
    /// match (greedy mode), respecting the live MTP acceptance rate `mtp_alpha`.
    pub fn merge_greedy_with_alpha(
        &self,
        mtp: &[u32],
        max_len: usize,
        mtp_alpha: f64,
    ) -> (Vec<u32>, bool) {
        self.merge_with_alpha(mtp, max_len, max_len, mtp_alpha, true)
    }

    /// Combines neural MTP head proposals with `ContextCopy` for both greedy
    /// and sampled (`T > 0`) decoding.
    pub fn merge_with_alpha(
        &self,
        mtp: &[u32],
        mtp_limit: usize,
        wide_limit: usize,
        mtp_alpha: f64,
        allow_short_greedy: bool,
    ) -> (Vec<u32>, bool) {
        let mut out = Vec::new();
        let used_copy = self.merge_with_alpha_into(
            mtp,
            mtp_limit,
            wide_limit,
            mtp_alpha,
            allow_short_greedy,
            &mut out,
        );
        (out, used_copy)
    }

    /// Zero-allocation variant of [`Self::merge_with_alpha`] writing the
    /// selected proposals into `out` in place and returning whether they came
    /// from `ContextCopy`.
    pub fn merge_with_alpha_into(
        &self,
        mtp: &[u32],
        mtp_limit: usize,
        wide_limit: usize,
        mtp_alpha: f64,
        allow_short_greedy: bool,
        out: &mut Vec<u32>,
    ) -> bool {
        let mtp_capped = &mtp[..mtp.len().min(mtp_limit)];
        if !self.enabled || self.cooldown > 0 || (mtp_limit == 0 && wide_limit == 0) {
            out.clear();
            out.extend_from_slice(mtp_capped);
            return false;
        }
        if self.substitute_into(wide_limit, out)
            || self.propose_suffix_into(wide_limit, out).is_some()
        {
            return true;
        }
        // Seamless ContextCopy -> DFlash2/MTP handoff (oMLX #6876): when a
        // wide verbatim copy streak just exited while neural drafting was
        // suppressed (`mtp_capped.is_empty()`), return empty proposals instead
        // of hijacking with a low-confidence 4-gram fallback so the caller
        // immediately runs a fresh DFlash2/MTP draft with zero wasted verify step.
        if self.exited_verbatim_streak && mtp_capped.is_empty() {
            out.clear();
            return false;
        }
        if !allow_short_greedy || mtp_limit == 0 {
            out.clear();
            out.extend_from_slice(mtp_capped);
            return false;
        }
        let Some(order) = self.propose_into(mtp_limit, true, out) else {
            out.clear();
            out.extend_from_slice(mtp_capped);
            return false;
        };
        if out.is_empty() {
            out.extend_from_slice(mtp_capped);
            return false;
        }
        let full_prefix_agrees = !mtp_capped.is_empty()
            && out.len() > mtp_capped.len()
            && out.starts_with(mtp_capped);
        if full_prefix_agrees {
            return true;
        }
        if mtp_capped.is_empty() && order == 4 {
            return true;
        }
        let weak_mtp = mtp_alpha < 0.65
            || (self.copy_steps >= 2 && self.copy_alpha > mtp_alpha + 0.05);
        if weak_mtp && order == 4 {
            let agrees0 = mtp_capped.first().is_some_and(|&t| t == out[0]);
            if agrees0 || (out.len() >= 2 && out.len() > mtp_capped.len()) {
                return true;
            }
        }
        out.clear();
        out.extend_from_slice(mtp_capped);
        false
    }

    /// Records the verify outcome so spurious matches cool down cleanly.
    pub fn note_outcome(&mut self, used_copy: bool, accepted: usize) {
        self.note_outcome_with_mtp(used_copy, accepted.max(1), accepted, 0.0);
    }

    /// Like [`Self::note_outcome`], tracking full verbatim copy acceptance to
    /// unlock wide copy bursts and cooling down after repeated misses.
    pub fn note_outcome_with_mtp(
        &mut self,
        used_copy: bool,
        drafted: usize,
        accepted: usize,
        mtp_alpha: f64,
    ) {
        self.note_outcome_clamped(used_copy, drafted, accepted, mtp_alpha, false);
    }

    /// Like [`Self::note_outcome_with_mtp`], advancing the continuation cursor
    /// on matching commits and preserving verbatim streaks when `clamped` is
    /// true (the proposal was trimmed at the context or `max_tokens` boundary).
    pub fn note_outcome_clamped(
        &mut self,
        used_copy: bool,
        drafted: usize,
        accepted: usize,
        mtp_alpha: f64,
        clamped: bool,
    ) {
        if !self.enabled {
            return;
        }
        let last_end = self.last_proposed_end.take();
        let last_text_end = self.last_text_end.take();
        let was_verbatim_streak = self.in_verbatim_streak();
        self.exited_verbatim_streak = false;
        if used_copy {
            if accepted < drafted || last_end.is_none() {
                self.edit = None;
            }
            self.text_cursor = last_text_end
                .map(|end| end.saturating_add(accepted).saturating_add(1))
                .filter(|&next| {
                    (accepted > 0 || clamped)
                        && next < self.text.len()
                        && self.history.last() == Some(&self.text[next])
                });
            if let Some(end) = last_end {
                let next_end = end.saturating_add(accepted).saturating_add(1);
                let aligned = next_end < self.history.len()
                    && self.history.last() == Some(&self.history[next_end]);
                // A correction or a bonus can be the first changed token. Never
                // carry the previous mapping across a second disagreement.
                if self.substitute && !aligned {
                    let tail = self.history.len().saturating_sub(1);
                    self.edit = (was_verbatim_streak
                        && !clamped
                        && drafted > 0
                        && next_end < tail
                        && self.repeated_edit(next_end, tail))
                    .then_some((next_end, tail));
                }
                if (accepted > 0 || clamped) && aligned {
                    self.cursor_end = Some(next_end);
                } else if accepted < drafted {
                    self.cursor_end = None;
                }
            }
            if drafted == 0 {
                return;
            }
            let obs = (accepted as f64 / drafted as f64).clamp(0.0, 1.0);
            self.copy_alpha = 0.70 * self.copy_alpha + 0.30 * obs;
            self.copy_steps += 1;
            let full_accept = accepted == drafted;
            if full_accept && drafted >= NARROW_COPY {
                self.whole_copies = self.whole_copies.saturating_add(1);
                self.prev_full_copy = true;
                self.proven_wide = self.wide_window;
                self.miss_streak = 0;
                self.poor_copy_streak = 0;
                return;
            }
            if clamped && full_accept {
                // Boundary-clamped full acceptance preserves the active streak
                // without escalating the ladder prematurely.
                self.miss_streak = 0;
                return;
            }
            if !clamped {
                if was_verbatim_streak {
                    self.exited_verbatim_streak = true;
                }
                self.whole_copies = 0;
                self.prev_full_copy = false;
            }
            if accepted == 0 {
                self.miss_streak += 1;
                if self.miss_streak >= 2 {
                    self.cooldown = 4;
                    self.miss_streak = 0;
                    self.cursor_end = None;
                    self.proven_wide = false;
                }
            } else {
                self.miss_streak = 0;
                if self.copy_steps >= 3
                    && !self.prev_full_copy
                    && mtp_alpha > 0.0
                    && self.copy_alpha + 0.12 < mtp_alpha
                {
                    self.poor_copy_streak += 1;
                    self.cooldown = if self.poor_copy_streak >= 2 { 16 } else { 8 };
                    self.copy_steps = 0;
                    self.cursor_end = None;
                    self.proven_wide = false;
                }
            }
        } else {
            self.prev_full_copy = false;
            self.whole_copies = 0;
            if self.cooldown > 0 {
                self.cooldown -= 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unified model-agnostic SpecController (ContextCopy <-> DFlash2/MTP handoff)
// ---------------------------------------------------------------------------

/// Source of speculative proposals verified in a decoding step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposalSource {
    None,
    Neural(DrafterKind),
    ContextCopy,
}

/// Next action decided by [`SpecController::plan_next_proposals`] after a
/// verify step completes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandoffAction {
    /// Proposals are ready for the next verify pass.
    UseProposals { proposals: Vec<u32>, source: ProposalSource },
    /// A verbatim `ContextCopy` streak exited while neural drafting was
    /// suppressed: run a fresh neural draft (DFlash2 or MTP) immediately
    /// before the next verify pass so zero verify steps are wasted.
    DraftFresh { drafter: DrafterKind, budget: usize },
    /// No speculative proposals should be verified on the next step.
    PlainStep,
}

/// Zero-allocation result of [`SpecController::plan_next_proposals_into`].
/// When [`Self::UseProposals`] is returned, the caller's `out` buffer holds the
/// selected proposals in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedProposals {
    /// Proposals were written in place into the caller's buffer.
    UseProposals(ProposalSource),
    /// A verbatim `ContextCopy` streak exited while neural drafting was
    /// suppressed: run a fresh neural draft immediately before the next verify
    /// pass so zero verify steps are wasted.
    DraftFresh { drafter: DrafterKind, budget: usize },
    /// No speculative proposals should be verified on the next step (`out` is
    /// empty).
    PlainStep,
}

/// Transition emitted by [`SpecController::observe_verify`] for telemetry and
/// testing of `ContextCopy` <-> DFlash2/MTP handoffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffTransition {
    StayedNeural(DrafterKind),
    EnteredCopy,
    ContinuedCopy,
    ExitedCopyToNeural(DrafterKind),
    SwitchedDrafter(DrafterKind),
    PlainStep,
}

/// Model-agnostic speculative decoding controller unifying [`DraftPolicy`],
/// [`AdaptiveDepth`], [`HybridDrafter`], and [`ContextCopy`] for seamless
/// `ContextCopy` <-> DFlash2/MTP handoff across all model families (oMLX #6876).
pub struct SpecController {
    policy: DraftPolicy,
    adaptive: AdaptiveDepth,
    copy: ContextCopy,
    hybrid: Option<HybridDrafter>,
    active_source: ProposalSource,
    /// Proposal source of the most recently completed verify step, kept
    /// separate from `active_source` (the planned next source) so copy entry
    /// is detected accurately in [`Self::observe_verify`].
    last_verified_source: ProposalSource,
}

impl SpecController {
    /// Constructs a controller for any model's [`DraftPolicy`].
    pub fn new(
        policy: DraftPolicy,
        allow_copy: bool,
        wide_copy: bool,
        adaptive_enabled: bool,
        plain_steps: bool,
    ) -> Self {
        let max_drafts = policy.max_drafts().max(1);
        let serial_ramp = matches!(policy, DraftPolicy::Mtp { serial_ramp: true, .. });
        let adaptive = AdaptiveDepth::new(max_drafts, adaptive_enabled)
            .with_plain_steps(plain_steps)
            .with_serial_ramp(serial_ramp);
        let copy = ContextCopy::with_wide_window(
            allow_copy && !matches!(policy, DraftPolicy::None),
            wide_copy,
        );
        let hybrid = match policy {
            DraftPolicy::Hybrid { window, .. } => Some(HybridDrafter::new(window)),
            _ => None,
        };
        let active_source = match policy {
            DraftPolicy::None => ProposalSource::None,
            DraftPolicy::ContextCopy { .. } => ProposalSource::ContextCopy,
            DraftPolicy::Mtp { .. } => ProposalSource::Neural(DrafterKind::Mtp),
            DraftPolicy::DFlash2 { .. } | DraftPolicy::Hybrid { .. } => {
                ProposalSource::Neural(DrafterKind::DFlash2)
            }
        };
        Self {
            policy,
            adaptive,
            copy,
            hybrid,
            active_source,
            last_verified_source: ProposalSource::None,
        }
    }

    pub fn policy(&self) -> DraftPolicy {
        self.policy
    }

    pub fn copy(&self) -> &ContextCopy {
        &self.copy
    }

    pub fn copy_mut(&mut self) -> &mut ContextCopy {
        &mut self.copy
    }

    pub fn adaptive(&self) -> &AdaptiveDepth {
        &self.adaptive
    }

    pub fn hybrid(&self) -> Option<&HybridDrafter> {
        self.hybrid.as_ref()
    }

    pub fn active_source(&self) -> ProposalSource {
        self.active_source
    }

    /// Currently active neural drafter (`DFlash2` or `Mtp`), if the policy has
    /// one.
    pub fn active_neural_drafter(&self) -> Option<DrafterKind> {
        match self.policy {
            DraftPolicy::DFlash2 { .. } => Some(DrafterKind::DFlash2),
            DraftPolicy::Mtp { .. } => Some(DrafterKind::Mtp),
            DraftPolicy::Hybrid { .. } => Some(
                self.hybrid
                    .as_ref()
                    .map_or(DrafterKind::DFlash2, HybridDrafter::active),
            ),
            DraftPolicy::None | DraftPolicy::ContextCopy { .. } => None,
        }
    }

    /// Whether the currently active neural drafter self-gates its proposals
    /// (DFlash2 confidence gating) rather than relying on [`AdaptiveDepth`].
    pub fn is_self_gating(&self) -> bool {
        self.policy.is_gated()
            && self.active_neural_drafter() == Some(DrafterKind::DFlash2)
    }

    /// Ingests prompt or newly committed tokens into the `ContextCopy` index.
    pub fn ingest(&mut self, tokens: &[u32]) {
        self.copy.ingest(tokens);
    }

    /// Lets `ContextCopy` read tool output through its JSON escapes and line
    /// numbers ([`ContextCopy::index_tool_text`]). Call it between steps.
    pub fn index_tool_text(&mut self, codec: &dyn TextCodec) {
        self.copy.index_tool_text(codec);
    }

    /// Computes how many neural draft proposals to pipeline inside the next
    /// verify pass (`next_k`). Returns `0` while locked inside a wide verbatim
    /// `ContextCopy` streak so DFlash2/MTP draft compute is skipped cleanly.
    pub fn next_verify_draft_budget(
        &self,
        remaining_budget: usize,
        used_copy: bool,
    ) -> usize {
        self.next_verify_draft_budget_with_gating(
            remaining_budget,
            used_copy,
            self.is_self_gating(),
        )
    }

    /// Like [`Self::next_verify_draft_budget`], using an explicit `self_gating`
    /// flag when the model owns the live hybrid drafter state (for example
    /// `generate::speculate_checkpointed`).
    pub fn next_verify_draft_budget_with_gating(
        &self,
        remaining_budget: usize,
        used_copy: bool,
        self_gating: bool,
    ) -> usize {
        if remaining_budget == 0 {
            return 0;
        }
        let Some(drafter) = self.active_neural_drafter() else {
            return 0;
        };
        if used_copy && self.copy.in_verbatim_streak() {
            return 0;
        }
        let cap = self.policy.effective_draft_cap(drafter);
        let want = if self_gating { cap } else { self.adaptive.depth().min(cap) };
        want.min(remaining_budget)
    }

    /// Synchronizes policy and adaptive depth when a model-owned hybrid drafter
    /// transitions between a self-gating drafter (DFlash2) and an adaptive-depth
    /// drafter (MTP).
    pub fn sync_self_gating(
        &mut self,
        was_self_gated: bool,
        now_self_gated: bool,
        max_drafts: usize,
        serial_ramp: bool,
    ) {
        if was_self_gated && !now_self_gated {
            self.adaptive.reset_for_drafter_switch_with_ramp(serial_ramp);
        }
        self.policy = if now_self_gated {
            DraftPolicy::DFlash2 { max_drafts, gated: true, tree_enabled: false }
        } else {
            DraftPolicy::Mtp {
                max_drafts,
                gated: false,
                narrow_head: false,
                serial_ramp,
            }
        };
    }

    /// Observes a completed verify step, updating `ContextCopy`,
    /// `AdaptiveDepth` (without polluting `mtp_alpha` on copy steps), and
    /// `HybridDrafter` (never mistaking copy steps for neural drafter failure).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_verify(
        &mut self,
        pos: usize,
        source: ProposalSource,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        clamped: bool,
    ) -> HandoffTransition {
        let self_gating = self.is_self_gating();
        self.observe_verify_with_gating(
            pos,
            source,
            proposed,
            accepted,
            step_ms,
            clamped,
            self_gating,
        )
    }

    /// Like [`Self::observe_verify`], taking an explicit `self_gating` flag
    /// describing the drafter that produced the just-verified proposals.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_verify_with_gating(
        &mut self,
        pos: usize,
        source: ProposalSource,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        clamped: bool,
        self_gating: bool,
    ) -> HandoffTransition {
        let used_copy = source == ProposalSource::ContextCopy;
        let was_copy = self.last_verified_source == ProposalSource::ContextCopy;
        self.last_verified_source = source;
        self.copy.note_outcome_clamped(
            used_copy,
            proposed,
            accepted,
            self.adaptive.alpha(),
            clamped,
        );
        if !used_copy {
            if self_gating {
                self.adaptive.observe_alpha_only(proposed, accepted, false);
            } else {
                self.adaptive.observe(proposed, accepted, step_ms);
            }
        }
        let prev_drafter = self.active_neural_drafter();
        if let (Some(hybrid), ProposalSource::Neural(verified)) =
            (&mut self.hybrid, source)
        {
            let cap = self.policy.effective_draft_cap(verified);
            let next =
                hybrid.observe(pos, verified, cap, proposed, accepted, step_ms, false);
            if prev_drafter == Some(DrafterKind::DFlash2) && next == DrafterKind::Mtp {
                self.adaptive.reset_for_drafter_switch();
            }
        }
        let now_drafter = self.active_neural_drafter();
        if used_copy {
            if self.copy.in_verbatim_streak() {
                self.active_source = ProposalSource::ContextCopy;
                if was_copy {
                    HandoffTransition::ContinuedCopy
                } else {
                    HandoffTransition::EnteredCopy
                }
            } else if let Some(d) = now_drafter {
                self.active_source = ProposalSource::Neural(d);
                HandoffTransition::ExitedCopyToNeural(d)
            } else {
                self.active_source = ProposalSource::ContextCopy;
                if was_copy {
                    HandoffTransition::ContinuedCopy
                } else {
                    HandoffTransition::EnteredCopy
                }
            }
        } else if prev_drafter != now_drafter
            && let Some(d) = now_drafter
        {
            self.active_source = ProposalSource::Neural(d);
            HandoffTransition::SwitchedDrafter(d)
        } else if let Some(d) = now_drafter {
            self.active_source = ProposalSource::Neural(d);
            HandoffTransition::StayedNeural(d)
        } else {
            self.active_source = ProposalSource::None;
            HandoffTransition::PlainStep
        }
    }

    /// Selects the next proposals (or triggers an immediate fresh DFlash2/MTP
    /// draft with zero wasted verify step when exiting a copy streak whose
    /// pipelined neural draft was skipped).
    pub fn plan_next_proposals(
        &mut self,
        neural_proposals: &[u32],
        neural_was_skipped: bool,
        remaining_budget: usize,
        copy_limit: usize,
        greedy: bool,
    ) -> HandoffAction {
        let mut proposals = Vec::new();
        let self_gating = self.is_self_gating();
        match self.plan_next_proposals_into(
            neural_proposals,
            neural_was_skipped,
            remaining_budget,
            copy_limit,
            greedy,
            self_gating,
            &mut proposals,
        ) {
            PlannedProposals::UseProposals(source) => {
                HandoffAction::UseProposals { proposals, source }
            }
            PlannedProposals::DraftFresh { drafter, budget } => {
                HandoffAction::DraftFresh { drafter, budget }
            }
            PlannedProposals::PlainStep => HandoffAction::PlainStep,
        }
    }

    /// Zero-allocation variant of [`Self::plan_next_proposals`] that writes
    /// selected proposals in place into `out` (reusing its capacity across
    /// decode steps).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_next_proposals_into(
        &mut self,
        neural_proposals: &[u32],
        neural_was_skipped: bool,
        remaining_budget: usize,
        copy_limit: usize,
        greedy: bool,
        self_gating: bool,
        out: &mut Vec<u32>,
    ) -> PlannedProposals {
        if remaining_budget == 0 || matches!(self.policy, DraftPolicy::None) {
            out.clear();
            self.active_source = ProposalSource::None;
            return PlannedProposals::PlainStep;
        }
        let neural_drafter = self.active_neural_drafter();
        let target_k = match neural_drafter {
            Some(d) => {
                let cap = self.policy.effective_draft_cap(d);
                let want =
                    if self_gating { cap } else { self.adaptive.depth().min(cap) };
                want.min(remaining_budget)
            }
            None => 0,
        };
        let used_copy = self.copy.merge_with_alpha_into(
            neural_proposals,
            target_k,
            copy_limit.min(remaining_budget),
            self.adaptive.alpha(),
            greedy,
            out,
        );
        if used_copy && !out.is_empty() {
            self.active_source = ProposalSource::ContextCopy;
            return PlannedProposals::UseProposals(ProposalSource::ContextCopy);
        }
        if !out.is_empty()
            && let Some(d) = neural_drafter
        {
            self.active_source = ProposalSource::Neural(d);
            return PlannedProposals::UseProposals(ProposalSource::Neural(d));
        }
        if neural_was_skipped
            && target_k > 0
            && let Some(d) = neural_drafter
        {
            out.clear();
            self.active_source = ProposalSource::Neural(d);
            return PlannedProposals::DraftFresh { drafter: d, budget: target_k };
        }
        out.clear();
        self.active_source = ProposalSource::None;
        PlannedProposals::PlainStep
    }
}

#[cfg(test)]
#[path = "../../tests/unit/context_copy_substitute.rs"]
mod context_copy_substitute;

#[cfg(test)]
#[path = "../../tests/unit/context_copy_tool_text.rs"]
mod context_copy_tool_text;

#[cfg(test)]
#[path = "../../tests/unit/spec_control.rs"]
mod tests;
