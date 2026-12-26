//! Interruptible prompt traversal and decode-aware prefill budgeting.
//!
//! A model finishes its target and assistant writes before returning from each
//! callback, so every stop is resumable. Under continuous batching, active
//! decode streams contend with incoming prompt prefills; [`PrefillBudgetScheduler`]
//! bounds each contended prefill slice to a wall-time budget using an online
//! EWMA cost model (linear token cost plus quadratic causal-attention pair
//! cost) while leaving uncontended prefills at their full chunk size.

use anyhow::Result;

use crate::engine::media::MediaSpan;

/// Default target wall-time budget (ms) for one contended prefill slice.
/// Chosen so large sparse MoE models (e.g. Qwen4-35B-A3B on M5 Ultra) stay in
/// their ~85–90% compute-efficiency band (`1536–2048` tok/slice, 2–3 slices per
/// 4K prompt) while cutting worst-case stalls by 60–95% across M1/M4/M5U.
pub const DEFAULT_DECODE_GAP_MS: f64 = 210.0;

/// Fraction of contended prefill wall time owed back to active decode rows
/// (e.g. `0.15` yields ~87% prefill / 13% decode wall time during contention,
/// bounding newcomer TTFT overhead while keeping active streams smooth).
pub const DEFAULT_DECODE_SHARE: f64 = 0.15;

/// Upper bound on decode steps taken in one interleaved burst between prefill
/// slices, ensuring waiting newcomers make steady bounded progress.
pub const MAX_INTERLEAVED_DECODE_STEPS: usize = 8;

/// Decode steps run on the first interleave before a decode step duration has
/// been measured.
pub const COLD_START_DECODE_STEPS: usize = 2;

/// Minimum chunk row count accepted into the prefill-cost EWMA so tiny prompt
/// tails dominated by command-buffer launch or weight-read overhead do not bias
/// throughput estimates.
pub const MIN_COST_SAMPLE_ROWS: usize = 64;

/// Safe sub-chunk slicing bounds declared by a [`crate::engine::Prefill`] backend.
///
/// While no decode stream contends for the GPU, callers feed full `max_chunk`
/// passes so uncontended throughput and chunk grids stay unchanged. Under
/// decode contention, the scheduler picks an aligned slice length in
/// `min_chunk..=max_chunk` (or the remaining prompt tail when shorter) so each
/// prefill submission fits within the decode-gap budget while keeping durable
/// prefix checkpoints, block indexers, and recurrent scans on valid boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunkConstraints {
    /// Maximum tokens processed in one full prefill chunk (matches
    /// [`crate::engine::MemoryPolicy::prefill_chunk_tokens`]).
    pub max_chunk: usize,
    /// Minimum efficient aligned slice size under decode contention. Slices
    /// shorter than this occur only for the final tail of a prompt.
    pub min_chunk: usize,
    /// Required token alignment for non-tail prefill slices. Always `>= 1`.
    pub alignment: usize,
}

impl PrefillChunkConstraints {
    /// Constructs sanitized constraints with `1 <= alignment <= max_chunk` and
    /// `min_chunk` snapped to a valid multiple of `alignment` inside
    /// `1..=max_chunk`.
    pub const fn new(max_chunk: usize, min_chunk: usize, alignment: usize) -> Self {
        let max_chunk = if max_chunk == 0 { 1 } else { max_chunk };
        let alignment = if alignment == 0 {
            1
        } else if alignment > max_chunk {
            max_chunk
        } else {
            alignment
        };
        let max_aligned = (max_chunk / alignment) * alignment;
        let max_aligned = if max_aligned == 0 { max_chunk } else { max_aligned };
        let raw_min = if min_chunk == 0 {
            alignment
        } else if min_chunk > max_aligned {
            max_aligned
        } else {
            min_chunk
        };
        let rem = raw_min % alignment;
        let snapped = if rem == 0 {
            raw_min
        } else if let Some(up) = raw_min.checked_add(alignment - rem) {
            if up <= max_aligned { up } else { max_aligned }
        } else {
            max_aligned
        };
        Self { max_chunk, min_chunk: snapped, alignment }
    }

    /// Aligns `tokens` down to a multiple of [`Self::alignment`], clamped to
    /// `min_chunk..=max_chunk`.
    pub const fn align_down(&self, tokens: usize) -> usize {
        let clamped = if tokens < self.min_chunk {
            self.min_chunk
        } else if tokens > self.max_chunk {
            self.max_chunk
        } else {
            tokens
        };
        let aligned = (clamped / self.alignment) * self.alignment;
        if aligned < self.min_chunk {
            self.min_chunk
        } else if aligned > self.max_chunk {
            self.max_chunk
        } else {
            aligned
        }
    }

    /// Resolves the actual slice length to feed given a desired `target_tokens`
    /// and `remaining` prompt tokens left.
    ///
    /// Every non-final slice is guaranteed to be a multiple of
    /// [`Self::alignment`] inside `min_chunk..=max_chunk`. When the final
    /// remainder past `aligned` is smaller than [`Self::min_chunk`] and within
    /// 25% of `aligned` (and fits inside `max_chunk`), it is folded into the
    /// final slice to avoid an extra sub-`min_chunk` weight-read pass.
    pub const fn slice_len(&self, target_tokens: usize, remaining: usize) -> usize {
        if remaining == 0 {
            return 0;
        }
        if remaining <= self.min_chunk {
            return remaining;
        }
        let aligned = self.align_down(target_tokens);
        if remaining <= aligned {
            return remaining;
        }
        let tail = remaining - aligned;
        if remaining <= self.max_chunk && tail < self.min_chunk && tail <= aligned / 4 {
            return remaining;
        }
        aligned
    }
}

/// Clamps a bounded prefill slice `[pos .. pos + limit]` so it never splits an
/// indivisible non-causal [`MediaSpan`] (e.g. Gemma 4 26B/31B bidirectional
/// image blocks).
///
/// Precondition: `pos` must not lie strictly inside any non-causal span
/// (`!(sp.start < pos && pos < sp.end())`), which holds inductively when every
/// preceding slice from a valid checkpoint was bounded by this function.
///
/// - If a non-causal span starts exactly at `pos`, the entire span is returned
///   (clamped to `remaining`) because the backend must ingest it in one pass.
/// - Otherwise, if any non-causal span starts inside `(pos, pos + limit)`, the
///   slice stops right before the earliest such span so the next step begins
///   cleanly at `span.start`. `media_spans` need not be sorted.
pub fn bound_media_slice<I>(
    pos: usize,
    remaining: usize,
    max_tokens: usize,
    media_spans: I,
) -> usize
where
    I: IntoIterator<Item = MediaSpan>,
{
    let mut limit = max_tokens.min(remaining);
    if limit == 0 {
        return 0;
    }
    let slice_end = pos.saturating_add(limit);
    let mut earliest_before_end: Option<usize> = None;
    for sp in media_spans {
        if !sp.non_causal || sp.len == 0 {
            continue;
        }
        if sp.start == pos {
            return sp.len.min(remaining);
        }
        if sp.start > pos && sp.start < slice_end {
            earliest_before_end = Some(match earliest_before_end {
                Some(prev) => prev.min(sp.start),
                None => sp.start,
            });
        }
    }
    if let Some(stop_at) = earliest_before_end {
        limit = limit.min(stop_at - pos);
    }
    limit
}

/// Online EWMA estimator of prefill chunk wall time:
///
/// `elapsed_ms(ctx, rows) ≈ fixed_ms + row_ms * rows + pair_ms * rows * (ctx + rows / 2)`
///
/// Dividing the variable part by `rows` yields a 1D exponentially weighted
/// linear regression of `y = (elapsed_ms - fixed_ms) / rows` against
/// `x = ctx + rows / 2`. To avoid confounding a model's fixed per-chunk
/// weight-read floor (`fixed_ms / rows`) with quadratic attention-pair cost
/// (`pair_ms`) when slice widths change (e.g. 4096 uncontended -> 1024
/// contended), the regression bucket gates updates to comparable slice widths
/// (`[0.65, 1.55]` of the bucket's reference width) and estimates `fixed_ms`
/// when widths diverge.
#[derive(Clone, Debug)]
pub struct PrefillCostEstimator {
    decay: f64,
    weight: f64,
    wx: f64,
    wy: f64,
    wxx: f64,
    wxy: f64,
    /// Non-negative fixed per-chunk overhead (ms, e.g. MoE weight-read floor).
    fixed_ms: f64,
    /// Reference slice width (rows) for the active `pair_ms` regression bucket.
    ref_rows: f64,
    /// Most recent sample `(ctx, rows, elapsed_ms)` used to infer `fixed_ms`
    /// when slice width shifts significantly.
    last_sample: Option<(usize, usize, f64)>,
    /// Preserved `pair_ms` slope carried across slice-width transitions until
    /// enough comparable-width samples accumulate in the new bucket.
    carried_pair_ms: f64,
}

impl Default for PrefillCostEstimator {
    fn default() -> Self {
        Self::new(0.85)
    }
}

impl PrefillCostEstimator {
    /// Creates an empty estimator with per-observation forgetting factor
    /// `decay` (clamped to `[0.5, 0.99]`).
    pub fn new(decay: f64) -> Self {
        let decay = if decay.is_finite() { decay.clamp(0.5, 0.99) } else { 0.85 };
        Self {
            decay,
            weight: 0.0,
            wx: 0.0,
            wy: 0.0,
            wxx: 0.0,
            wxy: 0.0,
            fixed_ms: 0.0,
            ref_rows: 0.0,
            last_sample: None,
            carried_pair_ms: 0.0,
        }
    }

    /// Whether at least one valid prefill chunk has been observed.
    pub fn has_samples(&self) -> bool {
        self.weight > 0.0
    }

    /// Estimated non-negative fixed per-chunk overhead in milliseconds.
    pub fn fixed_ms(&self) -> f64 {
        self.fixed_ms
    }

    /// Estimated `(row_ms, pair_ms)` coefficients, both guaranteed `>= 0.0`.
    pub fn coeffs(&self) -> Option<(f64, f64)> {
        if self.weight <= 0.0 {
            return None;
        }
        let mean_x = self.wx / self.weight;
        let mean_y = self.wy / self.weight;
        let var_x = (self.wxx / self.weight - mean_x * mean_x).max(0.0);
        // Require real context spread (~256 tokens std dev) and >1.5 effective
        // samples at comparable width before refitting the quadratic slope.
        const MIN_VAR_X: f64 = 256.0 * 256.0;
        const RIDGE_VAR: f64 = 512.0 * 512.0;
        let pair_ms = if self.weight < 1.5 || var_x < MIN_VAR_X {
            self.carried_pair_ms
        } else {
            let cov_xy = self.wxy / self.weight - mean_x * mean_y;
            (cov_xy / (var_x + RIDGE_VAR)).max(0.0)
        };
        let row_ms = mean_y - pair_ms * mean_x;
        if row_ms >= 0.0 {
            Some((row_ms, pair_ms))
        } else if mean_x > 0.0 {
            Some((0.0, (mean_y / mean_x).max(0.0)))
        } else {
            Some((mean_y.max(0.0), 0.0))
        }
    }

    /// Predicts wall time in milliseconds for a slice of `rows` tokens starting
    /// at KV context length `ctx`.
    pub fn predict_ms(&self, ctx: usize, rows: usize) -> Option<f64> {
        let (row_ms, pair_ms) = self.coeffs()?;
        let r = rows as f64;
        let pairs = r * (ctx as f64 + 0.5 * r);
        Some(self.fixed_ms + row_ms * r + pair_ms * pairs)
    }

    /// Records an observed prefill chunk (or uncontended multi-chunk prefill,
    /// whose total causal attention pairs equal `rows * (ctx + rows / 2)`).
    pub fn observe(&mut self, ctx: usize, rows: usize, elapsed_ms: f64) {
        if rows < MIN_COST_SAMPLE_ROWS || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let r = rows as f64;
        let x = ctx as f64 + 0.5 * r;

        // Keep `fixed_ms` physically bounded below observed chunk durations.
        if self.fixed_ms > elapsed_ms * 0.8 {
            self.fixed_ms = elapsed_ms * 0.8;
        }

        // Check whether this slice width is comparable to the active regression
        // bucket (`[0.65, 1.55]` of `ref_rows`). When slice width jumps (e.g.
        // 4096 uncontended -> 1024 contended), infer `fixed_ms` from the width
        // transition and re-center the `pair_ms` bucket so `fixed_ms / rows`
        // cannot masquerade as quadratic attention cost.
        let width_shifted = self.weight > 0.0
            && self.ref_rows > 0.0
            && (r < self.ref_rows * 0.65 || r > self.ref_rows * 1.55);

        if width_shifted {
            let current_pair = self.coeffs().map_or(self.carried_pair_ms, |(_, p)| p);
            if let Some((prev_ctx, prev_rows, prev_ms)) = self.last_sample {
                let rp = prev_rows as f64;
                let inv_diff = (1.0 / r) - (1.0 / rp);
                if inv_diff.abs() > 1e-6 {
                    let xp = prev_ctx as f64 + 0.5 * rp;
                    let y_lin = elapsed_ms / r - current_pair * x;
                    let yp_lin = prev_ms / rp - current_pair * xp;
                    let f_est = ((y_lin - yp_lin) / inv_diff)
                        .clamp(0.0, elapsed_ms.min(prev_ms) * 0.8);
                    self.fixed_ms = if self.fixed_ms > 0.0 {
                        0.4 * f_est + 0.6 * self.fixed_ms
                    } else {
                        f_est
                    };
                }
            }
            self.carried_pair_ms = current_pair;
            let y_adj = ((elapsed_ms - self.fixed_ms) / r).max(0.0);
            self.weight = 1.0;
            self.wx = x;
            self.wy = y_adj;
            self.wxx = x * x;
            self.wxy = x * y_adj;
            self.ref_rows = r;
            self.last_sample = Some((ctx, rows, elapsed_ms));
            return;
        }

        let mut y_adj = ((elapsed_ms - self.fixed_ms) / r).max(0.0);
        // Dampen isolated OS/thermal spikes once warmed up while still letting
        // genuine speed shifts converge within a few observations.
        if self.weight >= 2.0
            && let Some(pred_ms) = self.predict_ms(ctx, rows)
            && pred_ms > self.fixed_ms
        {
            let pred_y = (pred_ms - self.fixed_ms) / r;
            y_adj = y_adj.clamp(pred_y * 0.25, pred_y * 3.0);
        }
        let g = self.decay;
        self.weight = g * self.weight + 1.0;
        self.wx = g * self.wx + x;
        self.wy = g * self.wy + y_adj;
        self.wxx = g * self.wxx + x * x;
        self.wxy = g * self.wxy + x * y_adj;
        self.ref_rows =
            if self.ref_rows > 0.0 { 0.35 * r + 0.65 * self.ref_rows } else { r };
        self.last_sample = Some((ctx, rows, elapsed_ms));
    }

    /// Selects the largest aligned slice length in `constraints` whose
    /// predicted duration at context length `ctx` fits within `budget_ms`.
    pub fn target_rows(
        &self,
        constraints: PrefillChunkConstraints,
        ctx: usize,
        remaining: usize,
        budget_ms: f64,
    ) -> usize {
        if remaining == 0 {
            return 0;
        }
        if !budget_ms.is_finite() || budget_ms <= 0.0 {
            return constraints.max_chunk.min(remaining);
        }
        let Some((row_ms, pair_ms)) = self.coeffs() else {
            // Cold start: probe with a conservative aligned slice scaled to
            // the backend's max chunk (e.g. 1024 on 4096-chunk sparse MoE,
            // 256 on 2048-chunk dense models, 64/128 on 512-chunk constrained
            // GPUs) so we measure actual device speed without either a
            // multi-second stall or a tiny MoE weight-bandwidth cliff.
            let probe = (constraints.max_chunk / 8).min(512).max(constraints.min_chunk);
            return constraints.slice_len(probe, remaining);
        };
        let rem_budget = budget_ms - self.fixed_ms;
        if rem_budget <= 0.0 {
            return constraints.slice_len(constraints.min_chunk, remaining);
        }
        let c1 = row_ms + pair_ms * (ctx as f64);
        let raw = if c1 <= 1e-12 && pair_ms <= 1e-12 {
            constraints.max_chunk
        } else {
            // Positive root of `0.5 * pair_ms * r^2 + c1 * r - rem_budget = 0`,
            // written in Citardauq form `2*B / (c1 + sqrt(c1^2 + 2*b*B))` so
            // `pair_ms -> 0` reduces smoothly to `rem_budget / c1`.
            let disc = (c1 * c1 + 2.0 * pair_ms * rem_budget).max(0.0).sqrt();
            let denom = c1 + disc;
            if denom <= 1e-12 {
                constraints.max_chunk
            } else {
                let r = (2.0 * rem_budget / denom).floor();
                if r >= constraints.max_chunk as f64 {
                    constraints.max_chunk
                } else if r <= 0.0 {
                    constraints.min_chunk
                } else {
                    r as usize
                }
            }
        };
        constraints.slice_len(raw, remaining)
    }
}

/// Policy parameters for [`PrefillBudgetScheduler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillBudgetConfig {
    /// Target maximum wall time (ms) for a single contended prefill slice.
    pub target_gap_ms: f64,
    /// Fraction of contended prefill wall time owed back to active decoders.
    pub decode_share: f64,
    /// Upper cap on accumulated decode debt (ms) so waiting newcomers cannot
    /// starve behind a slow cold slice.
    pub max_debt_ms: f64,
    /// Maximum decode steps run in one interleaved burst.
    pub max_decode_steps: usize,
}

impl Default for PrefillBudgetConfig {
    fn default() -> Self {
        Self {
            target_gap_ms: DEFAULT_DECODE_GAP_MS,
            decode_share: DEFAULT_DECODE_SHARE,
            max_debt_ms: DEFAULT_DECODE_GAP_MS * 1.5,
            max_decode_steps: MAX_INTERLEAVED_DECODE_STEPS,
        }
    }
}

/// Coordinates decode-aware prefill slice sizing and decode-time debt across a
/// continuous-batching period.
#[derive(Clone, Debug, Default)]
pub struct PrefillBudgetScheduler {
    config: PrefillBudgetConfig,
    cost: PrefillCostEstimator,
    /// EWMA duration (ms) of one interleaved decode step.
    decode_step_ms: Option<f64>,
    /// Accumulated decode wall time (ms) owed to active decode streams.
    decode_debt_ms: f64,
}

impl PrefillBudgetScheduler {
    pub fn new(config: PrefillBudgetConfig) -> Self {
        Self {
            config,
            cost: PrefillCostEstimator::default(),
            decode_step_ms: None,
            decode_debt_ms: 0.0,
        }
    }

    /// Accesses the underlying prefill cost estimator.
    pub fn cost(&self) -> &PrefillCostEstimator {
        &self.cost
    }

    /// Plans the next prefill slice length.
    ///
    /// When `active_decode_rows == 0` (uncontended), returns the exact normal
    /// full chunk size (`constraints.max_chunk.min(remaining)`) with zero
    /// behavior change. Under contention, picks the largest aligned slice that
    /// fits within [`PrefillBudgetConfig::target_gap_ms`].
    pub fn plan_slice(
        &self,
        constraints: PrefillChunkConstraints,
        active_decode_rows: usize,
        ctx: usize,
        remaining: usize,
    ) -> usize {
        if active_decode_rows == 0 {
            return constraints.max_chunk.min(remaining);
        }
        self.cost.target_rows(constraints, ctx, remaining, self.config.target_gap_ms)
    }

    /// Feeds an observed prefill chunk into the cost estimator.
    pub fn observe_prefill(&mut self, ctx: usize, rows: usize, elapsed_ms: f64) {
        self.cost.observe(ctx, rows, elapsed_ms);
    }

    /// Accrues decode-time debt proportional to a contended prefill slice's
    /// actual wall time, capped at [`PrefillBudgetConfig::max_debt_ms`].
    pub fn accrue_prefill_debt(&mut self, slice_ms: f64) {
        if slice_ms.is_finite() && slice_ms > 0.0 && self.config.decode_share > 0.0 {
            let cap = self.config.max_debt_ms.max(0.0);
            self.decode_debt_ms =
                (self.decode_debt_ms + slice_ms * self.config.decode_share).min(cap);
        }
    }

    /// Whether active decoders are owed a bounded repayment burst.
    pub fn owes_decode(&self) -> bool {
        self.decode_debt_ms > 0.0
    }

    /// Current unpaid decode debt in milliseconds.
    pub fn decode_debt_ms(&self) -> f64 {
        self.decode_debt_ms
    }

    /// Number of interleaved decode steps (`1..=max_decode_steps`) to run to
    /// repay the current decode debt while guaranteeing both decoder progress
    /// and bounded newcomer admission delay.
    pub fn decode_steps_for_debt(&self) -> usize {
        let max_steps = self.config.max_decode_steps.max(1);
        let Some(step_ms) = self.decode_step_ms.filter(|&s| s.is_finite() && s > 0.0)
        else {
            return COLD_START_DECODE_STEPS.min(max_steps);
        };
        let wanted = (self.decode_debt_ms / step_ms).ceil();
        if wanted.is_nan() || wanted <= 1.0 {
            1
        } else if !wanted.is_finite() || wanted >= max_steps as f64 {
            max_steps
        } else {
            wanted as usize
        }
    }

    /// Observed EWMA duration (ms) of one interleaved decode step, if measured.
    pub fn decode_step_ms(&self) -> Option<f64> {
        self.decode_step_ms
    }

    /// Records a completed interleaved decode burst of `steps` steps taking
    /// `elapsed_ms`, updating the per-step EWMA (with `[0.25x, 3.0x]` outlier
    /// clamping) and reducing decode debt.
    pub fn repay_decode(&mut self, steps: usize, elapsed_ms: f64) {
        self.repay_decode_with_sample(steps, elapsed_ms, true);
    }

    /// Like [`Self::repay_decode`], allowing callers to skip updating the
    /// `decode_step_ms` EWMA when a row finished mid-burst (whose `finish_row`
    /// response/session I/O would otherwise inflate per-step estimates).
    pub fn repay_decode_with_sample(
        &mut self,
        steps: usize,
        elapsed_ms: f64,
        update_step_ewma: bool,
    ) {
        if steps == 0 {
            self.decode_debt_ms = 0.0;
            return;
        }
        if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            if update_step_ewma {
                let per_step = elapsed_ms / steps as f64;
                self.decode_step_ms = Some(match self.decode_step_ms {
                    Some(prev) => {
                        let clamped = per_step.clamp(prev * 0.25, prev * 3.0);
                        0.35 * clamped + 0.65 * prev
                    }
                    None => per_step,
                });
            }
            self.decode_debt_ms = (self.decode_debt_ms - elapsed_ms).max(0.0);
        }
    }

    /// Clears unpaid decode debt (called when decoders run freely or after a
    /// capped pre-admission repayment burst so waiting newcomers never starve).
    pub fn clear_debt(&mut self) {
        self.decode_debt_ms = 0.0;
    }
}

/// Only the final chunk of a complete prompt may produce the initial draw.
pub(crate) fn chunks(
    tokens: &[u32],
    rows: usize,
    stop: &dyn Fn() -> bool,
    mut feed: impl FnMut(&[u32], bool) -> Result<()>,
) -> Result<usize> {
    with_lookahead(tokens, rows, stop, |_, part, next| feed(part, next.is_none()))
}

/// Let pipelined models stage the next chunk during the current submission.
/// Peeking must never poll cancellation early or count staged rows as fed.
pub(crate) fn with_lookahead(
    tokens: &[u32],
    rows: usize,
    stop: &dyn Fn() -> bool,
    mut feed: impl FnMut(usize, &[u32], Option<&[u32]>) -> Result<()>,
) -> Result<usize> {
    let mut parts = tokens.chunks(rows).peekable();
    let mut fed = 0;
    let mut index = 0;
    while let Some(part) = parts.next() {
        if stop() {
            break;
        }
        feed(index, part, parts.peek().copied())?;
        fed += part.len();
        index += 1;
    }
    Ok(fed)
}

#[cfg(test)]
#[path = "../../tests/unit/engine/prefill.rs"]
mod tests;
