//! Channel-split calibration and slicing model for concurrent GPU + ANE dense
//! FFN prefill.
//!
//! Ported from Splash's `runtime/ops/AneFfnCalibration.{hpp,cpp}` analytical
//! bandwidth-contention model:
//!
//! - Single-step layer latency at ANE channel share `s` in `(0, 1)`:
//!   `T(s) = max(A(s), G(s) + u * A(s))`
//!   where `A(s)` is the ANE's proportional runtime, `G(s)` is the GPU's
//!   approximately linear runtime on the remaining `1 - s` channels, and `u`
//!   captures the unified-memory bandwidth contention imposed by the ANE on the
//!   concurrent GPU slice.
//! - Two-step pipelined layer latency (halves overlapping mixer work `M`):
//!   `T(s) = max(H(s), M + G(s) + u * H(s))`.
//!
//! Nothing in this module touches Vulkan or `/dev/accel`, so every formula and
//! slicing helper is directly unit-testable on headless hosts.

use anyhow::{Result, ensure};

use crate::ane::{DRM_ANE_CHIP_H15, DRM_ANE_CHIP_H17};
use crate::gguf::GgmlType;

/// Minimum predicted speedup over GPU-alone before enabling a channel split.
pub const MINIMUM_GAIN: f64 = 0.05;

/// Timing noise band for per-chunk comparisons (`minimum_rows`, `slower_nowhere`).
pub const CHUNK_NOISE: f64 = 0.02;

/// Default ANE channel fraction used when `LILY_ANE_GPU_SPLIT=auto` /
/// `LILY_ANE_FFN_SPLIT=auto` (or unset on `dma-buf` + `SYNC_FD` devices) and
/// no on-device calibration timings are supplied yet. Measured on J713 M4 Air
/// (Qwen3.5-4B-Q4_K, 2048p ABBA): `0.84` (83.3% ANE / 16.7% GPU concurrently)
/// reaches 809.2 tok/s vs 711.5 tok/s for 100% ANE (+13.7%, bit-identical
/// greedy digest).
pub const DEFAULT_AUTO_ANE_SHARE: f64 = 0.84;

/// Default token-row ANE fraction for simultaneous ANE `[0..split)` + GPU
/// `[split..M)` prefill on non-matrix-unit H16 (M4) devices.
pub const DEFAULT_TOKEN_SPLIT_ANE_SHARE: f64 = 0.75;

/// Calibrated per-chip default ANE share for channel-split dense FFN prefill
/// (`LILY_ANE_GPU_SPLIT=auto` / unset without on-device timings).
pub fn default_auto_ane_share(chip_family: u32, matrix_units: bool) -> f64 {
    if matrix_units {
        0.50
    } else {
        match chip_family {
            DRM_ANE_CHIP_H15 => 0.78,
            DRM_ANE_CHIP_H17 => 0.80,
            _ => DEFAULT_AUTO_ANE_SHARE,
        }
    }
}

/// Calibrated per-chip default ANE share for simultaneous token-row split
/// prefill (`[0..split)` on ANE, `[split..M)` on GPU).
pub fn default_token_split_ane_share(chip_family: u32, matrix_units: bool) -> f64 {
    if matrix_units {
        0.55
    } else {
        match chip_family {
            DRM_ANE_CHIP_H15 => 0.70,
            _ => DEFAULT_TOKEN_SPLIT_ANE_SHARE,
        }
    }
}

/// Default intermediate-channel split unit (matches Splash's 512-channel unit
/// and covers all standard GGUF block sizes up to `QK_K = 256`).
pub const DEFAULT_SPLIT_UNIT: usize = 512;

/// Default shares probed by two-point calibration (`low`, `high`).
pub const TIMED_SHARES: [f64; 2] = [0.4, 0.8];

/// Parsed `LILY_ANE_FFN_SPLIT` policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SplitPolicy {
    /// Disable channel splitting and run 100% of dense FFN channels on ANE
    /// (`off` / `1.0` — legacy behavior).
    FullAne,
    /// Disable ANE dense FFN offload and run 100% on GPU (`0.0` / `gpu`).
    GpuOnly,
    /// Run a fixed fraction `s` in `(0.0, 1.0)` of intermediate channels on ANE
    /// and `1 - s` concurrently on Borealis Vulkan.
    Explicit(f64),
    /// Use the analytical calibration model when timings are available, or
    /// [`DEFAULT_AUTO_ANE_SHARE`] otherwise (`auto`).
    Auto,
}

impl SplitPolicy {
    /// Short label suitable for logs and checkpoint identity suffixes.
    pub fn label(self) -> String {
        match self {
            Self::FullAne => "1.0".to_string(),
            Self::GpuOnly => "0.0".to_string(),
            Self::Explicit(s) => format!("{s:.4}"),
            Self::Auto => "auto".to_string(),
        }
    }
}

fn parse_split_env_named(var_name: &str, raw: Option<&str>) -> Result<SplitPolicy> {
    let Some(raw) = raw else {
        return Ok(SplitPolicy::Auto);
    };
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Ok(SplitPolicy::Auto);
    }
    match s.as_str() {
        "off" | "full" | "ane" | "1" | "1.0" => return Ok(SplitPolicy::FullAne),
        "0" | "0.0" | "gpu" => return Ok(SplitPolicy::GpuOnly),
        "auto" | "calibrate" => return Ok(SplitPolicy::Auto),
        _ => {}
    }
    let val: f64 = s.parse().map_err(|_| {
        anyhow::anyhow!(
            "invalid {var_name}={raw:?} (expected off, auto, or float in 0.0..=1.0)"
        )
    })?;
    ensure!(
        val.is_finite() && (0.0..=1.0).contains(&val),
        "invalid {var_name}={raw:?} (must be finite in 0.0..=1.0)"
    );
    if val == 0.0 {
        Ok(SplitPolicy::GpuOnly)
    } else if val == 1.0 {
        Ok(SplitPolicy::FullAne)
    } else {
        Ok(SplitPolicy::Explicit(val))
    }
}

/// Parses `LILY_ANE_FFN_SPLIT`.
///
/// - `None` (unset) -> [`SplitPolicy::Auto`] (uses [`DEFAULT_AUTO_ANE_SHARE`]
///   on `dma-buf` + `SYNC_FD`, falling back to [`SplitPolicy::FullAne`] on
///   `mmap` in-place devices).
/// - `"off"` / `"1"` / `"1.0"` / `"full"` / `"ane"` -> [`SplitPolicy::FullAne`].
/// - `"0"` / `"0.0"` / `"gpu"` -> [`SplitPolicy::GpuOnly`].
/// - `"auto"` / `"calibrate"` -> [`SplitPolicy::Auto`].
/// - Finite float in `(0.0, 1.0)` -> [`SplitPolicy::Explicit`].
pub fn parse_split_env(raw: Option<&str>) -> Result<SplitPolicy> {
    parse_split_env_named("LILY_ANE_FFN_SPLIT", raw)
}

/// Parses `LILY_ANE_GPU_SPLIT` with fallback to legacy `LILY_ANE_FFN_SPLIT`.
///
/// When `LILY_ANE_GPU_SPLIT` is set and non-empty, it takes precedence over
/// `LILY_ANE_FFN_SPLIT`.
pub fn parse_gpu_split_env(
    gpu_split: Option<&str>,
    ffn_split: Option<&str>,
) -> Result<SplitPolicy> {
    if crate::env_tuning::parse_nonempty_str(gpu_split).is_some() {
        return parse_split_env_named("LILY_ANE_GPU_SPLIT", gpu_split);
    }
    parse_split_env_named("LILY_ANE_FFN_SPLIT", ffn_split)
}

/// Parses the cached process-wide `LILY_ANE_GPU_SPLIT` / `LILY_ANE_FFN_SPLIT`
/// policy from [`crate::env_tuning::knobs`].
pub fn gpu_split_policy_from_env() -> Result<SplitPolicy> {
    let k = crate::env_tuning::knobs();
    parse_gpu_split_env(k.ane_gpu_split.as_deref(), k.ane_ffn_split.as_deref())
}

/// Greatest common divisor (`gcd(0, b) == b`).
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Least common multiple of two positive integers with saturating overflow guard.
pub fn lcm(a: usize, b: usize) -> Option<usize> {
    if a == 0 || b == 0 {
        return None;
    }
    (a / gcd(a, b)).checked_mul(b)
}

/// Chooses an intermediate-channel split unit aligned to both ANE tiling
/// (`512`, `256`, or `32`) and `down_block_values` (e.g. `32` for Q4_0/Q8_0,
/// `256` for K-quants).
pub fn ane_split_unit(ff: usize, down_block_values: usize) -> usize {
    let block = down_block_values.max(1);
    for base in [DEFAULT_SPLIT_UNIT, 256, 32] {
        if let Some(u) = lcm(base, block)
            && ff >= 2 * u
            && ff.is_multiple_of(u)
        {
            return u;
        }
    }
    lcm(32, block).unwrap_or(block)
}

/// Computes aligned `(i_ane, i_gpu)` channel counts summing to `ff`, using
/// `default_share` when `policy == SplitPolicy::Auto` and no calibrated
/// `model`/`gpu_alone_ms` timings are provided.
///
/// Falls back to `(ff, 0)` when `ff` cannot be split cleanly into at least two
/// aligned `unit`-channel slices (unless `policy == SplitPolicy::GpuOnly`).
pub fn split_channels_for_share(
    ff: usize,
    policy: SplitPolicy,
    unit: usize,
    default_share: f64,
    model: Option<&Model>,
    gpu_alone_ms: Option<f64>,
) -> (usize, usize) {
    match policy {
        SplitPolicy::FullAne => (ff, 0),
        SplitPolicy::GpuOnly => (0, ff),
        SplitPolicy::Explicit(share) => {
            if unit == 0 || !ff.is_multiple_of(unit) || ff < 2 * unit {
                return (ff, 0);
            }
            let units = (ff / unit) as u32;
            match nearest_units(share, units) {
                Ok(u) => {
                    let i_ane = (u as usize) * unit;
                    (i_ane, ff - i_ane)
                }
                Err(_) => (ff, 0),
            }
        }
        SplitPolicy::Auto => {
            if unit == 0 || !ff.is_multiple_of(unit) || ff < 2 * unit {
                return (ff, 0);
            }
            let units = (ff / unit) as u32;
            if let (Some(m), Some(alone)) = (model, gpu_alone_ms) {
                return match choose(m, alone, units, units - 1) {
                    Ok(Some(u)) => {
                        let i_ane = (u as usize) * unit;
                        (i_ane, ff - i_ane)
                    }
                    Ok(None) => (0, ff),
                    Err(_) => (ff, 0),
                };
            }
            match nearest_units(default_share, units) {
                Ok(u) => {
                    let i_ane = (u as usize) * unit;
                    (i_ane, ff - i_ane)
                }
                Err(_) => (ff, 0),
            }
        }
    }
}

/// Computes aligned `(i_ane, i_gpu)` channel counts summing to `ff` using
/// [`DEFAULT_AUTO_ANE_SHARE`].
pub fn split_channels(
    ff: usize,
    policy: SplitPolicy,
    unit: usize,
    model: Option<&Model>,
    gpu_alone_ms: Option<f64>,
) -> (usize, usize) {
    split_channels_for_share(
        ff,
        policy,
        unit,
        DEFAULT_AUTO_ANE_SHARE,
        model,
        gpu_alone_ms,
    )
}

/// Computes the token split point `split` in `0..=m` for simultaneous ANE
/// `[0..split)` + GPU `[split..m)` prefill.
///
/// - Returns `0` when `m == 0` or `policy == SplitPolicy::GpuOnly`.
/// - Returns `m` (full ANE) when `dma-buf` + `SYNC_FD` is unavailable,
///   `chunk_m == 0`, `policy == SplitPolicy::FullAne`, or `m < min_split_rows`.
/// - Otherwise splits `[0..split)` on ANE using whole `chunk_m` launches for
///   `m >= 2 * chunk_m`, or `gpu_tile`-aligned rows for a single ANE launch.
pub fn token_split_ane_rows(
    dmabuf_sync: bool,
    policy: SplitPolicy,
    default_share: f64,
    chunk_m: usize,
    gpu_tile: usize,
    min_split_rows: usize,
    m: usize,
) -> usize {
    if m == 0 {
        return 0;
    }
    let share = match policy {
        SplitPolicy::GpuOnly => return 0,
        SplitPolicy::FullAne => return m,
        SplitPolicy::Explicit(s) => s,
        SplitPolicy::Auto => default_share,
    };
    if !dmabuf_sync || chunk_m == 0 || m < min_split_rows || !share.is_finite() {
        return m;
    }
    if share <= 0.0 {
        return 0;
    }
    if share >= 1.0 {
        return m;
    }
    let target = ((m as f64) * share).floor() as usize;
    if m >= chunk_m.saturating_mul(2) {
        (target / chunk_m).max(1).saturating_mul(chunk_m).min(m)
    } else {
        let tile = gpu_tile.max(1);
        let upper = chunk_m.min(m);
        let lower = tile.min(upper);
        ((target / tile) * tile).clamp(lower, upper)
    }
}

/// Validates that a duration in milliseconds is finite and strictly positive.
pub fn usable(milliseconds: f64) -> Result<f64> {
    ensure!(
        milliseconds > 0.0 && milliseconds.is_finite(),
        "calibration timings are not usable ({milliseconds})"
    );
    Ok(milliseconds)
}

/// Rounds `share` in `(0, 1)` to the nearest ANE unit count in
/// `1..=(units - 1)`.
pub fn nearest_units(share: f64, units: u32) -> Result<u32> {
    ensure!(
        share > 0.0 && share < 1.0 && share.is_finite() && units >= 2,
        "ANE FFN share {share} must lie in (0, 1) of two units or more (units={units})"
    );
    let rounded = (share * f64::from(units)).round() as i64;
    Ok(rounded.clamp(1, i64::from(units - 1)) as u32)
}

/// Per-layer timings (ms) at a single ANE channel share.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub share: f64,
    pub gpu: f64,
    pub split: f64,
    pub alone: f64,
}

/// Full calibration timing bundle (low & high shares, GPU-alone reference,
/// half-row high-share ANE step, and non-FFN mixer time).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timings {
    pub low: Timing,
    pub high: Timing,
    pub gpu_alone: f64,
    pub high_half: f64,
    pub mixer: f64,
}

/// Affine function `at0 + slope * share`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Line {
    pub at0: f64,
    pub slope: f64,
}

impl Line {
    #[inline]
    pub fn eval(self, share: f64) -> f64 {
        self.at0 + self.slope * share
    }
}

/// Bandwidth-contention timing model for a channel-split dense FFN layer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Model {
    pub gpu: Line,
    pub ane: Line,
    pub halves: Line,
    pub u: f64,
    pub mixer: f64,
}

impl Model {
    /// Evaluates predicted layer time `T(share)` in milliseconds.
    ///
    /// Propagates `NaN` if either branch is `NaN`, matching Splash.
    pub fn eval(&self, share: f64) -> f64 {
        let a = if self.halves.slope != 0.0 {
            self.halves.eval(share)
        } else {
            self.ane.eval(share)
        };
        let g = self.mixer + self.gpu.eval(share) + self.u * a;
        if a.is_nan() || g.is_nan() {
            f64::NAN
        } else if a > g {
            a
        } else {
            g
        }
    }
}

/// Fits a single-step model through `low` and `high` share timings.
pub fn fit(low: &Timing, high: &Timing) -> Result<Model> {
    ensure!(
        low.share > 0.0 && low.share < high.share && high.share.is_finite(),
        "ANE FFN calibration needs low.share ({}) < high.share ({})",
        low.share,
        high.share
    );
    let slope = (high.gpu - low.gpu) / (high.share - low.share);
    let model = Model {
        gpu: Line { at0: low.gpu - slope * low.share, slope },
        ane: Line { at0: 0.0, slope: high.split / high.share },
        halves: Line::default(),
        u: 0.0,
        mixer: 0.0,
    };
    Ok(refit(model, low.share, low.split))
}

/// Extends a single-step model with two-step pipelined half-chunk timings and
/// mixer latency.
pub fn two_steps(mut one_step: Model, timings: &Timings) -> Result<Model> {
    ensure!(
        timings.mixer >= 0.0 && timings.mixer.is_finite(),
        "ANE FFN calibration mixer ({}) is not usable",
        timings.mixer
    );
    ensure!(
        timings.high.share > 0.0 && timings.high.share.is_finite(),
        "ANE FFN calibration high share ({}) is not usable",
        timings.high.share
    );
    let half = usable(timings.high_half)?;
    one_step.halves = Line { at0: 0.0, slope: 2.0 * half / timings.high.share };
    one_step.mixer = timings.mixer;
    Ok(one_step)
}

/// Refits bandwidth-contention factor `u` from an observed split layer time at
/// `share`, when the GPU branch dominates there.
pub fn refit(mut model: Model, share: f64, split: f64) -> Model {
    let gpu = model.gpu.eval(share);
    let ane = model.ane.eval(share);
    if gpu > ane && ane > 0.0 && ane.is_finite() {
        model.u = ((split - gpu) / ane).clamp(0.0, 1.0);
    }
    model
}

/// Chooses the ANE channel unit count in `1..=max_ane_units` minimizing the
/// worst-case latency across `(u - 1, u, u + 1)`, returning `None` if the
/// predicted gain over `gpu_alone_ms` is below [`MINIMUM_GAIN`].
pub fn choose(
    model: &Model,
    gpu_alone_ms: f64,
    units: u32,
    max_ane_units: u32,
) -> Result<Option<u32>> {
    ensure!(
        max_ane_units > 0 && max_ane_units < units,
        "ANE FFN choice has no feasible units (max={max_ane_units}, units={units})"
    );
    let mut at = vec![0.0f64; units as usize];
    for (ane_units, slot) in at.iter_mut().enumerate().skip(1) {
        let t = model.eval(ane_units as f64 / f64::from(units));
        if !(t > 0.0 && t.is_finite()) {
            return Ok(None);
        }
        *slot = t;
    }
    let longest = |u: u32| {
        let prev = u.saturating_sub(1).max(1) as usize;
        let curr = u as usize;
        let next = (u + 1).min(units - 1) as usize;
        at[curr].max(at[prev]).max(at[next])
    };
    let mut chosen = 1u32;
    let mut best = longest(1);
    for u in 2..=max_ane_units {
        let cand = longest(u);
        if cand < best {
            chosen = u;
            best = cand;
        }
    }
    if !at[chosen as usize].is_finite()
        || !gpu_alone_ms.is_finite()
        || at[chosen as usize] > (1.0 - MINIMUM_GAIN) * gpu_alone_ms
    {
        return Ok(None);
    }
    Ok(Some(chosen))
}

/// GPU-alone FFN layer timing at one row count.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChunkGpuTiming {
    pub rows: u32,
    pub milliseconds: f64,
}

/// Split FFN layer timing for a function covering `least..=rows`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChunkFunctionTiming {
    pub least: u32,
    pub rows: u32,
    pub split: f64,
}

/// Per-chunk timings ordered from the largest function down.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChunkTimings {
    pub gpu: [ChunkGpuTiming; 2],
    pub functions: Vec<ChunkFunctionTiming>,
}

fn gpu_alone_line(gpu: &[ChunkGpuTiming; 2]) -> Line {
    let [low, high] = gpu;
    let slope =
        (high.milliseconds - low.milliseconds) / f64::from(high.rows - low.rows);
    Line { at0: low.milliseconds - slope * f64::from(low.rows), slope }
}

fn function_layer(timings: &ChunkTimings, rows: u32) -> f64 {
    timings
        .functions
        .iter()
        .find(|f| f.least <= rows && rows <= f.rows)
        .map_or(f64::INFINITY, |f| f.split)
}

/// Smallest chunk row count from which every larger chunk splits within
/// [`CHUNK_NOISE`] of GPU-alone.
pub fn minimum_rows(timings: &ChunkTimings) -> Result<Option<u32>> {
    let [low, high] = timings.gpu;
    let functions = &timings.functions;
    let mut ordered = !functions.is_empty() && low.rows < high.rows;
    for (idx, f) in functions.iter().enumerate() {
        if !ordered {
            break;
        }
        ordered = f.least > 0
            && f.least <= f.rows
            && (idx == 0 || f.rows.checked_add(1) == Some(functions[idx - 1].least));
    }
    ensure!(ordered, "ANE FFN chunks are not ordered contiguous function ranges");
    let gpu = gpu_alone_line(&timings.gpu);
    let mut minimum = None;
    for f in functions {
        for rows in (f.least..=f.rows).rev() {
            let limit = (1.0 + CHUNK_NOISE) * gpu.eval(f64::from(rows));
            if f.split.is_nan() || limit.is_nan() || f.split > limit {
                return Ok(minimum);
            }
            minimum = Some(rows);
        }
    }
    Ok(minimum)
}

/// Returns whether `candidate` splits every chunk `incumbent` splits, none more
/// than [`CHUNK_NOISE`] slower.
pub fn slower_nowhere(
    candidate: &ChunkTimings,
    incumbent: &ChunkTimings,
) -> Result<bool> {
    let cand_least = minimum_rows(candidate)?;
    let inc_least = minimum_rows(incumbent)?;
    let Some(inc_least) = inc_least else {
        return Ok(true);
    };
    let Some(cand_least) = cand_least else {
        return Ok(false);
    };
    if cand_least > inc_least {
        return Ok(false);
    }
    let top = incumbent.functions[0].rows;
    for rows in inc_least..=top {
        let cand = function_layer(candidate, rows);
        let limit = (1.0 + CHUNK_NOISE) * function_layer(incumbent, rows);
        if cand.is_nan() || limit.is_nan() || cand > limit {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Runtime circuit breaker comparing ANE evaluation time against GPU-alone.
#[derive(Clone, Copy, Debug, Default)]
pub struct Breaker {
    gpu: Option<Line>,
    mixer: f64,
    most_rows: u32,
}

impl Breaker {
    /// Breaker that never trips.
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn new(gpu: &[ChunkGpuTiming; 2], mixer: f64) -> Result<Self> {
        let [low, high] = gpu;
        ensure!(
            low.rows < high.rows,
            "ANE FFN breaker needs GPU alone at ascending row counts"
        );
        ensure!(
            mixer >= 0.0 && mixer.is_finite(),
            "ANE FFN breaker mixer ({mixer}) is not usable"
        );
        let _ = usable(low.milliseconds)?;
        let _ = usable(high.milliseconds)?;
        Ok(Self { gpu: Some(gpu_alone_line(gpu)), mixer, most_rows: high.rows })
    }

    pub fn alone(&self, rows: u32, layers: u32, pipelined: bool) -> Option<f64> {
        let gpu = self.gpu?;
        let mixer_term = if pipelined {
            self.mixer * f64::from(rows) / f64::from(self.most_rows)
        } else {
            0.0
        };
        Some(f64::from(layers) * (gpu.eval(f64::from(rows)) + mixer_term))
    }

    pub fn judge(
        &self,
        rows: u32,
        layers: u32,
        pipelined: bool,
        milliseconds: f64,
    ) -> Option<String> {
        let gpu = self.gpu?;
        let alone = self.alone(rows, layers, pipelined)?;
        let ratio = milliseconds / alone;
        if ratio.is_nan() || ratio < 1.0 {
            return None;
        }
        let most = gpu.eval(f64::from(self.most_rows));
        Some(format!(
            "losing to GPU alone ({:.1} ms on ANE per {}-row layer vs {:.1} ms on GPU alone)",
            ratio * most,
            self.most_rows,
            most
        ))
    }
}

/// Outcome of a completed command under [`Pause`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseVerdict {
    Kept,
    Paused,
    Stopped,
}

/// Hysteresis pause before permanently disabling a losing split.
#[derive(Clone, Copy, Debug)]
pub struct Pause {
    until_secs: Option<f64>,
    length_secs: f64,
    probing: bool,
}

impl Pause {
    pub const DEFAULT_LENGTH_SECS: f64 = 300.0;

    pub fn new(length_secs: f64) -> Self {
        Self { until_secs: None, length_secs, probing: false }
    }

    pub fn paused(&self) -> bool {
        self.until_secs.is_some()
    }

    pub fn finished(
        &mut self,
        now_secs: f64,
        split: bool,
        losing: bool,
    ) -> PauseVerdict {
        if let Some(until) = self.until_secs
            && now_secs >= until
        {
            self.until_secs = None;
            self.probing = true;
        }
        if !split {
            return PauseVerdict::Kept;
        }
        if !losing {
            self.probing = false;
            return PauseVerdict::Kept;
        }
        if std::mem::replace(&mut self.probing, false) {
            return PauseVerdict::Stopped;
        }
        self.until_secs = Some(now_secs + self.length_secs);
        PauseVerdict::Paused
    }
}

/// Blame attribution for a slow split command buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Late {
    NeuralEngine,
    Gpu,
}

/// Attributes a stalled split command (>1 s and >10x median buffer) to ANE or GPU.
pub fn late(
    longest_buffer: f64,
    median_buffer: f64,
    longest_evaluation: f64,
) -> Option<Late> {
    if !(longest_buffer > 1.0 && longest_buffer > 10.0 * median_buffer) {
        return None;
    }
    if longest_evaluation >= (longest_buffer - median_buffer) / 2.0 {
        Some(Late::NeuralEngine)
    } else {
        Some(Late::Gpu)
    }
}

/// Returns whether a split command appears to have shared the GPU with another
/// process (`gpu - encode >= 3 * alone`).
pub fn shared(gpu_ms: f64, encode_ms: f64, alone_ms: f64) -> bool {
    gpu_ms - encode_ms >= 3.0 * alone_ms
}

/// Extracts row-major channel slice `start..start + len` from dense F32
/// SwiGLU/GeGLU matrices:
/// - `gate[start..start + len, :]` (`[len, hidden]`)
/// - `up[start..start + len, :]` (`[len, hidden]`)
/// - `down[:, start..start + len]` (`[hidden, len]`).
pub fn slice_f32_channel_range(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    hidden: usize,
    ff: usize,
    start: usize,
    len: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    ensure!(len > 0 && hidden > 0 && ff > 0, "empty channel slice shape");
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("channel slice range overflow"))?;
    ensure!(end <= ff, "channel slice {start}..{end} exceeds ff={ff}");
    let expected = ff
        .checked_mul(hidden)
        .ok_or_else(|| anyhow::anyhow!("FFN weight size overflow"))?;
    ensure!(
        gate.len() == expected && up.len() == expected && down.len() == expected,
        "FFN weight len mismatch (gate={}, up={}, down={}, expected={expected})",
        gate.len(),
        up.len(),
        down.len()
    );
    let row_start = start * hidden;
    let row_end = end * hidden;
    let gate_s = gate[row_start..row_end].to_vec();
    let up_s = up[row_start..row_end].to_vec();
    let mut down_s = Vec::with_capacity(hidden * len);
    for r in 0..hidden {
        let base = r * ff;
        down_s.extend_from_slice(&down[base + start..base + end]);
    }
    Ok((gate_s, up_s, down_s))
}

/// Extracts a lossless, block-aligned raw quantized column slice
/// `col_start..col_start + col_len` from a row-major `[rows, total_cols]` matrix
/// of `ty` (e.g. `down[:, I_ane..I]` for concurrent Borealis execution).
pub fn slice_quant_cols(
    src: &[u8],
    ty: GgmlType,
    rows: usize,
    total_cols: usize,
    col_start: usize,
    col_len: usize,
) -> Result<Vec<u8>> {
    let bv = ty.block_values();
    let bb = ty.block_bytes();
    ensure!(col_len > 0 && rows > 0, "empty quantized column slice");
    let col_end = col_start
        .checked_add(col_len)
        .ok_or_else(|| anyhow::anyhow!("quantized column slice overflow"))?;
    ensure!(
        col_end <= total_cols,
        "quantized column slice {col_start}..{col_end} exceeds total_cols={total_cols}"
    );
    ensure!(
        total_cols.is_multiple_of(bv)
            && col_start.is_multiple_of(bv)
            && col_len.is_multiple_of(bv),
        "{ty:?} column slice {col_start}..{col_end} (of {total_cols}) is not aligned to block size {bv}"
    );
    let full_row_bytes = ty.row_bytes(total_cols)?;
    let out_row_bytes = ty.row_bytes(col_len)?;
    let start_byte = (col_start / bv)
        .checked_mul(bb)
        .ok_or_else(|| anyhow::anyhow!("quantized column start byte overflow"))?;
    let need_src = rows
        .checked_mul(full_row_bytes)
        .ok_or_else(|| anyhow::anyhow!("quantized source size overflow"))?;
    ensure!(
        src.len() >= need_src,
        "quantized source buffer too small: {} < {need_src}",
        src.len()
    );
    let need_dst = rows
        .checked_mul(out_row_bytes)
        .ok_or_else(|| anyhow::anyhow!("quantized destination size overflow"))?;
    let mut dst = Vec::with_capacity(need_dst);
    for r in 0..rows {
        let base = r * full_row_bytes + start_byte;
        dst.extend_from_slice(&src[base..base + out_row_bytes]);
    }
    Ok(dst)
}

#[cfg(test)]
#[path = "../../../tests/unit/ane_ffn_calibration.rs"]
mod tests;
