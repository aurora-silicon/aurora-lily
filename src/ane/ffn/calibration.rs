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

use std::sync::Mutex;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::ane::{DRM_ANE_CHIP_H15, DRM_ANE_CHIP_H17};
use crate::gguf::GgmlType;

/// Minimum predicted speedup over GPU-alone before enabling a channel split.
pub const MINIMUM_GAIN: f64 = 0.05;

/// Timing noise band for per-chunk comparisons (`minimum_rows`, `slower_nowhere`).
pub const CHUNK_NOISE: f64 = 0.02;

/// Number of timed iterations collected per measurement in the two-point ANE
/// channel calibration probe (after one untimed warmup pass).
pub const PROBE_SAMPLES: usize = 5;

/// Schema version embedded in persisted ANE channel calibration records.
pub const CHANNEL_CALIBRATION_VERSION: u32 = 1;

/// Maximum relative spread `(p_high - p_low) / median` across the trimmed inner
/// samples before treating a timing measurement as noisy/inconclusive.
pub const MAX_SAMPLE_SPREAD: f64 = 0.25;

/// Relative tolerance for monotonicity checks between low and high probe points.
pub const MONOTONICITY_NOISE: f64 = 0.08;

/// Maximum plausible single-layer probe duration in nanoseconds (60 s).
const MAX_SAMPLE_NS: u64 = 60_000_000_000;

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

/// Returns whether the effective split env knob explicitly requested
/// `"calibrate"` (as opposed to unset, `"auto"`, or an explicit fixed ratio).
pub fn is_explicit_calibrate_env(
    gpu_split: Option<&str>,
    ffn_split: Option<&str>,
) -> bool {
    let raw = if let Some(s) = crate::env_tuning::parse_nonempty_str(gpu_split) {
        Some(s)
    } else {
        crate::env_tuning::parse_nonempty_str(ffn_split)
    };
    raw.is_some_and(|s| s.trim().eq_ignore_ascii_case("calibrate"))
}

/// Returns whether the process-wide split env knob explicitly requested
/// `"calibrate"`.
pub fn explicit_calibrate_from_env() -> bool {
    let k = crate::env_tuning::knobs();
    is_explicit_calibrate_env(k.ane_gpu_split.as_deref(), k.ane_ffn_split.as_deref())
}

/// Returns whether `policy` allows automatic two-point calibration probing
/// (explicit ratios, `FullAne`, and `GpuOnly` always bypass probing).
pub fn policy_allows_calibration(policy: SplitPolicy) -> bool {
    policy == SplitPolicy::Auto
}

/// Selects the two distinct ANE unit counts `(low_units, high_units)` to probe
/// for a layer with `units = ff / split_unit` total units (`units >= 3`),
/// matching Splash's `TIMED_SHARES = [0.4, 0.8]` rule with `low <= ceil(high/2)`.
pub fn probe_unit_pair(units: u32) -> Option<(u32, u32)> {
    if units < 3 {
        return None;
    }
    let high = nearest_units(TIMED_SHARES[1], units).ok()?;
    let mut low = nearest_units(TIMED_SHARES[0], units).ok()?;
    let max_low = high.div_ceil(2);
    if low > max_low {
        low = max_low;
    }
    if low >= high {
        low = high.saturating_sub(1);
    }
    (low >= 1 && low < high && high < units).then_some((low, high))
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
                let full_ane_ms = m.ane.eval(1.0);
                let full_ane_beats_gpu = full_ane_ms > 0.0
                    && full_ane_ms.is_finite()
                    && alone.is_finite()
                    && full_ane_ms <= (1.0 - MINIMUM_GAIN) * alone;
                return match choose(m, alone, units, units - 1) {
                    Ok(Some(u)) => {
                        let split_ms = m.eval(f64::from(u) / f64::from(units));
                        if full_ane_beats_gpu
                            && split_ms.is_finite()
                            && full_ane_ms < split_ms * (1.0 - CHUNK_NOISE)
                        {
                            (ff, 0)
                        } else {
                            let i_ane = (u as usize) * unit;
                            (i_ane, ff - i_ane)
                        }
                    }
                    Ok(None) => {
                        if full_ane_beats_gpu {
                            (ff, 0)
                        } else {
                            (0, ff)
                        }
                    }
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

/// Key identifying the hardware, drivers, interop mode, and representative
/// dense FFN shape/quantization for cached ANE channel-split probe timings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AneChannelCacheKey {
    pub vk_fingerprint: String,
    pub ane_driver_name: String,
    pub ane_driver_desc: String,
    pub ane_drm_major: i32,
    pub ane_drm_minor: i32,
    pub ane_abi_version: u32,
    pub ane_chip_family: u32,
    pub ane_cap_flags: u64,
    pub dmabuf_sync: bool,
    pub no_subgraph: bool,
    pub chunk_m: usize,
    pub ane_quant: String,
    pub hidden: usize,
    pub ff: usize,
    pub split_unit: usize,
    pub gate_ty: String,
    pub up_ty: String,
    pub down_ty: String,
    pub env_tuning: Vec<(String, String)>,
}

impl AneChannelCacheKey {
    /// Stable filename stem (`ane-ffn-channel-v1-<sha256>`) derived from every
    /// field in this key so cache entries invalidate across driver, device,
    /// shape, quantization, or kernel-tuning changes.
    pub fn cache_filename_stem(&self) -> String {
        let serialized = serde_json::to_vec(self).unwrap_or_default();
        let mut payload = Vec::with_capacity(serialized.len() + 32);
        payload.extend_from_slice(b"ane-ffn-channel-v");
        payload.extend_from_slice(CHANNEL_CALIBRATION_VERSION.to_string().as_bytes());
        payload.push(b';');
        payload.extend_from_slice(std::env::consts::OS.as_bytes());
        payload.push(b';');
        payload.extend_from_slice(&serialized);
        let hash = crate::sha256::hex(&crate::sha256::sha256(&payload));
        format!("ane-ffn-channel-v{CHANNEL_CALIBRATION_VERSION}-{hash}")
    }
}

/// Raw nanosecond timings measured at one probed ANE channel unit count.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelPointSamples {
    pub ane_units: u32,
    pub gpu_ns: [u64; PROBE_SAMPLES],
    pub ane_ns: [u64; PROBE_SAMPLES],
    pub split_ns: [u64; PROBE_SAMPLES],
}

/// Raw nanosecond timings collected by a two-point single-layer channel probe,
/// plus optional direct neighbor verification points around the predicted
/// optimum. Only raw timings are persisted; validation, fitting, and channel
/// selection run identically on fresh measurements and cache hits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelCalibrationSamples {
    pub version: u32,
    pub key: AneChannelCacheKey,
    pub units: u32,
    pub gpu_alone_ns: [u64; PROBE_SAMPLES],
    pub low: ChannelPointSamples,
    pub high: ChannelPointSamples,
    #[serde(default)]
    pub refine: Vec<ChannelPointSamples>,
}

/// Outcome of direct hardware verification (`refine` points) in [`MeasuredFit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VerifiedSplit {
    /// No refinement points were probed; defer to the two-point analytical model.
    Unverified,
    /// A directly measured split beat GPU-alone by at least [`MINIMUM_GAIN`].
    Split { units: u32, split_ms: f64 },
    /// Refinement points were measured, but no measured split beat GPU-alone by
    /// at least [`MINIMUM_GAIN`].
    NoSplitBeatsGpu,
}

/// Validated two-point fit ready to feed into [`choose_measured_channels`] or
/// [`split_channels_for_share`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredFit {
    pub model: Model,
    pub gpu_alone_ms: f64,
    pub low_share: f64,
    pub high_share: f64,
    pub low_gpu_ms: f64,
    pub high_gpu_ms: f64,
    pub low_ane_ms: f64,
    pub high_ane_ms: f64,
    pub low_split_ms: f64,
    pub high_split_ms: f64,
    /// Tri-state result of direct hardware verification when `refine` points
    /// were measured (catches non-linear ANE HWX tiling cliffs past the
    /// two-point fit and prevents falling back to a refuted linear prediction).
    pub verified: VerifiedSplit,
    /// Maximum isolated ANE latency (ms) observed across all probed points.
    pub max_measured_ane_ms: f64,
}

/// Selects up to 2 unprobed ANE unit counts around the two-point model's
/// predicted optimum to verify directly on hardware (catching non-linear ANE
/// HWX tiling or L2 slice cliffs).
pub fn refinement_units(
    fit: &MeasuredFit,
    units: u32,
    low_units: u32,
    high_units: u32,
) -> Vec<u32> {
    if units < 3 {
        return Vec::new();
    }
    let Ok(Some(u_pred)) = choose(&fit.model, fit.gpu_alone_ms, units, units - 1)
    else {
        return Vec::new();
    };
    let mut u_min = 1u32;
    let mut best_t = fit.model.eval(1.0 / f64::from(units));
    for u in 2..units {
        let t = fit.model.eval(f64::from(u) / f64::from(units));
        if t.is_finite() && (!best_t.is_finite() || t < best_t) {
            best_t = t;
            u_min = u;
        }
    }
    let prev = (u_pred > 1).then_some(u_pred - 1);
    let next = (u_pred + 1 < units).then_some(u_pred + 1);
    let (better_nbr, other_nbr) = match (prev, next) {
        (Some(p), Some(n)) => {
            let tp = fit.model.eval(f64::from(p) / f64::from(units));
            let tn = fit.model.eval(f64::from(n) / f64::from(units));
            // Prefer smaller ANE share within CHUNK_NOISE (faster on partial chunks).
            if tp <= tn * (1.0 + CHUNK_NOISE) {
                (Some(p), Some(n))
            } else {
                (Some(n), Some(p))
            }
        }
        (Some(p), None) => (Some(p), None),
        (None, Some(n)) => (Some(n), None),
        (None, None) => (None, None),
    };
    let mut out = Vec::with_capacity(2);
    for cand in [Some(u_pred), Some(u_min), better_nbr, other_nbr].into_iter().flatten()
    {
        if cand >= 1
            && cand < units
            && cand != low_units
            && cand != high_units
            && !out.contains(&cand)
        {
            out.push(cand);
            if out.len() == 2 {
                break;
            }
        }
    }
    out
}

/// Returns one adjacent unprobed unit when the fastest directly-measured point
/// so far is unbracketed on the improving side (e.g. two-point extrapolation
/// overshot a non-linear ANE tiling cliff, `u + 1` was slower than `u`, and
/// `u - 1` has not been measured yet). Returns `None` once the optimum is
/// bracketed on both sides.
pub fn next_bracket_unit(samples: &ChannelCalibrationSamples) -> Option<u32> {
    let mut measured: Vec<(u32, f64)> = Vec::with_capacity(2 + samples.refine.len());
    for pt in std::iter::once(&samples.low)
        .chain(std::iter::once(&samples.high))
        .chain(samples.refine.iter())
    {
        if let Ok(split_ms) = sample_median_ms(&pt.split_ns) {
            measured.push((pt.ane_units, split_ms));
        }
    }
    let &(u_best, s_best) = measured.iter().min_by(|a, b| a.1.total_cmp(&b.1))?;
    let split_at = |u: u32| measured.iter().find(|&&(k, _)| k == u).map(|&(_, s)| s);
    let prev = (u_best > 1).then_some(u_best - 1);
    let next = u_best.checked_add(1).filter(|&n| n < samples.units);
    if let Some(p) = prev
        && split_at(p).is_none()
        && next.and_then(split_at).is_some_and(|sn| sn >= s_best)
    {
        return Some(p);
    }
    if let Some(n) = next
        && split_at(n).is_none()
        && prev.and_then(split_at).is_some_and(|sp| sp >= s_best)
    {
        return Some(n);
    }
    None
}

/// Computes aligned `(i_ane, i_gpu)` channel counts using `fit` (preferring
/// directly verified hardware measurements from `refine` when present, while
/// honoring explicit user policies and falling back cleanly to `default_share`).
pub fn choose_measured_channels(
    ff: usize,
    policy: SplitPolicy,
    unit: usize,
    default_share: f64,
    fit: Option<&MeasuredFit>,
) -> (usize, usize) {
    let Some(fit) = fit else {
        return split_channels_for_share(ff, policy, unit, default_share, None, None);
    };
    if policy != SplitPolicy::Auto {
        return split_channels_for_share(
            ff,
            policy,
            unit,
            default_share,
            Some(&fit.model),
            Some(fit.gpu_alone_ms),
        );
    }
    if unit == 0 || !ff.is_multiple_of(unit) || ff < 2 * unit {
        return (ff, 0);
    }
    // Never let a linearly extrapolated full-ANE estimate undercut a higher
    // measured ANE runtime (e.g. an ANE tiling cliff).
    let full_ane_ms = fit.model.ane.eval(1.0).max(fit.max_measured_ane_ms);
    let full_ane_beats_gpu = full_ane_ms > 0.0
        && full_ane_ms.is_finite()
        && fit.gpu_alone_ms.is_finite()
        && full_ane_ms <= (1.0 - MINIMUM_GAIN) * fit.gpu_alone_ms;
    match fit.verified {
        VerifiedSplit::Split { units: u, split_ms } => {
            let i_ane = (u as usize) * unit;
            if i_ane > 0 && i_ane < ff {
                if full_ane_beats_gpu
                    && split_ms.is_finite()
                    && full_ane_ms < split_ms * (1.0 - CHUNK_NOISE)
                {
                    return (ff, 0);
                }
                return (i_ane, ff - i_ane);
            }
        }
        VerifiedSplit::NoSplitBeatsGpu => {
            // Direct refinement refuted splitting; choose full ANE iff it beats
            // GPU-alone by MINIMUM_GAIN, otherwise GPU-only (never fall back to
            // the refuted unrefined linear model).
            return if full_ane_beats_gpu { (ff, 0) } else { (0, ff) };
        }
        VerifiedSplit::Unverified => {}
    }
    split_channels_for_share(
        ff,
        policy,
        unit,
        default_share,
        Some(&fit.model),
        Some(fit.gpu_alone_ms),
    )
}

/// Validates one probed point's unit bounds, trimmed sample spreads, and
/// concurrent-split lower bound, returning `(gpu_ms, ane_ms, split_ms)`.
pub fn validate_channel_point(
    pt: &ChannelPointSamples,
    units: u32,
) -> Result<(f64, f64, f64)> {
    ensure!(
        pt.ane_units >= 1 && pt.ane_units < units,
        "invalid refinement unit {} for units={units}",
        pt.ane_units
    );
    let gpu_ms = sample_median_ms(&pt.gpu_ns)?;
    let ane_ms = sample_median_ms(&pt.ane_ns)?;
    let split_ms = sample_median_ms(&pt.split_ns)?;
    let min_split = gpu_ms.max(ane_ms) * (1.0 - MAX_SAMPLE_SPREAD);
    ensure!(
        split_ms >= min_split,
        "refinement split at {} faster than lower bound ({split_ms:.3}ms vs {min_split:.3}ms)",
        pt.ane_units
    );
    Ok((gpu_ms, ane_ms, split_ms))
}

/// Validates a raw nanosecond sample array and returns its median in
/// milliseconds if all samples are in-range and the trimmed inner spread
/// (`(s[3] - s[1]) / s[2]`) stays within [`MAX_SAMPLE_SPREAD`].
pub fn sample_median_ms(samples: &[u64; PROBE_SAMPLES]) -> Result<f64> {
    ensure!(
        samples.iter().all(|&t| (1..MAX_SAMPLE_NS).contains(&t)),
        "calibration sample out of valid range: {samples:?}"
    );
    let mut sorted = *samples;
    sorted.sort_unstable();
    let median = sorted[PROBE_SAMPLES / 2] as f64;
    let spread = (sorted[PROBE_SAMPLES - 2] - sorted[1]) as f64 / median;
    ensure!(
        spread.is_finite() && spread <= MAX_SAMPLE_SPREAD,
        "calibration sample spread {:.3} exceeds {:.2} ({sorted:?})",
        spread,
        MAX_SAMPLE_SPREAD
    );
    usable(median / 1e6)
}

/// Validates raw two-point probe samples and fits GPU, ANE, and memory
/// bandwidth-contention (`u`) costs into a [`Model`].
///
/// Measuring isolated GPU, isolated ANE, and concurrent split latencies at both
/// shares avoids misattributing a GPU-dominated `high.split` to ANE time on
/// devices where ANE is much faster than the GPU (such as M4 Air) while still
/// measuring `u` accurately from whichever point(s) are GPU+contention-bound.
pub fn fit_measured(samples: &ChannelCalibrationSamples) -> Result<MeasuredFit> {
    ensure!(
        samples.version == CHANNEL_CALIBRATION_VERSION,
        "unsupported channel calibration version {} (expected {CHANNEL_CALIBRATION_VERSION})",
        samples.version
    );
    ensure!(
        samples.units >= 3
            && samples.low.ane_units >= 1
            && samples.low.ane_units < samples.high.ane_units
            && samples.high.ane_units < samples.units,
        "invalid channel calibration unit bounds (low={}, high={}, units={})",
        samples.low.ane_units,
        samples.high.ane_units,
        samples.units
    );

    let gpu_alone_ms = sample_median_ms(&samples.gpu_alone_ns)?;
    let low_gpu_ms = sample_median_ms(&samples.low.gpu_ns)?;
    let low_ane_ms = sample_median_ms(&samples.low.ane_ns)?;
    let low_split_ms = sample_median_ms(&samples.low.split_ns)?;
    let high_gpu_ms = sample_median_ms(&samples.high.gpu_ns)?;
    let high_ane_ms = sample_median_ms(&samples.high.ane_ns)?;
    let high_split_ms = sample_median_ms(&samples.high.split_ns)?;

    // Reject inverted or severely distorted measurements so the caller falls
    // back cleanly to the analytical default.
    ensure!(
        high_gpu_ms < low_gpu_ms,
        "GPU slice did not get faster at higher ANE share (low={low_gpu_ms:.3}ms, high={high_gpu_ms:.3}ms)"
    );
    ensure!(
        low_gpu_ms <= gpu_alone_ms * (1.0 + MONOTONICITY_NOISE),
        "low-share GPU slice ({low_gpu_ms:.3}ms) exceeded GPU-alone ({gpu_alone_ms:.3}ms)"
    );
    ensure!(
        high_ane_ms > low_ane_ms,
        "ANE slice did not scale upward at higher ANE share (low={low_ane_ms:.3}ms, high={high_ane_ms:.3}ms)"
    );
    let min_low_split = low_gpu_ms.max(low_ane_ms) * (1.0 - MAX_SAMPLE_SPREAD);
    let min_high_split = high_gpu_ms.max(high_ane_ms) * (1.0 - MAX_SAMPLE_SPREAD);
    ensure!(
        low_split_ms >= min_low_split && high_split_ms >= min_high_split,
        "concurrent split faster than lower bound (low={low_split_ms:.3}ms vs {min_low_split:.3}ms, high={high_split_ms:.3}ms vs {min_high_split:.3}ms)"
    );

    let low_share = f64::from(samples.low.ane_units) / f64::from(samples.units);
    let high_share = f64::from(samples.high.ane_units) / f64::from(samples.units);
    let ds = high_share - low_share;

    let gpu_slope = (high_gpu_ms - low_gpu_ms) / ds;
    let gpu_at0 = low_gpu_ms - gpu_slope * low_share;
    ensure!(
        gpu_at0 > 0.0
            && gpu_at0.is_finite()
            && gpu_slope < 0.0
            && gpu_slope.is_finite(),
        "degenerate GPU line fit (at0={gpu_at0:.3}, slope={gpu_slope:.3})"
    );
    let gpu = Line { at0: gpu_at0, slope: gpu_slope };

    let raw_ane_slope = (high_ane_ms - low_ane_ms) / ds;
    let raw_ane_at0 = low_ane_ms - raw_ane_slope * low_share;
    let ane = if raw_ane_at0 >= 0.0 && raw_ane_at0.is_finite() {
        Line { at0: raw_ane_at0, slope: raw_ane_slope }
    } else {
        Line { at0: 0.0, slope: high_ane_ms / high_share }
    };
    ensure!(
        ane.slope > 0.0
            && ane.slope.is_finite()
            && ane.at0 >= 0.0
            && ane.at0.is_finite(),
        "degenerate ANE line fit (at0={:.3}, slope={:.3})",
        ane.at0,
        ane.slope
    );

    // Estimate unified-memory bandwidth contention `u` from every probe point
    // where the GPU + contention branch was observable above isolated ANE time.
    let mut u_num = 0.0f64;
    let mut u_den = 0.0f64;
    for (gpu_ms, ane_ms, split_ms) in [
        (low_gpu_ms, low_ane_ms, low_split_ms),
        (high_gpu_ms, high_ane_ms, high_split_ms),
    ] {
        if ane_ms > 0.0 && (gpu_ms > ane_ms || split_ms > ane_ms * (1.0 + CHUNK_NOISE))
        {
            let u_pt = ((split_ms - gpu_ms) / ane_ms).clamp(0.0, 1.0);
            u_num += u_pt * ane_ms;
            u_den += ane_ms;
        }
    }
    let u = if u_den > 0.0 { (u_num / u_den).clamp(0.0, 1.0) } else { 0.0 };

    let model = Model { gpu, ane, halves: Line::default(), u, mixer: 0.0 };

    let mut max_measured_ane_ms = low_ane_ms.max(high_ane_ms);
    let mut verified = VerifiedSplit::Unverified;
    if !samples.refine.is_empty() {
        let mut measured = vec![
            (samples.low.ane_units, low_split_ms),
            (samples.high.ane_units, high_split_ms),
        ];
        for pt in &samples.refine {
            let (_pt_gpu, pt_ane, pt_split) =
                validate_channel_point(pt, samples.units)?;
            max_measured_ane_ms = max_measured_ane_ms.max(pt_ane);
            measured.push((pt.ane_units, pt_split));
        }
        let best_split = measured.iter().map(|&(_, s)| s).fold(f64::INFINITY, f64::min);
        if best_split.is_finite() && best_split <= (1.0 - MINIMUM_GAIN) * gpu_alone_ms {
            // Within CHUNK_NOISE of the fastest directly-measured split, pick
            // the smallest ANE share (faster on partial chunks, less ANE RAM).
            let limit = best_split * (1.0 + CHUNK_NOISE);
            verified = match measured
                .iter()
                .filter(|&&(_, s)| s <= limit)
                .min_by_key(|&&(u, _)| u)
            {
                Some(&(units, split_ms)) => VerifiedSplit::Split { units, split_ms },
                None => VerifiedSplit::NoSplitBeatsGpu,
            };
        } else {
            verified = VerifiedSplit::NoSplitBeatsGpu;
        }
    }

    Ok(MeasuredFit {
        model,
        gpu_alone_ms,
        low_share,
        high_share,
        low_gpu_ms,
        high_gpu_ms,
        low_ane_ms,
        high_ane_ms,
        low_split_ms,
        high_split_ms,
        verified,
        max_measured_ane_ms,
    })
}

enum StagedSlot {
    Ready(Box<ChannelCalibrationSamples>),
    Attempted(Box<AneChannelCacheKey>),
}

/// Result of consuming the process-scoped channel calibration handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StagedChannelCalibration {
    /// Validated samples loaded from disk cache or freshly probed for this key.
    Ready(Box<ChannelCalibrationSamples>),
    /// `engine::tune::Cache` already attempted calibration for this exact key
    /// (probe failed or was inconclusive); callers must not re-probe again.
    AlreadyAttempted,
    /// No calibration state was staged for this key.
    None,
}

static STAGED_CHANNEL_CALIBRATION: Mutex<Option<StagedSlot>> = Mutex::new(None);

/// Stages validated raw channel-calibration samples produced by
/// `engine::tune::Cache` (either from disk cache or a fresh probe) for
/// immediate consumption by [`crate::ane_ffn::AneDenseFfn::maybe_load`].
pub(crate) fn stage_channel_calibration(samples: ChannelCalibrationSamples) {
    if let Ok(mut slot) = STAGED_CHANNEL_CALIBRATION.lock() {
        *slot = Some(StagedSlot::Ready(Box::new(samples)));
    }
}

/// Records that `engine::tune::Cache` already attempted calibration for `key`
/// without producing usable samples, so `AneDenseFfn::maybe_load` does not
/// immediately run a redundant second probe under `LILY_ANE_GPU_SPLIT=calibrate`.
pub(crate) fn mark_channel_calibration_attempted(key: AneChannelCacheKey) {
    if let Ok(mut slot) = STAGED_CHANNEL_CALIBRATION.lock() {
        *slot = Some(StagedSlot::Attempted(Box::new(key)));
    }
}

/// Clears any staged channel-calibration state.
pub(crate) fn clear_staged_channel_calibration() {
    if let Ok(mut slot) = STAGED_CHANNEL_CALIBRATION.lock() {
        *slot = None;
    }
}

/// Consumes staged channel-calibration state iff it matches `expected_key`,
/// always clearing the staged slot so stale state never leaks into later loads.
pub(crate) fn take_staged_channel_calibration(
    expected_key: &AneChannelCacheKey,
) -> StagedChannelCalibration {
    let Ok(mut guard) = STAGED_CHANNEL_CALIBRATION.lock() else {
        return StagedChannelCalibration::None;
    };
    match guard.take() {
        Some(StagedSlot::Ready(staged)) if staged.key == *expected_key => {
            StagedChannelCalibration::Ready(staged)
        }
        Some(StagedSlot::Attempted(key)) if *key == *expected_key => {
            StagedChannelCalibration::AlreadyAttempted
        }
        _ => StagedChannelCalibration::None,
    }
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
