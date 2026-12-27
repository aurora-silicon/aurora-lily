//! Centralized typed registry for `LILY_*` runtime tuning environment variables.
//!
//! Previously, kernel dispatchers and speculative executors each kept their own
//! ad-hoc `std::env::var` / `OnceLock` parsers, and several hot-path sites read
//! the process environment on every layer or verify step. This module unifies
//! those parsers behind pure, zero-panic helpers and caches every parsed knob
//! in a single [`OnceLock<RuntimeKnobs>`] so hot-path reads compile to a direct
//! static load with zero `getenv` syscalls and zero allocations.
//!
//! Startup code calls [`log_active_overrides`] once so benchmark and server
//! logs immediately record every active non-default tuning override. Pure
//! [`RuntimeKnobs::from_lookup`] and `parse_*` helpers keep every knob and edge
//! case unit-testable without mutating process-global environment variables.

use std::sync::OnceLock;

/// Default small-batch QSA split size (`LILY_QSA_SPLIT`).
pub const QSA_SPLIT_DEFAULT: usize = 64;
/// Minimum allowed QSA split size (`LILY_QSA_SPLIT`).
pub const QSA_SPLIT_MIN: usize = 32;
/// Maximum allowed QSA split size (`LILY_QSA_SPLIT`).
pub const QSA_SPLIT_MAX: usize = 256;

/// Maximum allowed partial threadgroup count for argmax (`LILY_ARGMAX_GROUPS`).
pub const ARGMAX_GROUPS_MAX: usize = 256;

/// Default lower `m` bound for sorted packed NAX MoE (`LILY_MOE_SORTED_NAX_MIN_M`).
pub const MOE_SORTED_NAX_DEFAULT_MIN_M: usize = 17;
/// Default upper `m` bound for sorted packed NAX MoE (`LILY_MOE_SORTED_NAX_MAX_M`).
pub const MOE_SORTED_NAX_DEFAULT_MAX_M: usize = 64;
/// Default small-bucket row threshold for two-bucket sorted MoE
/// (`LILY_MOE_SORTED_SMALL_MAX`).
pub const MOE_SORTED_SMALL_MAX_DEFAULT: usize = 4;

/// Default maximum total packed rows for batched Qwen4 verify
/// (`LILY_BATCH_VERIFY_MAX_ROWS`).
pub const BATCH_VERIFY_MAX_ROWS_DEFAULT: usize = 64;
/// Default narrow-to-wide verify step-cost cliff (`LILY_WIDE_VERIFY_CLIFF`).
pub const WIDE_VERIFY_CLIFF_DEFAULT: f32 = 0.16;

/// Default enable flag for Qwen4 tree speculation (`LILY_QWEN4_TREE`).
pub const QWEN4_TREE_DEFAULT_ENABLED: bool = true;
/// Default relative step overhead of Qwen4 `verify_tree` vs linear `verify`
/// (`LILY_QWEN4_TREE_OVERHEAD`).
pub const QWEN4_TREE_DEFAULT_OVERHEAD: f32 = 0.14;

/// Trims leading and trailing whitespace and returns `Some(s)` when non-empty.
#[inline]
pub fn parse_nonempty_str(raw: Option<&str>) -> Option<&str> {
    let trimmed = raw?.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

/// Parses an optional boolean value from a trimmed ASCII case-insensitive
/// string (`1`/`true`/`on`/`yes` -> `Some(true)`, `0`/`false`/`off`/`no` ->
/// `Some(false)`). Empty, unset, or unrecognized strings return `None`.
pub fn parse_opt_bool(raw: Option<&str>) -> Option<bool> {
    let s = parse_nonempty_str(raw)?;
    if s.eq_ignore_ascii_case("1")
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

/// Parses a boolean with `default` fallback when unset, empty, or unrecognized.
#[inline]
pub fn parse_bool(raw: Option<&str>, default: bool) -> bool {
    parse_opt_bool(raw).unwrap_or(default)
}

/// Parses a trimmed `usize`, returning `None` when unset, empty, or invalid.
#[inline]
pub fn parse_opt_usize(raw: Option<&str>) -> Option<usize> {
    parse_nonempty_str(raw)?.parse::<usize>().ok()
}

/// Parses a trimmed `usize` and clamps it into `[min, max]`.
///
/// Returns `None` when unset, invalid, or when `min > max` (zero-panic).
#[inline]
pub fn parse_usize_clamped(raw: Option<&str>, min: usize, max: usize) -> Option<usize> {
    if min > max {
        return None;
    }
    parse_opt_usize(raw).map(|v| v.clamp(min, max))
}

/// Parses a trimmed `usize` only if it lies within `[min, max]`; out-of-range
/// values return `None` rather than clamping.
#[inline]
pub fn parse_usize_in_range(
    raw: Option<&str>,
    min: usize,
    max: usize,
) -> Option<usize> {
    parse_opt_usize(raw).filter(|&v| v >= min && v <= max)
}

/// Parses a trimmed `usize` only if it matches one of the entries in `allowed`.
#[inline]
pub fn parse_usize_in_set(raw: Option<&str>, allowed: &[usize]) -> Option<usize> {
    parse_opt_usize(raw).filter(|v| allowed.contains(v))
}

/// Parses a finite, non-negative `f32` (`v.is_finite() && v >= 0.0`).
///
/// Rejects `NaN`, `inf`, `-inf`, and negative values; normalizes `-0.0` to `0.0`.
pub fn parse_f32_nonneg(raw: Option<&str>) -> Option<f32> {
    let v = parse_nonempty_str(raw)?.parse::<f32>().ok()?;
    if v.is_finite() && v >= 0.0 { Some(if v == 0.0 { 0.0 } else { v }) } else { None }
}

/// Parses a finite `f32` probability strictly in `(0.0, 1.0)`.
pub fn parse_f32_prob_open(raw: Option<&str>) -> Option<f32> {
    let v = parse_nonempty_str(raw)?.parse::<f32>().ok()?;
    (v.is_finite() && v > 0.0 && v < 1.0).then_some(v)
}

/// Explicit BF16 prefill GEMM kernel override (`LILY_BF16_GEMM`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bf16GemmOverride {
    #[default]
    Auto,
    Shb4,
    Shb,
    R16,
    Nax,
}

impl Bf16GemmOverride {
    /// Parses `LILY_BF16_GEMM` (`shb4`, `shb`, `r16`, `nax`, else `Auto`).
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(s) = parse_nonempty_str(raw) else {
            return Self::Auto;
        };
        if s.eq_ignore_ascii_case("shb4") {
            Self::Shb4
        } else if s.eq_ignore_ascii_case("shb") {
            Self::Shb
        } else if s.eq_ignore_ascii_case("r16") {
            Self::R16
        } else if s.eq_ignore_ascii_case("nax") {
            Self::Nax
        } else {
            Self::Auto
        }
    }

    /// Returns the cached process-wide `LILY_BF16_GEMM` override.
    #[inline]
    pub fn from_env() -> Self {
        knobs().bf16_gemm
    }

    /// Canonical lowercase name for override logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Shb4 => "shb4",
            Self::Shb => "shb",
            Self::R16 => "r16",
            Self::Nax => "nax",
        }
    }
}

/// QSA block-score kernel route (`LILY_QSA_SCORES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QsaScoresMode {
    /// Default: 64-row matrix-unit kernel when `qb >= 64`, 16-row below.
    #[default]
    Nax64,
    /// Cap at the 16-row matrix-unit kernel (`LILY_QSA_SCORES=nax16`).
    Nax16,
    /// Force the scalar score kernel (`LILY_QSA_SCORES=scalar`).
    Scalar,
}

impl QsaScoresMode {
    /// Parses `LILY_QSA_SCORES` (`scalar`, `nax16`, `nax64`/unset).
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(s) = parse_nonempty_str(raw) else {
            return Self::Nax64;
        };
        if s.eq_ignore_ascii_case("scalar") {
            Self::Scalar
        } else if s.eq_ignore_ascii_case("nax16") {
            Self::Nax16
        } else {
            Self::Nax64
        }
    }

    /// Whether matrix-unit scoring (`nax16` or `nax64`) is enabled.
    #[inline]
    pub const fn allows_nax(self) -> bool {
        !matches!(self, Self::Scalar)
    }

    /// Whether the 64-row matrix-unit score kernel is enabled.
    #[inline]
    pub const fn allows_nax64(self) -> bool {
        matches!(self, Self::Nax64)
    }

    /// Canonical lowercase name for override logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nax64 => "nax64",
            Self::Nax16 => "nax16",
            Self::Scalar => "scalar",
        }
    }
}

/// QSA sparse-attention dispatch route (`LILY_QSA_ROUTE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QsaRouteMode {
    #[default]
    Query,
    Split,
}

impl QsaRouteMode {
    /// Parses `LILY_QSA_ROUTE` and returns `(mode, recognized)`.
    ///
    /// Unset, empty, `"query"`, and `"split"` are recognized; unknown strings
    /// fall back to `Query` with `recognized == false`.
    pub fn parse(raw: Option<&str>) -> (Self, bool) {
        let Some(s) = parse_nonempty_str(raw) else {
            return (Self::Query, true);
        };
        if s.eq_ignore_ascii_case("query") {
            (Self::Query, true)
        } else if s.eq_ignore_ascii_case("split") {
            (Self::Split, true)
        } else {
            (Self::Query, false)
        }
    }

    /// Canonical lowercase name for override logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Split => "split",
        }
    }
}

/// Batched encoder override (`LILY_BATCHED_ENCODER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchedEncoderMode {
    #[default]
    Auto,
    Serial,
    Concurrent,
}

impl BatchedEncoderMode {
    /// Parses `LILY_BATCHED_ENCODER`: `"serial"` forces a serial command pass,
    /// `"auto"` or unset leaves automatic row-count selection in effect, and
    /// any other non-empty value forces concurrent encoding.
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(s) = parse_nonempty_str(raw) else {
            return Self::Auto;
        };
        if s.eq_ignore_ascii_case("auto") {
            Self::Auto
        } else if s.eq_ignore_ascii_case("serial") {
            Self::Serial
        } else {
            Self::Concurrent
        }
    }

    /// Whether serial encoding was explicitly requested.
    #[inline]
    pub const fn is_serial(self) -> bool {
        matches!(self, Self::Serial)
    }

    /// Canonical lowercase name for override logging.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Serial => "serial",
            Self::Concurrent => "concurrent",
        }
    }
}

/// Snapshot of all centrally managed `LILY_*` runtime tuning knobs.
///
/// Initialized once via [`knobs`] so hot-path code reads plain struct fields
/// with zero `getenv` syscalls and zero allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeKnobs {
    /// `LILY_ANE_GPU_SPLIT`: trimmed policy string when set.
    pub ane_gpu_split: Option<String>,
    /// `LILY_ANE_FFN_SPLIT`: legacy fallback policy string when set.
    pub ane_ffn_split: Option<String>,

    /// `LILY_QWEN_HC_UNFUSED`: presence-based toggle matching `qwen4exp_exec/load.rs`
    /// (`var_os("LILY_QWEN_HC_UNFUSED").is_some()`).
    pub qwen_hc_unfused: bool,
    /// `LILY_GDN_SCAN_KERNEL`: optional GDN scan kernel override (`"serial"`,
    /// `"gdn_chunk"`, `"gdn_chunk_m8"`, or a named scan kernel).
    pub gdn_scan_kernel: Option<String>,

    /// `LILY_BF16_GEMM`: explicit BF16 prefill GEMM override.
    pub bf16_gemm: Bf16GemmOverride,
    /// `LILY_GEMM_SHB`: optional shared-B prefill GEMM override.
    pub gemm_shb: Option<bool>,
    /// `LILY_GEMM_R16`: 16-row subgroup NAX GEMM (default `true`).
    pub gemm_r16: bool,
    /// `LILY_GEMM_SK`: split-K narrow NAX GEMM (default `true`).
    pub gemm_sk: bool,

    /// `LILY_QSA_SPLIT`: small-batch QSA token split (`32..=256`, default `64`).
    pub qsa_split: usize,
    /// `LILY_QSA_HEAD_SPLIT`: split GQA head groups in small-batch QSA (default `true`).
    pub qsa_head_split: bool,
    /// `LILY_QSA_SCORES`: QSA block-score kernel selection (default `Nax64`).
    pub qsa_scores: QsaScoresMode,
    /// `LILY_QSA_BALLOT`: ballot top-k block selection (default `true`).
    pub qsa_ballot: bool,
    /// `LILY_QSA_Q8Q`: opt-in INT8-query sparse QSA on Q8 KV (default `false`).
    pub qsa_q8q: bool,
    /// `LILY_QSA_STAGE_BF16`: optional override for QSA BF16 KV staging.
    pub qsa_stage_bf16: Option<bool>,
    /// `LILY_QSA_ROUTE`: QSA prefill attention route (`query` or `split`).
    pub qsa_route: QsaRouteMode,
    /// `LILY_QSA_UNION_QTILE`: optional QSA union query-tile override (`0` disables union).
    pub qsa_union_qtile: Option<usize>,
    /// `LILY_QSA_BLK_OVERLAP`: overlap block keys with dense decode (default on).
    pub qsa_blk_overlap: bool,

    /// `LILY_AFFINE_I8_G64`: allow group-64 affine INT8 activations (default on).
    pub affine_i8_g64: bool,
    /// `LILY_FUSED_PRODUCER_I8_PREP`: emit INT8 activations directly from
    /// gated RMSNorm and attention gating for affine projections (default on).
    pub fused_producer_i8_prep: bool,
    /// `LILY_FUSED_PRODUCER_I8_G64`: opt in to group-64 fused activations.
    pub fused_producer_i8_g64: bool,
    /// `LILY_FUSED_MIXER_HC_WIDE`: extend mixer HC fusion to 16 rows (default on).
    pub fused_mixer_hc_wide: bool,

    /// `LILY_FP4_MOE_SINGLE_PASS`: opt-in single-pass FP4 MoE verify (default `false`).
    pub fp4_moe_single_pass: bool,

    /// `LILY_ARGMAX_GROUPS`: optional partial threadgroup count in `1..=256`.
    pub argmax_groups: Option<usize>,
    /// `LILY_ARGMAX_VEC4`: vectorized argmax path (default `true`).
    pub argmax_vec4: bool,

    /// `LILY_QWEN4_MOE_M1_I8`: INT8 M=1 MoE gather-GEMV path (default `true`).
    pub qwen4_moe_m1_i8: bool,
    /// `LILY_INT8_MOE_GU_FUSE`: fused grouped INT8 MoE Gate+Up + direct
    /// SiLU/mul/quant path (default `true`).
    pub int8_moe_gu_fuse: bool,
    /// `LILY_MOE_GU_SG`: optional gate/up subgroups per WG (`1`, `2`, `4`, or `8`).
    pub moe_gu_sg: Option<usize>,
    /// `LILY_MOE_DOWN_ROWS`: optional down-combine rows per WG (`4`, `8`, or `16`).
    pub moe_down_rows: Option<usize>,
    /// `LILY_MOE_SORTED_NAX`: sorted packed NAX MoE dispatch (default `true`).
    pub moe_sorted_nax: bool,
    /// `LILY_MOE_SORTED_NAX_MIN_M`: lower row bound (`>= 1`, default `17`).
    pub moe_sorted_nax_min_m: usize,
    /// `LILY_MOE_SORTED_NAX_MAX_M`: upper row bound (default `64`).
    pub moe_sorted_nax_max_m: usize,
    /// `LILY_MOE_SORTED_NAX_SG`: optional sorted NAX subgroups (`1`, `2`, or `4`).
    pub moe_sorted_nax_sg: Option<usize>,
    /// `LILY_MOE_SORTED_SMALL_MAX`: small-bucket threshold (`0..=4`, default `4`).
    pub moe_sorted_small_max: usize,

    /// `LILY_BATCH_VERIFY_MAX_ROWS`: max packed rows (`2..=64`, default `64`).
    pub batch_verify_max_rows: usize,
    /// `LILY_WIDE_VERIFY_CLIFF`: narrow-to-wide step-cost cliff (default `0.16`).
    pub wide_verify_cliff: f32,
    /// `LILY_BATCH_DFLASH2`: batched DFlash2 drafting (default `true`).
    pub batch_dflash2: bool,
    /// `LILY_BATCHED_ENCODER`: batched verify command-encoder override.
    pub batched_encoder: BatchedEncoderMode,

    /// `LILY_QWEN4_TREE`: Qwen4 tree speculation toggle (default `true`).
    pub qwen4_tree: bool,
    /// `LILY_QWEN4_TREE_BUDGET`: optional raw tree node budget override.
    pub qwen4_tree_budget: Option<usize>,
    /// `LILY_QWEN4_TREE_DEPTH`: optional raw tree depth override.
    pub qwen4_tree_depth: Option<usize>,
    /// `LILY_QWEN4_TREE_MIN_PROB`: optional probability floor in `(0, 1)`.
    pub qwen4_tree_min_prob: Option<f32>,
    /// Natural log of [`Self::qwen4_tree_min_prob`] for zero-cost hot reads.
    pub qwen4_tree_min_logp: Option<f32>,
    /// `LILY_QWEN4_TREE_OVERHEAD`: relative `verify_tree` step overhead (default `0.14`).
    pub qwen4_tree_overhead: f32,

    /// `LILY_GLIMMER_PACK_VERIFY`: pack Q4_K tree activations once per projection.
    pub glimmer_pack_verify: bool,

    /// `LILY_GLIMMER_TILE_KV` tiles the narrow Q4_K tree projections.
    pub glimmer_tile_kv: bool,

    /// `LILY_ABLATE`: diagnostic decode-kernel ablation bitmask (default `0`).
    pub ablate_mask: u32,
}

impl Default for RuntimeKnobs {
    fn default() -> Self {
        Self {
            ane_gpu_split: None,
            ane_ffn_split: None,
            qwen_hc_unfused: false,
            gdn_scan_kernel: None,
            bf16_gemm: Bf16GemmOverride::Auto,
            gemm_shb: None,
            gemm_r16: true,
            gemm_sk: true,
            qsa_split: QSA_SPLIT_DEFAULT,
            qsa_head_split: true,
            qsa_scores: QsaScoresMode::Nax64,
            qsa_ballot: true,
            qsa_q8q: false,
            qsa_stage_bf16: None,
            qsa_route: QsaRouteMode::Query,
            qsa_union_qtile: None,
            qsa_blk_overlap: true,
            affine_i8_g64: true,
            fused_producer_i8_prep: true,
            fused_producer_i8_g64: false,
            fused_mixer_hc_wide: true,
            fp4_moe_single_pass: false,
            argmax_groups: None,
            argmax_vec4: true,
            qwen4_moe_m1_i8: true,
            int8_moe_gu_fuse: true,
            moe_gu_sg: None,
            moe_down_rows: None,
            moe_sorted_nax: true,
            moe_sorted_nax_min_m: MOE_SORTED_NAX_DEFAULT_MIN_M,
            moe_sorted_nax_max_m: MOE_SORTED_NAX_DEFAULT_MAX_M,
            moe_sorted_nax_sg: None,
            moe_sorted_small_max: MOE_SORTED_SMALL_MAX_DEFAULT,
            batch_verify_max_rows: BATCH_VERIFY_MAX_ROWS_DEFAULT,
            wide_verify_cliff: WIDE_VERIFY_CLIFF_DEFAULT,
            batch_dflash2: true,
            batched_encoder: BatchedEncoderMode::Auto,
            qwen4_tree: QWEN4_TREE_DEFAULT_ENABLED,
            qwen4_tree_budget: None,
            qwen4_tree_depth: None,
            qwen4_tree_min_prob: None,
            qwen4_tree_min_logp: None,
            qwen4_tree_overhead: QWEN4_TREE_DEFAULT_OVERHEAD,
            glimmer_pack_verify: true,
            glimmer_tile_kv: true,
            ablate_mask: 0,
        }
    }
}

impl RuntimeKnobs {
    /// Parses every managed `LILY_*` knob from a pure key-lookup closure
    /// without touching the process environment or writing to stderr.
    pub fn from_lookup<F, S>(lookup: F) -> Self
    where
        F: FnMut(&'static str) -> Option<S>,
        S: AsRef<str>,
    {
        Self::from_lookup_inner(lookup, false)
    }

    /// Parses every managed `LILY_*` knob from the current process environment,
    /// logging the legacy diagnostics for unrecognized `LILY_QSA_ROUTE` or
    /// `LILY_ABLATE` tokens once.
    pub fn from_env() -> Self {
        Self::from_lookup_inner(|key| std::env::var(key).ok(), true)
    }

    fn from_lookup_inner<F, S>(mut lookup: F, warn: bool) -> Self
    where
        F: FnMut(&'static str) -> Option<S>,
        S: AsRef<str>,
    {
        let mut get = |key: &'static str| lookup(key).map(|s| s.as_ref().to_owned());

        let ane_gpu_split = get("LILY_ANE_GPU_SPLIT")
            .as_deref()
            .and_then(|s| parse_nonempty_str(Some(s)))
            .map(str::to_owned);
        let ane_ffn_split = get("LILY_ANE_FFN_SPLIT")
            .as_deref()
            .and_then(|s| parse_nonempty_str(Some(s)))
            .map(str::to_owned);

        // Preserve exact presence semantics shared with `qwen4exp_exec/load.rs`.
        let qwen_hc_unfused = get("LILY_QWEN_HC_UNFUSED").is_some();
        let gdn_scan_kernel = get("LILY_GDN_SCAN_KERNEL")
            .as_deref()
            .and_then(|s| parse_nonempty_str(Some(s)))
            .map(str::to_owned);

        let bf16_gemm = Bf16GemmOverride::parse(get("LILY_BF16_GEMM").as_deref());
        let gemm_shb = parse_opt_bool(get("LILY_GEMM_SHB").as_deref());
        let gemm_r16 = parse_bool(get("LILY_GEMM_R16").as_deref(), true);
        let gemm_sk = parse_bool(get("LILY_GEMM_SK").as_deref(), true);

        let qsa_split = parse_usize_clamped(
            get("LILY_QSA_SPLIT").as_deref(),
            QSA_SPLIT_MIN,
            QSA_SPLIT_MAX,
        )
        .unwrap_or(QSA_SPLIT_DEFAULT);
        let qsa_head_split = parse_bool(get("LILY_QSA_HEAD_SPLIT").as_deref(), true);
        let qsa_scores = QsaScoresMode::parse(get("LILY_QSA_SCORES").as_deref());
        let qsa_ballot = parse_bool(get("LILY_QSA_BALLOT").as_deref(), true);
        let qsa_q8q = parse_bool(get("LILY_QSA_Q8Q").as_deref(), false);
        let qsa_stage_bf16 = parse_opt_bool(get("LILY_QSA_STAGE_BF16").as_deref());
        let qsa_route_raw = get("LILY_QSA_ROUTE");
        let (qsa_route, qsa_route_ok) = QsaRouteMode::parse(qsa_route_raw.as_deref());
        if warn
            && !qsa_route_ok
            && let Some(other) = qsa_route_raw.as_deref()
        {
            eprintln!("LILY_QSA_ROUTE={other}: unknown route, using query");
        }
        let qsa_union_qtile = parse_opt_usize(get("LILY_QSA_UNION_QTILE").as_deref());
        let qsa_blk_overlap = parse_bool(get("LILY_QSA_BLK_OVERLAP").as_deref(), true);

        let affine_i8_g64 = parse_bool(get("LILY_AFFINE_I8_G64").as_deref(), true);
        let fused_producer_i8_prep =
            parse_bool(get("LILY_FUSED_PRODUCER_I8_PREP").as_deref(), true);
        // Report the same effective G64 choice that dispatch sees.
        let fused_producer_i8_g64 = affine_i8_g64
            && fused_producer_i8_prep
            && parse_bool(get("LILY_FUSED_PRODUCER_I8_G64").as_deref(), false);
        let fused_mixer_hc_wide =
            parse_bool(get("LILY_FUSED_MIXER_HC_WIDE").as_deref(), true);

        let fp4_moe_single_pass =
            parse_bool(get("LILY_FP4_MOE_SINGLE_PASS").as_deref(), false);

        let argmax_groups = parse_usize_in_range(
            get("LILY_ARGMAX_GROUPS").as_deref(),
            1,
            ARGMAX_GROUPS_MAX,
        );
        let argmax_vec4 = parse_bool(get("LILY_ARGMAX_VEC4").as_deref(), true);

        let qwen4_moe_m1_i8 = parse_bool(get("LILY_QWEN4_MOE_M1_I8").as_deref(), true);
        let int8_moe_gu_fuse =
            parse_bool(get("LILY_INT8_MOE_GU_FUSE").as_deref(), true);
        let moe_gu_sg =
            parse_usize_in_set(get("LILY_MOE_GU_SG").as_deref(), &[1, 2, 4, 8]);
        let moe_down_rows =
            parse_usize_in_set(get("LILY_MOE_DOWN_ROWS").as_deref(), &[4, 8, 16]);
        let moe_sorted_nax = parse_bool(get("LILY_MOE_SORTED_NAX").as_deref(), true);
        let moe_sorted_nax_min_m =
            parse_opt_usize(get("LILY_MOE_SORTED_NAX_MIN_M").as_deref())
                .unwrap_or(MOE_SORTED_NAX_DEFAULT_MIN_M)
                .max(1);
        let moe_sorted_nax_max_m =
            parse_opt_usize(get("LILY_MOE_SORTED_NAX_MAX_M").as_deref())
                .unwrap_or(MOE_SORTED_NAX_DEFAULT_MAX_M);
        let moe_sorted_nax_sg =
            parse_usize_in_set(get("LILY_MOE_SORTED_NAX_SG").as_deref(), &[1, 2, 4]);
        let moe_sorted_small_max = parse_usize_clamped(
            get("LILY_MOE_SORTED_SMALL_MAX").as_deref(),
            0,
            MOE_SORTED_SMALL_MAX_DEFAULT,
        )
        .unwrap_or(MOE_SORTED_SMALL_MAX_DEFAULT);

        let batch_verify_max_rows = parse_usize_clamped(
            get("LILY_BATCH_VERIFY_MAX_ROWS").as_deref(),
            2,
            BATCH_VERIFY_MAX_ROWS_DEFAULT,
        )
        .unwrap_or(BATCH_VERIFY_MAX_ROWS_DEFAULT);
        let wide_verify_cliff =
            parse_f32_nonneg(get("LILY_WIDE_VERIFY_CLIFF").as_deref())
                .unwrap_or(WIDE_VERIFY_CLIFF_DEFAULT);
        let batch_dflash2 = parse_bool(get("LILY_BATCH_DFLASH2").as_deref(), true);
        let batched_encoder =
            BatchedEncoderMode::parse(get("LILY_BATCHED_ENCODER").as_deref());

        let qwen4_tree =
            parse_bool(get("LILY_QWEN4_TREE").as_deref(), QWEN4_TREE_DEFAULT_ENABLED);
        let qwen4_tree_budget =
            parse_opt_usize(get("LILY_QWEN4_TREE_BUDGET").as_deref());
        let qwen4_tree_depth = parse_opt_usize(get("LILY_QWEN4_TREE_DEPTH").as_deref());
        let qwen4_tree_min_prob =
            parse_f32_prob_open(get("LILY_QWEN4_TREE_MIN_PROB").as_deref());
        let qwen4_tree_min_logp = qwen4_tree_min_prob.map(f32::ln);
        let qwen4_tree_overhead =
            parse_f32_nonneg(get("LILY_QWEN4_TREE_OVERHEAD").as_deref())
                .unwrap_or(QWEN4_TREE_DEFAULT_OVERHEAD);

        let glimmer_tile_kv = parse_bool(get("LILY_GLIMMER_TILE_KV").as_deref(), true);
        let glimmer_pack_verify =
            parse_bool(get("LILY_GLIMMER_PACK_VERIFY").as_deref(), true);
        let ablate_mask =
            crate::ablate::parse_mask(get("LILY_ABLATE").as_deref(), warn);

        Self {
            ane_gpu_split,
            ane_ffn_split,
            qwen_hc_unfused,
            gdn_scan_kernel,
            bf16_gemm,
            gemm_shb,
            gemm_r16,
            gemm_sk,
            qsa_split,
            qsa_head_split,
            qsa_scores,
            qsa_ballot,
            qsa_q8q,
            qsa_stage_bf16,
            qsa_route,
            qsa_union_qtile,
            qsa_blk_overlap,
            affine_i8_g64,
            fused_producer_i8_prep,
            fused_producer_i8_g64,
            fused_mixer_hc_wide,
            fp4_moe_single_pass,
            argmax_groups,
            argmax_vec4,
            qwen4_moe_m1_i8,
            int8_moe_gu_fuse,
            moe_gu_sg,
            moe_down_rows,
            moe_sorted_nax,
            moe_sorted_nax_min_m,
            moe_sorted_nax_max_m,
            moe_sorted_nax_sg,
            moe_sorted_small_max,
            batch_verify_max_rows,
            wide_verify_cliff,
            batch_dflash2,
            batched_encoder,
            qwen4_tree,
            qwen4_tree_budget,
            qwen4_tree_depth,
            qwen4_tree_min_prob,
            qwen4_tree_min_logp,
            qwen4_tree_overhead,
            glimmer_pack_verify,
            glimmer_tile_kv,
            ablate_mask,
        }
    }

    /// Returns the effective `(min_m, max_m)` bounds for sorted packed NAX MoE,
    /// or `None` when disabled via `LILY_MOE_SORTED_NAX=0` or `min_m > max_m`.
    #[inline]
    pub const fn moe_sorted_nax_bounds(&self) -> Option<(usize, usize)> {
        if !self.moe_sorted_nax || self.moe_sorted_nax_min_m > self.moe_sorted_nax_max_m
        {
            return None;
        }
        Some((self.moe_sorted_nax_min_m, self.moe_sorted_nax_max_m))
    }

    /// Returns every managed knob whose effective value differs from
    /// [`RuntimeKnobs::default`], in a deterministic order.
    pub fn active_overrides(&self) -> Vec<(&'static str, String)> {
        let d = Self::default();
        let mut out = Vec::new();
        let bool_str = |b: bool| if b { "1" } else { "0" }.to_owned();

        if let Some(ref raw) = self.ane_gpu_split {
            if let Ok(policy) = crate::ane::ffn::calibration::parse_split_env(Some(raw))
                && policy != crate::ane::ffn::calibration::SplitPolicy::Auto
            {
                out.push(("LILY_ANE_GPU_SPLIT", raw.clone()));
            }
        } else if let Some(ref raw) = self.ane_ffn_split
            && let Ok(policy) = crate::ane::ffn::calibration::parse_split_env(Some(raw))
            && policy != crate::ane::ffn::calibration::SplitPolicy::Auto
        {
            out.push(("LILY_ANE_FFN_SPLIT", raw.clone()));
        }
        if self.qwen_hc_unfused != d.qwen_hc_unfused {
            out.push(("LILY_QWEN_HC_UNFUSED", bool_str(self.qwen_hc_unfused)));
        }
        if let Some(ref v) = self.gdn_scan_kernel {
            out.push(("LILY_GDN_SCAN_KERNEL", v.clone()));
        }
        if self.bf16_gemm != d.bf16_gemm {
            out.push(("LILY_BF16_GEMM", self.bf16_gemm.as_str().to_owned()));
        }
        if let Some(v) = self.gemm_shb {
            out.push(("LILY_GEMM_SHB", bool_str(v)));
        }
        if self.gemm_r16 != d.gemm_r16 {
            out.push(("LILY_GEMM_R16", bool_str(self.gemm_r16)));
        }
        if self.gemm_sk != d.gemm_sk {
            out.push(("LILY_GEMM_SK", bool_str(self.gemm_sk)));
        }
        if self.qsa_split != d.qsa_split {
            out.push(("LILY_QSA_SPLIT", self.qsa_split.to_string()));
        }
        if self.qsa_head_split != d.qsa_head_split {
            out.push(("LILY_QSA_HEAD_SPLIT", bool_str(self.qsa_head_split)));
        }
        if self.qsa_scores != d.qsa_scores {
            out.push(("LILY_QSA_SCORES", self.qsa_scores.as_str().to_owned()));
        }
        if self.qsa_ballot != d.qsa_ballot {
            out.push(("LILY_QSA_BALLOT", bool_str(self.qsa_ballot)));
        }
        if self.qsa_q8q != d.qsa_q8q {
            out.push(("LILY_QSA_Q8Q", bool_str(self.qsa_q8q)));
        }
        if let Some(v) = self.qsa_stage_bf16 {
            out.push(("LILY_QSA_STAGE_BF16", bool_str(v)));
        }
        if self.qsa_route != d.qsa_route {
            out.push(("LILY_QSA_ROUTE", self.qsa_route.as_str().to_owned()));
        }
        if let Some(v) = self.qsa_union_qtile {
            out.push(("LILY_QSA_UNION_QTILE", v.to_string()));
        }
        if self.qsa_blk_overlap != d.qsa_blk_overlap {
            out.push(("LILY_QSA_BLK_OVERLAP", bool_str(self.qsa_blk_overlap)));
        }
        if self.affine_i8_g64 != d.affine_i8_g64 {
            out.push(("LILY_AFFINE_I8_G64", bool_str(self.affine_i8_g64)));
        }
        if self.fused_producer_i8_prep != d.fused_producer_i8_prep {
            out.push((
                "LILY_FUSED_PRODUCER_I8_PREP",
                bool_str(self.fused_producer_i8_prep),
            ));
        }
        if self.fused_producer_i8_g64 != d.fused_producer_i8_g64 {
            out.push((
                "LILY_FUSED_PRODUCER_I8_G64",
                bool_str(self.fused_producer_i8_g64),
            ));
        }
        if self.fused_mixer_hc_wide != d.fused_mixer_hc_wide {
            out.push(("LILY_FUSED_MIXER_HC_WIDE", bool_str(self.fused_mixer_hc_wide)));
        }
        if self.fp4_moe_single_pass != d.fp4_moe_single_pass {
            out.push(("LILY_FP4_MOE_SINGLE_PASS", bool_str(self.fp4_moe_single_pass)));
        }
        if let Some(v) = self.argmax_groups {
            out.push(("LILY_ARGMAX_GROUPS", v.to_string()));
        }
        if self.argmax_vec4 != d.argmax_vec4 {
            out.push(("LILY_ARGMAX_VEC4", bool_str(self.argmax_vec4)));
        }
        if self.qwen4_moe_m1_i8 != d.qwen4_moe_m1_i8 {
            out.push(("LILY_QWEN4_MOE_M1_I8", bool_str(self.qwen4_moe_m1_i8)));
        }
        if self.int8_moe_gu_fuse != d.int8_moe_gu_fuse {
            out.push(("LILY_INT8_MOE_GU_FUSE", bool_str(self.int8_moe_gu_fuse)));
        }
        if let Some(v) = self.moe_gu_sg {
            out.push(("LILY_MOE_GU_SG", v.to_string()));
        }
        if let Some(v) = self.moe_down_rows {
            out.push(("LILY_MOE_DOWN_ROWS", v.to_string()));
        }
        if self.moe_sorted_nax != d.moe_sorted_nax {
            out.push(("LILY_MOE_SORTED_NAX", bool_str(self.moe_sorted_nax)));
        }
        if self.moe_sorted_nax_min_m != d.moe_sorted_nax_min_m {
            out.push((
                "LILY_MOE_SORTED_NAX_MIN_M",
                self.moe_sorted_nax_min_m.to_string(),
            ));
        }
        if self.moe_sorted_nax_max_m != d.moe_sorted_nax_max_m {
            out.push((
                "LILY_MOE_SORTED_NAX_MAX_M",
                self.moe_sorted_nax_max_m.to_string(),
            ));
        }
        if let Some(v) = self.moe_sorted_nax_sg {
            out.push(("LILY_MOE_SORTED_NAX_SG", v.to_string()));
        }
        if self.moe_sorted_small_max != d.moe_sorted_small_max {
            out.push((
                "LILY_MOE_SORTED_SMALL_MAX",
                self.moe_sorted_small_max.to_string(),
            ));
        }
        if self.batch_verify_max_rows != d.batch_verify_max_rows {
            out.push((
                "LILY_BATCH_VERIFY_MAX_ROWS",
                self.batch_verify_max_rows.to_string(),
            ));
        }
        if self.wide_verify_cliff.to_bits() != d.wide_verify_cliff.to_bits() {
            out.push(("LILY_WIDE_VERIFY_CLIFF", self.wide_verify_cliff.to_string()));
        }
        if self.batch_dflash2 != d.batch_dflash2 {
            out.push(("LILY_BATCH_DFLASH2", bool_str(self.batch_dflash2)));
        }
        if self.batched_encoder != d.batched_encoder {
            out.push((
                "LILY_BATCHED_ENCODER",
                self.batched_encoder.as_str().to_owned(),
            ));
        }
        if self.qwen4_tree != d.qwen4_tree {
            out.push(("LILY_QWEN4_TREE", bool_str(self.qwen4_tree)));
        }
        if let Some(v) = self.qwen4_tree_budget {
            out.push(("LILY_QWEN4_TREE_BUDGET", v.to_string()));
        }
        if let Some(v) = self.qwen4_tree_depth {
            out.push(("LILY_QWEN4_TREE_DEPTH", v.to_string()));
        }
        if let Some(v) = self.qwen4_tree_min_prob {
            out.push(("LILY_QWEN4_TREE_MIN_PROB", v.to_string()));
        }
        if self.qwen4_tree_overhead.to_bits() != d.qwen4_tree_overhead.to_bits() {
            out.push((
                "LILY_QWEN4_TREE_OVERHEAD",
                self.qwen4_tree_overhead.to_string(),
            ));
        }
        if self.glimmer_pack_verify != d.glimmer_pack_verify {
            out.push(("LILY_GLIMMER_PACK_VERIFY", bool_str(self.glimmer_pack_verify)));
        }
        if self.glimmer_tile_kv != d.glimmer_tile_kv {
            out.push(("LILY_GLIMMER_TILE_KV", bool_str(self.glimmer_tile_kv)));
        }
        if self.ablate_mask != d.ablate_mask {
            out.push(("LILY_ABLATE", crate::ablate::format_mask(self.ablate_mask)));
        }
        out
    }
}

/// Returns the process-wide cached [`RuntimeKnobs`].
///
/// Backed by a single [`OnceLock`], so hot-path callers incur zero `getenv`
/// syscalls and zero allocations after first initialization.
#[inline]
pub fn knobs() -> &'static RuntimeKnobs {
    static KNOBS: OnceLock<RuntimeKnobs> = OnceLock::new();
    KNOBS.get_or_init(RuntimeKnobs::from_env)
}

/// Returns all active non-default `LILY_*` tuning overrides in the current
/// process environment.
pub fn active_overrides() -> Vec<(&'static str, String)> {
    knobs().active_overrides()
}

/// Formats active overrides into a single log line, or `None` when all knobs
/// remain at their defaults.
pub fn format_active_overrides(overrides: &[(&'static str, String)]) -> Option<String> {
    if overrides.is_empty() {
        return None;
    }
    let joined =
        overrides.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
    Some(format!("lily env overrides: {joined}"))
}

/// Logs every active non-default `LILY_*` tuning override to stderr at most
/// once per process. Prints nothing when all managed knobs are at default.
pub fn log_active_overrides() {
    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| {
        let overrides = active_overrides();
        if let Some(line) = format_active_overrides(&overrides) {
            eprintln!("{line}");
        }
    });
}

#[cfg(test)]
#[path = "../tests/unit/env_tuning.rs"]
mod tests;
