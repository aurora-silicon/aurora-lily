//! Unified linear projection dispatch planner and shared validation helpers.
//!
//! Centralizes the dispatch key `(weight_dtype, weight_layout, act_dtype, m,
//! gpu_caps)`, env-var override parsing, layout-discriminant matching,
//! signed-32-bit/alignment bounds checks, compatible-set grouping, and
//! MLX affine/MXFP8 layout validation shared across `projection`, `glm53`,
//! `qwen_gguf`, `inkling2`, `mlx_ext`, `mlx_f32`, and `moe_ffn`.
//!
//! Every kernel selection, threshold, workgroup shape, and reduction order
//! matches the backend-specific hot paths it unifies.

use std::mem::{Discriminant, discriminant};

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};

pub use super::glm53::QWeightLayout;

/// Activation element format feeding a linear or MoE projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ActDType {
    /// Contiguous or strided F32 activations (`glm53`, `gemma4`, `inkling2`, `mlx_f32`).
    F32,
    /// BFloat16 activations (`qwen_gguf`, `quant`, `mlx_ext`).
    Bf16,
    /// Pre-quantized signed INT8 g32 activations with `vec2(sx, xsum)` metadata.
    #[allow(dead_code)]
    I8G32,
}

/// Snapshot of device capabilities consulted by linear and MoE planners.
///
/// Capturing these fields in a plain `Copy` struct lets dispatch policy be
/// unit-tested without constructing a live Vulkan or Metal context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GpuCaps {
    pub matrix_units: bool,
    pub matrix16_int8: bool,
    pub matrix8_bf16: bool,
    pub shader_int8: bool,
    pub max_wg: usize,
    pub is_linux: bool,
}

impl GpuCaps {
    pub(crate) fn from_ctx(ctx: &MetalContext) -> Self {
        Self {
            matrix_units: ctx.matrix_units(),
            matrix16_int8: ctx.matrix16_int8(),
            matrix8_bf16: ctx.matrix8_bf16(),
            shader_int8: ctx.shader_int8(),
            max_wg: ctx.max_workgroup_invocations(),
            is_linux: cfg!(target_os = "linux"),
        }
    }
}

/// Dispatch key unifying dense and verify-batch linear routing decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LinearDispatchKey {
    pub weight_dtype: GgmlType,
    pub weight_layout: Discriminant<QWeightLayout>,
    pub act_dtype: ActDType,
    pub m: usize,
    pub gpu_caps: GpuCaps,
}

impl LinearDispatchKey {
    pub(crate) fn new(
        weight_dtype: GgmlType,
        layout: QWeightLayout,
        act_dtype: ActDType,
        m: usize,
        gpu_caps: GpuCaps,
    ) -> Self {
        Self {
            weight_dtype,
            weight_layout: discriminant(&layout),
            act_dtype,
            m,
            gpu_caps,
        }
    }

    pub(crate) fn is_repacked_q8_0(&self) -> bool {
        self.weight_layout == discriminant(&QWeightLayout::Q8_0NaxTile16x32)
    }

    pub(crate) fn is_row_major(&self) -> bool {
        self.weight_layout == discriminant(&QWeightLayout::RowMajor)
    }
}

/// High-level kernel family selected for a dense projection call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectionPlan {
    /// Exact GEMV reduction (`m <= gemv_limit`).
    Gemv,
    /// M5 16x16x16 `SINT8 x SINT8 -> SINT32` direct Q8_0 prefill GEMM.
    #[allow(dead_code)]
    I8Q8_0Prefill,
    /// Short-prompt direct-load NAX cooperative-matrix partition (`gemv_limit < m <= 16`).
    CmatShortPrompt,
    /// Wide prefill GEMM (`gemm_bx` over prepared BF16 input or direct F32 `gemm`).
    PrefillGemm,
}

/// Shared row-count limits matching `glm53` and `qwen_gguf`.
pub(crate) const GEMV_MAX_ROWS: usize = 4;
pub(crate) const GEMV_MAX_ROWS_WIDE: usize = 8;
pub(crate) const GEMV_MAX_ROWS_VERIFY: usize = 16;

/// Each format names its compiled generic shaders once. The length also
/// determines the chunk size after more specialized dispatches decline.
pub(super) fn generic_gemv_names(ty: GgmlType) -> &'static [&'static str] {
    macro_rules! rows {
        ($tag:literal, $($m:literal),+) => {
            &[$(concat!("glm53_gemv_", $tag, "_m", $m)),+]
        };
    }
    macro_rules! narrow {
        ($tag:literal) => {
            rows!($tag, 1, 2, 3, 4)
        };
    }
    macro_rules! wide {
        ($tag:literal) => {
            rows!($tag, 1, 2, 3, 4, 5, 6, 7, 8)
        };
    }
    match ty {
        GgmlType::Q8_0 => wide!("q8_0"),
        GgmlType::Q4K => wide!("q4_k"),
        GgmlType::Q2K => wide!("q2_k"),
        GgmlType::Iq2Xxs => wide!("iq2_xxs"),
        GgmlType::Bf16 => wide!("bf16"),
        GgmlType::F32 => wide!("f32"),
        GgmlType::F16 => wide!("f16"),
        GgmlType::Q4_0 => narrow!("q4_0"),
        GgmlType::Q5K => wide!("q5_k"),
        GgmlType::Q6K => wide!("q6_k"),
        GgmlType::Iq4Nl => narrow!("iq4_nl"),
        GgmlType::Iq2S => narrow!("iq2_s"),
        GgmlType::Mxfp4 => narrow!("mxfp4"),
        GgmlType::Nvfp4 => narrow!("nvfp4"),
        GgmlType::Q1_0 => narrow!("q1_0"),
        GgmlType::Q2_0 => narrow!("q2_0"),
        GgmlType::Iq2Xs => narrow!("iq2_xs"),
        GgmlType::Iq3Xxs => narrow!("iq3_xxs"),
        GgmlType::Iq3S => narrow!("iq3_s"),
        GgmlType::Iq1S => narrow!("iq1_s"),
        GgmlType::Iq4Xs => narrow!("iq4_xs"),
        GgmlType::Iq1M => narrow!("iq1_m"),
        GgmlType::I32 | GgmlType::Q5_0 | GgmlType::Q5_1 => &[],
    }
}

/// Keep the default chunk size for unsupported formats. The dispatch
/// rejects them at kernel selection, before encoding a pass.
pub(super) fn generic_gemv_max_rows(ty: GgmlType) -> usize {
    generic_gemv_names(ty).len().max(GEMV_MAX_ROWS)
}

/// Rows a GGUF GEMV over weights of `ty` takes at once on F32 activations.
/// IQ4_XS reads its weights once for eight rows through `g16_gemv_iq4_xs_m*`
/// on G13..G16 (an LM head read once a verify round); other GPUs run it in
/// four-row chunks inside the same call.
pub(crate) fn gemv_max_rows_gguf(ty: GgmlType) -> usize {
    if ty == GgmlType::Iq4Xs { GEMV_MAX_ROWS_WIDE } else { generic_gemv_max_rows(ty) }
}

/// Returns `(block_vals, block_bytes, min_align)` for raw K-quant NAX cmat paths.
pub(crate) fn kquant_raw_layout(ty: GgmlType) -> Option<(usize, usize, usize)> {
    match ty {
        GgmlType::Q4K => Some((256, 144, 4)),
        GgmlType::Q5K => Some((256, 176, 4)),
        GgmlType::Q6K => Some((256, 210, 2)),
        _ => None,
    }
}

/// Returns the layout discriminant for `layout`.
pub(crate) fn layout_discriminant(
    layout: QWeightLayout,
) -> Discriminant<QWeightLayout> {
    discriminant(&layout)
}

/// Grouping key ensuring compatible weights share decoder, layout variant, width,
/// and row byte stride.
pub(crate) fn compatible_weight_key(
    ty: GgmlType,
    layout: QWeightLayout,
    cols: usize,
    row_bytes: usize,
) -> (GgmlType, Discriminant<QWeightLayout>, usize, usize) {
    (ty, layout_discriminant(layout), cols, row_bytes)
}

// ---------------------------------------------------------------------------
// Centralized env-var override parsers
// ---------------------------------------------------------------------------

/// Default-on boolean flag: enabled unless the variable is literally `"0"`.
pub(crate) fn env_flag_default_on(var: &str) -> bool {
    std::env::var_os(var).is_none_or(|v| v != "0")
}

/// Default-off strict `"1"` flag.
pub(crate) fn env_flag_strict_on(var: &str) -> bool {
    std::env::var(var).as_deref() == Ok("1")
}

/// Default-on boolean flag where trimmed case-insensitive `0|false|off|no` disables.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_bool_not_false(raw: &str) -> bool {
    !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
}

/// Reads a default-on flag using [`parse_bool_not_false`].
#[cfg(target_os = "linux")]
pub(crate) fn env_bool_not_false(var: &str) -> bool {
    std::env::var(var).is_err()
        || std::env::var(var).is_ok_and(|v| parse_bool_not_false(&v))
}

/// Parses a strict boolean override (`1|on|true` / `0|off|false`),
/// returning `None` for unrecognized values.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_strict_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => Some(true),
        "0" | "off" | "false" => Some(false),
        _ => None,
    }
}

/// Reads a default-on strict boolean override, warning and falling back to
/// `false` on unknown or non-UTF-8 values (preserving `LILY_MOE_SMALLM_M16`
/// semantics).
#[cfg(target_os = "linux")]
pub(crate) fn env_bool_default_on_warn(var: &str, disabled_label: &str) -> bool {
    match std::env::var(var) {
        Err(std::env::VarError::NotPresent) => true,
        Ok(v) => match parse_strict_bool(&v) {
            Some(b) => b,
            None => {
                eprintln!("warning: unknown {var}={v:?}; disabling {disabled_label}");
                false
            }
        },
        Err(std::env::VarError::NotUnicode(v)) => {
            eprintln!("warning: non-UTF-8 {var}={v:?}; disabling {disabled_label}");
            false
        }
    }
}

/// Parses an optional `{1, 2, 4}` rows-per-subgroup override; unknown values
/// warn and force `Some(1)`.
#[cfg(target_os = "linux")]
pub(crate) fn env_opt_rows_124(var: &str) -> Option<usize> {
    match std::env::var(var).ok().as_deref() {
        None | Some("") => None,
        Some("1") => Some(1),
        Some("2") => Some(2),
        Some("4") => Some(4),
        Some(other) => {
            eprintln!("{var}={other}: unknown value (expected 1, 2, or 4), using 1");
            Some(1)
        }
    }
}

/// Parses a positive `usize` override (clamped to `>= 1`), warning and falling
/// back to `default` on invalid or unreadable values.
pub(crate) fn env_usize_min1(var: &str, default: usize) -> usize {
    match std::env::var(var) {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(v) => v.max(1),
            Err(_) => {
                eprintln!("warning: invalid {var}={raw:?}; using default {default}");
                default
            }
        },
        Err(std::env::VarError::NotPresent) => default,
        Err(err) => {
            eprintln!("warning: unreadable {var} ({err}); using default {default}");
            default
        }
    }
}

/// Shared `LILY_G16_KERNELS` override (default on unless set to `"0"`).
pub(crate) fn g16_kernels_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_G16_KERNELS"))
}

/// Shared `LILY_REPACK_Q8=1` override check combined with a CLI flag.
pub(crate) fn repack_q8_enabled(flag: bool) -> bool {
    flag || env_flag_strict_on("LILY_REPACK_Q8")
}

/// Shared `LILY_REPACK_Q4K=1` override check combined with a CLI flag.
pub(crate) fn repack_q4k_enabled(flag: bool) -> bool {
    flag || env_flag_strict_on("LILY_REPACK_Q4K")
}

/// Shared `LILY_CMAT_Q4K` override (default on unless set to `"0"`).
pub(crate) fn cmat_q4_k_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_CMAT_Q4K"))
}

/// Shared `LILY_CMAT_Q8_0` override (default on unless set to `"0"`).
pub(crate) fn cmat_q8_0_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_CMAT_Q8_0"))
}

/// Shared `LILY_GLM53_CMAT_BF16` override (default on unless set to `"0"`).
pub(crate) fn glm53_cmat_bf16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_GLM53_CMAT_BF16"))
}

/// Shared `LILY_QG_CMAT_BF16` override (default on unless set to `"0"`).
pub(crate) fn qg_cmat_bf16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_QG_CMAT_BF16"))
}

/// Shared `LILY_QG_CM8` override (default on unless set to `"0"`).
pub(crate) fn qg_cm8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_QG_CM8"))
}

/// Shared `LILY_Q8_OZAKI` override (default on unless set to `"0"`).
pub(crate) fn q8_ozaki_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("LILY_Q8_OZAKI"))
}

/// Shared `LILY_Q8_REPACK_VARIANT` override (`"n16_sk4"` vs default `"n16_sk8"`).
pub(crate) fn q8_repack_use_sk4() -> bool {
    static USE_SK4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE_SK4.get_or_init(|| {
        std::env::var("LILY_Q8_REPACK_VARIANT").as_deref() == Ok("n16_sk4")
    })
}

/// Parses raw K-quant cmat activation-row threshold modes (`all`/`m1`, `m3`,
/// `m5`, `m8`, `m9`, or `0`/`off`/`false`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CmatKquantRawMode {
    Off,
    All,
    M3,
    M5,
    M8,
    M9,
}

impl CmatKquantRawMode {
    pub(crate) fn parse(
        raw: Option<&str>,
        var: &str,
        allowed: bool,
        default: Self,
    ) -> Self {
        if !allowed {
            return Self::Off;
        }
        match raw {
            None | Some("1") => default,
            Some("0") | Some("off") | Some("false") => Self::Off,
            Some("all") | Some("m1") => Self::All,
            Some("m3") => Self::M3,
            Some("m5") => Self::M5,
            Some("m8") => Self::M8,
            Some("m9") => Self::M9,
            Some(other) => {
                eprintln!(
                    "warning: unknown {var}={other:?}; disabling raw cmat k-quant"
                );
                Self::Off
            }
        }
    }

    pub(crate) fn from_env(var: &str, allowed: bool, default: Self) -> Self {
        Self::parse(std::env::var(var).ok().as_deref(), var, allowed, default)
    }

    pub(crate) fn min_m(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::All => Some(1),
            Self::M3 => Some(3),
            Self::M5 => Some(5),
            Self::M8 => Some(8),
            Self::M9 => Some(9),
        }
    }
}

/// Selects the high-level projection plan for a dense `ProjectionRows` call.
pub(crate) fn plan_projection_rows(
    len: usize,
    gemv_limit: usize,
    caps: GpuCaps,
    can_i8_q8_0: bool,
) -> ProjectionPlan {
    if can_i8_q8_0 {
        return ProjectionPlan::I8Q8_0Prefill;
    }
    if len <= gemv_limit {
        return ProjectionPlan::Gemv;
    }
    if caps.is_linux && caps.matrix_units && len <= GEMV_MAX_ROWS_VERIFY {
        return ProjectionPlan::CmatShortPrompt;
    }
    ProjectionPlan::PrefillGemm
}

// ---------------------------------------------------------------------------
// Alignment and signed 32-bit SPIR-V OpAccessChain bounds helpers
// ---------------------------------------------------------------------------

/// Checks whether a tensor binding offset satisfies `align` bytes.
#[inline]
pub(crate) fn aligned_offset(t: &Tensor, align: usize) -> bool {
    t.binding().1.is_multiple_of(align)
}

/// Checks whether `elems` fits in a signed 32-bit SPIR-V `OpAccessChain` index.
#[inline]
pub(crate) fn fits_signed_i32(elems: usize) -> bool {
    i32::try_from(elems).is_ok()
}

/// Checks whether `rows * (row_bytes / 2)` fits in a signed 32-bit `u16` index.
#[inline]
pub(crate) fn u16_weight_fits_i32(rows: usize, row_bytes: usize) -> bool {
    rows.checked_mul(row_bytes / 2).is_some_and(fits_signed_i32)
}

/// Checks whether `m * (stride / vec_elems)` fits in a signed 32-bit vector index.
#[inline]
pub(crate) fn vec_rows_fit_i32(m: usize, stride: usize, vec_elems: usize) -> bool {
    stride.is_multiple_of(vec_elems)
        && m.checked_mul(stride / vec_elems).is_some_and(fits_signed_i32)
}

/// Checks whether a repacked `Q8_0NaxTile16x32` weight fits signed 32-bit
/// `uvec2` indices (`i32::MAX`, ~17 GiB per tensor).
#[inline]
pub(crate) fn repacked_q8_0_fits_i32(rows: usize, cols: usize) -> bool {
    let n_tiles = rows.div_ceil(16);
    let n_blocks = cols / 32;
    n_tiles
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(68))
        .is_some_and(fits_signed_i32)
}

/// Checks whether a repacked `Q4KNaxTile16x32` weight fits signed 32-bit
/// `uvec2` indices (`i32::MAX`): 40 `uvec2` slots per 320-byte tile.
#[inline]
pub(crate) fn repacked_q4_k_fits_i32(rows: usize, cols: usize) -> bool {
    let n_tiles = rows.div_ceil(16);
    let n_blocks = cols / 32;
    n_tiles
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(40))
        .is_some_and(fits_signed_i32)
}

/// Validates a packed MLX affine weight layout shared by `mlx_ext` and `mlx_f32`.
///
/// `allow_q4_q8` controls whether 4-bit and 8-bit weights are accepted (true for
/// `mlx_f32`, false for `mlx_ext` which delegates 4/8-bit affine to `quant`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_mlx_affine_layout(
    codes: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bits: usize,
    group_size: usize,
    k: usize,
    rows: usize,
    allow_q4_q8: bool,
    what: &str,
) -> Result<()> {
    let bits_ok = if allow_q4_q8 {
        matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
    } else {
        matches!(bits, 2 | 3 | 5 | 6)
    };
    ensure!(
        bits_ok,
        "{what}: unsupported MLX affine bit width {bits} (expected {})",
        if allow_q4_q8 { "2, 3, 4, 5, 6, or 8" } else { "2, 3, 5, or 6" }
    );
    ensure!(
        matches!(group_size, 32 | 64 | 128),
        "{what}: unsupported group size {group_size} (expected 32, 64, or 128)"
    );
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "{what}: k={k} must be a positive multiple of 32"
    );
    ensure!(
        k.is_multiple_of(group_size),
        "{what}: k={k} must be divisible by group_size={group_size}"
    );
    ensure!(rows > 0, "{what}: row count must be positive");
    let words_per_row = (k / 32) * bits;
    let groups = k / group_size;
    ensure!(
        codes.dtype() == DType::U32 && codes.shape() == [rows, words_per_row],
        "{what}: codes must be U32 [{rows}, {words_per_row}], got {:?} {:?}",
        codes.dtype(),
        codes.shape()
    );
    ensure!(
        scales.dtype() == DType::BF16 && scales.shape() == [rows, groups],
        "{what}: scales must be BF16 [{rows}, {groups}], got {:?} {:?}",
        scales.dtype(),
        scales.shape()
    );
    ensure!(
        biases.dtype() == DType::BF16 && biases.shape() == [rows, groups],
        "{what}: biases must be BF16 [{rows}, {groups}], got {:?} {:?}",
        biases.dtype(),
        biases.shape()
    );
    ensure!(aligned_offset(codes, 4), "{what}: codes offset must be 4-byte aligned");
    Ok(())
}

/// Validates an OCP MXFP8 weight layout shared by `mlx_ext` and `mlx_f32`.
#[cfg(target_os = "linux")]
pub(crate) fn validate_mlx_mxfp8_layout(
    codes: &Tensor,
    scales: &Tensor,
    k: usize,
    rows: usize,
    require_16b_align: bool,
    what: &str,
) -> Result<()> {
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "{what}: k={k} must be a positive multiple of 32"
    );
    ensure!(rows > 0, "{what}: row count must be positive");
    let codes_bytes = rows * k;
    let scale_bytes = rows * (k / 32);
    ensure!(
        matches!(codes.dtype(), DType::U32 | DType::I8)
            && codes.byte_len() == codes_bytes
            && !codes.shape().is_empty()
            && codes.shape()[0] == rows,
        "{what}: MXFP8 codes must be U32 [{rows}, {}] or I8 [{rows}, {k}], got {:?} {:?}",
        k / 4,
        codes.dtype(),
        codes.shape()
    );
    ensure!(
        matches!(scales.dtype(), DType::I8 | DType::U32)
            && scales.byte_len() == scale_bytes
            && !scales.shape().is_empty()
            && scales.shape()[0] == rows,
        "{what}: MXFP8 scales must be I8 [{rows}, {}] (or packed U32 of {scale_bytes} bytes), \
         got {:?} {:?}",
        k / 32,
        scales.dtype(),
        scales.shape()
    );
    let align = if require_16b_align { 16 } else { 4 };
    ensure!(
        aligned_offset(codes, align),
        "{what}: MXFP8 codes offset must be {align}-byte aligned"
    );
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/linear.rs"]
mod tests;
