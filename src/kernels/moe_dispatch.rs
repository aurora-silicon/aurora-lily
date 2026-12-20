//! Unified MoE routing policy and grouped/slotted validation helpers.
//!
//! Centralizes the shared heuristics across `grouped_moe`, `glm53`,
//! `qwen_gguf`, `inkling2`, `quant`, and `moe_ffn`:
//! - row-shift encoding (`used` power-of-two shift vs fallback division bit)
//! - tile-height selection (`r128` vs `r64`) and max-tile upper bounds
//! - resident vs slotted expert-cache row validation
//! - env-var policy queries (`LILY_INT8_MOE`, `LILY_QG_MOE`,
//!   `LILY_MOE_SMALLM_M16`, `LILY_G16_KERNELS`)
//! - exact-F32 grouped verify MoE eligibility
//!
//! Every threshold, kernel selection, and error check matches the callers it
//! unifies.

use anyhow::{Result, ensure};

use crate::gguf::GgmlType;
#[cfg(target_os = "linux")]
use crate::kernels::linear::env_bool_default_on_warn;
use crate::kernels::linear::{GpuCaps, env_flag_default_on, g16_kernels_enabled};
use crate::tensor::{DType, Tensor};

/// Default pair-to-expert ratio at which grouped MoE kernels switch from
/// 64-row tiles (`r64`) to 128-row tiles (`r128`).
pub(crate) const R128_PAIRS_PER_EXPERT: usize = 48;

/// Maximum activation rows handled by grouped exact-F32 verify MoE kernels.
pub(crate) const VERIFY_GROUPED_MAX_ROWS: usize = 8;

/// Dispatch key describing a routed MoE call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct MoeDispatchKey {
    pub gate_ty: GgmlType,
    pub down_ty: GgmlType,
    pub m: usize,
    pub used: usize,
    pub experts: usize,
    pub slotted: bool,
    pub caps: GpuCaps,
}

/// Encodes the pair-to-token row mapping parameter consumed by grouped MoE
/// kernels: a shift for power-of-two `used`, or `0x8000_0000 | used` for
/// integer division.
#[inline]
pub(crate) fn pair_row_shift(used: usize) -> Result<usize> {
    ensure!((1..1 << 31).contains(&used), "experts used {used}");
    Ok(if used.is_power_of_two() {
        used.trailing_zeros() as usize
    } else {
        0x8000_0000 | used
    })
}

/// Returns whether grouped MoE kernels should select 128-row tiles (`r128`)
/// instead of 64-row tiles (`r64`).
#[inline]
pub(crate) fn select_r128_tile(
    pairs: usize,
    experts: usize,
    force: Option<bool>,
) -> bool {
    force.unwrap_or(pairs >= R128_PAIRS_PER_EXPERT * experts)
}

/// Upper bound on emitted `(expert_or_slot, first_pair, count)` tiles for a
/// grouped MoE dispatch covering `pairs` routed pairs across `experts`.
#[inline]
pub(crate) fn grouped_max_tiles(
    pairs: usize,
    experts: usize,
    tile_rows: usize,
) -> usize {
    pairs.div_ceil(tile_rows) + experts
}

/// Validates a grouped MoE `slot_of` indirection table.
pub(crate) fn check_slot_table(table: &Tensor, experts: usize) -> Result<()> {
    ensure!(
        table.dtype() == DType::U32 && table.numel() >= experts,
        "grouped MoE slot table of {:?} len {} < {experts}",
        table.dtype(),
        table.numel()
    );
    Ok(())
}

/// Validates expert stack row counts for either resident (`experts` contiguous
/// experts) or slotted (`slot_of` slab) grouped MoE dispatches, returning the
/// slot count.
pub(crate) fn validate_grouped_expert_rows(
    gate_rows: usize,
    up_rows: usize,
    down_rows: usize,
    ff: usize,
    hidden: usize,
    experts: usize,
    slotted: bool,
) -> Result<usize> {
    if slotted {
        ensure!(
            gate_rows >= ff
                && up_rows == gate_rows
                && gate_rows.is_multiple_of(ff)
                && down_rows.is_multiple_of(hidden)
                && gate_rows / ff == down_rows / hidden,
            "grouped MoE slab rows inconsistent ({gate_rows} / {ff}, {down_rows} / {hidden})"
        );
        Ok(gate_rows / ff)
    } else {
        ensure!(
            gate_rows >= experts * ff
                && up_rows >= experts * ff
                && down_rows >= experts * hidden,
            "grouped MoE weight rows too small for {experts} experts"
        );
        Ok(experts)
    }
}

/// Shared `LILY_QG_MOE=old` override (falls back to one-row-a-subgroup expert
/// kernels for A/B comparisons).
pub(crate) fn qg_old_moe() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var("LILY_QG_MOE").is_ok_and(|v| v == "old"))
}

/// Shared `LILY_INT8_MOE` policy for affine MLX MoE prefill:
/// Q4 defaults ON (`LILY_INT8_MOE=0` disables), while Q8 remains opt-in
/// (`LILY_INT8_MOE=1` enables).
#[inline]
pub(crate) fn parse_int8_moe_for_bits(raw: Option<&str>, bits: usize) -> bool {
    match raw {
        Some("0") => false,
        Some("1") => true,
        _ => bits == 4,
    }
}

/// Whether INT8/UINT8 16x16x16 cooperative-matrix affine MLX MoE prefill is
/// enabled for `bits`.
pub(crate) fn int8_moe_mlx_enabled(caps: GpuCaps, bits: usize) -> bool {
    if !caps.is_linux || !caps.matrix16_int8 {
        return false;
    }
    parse_int8_moe_for_bits(std::env::var("LILY_INT8_MOE").ok().as_deref(), bits)
}

/// Whether GGUF INT8 16x16x16 cooperative-matrix grouped MoE prefill is
/// enabled (default-on on `matrix16_int8`; `LILY_INT8_MOE=0` disables).
pub(crate) fn int8_moe_gguf_enabled(caps: GpuCaps) -> bool {
    caps.matrix16_int8 && env_flag_default_on("LILY_INT8_MOE")
}

/// Whether `LILY_INT8_PREFILL` / `LILY_QWEN_I8_PREFILL` / `LILY_QWEN_I8_DENSE`
/// permit the dense INT8 Q8_0 prefill path.
pub(crate) fn qwen_i8_dense_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        env_flag_default_on("LILY_INT8_PREFILL")
            && env_flag_default_on("LILY_QWEN_I8_PREFILL")
            && env_flag_default_on("LILY_QWEN_I8_DENSE")
    })
}

/// Whether chunked `moe_smallm_q4` execution is enabled for `m = 9..=16` on
/// Linux (`LILY_MOE_SMALLM_M16`, default on).
#[cfg(target_os = "linux")]
pub(crate) fn moe_smallm_m16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        env_bool_default_on_warn("LILY_MOE_SMALLM_M16", "chunked small-m path")
    })
}

/// Whether exact-F32 grouped verify MoE is active on non-matrix-unit GPUs.
pub(crate) fn qwen_use_verify_grouped_moe(caps: GpuCaps) -> bool {
    !caps.matrix_units && g16_kernels_enabled() && !qg_old_moe()
}

/// Whether `Q6_K` deduplicated exact-F32 grouped verify MoE runs on matrix-unit
/// GPUs for `m = 2..=8`.
pub(crate) fn qwen_use_verify_grouped_q6k(
    caps: GpuCaps,
    i8_decode_enabled: bool,
    m: usize,
) -> bool {
    g16_kernels_enabled()
        && i8_decode_enabled
        && caps.shader_int8
        && !qg_old_moe()
        && (2..=VERIFY_GROUPED_MAX_ROWS).contains(&m)
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/moe_dispatch.rs"]
mod tests;
