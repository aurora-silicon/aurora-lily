//! Shared single-pass FP4 routed-expert MoE verify dispatch layer.
//!
//! Ported from oMLX's `fp4_expert_rows.py`: for multi-token verify and small
//! batches (`M = 2..=16`), deduplicating routed `(row, slot)` pairs by
//! `expert_id` lets every FP4 MoE model (`Mistral 5 Nano`, `DeepSeek V4`,
//! `Inkling 2`, and future MXFP4/NVFP4 MoE checkpoints) stream each active
//! expert's weights from DRAM once while computing all rows routed to it in
//! registers. Single-token decode (`M == 1`) and large prefill (`M > 16`)
//! keep their existing fast paths untouched.

use anyhow::{Result, ensure};

use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// Minimum number of rows for single-pass FP4 MoE verify dispatch.
pub const FP4_SINGLE_PASS_MIN_ROWS: usize = 2;
/// Maximum number of rows per single-pass FP4 MoE verify tile.
pub const FP4_SINGLE_PASS_MAX_ROWS: usize = 16;
/// Number of `u32` words per deduplicated plan tile:
/// `[expert, count, 0, 0, member_0..member_15]`.
pub const FP4_PLAN_TILE_WORDS: usize = 20;
/// Header words before the first tile in the plan buffer (`[tile_count, 0, 0, 0]`).
pub const FP4_PLAN_HEADER_WORDS: usize = 4;

/// Minimum `u32` words required for a plan buffer covering `max_tiles` tiles.
#[inline]
pub const fn fp4_plan_words(max_tiles: usize) -> usize {
    FP4_PLAN_HEADER_WORDS + FP4_PLAN_TILE_WORDS * max_tiles
}

/// Returns whether `LILY_FP4_MOE_SINGLE_PASS` enables single-pass FP4 MoE
/// verify dispatch (default OFF; `1` / `true` / `yes` opts in until full-model
/// cold-DRAM A/B benchmarks validate a net win).
pub fn fp4_single_pass_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LILY_FP4_MOE_SINGLE_PASS").ok().as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

/// Returns whether `rows` belongs on the single-pass FP4 MoE verify path.
/// Decode (`rows == 1`) and large prefill (`rows > 16`) always return `false`.
#[inline]
pub fn is_single_pass_verify(rows: usize) -> bool {
    (FP4_SINGLE_PASS_MIN_ROWS..=FP4_SINGLE_PASS_MAX_ROWS).contains(&rows)
}

/// Activation applied by single-pass split-tensor projection kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Fp4ProjAct {
    /// Identity (used for `down` projections).
    None = 0,
    /// Clamped squared ReLU `(16 * tanh(max(x, 0) / 16))^2` (Mistral 5 Nano).
    Relu2Clamped16 = 1,
}

/// Activation applied by fused single-pass `gate_up` kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Fp4GateUpAct {
    /// `silu(min(g, limit)) * clamp(u, -limit, limit)` when `limit > 1e-6`.
    Swiglu = 0,
    /// `relu2_clamped16(g) * u`.
    Relu2Clamped16 = 1,
    /// `gelu_tanh(g) * u`.
    GeluTanh = 2,
}

/// Dispatches the deduplicating expert planner for `pairs` routed slots.
///
/// `plan` must hold at least [`fp4_plan_words`]`(pairs)` `u32` words. Because
/// each tile is anchored at a distinct input slot, `pairs` is a strict upper
/// bound on the emitted tile count even when an expert appears >16 times.
pub fn dispatch_fp4_expert_plan(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ids: &Tensor,
    plan: &Tensor,
    pairs: usize,
) -> Result<usize> {
    ensure!(pairs > 0, "fp4_expert_plan requires pairs > 0");
    ensure!(
        ids.dtype() == DType::U32 && ids.numel() >= pairs,
        "fp4_expert_plan ids must be U32 len >= {pairs}"
    );
    ensure!(
        plan.dtype() == DType::U32 && plan.numel() >= fp4_plan_words(pairs),
        "fp4_expert_plan plan buffer too small ({} < {})",
        plan.numel(),
        fp4_plan_words(pairs)
    );
    let pipeline = ctx.pipeline("fp4_expert_plan", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[ids.binding(), plan.binding()],
        &[&u32_bytes(pairs)],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    Ok(pairs)
}

/// Single-pass split-tensor MXFP4 projection (`codes: u32[E,N,K/8]`,
/// `scales: u8[E,N,K/32]`).
///
/// When `per_row_input` is true (`up` projection), pair `p` reads input row
/// `p / topk`; otherwise (`down` projection) it reads input row `p`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_mxfp4_split_proj(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    codes: &Tensor,
    scales: &Tensor,
    plan: &Tensor,
    x: &Tensor,
    y: &Tensor,
    k: usize,
    n: usize,
    topk: usize,
    max_tiles: usize,
    per_row_input: bool,
    act: Fp4ProjAct,
) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(32), "MXFP4 k={k} must be a multiple of 32");
    ensure!(n > 0 && topk > 0 && max_tiles > 0, "invalid MXFP4 split proj shape");
    ensure!(
        x.dtype() == DType::F32 && y.dtype() == DType::F32,
        "fp4_mxfp4_split_proj expects F32 activations"
    );
    ensure!(
        plan.numel() >= fp4_plan_words(max_tiles),
        "fp4_mxfp4_split_proj plan buffer too small"
    );
    let flags = u32::from(per_row_input) | ((act as u32) << 1);
    let pipeline = ctx.pipeline("fp4_mxfp4_split_proj", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[codes.binding(), scales.binding(), plan.binding(), x.binding(), y.binding()],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(topk), &u32_bytes(flags as usize)],
        Grid::Threadgroups {
            groups: (n.div_ceil(16), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Single-pass split-tensor MXFP4 fused `gate_up` + activation.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_mxfp4_split_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_codes: &Tensor,
    gate_scales: &Tensor,
    up_codes: &Tensor,
    up_scales: &Tensor,
    plan: &Tensor,
    x: &Tensor,
    out: &Tensor,
    k: usize,
    n: usize,
    topk: usize,
    max_tiles: usize,
    act: Fp4GateUpAct,
    limit: f32,
) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(32), "MXFP4 k={k} must be a multiple of 32");
    ensure!(n > 0 && topk > 0 && max_tiles > 0, "invalid MXFP4 split gate_up shape");
    ensure!(
        x.dtype() == DType::F32 && out.dtype() == DType::F32,
        "fp4_mxfp4_split_gate_up expects F32 activations"
    );
    ensure!(
        plan.numel() >= fp4_plan_words(max_tiles),
        "fp4_mxfp4_split_gate_up plan buffer too small"
    );
    let pipeline = ctx.pipeline("fp4_mxfp4_split_gate_up", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate_codes.binding(),
            gate_scales.binding(),
            up_codes.binding(),
            up_scales.binding(),
            plan.binding(),
            x.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(topk),
            &u32_bytes(act as usize),
            &f32_bytes(limit),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(4), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Single-pass interleaved GGML `block_mxfp4` fused `gate_up` + activation.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_mxfp4_ggml_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_w: &Tensor,
    up_w: &Tensor,
    plan: &Tensor,
    x: &Tensor,
    out: &Tensor,
    k: usize,
    n: usize,
    topk: usize,
    row_bytes: usize,
    max_tiles: usize,
    act: Fp4GateUpAct,
    limit: f32,
) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(32), "GGML MXFP4 k={k} must be a multiple of 32");
    ensure!(
        row_bytes == (k / 32) * 17,
        "GGML MXFP4 row_bytes {row_bytes} != {}",
        (k / 32) * 17
    );
    ensure!(n > 0 && topk > 0 && max_tiles > 0, "invalid GGML MXFP4 gate_up shape");
    ensure!(
        x.dtype() == DType::F32 && out.dtype() == DType::F32,
        "fp4_mxfp4_ggml_gate_up expects F32 activations"
    );
    ensure!(
        plan.numel() >= fp4_plan_words(max_tiles),
        "fp4_mxfp4_ggml_gate_up plan buffer too small"
    );
    let pipeline = ctx.pipeline("fp4_mxfp4_ggml_gate_up", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[gate_w.binding(), up_w.binding(), plan.binding(), x.binding(), out.binding()],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(topk),
            &u32_bytes(row_bytes),
            &u32_bytes(act as usize),
            &f32_bytes(limit),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(4), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Single-pass interleaved GGML `block_mxfp4` `down` projection.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_mxfp4_ggml_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &Tensor,
    plan: &Tensor,
    x: &Tensor,
    y: &Tensor,
    k: usize,
    n: usize,
    row_bytes: usize,
    max_tiles: usize,
) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(32), "GGML MXFP4 k={k} must be a multiple of 32");
    ensure!(
        row_bytes == (k / 32) * 17,
        "GGML MXFP4 row_bytes {row_bytes} != {}",
        (k / 32) * 17
    );
    ensure!(n > 0 && max_tiles > 0, "invalid GGML MXFP4 down shape");
    ensure!(
        x.dtype() == DType::F32 && y.dtype() == DType::F32,
        "fp4_mxfp4_ggml_down expects F32 activations"
    );
    ensure!(
        plan.numel() >= fp4_plan_words(max_tiles),
        "fp4_mxfp4_ggml_down plan buffer too small"
    );
    let pipeline = ctx.pipeline("fp4_mxfp4_ggml_down", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[w.binding(), plan.binding(), x.binding(), y.binding()],
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(row_bytes)],
        Grid::Threadgroups {
            groups: (n.div_ceil(4), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Single-pass interleaved GGML `block_nvfp4` fused `gate_up` + activation.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_nvfp4_ggml_gate_up(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate_w: &Tensor,
    up_w: &Tensor,
    plan: &Tensor,
    x: &Tensor,
    out: &Tensor,
    outer_scales: Option<&Tensor>,
    k: usize,
    n: usize,
    topk: usize,
    row_bytes: usize,
    max_tiles: usize,
    act: Fp4GateUpAct,
    limit: f32,
) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(64), "GGML NVFP4 k={k} must be a multiple of 64");
    ensure!(
        row_bytes == (k / 64) * 36,
        "GGML NVFP4 row_bytes {row_bytes} != {}",
        (k / 64) * 36
    );
    ensure!(n > 0 && topk > 0 && max_tiles > 0, "invalid GGML NVFP4 gate_up shape");
    ensure!(
        x.dtype() == DType::F32 && out.dtype() == DType::F32,
        "fp4_nvfp4_ggml_gate_up expects F32 activations"
    );
    ensure!(
        plan.numel() >= fp4_plan_words(max_tiles),
        "fp4_nvfp4_ggml_gate_up plan buffer too small"
    );
    if let Some(os) = outer_scales {
        ensure!(
            os.dtype() == DType::F32,
            "fp4_nvfp4_ggml_gate_up outer_scales expects F32"
        );
    }
    let has_outer = outer_scales.is_some();
    let scales_binding = outer_scales.unwrap_or(x).binding();
    let pipeline = ctx.pipeline("fp4_nvfp4_ggml_gate_up", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            gate_w.binding(),
            up_w.binding(),
            plan.binding(),
            x.binding(),
            out.binding(),
            scales_binding,
        ],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(topk),
            &u32_bytes(row_bytes),
            &u32_bytes(act as usize),
            &f32_bytes(limit),
            &u32_bytes(usize::from(has_outer)),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(4), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

/// Single-pass interleaved GGML `block_nvfp4` `down` projection.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_nvfp4_ggml_down(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &Tensor,
    plan: &Tensor,
    x: &Tensor,
    y: &Tensor,
    outer_scales: Option<&Tensor>,
    k: usize,
    n: usize,
    row_bytes: usize,
    max_tiles: usize,
) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(64), "GGML NVFP4 k={k} must be a multiple of 64");
    ensure!(
        row_bytes == (k / 64) * 36,
        "GGML NVFP4 row_bytes {row_bytes} != {}",
        (k / 64) * 36
    );
    ensure!(n > 0 && max_tiles > 0, "invalid GGML NVFP4 down shape");
    ensure!(
        x.dtype() == DType::F32 && y.dtype() == DType::F32,
        "fp4_nvfp4_ggml_down expects F32 activations"
    );
    ensure!(
        plan.numel() >= fp4_plan_words(max_tiles),
        "fp4_nvfp4_ggml_down plan buffer too small"
    );
    if let Some(os) = outer_scales {
        ensure!(
            os.dtype() == DType::F32,
            "fp4_nvfp4_ggml_down outer_scales expects F32"
        );
    }
    let has_outer = outer_scales.is_some();
    let scales_binding = outer_scales.unwrap_or(x).binding();
    let pipeline = ctx.pipeline("fp4_nvfp4_ggml_down", "", MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[w.binding(), plan.binding(), x.binding(), y.binding(), scales_binding],
        &[
            &u32_bytes(k),
            &u32_bytes(n),
            &u32_bytes(row_bytes),
            &u32_bytes(usize::from(has_outer)),
        ],
        Grid::Threadgroups {
            groups: (n.div_ceil(4), max_tiles, 1),
            threadgroup: (128, 1, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/fp4_moe.rs"]
mod tests;
