//! Compute kernels for Adaptive-Looped-Qwen4-35B-A3B sidecar modules.

use anyhow::{Result, ensure};

use crate::kernels::{f32_bytes, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = include_str!("metal/loop_sidecar.metal");
const TG: usize = 256;

/// WorkspaceEntry prep: grouped RMSNorm of `s_prev` and `anchor`, concatenation
/// `[ns | na]` into `cat_out`, plus `base_out = af + gs_tanh * (s_hat - af)` and
/// `ref_rms_out = rms(af)`.
#[allow(clippy::too_many_arguments)]
pub fn loop_entry_prep(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    anchor: &Tensor,
    s_prev: &Tensor,
    norm_s_w: &Tensor,
    norm_a_w: &Tensor,
    gs_tanh: &Tensor,
    cat_out: &Tensor,
    base_out: &Tensor,
    ref_rms_out: &Tensor,
    rows: usize,
    h: usize,
    g: usize,
    eps: f32,
    s_hat_mul_ref_rms: bool,
) -> Result<()> {
    let w = g * h;
    ensure!(rows > 0 && h > 0 && g > 0, "empty loop_entry_prep");
    ensure!(eps.is_finite() && eps > 0.0, "invalid eps {eps}");
    ensure!(
        anchor.dtype() == DType::BF16 && anchor.numel() == rows * w,
        "anchor shape/dtype mismatch"
    );
    ensure!(
        s_prev.dtype() == DType::BF16 && s_prev.numel() == rows * w,
        "s_prev shape/dtype mismatch"
    );
    ensure!(
        norm_s_w.dtype() == DType::F32 && norm_s_w.numel() == w,
        "norm_s_w mismatch"
    );
    ensure!(
        norm_a_w.dtype() == DType::F32 && norm_a_w.numel() == w,
        "norm_a_w mismatch"
    );
    ensure!(gs_tanh.dtype() == DType::F32 && gs_tanh.numel() == w, "gs_tanh mismatch");
    ensure!(
        cat_out.dtype() == DType::BF16 && cat_out.numel() == rows * 2 * w,
        "cat_out mismatch"
    );
    ensure!(
        base_out.dtype() == DType::F32 && base_out.numel() == rows * w,
        "base_out mismatch"
    );
    ensure!(
        ref_rms_out.dtype() == DType::F32 && ref_rms_out.numel() == rows * g,
        "ref_rms_out mismatch"
    );
    let pipeline = ctx.pipeline("loop_entry_prep", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            anchor.binding(),
            s_prev.binding(),
            norm_s_w.binding(),
            norm_a_w.binding(),
            gs_tanh.binding(),
            cat_out.binding(),
            base_out.binding(),
            ref_rms_out.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &f32_bytes(eps),
            &u32_bytes(usize::from(s_hat_mul_ref_rms)),
        ],
        Grid::Threadgroups { groups: (rows * g, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// WorkspaceEntry combine: optional per-stream RMS match of `delta_in` to
/// `ref_rms`, then `out = bf16(base_in + gm_eff * delta_eff)`.
#[allow(clippy::too_many_arguments)]
pub fn loop_entry_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    base_in: &Tensor,
    delta_in: &Tensor,
    ref_rms: &Tensor,
    gm_eff: &Tensor,
    out: &Tensor,
    rows: usize,
    h: usize,
    g: usize,
    eps: f32,
    delta_rms_match: bool,
) -> Result<()> {
    let w = g * h;
    ensure!(rows > 0 && h > 0 && g > 0, "empty loop_entry_combine");
    ensure!(eps.is_finite() && eps > 0.0, "invalid eps {eps}");
    ensure!(
        base_in.dtype() == DType::F32 && base_in.numel() == rows * w,
        "base_in mismatch"
    );
    ensure!(
        delta_in.dtype() == DType::BF16 && delta_in.numel() == rows * w,
        "delta_in mismatch"
    );
    ensure!(
        ref_rms.dtype() == DType::F32 && ref_rms.numel() == rows * g,
        "ref_rms mismatch"
    );
    ensure!(gm_eff.dtype() == DType::F32 && gm_eff.numel() == w, "gm_eff mismatch");
    ensure!(out.dtype() == DType::BF16 && out.numel() == rows * w, "out mismatch");
    let pipeline = ctx.pipeline("loop_entry_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            base_in.binding(),
            delta_in.binding(),
            ref_rms.binding(),
            gm_eff.binding(),
            out.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &f32_bytes(eps),
            &u32_bytes(usize::from(delta_rms_match)),
        ],
        Grid::Threadgroups { groups: (rows * g, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// CrossPassMixer norm: per-stream RMSNorm of `m_prev` with FP32 gain `norm_w`.
#[allow(clippy::too_many_arguments)]
pub fn loop_mixer_norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    m_prev: &Tensor,
    norm_w: &Tensor,
    u_out: &Tensor,
    rows: usize,
    h: usize,
    g: usize,
    eps: f32,
) -> Result<()> {
    let w = g * h;
    ensure!(rows > 0 && h > 0 && g > 0, "empty loop_mixer_norm");
    ensure!(eps.is_finite() && eps > 0.0, "invalid eps {eps}");
    ensure!(
        m_prev.dtype() == DType::BF16 && m_prev.numel() == rows * w,
        "m_prev mismatch"
    );
    ensure!(norm_w.dtype() == DType::F32 && norm_w.numel() == w, "norm_w mismatch");
    ensure!(
        u_out.dtype() == DType::BF16 && u_out.numel() == rows * w,
        "u_out mismatch"
    );
    let pipeline = ctx.pipeline("loop_mixer_norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[m_prev.binding(), norm_w.binding(), u_out.binding()],
        &[&u32_bytes(h), &u32_bytes(g), &f32_bytes(eps)],
        Grid::Threadgroups { groups: (rows * g, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// CrossPassMixer combine (in-place on `x`): optional per-stream RMS match of
/// `delta` to `x`, then `x = bf16(x + dk_eff * x + g_eff * delta_eff)`.
#[allow(clippy::too_many_arguments)]
pub fn loop_mixer_combine(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    delta: &Tensor,
    dk_eff: &Tensor,
    g_eff: &Tensor,
    rows: usize,
    h: usize,
    g: usize,
    eps: f32,
    delta_rms_match: bool,
) -> Result<()> {
    let w = g * h;
    ensure!(rows > 0 && h > 0 && g > 0, "empty loop_mixer_combine");
    ensure!(eps.is_finite() && eps > 0.0, "invalid eps {eps}");
    ensure!(x.dtype() == DType::BF16 && x.numel() == rows * w, "x mismatch");
    ensure!(
        delta.dtype() == DType::BF16 && delta.numel() == rows * w,
        "delta mismatch"
    );
    ensure!(dk_eff.dtype() == DType::F32 && dk_eff.numel() == w, "dk_eff mismatch");
    ensure!(g_eff.dtype() == DType::F32 && g_eff.numel() == w, "g_eff mismatch");
    let pipeline = ctx.pipeline("loop_mixer_combine", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), delta.binding(), dk_eff.binding(), g_eff.binding()],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &f32_bytes(eps),
            &u32_bytes(usize::from(delta_rms_match)),
        ],
        Grid::Threadgroups { groups: (rows * g, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// 4-stream HC unit-residual syndrome:
/// `syn[r] = G - ||sum_g x[r, g] / (||x[r, g]||_2 + 1e-8)||_2^2 / G`.
pub fn loop_hc_syndrome(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    syn_out: &Tensor,
    rows: usize,
    h: usize,
    g: usize,
) -> Result<()> {
    ensure!(rows > 0 && h > 0 && (1..=8).contains(&g), "invalid loop_hc_syndrome dims");
    ensure!(x.dtype() == DType::BF16 && x.numel() == rows * g * h, "x mismatch");
    ensure!(
        syn_out.dtype() == DType::F32 && syn_out.numel() == rows,
        "syn_out mismatch"
    );
    let pipeline = ctx.pipeline("loop_hc_syndrome", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), syn_out.binding()],
        &[&u32_bytes(h), &u32_bytes(g)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (TG, 1, 1) },
    )
}

/// Per-row conditional copy for batched adaptive early exit:
/// - `mode == 0`: overwrite `dst[r]` with `src[r]` when `syn1[r] > tau1`
/// - `mode == 1`: overwrite `dst[r]` with `src[r]` when `!(syn1[r] > tau1 && syn2[r] > tau2)`
#[allow(clippy::too_many_arguments)]
pub fn loop_select_rows(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    dst: &Tensor,
    src: &Tensor,
    syn1: &Tensor,
    syn2: &Tensor,
    rows: usize,
    width: usize,
    tau1: f32,
    tau2: f32,
    mode: u32,
) -> Result<()> {
    ensure!(rows > 0 && width > 0, "empty loop_select_rows");
    ensure!(mode <= 1, "invalid loop_select_rows mode {mode}");
    ensure!(!tau1.is_nan() && !tau2.is_nan(), "NaN threshold in loop_select_rows");
    ensure!(dst.dtype() == DType::BF16 && dst.numel() == rows * width, "dst mismatch");
    ensure!(src.dtype() == DType::BF16 && src.numel() == rows * width, "src mismatch");
    ensure!(syn1.dtype() == DType::F32 && syn1.numel() == rows, "syn1 mismatch");
    ensure!(syn2.dtype() == DType::F32 && syn2.numel() == rows, "syn2 mismatch");
    let pipeline = ctx.pipeline("loop_select_rows", SOURCE, MslVersion::V3_1)?;
    // Vulkan minimum maxComputeWorkGroupCount[1] is 65535.
    const MAX_Y_ROWS: usize = 65535;
    let mut r0 = 0usize;
    while r0 < rows {
        let chunk = (rows - r0).min(MAX_Y_ROWS);
        let d_view = dst.view(r0 * width, &[chunk, width])?;
        let s_view = src.view(r0 * width, &[chunk, width])?;
        let s1_view = syn1.view(r0, &[chunk])?;
        let s2_view = syn2.view(r0, &[chunk])?;
        pass.dispatch_at(
            &pipeline,
            &[d_view.binding(), s_view.binding(), s1_view.binding(), s2_view.binding()],
            &[
                &u32_bytes(width),
                &f32_bytes(tau1),
                &f32_bytes(tau2),
                &u32_bytes(mode as usize),
            ],
            Grid::Threads {
                grid: (width, chunk, 1),
                threadgroup: (TG.min(width), 1, 1),
            },
        )?;
        r0 += chunk;
    }
    Ok(())
}
