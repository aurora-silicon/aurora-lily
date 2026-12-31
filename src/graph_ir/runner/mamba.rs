//! Mamba-2 mixer execution (Nemotron-H) for packed session layouts.
//!
//! The input projection, the gated norm and the output projection run once
//! over every packed row; the conv and the scan, which read and advance each
//! session's recurrent state, run once per session run. The state and the
//! conv window live in the session's GDN slot (`LoadedOp::Mamba2Block`).

use super::projection::dispatch_linear_pass;
use super::*;
use crate::kernels::mamba2;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_mamba2_block_layout<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    mb: &LoadedMamba,
    runs: &[SessionRun<'_>],
    kv_count: usize,
    gdn_index: usize,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    scratch: &MambaScratch,
    snap_row: Option<usize>,
) -> Result<()> {
    let dims = mb.dims;
    let inner = dims.inner();
    let conv_dim = dims.conv_dim();
    let pd = mb.proj_dim();
    let proj = scratch.proj.view(0, &[m, pd])?;
    let xbc = scratch.xbc.view(0, &[m, conv_dim])?;
    let y = scratch.y.view(0, &[m, inner])?;
    let yn = scratch.yn.view(0, &[m, inner])?;

    dispatch_linear_pass(
        ctx,
        pass,
        &mb.in_proj,
        inp,
        &proj,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;

    let p = open_pass(ctx, pass)?;
    let mut off = 0usize;
    for run in runs {
        let st = gdn_slot(run.state, kv_count, gdn_index)?;
        ensure!(
            st.conv_len + 1 == mb.conv_kernel
                && st.conv.numel() >= conv_dim * st.conv_len
                && st.state.numel() >= inner * dims.state,
            "layer state does not hold this Mamba-2 geometry"
        );
        // With a single draft there are only two possible end states:
        // after the mandatory row, or after both rows. Keep projections and
        // gated norm batched, splitting only the two stateful kernels.
        let snapshot = snap_row.is_some() && run.len > 1;
        ensure!(
            !snapshot || (snap_row == Some(0) && run.len == 2),
            "Mamba-2 verification supports just one draft"
        );
        let len = if snapshot { 1 } else { run.len };
        for part in 0..if snapshot { 2 } else { 1 } {
            let proj_r = proj.view(off * pd, &[len, pd])?;
            let xbc_r = xbc.view(off * conv_dim, &[len, conv_dim])?;
            let y_r = y.view(off * inner, &[len, inner])?;
            mamba2::conv(
                ctx,
                p,
                &proj_r,
                pd,
                inner,
                &mb.conv_w,
                &mb.conv_b,
                st.conv,
                &xbc_r,
                len,
                conv_dim,
                mb.conv_kernel,
            )?;
            p.memory_barrier()?;
            mamba2::scan(
                ctx,
                p,
                dims,
                &xbc_r,
                &proj_r,
                pd,
                inner + conv_dim,
                &mb.a,
                &mb.d,
                &mb.dt_bias,
                st.state,
                &y_r,
                len,
            )?;
            off += len;

            if snapshot && part == 0 {
                save_mamba_snapshot(ctx, p, &st)?;
            }
        }
    }
    p.memory_barrier()?;
    mamba2::gated_norm(
        ctx,
        p,
        &y,
        &proj,
        pd,
        &mb.norm_w,
        &yn,
        m,
        inner,
        inner / dims.groups,
        mb.eps,
    )?;
    p.memory_barrier()?;
    dispatch_linear_pass(
        ctx,
        pass,
        &mb.out_proj,
        &yn,
        out,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )
}

/// The recurrent matrix and the convolution history must be committed as a
/// pair. The two barriers order both copies between the in-place updates.
fn save_mamba_snapshot(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    st: &GdnSlotRef<'_>,
) -> Result<()> {
    let alt = st.alt.context("missing Mamba-2 rollback buffers")?;
    pass.memory_barrier()?;
    elementwise::copy_words(ctx, pass, st.conv, &alt.conv)?;
    elementwise::copy_words(ctx, pass, st.state, &alt.state)?;
    pass.memory_barrier()
}
