//! Row slicing for GGUF projections. Each model chooses the kernel before
//! slicing so a verify tail keeps the same reduction as the full chunks.

use anyhow::{Result, ensure};

use super::glm53::{self, GemvLayout, QWeight};
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Shared GGUF projection policy. Keep small rows on the exact GEMV
/// reduction even for a short prompt or several independent sessions.
#[derive(Clone, Copy)]
pub(crate) struct ProjectionRows {
    pub len: usize,
    pub gemv_limit: usize,
}

impl ProjectionRows {
    /// Prepare an input once for all projection groups reading it. On
    /// devices without matrix units the prompt kernels consume F32 directly.
    pub fn prepare<'a>(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        input: &Tensor,
        width: usize,
        scratch: &'a Tensor,
    ) -> Result<Option<&'a Tensor>> {
        if self.len <= self.gemv_limit || !ctx.matrix_units() {
            return Ok(None);
        }
        glm53::to_bf16(ctx, pass, input, scratch, self.len * width)?;
        pass.memory_barrier()?;
        Ok(Some(scratch))
    }

    /// The graph can substitute a specialized GEMV before falling back
    /// here. Leave the output barrier to the consumer so independent
    /// projection groups can share one level.
    pub fn project(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        bf16: Option<&Tensor>,
    ) -> Result<()> {
        if self.len <= self.gemv_limit {
            return gemv_sets_chunked(ctx, pass, sets, x, self.len);
        }
        for &(w, y) in sets {
            match bf16 {
                Some(b) if glm53::gemm_bx_takes(w) && ctx.matrix_units() => {
                    glm53::gemm_bx(ctx, pass, w, b, y, self.len)?
                }
                _ => glm53::gemm(ctx, pass, w, x, y, self.len)?,
            }
        }
        Ok(())
    }
}

/// Contiguous, disjoint slices, including a final partial chunk if needed.
pub(crate) fn row_chunks(
    m: usize,
    limit: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..m).step_by(limit).map(move |off| (off, (m - off).min(limit)))
}

/// A single compatible set of projections using the ordinary f32-input GEMV.
pub(crate) fn gemv_sets_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    glm53::GemvMode::Standard.sets_chunked(ctx, pass, sets, x, m)
}

impl glm53::GemvMode {
    /// Keep the chosen reduction through the last short chunk.
    pub(crate) fn sets_chunked(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
    ) -> Result<()> {
        ensure!(!sets.is_empty(), "GEMV of 0 sets");
        let limit = glm53::gemv_max_rows(sets[0].0.ty);
        gemv_chunks(sets, x, m, limit, |group, xv, _, rows| {
            self.sets(ctx, pass, group, xv, rows)
        })
    }
}

/// Keep the original bindings on the common single-dispatch path. A chunk
/// advances each output by its own width, even when weights share an input.
/// The callback also receives the row offset for any auxiliary inputs.
pub(crate) fn gemv_chunks(
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    limit: usize,
    mut dispatch: impl FnMut(&[(&QWeight, &Tensor)], &Tensor, usize, usize) -> Result<()>,
) -> Result<()> {
    if m <= limit {
        return dispatch(sets, x, 0, m);
    }
    let cols = sets[0].0.cols;
    for (off, rows) in row_chunks(m, limit) {
        let xv = x.view(off * cols, &[rows * cols])?;
        with_outputs(sets, off, rows, 0, |group| dispatch(group, &xv, off, rows))?;
    }
    Ok(())
}

/// Bind a slice of each output for a dispatch. A zero stride means packed
/// rows. Explicit strides leave any padding after the last row untouched.
pub(super) fn with_outputs(
    sets: &[(&QWeight, &Tensor)],
    off: usize,
    rows: usize,
    stride: usize,
    dispatch: impl FnOnce(&[(&QWeight, &Tensor)]) -> Result<()>,
) -> Result<()> {
    let view = |w: &QWeight, y: &Tensor| {
        let step = if stride == 0 { w.rows } else { stride };
        y.view(off * step, &[(rows - 1) * step + w.rows])
    };
    if let &[(w, y)] = sets {
        return dispatch(&[(w, &view(w, y)?)]);
    }
    let mut ys = Vec::with_capacity(sets.len());
    for &(w, y) in sets {
        ys.push(view(w, y)?);
    }
    let group: Vec<_> = sets.iter().zip(&ys).map(|((w, _), y)| (*w, y)).collect();
    dispatch(&group)
}

/// Grouped input projections can read several vectors from each strided row.
pub(crate) fn gemv_with_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    let limit = glm53::gemv_max_rows(w.ty);
    if m <= limit {
        return glm53::gemv_with(ctx, pass, w, x, y, m, l);
    }
    let x_groups = w.rows.div_ceil(l.x_group);
    let y_stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
    for (off, rows) in row_chunks(m, limit) {
        let xv = x.view(
            off * l.x_row_stride,
            &[(rows - 1) * l.x_row_stride + x_groups * w.cols],
        )?;
        let yv = y.view(off * y_stride, &[(rows - 1) * y_stride + w.rows])?;
        glm53::gemv_with(ctx, pass, w, &xv, &yv, rows, l)?;
    }
    Ok(())
}
