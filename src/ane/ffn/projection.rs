//! Split a prefill projection across ANE launches and concurrent GPU work.
//! Models select the ANE prefix and GPU tile size. The callback runs inside
//! the existing synchronization window of each linear launch.

use std::ops::Range;

use anyhow::{Result, ensure};

#[cfg(test)]
use super::calibration::DEFAULT_TOKEN_SPLIT_ANE_SHARE;
use super::calibration::{SplitPolicy, token_split_ane_rows};
use super::{AneLinear, PendingRing, SEM_RING_SLOTS};
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Split attention output rows across ANE `[0..split)` and GPU `[split..m)`
/// according to `policy` and per-chip `default_share`. Uses whole launches for
/// long inputs and a 64-row boundary for a single launch.
pub(crate) fn attention_ane_rows_with_policy(
    dmabuf_sync: bool,
    policy: SplitPolicy,
    default_share: f64,
    chunk_m: usize,
    m: usize,
) -> usize {
    token_split_ane_rows(dmabuf_sync, policy, default_share, chunk_m, 64, 128, m)
}

/// Gemma and Inkling target 75% of attention output rows on ANE. Use whole
/// launches for long inputs and a 64-row boundary for a single launch.
#[cfg(test)]
pub(crate) fn attention_ane_rows(dmabuf_sync: bool, chunk_m: usize, m: usize) -> usize {
    attention_ane_rows_with_policy(
        dmabuf_sync,
        SplitPolicy::Auto,
        DEFAULT_TOKEN_SPLIT_ANE_SHARE,
        chunk_m,
        m,
    )
}

pub(crate) struct ProjectionPlan {
    ane: Range<usize>,
    total: usize,
    chunk_m: usize,
    gpu_tile: usize,
}

pub(crate) struct Subchunk {
    pub index: usize,
    pub count: usize,
    ane: Range<usize>,
    gpu: Range<usize>,
}

impl Subchunk {
    /// Some launches have no GPU rows after rounding earlier slices up.
    pub fn run_gpu<'a>(
        &self,
        pass: &ComputePass<'a>,
        gpu_row_slice: &mut impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<()> {
        if !self.gpu.is_empty() {
            gpu_row_slice(pass, self.gpu.start, self.gpu.len())?;
        }
        Ok(())
    }
}

impl ProjectionPlan {
    pub fn all(rows: Range<usize>, chunk_m: usize) -> Self {
        Self::split(rows.clone(), rows.end, chunk_m, 1)
    }

    /// Rows before `ane.start` were already handled by an earlier kick.
    /// Divide the GPU tail `ane.end..total` among the remaining launches.
    pub fn split(
        ane: Range<usize>,
        total: usize,
        chunk_m: usize,
        gpu_tile: usize,
    ) -> Self {
        Self { ane, total, chunk_m, gpu_tile }
    }

    fn chunks(self) -> impl Iterator<Item = Subchunk> {
        let Self { ane, total, chunk_m, gpu_tile } = self;
        let count = ane.len().div_ceil(chunk_m);
        let mut gpu_start = ane.end;
        (0..count).map(move |index| {
            let start = ane.start + index * chunk_m;
            let end = start + (ane.end - start).min(chunk_m);
            // Rebalance the *remaining* rows after each tile rounding. Only
            // the last nonempty slice may be shorter than a GPU tile.
            let remaining = total - gpu_start;
            let launches = count - index;
            let rows = if remaining == 0 || launches == 1 {
                remaining
            } else {
                let raw = remaining.div_ceil(launches);
                raw.div_ceil(gpu_tile).saturating_mul(gpu_tile).min(remaining)
            };
            let gpu = gpu_start..gpu_start + rows;
            gpu_start = gpu.end;
            Subchunk { index, count, ane: start..end, gpu }
        })
    }
}

/// Keep fixed output layouts on the stack. Qwen mixer inputs alone require
/// a variable number of independently positioned channel slices.
#[derive(Clone, Copy)]
pub(crate) enum ProjectionOutput<'t> {
    F32(&'t Tensor, usize),
    F32Pair((&'t Tensor, usize), (&'t Tensor, usize)),
    Bf16(&'t Tensor),
    Bf16Slices(&'t [(&'t Tensor, usize, usize)]),
}

/// Validates that an ANE token-split range fits within `0..=total_m`.
pub(crate) fn validate_token_split_range(
    ane_range: &Range<usize>,
    total_m: usize,
) -> Result<()> {
    ensure!(
        ane_range.start <= ane_range.end && ane_range.end <= total_m,
        "invalid ANE token split range {}..{} for total_m={total_m}",
        ane_range.start,
        ane_range.end
    );
    Ok(())
}

impl AneLinear {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_projection<'a>(
        &mut self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        output: ProjectionOutput<'_>,
        plan: ProjectionPlan,
        mut overlap: impl FnMut(&ComputePass<'a>, &Subchunk) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let in_c = self.in_channels();
        for sub in plan.chunks() {
            let row = sub.ane.start;
            let m = sub.ane.len();
            let concurrent = |p: &ComputePass<'a>| overlap(p, &sub);
            pass = match output {
                ProjectionOutput::F32(dst, width) => {
                    let src = input.view(row * in_c, &[m, in_c])?;
                    let out = dst.view(row * width, &[m, width])?;
                    self.run(
                        ctx,
                        pass,
                        ring,
                        &begin_pass,
                        &src,
                        m,
                        &[(&out, 0, width)],
                        concurrent,
                    )?
                }
                ProjectionOutput::F32Pair((a, aw), (b, bw)) => {
                    let src = input.view(row * in_c, &[m, in_c])?;
                    let first = a.view(row * aw, &[m, aw])?;
                    let second = b.view(row * bw, &[m, bw])?;
                    self.run(
                        ctx,
                        pass,
                        ring,
                        &begin_pass,
                        &src,
                        m,
                        &[(&first, 0, aw), (&second, aw, bw)],
                        concurrent,
                    )?
                }
                ProjectionOutput::Bf16(dst) => {
                    let width = self.out_channels();
                    let src = input.view(row * in_c, &[m * in_c])?;
                    let out = dst.view(row * width, &[m * width])?;
                    self.run_bf16(
                        ctx,
                        pass,
                        ring,
                        &begin_pass,
                        &src,
                        m,
                        &[(&out, 0, width)],
                        concurrent,
                    )?
                }
                ProjectionOutput::Bf16Slices(outputs) => {
                    let src = input.view(row * in_c, &[m * in_c])?;
                    let views: Vec<_> = outputs
                        .iter()
                        .map(|&(dst, offset, width)| {
                            Ok((dst.view(row * width, &[m * width])?, offset, width))
                        })
                        .collect::<Result<_>>()?;
                    let refs: Vec<_> = views
                        .iter()
                        .map(|(t, offset, width)| (t, *offset, *width))
                        .collect();
                    self.run_bf16(
                        ctx,
                        pass,
                        ring,
                        &begin_pass,
                        &src,
                        m,
                        &refs,
                        concurrent,
                    )?
                }
            };
            if need_retire && sub.index + 1 < sub.count {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, self)?;
            }
        }
        Ok(pass)
    }

    /// Runs rows `ane_start..total_m` split simultaneously across ANE
    /// (`ane_start..ane_end`) and GPU (`ane_end..total_m`), falling back
    /// cleanly to GPU-only when `ane_start >= ane_end`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_projection_token_split<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        output: ProjectionOutput<'_>,
        ane_range: Range<usize>,
        total_m: usize,
        chunk_m: usize,
        gpu_tile: usize,
        mut gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        validate_token_split_range(&ane_range, total_m)?;
        if ane_range.is_empty() {
            if ane_range.start < total_m {
                gpu_row_slice(&pass, ane_range.start, total_m - ane_range.start)?;
                pass.memory_barrier()?;
            }
            return Ok(pass);
        }
        self.run_projection(
            ctx,
            pass,
            ring,
            begin_pass,
            input,
            output,
            ProjectionPlan::split(ane_range, total_m, chunk_m, gpu_tile),
            |p, sub| sub.run_gpu(p, &mut gpu_row_slice),
        )
    }
}

/// Confirms all in-flight ANE completion fences and prior GPU passes *before*
/// submitting `pass` at a sub-chunk reuse boundary. Checking ANE completion
/// first keeps an ANE timeout from stalling inside Borealis's GPU queue
/// watcher and faulting the Vulkan context; once confirmed signaled,
/// `pass.commit_wait()` executes the unpack and retires `proj`'s external
/// semaphores cleanly before the next sub-chunk reuses them.
pub(crate) fn retire_subchunk<'a>(
    ctx: &'a MetalContext,
    pass: ComputePass<'a>,
    ring: &mut PendingRing<'a>,
    begin_pass: &impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
    proj: &AneLinear,
) -> Result<ComputePass<'a>> {
    if let Err(e) = ring.drain() {
        proj.quarantine();
        return Err(e);
    }
    pass.commit_wait()?;
    begin_pass(ctx)
}

#[cfg(test)]
#[path = "../../../tests/unit/ane_projection.rs"]
mod tests;
