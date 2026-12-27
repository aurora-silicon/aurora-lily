//! GPU-side control of the speculative step: the accepted count and the
//! values derived from it, written into a control block that later dispatches
//! of the same pass read as inline arguments ([`crate::kernels::Arg::Gpu`]).

use anyhow::{Result, ensure};

use crate::kernels::Arg;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

const SOURCE: &str = "";

/// Words between control slots (one 16-byte slot per value, so every slot is
/// a valid inline-argument address on its own).
pub const CTRL_STRIDE: usize = 4;

/// Slot holding the accepted count `a`.
pub const SLOT_ACCEPTED: usize = 0;
/// Slot holding `a + 1`, the rows the rollback keeps.
pub const SLOT_KEEP: usize = 1;

/// Slot holding the position of chain row `i` (`pos0 + a + 1 + i`).
pub fn slot_pos(i: usize) -> usize {
    2 + 3 * i
}

/// Slot holding the indexer block chain row `i` completes.
pub fn slot_block(i: usize) -> usize {
    3 + 3 * i
}

/// Slot holding 1 when chain row `i` completes an indexer block, else 0.
pub fn slot_count(i: usize) -> usize {
    4 + 3 * i
}

/// Words a control block describing `chain` rows needs.
pub fn ctrl_words(chain: usize) -> usize {
    (2 + 3 * chain) * CTRL_STRIDE
}

/// The one-word view of `slot` in a control block.
pub fn ctrl_word(ctrl: &Tensor, slot: usize) -> Result<Tensor> {
    ctrl.view(slot * CTRL_STRIDE, &[1])
}

/// Compares the trunk's draws (`draws`, U32 `[m]`) with the verified tokens
/// (`ids`, U32 `[m]`: the pending token then the drafts) and writes the
/// control block for a draft pass whose chain has `chain` rows at
/// `pos0 + a + 1 + i`, with indexer blocks of `ratio` positions.
#[allow(clippy::too_many_arguments)]
pub fn spec_accept(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    draws: &Tensor,
    ids: &Tensor,
    ctrl: &Tensor,
    pos0: usize,
    ratio: usize,
    chain: usize,
) -> Result<()> {
    let m = draws.numel();
    ensure!(
        m > 0 && ids.numel() == m,
        "draws and ids must both hold the verified rows"
    );
    ensure!(
        draws.dtype() == DType::U32
            && ids.dtype() == DType::U32
            && ctrl.dtype() == DType::U32,
        "spec_accept works on U32 tensors"
    );
    ensure!(
        ctrl.numel() >= ctrl_words(chain),
        "control block too small for {chain} chain rows"
    );
    ensure!(ratio > 0, "indexer block ratio must be nonzero");
    let pipeline = ctx.pipeline("spec_accept", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[draws.binding(), ids.binding(), ctrl.binding()],
        &[
            Param::U32(m as u32),
            Param::U32(pos0 as u32),
            Param::U32(ratio as u32),
            Param::U32(chain as u32),
            Param::U32(CTRL_STRIDE as u32),
        ],
        Grid::Threads { grid: (1, 1, 1), threadgroup: (1, 1, 1) },
    )
}

/// Copies row `row` of `src` (`[rows, ...]`, word-sized elements) into `dst`
/// (one row's worth of words). The row index may be GPU-supplied; a row at
/// or past `rows` copies nothing.
pub fn copy_row<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    row: impl Into<Arg<'t>>,
    dst: &Tensor,
) -> Result<()> {
    let row = row.into();
    let rows = *src
        .shape()
        .first()
        .ok_or_else(|| anyhow::anyhow!("copy_row from a 0-d tensor"))?;
    ensure!(
        rows > 0 && src.byte_len().is_multiple_of(4 * rows),
        "src must be [rows, ...] of word-sized elements"
    );
    let words = src.byte_len() / 4 / rows;
    ensure!(
        dst.byte_len() == words * 4 && words > 0,
        "dst must hold one row ({words} words)"
    );
    if let Some(r) = row.constant() {
        ensure!(r < rows, "row {r} out of {rows}");
    }
    #[cfg(target_os = "linux")]
    if words.is_multiple_of(4)
        && src.binding().1.is_multiple_of(16)
        && dst.binding().1.is_multiple_of(16)
    {
        let vec4s = words / 4;
        let threads = vec4s.div_ceil(4);
        let pipeline = ctx.pipeline("copy_row_u32x4", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_with(
            &pipeline,
            &[src.binding(), dst.binding()],
            &[Param::U32(vec4s as u32), Param::U32(rows as u32), row.param()],
            Grid::Threads {
                grid: (threads, 1, 1),
                threadgroup: (256.min(threads), 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("copy_row_u32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[src.binding(), dst.binding()],
        &[Param::U32(words as u32), Param::U32(rows as u32), row.param()],
        Grid::Threads { grid: (words, 1, 1), threadgroup: (256.min(words), 1, 1) },
    )
}

/// Batched [`copy_row`] over `count` independent 16-byte-aligned `(src, dst)`
/// pairs whose GPU addresses are stored in `ptrs` as `2 * count` little-endian
/// `u64` entries (`U32[4 * count]`).
#[cfg(target_os = "linux")]
pub fn copy_row_batched<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    count: usize,
    words: usize,
    rows: usize,
    row: impl Into<Arg<'t>>,
) -> Result<()> {
    let row = row.into();
    ensure!(
        count > 0
            && rows > 0
            && words > 0
            && words.is_multiple_of(4)
            && ptrs.dtype() == DType::U32
            && ptrs.numel() >= 4 * count,
        "copy_row_batched invalid shape count={count} words={words} rows={rows}"
    );
    let vec4s = words / 4;
    let threads = vec4s.div_ceil(4);
    let pipeline = ctx.pipeline("copy_row_batched_u32x4", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[ptrs.binding()],
        &[
            Param::U32(vec4s as u32),
            Param::U32(rows as u32),
            row.param(),
            Param::U32(count as u32),
        ],
        Grid::Threads {
            grid: (threads, count, 1),
            threadgroup: (256.min(threads), 1, 1),
        },
    )
}

/// Writes an indirect compute dispatch command `(groups_x, 1, 1)` when every
/// previous gated proposal `1..step_i` met its confidence floor `(min_p1,
/// min_p_rest)`, or `(0, 1, 1)` once any earlier proposal fell below it.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn spec_draft_gate_indirect(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    draft_probs: &Tensor,
    step_i: usize,
    groups_x: usize,
    min_p1: f32,
    min_p_rest: f32,
    indirect_out: &Tensor,
) -> Result<()> {
    ensure!(
        draft_probs.dtype() == DType::F32 && draft_probs.numel() >= step_i,
        "draft_probs must be F32 with at least {step_i} entries"
    );
    ensure!(
        indirect_out.dtype() == DType::U32 && indirect_out.numel() >= 3,
        "indirect_out must hold 3 U32 words"
    );
    let pipeline =
        ctx.pipeline("spec_draft_gate_indirect", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[draft_probs.binding(), indirect_out.binding()],
        &[
            Param::U32(step_i as u32),
            Param::U32(groups_x as u32),
            Param::F32(min_p1),
            Param::F32(min_p_rest),
        ],
        Grid::Threads { grid: (1, 1, 1), threadgroup: (1, 1, 1) },
    )
}

/// Fills `count` indirect compute dispatch slots (`3 * count` U32s) in
/// `indirect_out` from `specs_in` when every previous gated proposal
/// `1..step_i` met `(min_p1, min_p_rest)`, or `(0, 1, 1)` once any earlier
/// proposal fell below its floor.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn spec_draft_gate_many(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    draft_probs: &Tensor,
    specs_in: &Tensor,
    indirect_out: &Tensor,
    step_i: usize,
    count: usize,
    min_p1: f32,
    min_p_rest: f32,
) -> Result<()> {
    ensure!(
        count > 0 && count <= 128,
        "spec_draft_gate_many count {count} out of range 1..=128"
    );
    ensure!(
        draft_probs.dtype() == DType::F32 && draft_probs.numel() >= step_i,
        "draft_probs must be F32 with at least {step_i} entries"
    );
    ensure!(
        specs_in.dtype() == DType::U32 && specs_in.numel() >= 3 * count,
        "specs_in must hold {} U32 words",
        3 * count
    );
    ensure!(
        indirect_out.dtype() == DType::U32 && indirect_out.numel() >= 3 * count,
        "indirect_out must hold {} U32 words",
        3 * count
    );
    let pipeline = ctx.pipeline("spec_draft_gate_many", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[draft_probs.binding(), specs_in.binding(), indirect_out.binding()],
        &[
            Param::U32(step_i as u32),
            Param::U32(count as u32),
            Param::F32(min_p1),
            Param::F32(min_p_rest),
        ],
        Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (128, 1, 1) },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/spec.rs"]
mod tests;
