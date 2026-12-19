//! A graph sees packed activation rows. A stateful operation sees runs of
//! consecutive tokens owned by a single session. Keep this mapping on the
//! host so projections and fused kernels need no extra GPU metadata.

use super::{
    BatchRow, CountsSlot, DecodeStateApi, LanguageModel, RowsInFlight, RowsStepTiming,
    Scheduling, VerifyBlock, batch, scheduling::DEFAULT_MAX_BATCH,
};
use crate::kernels::sample::{SamplerScratch, sample_f32};
use crate::metal::{ComputePass, MetalContext, host_secs};
use crate::tensor::Tensor;
use anyhow::{Result, ensure};
use std::borrow::Cow;

pub(crate) enum Layout<'a, S> {
    /// Prompt, ordinary decode or verifier. Only one cache advances.
    Sequence { state: &'a S, len: usize },
    /// One token per session. Scratch order can change at every step.
    Sessions(&'a [BatchRow<'a, S>]),
    /// One pending token and zero or more predictions per session.
    Blocks(&'a [VerifyBlock<'a, S>]),
}

/// A contiguous range of the packed tensors and the state it advances.
pub(crate) struct Run<'a, S> {
    pub state: &'a S,
    pub offset: usize,
    pub len: usize,
}

impl<S> Run<'_, S> {
    /// Kernels get the active length separately. Keep the original binding
    /// at offset zero, including the entire single-session hot path.
    pub fn packed<'a>(&self, t: &'a Tensor, width: usize) -> Result<Cow<'a, Tensor>> {
        if self.offset == 0 {
            Ok(Cow::Borrowed(t))
        } else {
            Ok(Cow::Owned(t.view(self.offset * width, &[self.len * width])?))
        }
    }
}

impl<'a, S> Layout<'a, S> {
    pub fn len(&self) -> usize {
        match self {
            Self::Sequence { len, .. } => *len,
            Self::Sessions(rows) => rows.len(),
            Self::Blocks(blocks) => blocks.iter().map(|b| 1 + b.drafts.len()).sum(),
        }
    }

    pub fn state_at(&self, row: usize) -> &'a S {
        self.state_and_offset_at(row).0
    }

    /// Convert a packed row to a position relative to its own live prefix.
    pub fn state_and_offset_at(&self, row: usize) -> (&'a S, usize) {
        match self {
            Self::Sequence { state, .. } => (state, row),
            Self::Sessions(rows) => (&*rows[row].state, 0),
            Self::Blocks(blocks) => {
                let mut local = row;
                for b in *blocks {
                    if local <= b.drafts.len() {
                        return (&*b.row.state, local);
                    }
                    local -= 1 + b.drafts.len();
                }
                unreachable!("packed row outside verification blocks")
            }
        }
    }

    /// Split long prompts at the cache's write limit. The offset in the
    /// packed activations and the position within the session differ for
    /// independent requests, where every token starts a fresh run.
    pub fn chunks(
        &self,
        limit: usize,
    ) -> impl Iterator<Item = (Run<'a, S>, usize)> + '_ {
        self.runs().flat_map(move |run| {
            (0..run.len).step_by(limit).map(move |within| {
                (
                    Run {
                        state: run.state,
                        offset: run.offset + within,
                        len: (run.len - within).min(limit),
                    },
                    within,
                )
            })
        })
    }

    /// Dispatch one whole causal run or disjoint session runs at each
    /// dependency level. The caller chooses barriers between levels.
    pub fn runs(&self) -> impl Iterator<Item = Run<'a, S>> + Clone + '_ {
        let count = match self {
            Self::Sequence { .. } => 1,
            Self::Sessions(rows) => rows.len(),
            Self::Blocks(blocks) => blocks.len(),
        };
        let mut offset = 0;
        (0..count).map(move |i| {
            let (state, len) = match self {
                Self::Sequence { state, len } => (*state, *len),
                Self::Sessions(rows) => (&*rows[i].state, 1),
                Self::Blocks(b) => (&*b[i].row.state, 1 + b[i].drafts.len()),
            };
            let run = Run { state, offset, len };
            offset += len;
            run
        })
    }
}

/// Reuse the graph's existing token, verification-logit and draw buffers.
/// Samplers are indexed by persistent slot, never by scratch offset.
pub(crate) struct Buffers<'a> {
    pub tokens: &'a Tensor,
    pub logits: &'a Tensor,
    pub draws: &'a Tensor,
}

pub(crate) trait BatchScratch {
    fn buffers(&self) -> Buffers<'_>;
    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch>;
}

/// A batch whose only per-step input is a row of device token IDs. A
/// successor can start immediately after the preceding pass. Its host
/// bookkeeping must never change a buffer the graph reads.
pub(crate) trait DeviceGraph: LanguageModel<Scratch: BatchScratch> {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &Self::Scratch,
        layout: Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>>;

    /// The first step records its inputs before submission. A successor
    /// records them on release, after its position has already advanced.
    fn note_input(_state: &mut Self::State, _pos: usize, _token: u32) {}
}

/// Keep the scheduling hooks together so a graph cannot opt into a queued
/// step without alternating the readback buffer and recording its inputs.
macro_rules! device_batch {
    () => {
        fn supports_rows_parking(&self) -> bool {
            self.max_batch_rows() > 0
        }

        fn commit_rows<'a>(
            &self,
            ctx: &'a MetalContext,
            scratch: &mut Self::Scratch,
            rows: &mut [BatchRow<'_, Self::State>],
            timed: bool,
        ) -> Result<RowsInFlight<'a>> {
            rows::commit(self, ctx, scratch, rows, timed)
        }

        fn park_rows<'a>(
            &self,
            ctx: &'a MetalContext,
            scratch: &Self::Scratch,
            rows: &mut [BatchRow<'_, Self::State>],
            after: &RowsInFlight<'a>,
            timed: bool,
        ) -> Result<RowsInFlight<'a>> {
            rows::park(self, ctx, scratch, rows, after, timed)
        }

        fn release_rows(
            &self,
            _scratch: &Self::Scratch,
            step: &mut RowsInFlight<'_>,
            rows: &mut [BatchRow<'_, Self::State>],
        ) -> Result<()> {
            rows::release::<Self>(step, rows)
        }

        fn finish_rows(
            &self,
            scratch: &Self::Scratch,
            step: RowsInFlight<'_>,
        ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
            rows::finish(scratch, step)
        }
    };
}
pub(crate) use device_batch;

impl<'a> Buffers<'a> {
    /// Step zero consumes the host-staged IDs and produces draws. Each
    /// successor reverses those roles. While the GPU consumes one set of
    /// draws the host can read it too. Only the other buffer is written.
    fn output(&self, out: usize) -> &'a Tensor {
        if out == 0 { self.draws } else { self.tokens }
    }
}

/// The server budgets slots at startup. Direct engine callers may park a
/// first draw or submit a batch without running the server's memory plan.
pub(crate) fn ensure_slot<M: Scheduling>(
    model: &M,
    ctx: &MetalContext,
    sc: &mut M::Scratch,
    to: CountsSlot,
) -> Result<()>
where
    M::Scratch: BatchScratch,
{
    if let CountsSlot::Batch(i) = to
        && sc.sampler_at(i).is_none()
        && i < model.max_batch_rows()
    {
        model.resize_session_slots(ctx, sc, i + 1)?;
    }
    Ok(())
}

/// Bind the same graph and sampler for the first step and its successors.
/// Both GPU backends order pass writes before the next pass's reads.
fn encode<'c, M: DeviceGraph>(
    model: &M,
    ctx: &'c MetalContext,
    sc: &M::Scratch,
    rows: &[BatchRow<'_, M::State>],
    out: usize,
) -> Result<ComputePass<'c>> {
    let io = sc.buffers();
    let pass =
        model.encode_batch(ctx, sc, Layout::Sessions(rows), io.output(1 - out))?;
    sample(ctx, &pass, rows, io.logits, io.output(out), |slot| sc.sampler_at(slot))?;
    Ok(pass)
}

pub(crate) fn commit<'c, M: DeviceGraph>(
    model: &M,
    ctx: &'c MetalContext,
    sc: &mut M::Scratch,
    rows: &mut [BatchRow<'_, M::State>],
    timed: bool,
) -> Result<RowsInFlight<'c>> {
    submit(
        model,
        rows,
        timed,
        |_, _| Ok(()),
        |rows, ids, last_slot| {
            ensure_slot(model, ctx, sc, CountsSlot::Batch(last_slot))?;
            for row in rows.iter_mut() {
                let pos = row.state.pos();
                M::note_input(row.state, pos, row.token);
            }
            sc.buffers()
                .tokens
                .view(0, &[rows.len()])?
                .write_bytes(bytemuck::cast_slice(ids))?;
            Ok(&*sc)
        },
        |sc, rows| encode(model, ctx, sc, rows, 0),
    )
}

pub(crate) fn park<'c, M: DeviceGraph>(
    model: &M,
    ctx: &'c MetalContext,
    sc: &M::Scratch,
    rows: &mut [BatchRow<'_, M::State>],
    after: &RowsInFlight<'c>,
    timed: bool,
) -> Result<RowsInFlight<'c>> {
    batch::park(
        rows,
        after,
        None,
        timed,
        |rows, _, out| {
            batch::validate(rows, model.max_batch_rows(), |_, _| Ok(()))?;
            Ok(out)
        },
        |out, rows, _| encode(model, ctx, sc, rows, out),
    )
}

pub(crate) fn release<M: DeviceGraph>(
    step: &mut RowsInFlight<'_>,
    rows: &mut [BatchRow<'_, M::State>],
) -> Result<()> {
    step.release(None, rows, |rows| {
        for row in rows {
            let pos = row.state.pos() - 1;
            M::note_input(row.state, pos, row.token);
        }
        Ok(())
    })
}

/// A graph with host inputs or work after sampling can use the same
/// lifecycle as a logits-only graph. Stage only after every row passed
/// validation. Prepared scratch views need only live through encoding.
pub(crate) fn submit<'c, M: LanguageModel, P>(
    model: &M,
    rows: &mut [BatchRow<'_, M::State>],
    timed: bool,
    check: impl Fn(usize, &M::State) -> Result<()>,
    stage: impl FnOnce(&mut [BatchRow<'_, M::State>], &[u32], usize) -> Result<P>,
    encode: impl FnOnce(P, &[BatchRow<'_, M::State>]) -> Result<ComputePass<'c>>,
) -> Result<RowsInFlight<'c>> {
    let mark = || if timed { host_secs() } else { 0.0 };
    let began = mark();
    let vocab = model.vocab_size();
    let mut ids = [0u32; DEFAULT_MAX_BATCH];
    let mut last_slot = 0;
    batch::validate(rows, model.max_batch_rows().min(ids.len()), |r, state| {
        let row = &rows[r];
        ensure!(
            (row.token as usize) < vocab,
            "row {r}: token {} outside vocabulary {vocab}",
            row.token
        );
        ids[r] = row.token;
        last_slot = last_slot.max(row.slot);
        check(r, state)
    })?;
    let prepared = stage(rows, &ids[..rows.len()], last_slot)?;
    let staged = mark();
    let pass = encode(prepared, rows)?;
    let encoded = mark();
    let pending = pass.commit()?;
    let committed = mark();
    Ok(RowsInFlight::submitted(
        pending,
        rows,
        0,
        None,
        timed.then_some(batch::Submission { began, staged, encoded, committed }),
    ))
}

/// Exact argmax touches no per-request state. Only share a slot's temporary
/// storage when the entire packed tensor has the same stride and draw rule.
#[cfg(target_os = "linux")]
fn greedy_scratch<'a, 'p>(
    requests: impl Iterator<Item = (usize, &'p crate::kernels::sample::SamplingParams)>,
    sampler_at: impl Fn(usize) -> Option<&'a SamplerScratch>,
) -> Option<&'a SamplerScratch> {
    let mut first: Option<&SamplerScratch> = None;
    for (slot, params) in requests {
        if crate::kernels::sample::samples(params) {
            return None;
        }
        let sampler = sampler_at(slot)?;
        if first.get_or_insert(sampler).vocab() != sampler.vocab() {
            return None;
        }
    }
    first
}

/// Use each request's persistent sampler even if its packed row changed.
/// The graph chooses the draw buffer and owns any following barrier.
pub(crate) fn sample<'a, S>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    rows: &[BatchRow<'_, S>],
    logits: &Tensor,
    draws: &Tensor,
    sampler_at: impl Fn(usize) -> Option<&'a SamplerScratch>,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    if let Some(sampler) =
        greedy_scratch(rows.iter().map(|row| (row.slot, row.draw.params)), &sampler_at)
        && sampler.try_argmax_rows(ctx, pass, logits, draws, rows.len())?
    {
        return Ok(());
    }
    for (r, row) in rows.iter().enumerate() {
        let sampler = sampler_at(row.slot)
            .ok_or_else(|| anyhow::anyhow!("missing batch sampler {}", row.slot))?;
        let vocab = sampler.vocab();
        sample_f32(
            ctx,
            pass,
            &logits.view(r * vocab, &[vocab])?,
            sampler,
            row.draw.params,
            row.draw.step,
            &draws.view(r, &[1])?,
        )?;
    }
    Ok(())
}

/// Each run samples its own target distribution. A draft only predicts
/// which row we will need next, so a miss needs no residual resampling.
/// Overlap sampling across slots, but keep a dependency between successive
/// draws of the same request (penalties and sampler scratch).
pub(crate) fn verify<M: DeviceGraph>(
    model: &M,
    ctx: &MetalContext,
    sc: &mut M::Scratch,
    blocks: &mut [VerifyBlock<'_, M::State>],
) -> Result<Vec<u32>> {
    let slots = model.max_batch_rows().min(DEFAULT_MAX_BATCH);
    let n = Layout::Blocks(blocks).len();
    ensure!(
        (2..=slots).contains(&blocks.len()) && n <= model.max_verify_batch_rows(sc),
        "cannot verify {} requests in {n} rows",
        blocks.len()
    );
    let mut last_slot = 0;
    let mut depth = 0;
    let mut ids = Vec::with_capacity(n);
    for (i, b) in blocks.iter().enumerate() {
        let row = &b.row;
        ensure!(
            row.slot < slots && blocks[..i].iter().all(|a| a.row.slot != row.slot),
            "invalid or duplicate verification slot {}",
            row.slot
        );
        let state = &*row.state;
        ensure!(
            state.pos() > 0
                && state.capacity().saturating_sub(state.pos()) > b.drafts.len()
                && b.drafts.len() <= model.max_verify_block_drafts(),
            "verification block {i} exceeds available rows"
        );
        last_slot = last_slot.max(row.slot);
        depth = depth.max(b.drafts.len());
        ids.push(row.token);
        ids.extend_from_slice(b.drafts);
    }
    ensure!(
        ids.iter().all(|&id| (id as usize) < model.vocab_size()),
        "invalid verification token"
    );
    ensure_slot(model, ctx, sc, CountsSlot::Batch(last_slot))?;
    let io = sc.buffers();
    io.tokens.view(0, &[n])?.write_bytes(bytemuck::cast_slice(&ids))?;
    let pass = model.encode_batch(ctx, sc, Layout::Blocks(blocks), io.tokens)?;
    #[cfg(target_os = "linux")]
    if let Some(sampler) =
        greedy_scratch(blocks.iter().map(|b| (b.row.slot, b.row.draw.params)), |slot| {
            sc.sampler_at(slot)
        })
        && sampler.try_argmax_rows(ctx, &pass, io.logits, io.draws, n)?
    {
        pass.commit_wait()?;
        return io.draws.view(0, &[n])?.to_u32();
    }
    for local in 0..=depth {
        let mut offset = 0;
        for b in blocks.iter() {
            let row = &b.row;
            if local <= b.drafts.len() {
                let sampler = sc.sampler_at(row.slot).ok_or_else(|| {
                    anyhow::anyhow!("missing batch sampler {}", row.slot)
                })?;
                let vocab = sampler.vocab();
                let i = offset + local;
                sample_f32(
                    ctx,
                    &pass,
                    &io.logits.view(i * vocab, &[vocab])?,
                    sampler,
                    row.draw.params,
                    row.draw.step + local,
                    &io.draws.view(i, &[1])?,
                )?;
            }
            offset += 1 + b.drafts.len();
        }
        if local < depth {
            pass.memory_barrier()?;
        }
    }
    pass.commit_wait()?;
    io.draws.view(0, &[n])?.to_u32()
}

/// A rejected suffix may have updated counts. Undo only that suffix and
/// advance the live position without invalidating a synchronized draft head.
pub(crate) fn finish_block<S: DecodeStateApi>(
    sc: &impl BatchScratch,
    block: &mut VerifyBlock<'_, S>,
    draws: &[u32],
    kept: usize,
) -> Result<()> {
    ensure!(
        draws.len() == 1 + block.drafts.len() && (1..=draws.len()).contains(&kept),
        "invalid packed verification prefix"
    );
    let row = &mut block.row;
    if row.draw.params.uses_penalties() && kept < draws.len() {
        sc.sampler_at(row.slot)
            .ok_or_else(|| anyhow::anyhow!("missing batch sampler {}", row.slot))?
            .uncount_rejected(draws, kept);
    }
    for _ in 0..kept {
        row.state.advance_batch();
    }
    Ok(())
}

pub(crate) fn finish(
    sc: &impl BatchScratch,
    step: RowsInFlight<'_>,
) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
    step.finish(|out, m| sc.buffers().output(out).view(0, &[m])?.to_u32())
}

#[cfg(test)]
#[path = "../../tests/unit/engine/rows.rs"]
pub(crate) mod tests;
