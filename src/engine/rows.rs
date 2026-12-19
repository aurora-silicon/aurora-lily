//! A graph sees packed activation rows. A stateful operation sees runs of
//! consecutive tokens owned by a single session. Keep this mapping on the
//! host so projections and fused kernels need no extra GPU metadata.

use super::{
    BatchRow, CountsSlot, LanguageModel, RowsInFlight, RowsStepTiming, Scheduling,
    batch, scheduling::DEFAULT_MAX_BATCH,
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
        }
    }

    pub fn state_at(&self, row: usize) -> &'a S {
        match self {
            Self::Sequence { state, .. } => state,
            Self::Sessions(rows) => &*rows[row].state,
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
    pub fn runs(&self) -> impl Iterator<Item = Run<'a, S>> + '_ {
        let (n, len) = match self {
            Self::Sequence { len, .. } => (1, *len),
            Self::Sessions(rows) => (rows.len(), 1),
        };
        (0..n).map(move |offset| Run { state: self.state_at(offset), offset, len })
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

/// Submit one unparked decode pass. Check the entire batch before staging
/// any session input. The graph owns pass creation and all its internal
/// dependencies, and leaves the packed logits ready for sampling.
pub(crate) fn commit<'c, M: LanguageModel>(
    model: &M,
    ctx: &'c MetalContext,
    sc: &mut M::Scratch,
    rows: &mut [BatchRow<'_, M::State>],
    timed: bool,
    encode: impl FnOnce(&M::Scratch, Layout<'_, M::State>) -> Result<ComputePass<'c>>,
) -> Result<RowsInFlight<'c>>
where
    M::Scratch: BatchScratch,
{
    submit(
        model,
        rows,
        timed,
        |_, _| Ok(()),
        |rows, ids, last_slot| {
            ensure_slot(model, ctx, sc, CountsSlot::Batch(last_slot))?;
            let io = sc.buffers();
            let m = rows.len();
            for row in rows.iter_mut() {
                model.prepare_step_inputs(row.state, sc, row.token)?;
            }
            // Some models stage a single token during preparation. Install the
            // packed IDs last so that preparation cannot overwrite row zero.
            io.tokens.view(0, &[m])?.write_bytes(bytemuck::cast_slice(ids))?;
            Ok((&*sc, io))
        },
        |(sc, io), rows| {
            let pass = encode(sc, Layout::Sessions(rows))?;
            sample(ctx, &pass, rows, io.logits, io.draws, |slot| sc.sampler_at(slot))?;
            Ok(pass)
        },
    )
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

pub(crate) fn finish(
    sc: &impl BatchScratch,
    step: RowsInFlight<'_>,
) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
    step.finish(|_, m| sc.buffers().draws.view(0, &[m])?.to_u32())
}

#[cfg(test)]
#[path = "../../tests/unit/engine/rows.rs"]
pub(crate) mod tests;
