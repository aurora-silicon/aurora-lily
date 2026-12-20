//! Share target weight reads across predicted tokens from several requests.
//! The fast path spends no GPU time making proposals. It takes leftovers
//! from speculative turns and looks for exact suffixes while a step runs.

use super::*;
use crate::engine::VerifyBlock;
use crate::spec_control::{ContextCopy, context_copy_env, verified_prefix};

#[derive(Clone, Copy)]
pub(in crate::serve) struct Policy {
    pub(super) enabled: bool,
    pub(super) neural: bool,
    copy: bool,
    trace: bool,
}

impl Policy {
    pub(in crate::serve) fn new(drafts: Option<usize>) -> Self {
        let mode = std::env::var("LILY_BATCH_VERIFY").unwrap_or_default();
        Self::select(drafts, &mode, batch_spec_enabled(), context_copy_env())
    }

    pub(super) fn select(
        drafts: Option<usize>,
        mode: &str,
        batch: bool,
        copy: bool,
    ) -> Self {
        // Some models need an explicit zero to avoid loading the neural
        // assistant. Allow opting back into just the suffix predictor.
        let enabled =
            batch && mode != "0" && (drafts != Some(0) || (mode == "copy" && copy));
        Self {
            enabled,
            neural: enabled && mode == "neural",
            copy: enabled && copy,
            trace: std::env::var_os("LILY_TRACE_SPEC").is_some(),
        }
    }
}

/// Compare useful draws per second within a stretch of the same requests.
/// The first parked chain supplies a reference without a synthetic probe.
/// Shrink deep blocks first, then let the GPU park uninterrupted for a
/// while if even one prediction per request costs more than it saves.
#[derive(Default)]
pub(super) struct Pace {
    plain_cost: f64,
    plain_steps: usize,
    plain_secs: f64,
    passes: usize,
    equivalent: f64,
    elapsed: f64,
    deep: bool,
    shallow: bool,
    pub(super) cooldown: usize,
    retry: usize,
}

impl Pace {
    pub(super) fn plain(&mut self, steps: usize, width: usize, seconds: f64) {
        self.cooldown = self.cooldown.saturating_sub(steps);
        self.plain_steps += steps;
        self.plain_secs += seconds;
        if self.plain_steps >= 4 {
            self.plain_cost = self.plain_secs / (self.plain_steps * width) as f64;
            self.plain_steps = 0;
            self.plain_secs = 0.;
        }
    }

    pub(super) fn needs_reference(&self) -> bool {
        self.plain_cost == 0.
    }

    fn reset_sample(&mut self) {
        self.passes = 0;
        self.equivalent = 0.;
        self.elapsed = 0.;
        self.deep = false;
    }

    pub(super) fn depth(&self, limit: usize) -> usize {
        if self.shallow { limit.min(1) } else { limit }
    }

    pub(super) fn packed(&mut self, tokens: usize, deep: bool, seconds: f64) {
        if self.plain_cost == 0. {
            return;
        }
        // Each pass keeps its own contemporary reference even if parked
        // chains between occasional hits refresh the baseline.
        self.equivalent += self.plain_cost * tokens as f64;
        self.passes += 1;
        self.elapsed += seconds;
        self.deep |= deep;
        if self.passes < 4 {
            return;
        }
        // Compare whole windows. A large block that rejected every
        // prediction only delivered one draw per session.
        if self.elapsed * 1.03 < self.equivalent {
            self.retry = 0;
        } else if self.deep {
            self.shallow = true;
        } else {
            self.retry = (2 * self.retry).clamp(16, 64);
            self.cooldown = self.retry;
            self.shallow = false;
        }
        self.reset_sample();
    }
}

/// Build an index only for requests which actually overlap. Ingest any
/// single-session tokens on the next shared step. The prompt is immutable.
pub(super) struct History {
    copy: ContextCopy,
    seen: usize,
}

impl History {
    pub(super) fn plain_step(&mut self) {
        self.copy.note_outcome(false, 0);
    }

    pub(super) fn new(prompt: &[u32]) -> Self {
        let mut copy = ContextCopy::suffix_only();
        copy.ingest(prompt);
        Self { copy, seen: 0 }
    }

    pub(super) fn predict(&mut self, tokens: &[u32], limit: usize) -> Vec<u32> {
        self.copy.ingest(&tokens[self.seen..]);
        self.seen = tokens.len();
        // The suffix search normally wants at least two future tokens.
        // A recurrent graph with one rollback checkpoint can use the first.
        self.copy.propose_suffix(limit.max(2)).map_or_else(Vec::new, |(mut ids, _)| {
            ids.truncate(limit);
            ids
        })
    }
}

/// Every request has a mandatory pending input. Cap predictions by both
/// scratch and the earliest possible interruption of this causal run.
pub(super) fn allowance(spare: usize, sessions_left: usize, remaining: usize) -> usize {
    spare.div_ceil(sessions_left).min(remaining.saturating_sub(1))
}

impl<M: LanguageModel> Row<'_, M> {
    fn copy_prediction(&mut self, limit: usize) -> Vec<u32> {
        self.history
            .get_or_insert_with(|| Box::new(History::new(&self.req.p.prompt)))
            .predict(&self.generated, limit)
    }

    fn block<'a>(
        &'a mut self,
        drafts: &'a [u32],
        delivered: usize,
    ) -> VerifyBlock<'a, M::State> {
        let step = self.generated.len() - delivered;
        VerifyBlock {
            row: BatchRow {
                state: &mut self.req.session.state,
                slot: self.slot,
                token: self.generated[step - 1],
                draw: Draw { params: &self.req.p.sampling, step },
            },
            drafts,
        }
    }
}

impl<M: LanguageModel> Engine<M> {
    /// Called while a plain step is on the GPU. Avoid interrupting the
    /// parked chain for a search that turns up no candidates.
    pub(super) fn predicts_run(policy: Policy, rows: &mut [Row<'_, M>]) -> bool {
        policy.copy && rows.iter_mut().any(|r| !r.copy_prediction(1).is_empty())
    }

    /// A complete verifier boundary, including consumption and rollback.
    /// Zero means no predictions were available, so park ordinary steps.
    pub(super) fn packed_step(
        &mut self,
        generator: &Generator,
        rows: &mut [Row<'_, M>],
        members: &[u64],
        total: usize,
        remaining: usize,
        pace: &mut Pace,
    ) -> Result<usize> {
        let start = Instant::now();
        let width = rows.len();
        let depth = pace.depth(self.model.max_verify_block_drafts());
        let policy = self.batch_verify;
        let mut proposed: Vec<Vec<u32>> = vec![Vec::new(); width];
        let mut spare = total - width;
        let mut from_copy = [false; crate::engine::scheduling::DEFAULT_MAX_BATCH];
        let mut lefts = vec![0usize; width];
        let mut neural_rows: Vec<usize> = Vec::new();
        for (i, row) in rows.iter_mut().enumerate() {
            let state = &row.req.session.state;
            let pos = state.pos();
            let left = remaining
                .min(row.req.p.max_tokens.saturating_sub(row.generated.len()))
                .min(self.max_seq.saturating_sub(pos));
            let left = left.min(row.req.decode_checkpoints.until_checkpoint(pos));
            lefts[i] = left;
            // Lend unused rows to later requests, including the three
            // clients sharing four activation rows case.
            let cap = allowance(spare, width - i, left).min(depth);
            // A proposal left by a turn may already have committed the
            // pending MTP pair. Never draft that same pair from stale hidden.
            let turn = row.turn.take();
            let mut ids = if cap > 0 && policy.copy {
                row.copy_prediction(cap)
            } else {
                Vec::new()
            };
            from_copy[i] = !ids.is_empty();
            if ids.is_empty() && cap > 0 {
                if let Some(t) = turn {
                    ids = t.into_proposals();
                } else if policy.neural && self.drafts > 0 {
                    neural_rows.push(i);
                    continue;
                }
            }
            ids.truncate(cap);
            spare -= ids.len();
            proposed[i] = ids;
        }
        if !neural_rows.is_empty() {
            let mut neural_caps = Vec::with_capacity(neural_rows.len());
            let mut rem_spare = spare;
            for (k, &i) in neural_rows.iter().enumerate() {
                let cap = allowance(rem_spare, neural_rows.len() - k, lefts[i])
                    .min(depth)
                    .min(self.drafts);
                neural_caps.push(cap);
                rem_spare = rem_spare.saturating_sub(cap);
            }
            let batched = if neural_rows.len() >= 2 {
                let Self { model, ctx, scratch, .. } = self;
                let mut cap_by_row = vec![0usize; width];
                for (&i, &cap) in neural_rows.iter().zip(&neural_caps) {
                    cap_by_row[i] = cap;
                }
                let mut reqs: Vec<crate::engine::DraftRequest<'_, M::State>> = rows
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| cap_by_row[*i] > 0)
                    .map(|(i, row)| crate::engine::DraftRequest {
                        state: &mut row.req.session.state,
                        slot: row.slot,
                        first: *row.generated.last().expect("a row has drawn"),
                        drafts: cap_by_row[i],
                        params: row.req.p.sampling,
                        step0: row.generated.len(),
                    })
                    .collect();
                if reqs.len() >= 2 {
                    let out = model.draft_initial_batch(ctx, scratch, &mut reqs)?;
                    out.map(|batch_ids| {
                        let active_rows: Vec<usize> = (0..width)
                            .filter(|i| cap_by_row[*i] > 0)
                            .collect();
                        (active_rows, batch_ids)
                    })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((active_rows, batch_ids)) = batched {
                for (i, mut ids) in active_rows.into_iter().zip(batch_ids) {
                    let cap = neural_caps
                        [neural_rows.iter().position(|&r| r == i).unwrap()];
                    ids.truncate(cap);
                    proposed[i] = ids;
                }
            } else {
                for (k, &i) in neural_rows.iter().enumerate() {
                    let cap = allowance(spare, neural_rows.len() - k, lefts[i])
                        .min(depth);
                    if cap == 0 {
                        continue;
                    }
                    let row = &mut rows[i];
                    let slot = CountsSlot::Batch(row.slot);
                    let Self { model, ctx, scratch, .. } = self;
                    model.move_sampler_counts(
                        ctx,
                        scratch,
                        slot,
                        CountsSlot::Engine,
                    )?;
                    let mut ids = model.draft_initial(
                        ctx,
                        &mut row.req.session.state,
                        scratch,
                        *row.generated.last().expect("a row has drawn"),
                        cap.min(self.drafts),
                        &row.req.p.sampling,
                        row.generated.len(),
                    )?;
                    model.move_sampler_counts(
                        ctx,
                        scratch,
                        CountsSlot::Engine,
                        slot,
                    )?;
                    ids.truncate(cap);
                    spare -= ids.len();
                    proposed[i] = ids;
                }
            }
        }
        let predictions: usize = proposed.iter().map(Vec::len).sum();
        if predictions == 0 {
            return Ok(0);
        }
        let Self { model, ctx, scratch, shutdown, .. } = self;
        let mut blocks: Vec<_> = rows
            .iter_mut()
            .zip(&proposed)
            .map(|(row, ids)| row.block(ids, 0))
            .collect();
        for b in &mut blocks {
            let state = &mut b.row.state;
            let end = state.pos() + b.drafts.len() + 1;
            if state.capacity() < end {
                state.ensure_capacity(ctx, end)?;
            }
        }
        let draws = model.verify_batch(ctx, scratch, &mut blocks)?;
        ensure!(draws.len() == width + predictions, "invalid packed draw count");
        drop(blocks);
        let mut offset = 0;
        let mut longest = 0;
        let mut accepted = 0;
        for (i, (row, ids)) in rows.iter_mut().zip(&proposed).enumerate() {
            let group = &draws[offset..offset + ids.len() + 1];
            let prefix = verified_prefix(ids, group)?;
            let before = row.generated.len();
            let mut kept = 0;
            for &token in &group[..=prefix.confirmed] {
                row.stats.record_step(row.seq, members);
                row.take_draw(token, generator, shutdown.cancel())?;
                kept += 1;
                if row.finish.is_some() || row.inserted {
                    break;
                }
            }
            let delivered = row.generated.len() - before;
            model.finish_verify_block(
                ctx,
                scratch,
                &mut row.block(ids, delivered),
                offset,
                group,
                kept,
            )?;
            let confirmed = kept - 1;
            row.drafted += ids.len();
            row.accepted += confirmed;
            if let Some(history) = &mut row.history {
                history.copy.note_outcome_with_mtp(
                    from_copy[i],
                    ids.len(),
                    confirmed,
                    0.,
                );
            }
            accepted += confirmed;
            offset += group.len();
            longest = longest.max(kept);
        }
        if policy.trace {
            eprintln!(
                "packed verify sessions={width} proposals={predictions} accepted={accepted}"
            );
        }
        feed_inserted_rows(ctx, model, scratch, rows)?;
        take_due_checkpoints(ctx, rows)?;
        pace.packed(
            width + accepted,
            proposed.iter().any(|ids| ids.len() > 1),
            start.elapsed().as_secs_f64(),
        );
        if policy.trace && pace.cooldown > 0 {
            eprintln!("packed verify resting for {} plain steps", pace.cooldown);
        }
        Ok(longest)
    }
}
