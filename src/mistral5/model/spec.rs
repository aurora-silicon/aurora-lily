//! The MTP head consumes the next token and the preceding hidden state.
//! Drafts chain their own outputs. Verification rebuilds the shifted KV
//! pairs from the target, so no speculative hidden state escapes a step.
//! Only GDP needs rollback copies. Both sparse caches rewind by position.

use super::*;
use crate::engine::Speculation;
use crate::kernels::sample::{
    DraftDists, VerifyBarriers, VerifySampling, draft_params, draft_step,
    sample_draft_f32, sample_draft_prob_f32,
};
use crate::spec::accept::RollbackState;
use crate::spec::control::{MAX_COPY, NARROW_COPY, verified_prefix};
use anyhow::Context;

/// The checkpoint trains three chained predictions. ContextCopy can
/// supply more rows without running the neural head beyond its depth.
pub(super) const MAX_DRAFTS: usize = 3;

/// An extra row holds a GDP checkpoint, logits and, beyond eight rows,
/// an indexer score vector and graph intermediates. Reserve a round 40 MiB.
pub(super) fn extra_scratch(limit: usize) -> u64 {
    limit.saturating_sub(MAX_DRAFTS) as u64 * (40 << 20)
}

pub(super) fn copy_window(spare: u64) -> usize {
    if spare >= extra_scratch(MAX_COPY) {
        MAX_COPY
    } else if spare >= extra_scratch(NARROW_COPY) {
        NARROW_COPY
    } else {
        MAX_DRAFTS
    }
}

/// Use Lily's native MTP tail thresholds. Raw softmax maxima are independent
/// of the sampled token at that position, so trimming leaves its proposal
/// law intact. Always verify the first proposal, even when confidence is low.
pub(super) fn gated_len(tail: &[f32]) -> usize {
    1 + tail.iter().zip([0.4, 0.3]).take_while(|(p, floor)| **p >= *floor).count()
}

/// A second, smaller copy of the vocabulary projection for proposals.
/// The target always checks them with the original BF16 matrix.
pub(super) struct DraftHead {
    codes: Tensor,
    scales: Tensor,
    rows: usize,
}
impl DraftHead {
    pub(super) const BYTES: u64 = (VOCAB * 3072 / 32 * 20) as u64;
    pub(super) fn pack(ctx: &MetalContext, weights: &Tensor) -> Result<Self> {
        let rows = weights.shape()[0];
        ensure!(
            weights.shape() == [rows, 3072]
                && rows.is_multiple_of(4)
                && (rows <= 131072 || rows == VOCAB),
            "invalid Nano draft matrix"
        );
        let blocks = rows * 3072 / 32;
        let head = Self {
            codes: Tensor::zeros(ctx, &[blocks * 4], DType::U32)?,
            scales: f32s(ctx, blocks)?,
            rows,
        };
        let g = Graph { split: None, ctx, pass: ctx.begin()?, rows: 1 };
        g.run(
            "nano_pack_draft",
            &[weights, &head.codes, &head.scales],
            &[],
            head.grid(),
            128,
        )?;
        g.pass.commit_wait()?;
        Ok(head)
    }
    fn grid(&self) -> (usize, usize) {
        (self.rows.min(131072) / 4, self.rows.div_ceil(131072))
    }
    pub(super) fn project(&self, g: &Graph<'_>, x: &Tensor, y: &Tensor) -> Result<()> {
        g.run("nano_draft", &[&self.codes, &self.scales, x, y], &[], self.grid(), 128)
    }
}

// A greedy proposal uses 28 dispatches plus five past the dense
// window. Leave room for the sampler's multi-stage reductions.
const GATE_SLOTS: usize = 64;
const GATE_WORDS: usize = GATE_SLOTS * 3;
// The third draft must survive two earlier predictions. In a sweep
// over eight code and prose prompts on M5 Max (2026-12-18), requiring
// higher confidence for that step gave the best overall throughput.
// Keep the lower thresholds in gated_len for work already completed.
const CONTINUE: [f32; 2] = [0.5, 0.8];

/// Mirror spec_draft_gate_many's ordered comparisons. Slots after the
/// first failed gate may still contain data from a previous chain.
fn executed(confidence: &[f32]) -> usize {
    1 + confidence.iter().zip(CONTINUE).take_while(|(p, limit)| **p >= *limit).count()
}

pub(super) struct MtpScratch {
    grids: Tensor,
    indirect: Tensor,
    hidden: Tensor,
    residual: Tensor,
    replay: Tensor,
    logits: Tensor,
    draws: Tensor,
    proposals: Tensor,
    pub(super) dists: DraftDists,
    confidence: Tensor,
    sums: Tensor,
}

impl MtpScratch {
    pub(super) fn new(
        ctx: &MetalContext,
        limit: usize,
        prefill: usize,
    ) -> Result<Self> {
        let rows = limit + 1;
        Ok(Self {
            hidden: f32s(ctx, rows * 3072)?,
            residual: f32s(ctx, rows.max(prefill) * 3072)?,
            replay: f32s(ctx, limit * RECURRENT)?,
            logits: f32s(ctx, rows * VOCAB)?,
            draws: Tensor::zeros(ctx, &[rows], DType::U32)?,
            proposals: Tensor::zeros(ctx, &[MAX_DRAFTS], DType::U32)?,
            dists: DraftDists::new(ctx, limit)?,
            grids: Tensor::zeros(ctx, &[(MAX_DRAFTS - 1) * GATE_WORDS], DType::U32)?,
            indirect: Tensor::zeros(ctx, &[(MAX_DRAFTS - 1) * GATE_WORDS], DType::U32)?,
            // The shared gate numbers its input probabilities from one.
            confidence: f32s(ctx, MAX_DRAFTS + 1)?,
            sums: f32s(ctx, crate::kernels::elementwise::ARGMAX_GROUPS)?,
        })
    }
}

pub(super) struct Verified {
    draws: Vec<u32>,
    step: usize,
    params: SamplingParams,
    next: usize,
    confirmed: usize,
}

impl State {
    fn previous(&self) -> Result<Tensor> {
        self.recurrent.view(RECURRENT, &[3072])
    }
}

impl Graph<'_> {
    fn copy(&self, from: &Tensor, to: &Tensor) -> Result<()> {
        ensure!(from.byte_len() == to.byte_len(), "Nano copy size mismatch");
        let (a, i) = from.binding();
        let (b, j) = to.binding();
        self.pass.copy_buffer(a, i, b, j, from.byte_len())
    }
    fn rms(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<()> {
        self.run("nano_norm", &[x, w, w, y], &[3072, 0], (1, 1), 256)
    }

    /// Append only exact pairs from this target chunk. For a chunk at
    /// position zero the first token has no predecessor. The final target
    /// row stays in the session for a later token, including after restore.
    pub(super) fn catch_up(
        &mut self,
        m: &Mtp,
        embedding: &Tensor,
        state: &State,
        s: &Scratch,
        tokens: &Tensor,
        hidden: &Tensor,
    ) -> Result<()> {
        let skip = usize::from(state.pos == 0);
        let prev = state.previous()?;
        let last = hidden.view((self.rows - 1) * 3072, &[3072])?;
        self.rows -= skip;
        if self.rows != 0 {
            let inputs = tokens.view(skip, &[self.rows])?;
            self.run(
                "nano_mtp_input",
                &[embedding, &inputs, &prev, hidden, &m.norm_e, &m.norm_h, &s.wide],
                &[skip],
                (2, 1),
                256,
            )?;
            let residual =
                &s.spec.as_ref().context("missing Nano MTP scratch")?.residual;
            self.linear(&m.linear, &s.wide, residual, false)?;
            self.copy(&last, &prev)?;
            self.rms(residual, &m.attention_norm, &s.x)?;
            self.append_kv(
                s,
                &m.indexer,
                &Layout::Sequence { state, len: self.rows },
                Kv::Draft(state.pos.saturating_sub(1)),
                &m.proj,
            )?;
        } else {
            self.copy(&last, &prev)?;
        }
        self.rows += skip;
        Ok(())
    }

    /// The shortcut uses the projected residual from before attention.
    /// The shared expert sees the post-attention residual.
    fn mtp_block(
        &mut self,
        m: &Mtp,
        s: &Scratch,
        residual: &Tensor,
        state: &State,
        pos: usize,
    ) -> Result<()> {
        self.linear(&m.linear, &s.wide, residual, false)?;
        self.rms(residual, &m.attention_norm, &s.x)?;
        self.linear(&m.proj.q, &s.x, &s.q, false)?;
        self.sparse(
            s,
            &m.indexer,
            &Layout::Sequence { state, len: self.rows },
            Kv::Draft(pos),
            &m.proj,
            None,
        )?;
        self.linear(&m.proj.out, &s.mixed, &s.update, false)?;
        self.rms(residual, &m.shortcut_norm, &s.shortcut)?;
        self.run(
            "nano_mtp_add",
            &[residual, &s.update, &s.routed],
            &[0],
            (12, 1),
            256,
        )?;
        self.route(s, &m.routed, false)?;
        self.rms(residual, &m.ffn_norm, &s.x)?;
        self.linear(&m.w1, &s.x, &s.mid, true)?;
        self.linear(&m.w2, &s.mid, &s.update, false)?;
        self.run(
            "nano_mtp_add",
            &[residual, &s.update, &s.routed],
            &[1],
            (12, 1),
            256,
        )?;
        self.rms(residual, &m.norm, &s.x)
    }
}

impl Nano {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        s: &Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step: usize,
    ) -> Result<Vec<u32>> {
        if drafts == 0 || state.pos + 1 >= state.max_cap {
            return Ok(Vec::new());
        }
        let g = Graph { split: None, ctx, pass: ctx.begin()?, rows: 1 };
        self.chain(g, state, s, first, drafts, params, step)
    }

    #[allow(clippy::too_many_arguments)]
    fn chain(
        &self,
        mut g: Graph<'_>,
        state: &mut State,
        s: &Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step: usize,
    ) -> Result<Vec<u32>> {
        let mtp = self.w.mtp.as_ref().context("Nano MTP is not loaded")?;
        let spec = s.spec.as_ref().context("missing Nano MTP scratch")?;
        let n = drafts.min(MAX_DRAFTS).min(state.max_cap.saturating_sub(state.pos + 1));
        ensure!(state.pos > 0 && (first as usize) < VOCAB, "invalid Nano MTP input");
        state.ensure_capacity(g.ctx, state.pos + n)?;
        let input = s.inputs.view(0, &[1])?;
        input.write_bytes(bytemuck::bytes_of(&first))?;
        let previous = state.previous()?;
        let draft_params = draft_params(params);
        let adaptive = self.self_gating_drafts(state, n);
        for j in 0..n {
            let gated = adaptive && j > 0;
            if gated {
                let offset = (j - 1) * GATE_WORDS;
                let specs = spec.grids.view(offset, &[GATE_WORDS])?;
                let indirect = spec.indirect.view(offset, &[GATE_WORDS])?;
                crate::kernels::spec::spec_draft_gate_many(
                    g.ctx,
                    &g.pass,
                    &spec.confidence,
                    &specs,
                    &indirect,
                    j + 1,
                    GATE_SLOTS,
                    CONTINUE[0],
                    CONTINUE[1],
                )?;
                g.pass.memory_barrier_indirect()?;
                g.pass.begin_indirect_gate(indirect.binding(), GATE_SLOTS)?;
            }
            let token = if j == 0 {
                input.clone()
            } else {
                spec.proposals.view(j - 1, &[1])?
            };
            let hidden = if j == 0 { &previous } else { &s.x };
            g.run(
                "nano_mtp_input",
                &[
                    &self.w.embedding,
                    &token,
                    hidden,
                    hidden,
                    &mtp.norm_e,
                    &mtp.norm_h,
                    &s.wide,
                ],
                &[0],
                (2, 1),
                256,
            )?;
            g.mtp_block(mtp, s, &spec.residual, state, state.pos - 1 + j)?;
            if let Some(head) = &self.draft_head {
                head.project(&g, &s.x, &s.logits)?;
            } else {
                g.linear(&self.w.output, &s.x, &s.logits, false)?;
            }
            let out = spec.proposals.view(j, &[1])?;
            let dist = spec.dists.slot(j)?;
            let index = draft_step(step + j);
            if self.draft_gate && (j > 0 || adaptive) {
                sample_draft_prob_f32(
                    g.ctx,
                    &g.pass,
                    &s.logits,
                    &s.sampler,
                    &draft_params,
                    index,
                    &out,
                    &dist,
                    &spec.confidence.view(j + 1, &[1])?,
                    &spec.sums,
                )?;
            } else {
                sample_draft_f32(
                    g.ctx,
                    &g.pass,
                    &s.logits,
                    &s.sampler,
                    &draft_params,
                    index,
                    &out,
                    &dist,
                )?;
            }
            if gated {
                // The pass is still recording. Fill its grid inputs before
                // commit, with a separate range for each conditional step.
                let grids = g.pass.end_indirect_gate();
                spec.grids
                    .view((j - 1) * GATE_WORDS, &[grids.len() * 3])?
                    .write_bytes(bytemuck::cast_slice(&grids))?;
            }
        }
        g.pass.commit_wait()?;
        let keep = if adaptive {
            let probs = spec.confidence.view(1, &[n])?.to_f32()?;
            let ran = executed(&probs[..n - 1]);
            gated_len(&probs[1..ran])
        } else if self.draft_gate && n > 1 {
            gated_len(&spec.confidence.view(2, &[n - 1])?.to_f32()?)
        } else {
            n
        };
        spec.proposals.view(0, &[keep])?.to_u32()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut State,
        s: &Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step: usize,
        next: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let mtp = self.w.mtp.as_ref().context("Nano MTP is not loaded")?;
        let spec = s.spec.as_ref().context("missing Nano MTP scratch")?;
        ensure!(state.verified.is_none(), "unfinished Nano verify pass");
        ensure!(
            drafts.len() <= self.copy_limit
                && (pending as usize) < VOCAB
                && drafts.iter().all(|&t| (t as usize) < VOCAB),
            "invalid Nano drafts"
        );
        // ContextCopy does not know how much of this session still fits.
        // Leave the last slot for the pending token even on a full match.
        let drafts =
            &drafts[..drafts.len().min(state.max_cap.saturating_sub(state.pos + 1))];
        let rows = drafts.len() + 1;
        state.ensure_capacity(ctx, state.pos + rows)?;
        let mut ids = [pending; MAX_COPY + 1];
        ids[1..rows].copy_from_slice(drafts);
        let token = s.inputs.view(0, &[rows])?;
        token.write_bytes(bytemuck::cast_slice(&ids[..rows]))?;
        let mut g = self.target(
            ctx,
            state,
            s,
            &token,
            (rows > 1).then_some(&spec.replay),
            None,
        )?;
        g.read(s, &self.w.readout, &spec.hidden)?;
        g.linear(&self.w.output, &spec.hidden, &spec.logits, false)?;
        VerifySampling {
            logits: &spec.logits,
            tokens: &token,
            draws: &spec.draws,
            sampler: &s.sampler,
            params,
            step0: step,
            rows,
            use_spec: !params.is_greedy(),
            barriers: VerifyBarriers::None,
        }
        .encode(ctx, &g.pass, |r| spec.dists.slot(r))?;
        g.catch_up(mtp, &self.w.embedding, state, s, &token, &spec.hidden)?;
        g.pass.commit_wait()?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &spec.draws, rows)?;
        let confirmed = verified_prefix(drafts, &draws)?.confirmed;
        state.verified = Some(Verified {
            draws: draws.clone(),
            step,
            params: *params,
            next,
            confirmed,
        });
        state.advance(rows);
        Ok((draws, done))
    }

    pub(super) fn finish_rows(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        s: &Scratch,
        accepted: usize,
        propose: bool,
    ) -> Result<Vec<u32>> {
        let v = state.verified.take().context("no pending Nano verification")?;
        ensure!(accepted <= v.confirmed, "accepted an unverified Nano token");
        let spec = s.spec.as_ref().context("missing Nano MTP scratch")?;
        let rb = RollbackState::from_step(
            state.pos,
            v.draws.len(),
            v.step,
            &v.draws,
            accepted,
        )?;
        let kept = rb.kept;
        let rollback = rb.rollback;
        state.pos -= v.draws.len() - kept;
        let draft_next = propose && v.next > 0 && state.pos + 1 < state.max_cap;
        if !rollback && !draft_next {
            return Ok(Vec::new());
        }
        let g = Graph { split: None, ctx, pass: ctx.begin()?, rows: 1 };
        if rollback {
            rb.uncount_if_penalized(&v.params, &v.draws, &s.sampler);
            g.copy(
                &spec.replay.view(accepted * RECURRENT, &[RECURRENT])?,
                &state.recurrent.view(0, &[RECURRENT])?,
            )?;
            g.copy(&spec.hidden.view(accepted * 3072, &[3072])?, &state.previous()?)?;
        }
        if draft_next {
            self.chain(g, state, s, rb.bonus_token, v.next, &v.params, rb.next_step)
        } else {
            g.pass.commit_wait()?;
            Ok(Vec::new())
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mistral5_draft.rs"]
mod tests;
