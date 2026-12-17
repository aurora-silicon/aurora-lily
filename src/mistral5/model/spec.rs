//! The MTP head consumes the next token and the preceding hidden state.
//! Drafts chain their own outputs. Verification rebuilds the shifted KV
//! pairs from the target, so no speculative hidden state escapes a step.
//! Only GDP needs rollback copies. Both sparse caches rewind by position.

use super::*;
use crate::kernels::sample::{
    DraftDists, draft_params, draft_step, sample_draft_f32, sample_spec_f32,
};
use anyhow::Context;

pub(super) const MAX_DRAFTS: usize = 3;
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
        let g = Graph { ctx, pass: ctx.begin()?, rows: 1 };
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

pub(super) struct MtpScratch {
    hidden: Tensor,
    residual: Tensor,
    replay: Tensor,
    logits: Tensor,
    draws: Tensor,
    proposals: Tensor,
    dists: DraftDists,
}

impl MtpScratch {
    pub(super) fn new(ctx: &MetalContext) -> Result<Self> {
        Ok(Self {
            hidden: f32s(ctx, (MAX_DRAFTS + 1) * 3072)?,
            residual: f32s(ctx, ROWS * 3072)?,
            replay: f32s(ctx, MAX_DRAFTS * RECURRENT)?,
            logits: f32s(ctx, (MAX_DRAFTS + 1) * VOCAB)?,
            draws: Tensor::zeros(ctx, &[MAX_DRAFTS + 1], DType::U32)?,
            proposals: Tensor::zeros(ctx, &[MAX_DRAFTS], DType::U32)?,
            dists: DraftDists::new(ctx, MAX_DRAFTS)?,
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
                &state.kv[24..],
                state.pos.saturating_sub(1),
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
        kv: &[Tensor],
        pos: usize,
    ) -> Result<()> {
        self.linear(&m.linear, &s.wide, residual, false)?;
        self.rms(residual, &m.attention_norm, &s.x)?;
        self.linear(&m.proj.q, &s.x, &s.q, false)?;
        self.sparse(s, &m.indexer, kv, pos, &m.proj)?;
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
        let g = Graph { ctx, pass: ctx.begin()?, rows: 1 };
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
        for j in 0..n {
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
            g.mtp_block(mtp, s, &spec.residual, &state.kv[24..], state.pos - 1 + j)?;
            if let Some(head) = &self.draft_head {
                head.project(&g, &s.x, &s.logits)?;
            } else {
                g.linear(&self.w.output, &s.x, &s.logits, false)?;
            }
            sample_draft_f32(
                g.ctx,
                &g.pass,
                &s.logits,
                &s.sampler,
                &draft_params,
                draft_step(step + j),
                &spec.proposals.view(j, &[1])?,
                &spec.dists.slot(j)?,
            )?;
        }
        let pass = g.pass;
        pass.commit_wait()?;
        spec.proposals.view(0, &[n])?.to_u32()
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
            drafts.len() <= MAX_DRAFTS
                && (pending as usize) < VOCAB
                && drafts.iter().all(|&t| (t as usize) < VOCAB),
            "invalid Nano drafts"
        );
        let rows = drafts.len() + 1;
        state.ensure_capacity(ctx, state.pos + rows)?;
        let mut ids = [pending; MAX_DRAFTS + 1];
        ids[1..rows].copy_from_slice(drafts);
        let token = s.inputs.view(0, &[rows])?;
        token.write_bytes(bytemuck::cast_slice(&ids[..rows]))?;
        let mut g =
            self.target(ctx, state, s, &token, (rows > 1).then_some(&spec.replay))?;
        g.read(s, &self.w.readout, &spec.hidden)?;
        g.linear(&self.w.output, &spec.hidden, &spec.logits, false)?;
        for r in 0..rows {
            let logits = spec.logits.view(r * VOCAB, &[VOCAB])?;
            let out = spec.draws.view(r, &[1])?;
            if !params.is_greedy() && r < drafts.len() {
                sample_spec_f32(
                    ctx,
                    &g.pass,
                    &logits,
                    &s.sampler,
                    params,
                    step + r,
                    &spec.dists.slot(r)?,
                    &token.view(r + 1, &[1])?,
                    &out,
                )?;
            } else {
                sample_f32(ctx, &g.pass, &logits, &s.sampler, params, step + r, &out)?;
            }
        }
        g.catch_up(mtp, &self.w.embedding, state, s, &token, &spec.hidden)?;
        g.pass.commit_wait()?;
        let draws = spec.draws.view(0, &[rows])?.to_u32()?;
        let confirmed = drafts.iter().zip(&draws).take_while(|(a, b)| a == b).count();
        state.verified = Some(Verified {
            draws: draws.clone(),
            step,
            params: *params,
            next,
            confirmed,
        });
        state.advance(rows);
        Ok((draws, PendingPass::already_done(ctx)))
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
        let kept = accepted + 1;
        let rollback = kept < v.draws.len();
        state.pos -= v.draws.len() - kept;
        let draft_next = propose && v.next > 0 && state.pos + 1 < state.max_cap;
        if !rollback && !draft_next {
            return Ok(Vec::new());
        }
        let g = Graph { ctx, pass: ctx.begin()?, rows: 1 };
        if rollback {
            if v.params.uses_penalties() {
                for &id in &v.draws[kept..] {
                    s.sampler.uncount(id);
                }
            }
            g.copy(
                &spec.replay.view(accepted * RECURRENT, &[RECURRENT])?,
                &state.recurrent.view(0, &[RECURRENT])?,
            )?;
            g.copy(&spec.hidden.view(accepted * 3072, &[3072])?, &state.previous()?)?;
        }
        if draft_next {
            self.chain(g, state, s, v.draws[accepted], v.next, &v.params, v.step + kept)
        } else {
            g.pass.commit_wait()?;
            Ok(Vec::new())
        }
    }
}
