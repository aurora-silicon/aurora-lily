//! DFlash2 reads completed target residuals. The bidirectional assistant
//! always runs its entire block, even when the verifier wants fewer rows.

use super::cache::State;
use super::graph::Scratch;
use super::*;
use crate::dflash2::DFlash2Config;
use crate::engine::{DecodeStateApi, Speculation};
use crate::kernels::sample::{SamplingParams, VerifyBarriers, VerifySampling, samples};
use crate::kernels::{
    Pos, dflash2 as df, gemma4, glm53, projection::gemv_sets_chunked,
};
use crate::metal::{MetalContext, PendingPass};
use anyhow::Context;
use std::path::Path;

pub(super) fn load(ctx: &MetalContext, path: &Path) -> Result<DFlash2Weights> {
    let cfg = DFlash2Config::from_dir(path, TARGET)?;
    ensure!(
        cfg.is_v2
            && cfg.num_hidden_layers == 5
            && cfg.num_attention_heads == 32
            && cfg.num_key_value_heads == 8
            && cfg.intermediate_size == FF
            && cfg.rope_theta == 500000.
            && cfg.selector_rank == 256
            && cfg.target_layer_ids == [1, 13, 25, 37, 49]
            && cfg.layer_sliding_window == [Some(WINDOW); 5]
            && cfg.layer_is_causal == [false; 5]
            && cfg.block_size == VERIFY
            && cfg.mask_token_id == 201818,
        "expected Muse-Glimmer-1.5-30B-assistant"
    );
    DFlash2Weights::load(ctx, path, TARGET)
}

pub(super) struct Verification {
    pos: usize,
    draws: Vec<u32>,
    next: usize,
    params: SamplingParams,
    step: usize,
}

impl Speculation for Glimmer {
    fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        // The assistant always runs all 16 rows. Match the benchmark's
        // parallel draft default and trim low-confidence verifier rows.
        if self.draft_gate { 5 } else { 2 }
    }
    fn self_gating_drafts(&self, _state: &State, _drafts: usize) -> bool {
        self.draft.is_some() && self.draft_gate
    }
    fn max_drafts(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.config.max_drafts())
    }
    fn max_copy_drafts(&self) -> usize {
        VERIFY - 1
    }
    fn supports_sampled_copy(&self) -> bool {
        true
    }
    fn verifies_plain_steps(&self) -> bool {
        true
    }
    fn reset_draft_rng(&self, s: &mut State) {
        if let Some(d) = &s.draft {
            d.reset_rng();
        }
    }
    fn set_copy_draft_dists(&self, sc: &mut Scratch, ids: &[u32]) -> Result<()> {
        ensure!(
            ids.len() < VERIFY && ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid Glimmer copy drafts"
        );
        sc.dists.write_point_mass(ids)?;
        sc.staged = ids.to_vec();
        Ok(())
    }
    fn draft_initial(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        _step: usize,
    ) -> Result<Vec<u32>> {
        sc.staged.clear();
        let n = drafts.min(self.max_drafts()).min(CONTEXT.saturating_sub(s.pos + 1));
        if n == 0 {
            return Ok(vec![]);
        }
        ensure!((first as usize) < VOCAB, "invalid Glimmer anchor");
        let d = self.draft.as_ref().context("missing Glimmer assistant")?;
        let state = s.draft.as_ref().context("missing assistant state")?;
        let ds = sc.draft.as_ref().context("missing assistant scratch")?;
        let mut ids = [d.config.mask_token_id; VERIFY];
        ids[0] = first;
        ds.block_ids.write_bytes(bytemuck::cast_slice(&ids))?;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        gemma4::embed(ctx, &p, &self.embed, &ds.block_ids, &sc.x, VERIFY, 1.)?;
        p.memory_barrier()?;
        // The assistant consumes raw embeddings before the target RMS norm.
        glm53::to_bf16(ctx, &p, &sc.x, &ds.x, VERIFY * H)?;
        p.memory_barrier()?;
        let pred = d.encode_draft_block_body(
            ctx,
            &p,
            state,
            ds,
            Pos::host(s.pos),
            0,
            n,
            &sc.dequant,
        )?;
        df::cast_bf16_to_f32(ctx, &p, &pred, &sc.x, n * H)?;
        p.memory_barrier()?;
        let logits = ds.pred_logits.view(0, &[n * VOCAB])?;
        gemv_sets_chunked(ctx, &p, &[(&self.output, &logits)], &sc.x, n)?;
        d.encode_draft_block_tail(
            ctx,
            &p,
            ds,
            &pred,
            &logits,
            df::TopkLayout::Full,
            &ds.block_ids,
            n,
            params,
            state.next_rng_step(n),
            &sc.proposals.view(0, &[n])?,
            &sc.probs.view(0, &[n])?,
            &sc.dists,
            &sc.dequant,
        )?;
        p.commit_wait()?;
        let ids = sc.proposals.view(0, &[n])?.to_u32()?;
        sc.staged = if self.draft_gate {
            crate::dflash2::gate_dflash2_proposals(
                ids,
                &sc.probs.view(0, &[n])?.to_f32()?,
            )
        } else {
            ids
        };
        Ok(sc.staged.clone())
    }
    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step: usize,
        next: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let rows = drafts.len() + 1;
        ensure!(rows <= VERIFY && s.pending.is_none(), "invalid Glimmer verification");
        s.ensure_capacity(ctx, s.pos + rows)?;
        let ids: Vec<_> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        sc.stage(&ids)?;
        let use_spec =
            samples(params) && !drafts.is_empty() && sc.staged.starts_with(drafts);
        sc.staged.clear();
        let p = ctx.begin_concurrent()?;
        p.set_short();
        self.forward(ctx, &p, s, sc, &sc.tokens, rows, rows)?;
        VerifySampling {
            logits: &sc.verify_logits,
            tokens: &sc.tokens,
            draws: &sc.draws,
            sampler: &sc.sampler,
            params,
            step0: step,
            rows,
            use_spec,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &p, |r| sc.dists.slot(r))?;
        p.commit_wait()?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &sc.draws, rows)?;
        s.pending = Some(Verification {
            pos: s.pos,
            draws: draws.clone(),
            next,
            params: *params,
            step,
        });
        s.pos += rows;
        Ok((draws, done))
    }
    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let v = s.pending.take().context("no Glimmer verification in flight")?;
        let kept = crate::spec_control::kept_rows(accepted, v.draws.len())?;
        s.pos = v.pos + kept;
        if v.params.uses_penalties() {
            sc.sampler.uncount_rejected(&v.draws, kept);
        }
        if !propose {
            return Ok(vec![]);
        }
        self.draft_initial(
            ctx,
            s,
            sc,
            v.draws[accepted],
            v.next,
            &v.params,
            v.step + kept,
        )
    }
}
