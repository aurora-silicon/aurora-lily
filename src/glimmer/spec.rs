//! DFlash2 reads completed target residuals. The bidirectional assistant
//! always runs its entire block, even when the verifier wants fewer rows.

use super::cache::State;
#[cfg(target_os = "linux")]
use super::graph::DraftTree;
use super::graph::Scratch;
use super::*;
use crate::dflash2::{DFlash2Config, Proposals, VerifyCost};
#[cfg(target_os = "linux")]
use crate::engine::TreeOutcome;
use crate::engine::{DecodeStateApi, Speculation};
use crate::kernels::sample::{SamplingParams, VerifyBarriers, VerifySampling, samples};
use crate::kernels::{Pos, dflash2 as df, gemma4, glm53};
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
    queued: usize,
    tree_accepted: Option<usize>,
    #[cfg(target_os = "linux")]
    resume_tree: bool,
}

impl Speculation for Glimmer {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.draft.as_mut()
    }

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
        sc.sampling.dists.write_point_mass(ids)?;
        sc.sampling.staged = ids.to_vec();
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
        sc.sampling.staged.clear();
        #[cfg(target_os = "linux")]
        {
            sc.tree.host = None;
        }
        let n =
            drafts.min(self.max_drafts()).min(self.context.saturating_sub(s.pos + 1));
        if n == 0 {
            return Ok(vec![]);
        }
        ensure!((first as usize) < VOCAB, "invalid Glimmer anchor");
        self.encode_assistant(ctx, s, sc, n, params, Some(first), 0)?
            .commit()?
            .wait()?;
        self.collect_assistant(sc, n)
    }
    #[cfg(target_os = "linux")]
    fn draft_initial_tree(
        &self,
        ctx: &MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step: usize,
    ) -> Result<Vec<u32>> {
        sc.sampling.staged.clear();
        sc.tree.host = None;
        let n =
            drafts.min(self.max_drafts()).min(self.context.saturating_sub(s.pos + 1));
        if n == 0 {
            return Ok(vec![]);
        }
        ensure!((first as usize) < VOCAB, "invalid Glimmer anchor");
        if self.tree_spec_active(ctx, params) {
            let room = self.context.saturating_sub(s.pos + 1);
            let budget = self.tree_budget_for(s.pos, room);
            let depth = self.tree_depth_for(budget, room);
            if budget >= 2 && depth >= 1 {
                let min_logp = Self::tree_min_logp(s.pos);
                let p = ctx.begin_concurrent()?;
                p.set_short();
                self.encode_assistant_tree_into(
                    ctx, &p, s, sc, s.pos, first, budget, depth, min_logp,
                )?;
                p.end()?.commit()?.wait()?;
                return self.collect_tree(sc);
            }
        }
        self.draft_initial(ctx, s, sc, first, drafts, params, step)
    }
    #[cfg(target_os = "linux")]
    fn verify_tree<'a>(
        &self,
        ctx: &'a MetalContext,
        s: &mut State,
        sc: &mut Scratch,
        pending: u32,
        _drafts: &[u32],
        params: &SamplingParams,
        step: usize,
        next: usize,
    ) -> Result<Option<(TreeOutcome, PendingPass<'a>)>> {
        let Some(tree) = sc.tree.host.take() else {
            return Ok(None);
        };
        if samples(params)
            || s.pending.is_some()
            || tree.tokens.len() < 2
            || tree.tokens[0] != pending
            || s.pos + tree.tokens.len() > self.context
        {
            return Ok(None);
        }
        let m = tree.tokens.len();
        let pos0 = s.pos;
        s.ensure_capacity(ctx, pos0 + m)?;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        self.forward_tree(ctx, &p, s, sc, m)?;
        VerifySampling {
            logits: &sc.verify_logits,
            tokens: &sc.tree.tokens,
            draws: &sc.draws,
            sampler: &sc.sampling.sampler,
            params,
            step0: step,
            rows: m,
            use_spec: false,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &p, |r| sc.sampling.dists.slot(r))?;
        p.commit_wait()?;
        let draws = sc.draws.view(0, &[m])?.to_u32()?;

        // Walk the greedy accepted path starting at root node 0 (`pending`).
        let mut cur = 0usize;
        let mut path_nodes = Vec::with_capacity(m);
        path_nodes.push(0u32);
        let mut out_tokens = Vec::with_capacity(m);
        loop {
            let pred = draws[cur];
            out_tokens.push(pred);
            if let Some(child) = (1..m).find(|&c| {
                tree.parents[c] as usize == cur && tree.tokens[c] == pred
            }) {
                path_nodes.push(child as u32);
                cur = child;
            } else {
                break;
            }
        }
        let keep_len = path_nodes.len();
        let confirmed = keep_len - 1;
        let bonus = *out_tokens.last().expect("at least one draw");
        let new_pos = pos0 + keep_len;

        // Compact accepted KV + DFlash-2 aux slots and immediately queue the next
        // tree draft asynchronously behind the compaction in one command buffer.
        let p2 = ctx.begin_concurrent()?;
        p2.set_short();
        self.compact_tree_state(ctx, &p2, s, sc, pos0, &path_nodes)?;
        let room = self.context.saturating_sub(new_pos + 1);
        let queued = if next > 0 && room >= 1 && (bonus as usize) < VOCAB {
            let budget = self.tree_budget_for(new_pos, room);
            let depth = self.tree_depth_for(budget, room);
            if budget >= 2 && depth >= 1 {
                let min_logp = Self::tree_min_logp(new_pos);
                self.encode_assistant_tree_into(
                    ctx, &p2, s, sc, new_pos, bonus, budget, depth, min_logp,
                )?;
                budget - 1
            } else {
                0
            }
        } else {
            0
        };
        let done = p2.end()?.commit()?;
        s.pending = Some(Verification {
            pos: pos0,
            draws: out_tokens.clone(),
            next,
            params: *params,
            step,
            queued,
            tree_accepted: Some(confirmed),
            resume_tree: false,
        });
        s.pos = new_pos;
        Ok(Some((TreeOutcome { tokens: out_tokens, verified: m - 1 }, done)))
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
        ensure!(
            drafts.len() < VERIFY && s.pending.is_none(),
            "invalid Glimmer verification"
        );
        // A resumed context-copy streak can propose beyond the remaining
        // context even though the neural drafter clips its own block.
        let room = self.context.saturating_sub(s.pos + 1);
        let drafts = &drafts[..drafts.len().min(room)];
        let rows = drafts.len() + 1;
        s.ensure_capacity(ctx, s.pos + rows)?;
        let ids: Vec<_> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        sc.stage(&ids)?;
        let use_spec = samples(params)
            && !drafts.is_empty()
            && sc.sampling.staged.starts_with(drafts);
        sc.sampling.staged.clear();
        #[cfg(target_os = "linux")]
        let resume_tree = sc.tree.host.take().is_some();
        #[cfg(not(target_os = "linux"))]
        let resume_tree = false;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        self.forward(ctx, &p, s, sc, &sc.tokens, rows, rows)?;
        VerifySampling {
            logits: &sc.verify_logits,
            tokens: &sc.tokens,
            draws: &sc.draws,
            sampler: &sc.sampling.sampler,
            params,
            step0: step,
            rows,
            use_spec,
            barriers: VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, &p, |r| sc.sampling.dists.slot(r))?;
        let n = next.min(self.max_drafts());
        // At a context or attention split boundary the accepted length
        // changes the legal block size or reduction order. Use the host there.
        let queued = if self.queue_draft
            && !resume_tree
            && n > 0
            && s.pos + rows + n < self.context
            && crate::dflash2::attention_chunks(s.pos + 1)
                == crate::dflash2::attention_chunks(s.pos + rows)
        {
            n
        } else {
            0
        };
        let (draws, done) = if queued > 0 {
            let verify = p.commit()?;
            let draft =
                self.encode_assistant(ctx, s, sc, queued, params, None, rows)?;
            let (_, draws, pending) = crate::engine::proposals::queue_draft(
                verify,
                draft,
                &sc.draws,
                rows,
                || {},
            )?;
            (draws, pending)
        } else {
            p.commit_wait()?;
            crate::generate::completed_verification(ctx, &sc.draws, rows)?
        };
        s.pending = Some(Verification {
            pos: s.pos,
            queued,
            draws: draws.clone(),
            next,
            params: *params,
            step,
            tree_accepted: None,
            #[cfg(target_os = "linux")]
            resume_tree,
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
            sc.sampling.sampler.uncount_rejected(&v.draws, kept);
        }
        if !propose {
            #[cfg(target_os = "linux")]
            {
                sc.tree.host = None;
            }
            return Ok(vec![]);
        }
        #[cfg(target_os = "linux")]
        if let Some(expected_acc) = v.tree_accepted {
            if accepted == expected_acc && v.queued > 0 {
                return self.collect_tree(sc);
            }
            return self.draft_initial_tree(
                ctx,
                s,
                sc,
                v.draws[accepted],
                v.next,
                &v.params,
                v.step + kept,
            );
        }
        #[cfg(target_os = "linux")]
        if v.resume_tree {
            return self.draft_initial_tree(
                ctx,
                s,
                sc,
                v.draws[accepted],
                v.next,
                &v.params,
                v.step + kept,
            );
        }
        if v.queued > 0 {
            return self.collect_assistant(sc, v.queued);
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

impl Glimmer {
    #[cfg(target_os = "linux")]
    fn tree_spec_active(&self, ctx: &MetalContext, params: &SamplingParams) -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| {
            std::env::var_os("LILY_GLIMMER_TREE").is_none_or(|v| v != "0")
        });
        enabled
            && self.draft.is_some()
            && !samples(params)
            && ctx.matrix_units()
            && ctx.max_workgroup_invocations() >= 256
    }

    #[cfg(target_os = "linux")]
    fn tree_budget_for(&self, pos: usize, room: usize) -> usize {
        static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let base = (*OVERRIDE.get_or_init(|| {
            std::env::var("LILY_GLIMMER_TREE_BUDGET")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|v| v.clamp(2, VERIFY))
        }))
        .unwrap_or_else(|| {
            if pos < 65_536 {
                16
            } else if pos < 196_608 {
                12
            } else if pos < 393_216 {
                8
            } else {
                6
            }
        });
        base.min(room.saturating_add(1)).min(VERIFY)
    }

    #[cfg(target_os = "linux")]
    fn tree_depth_for(&self, budget: usize, room: usize) -> usize {
        static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let base = (*OVERRIDE.get_or_init(|| {
            std::env::var("LILY_GLIMMER_TREE_DEPTH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|v| v.clamp(1, VERIFY - 1))
        }))
        .unwrap_or(12);
        base.min(self.max_drafts()).min(room).min(budget.saturating_sub(1))
    }

    #[cfg(target_os = "linux")]
    fn tree_min_logp(pos: usize) -> f32 {
        static OVERRIDE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        if let Some(v) = *OVERRIDE.get_or_init(|| {
            std::env::var("LILY_GLIMMER_TREE_MIN_PROB")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|&v| v > 0.0 && v < 1.0)
                .map(f32::ln)
        }) {
            return v;
        }
        if pos < 65_536 { 0.005f32.ln() } else { 0.02f32.ln() }
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_assistant_tree_into(
        &self,
        ctx: &MetalContext,
        p: &crate::metal::ComputePass<'_>,
        s: &State,
        sc: &Scratch,
        base_pos: usize,
        anchor: u32,
        budget: usize,
        depth: usize,
        min_logp: f32,
    ) -> Result<()> {
        let d = self.draft.as_ref().context("missing Glimmer assistant")?;
        let state = s.draft.as_ref().context("missing assistant state")?;
        let ds = sc.draft.as_ref().context("missing assistant scratch")?;
        let mut ids = [d.config.mask_token_id; VERIFY];
        ids[0] = anchor;
        ds.block_ids
            .view(0, &[VERIFY])?
            .write_bytes(bytemuck::cast_slice(&ids))?;
        gemma4::embed(ctx, p, &self.embed, &ds.block_ids, &sc.x, VERIFY, 1.)?;
        p.memory_barrier()?;
        glm53::to_bf16(ctx, p, &sc.x, &ds.x, VERIFY * H)?;
        p.memory_barrier()?;
        let pred = d.encode_draft_block_body(
            ctx,
            p,
            state,
            ds,
            Pos::host(base_pos),
            0,
            depth,
            &sc.dequant,
        )?;
        df::cast_bf16_to_f32(ctx, p, &pred, &sc.x, depth * H)?;
        p.memory_barrier()?;
        let logits = ds.pred_logits.view(0, &[depth * VOCAB])?;
        glm53::GemvMode::WideVerify.sets_chunked(
            ctx,
            p,
            &[(&self.output, &logits)],
            &sc.x,
            depth,
        )?;
        d.encode_draft_tree_tail(
            ctx,
            p,
            ds,
            &pred,
            &logits,
            df::TopkLayout::Full,
            &ds.block_ids,
            depth,
            budget,
            min_logp,
            &sc.tree.tokens,
            &sc.tree.parents,
            &sc.tree.depths,
            &sc.tree.masks,
            &sc.tree.meta,
            &sc.dequant,
        )
    }

    #[cfg(target_os = "linux")]
    fn collect_tree(&self, sc: &mut Scratch) -> Result<Vec<u32>> {
        let meta = sc.tree.meta.view(0, &[2])?.to_u32()?;
        let tree_len = (meta[0] as usize).min(VERIFY);
        if tree_len < 2 {
            sc.tree.host = None;
            return Ok(vec![]);
        }
        let tokens = sc.tree.tokens.view(0, &[tree_len])?.to_u32()?;
        let parents = sc.tree.parents.view(0, &[tree_len])?.to_u32()?;
        // Expose the primary top-1 chain from root so CopyDrafter only overrides
        // the tree on genuinely longer verbatim streaks; `verify_tree` uses `sc.tree.host`.
        let mut primary = Vec::new();
        let mut cur = 0usize;
        while let Some(child) = (1..tree_len).find(|&c| parents[c] as usize == cur) {
            primary.push(tokens[child]);
            cur = child;
        }
        sc.tree.host = Some(DraftTree { tokens, parents });
        Ok(primary)
    }

    fn collect_assistant(&self, sc: &mut Scratch, n: usize) -> Result<Vec<u32>> {
        let gate = VerifyCost::DEFAULT.gate(self.draft_gate, self.draft.as_ref());
        Proposals::new(&sc.proposals, &sc.probs).stage(n, gate, &mut sc.sampling.staged)
    }

    /// For an in-flight verification the GPU selects the anchor and writes
    /// its absolute position. Only the verifier writes the target KV rings.
    #[allow(clippy::too_many_arguments)]
    fn encode_assistant<'a>(
        &self,
        ctx: &'a MetalContext,
        s: &State,
        sc: &Scratch,
        n: usize,
        params: &SamplingParams,
        first: Option<u32>,
        rows: usize,
    ) -> Result<crate::metal::EncodedPass<'a>> {
        use crate::kernels::spec::{SLOT_ACCEPTED, ctrl_word, slot_pos, spec_accept};
        let d = self.draft.as_ref().context("missing Glimmer assistant")?;
        let state = s.draft.as_ref().context("missing assistant state")?;
        let ds = sc.draft.as_ref().context("missing assistant scratch")?;
        let p = ctx.begin_concurrent()?;
        p.set_short();
        let word;
        let base = if let Some(token) = first {
            let mut ids = [d.config.mask_token_id; VERIFY];
            ids[0] = token;
            ds.block_ids
                .view(0, &[VERIFY])?
                .write_bytes(bytemuck::cast_slice(&ids))?;
            Pos::host(s.pos)
        } else {
            let draws = sc.draws.view(0, &[rows])?;
            let ids = sc.tokens.view(0, &[rows])?;
            let ctrl = &sc.draft_ctrl;
            spec_accept(ctx, &p, &draws, &ids, ctrl, s.pos, 1, 1)?;
            p.level_barrier(&[ctrl])?;
            let accepted = ctrl_word(ctrl, SLOT_ACCEPTED)?;
            word = ctrl_word(ctrl, slot_pos(0))?;
            df::fill_block_ids_u32(
                ctx,
                &p,
                Some(&draws),
                &ds.block_ids,
                crate::kernels::Arg::Gpu(&accepted),
                d.config.mask_token_id,
                VERIFY,
            )?;
            p.level_barrier(&[&ds.block_ids])?;
            Pos::gpu(&word, s.pos + 1, s.pos + rows)
        };
        gemma4::embed(ctx, &p, &self.embed, &ds.block_ids, &sc.x, VERIFY, 1.)?;
        p.memory_barrier()?;
        // The assistant consumes raw embeddings before the target RMS norm.
        glm53::to_bf16(ctx, &p, &sc.x, &ds.x, VERIFY * H)?;
        p.memory_barrier()?;
        let pred =
            d.encode_draft_block_body(ctx, &p, state, ds, base, 0, n, &sc.dequant)?;
        df::cast_bf16_to_f32(ctx, &p, &pred, &sc.x, n * H)?;
        p.memory_barrier()?;
        let logits = ds.pred_logits.view(0, &[n * VOCAB])?;
        glm53::GemvMode::WideVerify.sets_chunked(
            ctx,
            &p,
            &[(&self.output, &logits)],
            &sc.x,
            n,
        )?;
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
            &sc.sampling.dists,
            &sc.dequant,
        )?;
        p.end()
    }

    /// Runtime escape hatch for batched DFlash2 drafting (`LILY_BATCH_DFLASH2=0`
    /// falls back to per-session `draft_initial`).
    fn batch_dflash2_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var_os("LILY_BATCH_DFLASH2").is_none_or(|v| v != "0")
        })
    }

    /// Run DFlash2 for `2..=DEFAULT_MAX_BATCH` concurrent sessions in one shared
    /// GPU pass: one weight read for all 5 assistant layers (`batch * 16` rows)
    /// and one weight read for `lm_head` (`sum(n_i) <= 15` rows).
    pub(super) fn draft_batch_assistant(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        requests: &mut [crate::engine::DraftRequest<'_, State>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        #[cfg(target_os = "linux")]
        {
            sc.tree.host = None;
        }
        if !Self::batch_dflash2_enabled() || requests.len() < 2 {
            return Ok(None);
        }
        let Some(d) = self.draft.as_ref() else {
            return Ok(None);
        };
        let max_batch = match sc.draft.as_ref() {
            Some(ds) => ds.max_batch,
            None => return Ok(None),
        };
        if requests.len() > max_batch {
            return Ok(None);
        }

        // Compute clipped draft counts and verify total predictions fit in one
        // shared lm_head + proposals buffer (`<= VERIFY - 1 = 15`).
        let mut counts = Vec::with_capacity(requests.len());
        let mut active: Vec<usize> = Vec::with_capacity(requests.len());
        let mut total_pred = 0usize;
        for (idx, req) in requests.iter().enumerate() {
            let n = req
                .drafts
                .min(self.max_drafts())
                .min(self.context.saturating_sub(req.state.pos + 1));
            if n > 0 {
                ensure!((req.first as usize) < VOCAB, "invalid Glimmer anchor");
                if req.state.draft.is_none() {
                    return Ok(None);
                }
                active.push(idx);
                total_pred += n;
            }
            counts.push(n);
        }
        if active.len() < 2 || total_pred >= VERIFY {
            return Ok(None);
        }

        for &idx in &active {
            crate::engine::rows::ensure_slot(
                self,
                ctx,
                sc,
                crate::engine::CountsSlot::Batch(requests[idx].slot),
            )?;
            sc.sessions[requests[idx].slot].staged.clear();
        }
        for (idx, req) in requests.iter().enumerate() {
            if counts[idx] == 0 {
                crate::engine::rows::ensure_slot(
                    self,
                    ctx,
                    sc,
                    crate::engine::CountsSlot::Batch(req.slot),
                )?;
                sc.sessions[req.slot].staged.clear();
            }
        }

        let ds = sc.draft.as_ref().context("missing assistant scratch")?;
        let batch = active.len();
        let total_block_rows = batch * VERIFY;

        // Pack `[anchor_bi, mask, ..., mask]` for every active session.
        let mut ids = vec![d.config.mask_token_id; total_block_rows];
        for (bi, &idx) in active.iter().enumerate() {
            ids[bi * VERIFY] = requests[idx].first;
        }
        ds.block_ids
            .view(0, &[total_block_rows])?
            .write_bytes(bytemuck::cast_slice(&ids))?;

        let state_pos: Vec<(&crate::dflash2::DFlash2State, usize)> = active
            .iter()
            .map(|&idx| {
                let s = &requests[idx].state;
                (s.draft.as_ref().expect("checked above"), s.pos)
            })
            .collect();

        let p = ctx.begin_concurrent()?;
        p.set_short();
        gemma4::embed(
            ctx,
            &p,
            &self.embed,
            &ds.block_ids.view(0, &[total_block_rows])?,
            &sc.x,
            total_block_rows,
            1.,
        )?;
        p.memory_barrier()?;
        glm53::to_bf16(ctx, &p, &sc.x, &ds.x, total_block_rows * H)?;
        p.memory_barrier()?;

        let all_norm = d.encode_draft_block_body_batch(
            ctx,
            &p,
            &state_pos,
            ds,
            0,
            &sc.dequant,
        )?;

        // Gather each active session's prediction rows into contiguous F32 `sc.x`.
        let mut pred_offs = Vec::with_capacity(batch);
        let mut off = 0usize;
        for (bi, &idx) in active.iter().enumerate() {
            let n = counts[idx];
            pred_offs.push(off);
            let pred_bi = all_norm.view((bi * VERIFY + 1) * H, &[n, H])?;
            let x_dst = sc.x.view(off * H, &[n * H])?;
            df::cast_bf16_to_f32(ctx, &p, &pred_bi, &x_dst, n * H)?;
            off += n;
        }
        p.memory_barrier()?;

        // Project all `total_pred` rows through `lm_head` in ONE shared weight read.
        let all_logits = ds.pred_logits.view(0, &[total_pred * VOCAB])?;
        glm53::GemvMode::WideVerify.sets_chunked(
            ctx,
            &p,
            &[(&self.output, &all_logits)],
            &sc.x,
            total_pred,
        )?;

        // Run selector tail per session directly into each session's `DraftDists`.
        for (bi, &idx) in active.iter().enumerate() {
            let n = counts[idx];
            let pred_off = pred_offs[bi];
            let req = &requests[idx];
            let state = req.state.draft.as_ref().expect("checked above");
            let pred_bi = all_norm.view((bi * VERIFY + 1) * H, &[n, H])?;
            let logits_bi = ds.pred_logits.view(pred_off * VOCAB, &[n * VOCAB])?;
            let blk_ids_bi = ds.block_ids.view(bi * VERIFY, &[VERIFY])?;
            let out_tok = sc.proposals.view(pred_off, &[n])?;
            let out_prob = sc.probs.view(pred_off, &[n])?;
            d.encode_draft_block_tail(
                ctx,
                &p,
                ds,
                &pred_bi,
                &logits_bi,
                df::TopkLayout::Full,
                &blk_ids_bi,
                n,
                &req.params,
                state.next_rng_step(n),
                &out_tok,
                &out_prob,
                &sc.sessions[req.slot].dists,
                &sc.dequant,
            )?;
            if bi + 1 < batch {
                p.memory_barrier()?;
            }
        }
        p.end()?.commit()?.wait()?;

        let gate = VerifyCost::DEFAULT.gate(self.draft_gate, self.draft.as_ref());
        let mut results = vec![Vec::new(); requests.len()];
        for (bi, &idx) in active.iter().enumerate() {
            let n = counts[idx];
            let pred_off = pred_offs[bi];
            let slot = requests[idx].slot;
            let prop_v = sc.proposals.view(pred_off, &[n])?;
            let prob_v = sc.probs.view(pred_off, &[n])?;
            results[idx] = Proposals::new(&prop_v, &prob_v).stage(
                n,
                gate,
                &mut sc.sessions[slot].staged,
            )?;
        }
        Ok(Some(results))
    }
}
