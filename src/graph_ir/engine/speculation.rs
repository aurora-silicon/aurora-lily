//! Speculative drafting, verification, tree speculation, and rollback hooks for
//! [`GraphModel`].

use anyhow::{Result, bail};

use crate::engine::{DecodeStateApi, Speculation, TreeOutcome};
use crate::kernels::sample::SamplingParams;
use crate::metal::{MetalContext, PendingPass};

use super::{
    GraphBackend, GraphModel, GraphScratch, GraphScratchInner, GraphState,
    GraphStateInner,
};

/// Loaded executors choose their proposal limits and opt in to optional
/// replay protocols. Keep these queries lazy: some inspect the live drafter.
pub(in crate::graph_ir) trait DraftPolicy {
    fn max_copy_drafts(&self) -> usize;
    fn supports_sampled_copy(&self) -> bool;

    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        None
    }

    fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        2
    }

    fn serial_draft_ramp(&self) -> bool {
        false
    }

    fn can_trim_drafts(&self, _drafts: usize) -> bool {
        false
    }

    fn verifies_plain_steps(&self) -> bool {
        false
    }

    fn supports_speculation_turns(&self) -> bool {
        false
    }

    fn has_neural_batch_drafter(&self) -> bool {
        false
    }
}

impl GraphModel {
    /// Verify the last (not yet fed) prompt token and then up to `budget`
    /// greedy speech tokens. This uses the same device-side script guard for
    /// both verifier rows. The returned tokens include the stop ID, but the
    /// callback sees only non-stop tokens and returns false to end early.
    ///
    /// Call after `prefill_until_media` of all but the last prompt token.
    /// Temperature sampling still belongs to the normal SALM sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn speculate_transcribe(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        last: u32,
        budget: usize,
        stop: u32,
        banned: &[usize],
        on_token: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<(Vec<u32>, crate::generate::Speculated)> {
        let GraphBackend::Generic(graph) = &self.backend else {
            bail!("Transcribe requires the generic decoder");
        };
        let GraphScratchInner::Generic(sc) = &mut scratch.inner else {
            bail!("Transcribe scratch mismatch");
        };
        anyhow::ensure!(
            graph.has_nemotron_mtp() && graph.max_drafts() == 1,
            "load Transcribe with native single-token MTP first"
        );
        anyhow::ensure!(
            budget > 0 && budget <= self.max_seq.saturating_sub(state.pos()),
            "Transcribe budget does not fit the remaining context"
        );
        let vocab = graph.spec.dims.vocab_size;
        anyhow::ensure!(
            (stop as usize) < vocab && !banned.contains(&(stop as usize)),
            "invalid or banned Transcribe stop token"
        );
        sc.spec.get_mut().transcribe_mask = if banned.is_empty() {
            None
        } else {
            let mut mask = vec![0.0; vocab];
            for &id in banned {
                anyhow::ensure!(id < vocab, "invalid banned token {id}");
                mask[id] = f32::NEG_INFINITY;
            }
            Some(crate::tensor::Tensor::from_f32(ctx, &mask, &[vocab])?)
        };
        // Treat the unfed suffix ID as the first pending draw. It is not
        // speech output; the first verifier row predicts the first such ID.
        let mut tokens = vec![last];
        // A callback error would escape the generic loop before it finishes
        // the in-flight verification. Stop normally so it rolls back rejected
        // rows and catches up the draft cache, then propagate the error.
        let mut callback_error = None;
        let result = crate::generate::speculate(
            ctx,
            self,
            state,
            scratch,
            &SamplingParams::greedy(),
            1,
            budget + 1,
            &mut tokens,
            &|id| id == stop,
            &mut |id| match on_token(id) {
                Ok(keep_going) => Ok(keep_going),
                Err(err) => {
                    callback_error = Some(err);
                    Ok(false)
                }
            },
        );
        if let GraphScratchInner::Generic(sc) = &mut scratch.inner {
            sc.spec.get_mut().transcribe_mask = None;
        }
        let stats = result?;
        if let Some(err) = callback_error {
            return Err(err);
        }
        tokens.remove(0);
        Ok((tokens, stats))
    }
}

impl Speculation for GraphModel {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        dispatch_backend!(&mut self.backend, |exec| exec.calibration_head())
    }

    fn default_mtp_drafts(&self, ctx: &MetalContext) -> usize {
        dispatch_backend!(&self.backend, |exec| exec.default_mtp_drafts(ctx))
    }

    fn serial_draft_ramp(&self) -> bool {
        dispatch_backend!(&self.backend, |exec| exec.serial_draft_ramp())
    }

    fn max_drafts(&self) -> usize {
        dispatch_backend!(&self.backend, |exec| exec.max_drafts())
    }

    fn max_copy_drafts(&self) -> usize {
        dispatch_backend!(&self.backend, |exec| exec.max_copy_drafts())
    }

    fn can_trim_drafts(&self, drafts: usize) -> bool {
        dispatch_backend!(&self.backend, |exec| exec.can_trim_drafts(drafts))
    }

    fn supports_sampled_copy(&self) -> bool {
        dispatch_backend!(&self.backend, |exec| exec.supports_sampled_copy())
    }

    fn verifies_plain_steps(&self) -> bool {
        dispatch_backend!(&self.backend, |exec| exec.verifies_plain_steps())
    }

    fn self_gating_drafts(&self, state: &GraphState, drafts: usize) -> bool {
        match (&self.backend, &state.inner) {
            (GraphBackend::Generic(graph), GraphStateInner::Generic(gs)) => {
                graph.self_gating_drafts(&gs.spec, drafts)
            }
            (GraphBackend::Glimmer(exec), GraphStateInner::Glimmer(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            (GraphBackend::Glm53(exec), GraphStateInner::Glm53(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            (GraphBackend::Inkling2(exec), GraphStateInner::Inkling2(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphStateInner::Mistral5(st)) => {
                exec.self_gating_drafts(st, drafts)
            }
            _ => false,
        }
    }

    fn observe_spec_step(
        &self,
        state: &mut GraphState,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        match (&self.backend, &mut state.inner) {
            (GraphBackend::Generic(_), GraphStateInner::Generic(gs)) => {
                let verified = if gs.spec.last_verified_dflash2() {
                    crate::spec::control::DrafterKind::DFlash2
                } else {
                    crate::spec::control::DrafterKind::Mtp
                };
                let pos = gs.core.pos();
                if let Some(hybrid) = gs.spec.hybrid_mut() {
                    hybrid.observe(
                        pos, verified, max_drafts, proposed, accepted, step_ms,
                        from_copy,
                    );
                }
            }
            (GraphBackend::Glm53(exec), GraphStateInner::Glm53(st)) => {
                exec.observe_spec_step(
                    st, max_drafts, proposed, accepted, step_ms, from_copy,
                );
            }
            (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) => {
                exec.observe_spec_step(
                    st, max_drafts, proposed, accepted, step_ms, from_copy,
                );
            }
            (GraphBackend::Inkling2(exec), GraphStateInner::Inkling2(st)) => {
                exec.observe_spec_step(
                    st, max_drafts, proposed, accepted, step_ms, from_copy,
                );
            }
            _ => {}
        }
    }

    fn reset_draft_rng(&self, state: &mut GraphState) {
        match (&self.backend, &mut state.inner) {
            (GraphBackend::Generic(_), GraphStateInner::Generic(gs)) => {
                gs.spec.reset_rng();
            }
            (GraphBackend::Glimmer(exec), GraphStateInner::Glimmer(st)) => {
                exec.reset_draft_rng(st);
            }
            (GraphBackend::Glm53(exec), GraphStateInner::Glm53(st)) => {
                exec.reset_draft_rng(st);
            }
            (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) => {
                exec.reset_draft_rng(st);
            }
            (GraphBackend::Inkling2(exec), GraphStateInner::Inkling2(st)) => {
                exec.reset_draft_rng(st);
            }
            _ => {}
        }
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic(sc)) => {
                graph.set_copy_draft_dists(sc.spec.get_mut(), drafts)
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                exec.set_copy_draft_dists(batch, drafts)
            }
            (GraphBackend::Glm53(exec), GraphScratchInner::Glm53(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            (GraphBackend::Inkling2(_), _) => {
                bail!("inkling2 graph_ir does not support sampled ContextCopy drafts")
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                exec.set_copy_draft_dists(&mut b.scratch, drafts)
            }
            _ => bail!("graph_ir backend/scratch mismatch during set_copy_draft_dists"),
        }
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        if let (
            GraphBackend::Generic(_),
            GraphStateInner::Generic(st),
            GraphScratchInner::Generic(_),
        ) = (&self.backend, &state.inner, &scratch.inner)
        {
            let need = st.core.pos().saturating_add(1 + drafts).min(self.max_seq);
            state.ensure_capacity(ctx, need)?;
        }
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic(st),
                GraphScratchInner::Generic(sc),
            ) => {
                let exec = sc.exec.get_mut();
                exec.ensure_splits(ctx, graph, st.core.capacity())?;
                graph.draft_initial_with_exec(
                    ctx,
                    exec,
                    &sc.core.sampler,
                    &mut st.spec,
                    sc.spec.get_mut(),
                    st.core.pos(),
                    self.max_seq,
                    first,
                    drafts,
                    params,
                    step0,
                )
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => exec.draft_initial(ctx, st, batch, first, drafts, params, step0),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => exec.draft_initial(
                ctx,
                st,
                &mut b.scratch,
                first,
                drafts,
                params,
                step0,
            ),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => exec.draft_initial(ctx, st, b, first, drafts, params, step0),
            _ => bail!("graph_ir backend/state/scratch mismatch during draft_initial"),
        }
    }

    fn draft_initial_tree(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        #[cfg(target_os = "linux")]
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => {
                return exec
                    .draft_initial_tree(ctx, st, batch, first, drafts, params, step0);
            }
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(batch),
            ) => {
                return exec
                    .draft_initial_tree(ctx, st, batch, first, drafts, params, step0);
            }
            _ => {}
        }
        self.draft_initial(ctx, state, scratch, first, drafts, params, step0)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        if let (
            GraphBackend::Generic(graph),
            GraphStateInner::Generic(st),
            GraphScratchInner::Generic(_),
        ) = (&self.backend, &state.inner, &scratch.inner)
            && drafts.len() <= graph.max_copy_drafts()
        {
            let need =
                st.core.pos().saturating_add(1 + drafts.len() + 1).min(self.max_seq);
            state.ensure_capacity(ctx, need)?;
        }
        #[cfg(target_os = "linux")]
        if let (GraphBackend::Qwen4Exp(exec), GraphStateInner::Qwen4Exp(st)) =
            (&self.backend, &mut state.inner)
        {
            exec.flush_tree_before_linear(st);
        }
        dispatch_triple!(
            &self.backend,
            &mut state.inner,
            &mut scratch.inner,
            generic: |graph, st, sc| {
                let exec = sc.exec.get_mut();
                exec.ensure_splits(ctx, graph, st.core.capacity())?;
                graph.verify(
                    ctx,
                    &mut st.core,
                    self.max_seq,
                    exec,
                    &sc.core.batch_logits,
                    &sc.core.sampler,
                    &mut st.spec,
                    sc.spec.get_mut(),
                    pending,
                    drafts,
                    params,
                    step0,
                    next_drafts,
                )
            },
            other: |exec, st, b| {
                exec.verify(ctx, st, b, pending, drafts, params, step0, next_drafts)
            },
            mismatch: "graph_ir backend/state/scratch mismatch during verify"
        )
    }

    fn verify_tree<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<Option<(TreeOutcome, PendingPass<'a>)>> {
        #[cfg(target_os = "linux")]
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => {
                return exec.verify_tree(
                    ctx,
                    st,
                    batch,
                    pending,
                    drafts,
                    params,
                    step0,
                    next_drafts,
                );
            }
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(batch),
            ) => {
                return exec.verify_tree(
                    ctx,
                    st,
                    batch,
                    pending,
                    drafts,
                    params,
                    step0,
                    next_drafts,
                );
            }
            _ => {}
        }
        let _ = (ctx, state, scratch, pending, drafts, params, step0, next_drafts);
        Ok(None)
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        #[cfg(target_os = "linux")]
        if let (
            GraphBackend::Qwen4Exp(exec),
            GraphStateInner::Qwen4Exp(st),
            GraphScratchInner::Qwen4Exp(b),
        ) = (&self.backend, &mut state.inner, &mut scratch.inner)
            && exec.has_pending_tree_spec(st)
        {
            return exec.finish_tree_speculation(ctx, st, b, accepted, propose, draft);
        }
        dispatch_triple!(
            &self.backend,
            &mut state.inner,
            &mut scratch.inner,
            generic: |graph, st, sc| {
                let exec = sc.exec.get_mut();
                exec.ensure_splits(ctx, graph, st.core.capacity())?;
                graph.finish_speculation_with_exec(
                    ctx,
                    &mut st.core,
                    self.max_seq,
                    exec,
                    &sc.core.sampler,
                    &mut st.spec,
                    sc.spec.get_mut(),
                    accepted,
                    propose,
                    draft,
                )
            },
            other: |exec, st, b| {
                exec.finish_speculation(ctx, st, b, accepted, propose, draft)
            },
            mismatch: "graph_ir backend/state/scratch mismatch during finish_speculation"
        )
    }

    fn flush_deferred_gdn(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
    ) -> Result<()> {
        if let (
            GraphBackend::Qwen4Exp(exec),
            GraphStateInner::Qwen4Exp(st),
            GraphScratchInner::Qwen4Exp(b),
        ) = (&self.backend, &mut state.inner, &mut scratch.inner)
        {
            #[cfg(target_os = "linux")]
            exec.flush_tree_deferred_gdn(ctx, st, b)?;
            exec.flush_deferred_gdn(ctx, st, b)?;
        }
        Ok(())
    }
}
