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

impl Speculation for GraphModel {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        match &mut self.backend {
            GraphBackend::Generic(graph) => graph.dflash2_weights_mut(),
            GraphBackend::Glimmer(exec) => exec.calibration_head(),
            GraphBackend::Glm53(exec) => exec.calibration_head(),
            GraphBackend::Qwen4Exp(exec) => exec.calibration_head(),
            GraphBackend::Inkling2(exec) => exec.calibration_head(),
            _ => None,
        }
    }

    fn default_mtp_drafts(&self, ctx: &MetalContext) -> usize {
        match &self.backend {
            GraphBackend::Glimmer(exec) => exec.default_mtp_drafts(ctx),
            #[cfg(target_os = "linux")]
            GraphBackend::Qwen4Exp(exec) => exec.default_mtp_drafts(ctx),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.default_mtp_drafts(ctx),
            _ => 2,
        }
    }

    fn serial_draft_ramp(&self) -> bool {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.serial_draft_ramp(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.serial_draft_ramp(),
            _ => false,
        }
    }

    fn max_drafts(&self) -> usize {
        dispatch_backend!(&self.backend, |exec| exec.max_drafts())
    }

    fn max_copy_drafts(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.max_copy_drafts(),
            GraphBackend::Gemma4(exec) => exec.max_copy_drafts(),
            GraphBackend::Glimmer(exec) => exec.max_copy_drafts(),
            GraphBackend::Glm53(exec) => exec.max_copy_drafts(),
            GraphBackend::Ds4(exec) => exec.max_copy_drafts(),
            GraphBackend::Qwen4Exp(exec) => exec.max_copy_drafts(),
            GraphBackend::Inkling2(exec) => exec.max_drafts(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.max_copy_drafts(),
        }
    }

    fn can_trim_drafts(&self, drafts: usize) -> bool {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.can_trim_drafts(drafts),
            GraphBackend::Ds4(exec) => exec.can_trim_drafts(drafts),
            GraphBackend::Qwen4Exp(exec) => exec.can_trim_drafts(drafts),
            _ => false,
        }
    }

    fn supports_sampled_copy(&self) -> bool {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.supports_sampled_copy(),
            GraphBackend::Gemma4(exec) => exec.supports_sampled_copy(),
            GraphBackend::Glimmer(exec) => exec.supports_sampled_copy(),
            GraphBackend::Glm53(exec) => exec.supports_sampled_copy(),
            GraphBackend::Ds4(exec) => exec.supports_sampled_copy(),
            GraphBackend::Qwen4Exp(exec) => exec.supports_sampled_copy(),
            GraphBackend::Inkling2(_) => false,
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.supports_sampled_copy(),
        }
    }

    fn verifies_plain_steps(&self) -> bool {
        match &self.backend {
            GraphBackend::Glimmer(exec) => exec.verifies_plain_steps(),
            GraphBackend::Inkling2(exec) => exec.verifies_plain_steps(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.verifies_plain_steps(),
            _ => false,
        }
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
