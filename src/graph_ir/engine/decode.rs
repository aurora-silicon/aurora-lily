//! Single-token decode paths (pipelined GPU and adaptive host-assisted) for
//! [`GraphModel`].

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::{DecodeStateApi, Draw, LanguageModel};
use crate::graph_ir::runner::{LogitsMode, SessionRun};
use crate::kernels::sample::sample_f32;
use crate::metal::{EncodedPass, MetalContext, PendingPass};

use super::{
    GraphBackend, GraphModel, GraphScratch, GraphScratchInner, GraphState,
    GraphStateInner,
};

impl GraphModel {
    pub(super) fn run_adaptive_decode_step_impl<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &GraphScratch,
        (slot_in, slot_out): (usize, usize),
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let vocab = self.vocab_size();
        ensure!((token as usize) < vocab, "token id {token} out of vocab {vocab}");
        ensure!(slot_out < 2, "invalid draw slot {slot_out}");
        match (&self.backend, &scratch.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic(gsc)) => {
                let core = &gsc.core;
                let exec = &gsc.exec;
                let next = state.pos() + 1;
                state.ensure_capacity(ctx, next)?;
                let GraphStateInner::Generic(gst) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                gst.spec.note_input(gst.core.pos(), &[token]);
                exec.borrow_mut().ensure_splits(ctx, graph, gst.core.capacity())?;
                let exec_ref = exec.borrow();
                let logits_view = core.logits.view(0, &[1, vocab])?;
                let mut pass = None;
                graph.forward_chunk_pass(
                    ctx,
                    &mut gst.core,
                    &exec_ref,
                    &logits_view,
                    &[token],
                    true,
                    &mut pass,
                    None,
                )?;
                let p = match pass {
                    Some(p) => p,
                    None => ctx.begin_concurrent()?,
                };
                sample_f32(
                    ctx,
                    &p,
                    &core.logits,
                    &core.sampler,
                    draw.params,
                    draw.step,
                    &core.next_token.view(slot_out, &[1])?,
                )?;
                Ok(Some(p.commit()?))
            }
            (GraphBackend::Gemma4(_), _) => {
                bail!("gemma4 graph_ir uses pipelined GPU decode (encode_decode_step)")
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let GraphStateInner::Glimmer(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                exec.decode_step(ctx, st, batch.scratch(), token)?;
                let p = ctx.begin_concurrent()?;
                sample_f32(
                    ctx,
                    &p,
                    batch.scratch().logits(),
                    batch.sampler(),
                    draw.params,
                    draw.step,
                    &batch.scratch().next_token().view(slot_out, &[1])?,
                )?;
                Ok(Some(p.commit()?))
            }
            (GraphBackend::Glm53(_), _) => {
                bail!("glm53 graph_ir uses pipelined GPU decode (encode_decode_step)")
            }
            (GraphBackend::Ds4(_), _) => {
                bail!(
                    "deepseek4 graph_ir uses pipelined GPU decode (encode_decode_step)"
                )
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let GraphStateInner::Qwen4Exp(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                exec.run_adaptive_decode_step(
                    ctx, st, b, slot_in, slot_out, token, draw,
                )
            }
            (GraphBackend::Inkling2(_), _) => {
                bail!(
                    "inkling2 graph_ir uses pipelined GPU decode (encode_decode_step)"
                )
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                let GraphStateInner::Mistral5(st) = &mut state.inner else {
                    bail!("graph_ir backend/state/scratch mismatch during decode step");
                };
                let input = b.core.batch_tokens.view(0, &[1])?;
                input.write_bytes(bytemuck::cast_slice(&[token]))?;
                st.ensure_capacity(ctx, st.position() + 1)?;
                let p = exec.encode_decode_pass(ctx, st, b, &input, &b.core.logits)?;
                sample_f32(
                    ctx,
                    &p,
                    &b.core.logits,
                    &b.core.sampler,
                    draw.params,
                    draw.step,
                    &b.core.next_token.view(slot_out, &[1])?,
                )?;
                let pending = p.commit()?;
                st.advance(1);
                Ok(Some(pending))
            }
            _ => bail!("graph_ir backend/state/scratch mismatch during decode step"),
        }
    }
}

pub(super) fn prepare_step_inputs(
    model: &GraphModel,
    state: &mut GraphState,
    scratch: &GraphScratch,
    token: u32,
) -> Result<()> {
    let vocab = model.vocab_size();
    ensure!((token as usize) < vocab, "token id {token} out of vocab {vocab}");
    match (&model.backend, &mut state.inner, &scratch.inner) {
        (
            GraphBackend::Generic(_),
            GraphStateInner::Generic(gst),
            GraphScratchInner::Generic(_),
        ) => {
            gst.spec.note_input(gst.core.pos(), &[token]);
        }
        (
            GraphBackend::Qwen4Exp(exec),
            GraphStateInner::Qwen4Exp(st),
            GraphScratchInner::Qwen4Exp(b),
        ) => {
            exec.prepare_step_inputs(st, &b.scratch, token)?;
        }
        (GraphBackend::Qwen4Exp(_), _, _) => {
            bail!("graph_ir backend/state/scratch mismatch in prepare_step_inputs");
        }
        (GraphBackend::Inkling2(exec), _, GraphScratchInner::Inkling2(b)) => {
            exec.prepare_step_inputs(&b.scratch, token)?;
        }
        (GraphBackend::Inkling2(_), _, _) => {
            bail!("graph_ir backend/state/scratch mismatch in prepare_step_inputs");
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn encode_decode_step<'a>(
    model: &GraphModel,
    ctx: &'a MetalContext,
    state: &GraphState,
    scratch: &GraphScratch,
    slot_in: usize,
    slot_out: usize,
    draw: Draw<'_>,
) -> Result<EncodedPass<'a>> {
    ensure!(
        model.gpu_decode,
        "graph_ir uses adaptive single-step decode (run_adaptive_decode_step)"
    );
    ensure!(state.pos() < state.capacity(), "decode step past state capacity");
    ensure!(slot_in < 2 && slot_out < 2, "invalid draw slot");
    macro_rules! decode_standalone {
        ($exec:expr, $st:expr, $b:expr, $method:ident, $sc:expr) => {{
            let tok_in = $b.core.next_token.view(slot_in, &[1])?;
            let tok_out = $b.core.next_token.view(slot_out, &[1])?;
            let p = $exec.$method(ctx, $st, $sc, &tok_in, &$b.core.logits)?;
            sample_f32(
                ctx,
                &p,
                &$b.core.logits,
                &$b.core.sampler,
                draw.params,
                draw.step,
                &tok_out,
            )?;
            p.end()
        }};
    }
    match (&model.backend, &state.inner, &scratch.inner) {
        (
            GraphBackend::Generic(graph),
            GraphStateInner::Generic(gst),
            GraphScratchInner::Generic(gsc),
        ) => {
            let st = &gst.core;
            let st_spec = &gst.spec;
            let core = &gsc.core;
            let exec = &gsc.exec;
            let spec = &gsc.spec;
            exec.borrow_mut().ensure_splits(ctx, graph, st.capacity())?;
            let vocab = model.vocab_size();
            let tok_in = core.next_token.view(slot_in, &[1])?;
            let tok_out = core.next_token.view(slot_out, &[1])?;
            let logits_view = core.logits.view(0, &[1, vocab])?;
            let run = SessionRun { state: st, pos: st.pos(), len: 1 };
            let spec_sc = spec.borrow();
            let df_aux = spec_sc.dflash2_aux_verify().map(|t| (t, 0usize, 1));
            let mut pass = Some(ctx.begin_concurrent()?);
            graph.forward_layout_pass_with_spec(
                ctx,
                &mut pass,
                None,
                &[run],
                &exec.borrow(),
                Some(&tok_in),
                None,
                &logits_view,
                LogitsMode::Last,
                None,
                df_aux,
                None,
            )?;
            let p = pass.context("GPU decode pass unexpectedly flushed")?;
            if graph.has_dflash2() {
                graph.materialize_dflash2_verify(
                    ctx,
                    &p,
                    st_spec,
                    &spec_sc,
                    st.pos(),
                    1,
                )?;
            }
            sample_f32(
                ctx,
                &p,
                &core.logits,
                &core.sampler,
                draw.params,
                draw.step,
                &tok_out,
            )?;
            p.end()
        }
        (
            GraphBackend::Gemma4(exec),
            GraphStateInner::Gemma4(st),
            GraphScratchInner::Gemma4(b),
        ) => decode_standalone!(exec, st, b, encode_decode_pass, b),
        (
            GraphBackend::Glimmer(exec),
            GraphStateInner::Glimmer(st),
            GraphScratchInner::Glimmer(batch),
        ) => decode_standalone!(
            exec,
            st,
            batch,
            encode_decode_step_pass,
            batch.scratch()
        ),
        (
            GraphBackend::Glm53(exec),
            GraphStateInner::Glm53(st),
            GraphScratchInner::Glm53(b),
        ) => decode_standalone!(exec, st, b, encode_decode_pass, &b.scratch),
        (
            GraphBackend::Ds4(exec),
            GraphStateInner::Ds4(st),
            GraphScratchInner::Ds4(b),
        ) => decode_standalone!(exec, st, b, encode_decode_pass, b),
        (
            GraphBackend::Qwen4Exp(exec),
            GraphStateInner::Qwen4Exp(st),
            GraphScratchInner::Qwen4Exp(b),
        ) => {
            let tok_in = b.core.next_token.view(slot_in, &[1])?;
            let tok_out = b.core.next_token.view(slot_out, &[1])?;
            let p =
                exec.encode_decode_pass(ctx, st, &b.scratch, &tok_in, &b.core.logits)?;
            sample_f32(
                ctx,
                &p,
                &b.core.logits,
                &b.core.sampler,
                draw.params,
                draw.step,
                &tok_out,
            )?;
            b.scratch.sync.signal_done(&p)?;
            p.end()
        }
        (
            GraphBackend::Inkling2(exec),
            GraphStateInner::Inkling2(st),
            GraphScratchInner::Inkling2(b),
        ) => decode_standalone!(exec, st, b, encode_decode_pass, b),
        #[cfg(target_os = "linux")]
        (
            GraphBackend::Mistral5(exec),
            GraphStateInner::Mistral5(st),
            GraphScratchInner::Mistral5(b),
        ) => decode_standalone!(exec, st, b, encode_decode_pass, b),
        _ => bail!("graph_ir backend/state/scratch mismatch during decode step"),
    }
}
