//! Continuous batching, parking, multi-request verification, and sampler-slot
//! scheduling for [`GraphModel`].

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::{
    BatchRow, CountsSlot, DecodeStateApi, DraftRequest, Draw, LanguageModel,
    RowsInFlight, RowsStepTiming, Scheduling, VerifyBlock, rows,
};
use crate::graph_ir::deepseek4_exec::Ds4GraphState;
use crate::graph_ir::gemma4_exec::Gemma4GraphState;
use crate::graph_ir::glimmer_exec::GlimmerGraphState;
#[cfg(target_os = "linux")]
use crate::graph_ir::mistral5_exec::Mistral5GraphState;
use crate::graph_ir::qwen4exp_exec::Qwen4ExpGraphState;
use crate::graph_ir::runner::{LogitsMode, SessionRun};
use crate::kernels::sample::{SamplerScratch, sample_f32};
use crate::metal::{ComputePass, EncodedPass, MetalContext, PendingPass};
use crate::tensor::Tensor;

use super::{
    GraphBackend, GraphModel, GraphScratch, GraphScratchInner, GraphState,
    GraphStateInner,
};

impl rows::BatchScratch for GraphScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(self.core())
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(self.core(), slot)
    }
}

impl rows::DeviceGraph for GraphModel {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &GraphScratch,
        layout: rows::Layout<'_, GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        macro_rules! collect_runs {
            ($V:ident, |$st:ident, $r:ident| $item:expr) => {{
                let mut runs = Vec::new();
                for $r in layout.runs() {
                    let GraphStateInner::$V(boxed) = &$r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    let $st = &**boxed;
                    runs.push($item);
                }
                runs
            }};
        }
        match (&self.backend, &sc.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic(gsc)) => {
                let core = &gsc.core;
                let exec = &gsc.exec;
                let spec = &gsc.spec;
                let mut runs = Vec::new();
                let mut max_cap = 1usize;
                for r in layout.runs() {
                    let GraphStateInner::Generic(gst) = &r.state.inner else {
                        bail!("graph_ir encode_batch state backend mismatch");
                    };
                    max_cap = max_cap.max(gst.core.capacity());
                    runs.push(SessionRun {
                        state: &gst.core,
                        pos: gst.core.pos(),
                        len: r.len,
                    });
                }
                exec.borrow_mut().ensure_splits(ctx, graph, max_cap)?;
                let spec_sc = spec.borrow();
                let df_aux =
                    spec_sc.dflash2_aux_prefill().map(|t| (t, 0usize, layout.len()));
                let mut pass = Some(ctx.begin_concurrent()?);
                let mtp_hidden_out =
                    graph.has_mtp().then_some(spec_sc.mtp_hidden_norm());
                graph.forward_layout_pass_with_mtp(
                    ctx,
                    &mut pass,
                    None,
                    &runs,
                    &exec.borrow(),
                    Some(ids),
                    None,
                    &core.batch_logits,
                    LogitsMode::All,
                    None,
                    df_aux,
                    None,
                    mtp_hidden_out,
                )?;
                if graph.has_dflash2() {
                    let p =
                        pass.as_ref().context("GPU batch pass unexpectedly flushed")?;
                    graph.materialize_dflash2_rows(
                        ctx,
                        p,
                        &spec_sc,
                        true,
                        layout.len(),
                        |i| {
                            let (st, within) = layout.state_and_offset_at(i);
                            let GraphStateInner::Generic(gst) = &st.inner else {
                                bail!("graph_ir encode_batch state backend mismatch");
                            };
                            Ok((
                                gst.spec
                                    .dflash2_state()
                                    .context("missing DFlash2 state")?,
                                gst.core.pos() + within,
                                0,
                            ))
                        },
                    )?;
                }
                if graph.has_mtp() {
                    let mut mtp_states = Vec::with_capacity(runs.len());
                    for r in layout.runs() {
                        let GraphStateInner::Generic(gst) = &r.state.inner else {
                            bail!("graph_ir encode_batch state backend mismatch");
                        };
                        mtp_states.push(gst.spec.mtp_state());
                    }
                    graph.encode_mtp_sessions(
                        ctx,
                        &mut pass,
                        &runs,
                        &mtp_states,
                        &exec.borrow(),
                        &spec_sc,
                        ids,
                    )?;
                }
                pass.context("GPU batch pass unexpectedly flushed")
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                let sessions = matches!(
                    layout,
                    rows::Layout::Sessions(_) | rows::Layout::Blocks(_)
                );
                let runs = collect_runs!(Gemma4, |st, r| (st, r.offset, r.len));
                exec.encode_batch_runs(ctx, b, runs, layout.len(), sessions, ids)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let is_blocks = matches!(layout, rows::Layout::Blocks(_));
                let runs = collect_runs!(Glimmer, |st, r| rows::Run {
                    state: st,
                    offset: r.offset,
                    len: r.len,
                });
                exec.encode_batch_runs(ctx, batch, runs, layout.len(), is_blocks, ids)
            }
            (GraphBackend::Glm53(exec), GraphScratchInner::Glm53(b)) => {
                let sessions = matches!(layout, rows::Layout::Sessions(_));
                let runs = collect_runs!(Glm53, |st, r| (st, r.offset, r.len));
                exec.encode_batch_runs(ctx, b, runs, layout.len(), sessions, ids)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                let defer = matches!(layout, rows::Layout::Blocks(_));
                let runs = collect_runs!(Ds4, |st, r| (st, r.offset, r.len));
                exec.encode_batch_runs(ctx, b, runs, layout.len(), defer, ids)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let runs = collect_runs!(Qwen4Exp, |st, r| (st, r.offset, r.len));
                if exec.has_dflash2() {
                    exec.encode_batch_runs_dflash2(
                        ctx,
                        b,
                        runs,
                        layout.len(),
                        ids,
                        None,
                    )
                } else {
                    exec.encode_batch_runs(ctx, b, runs, layout.len(), ids)
                }
            }
            (GraphBackend::Inkling2(exec), GraphScratchInner::Inkling2(b)) => {
                let sessions = matches!(layout, rows::Layout::Sessions(_));
                let runs = collect_runs!(Inkling2, |st, r| (st, r.offset, r.len));
                exec.encode_batch_runs(ctx, b, runs, layout.len(), sessions, ids)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                let sessions = matches!(layout, rows::Layout::Sessions(_));
                let blocks = matches!(layout, rows::Layout::Blocks(_));
                let runs = collect_runs!(Mistral5, |st, r| (st, r.offset, r.len));
                exec.encode_batch_runs(
                    ctx,
                    b,
                    runs,
                    layout.len(),
                    sessions,
                    blocks,
                    ids,
                )
            }
            _ => bail!("graph_ir backend/scratch mismatch during encode_batch"),
        }
    }

    fn note_input(state: &mut Self::State, pos: usize, token: u32) {
        if let GraphStateInner::Generic(gst) = &mut state.inner {
            gst.spec.note_input(pos, &[token]);
        }
    }
}

impl Scheduling for GraphModel {
    fn supports_parking(&self) -> bool {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => !exec.uses_adaptive_decode(),
            _ => false,
        }
    }

    fn encode_parked_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &GraphState,
        scratch: &GraphScratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        match (&self.backend, &state.inner, &scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => {
                let value = b.scratch.sync.arm()?;
                let encode = || -> Result<EncodedPass<'a>> {
                    let tok_in = b.core.next_token.view(slot_in, &[1])?;
                    let tok_out = b.core.next_token.view(slot_out, &[1])?;
                    let p = exec.encode_decode_pass_parked(
                        ctx,
                        st,
                        &b.scratch,
                        &tok_in,
                        &b.core.logits,
                        Some(value),
                    )?;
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
                };
                match encode() {
                    Ok(pass) => Ok(pass),
                    Err(e) => {
                        b.scratch.sync.release()?;
                        Err(e)
                    }
                }
            }
            _ => bail!("this model does not support parked decode steps"),
        }
    }

    fn release_parked(&self, scratch: &GraphScratch) -> Result<()> {
        match &scratch.inner {
            GraphScratchInner::Qwen4Exp(b) => {
                let r1 = b.scratch.sync.release();
                let r2 = b.sync.release();
                r1.and(r2)
            }
            _ => Ok(()),
        }
    }

    // Fully GPU-resident graphs pipeline decode through `encode_decode_step`;
    // graphs needing host fallbacks stay on `run_adaptive_decode_step`.
    fn uses_adaptive_decode(&self) -> bool {
        !self.gpu_decode
    }

    fn max_batch_rows(&self) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        dispatch_backend!(
            &self.backend,
            generic: |graph| graph.max_batch_rows().min(self.verify_batch_rows),
            other: |exec| exec.max_batch_rows()
        )
    }

    fn supports_speculation_turns(&self) -> bool {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.has_drafter(),
            GraphBackend::Glimmer(exec) => exec.supports_speculation_turns(),
            _ => false,
        }
    }

    fn max_verify_batch_rows(&self, sc: &GraphScratch) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        match (&self.backend, &sc.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic(gsc)) => {
                if graph.memory_limit().is_some() || graph.max_copy_drafts() == 0 {
                    0
                } else {
                    gsc.core
                        .batch_draws
                        .numel()
                        .min(gsc.spec.borrow().verify_rows)
                        .min(self.verify_batch_rows)
                }
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.max_verify_batch_rows(b)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(b)) => {
                exec.max_verify_batch_rows(b)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                exec.max_verify_batch_rows(&b.scratch)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                exec.max_verify_batch_rows(b, sc.qwen4_batch_draft.as_deref())
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                exec.max_verify_batch_rows(&b.scratch)
            }
            _ => 0,
        }
    }

    fn verify_rows_at(&self, sc: &GraphScratch, end: usize) -> usize {
        if !self.gpu_batch {
            return 0;
        }
        match (&self.backend, &sc.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic(gsc)) => {
                if graph.memory_limit().is_some() || graph.max_copy_drafts() == 0 {
                    0
                } else {
                    gsc.core
                        .batch_draws
                        .numel()
                        .min(gsc.spec.borrow().verify_rows)
                        .min(self.verify_batch_rows)
                }
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                exec.verify_rows_at(b, end)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(b)) => {
                exec.verify_rows_at(b, end)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                exec.verify_rows_at(&b.scratch, end)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                exec.verify_rows_at(b, sc.qwen4_batch_draft.as_deref(), end)
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                exec.verify_rows_at(&b.scratch, end)
            }
            _ => 0,
        }
    }

    fn max_verify_block_drafts(&self) -> usize {
        match &self.backend {
            GraphBackend::Generic(graph) => graph.max_verify_block_drafts(),
            GraphBackend::Gemma4(exec) => exec.max_verify_block_drafts(),
            GraphBackend::Glimmer(exec) => exec.max_verify_block_drafts(),
            GraphBackend::Ds4(exec) => exec.max_verify_block_drafts(),
            GraphBackend::Qwen4Exp(exec) => exec.max_verify_block_drafts(),
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(exec) => exec.max_verify_block_drafts(),
            _ => usize::MAX,
        }
    }

    fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut GraphScratch,
        blocks: &mut [VerifyBlock<'_, GraphState>],
    ) -> Result<Vec<u32>> {
        match (&self.backend, &mut sc.inner) {
            (GraphBackend::Generic(graph), GraphScratchInner::Generic(gsc)) => {
                let core = &mut gsc.core;
                let exec = &mut gsc.exec;
                let spec = &mut gsc.spec;
                let slots = self
                    .max_batch_rows()
                    .min(crate::engine::scheduling::DEFAULT_MAX_BATCH);
                let n: usize = blocks.iter().map(|b| 1 + b.drafts.len()).sum();
                let max_rows = if self.gpu_batch
                    && graph.memory_limit().is_none()
                    && graph.max_copy_drafts() > 0
                {
                    core.batch_draws
                        .numel()
                        .min(spec.borrow().verify_rows)
                        .min(self.verify_batch_rows)
                } else {
                    0
                };
                ensure!(
                    (2..=slots).contains(&blocks.len()) && n <= max_rows,
                    "cannot verify {} requests in {n} rows",
                    blocks.len()
                );
                let vocab = self.vocab_size();
                let mut last_slot = 0usize;
                let mut depth = 0usize;
                let mut max_cap = 1usize;
                let mut ids = Vec::with_capacity(n);
                for (i, b) in blocks.iter().enumerate() {
                    let row = &b.row;
                    ensure!(
                        row.slot < slots
                            && blocks[..i].iter().all(|a| a.row.slot != row.slot),
                        "invalid or duplicate verification slot {}",
                        row.slot
                    );
                    let GraphStateInner::Generic(gst) = &row.state.inner else {
                        bail!("graph_ir verify_batch state backend mismatch");
                    };
                    ensure!(!gst.spec.is_pending(), "a verify pass is already pending");
                    let pos = gst.core.pos();
                    let capacity = gst.core.capacity();
                    ensure!(
                        pos > 0
                            && capacity.saturating_sub(pos) > b.drafts.len()
                            && b.drafts.len() <= graph.max_copy_drafts()
                            && b.drafts.len() <= graph.max_verify_block_drafts(),
                        "verification block {i} exceeds available rows"
                    );
                    last_slot = last_slot.max(row.slot);
                    depth = depth.max(b.drafts.len());
                    max_cap = max_cap.max(capacity);
                    ids.push(row.token);
                    ids.extend_from_slice(b.drafts);
                }
                ensure!(
                    ids.iter().all(|&id| (id as usize) < vocab),
                    "invalid verification token"
                );
                core.resize_session_slots(ctx, last_slot + 1)?;
                let kv_count = graph.kv_shapes.len();
                for b in blocks.iter_mut() {
                    if let GraphStateInner::Generic(gst) = &mut b.row.state.inner {
                        gst.spec.clear_last_drafts();
                        if !b.drafts.is_empty() {
                            for g in 0..graph.gdn_shapes.len() {
                                gst.core.ensure_gdn_rollback_alt(ctx, kv_count + g)?;
                            }
                        }
                    }
                }
                exec.get_mut().ensure_splits(ctx, graph, max_cap)?;
                let tokens_view = core.batch_tokens.view(0, &[n])?;
                tokens_view.write_bytes(bytemuck::cast_slice(&ids))?;
                let runs: Vec<SessionRun<'_>> = blocks
                    .iter()
                    .map(|b| match &b.row.state.inner {
                        GraphStateInner::Generic(gst) => Ok(SessionRun {
                            state: &gst.core,
                            pos: gst.core.pos(),
                            len: 1 + b.drafts.len(),
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                spec.get_mut().clear_copy_drafts();
                let pass = graph.verify_batch_runs(
                    ctx,
                    &runs,
                    exec.get_mut(),
                    spec.get_mut(),
                    &tokens_view,
                    &core.batch_logits,
                )?;
                drop(runs);
                if graph.has_dflash2() {
                    graph.materialize_dflash2_rows(
                        ctx,
                        &pass,
                        spec.get_mut(),
                        false,
                        n,
                        |i| {
                            let mut cur = i;
                            for b in blocks.iter() {
                                let len = 1 + b.drafts.len();
                                if cur < len {
                                    let GraphStateInner::Generic(gst) =
                                        &b.row.state.inner
                                    else {
                                        bail!(
                                            "graph_ir verify_batch state backend mismatch"
                                        );
                                    };
                                    return Ok((
                                        gst.spec
                                            .dflash2_state()
                                            .context("missing DFlash2 state")?,
                                        gst.core.pos() + cur,
                                        0,
                                    ));
                                }
                                cur -= len;
                            }
                            bail!("verify_batch row index {i} out of range")
                        },
                    )?;
                }
                #[cfg(target_os = "linux")]
                let greedy_done = {
                    let mut first: Option<&SamplerScratch> = None;
                    let mut ok = true;
                    for b in blocks.iter() {
                        if crate::kernels::sample::samples(b.row.draw.params) {
                            ok = false;
                            break;
                        }
                        let Some(s) = core.session_samplers.get(b.row.slot) else {
                            ok = false;
                            break;
                        };
                        if first.get_or_insert(s).vocab() != s.vocab() {
                            ok = false;
                            break;
                        }
                    }
                    if ok && let Some(s) = first {
                        s.try_argmax_rows(
                            ctx,
                            &pass,
                            &core.batch_logits,
                            &core.batch_draws,
                            n,
                        )?
                    } else {
                        false
                    }
                };
                #[cfg(not(target_os = "linux"))]
                let greedy_done = false;
                if !greedy_done {
                    for local in 0..=depth {
                        let mut offset = 0usize;
                        for b in blocks.iter() {
                            let row = &b.row;
                            if local <= b.drafts.len() {
                                let sampler = core
                                    .session_samplers
                                    .get(row.slot)
                                    .ok_or_else(|| {
                                        anyhow::anyhow!(
                                            "missing batch sampler {}",
                                            row.slot
                                        )
                                    })?;
                                let vocab = sampler.vocab();
                                let idx = offset + local;
                                sample_f32(
                                    ctx,
                                    &pass,
                                    &core.batch_logits.view(idx * vocab, &[vocab])?,
                                    sampler,
                                    row.draw.params,
                                    row.draw.step + local,
                                    &core.batch_draws.view(idx, &[1])?,
                                )?;
                            }
                            offset += 1 + b.drafts.len();
                        }
                        if local < depth {
                            pass.memory_barrier()?;
                        }
                    }
                }
                pass.commit_wait()?;
                core.batch_draws.view(0, &[n])?.to_u32()
            }
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(b)) => {
                let mut inner: Vec<VerifyBlock<'_, Gemma4GraphState>> = blocks
                    .iter_mut()
                    .map(|blk| match &mut blk.row.state.inner {
                        GraphStateInner::Gemma4(st) => Ok(VerifyBlock {
                            row: BatchRow {
                                state: &mut **st,
                                token: blk.row.token,
                                draw: blk.row.draw,
                                slot: blk.row.slot,
                            },
                            drafts: blk.drafts,
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch(ctx, b, &mut inner)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let mut inner: Vec<VerifyBlock<'_, GlimmerGraphState>> = blocks
                    .iter_mut()
                    .map(|blk| match &mut blk.row.state.inner {
                        GraphStateInner::Glimmer(st) => Ok(VerifyBlock {
                            row: BatchRow {
                                state: &mut **st,
                                token: blk.row.token,
                                draw: blk.row.draw,
                                slot: blk.row.slot,
                            },
                            drafts: blk.drafts,
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch(ctx, batch, &mut inner)
            }
            (GraphBackend::Ds4(exec), GraphScratchInner::Ds4(b)) => {
                let runs: Vec<(&Ds4GraphState, usize, u32, &[u32], Draw<'_>)> = blocks
                    .iter()
                    .map(|blk| match &blk.row.state.inner {
                        GraphStateInner::Ds4(st) => Ok((
                            &**st,
                            blk.row.slot,
                            blk.row.token,
                            blk.drafts,
                            blk.row.draw,
                        )),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch_runs(ctx, b, &runs)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let mut inner: Vec<VerifyBlock<'_, Qwen4ExpGraphState>> = blocks
                    .iter_mut()
                    .map(|blk| match &mut blk.row.state.inner {
                        GraphStateInner::Qwen4Exp(st) => Ok(VerifyBlock {
                            row: BatchRow {
                                state: &mut **st,
                                token: blk.row.token,
                                draw: blk.row.draw,
                                slot: blk.row.slot,
                            },
                            drafts: blk.drafts,
                        }),
                        _ => bail!("graph_ir verify_batch state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.verify_batch(
                    ctx,
                    b,
                    sc.qwen4_batch_draft.as_deref_mut(),
                    &mut inner,
                )
            }
            #[cfg(target_os = "linux")]
            (GraphBackend::Mistral5(exec), GraphScratchInner::Mistral5(b)) => {
                let runs: Vec<(&Mistral5GraphState, usize, u32, &[u32], Draw<'_>)> =
                    blocks
                        .iter()
                        .map(|blk| match &blk.row.state.inner {
                            GraphStateInner::Mistral5(st) => Ok((
                                &**st,
                                blk.row.slot,
                                blk.row.token,
                                blk.drafts,
                                blk.row.draw,
                            )),
                            _ => bail!("graph_ir verify_batch state backend mismatch"),
                        })
                        .collect::<Result<_>>()?;
                exec.verify_batch_runs(ctx, b, runs)
            }
            _ => bail!("this graph_ir model cannot verify multiple requests"),
        }
    }

    fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        sc: &mut GraphScratch,
        block: &mut VerifyBlock<'_, GraphState>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        match (&self.backend, &block.row.state.inner, &sc.inner) {
            (
                GraphBackend::Generic(_),
                GraphStateInner::Generic(_),
                GraphScratchInner::Generic(_),
            ) => {
                rows::finish_block(sc, block, draws, kept)?;
                let (
                    GraphBackend::Generic(graph),
                    GraphStateInner::Generic(gst),
                    GraphScratchInner::Generic(gsc),
                ) = (&self.backend, &mut block.row.state.inner, &sc.inner)
                else {
                    unreachable!()
                };
                gsc.spec.borrow_mut().clear_copy_drafts();
                graph.finish_verify_block_with_mtp(
                    ctx,
                    &mut gst.core,
                    &mut gst.spec,
                    &gsc.spec.borrow(),
                    offset,
                    draws.len(),
                    kept,
                    block.row.token,
                    &block.drafts[..kept.saturating_sub(1)],
                )
            }
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(_),
                GraphStateInner::Mistral5(_),
                GraphScratchInner::Mistral5(_),
            ) => {
                rows::finish_block(sc, block, draws, kept)?;
                let (
                    GraphBackend::Mistral5(exec),
                    GraphStateInner::Mistral5(st),
                    GraphScratchInner::Mistral5(b),
                ) = (&self.backend, &mut block.row.state.inner, &sc.inner)
                else {
                    unreachable!()
                };
                exec.finish_verify_block(ctx, b, st, offset, draws, kept)
            }
            (GraphBackend::Gemma4(_), _, _) => {
                let pos0 = block.row.state.pos();
                rows::finish_block(sc, block, draws, kept)?;
                let GraphScratchInner::Gemma4(b) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Gemma4(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                st.keep_verified(&mut b.scratch, pos0, offset, draws.len(), kept)
            }
            (GraphBackend::Glimmer(exec), _, _) => {
                let GraphScratchInner::Glimmer(batch) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Glimmer(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                let mut inner = VerifyBlock {
                    row: BatchRow {
                        state: &mut **st,
                        token: block.row.token,
                        draw: block.row.draw,
                        slot: block.row.slot,
                    },
                    drafts: block.drafts,
                };
                exec.finish_verify_block(ctx, batch, &mut inner, offset, draws, kept)
            }
            (GraphBackend::Ds4(exec), _, _) => {
                let GraphScratchInner::Ds4(b) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Ds4(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                exec.finish_verify_block(
                    ctx,
                    b,
                    st,
                    block.row.slot,
                    block.row.draw.params,
                    block.drafts.len(),
                    offset,
                    draws,
                    kept,
                )
            }
            (GraphBackend::Qwen4Exp(exec), _, _) => {
                let GraphScratchInner::Qwen4Exp(b) = &mut sc.inner else {
                    bail!("graph_ir finish_verify_block scratch backend mismatch");
                };
                let GraphStateInner::Qwen4Exp(st) = &mut block.row.state.inner else {
                    bail!("graph_ir finish_verify_block state backend mismatch");
                };
                let mut inner = VerifyBlock {
                    row: BatchRow {
                        state: &mut **st,
                        token: block.row.token,
                        draw: block.row.draw,
                        slot: block.row.slot,
                    },
                    drafts: block.drafts,
                };
                exec.finish_verify_block(
                    ctx,
                    b,
                    sc.qwen4_batch_draft.as_deref_mut(),
                    &mut inner,
                    offset,
                    draws,
                    kept,
                )
            }
            _ => bail!("this graph_ir model cannot finish a packed verification"),
        }
    }

    fn has_neural_batch_drafter(&self) -> bool {
        matches!(&self.backend, GraphBackend::Qwen4Exp(exec) if exec.has_dflash2())
    }

    fn draft_initial_batch(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        requests: &mut [DraftRequest<'_, GraphState>],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(batch)) => {
                let mut inner: Vec<DraftRequest<'_, GlimmerGraphState>> = requests
                    .iter_mut()
                    .map(|r| match &mut r.state.inner {
                        GraphStateInner::Glimmer(st) => Ok(DraftRequest {
                            state: &mut **st,
                            slot: r.slot,
                            first: r.first,
                            drafts: r.drafts,
                            params: r.params,
                            step0: r.step0,
                        }),
                        _ => {
                            bail!("graph_ir draft_initial_batch state backend mismatch")
                        }
                    })
                    .collect::<Result<_>>()?;
                exec.draft_initial_batch(ctx, batch, &mut inner)
            }
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let mut inner: Vec<DraftRequest<'_, Qwen4ExpGraphState>> = requests
                    .iter_mut()
                    .map(|r| match &mut r.state.inner {
                        GraphStateInner::Qwen4Exp(st) => Ok(DraftRequest {
                            state: &mut **st,
                            slot: r.slot,
                            first: r.first,
                            drafts: r.drafts,
                            params: r.params,
                            step0: r.step0,
                        }),
                        _ => {
                            bail!("graph_ir draft_initial_batch state backend mismatch")
                        }
                    })
                    .collect::<Result<_>>()?;
                exec.draft_initial_batch(
                    ctx,
                    b,
                    scratch.qwen4_batch_draft.as_deref_mut(),
                    &mut inner,
                )
            }
            _ => Ok(None),
        }
    }

    fn draft_initial_batch_budgeted(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        requests: &mut [DraftRequest<'_, GraphState>],
        spare: usize,
        batch_width: usize,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(b)) => {
                let mut inner: Vec<DraftRequest<'_, Qwen4ExpGraphState>> = requests
                    .iter_mut()
                    .map(|r| match &mut r.state.inner {
                        GraphStateInner::Qwen4Exp(st) => Ok(DraftRequest {
                            state: &mut **st,
                            slot: r.slot,
                            first: r.first,
                            drafts: r.drafts,
                            params: r.params,
                            step0: r.step0,
                        }),
                        _ => {
                            bail!("graph_ir draft_initial_batch state backend mismatch")
                        }
                    })
                    .collect::<Result<_>>()?;
                exec.draft_initial_batch_with_budget(
                    ctx,
                    b,
                    scratch.qwen4_batch_draft.as_deref_mut(),
                    &mut inner,
                    Some((spare, batch_width)),
                )
            }
            _ => self.draft_initial_batch(ctx, scratch, requests),
        }
    }

    fn supports_rows_parking(&self) -> bool {
        if self.max_batch_rows() == 0 {
            return false;
        }
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.supports_rows_parking(),
            _ => true,
        }
    }

    fn commit_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &mut GraphScratch,
        rows: &mut [BatchRow<'_, GraphState>],
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => rows::submit(
                self,
                rows,
                timed,
                |r, st| match &st.inner {
                    GraphStateInner::Qwen4Exp(qs) => {
                        ensure!(
                            qs.pos < qs.capacity,
                            "row {r}: decode step past state capacity {}",
                            qs.capacity
                        );
                        Ok(())
                    }
                    _ => bail!("graph_ir commit_rows state backend mismatch"),
                },
                |rows, ids, last_slot| {
                    let GraphScratchInner::Qwen4Exp(b) = &mut scratch.inner else {
                        bail!("graph_ir backend/scratch mismatch during commit_rows");
                    };
                    if b.sampler_at(last_slot).is_none()
                        && last_slot < self.max_batch_rows()
                    {
                        b.core.resize_session_slots(ctx, last_slot + 1)?;
                    }
                    b.buffers()
                        .tokens
                        .view(0, &[rows.len()])?
                        .write_bytes(bytemuck::cast_slice(ids))?;
                    let mut staged: Vec<(&mut Qwen4ExpGraphState, u32)> = rows
                        .iter_mut()
                        .map(|r| match &mut r.state.inner {
                            GraphStateInner::Qwen4Exp(qs) => {
                                qs.ensure_dflash2_full_capacity(ctx, qs.pos + 1)?;
                                Ok((&mut **qs, r.token))
                            }
                            _ => bail!("graph_ir commit_rows state backend mismatch"),
                        })
                        .collect::<Result<_>>()?;
                    exec.stage_batch_runs(b, &mut staged)?;
                    Ok(&*scratch)
                },
                |sc, rows| {
                    let GraphScratchInner::Qwen4Exp(b) = &sc.inner else {
                        bail!("graph_ir backend/scratch mismatch during commit_rows");
                    };
                    let mut runs = Vec::with_capacity(rows.len());
                    for (i, r) in rows.iter().enumerate() {
                        let GraphStateInner::Qwen4Exp(qs) = &r.state.inner else {
                            bail!("graph_ir commit_rows state backend mismatch");
                        };
                        runs.push((&**qs, i, 1));
                    }
                    let io = b.buffers();
                    let ids_view = io.tokens.view(0, &[rows.len()])?;
                    let pass = if exec.has_dflash2() {
                        exec.encode_batch_runs_dflash2(
                            ctx,
                            b,
                            runs,
                            rows.len(),
                            &ids_view,
                            None,
                        )?
                    } else {
                        exec.encode_batch_runs(ctx, b, runs, rows.len(), &ids_view)?
                    };
                    rows::sample(ctx, &pass, rows, io.logits, io.draws, |slot| {
                        b.sampler_at(slot)
                    })?;
                    Ok(pass)
                },
            ),
            _ => rows::commit(self, ctx, scratch, rows, timed),
        }
    }

    fn park_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &GraphScratch,
        rows: &mut [BatchRow<'_, GraphState>],
        after: &RowsInFlight<'a>,
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        if let GraphBackend::Qwen4Exp(exec) = &self.backend {
            let GraphScratchInner::Qwen4Exp(b) = &scratch.inner else {
                bail!("graph_ir backend/scratch mismatch during park_rows");
            };
            let sync = exec.config().ple.is_some().then_some(&b.sync);
            return crate::engine::batch::park(
                rows,
                after,
                sync,
                timed,
                |rows, input, output| {
                    crate::engine::batch::validate(
                        rows,
                        self.max_batch_rows(),
                        |r, st| match &st.inner {
                            GraphStateInner::Qwen4Exp(qs) => {
                                ensure!(
                                    qs.pos < qs.capacity(),
                                    "row {r}: parked decode step past state capacity {}",
                                    qs.capacity()
                                );
                                Ok(())
                            }
                            _ => bail!("graph_ir park_rows state backend mismatch"),
                        },
                    )?;
                    Ok((input, output))
                },
                |(input, output), rows, value| {
                    let mut runs = Vec::with_capacity(rows.len());
                    for (i, r) in rows.iter().enumerate() {
                        let GraphStateInner::Qwen4Exp(qs) = &r.state.inner else {
                            bail!("graph_ir park_rows state backend mismatch");
                        };
                        runs.push((&**qs, i, 1));
                    }
                    let io = b.buffers();
                    let ids_buf = if input == 0 { io.draws } else { io.tokens };
                    let draws_buf = if output == 0 { io.draws } else { io.tokens };
                    let ids_view = ids_buf.view(0, &[rows.len()])?;
                    let pass = if exec.has_dflash2() {
                        exec.encode_batch_runs_dflash2(
                            ctx,
                            b,
                            runs,
                            rows.len(),
                            &ids_view,
                            value,
                        )?
                    } else {
                        exec.encode_batch_runs_parked(
                            ctx,
                            b,
                            runs,
                            rows.len(),
                            &ids_view,
                            value,
                        )?
                    };
                    rows::sample(ctx, &pass, rows, io.logits, draws_buf, |slot| {
                        b.sampler_at(slot)
                    })?;
                    Ok(pass)
                },
            );
        }
        rows::park(self, ctx, scratch, rows, after, timed)
    }

    fn release_rows(
        &self,
        scratch: &GraphScratch,
        step: &mut RowsInFlight<'_>,
        rows: &mut [BatchRow<'_, GraphState>],
    ) -> Result<()> {
        if let GraphBackend::Qwen4Exp(exec) = &self.backend {
            let GraphScratchInner::Qwen4Exp(b) = &scratch.inner else {
                bail!("graph_ir backend/scratch mismatch during release_rows");
            };
            let sync = exec.config().ple.is_some().then_some(&b.sync);
            return step.release(sync, rows, |rows| {
                let mut staged: Vec<(&mut Qwen4ExpGraphState, u32)> = rows
                    .iter_mut()
                    .map(|r| match &mut r.state.inner {
                        GraphStateInner::Qwen4Exp(qs) => Ok((&mut **qs, r.token)),
                        _ => bail!("graph_ir release_rows state backend mismatch"),
                    })
                    .collect::<Result<_>>()?;
                exec.stage_batch_runs(b, &mut staged)
            });
        }
        rows::release::<Self>(step, rows)
    }

    fn finish_rows(
        &self,
        scratch: &GraphScratch,
        step: RowsInFlight<'_>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        rows::finish(scratch, step)
    }

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if !self.gpu_batch {
            return None;
        }
        dispatch_backend!(
            &self.backend,
            generic: |graph| graph.rotation_reserve(max_seq, checkpoints),
            other: |exec| Some(exec.rotation_reserve_with_checkpoints(max_seq, checkpoints))
        )
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        slots: usize,
    ) -> Result<()> {
        match &mut scratch.inner {
            GraphScratchInner::Gemma4(b) => b.resize_session_slots(ctx, slots),
            GraphScratchInner::Glimmer(b) => b.resize_session_slots(ctx, slots),
            _ => scratch.core_mut().resize_session_slots(ctx, slots),
        }
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        match &mut scratch.inner {
            GraphScratchInner::Gemma4(b) => b.move_sampler_counts(ctx, from, to),
            GraphScratchInner::Glimmer(b) => b.move_sampler_counts(ctx, from, to),
            _ => scratch.core_mut().move_sampler_counts(ctx, from, to),
        }
    }

    fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut GraphState,
        scratch: &GraphScratch,
        slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        self.run_adaptive_decode_step_impl(
            ctx,
            state,
            scratch,
            (slot_in, slot_out),
            token,
            draw,
        )
    }
}
