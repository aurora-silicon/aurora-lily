//! Prompt prefill chunking, multimodal prefill hooks, and ANE window tuning for
//! [`GraphModel`].

use anyhow::{Context as _, Result, bail, ensure};

use crate::engine::{DecodeStateApi, Draw, LanguageModel, Prefill, prefill};
use crate::graph_ir::runner::{LogitsMode, SessionRun, flush_pass, open_pass};
use crate::graph_ir::state::LayerStatePlan;
use crate::kernels::sample::sample_f32;
use crate::metal::MetalContext;
use crate::tensor::Tensor;

use super::{
    GraphBackend, GraphModel, GraphScratch, GraphScratchInner, GraphState,
    GraphStateInner,
};

impl GraphBackend {
    pub(super) fn max_prefill_chunk(&self) -> usize {
        match self {
            Self::Generic(graph) => graph.prefill_chunk_rows(),
            Self::Gemma4(exec) => exec.prefill_rows(),
            Self::Glimmer(exec) => exec.prefill_chunk_tokens(),
            Self::Glm53(exec) => exec.prefill_rows(),
            Self::Ds4(exec) => exec.prefill_rows(),
            Self::Qwen4Exp(exec) => exec.prefill_chunk(),
            Self::Inkling2(exec) => exec.prefill_rows(),
            #[cfg(target_os = "linux")]
            Self::Mistral5(exec) => exec.prefill_rows(),
        }
    }
}

impl GraphModel {
    /// Configured chunk size for prefill scheduling.
    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk
    }

    /// Sets the chunk size used by [`Prefill`] (`1..=max_prefill_chunk`).
    pub fn set_prefill_chunk_size(&mut self, chunk: usize) -> Result<()> {
        let max_chunk = self.backend.max_prefill_chunk();
        ensure!(
            (1..=max_chunk).contains(&chunk),
            "graph_ir prefill chunk {chunk} out of 1..={max_chunk}"
        );
        self.prefill_chunk = chunk;
        Ok(())
    }

    fn prefill_inner(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty graph_ir prefill");
        let vocab = self.vocab_size();
        for &tok in tokens {
            ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
        }
        state.ensure_capacity(ctx, state.pos() + tokens.len())?;
        macro_rules! prefill_standalone {
            ($exec:expr, $st:expr, $b:expr, $sc:expr) => {
                prefill_standalone!($exec, $st, $b, $sc, self.prefill_chunk)
            };
            ($exec:expr, $st:expr, $b:expr, $sc:expr, $chunk:expr) => {
                prefill::chunks(tokens, $chunk, stop, |part, last| {
                    let need_logits = last && draw.is_some();
                    $exec.prefill(ctx, $st, $sc, part, need_logits)?;
                    if last && let Some(d) = draw {
                        let p = ctx.begin_concurrent()?;
                        sample_f32(
                            ctx,
                            &p,
                            &$b.core.logits,
                            &$b.core.sampler,
                            d.params,
                            d.step,
                            &$b.core.next_token.view(0, &[1])?,
                        )?;
                        p.commit_wait()?;
                    }
                    Ok(())
                })
            };
        }
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic(gst),
                GraphScratchInner::Generic(gsc),
            ) => {
                let st = &mut gst.core;
                let spec_state = &mut gst.spec;
                let core = &gsc.core;
                let exec = gsc.exec.get_mut();
                let spec_sc = gsc.spec.get_mut();
                exec.ensure_splits(ctx, graph, st.capacity())?;
                let chunk_cap = self.prefill_chunk.min(exec.max_m());
                let logits_view = core.logits.view(0, &[1, vocab])?;
                if graph.has_mtp() {
                    // Poll once before every chunk, including the first one.
                    // Only a final chunk with a draw needs the sampling pass.
                    return prefill::chunks(tokens, chunk_cap, stop, |chunk, last| {
                        let Some(d) = draw.filter(|_| last) else {
                            return graph.prefill_mtp_chunk(
                                ctx,
                                st,
                                exec,
                                &logits_view,
                                spec_state,
                                spec_sc,
                                chunk,
                            );
                        };
                        let chunk_len = chunk.len();
                        let pos0 = st.pos();
                        let h = graph.spec.dims.hidden_size;
                        spec_state.note_input(pos0, chunk);
                        spec_state.ensure_capacity(
                            ctx,
                            graph,
                            pos0 + chunk_len,
                            pos0,
                        )?;
                        let m = spec_state.mtp_state().context("missing MTP state")?;
                        spec_sc
                            .mtp_hbuf()
                            .view(0, &[h])?
                            .write_bytes(m.pending_h.contents())?;
                        let tok_v = spec_sc.mtp_tokens_buf().view(0, &[chunk_len])?;
                        tok_v.write_bytes(bytemuck::cast_slice(chunk))?;
                        let df_aux = spec_sc
                            .dflash2_aux_prefill()
                            .map(|t| (t, 0usize, chunk_len));
                        let mut pass = None;
                        let runs =
                            [SessionRun { state: st, pos: pos0, len: chunk_len }];
                        graph.forward_layout_pass_with_mtp(
                            ctx,
                            &mut pass,
                            None,
                            &runs,
                            exec,
                            None,
                            Some(chunk),
                            &logits_view,
                            LogitsMode::Last,
                            None,
                            df_aux,
                            None,
                            Some(spec_sc.mtp_hidden_norm()),
                        )?;
                        if graph.has_dflash2() {
                            let p = open_pass(ctx, &mut pass)?;
                            graph.materialize_dflash2_prefill(
                                ctx, p, spec_state, spec_sc, pos0, chunk_len,
                            )?;
                        }
                        let ms = spec_state.mtp_state().context("missing MTP state")?;
                        graph.encode_mtp_prompt(
                            ctx, &mut pass, ms, exec, spec_sc, &tok_v, pos0, chunk_len,
                        )?;
                        let p = open_pass(ctx, &mut pass)?;
                        sample_f32(
                            ctx,
                            p,
                            &core.logits,
                            &core.sampler,
                            d.params,
                            d.step,
                            &core.next_token.view(0, &[1])?,
                        )?;
                        flush_pass(&mut pass)?;
                        if let Some(ms) = spec_state.mtp_state_mut() {
                            let last_bf = spec_sc
                                .mtp_hidden_norm()
                                .view((chunk_len - 1) * h, &[h])?;
                            let last_f32: Vec<f32> =
                                bytemuck::cast_slice::<u8, half::bf16>(
                                    last_bf.contents(),
                                )
                                .iter()
                                .map(|v| v.to_f32())
                                .collect();
                            ms.pending_h
                                .write_bytes(bytemuck::cast_slice(&last_f32))?;
                            ms.pos = pos0 + chunk_len;
                        }
                        if let Some(hybrid) = spec_state.hybrid_mut() {
                            hybrid.reset_for_generation();
                        }
                        st.advance(chunk_len);
                        Ok(())
                    });
                }
                prefill::chunks(tokens, chunk_cap, stop, |part, last| {
                    let need_logits = last && draw.is_some();
                    let mut pass = None;
                    let mut pending = std::collections::VecDeque::new();
                    if graph.has_dflash2() {
                        let pos0 = st.pos();
                        spec_state.ensure_capacity(
                            ctx,
                            graph,
                            pos0 + part.len(),
                            pos0,
                        )?;
                        let df_aux = spec_sc
                            .dflash2_aux_prefill()
                            .map(|t| (t, 0usize, part.len()));
                        let runs =
                            [SessionRun { state: st, pos: pos0, len: part.len() }];
                        let mode = if need_logits {
                            LogitsMode::Last
                        } else {
                            LogitsMode::None
                        };
                        graph.forward_layout_pass_with_spec(
                            ctx,
                            &mut pass,
                            Some(&mut pending),
                            &runs,
                            exec,
                            None,
                            Some(part),
                            &logits_view,
                            mode,
                            None,
                            df_aux,
                            None,
                        )?;
                        let p = open_pass(ctx, &mut pass)?;
                        graph.materialize_dflash2_prefill(
                            ctx,
                            p,
                            spec_state,
                            spec_sc,
                            pos0,
                            part.len(),
                        )?;
                        st.advance(part.len());
                    } else {
                        graph.forward_chunk_pass(
                            ctx,
                            st,
                            exec,
                            &logits_view,
                            part,
                            need_logits,
                            &mut pass,
                            Some(&mut pending),
                        )?;
                    }
                    if last && let Some(d) = draw {
                        let p = open_pass(ctx, &mut pass)?;
                        sample_f32(
                            ctx,
                            p,
                            &core.logits,
                            &core.sampler,
                            d.params,
                            d.step,
                            &core.next_token.view(0, &[1])?,
                        )?;
                    }
                    flush_pass(&mut pass)?;
                    for p in pending {
                        p.wait()?;
                    }
                    Ok(())
                })
            }
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(b),
            ) => {
                // A whole layer-major group at once, as for Qwen4 below.
                let rows = exec.prefill_group(self.prefill_chunk);
                prefill_standalone!(exec, st, b, b, rows)
            }
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(batch),
            ) => prefill_standalone!(exec, st, batch, batch.scratch_mut()),
            (
                GraphBackend::Glm53(exec),
                GraphStateInner::Glm53(st),
                GraphScratchInner::Glm53(b),
            ) => prefill_standalone!(exec, st, b, b),
            (
                GraphBackend::Ds4(exec),
                GraphStateInner::Ds4(st),
                GraphScratchInner::Ds4(b),
            ) => prefill_standalone!(exec, st, b, b),
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(b),
            ) => {
                // A layer-major group is one unit of work: cut into chunks
                // here, it would reload every layer's experts per chunk.
                let rows = exec.prefill_group(self.prefill_chunk);
                prefill_standalone!(exec, st, b, b, rows)
            }
            (
                GraphBackend::Inkling2(exec),
                GraphStateInner::Inkling2(st),
                GraphScratchInner::Inkling2(b),
            ) => prefill_standalone!(exec, st, b, b),
            #[cfg(target_os = "linux")]
            (
                GraphBackend::Mistral5(exec),
                GraphStateInner::Mistral5(st),
                GraphScratchInner::Mistral5(b),
            ) => prefill_standalone!(exec, st, b, b),
            _ => bail!("graph_ir backend/state/scratch mismatch during prefill"),
        }
    }
}

impl Prefill for GraphModel {
    #[cfg(target_os = "linux")]
    fn ane_window(&self) -> Option<(usize, usize, &str)> {
        match &self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.ane_window(),
            GraphBackend::Mistral5(exec) => exec.ane_window(),
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn set_ane_min_rows(&mut self, rows: usize) {
        match &mut self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.set_ane_min_rows(rows),
            GraphBackend::Mistral5(exec) => exec.set_ane_min_rows(rows),
            _ => {}
        }
    }

    #[cfg(target_os = "linux")]
    fn finish_ane_calibration(&mut self, rows: usize) {
        match &mut self.backend {
            GraphBackend::Qwen4Exp(exec) => exec.finish_ane_calibration(rows),
            GraphBackend::Mistral5(exec) => exec.finish_ane_calibration(rows),
            _ => {}
        }
    }

    fn vision_tower(&self) -> Option<crate::engine::VisionTower> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.vision_tower(),
            GraphBackend::Glimmer(exec) => exec.vision_tower(),
            GraphBackend::Qwen4Exp(exec) => exec.vision_tower(),
            GraphBackend::Inkling2(exec) => exec.vision_tower(),
            _ => None,
        }
    }

    fn audio_tower(&self) -> Option<crate::engine::VisionTower> {
        match &self.backend {
            GraphBackend::Gemma4(exec) => exec.audio_tower(),
            _ => None,
        }
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_inner(ctx, state, scratch, tokens, draw, &|| false).map(|_| ())
    }

    fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&crate::engine::media::VisionInput<'_>>,
    ) -> Result<()> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(sc),
            ) => exec.prefill_with_vision(ctx, st, sc, tokens, draw, vision),
            _ => {
                ensure!(vision.is_none(), "this model has no vision path");
                self.prefill(ctx, state, scratch, tokens, draw)
            }
        }
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(sc),
            ) => exec.prefill_until_vision(ctx, st, sc, tokens, vision, stop),
            _ => {
                ensure!(vision.is_none(), "this model has no vision path");
                self.prefill_inner(ctx, state, scratch, tokens, None, stop)
            }
        }
    }

    fn encode_image(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Qwen4Exp(exec), GraphScratchInner::Qwen4Exp(sc)) => {
                exec.encode_image_raw(ctx, sc, pixels, grid_h, grid_w)
            }
            _ => bail!("this model has no vision tower loaded"),
        }
    }

    fn encode_media(
        &self,
        ctx: &MetalContext,
        scratch: &mut GraphScratch,
        media: &[crate::engine::media::PreparedMedia],
        reused: usize,
    ) -> Result<Vec<(crate::engine::media::MediaSpan, Vec<f32>)>> {
        match (&self.backend, &mut scratch.inner) {
            (GraphBackend::Gemma4(exec), GraphScratchInner::Gemma4(sc)) => {
                exec.encode_media(ctx, sc, media, reused)
            }
            (GraphBackend::Glimmer(exec), GraphScratchInner::Glimmer(sc)) => {
                exec.encode_media(ctx, sc, media, reused)
            }
            _ => bail!("this model has no multimodal towers loaded"),
        }
    }

    fn prefill_chunk_constraints(&self) -> Option<prefill::PrefillChunkConstraints> {
        // Align non-tail slices to 64 tokens so durable prefix checkpoints
        // (`PREFIX_BLOCK_TOKENS`), GDN chunked scans (`GDN_CHUNK`), and QSA
        // block indexers stay on clean block boundaries. Large sparse MoE
        // backends read tens of GB of routed expert weights per slice and need
        // a higher efficiency floor (`1024` at `max_chunk >= 2048`, `512` at
        // `max_chunk >= 1024`) to avoid bandwidth-bound throughput collapse;
        // dense matrix-unit GDN models keep `GDN_CHUNK_MIN_ROWS` (128) so
        // slices stay on the chunked scan instead of falling back to serial.
        const ALIGNMENT: usize = 64;
        let max_chunk = self.prefill_chunk;
        let is_sparse_moe = match &self.backend {
            GraphBackend::Qwen4Exp(_)
            | GraphBackend::Ds4(_)
            | GraphBackend::Glm53(_)
            | GraphBackend::Inkling2(_) => true,
            #[cfg(target_os = "linux")]
            GraphBackend::Mistral5(_) => true,
            GraphBackend::Gemma4(exec) => exec.config().is_moe(),
            GraphBackend::Generic(_) => {
                self.spec.layer_templates.values().flatten().any(|op| {
                    matches!(
                        op,
                        crate::graph_ir::spec::GraphOp::MoeBlock { num_experts, .. }
                            if *num_experts >= 32
                    )
                })
            }
            GraphBackend::Glimmer(_) => false,
        };
        let has_gdn = match &self.backend {
            GraphBackend::Qwen4Exp(_) => true,
            GraphBackend::Generic(graph) => graph
                .state_plans()
                .iter()
                .any(|p| matches!(p, LayerStatePlan::Gdn { .. })),
            _ => false,
        };
        let min_chunk = if is_sparse_moe && max_chunk >= 2048 {
            1024
        } else if is_sparse_moe && max_chunk >= 1024 {
            512
        } else if has_gdn && max_chunk >= 1024 {
            crate::kernels::gdn::GDN_CHUNK_MIN_ROWS
        } else {
            ALIGNMENT
        };
        Some(prefill::PrefillChunkConstraints::new(max_chunk, min_chunk, ALIGNMENT))
    }

    fn prefill_step_bounded(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        if tokens.is_empty() || stop() {
            return Ok(0);
        }
        let mut limit = max_tokens.clamp(1, self.prefill_chunk).min(tokens.len());
        if let GraphScratchInner::Generic(gsc) = &mut scratch.inner {
            limit = limit.min(gsc.exec.get_mut().max_m().max(1));
        }
        let slice = &tokens[..limit];
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Qwen4Exp(exec),
                GraphStateInner::Qwen4Exp(st),
                GraphScratchInner::Qwen4Exp(sc),
            ) => exec.prefill_until_vision(ctx, st, sc, slice, vision, stop),
            _ => {
                ensure!(vision.is_none(), "this model has no vision path");
                self.prefill_inner(ctx, state, scratch, slice, None, stop)
            }
        }
    }

    fn prefill_step_media_bounded(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        media: &[(crate::engine::media::MediaSpan, &[f32])],
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        if tokens.is_empty() || stop() {
            return Ok(0);
        }
        let bounded = max_tokens.clamp(1, self.prefill_chunk);
        let limit = prefill::bound_media_slice(
            state.pos(),
            tokens.len(),
            bounded,
            media.iter().map(|(sp, _)| *sp),
        );
        if limit == 0 {
            return Ok(0);
        }
        let first = std::cell::Cell::new(true);
        let one_chunk = || stop() || !first.replace(false);
        self.prefill_until_media(
            ctx,
            state,
            scratch,
            &tokens[..limit],
            media,
            &one_chunk,
        )
    }

    fn prefill_until_media(
        &self,
        ctx: &MetalContext,
        state: &mut GraphState,
        scratch: &mut GraphScratch,
        tokens: &[u32],
        media: &[(crate::engine::media::MediaSpan, &[f32])],
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        match (&self.backend, &mut state.inner, &mut scratch.inner) {
            (
                GraphBackend::Gemma4(exec),
                GraphStateInner::Gemma4(st),
                GraphScratchInner::Gemma4(sc),
            ) => exec.prefill_until_media(ctx, st, sc, tokens, media, stop),
            (
                GraphBackend::Glimmer(exec),
                GraphStateInner::Glimmer(st),
                GraphScratchInner::Glimmer(sc),
            ) => exec.prefill_until_media(ctx, st, sc, tokens, media, stop),
            (
                GraphBackend::Generic(graph),
                GraphStateInner::Generic(gst),
                GraphScratchInner::Generic(gsc),
            ) => {
                // Soft-token rows (Nemotron Transcribe's speech embeddings):
                // every chunk's overlap with a span replaces the looked-up
                // rows of its placeholder tokens (`ExecScratch::media_rows`).
                ensure!(!tokens.is_empty(), "empty graph_ir prefill");
                ensure!(
                    (!graph.has_mtp() || graph.has_nemotron_mtp())
                        && !graph.has_dflash2(),
                    "soft-token prefill with a draft head is not implemented"
                );
                let vocab = self.vocab_size();
                for &tok in tokens {
                    ensure!(
                        (tok as usize) < vocab,
                        "token id {tok} out of vocab {vocab}"
                    );
                }
                let h = graph.spec.dims.hidden_size;
                for (span, rows) in media {
                    ensure!(
                        rows.len() == span.len * h,
                        "media span of {} rows carries {} values",
                        span.len,
                        rows.len()
                    );
                }
                let st = &mut gst.core;
                st.ensure_capacity(ctx, st.pos() + tokens.len())?;
                let exec = gsc.exec.get_mut();
                exec.ensure_splits(ctx, graph, st.capacity())?;
                let chunk_cap = self.prefill_chunk.min(exec.max_m());
                let logits_view = gsc.core.logits.view(0, &[1, vocab])?;
                prefill::chunks(tokens, chunk_cap, stop, |part, _last| {
                    let pos0 = st.pos();
                    let end = pos0 + part.len();
                    let mut rows = Vec::new();
                    for (span, data) in media {
                        let (a, b) = (span.start.max(pos0), span.end().min(end));
                        if a < b {
                            let src = &data[(a - span.start) * h..(b - span.start) * h];
                            rows.push((
                                a - pos0,
                                Tensor::from_f32_as_bf16(ctx, src, &[b - a, h])?,
                            ));
                        }
                    }
                    *exec.media_rows.borrow_mut() = rows;
                    let res = if graph.has_nemotron_mtp() {
                        graph.prefill_mtp_chunk(
                            ctx,
                            st,
                            exec,
                            &logits_view,
                            &mut gst.spec,
                            gsc.spec.get_mut(),
                            part,
                        )
                    } else {
                        graph.forward_chunk(ctx, st, exec, &logits_view, part, false)
                    };
                    exec.media_rows.borrow_mut().clear();
                    res
                })
            }
            _ => bail!("this model has no multimodal prefill"),
        }
    }
}
