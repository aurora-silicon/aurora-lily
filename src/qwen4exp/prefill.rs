//! Chunked and ANE-pipelined prefill paths for [`Qwen4ExpModel`]. Extracted
//! from `model.rs`.

use super::*;

impl Qwen4ExpModel {
    /// Runs the prompt in batches of `PREFILL_CHUNK` tokens, one command
    /// buffer per chunk. With `draw`, the final token's logits are sampled
    /// into `next_token[0]`. Text only: the rotary position of every row is
    /// its sequence index plus the state's `rope_delta`.
    pub fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_with_vision(ctx, state, s, tokens, draw, None)
    }

    /// [`Self::prefill`] for a prompt that may carry images: `tokens` are fed
    /// at `state.pos` as sequence indices into `vision.positions`, every
    /// row takes its own 3-axis rotary position, the placeholders' embedding
    /// rows are replaced by the images' merged rows (in the trunk and in the
    /// draft head's catch-up), and the state's `rope_delta` becomes the
    /// prompt's. Without `vision` this is the text path, untouched.
    pub fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, s, tokens, draw, vision, None).map(drop)
    }

    /// [`Self::prefill_with_vision`] without a draw that stops before the
    /// first chunk at which `stop` returns true (checked before every chunk,
    /// the first included). Returns the tokens fed, a whole number of chunks
    /// unless all of them. The state is then at rest at that position, as
    /// after a prefill of exactly those tokens: positions, n-gram history
    /// and convolution slot advance per completed chunk, and a staged-ahead
    /// next chunk only wrote scratch.
    pub fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        vision: Option<&VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        self.prefill_chunks(ctx, state, s, tokens, None, vision, Some(stop))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
        stop: Option<&dyn Fn() -> bool>,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prompt");
        ensure!(state.spec.is_none(), "prefill during a pending speculative step");
        // The embedding gathers index the table by id: none past it.
        let vocab = self.config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            anyhow::bail!("token id {bad} is outside the vocabulary of {vocab}");
        }
        state.draft_vocab.note(state.pos, tokens);
        let h = self.config.hidden_size;
        if let Some(v) = vision {
            let n = v.positions.len();
            ensure!(
                state.pos + tokens.len() <= n,
                "the prompt's positions cover {n} tokens, the prefill feeds {}..{}",
                state.pos,
                state.pos + tokens.len()
            );
            for image in v.images {
                ensure!(
                    image.span.end() <= n,
                    "image span {}..{} exceeds the prompt of {n} tokens",
                    image.span.start,
                    image.span.end()
                );
                ensure!(
                    image.rows.shape() == [image.span.len, h]
                        && image.rows.dtype() == DType::BF16,
                    "image rows are {:?} {:?}, the span at {} needs bf16 [{}, {h}]",
                    image.rows.shape(),
                    image.rows.dtype(),
                    image.span.start,
                    image.span.len
                );
            }
            state.rope_delta = v.positions.rope_delta;
        }
        let alloc_started = std::time::Instant::now();
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        self.ensure_prefill_scratch(ctx, s, tokens.len())?;
        let alloc_secs = alloc_started.elapsed().as_secs_f64();
        crate::stats::record(|c| c.prefill.alloc_secs += alloc_secs);
        let s = &*s;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing after growth"))?;
        let ple_w = self.weights.layers.iter().find_map(|l| l.ple.as_deref());
        let ratio = self.config.indexer.compress_ratio;
        let mut remaining = tokens.len();
        let profile = std::env::var_os("LILY_PROFILE").is_some();
        #[cfg(target_os = "linux")]
        if let Some(ane) = self.weights.ane_prefill.as_ref().filter(|a| {
            a.pipeline_enabled
                && a.dmabuf_sync
                && a.has_any_healthy_mixer()
                && tokens.len() >= a.pipeline_min_mb.saturating_mul(2)
        }) && vision.is_none()
            && self.weights.dflash2.is_none()
            && s.expert_log.is_none()
            && s.expert_pred.is_none()
            && s.trunk_log.is_none()
            && s.hidden_log.is_none()
            && let Some(pipe) = s.prefill_pipe.as_ref()
        {
            let mut offset = 0usize;
            let mut fed = 0usize;
            while offset < tokens.len() {
                if stop.is_some_and(|stop| stop()) {
                    return Ok(fed);
                }
                let rem = tokens.len() - offset;
                match crate::qwen4exp::ane_prefill::plan_ane_pipeline_step(
                    rem,
                    self.prefill_chunk,
                    ane.pipeline_min_mb,
                ) {
                    crate::qwen4exp::ane_prefill::PrefillStepPlan::Pipelined {
                        m_a,
                        m_b,
                    } => {
                        let step_len = m_a + m_b;
                        let chunk_a = &tokens[offset..offset + m_a];
                        let chunk_b = &tokens[offset + m_a..offset + step_len];
                        let is_last = offset + step_len == tokens.len();
                        let embed_started = std::time::Instant::now();
                        let ps_a = capacity.chunk(chunk_a)?;
                        let ps_b =
                            pipe.microbatch_b_view(&self.config, capacity, chunk_b)?;
                        let embed_secs = embed_started.elapsed().as_secs_f64();
                        let staged = std::time::Instant::now();
                        if let (Some(w), Some(p_a), Some(p_b), Some(pst)) =
                            (ple_w, &ps_a.ple, &ps_b.ple, &state.ple)
                        {
                            self.stage_ngram(w, p_a, chunk_a, pst.hist)?;
                            let hist_mid = NgramHasher::advance(pst.hist, chunk_a);
                            self.stage_ngram(w, p_b, chunk_b, hist_mid)?;
                        }
                        let ngram_secs = staged.elapsed().as_secs_f64();
                        let started = std::time::Instant::now();
                        self.run_prefill_ane_pipelined(
                            ctx,
                            state,
                            s,
                            &ps_a,
                            &ps_b,
                            pipe,
                            if is_last { draw } else { None },
                            ane,
                        )?;
                        let total_secs = started.elapsed().as_secs_f64();
                        crate::stats::record(|c| {
                            c.prefill.chunks += 2;
                            c.prefill.ngram_secs += ngram_secs + embed_secs;
                            c.prefill.gpu_secs += total_secs;
                        });
                        if profile {
                            eprintln!(
                                "profile prefill (ANE pipeline) m={m_a}+{m_b}: total {:.2} ms, ngram {:.2} ms, ids/embedding {:.2} ms",
                                total_secs * 1e3,
                                ngram_secs * 1e3,
                                embed_secs * 1e3,
                            );
                        }
                        state.pos += step_len;
                        fed += step_len;
                        offset += step_len;
                        if let Some(pst) = &mut state.ple {
                            pst.hist = NgramHasher::advance(
                                NgramHasher::advance(pst.hist, chunk_a),
                                chunk_b,
                            );
                        }
                        state.conv_slot = 1 - state.conv_slot;
                    }
                    crate::qwen4exp::ane_prefill::PrefillStepPlan::Single(m) => {
                        let chunk = &tokens[offset..offset + m];
                        let is_last = offset + m == tokens.len();
                        let embed_started = std::time::Instant::now();
                        let ps = capacity.chunk(chunk)?;
                        let embed_secs = embed_started.elapsed().as_secs_f64();
                        let staged = std::time::Instant::now();
                        if let (Some(w), Some(p), Some(pst)) =
                            (ple_w, &ps.ple, &state.ple)
                        {
                            self.stage_ngram(w, p, chunk, pst.hist)?;
                        }
                        let ngram_secs = staged.elapsed().as_secs_f64();
                        let mode = BatchMode::Prefill {
                            draw: if is_last { draw } else { None },
                            vision: None,
                            dflash2_tail: 0,
                        };
                        let started = std::time::Instant::now();
                        if m >= ane.min_rows {
                            self.run_prefill_ane(ctx, state, s, &ps, mode, ane)?;
                            let total_secs = started.elapsed().as_secs_f64();
                            crate::stats::record(|c| {
                                c.prefill.chunks += 1;
                                c.prefill.ngram_secs += ngram_secs + embed_secs;
                                c.prefill.gpu_secs += total_secs;
                            });
                            if profile {
                                eprintln!(
                                    "profile prefill (ANE) m={m}: total {:.2} ms, ngram {:.2} ms, ids/embedding {:.2} ms",
                                    total_secs * 1e3,
                                    ngram_secs * 1e3,
                                    embed_secs * 1e3,
                                );
                            }
                        } else {
                            let encoded =
                                self.encode_batch(ctx, state, s, &ps, mode)?;
                            let encoded_at = std::time::Instant::now();
                            let completed = encoded.commit()?.wait_retain()?;
                            let timing = completed.timing().ok();
                            let gpu_secs = timing
                                .map_or(0.0, |t| t.gpu_end_secs - t.gpu_start_secs);
                            let submitted_secs = encoded_at.elapsed().as_secs_f64();
                            let encode_secs = (encoded_at - started).as_secs_f64();
                            crate::stats::record(|c| {
                                c.prefill.chunks += 1;
                                c.prefill.ngram_secs += ngram_secs + embed_secs;
                                c.prefill.encode_secs += encode_secs;
                                c.prefill.gpu_secs += gpu_secs;
                                c.prefill.wait_secs +=
                                    (submitted_secs - gpu_secs).max(0.0);
                            });
                        }
                        state.pos += m;
                        fed += m;
                        offset += m;
                        if let Some(pst) = &mut state.ple {
                            pst.hist = NgramHasher::advance(pst.hist, chunk);
                        }
                        state.conv_slot = 1 - state.conv_slot;
                    }
                }
            }
            return Ok(fed);
        }
        #[cfg(target_os = "linux")]
        let use_ane_any = self
            .weights
            .ane_prefill
            .as_ref()
            .is_some_and(|a| tokens.len().min(self.prefill_chunk) >= a.min_rows);
        #[cfg(not(target_os = "linux"))]
        let use_ane_any = false;
        // Staging ahead: while the GPU runs chunk k from one staging buffer,
        // the host stages chunk k+1's rows into the other (a paged table's
        // cold rows are SSD reads, and a chunk's gather is a tenth of its
        // GPU time). Buffer k % 2 serves chunk k; chunk k+1's buffer was
        // last read by chunk k-1, which completed before chunk k was
        // committed. The rows are the same ones the unpipelined loop
        // gathers: chunk k+1's ids follow the history advanced over chunk k.
        let ahead = !use_ane_any
            && self.ngram_ahead
            && tokens.len() > self.prefill_chunk
            && ple_w.is_some_and(|w| w.table.is_paged())
            && capacity.ple.as_ref().is_some_and(|p| p.stage_alt.is_some());
        let buffer = |k: usize| if ahead { k % 2 } else { 0 };
        let mut staged_ahead = false;
        let cancelled = || stop.is_some_and(|stop| stop());
        let feed = |k: usize, chunk: &[u32], next: Option<&[u32]>| {
            // The ids, and with a paged embedding the chunk's rows from the
            // file (on the critical path: counted with the staging).
            let embed_started = std::time::Instant::now();
            let mut ps = capacity.chunk(chunk)?;
            let embed_secs = embed_started.elapsed().as_secs_f64();
            ps.ple = capacity
                .ple
                .as_ref()
                .map(|p| p.rows_on(chunk.len(), buffer(k)))
                .transpose()?;
            let staged = std::time::Instant::now();
            if !staged_ahead
                && let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple)
            {
                self.stage_ngram(w, p, chunk, pst.hist)?;
            }
            let ngram_secs = staged.elapsed().as_secs_f64();
            remaining -= chunk.len();
            let chunk_vision = match vision {
                Some(v) => {
                    // The rows this chunk's kernels rope: its own, the head's
                    // catch-up row one before it, and the first token of
                    // every block the chunk or the head completes, which lies
                    // at most `ratio - 1` before that row.
                    let pos = state.pos;
                    let lo = pos.saturating_sub(1) / ratio * ratio;
                    let hi = pos + chunk.len();
                    let positions = ps.positions.view(0, &[hi - lo, 3])?;
                    positions
                        .write_bytes(bytemuck::cast_slice(&v.positions.flat(lo..hi)))?;
                    Some(PrefillVision { positions, base: lo, images: v.images })
                }
                None => None,
            };
            // Interruptible prefills (e.g. live server) may cancel at any chunk
            // boundary and publish that prefix as a resumable session, so keep
            // the trailing sliding window materialized at every chunk when
            // `stop` is present. Non-interruptible prefills can skip prefix
            // chunks that will be evicted before generation begins.
            let dflash2_tail = self.weights.dflash2.as_ref().map_or(0, |df| {
                if stop.is_some() {
                    chunk.len().min(df.config.sliding_window)
                } else {
                    df.config.sliding_window.saturating_sub(remaining).min(chunk.len())
                }
            });
            let mode = BatchMode::Prefill {
                draw: if remaining == 0 { draw } else { None },
                vision: chunk_vision.as_ref(),
                dflash2_tail,
            };
            let started = std::time::Instant::now();
            #[cfg(target_os = "linux")]
            let ran_ane = if let Some(ane) =
                self.weights.ane_prefill.as_ref().filter(|a| chunk.len() >= a.min_rows)
            {
                self.run_prefill_ane(ctx, state, s, &ps, mode, ane)?;
                let total_secs = started.elapsed().as_secs_f64();
                crate::stats::record(|c| {
                    c.prefill.chunks += 1;
                    c.prefill.ngram_secs += ngram_secs + embed_secs;
                    c.prefill.gpu_secs += total_secs;
                });
                if profile {
                    eprintln!(
                        "profile prefill (ANE) m={}: total {:.2} ms, ngram {:.2} ms, ids/embedding {:.2} ms",
                        chunk.len(),
                        total_secs * 1e3,
                        ngram_secs * 1e3,
                        embed_secs * 1e3
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ran_ane = false;
            if !ran_ane {
                let encoded = self.encode_batch(ctx, state, s, &ps, mode)?;
                let encoded_at = std::time::Instant::now();
                let pending = encoded.commit()?;
                // The next chunk's rows, while this one runs.
                let next = next.filter(|_| ahead);
                staged_ahead = false;
                let mut ahead_span = None;
                if let (Some(next), Some(w), Some(cap), Some(pst)) =
                    (next, ple_w, &capacity.ple, &state.ple)
                {
                    let from = crate::metal::host_secs();
                    let p = cap.rows_on(next.len(), buffer(k + 1))?;
                    self.stage_ngram(
                        w,
                        &p,
                        next,
                        NgramHasher::advance(pst.hist, chunk),
                    )?;
                    ahead_span = Some((from, crate::metal::host_secs()));
                    staged_ahead = true;
                }
                let completed = pending.wait_retain()?;
                // The span from the commit feedback, which arrives a few tens of
                // microseconds after completion; the request's timings split the
                // chunk's wall time into host, GPU and waiting with it.
                let timing = completed.timing().ok();
                let gpu_secs =
                    timing.map_or(0.0, |t| t.gpu_end_secs - t.gpu_start_secs);
                // What of the staging ahead outlasted the chunk kept the GPU
                // idle: exposed, and not waiting. Without GPU timestamps the
                // whole of it counts as exposed.
                let (ahead_exposed, ahead_hidden) = match ahead_span {
                    Some((from, to)) => {
                        let exposed = match timing {
                            Some(t) => {
                                (to - t.gpu_end_secs.max(from)).clamp(0.0, to - from)
                            }
                            None => to - from,
                        };
                        (exposed, to - from - exposed)
                    }
                    None => (0.0, 0.0),
                };
                let submitted_secs = encoded_at.elapsed().as_secs_f64();
                let encode_secs = (encoded_at - started).as_secs_f64();
                crate::stats::record(|c| {
                    c.prefill.chunks += 1;
                    c.prefill.ngram_secs += ngram_secs + ahead_exposed + embed_secs;
                    c.gather.hidden_secs += ahead_hidden;
                    c.prefill.encode_secs += encode_secs;
                    c.prefill.gpu_secs += gpu_secs;
                    c.prefill.wait_secs +=
                        (submitted_secs - gpu_secs - ahead_exposed).max(0.0);
                });
                if profile {
                    eprintln!(
                        "profile prefill m={}: encode {:.2} ms, gpu {:.2} ms, total {:.2} ms, ngram {:.2} ms exposed, {:.2} ms ahead, ids/embedding {:.2} ms",
                        chunk.len(),
                        encode_secs * 1e3,
                        gpu_secs * 1e3,
                        started.elapsed().as_secs_f64() * 1e3,
                        (ngram_secs + ahead_exposed) * 1e3,
                        ahead_hidden * 1e3,
                        embed_secs * 1e3
                    );
                }
            }
            state.pos += chunk.len();
            if let Some(pst) = &mut state.ple {
                pst.hist = NgramHasher::advance(pst.hist, chunk);
            }
            // The chunk's recurrent kernels wrote the other window buffers.
            state.conv_slot = 1 - state.conv_slot;
            Ok(())
        };
        prefill::with_lookahead(tokens, self.prefill_chunk, &cancelled, feed)
    }

    /// Prefill chunk execution offloading GDN/Attention dense projections and
    /// shared-expert SwiGLU FFNs onto Linux `accel/ane`, chaining Borealis <->
    /// ANE in-kernel via `dma-buf` + `SYNC_FD` fences through `PendingRing`.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn run_prefill_ane<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
        ane: &crate::qwen4exp::ane_prefill::Qwen4AnePrefill,
    ) -> Result<()> {
        let m = ps.m;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let (draw, vision, dflash2_tail) = match mode {
            BatchMode::Prefill { draw, vision, dflash2_tail } => {
                (draw, vision, dflash2_tail)
            }
            BatchMode::Verify { .. } => {
                anyhow::bail!("run_prefill_ane called with BatchMode::Verify")
            }
        };
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };
        self.set_cache_position(None);

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = self.begin_batched(ctx, m)?;
        pass.set_label("prefill");

        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps.ids, &ps.x)?;
        }
        if let Some(v) = vision {
            let overrides = row_overrides(v.images, pos, m, h)?;
            if !overrides.is_empty() {
                pass.level_barrier(&[&ps.x])?;
                override_rows(ctx, &pass, &ps.x, &overrides, h)?;
            }
        }
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let run_ane_layer = |mut pass: ComputePass<'a>,
                             ring: &mut crate::ane_ffn::PendingRing<'a>,
                             layer_index: usize,
                             mut pending_inject: bool,
                             allow_defer_next: bool|
         -> Result<(ComputePass<'a>, bool)> {
            let layer = &self.weights.layers[layer_index];
            let lstate = &state.layers[layer_index];
            let ple = match (&layer.ple, &ps.ple, &state.ple) {
                (Some(w), Some(p), Some(pst)) => Some((w.as_ref(), p, pst)),
                _ => None,
            };
            if let Some((w, p, pst)) = ple {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                self.ple_batched(
                    ctx, &pass, w, p, pst, conv_slot, &ps.hyper, s, ps, None,
                )?;
            }

            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                s,
                ps,
                pending_inject,
            )?;
            if dflash2_tail > 0
                && let (Some(df), Some(dsc)) = (&self.weights.dflash2, &s.dflash2)
                && let Some(tap) = df.config.tap_index_at_layer_entry(layer_index)
            {
                let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                let skip = m - tail;
                crate::kernels::dflash2::pack_aux_bf16(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    &dsc.aux_prefill,
                    h,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    tail,
                )?;
            }
            match (&layer.mixer, lstate) {
                (Mixer::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    if ane.has_mixer_in(layer_index) {
                        let qkv_w = cfg.gdn_conv_channels();
                        let z_w =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            m,
                            &[(&ps.qkv, 0, qkv_w), (&ps.z, qkv_w, z_w)],
                            |p| {
                                project_mat(
                                    ctx,
                                    p,
                                    &ps.hc.mixed,
                                    &w.in_proj_a,
                                    &ps.a,
                                    &s.dequant,
                                )?;
                                project_mat(
                                    ctx,
                                    p,
                                    &ps.hc.mixed,
                                    &w.in_proj_b,
                                    &ps.b,
                                    &s.dequant,
                                )
                            },
                            |p, row_start, row_count| {
                                let x_sl =
                                    ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                                let qkv_sl = ps
                                    .qkv
                                    .view(row_start * qkv_w, &[row_count, qkv_w])?;
                                let z_sl =
                                    ps.z.view(row_start * z_w, &[row_count, z_w])?;
                                project_mat(
                                    ctx,
                                    p,
                                    &x_sl,
                                    &w.in_proj_qkv,
                                    &qkv_sl,
                                    &s.dequant,
                                )?;
                                project_mat(
                                    ctx,
                                    p,
                                    &x_sl,
                                    &w.in_proj_z,
                                    &z_sl,
                                    &s.dequant,
                                )
                            },
                        )?;
                    } else {
                        project_stack_or_slices(
                            ctx,
                            &pass,
                            &ps.hc.mixed,
                            &w.in_proj,
                            &ps.stack,
                            [
                                (&w.in_proj_qkv, &ps.qkv),
                                (&w.in_proj_z, &ps.z),
                                (&w.in_proj_a, &ps.a),
                                (&w.in_proj_b, &ps.b),
                            ],
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
                    }
                    self.gdn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps,
                        gdn_st,
                        conv_windows,
                        conv_slot,
                        None,
                    )?;
                    if ane.has_mixer_out(layer_index) {
                        let gdn_inner =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.gdn_gated,
                            &ps.branch_out,
                            m,
                            |p, row_start, row_count| {
                                let x_sl = ps.gdn_gated.view(
                                    row_start * gdn_inner,
                                    &[row_count, gdn_inner],
                                )?;
                                let out_sl = ps
                                    .branch_out
                                    .view(row_start * h, &[row_count, h])?;
                                project_mat(
                                    ctx,
                                    p,
                                    &x_sl,
                                    &w.out_proj,
                                    &out_sl,
                                    &s.dequant,
                                )
                            },
                        )?;
                    } else {
                        project_mat(
                            ctx,
                            &pass,
                            &ps.gdn_gated,
                            &w.out_proj,
                            &ps.branch_out,
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&ps.branch_out])?;
                    }
                }
                (
                    Mixer::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    if ane.has_mixer_in(layer_index) {
                        let qg_w = 2 * cfg.num_attention_heads * cfg.head_dim;
                        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            m,
                            &[
                                (&ps.qg, 0, qg_w),
                                (&ps.k_new, qg_w, kv_w),
                                (&ps.v_new, qg_w + kv_w, kv_w),
                            ],
                            |p| {
                                project_mat(
                                    ctx,
                                    p,
                                    &ps.hc.mixed,
                                    &w.indexer.qk_proj,
                                    &ps.idx_qk,
                                    &s.dequant,
                                )
                            },
                            |p, row_start, row_count| {
                                let x_sl =
                                    ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                                let qg_sl =
                                    ps.qg.view(row_start * qg_w, &[row_count, qg_w])?;
                                let k_sl = ps
                                    .k_new
                                    .view(row_start * kv_w, &[row_count, kv_w])?;
                                let v_sl = ps
                                    .v_new
                                    .view(row_start * kv_w, &[row_count, kv_w])?;
                                project_mat(
                                    ctx, p, &x_sl, &w.q_proj, &qg_sl, &s.dequant,
                                )?;
                                project_mat(
                                    ctx, p, &x_sl, &w.k_proj, &k_sl, &s.dequant,
                                )?;
                                project_mat(ctx, p, &x_sl, &w.v_proj, &v_sl, &s.dequant)
                            },
                        )?;
                    } else {
                        let grouped = crate::moe_ffn::gguf_project_sets(
                            ctx,
                            &pass,
                            &ps.hc.mixed,
                            &[
                                (&w.q_proj, &ps.qg),
                                (&w.k_proj, &ps.k_new),
                                (&w.v_proj, &ps.v_new),
                                (&w.indexer.qk_proj, &ps.idx_qk),
                            ],
                        )?;
                        if !grouped {
                            project_stack_or_slices(
                                ctx,
                                &pass,
                                &ps.hc.mixed,
                                &w.qkv_proj,
                                &ps.stack,
                                [
                                    (&w.q_proj, &ps.qg),
                                    (&w.k_proj, &ps.k_new),
                                    (&w.v_proj, &ps.v_new),
                                ],
                                &s.dequant,
                            )?;
                            project_mat(
                                ctx,
                                &pass,
                                &ps.hc.mixed,
                                &w.indexer.qk_proj,
                                &ps.idx_qk,
                                &s.dequant,
                            )?;
                        }
                        pass.level_barrier(&[
                            &ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk,
                        ])?;
                    }
                    self.attn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        AttnPos::host(pos),
                        cfg.rope_parameters.rope_theta,
                        rope,
                    )?;
                    if ane.has_mixer_out(layer_index) {
                        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
                        let h = cfg.hidden_size;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.attn_gated,
                            &ps.branch_out,
                            m,
                            |p, row_start, row_count| {
                                let x_sl = ps
                                    .attn_gated
                                    .view(row_start * attn_hq, &[row_count, attn_hq])?;
                                let out_sl = ps
                                    .branch_out
                                    .view(row_start * h, &[row_count, h])?;
                                project_mat(
                                    ctx, p, &x_sl, &w.o_proj, &out_sl, &s.dequant,
                                )
                            },
                        )?;
                    } else {
                        project_mat(
                            ctx,
                            &pass,
                            &ps.attn_gated,
                            &w.o_proj,
                            &ps.branch_out,
                            &s.dequant,
                        )?;
                        pass.level_barrier(&[&ps.branch_out])?;
                    }
                }
                _ => anyhow::bail!("layer/state kind mismatch"),
            }
            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                s,
                ps,
                true,
            )?;
            let moe_io = PrefillMoeIo {
                x: &ps.hc.mixed,
                out: &ps.branch_out,
                stack: &ps.stack,
                mlp_gate: &ps.mlp_gate,
                mlp_up: &ps.mlp_up,
                mlp_act: &ps.mlp_act,
                dequant: &s.dequant,
                hc_inject: None,
            };
            if ane.has_shared_ffn(layer_index) && layer.ffn.expert_gate.gguf().is_some()
            {
                let (next_pass, shared_state) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m),
                    layer_index,
                    &ps.hc.mixed,
                    m,
                )?;
                let shared_state_cell = std::cell::RefCell::new(shared_state);
                let ring_cell = std::cell::RefCell::new(ring);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    next_pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io,
                    &ps.moe,
                    |p, shared_out| {
                        ane.advance_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            shared_out,
                            m,
                            &mut shared_state_cell.borrow_mut(),
                        )
                    },
                    |p, shared_out| {
                        ane.finish_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m),
                            layer_index,
                            &ps.hc.mixed,
                            shared_out,
                            m,
                            &mut shared_state_cell.borrow_mut(),
                        )
                    },
                )?;
            } else {
                prefill_moe(ctx, &pass, &moe_dims(cfg), &layer.ffn, &moe_io, &ps.moe)?;
            }
            pass.level_barrier(&[&ps.branch_out])?;
            self.encode_read_check(
                ctx,
                &pass,
                s,
                layer_index,
                &ps.hyper,
                pos,
                ps.m,
                false,
            )?;
            let hc_mean_tap = (dflash2_tail > 0)
                .then(|| {
                    self.weights
                        .dflash2
                        .as_ref()
                        .and_then(|df| df.config.tap_index_at_layer_exit(layer_index))
                })
                .flatten();
            let defer_inject = allow_defer_next
                && layer_index + 1 < self.weights.layers.len()
                && self.weights.layers[layer_index + 1].ple.is_none()
                && s.expert_log.is_none()
                && s.trunk_log.is_none()
                && hc_mean_tap.is_none();
            if defer_inject {
                Ok((pass, true))
            } else {
                hc_inject_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &ps.branch_out,
                    &ps.hc.inj,
                    h,
                    g,
                )?;
                pass.level_barrier(&[&ps.hyper])?;
                if let (Some(tap), Some(df), Some(dsc)) =
                    (hc_mean_tap, &self.weights.dflash2, &s.dflash2)
                {
                    let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                    let skip = m - tail;
                    crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                        ctx,
                        &pass,
                        &ps.hyper,
                        &dsc.aux_prefill,
                        h,
                        g,
                        df.config.target_layer_ids.len(),
                        tap,
                        skip,
                        tail,
                    )?;
                    pass.level_barrier(&[&dsc.aux_prefill])?;
                }
                self.encode_routing_log(
                    ctx,
                    &pass,
                    s,
                    layer_index,
                    &ps.hc.mixed,
                    &ps.hyper,
                    &ps.moe.indices,
                    pos,
                    m,
                    false,
                )?;
                self.encode_trunk_log(ctx, &pass, s, ps, layer_index, pos)?;
                Ok((pass, false))
            }
        };

        let mut pending_inject = false;
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let lp = ps.loop_prefill.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_prefill scratch missing for looped ANE prefill")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            // Pre-core [0..cs)
            for lid in 0..cs {
                (pass, pending_inject) =
                    run_ane_layer(pass, &mut ring, lid, pending_inject, lid + 1 < cs)?;
            }
            copy_words(ctx, &pass, &ps.hyper, &lp.anchor_h)?;
            pass.level_barrier(&[&lp.anchor_h, &ps.hyper])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp)?;

            // Core Pass 0 (commit_p1 permanent KV / GDN state)
            for lid in cs..ce {
                (pass, pending_inject) =
                    run_ane_layer(pass, &mut ring, lid, pending_inject, lid + 1 < ce)?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, 1 - conv_slot, true)?;
            sidecar.snapshot_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;
            copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, &pass, &ps.hyper, &lp.out_h)?;
                loop_hc_syndrome(ctx, &pass, &ps.hyper, &lp.syn1, m, h, g)?;
                pass.level_barrier(&[&lp.s_prev, &lp.out_h, &lp.syn1, &ps.hyper])?;
            } else {
                pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
            }

            // Extra core passes p = 1..T
            let extra = sidecar.num_passes - 1;
            let work = lp.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_prefill(ctx, &pass, &state.layers, lp)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp.anchor_h,
                    &lp.s_prev,
                    &ps.hyper,
                    &work,
                    m,
                    true,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx, &pass, pass_idx, lid, &ps.hyper, &lp.s_prev, &work, m,
                            true,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    (pass, pending_inject) = run_ane_layer(
                        pass,
                        &mut ring,
                        lid,
                        pending_inject,
                        allow_defer,
                    )?;
                }
                sidecar.barrier_core_state(
                    &pass,
                    &state.layers,
                    1 - conv_slot,
                    true,
                )?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
                        loop_hc_syndrome(ctx, &pass, &ps.hyper, &lp.syn2, m, h, g)?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &lp.out_h,
                            &ps.hyper,
                            &lp.syn1,
                            &lp.syn1,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &lp.s_prev, &lp.syn2, &lp.out_h, &ps.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps.hyper,
                            &lp.out_h,
                            &lp.syn1,
                            &lp.syn2,
                            m,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&ps.hyper, &lp.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &ps.hyper, &lp.s_prev)?;
                    pass.level_barrier(&[&lp.s_prev, &ps.hyper])?;
                }
            }
            sidecar.restore_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos,
                m,
                ratio,
                lp,
            )?;

            // Coda [ce..num_layers)
            for lid in ce..num_layers {
                (pass, pending_inject) = run_ane_layer(
                    pass,
                    &mut ring,
                    lid,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        } else {
            for lid in 0..num_layers {
                (pass, pending_inject) = run_ane_layer(
                    pass,
                    &mut ring,
                    lid,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        }

        self.encode_hidden_log(ctx, &pass, s, ps, pos)?;
        if let Some(draw) = draw {
            gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode(ctx, &pass, &self.weights.final_mixer, s)?;
            linear_gemv(ctx, &pass, &self.weights.lm_head, &s.hc.mixed, &s.logits)?;
            pass.level_barrier(&[&s.logits])?;
            let out = s.next_token.view(0, &[1])?;
            sample_f32(
                ctx,
                &pass,
                &s.logits,
                &s.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            pass.level_barrier(&[&s.next_token])?;
        }
        if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
            let images = vision.map_or(&[][..], |v| v.images);
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos, s, ps, rope, images)?;
        }
        if dflash2_tail > 0
            && let (Some(df), Some(dst), Some(dsc)) =
                (&self.weights.dflash2, &state.dflash2, &s.dflash2)
        {
            let tail = dflash2_tail.min(df.config.sliding_window).min(m);
            pass.level_barrier(&[&dsc.aux_prefill, &s.dequant])?;
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_prefill,
                tail,
                Arg::Const(tail),
                pos + m - tail,
                0,
                &s.dequant,
            )?;
        }
        // Confirm all in-flight ANE completion fences before submitting the
        // final pass that depends on the last layer's ANE output semaphore so
        // an ANE timeout cannot fault the Vulkan queue watcher.
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    /// 2-microbatch (`A`/`B`) GPU<->ANE pipelined prefill path (disable via
    /// `LILY_ANE_PIPELINE=0`): drives microbatch `A` (`pos..pos+m_a`) and
    /// microbatch `B` (`pos+m_a..pos+m_a+m_b`) through each layer in causal
    /// order so ANE dense projections (`mixer_in`, `mixer_out`, `shared_ffn`)
    /// overlap GPU GDN/Attention and routed MoE across all four stages:
    ///
    /// - Stage 1: GPU `GDN/Attn_core(A)` overlaps ANE `mixer_in(B)`
    /// - Stage 2: GPU `GDN/Attn_core(B)` overlaps ANE `mixer_out(A)`
    /// - Stage 3: GPU `MoE(A)` overlaps ANE `mixer_out(B)` + `shared_ffn(A)`
    /// - Stage 4: GPU `MoE(B)` overlaps ANE `shared_ffn(B)` + next-layer
    ///   `mixer_in(A)`
    ///
    /// GDN conv windows bridge `A -> B` through `pipe.mid_conv_window` so
    /// `conv_windows[conv_slot]` stays read-only across looped `commit_p1`
    /// passes and `conv_windows[1 - conv_slot]` holds the exact post-`(A+B)`
    /// window.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn run_prefill_ane_pipelined<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        ps_a: &PrefillScratch,
        ps_b: &PrefillScratch,
        pipe: &PrefillPipelineScratch,
        draw: Option<Draw<'_>>,
        ane: &crate::qwen4exp::ane_prefill::Qwen4AnePrefill,
    ) -> Result<()> {
        let (m_a, m_b) = (ps_a.m, ps_b.m);
        let m_max = m_a.max(m_b);
        let m_total = m_a + m_b;
        ensure!(
            state.pos + m_total <= state.capacity,
            "sequence full ({})",
            state.capacity
        );
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let qkv_w = cfg.gdn_conv_channels();
        let gdn_inner = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let qg_w = 2 * cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
        let pos_a = state.pos;
        let pos_b = state.pos + m_a;
        let conv_slot = state.conv_slot;
        let rope = Rope::Delta(state.rope_delta);
        let mid_conv = &pipe.mid_conv_window;
        let total_moe_stages: usize =
            if crate::kernels::qwen_gguf::use_g16_kernels(ctx) { 3 } else { 2 };
        self.set_cache_position(None);

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = self.begin_batched(ctx, m_max)?;
        pass.set_label("prefill_ane_pipe");

        // Embedding + 4-stream HC broadcast for A then B (sharing `ps.x` when
        // embeddings are resident in GPU weights).
        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps_a.ids, &ps_a.x)?;
            pass.level_barrier(&[&ps_a.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_a.x, &ps_a.hyper, h, g)?;
        pass.level_barrier(&[&ps_a.hyper, &ps_a.x])?;
        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps_b.ids, &ps_b.x)?;
            pass.level_barrier(&[&ps_b.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_b.x, &ps_b.hyper, h, g)?;
        pass.level_barrier(&[&ps_b.hyper])?;

        struct PipeCarry {
            pending_inject_a: bool,
            pending_inject_b: bool,
            prefetched_mixer_in_a:
                Option<(usize, crate::qwen4exp::ane_prefill::AneProjState)>,
        }

        let sidecar_opt =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1);
        let lp_a_opt = ps_a.loop_prefill.as_ref();
        let lp_b_opt = pipe.loop_pipe.as_ref().map(|lp| lp.rows(m_b)).transpose()?;

        let run_gpu_mixer_in = |pass: &ComputePass<'a>,
                                layer: &LayerWeights,
                                ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    project_stack_or_slices(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &w.in_proj,
                        &ps.stack,
                        [
                            (&w.in_proj_qkv, &ps.qkv),
                            (&w.in_proj_z, &ps.z),
                            (&w.in_proj_a, &ps.a),
                            (&w.in_proj_b, &ps.b),
                        ],
                        &s.dequant,
                    )?;
                    pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])
                }
                Mixer::Attn(w) => {
                    let grouped = crate::moe_ffn::gguf_project_sets(
                        ctx,
                        pass,
                        &ps.hc.mixed,
                        &[
                            (&w.q_proj, &ps.qg),
                            (&w.k_proj, &ps.k_new),
                            (&w.v_proj, &ps.v_new),
                            (&w.indexer.qk_proj, &ps.idx_qk),
                        ],
                    )?;
                    if !grouped {
                        project_stack_or_slices(
                            ctx,
                            pass,
                            &ps.hc.mixed,
                            &w.qkv_proj,
                            &ps.stack,
                            [
                                (&w.q_proj, &ps.qg),
                                (&w.k_proj, &ps.k_new),
                                (&w.v_proj, &ps.v_new),
                            ],
                            &s.dequant,
                        )?;
                        project_mat(
                            ctx,
                            pass,
                            &ps.hc.mixed,
                            &w.indexer.qk_proj,
                            &ps.idx_qk,
                            &s.dequant,
                        )?;
                    }
                    pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])
                }
            }
        };

        let run_gpu_mixer_out = |pass: &ComputePass<'a>,
                                 layer: &LayerWeights,
                                 ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                Mixer::Gdn(w) => {
                    project_mat(
                        ctx,
                        pass,
                        &ps.gdn_gated,
                        &w.out_proj,
                        &ps.branch_out,
                        &s.dequant,
                    )?;
                }
                Mixer::Attn(w) => {
                    project_mat(
                        ctx,
                        pass,
                        &ps.attn_gated,
                        &w.o_proj,
                        &ps.branch_out,
                        &s.dequant,
                    )?;
                }
            }
            pass.level_barrier(&[&ps.branch_out])
        };

        let prep_attn_read = |pass: &ComputePass<'a>,
                              lid: usize,
                              ps: &PrefillScratch,
                              mut pending_inject: bool,
                              mixer_pass_idx: Option<usize>,
                              is_b: bool|
         -> Result<()> {
            let layer = &self.weights.layers[lid];
            if let (Some(sc), Some(pi)) = (sidecar_opt, mixer_pass_idx)
                && sc.has_mixer(lid)
            {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                let lp_a = lp_a_opt.ok_or_else(|| {
                    anyhow::anyhow!("loop_prefill scratch missing for CrossPassMixer")
                })?;
                let s_prev = if is_b {
                    &lp_b_opt
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "loop_pipe scratch missing for CrossPassMixer"
                            )
                        })?
                        .s_prev
                } else {
                    &lp_a.s_prev
                };
                let work = lp_a.work_bufs();
                sc.apply_mixer(
                    ctx, pass, pi, lid, &ps.hyper, s_prev, &work, ps.m, true,
                )?;
            }
            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
                if pending_inject {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &ps.hyper,
                        &ps.branch_out,
                        &ps.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps.hyper])?;
                    pending_inject = false;
                }
                let mid_ple = pipe.mid_ple_conv_window.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("mid_ple_conv_window missing for pipelined PLE")
                })?;
                let (ple_in, ple_out) = if is_b {
                    (mid_ple, &pst.conv_windows[1 - conv_slot])
                } else {
                    (&pst.conv_windows[conv_slot], mid_ple)
                };
                self.ple_batched_with_conv(
                    ctx, pass, w, p, ple_in, ple_out, &ps.hyper, s, ps, None,
                )?;
            }
            self.hc_read_batched_after(
                ctx,
                pass,
                &layer.attn_hc,
                &ps.hyper,
                s,
                ps,
                pending_inject,
            )?;
            Ok(())
        };

        let finish_mixer_in_mb =
            |pass: ComputePass<'a>,
             ring: &mut crate::ane_ffn::PendingRing<'a>,
             lid: usize,
             ps: &PrefillScratch,
             st: &mut crate::qwen4exp::ane_prefill::AneProjState|
             -> Result<ComputePass<'a>> {
                let layer = &self.weights.layers[lid];
                match &layer.mixer {
                    Mixer::Gdn(w) => ane.finish_mixer_in_with_gpu(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        lid,
                        &ps.hc.mixed,
                        ps.m,
                        &[(&ps.qkv, 0, qkv_w), (&ps.z, qkv_w, gdn_inner)],
                        st,
                        |p| {
                            project_mat(
                                ctx,
                                p,
                                &ps.hc.mixed,
                                &w.in_proj_a,
                                &ps.a,
                                &s.dequant,
                            )?;
                            project_mat(
                                ctx,
                                p,
                                &ps.hc.mixed,
                                &w.in_proj_b,
                                &ps.b,
                                &s.dequant,
                            )
                        },
                        |p, row_start, row_count| {
                            let x_sl =
                                ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                            let qkv_sl =
                                ps.qkv.view(row_start * qkv_w, &[row_count, qkv_w])?;
                            let z_sl = ps
                                .z
                                .view(row_start * gdn_inner, &[row_count, gdn_inner])?;
                            project_mat(
                                ctx,
                                p,
                                &x_sl,
                                &w.in_proj_qkv,
                                &qkv_sl,
                                &s.dequant,
                            )?;
                            project_mat(ctx, p, &x_sl, &w.in_proj_z, &z_sl, &s.dequant)
                        },
                    ),
                    Mixer::Attn(w) => ane.finish_mixer_in_with_gpu(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        lid,
                        &ps.hc.mixed,
                        ps.m,
                        &[
                            (&ps.qg, 0, qg_w),
                            (&ps.k_new, qg_w, kv_w),
                            (&ps.v_new, qg_w + kv_w, kv_w),
                        ],
                        st,
                        |p| {
                            project_mat(
                                ctx,
                                p,
                                &ps.hc.mixed,
                                &w.indexer.qk_proj,
                                &ps.idx_qk,
                                &s.dequant,
                            )
                        },
                        |p, row_start, row_count| {
                            let x_sl =
                                ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                            let qg_sl =
                                ps.qg.view(row_start * qg_w, &[row_count, qg_w])?;
                            let k_sl =
                                ps.k_new.view(row_start * kv_w, &[row_count, kv_w])?;
                            let v_sl =
                                ps.v_new.view(row_start * kv_w, &[row_count, kv_w])?;
                            project_mat(ctx, p, &x_sl, &w.q_proj, &qg_sl, &s.dequant)?;
                            project_mat(ctx, p, &x_sl, &w.k_proj, &k_sl, &s.dequant)?;
                            project_mat(ctx, p, &x_sl, &w.v_proj, &v_sl, &s.dequant)
                        },
                    ),
                }
            };

        let advance_mixer_in_a =
            |pass: ComputePass<'a>,
             ring: &mut crate::ane_ffn::PendingRing<'a>,
             lid: usize,
             st: &mut crate::qwen4exp::ane_prefill::AneProjState|
             -> Result<ComputePass<'a>> {
                match &self.weights.layers[lid].mixer {
                    Mixer::Gdn(_) => ane.advance_mixer_in(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        lid,
                        &ps_a.hc.mixed,
                        m_a,
                        &[(&ps_a.qkv, 0, qkv_w), (&ps_a.z, qkv_w, gdn_inner)],
                        st,
                    ),
                    Mixer::Attn(_) => ane.advance_mixer_in(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        lid,
                        &ps_a.hc.mixed,
                        m_a,
                        &[
                            (&ps_a.qg, 0, qg_w),
                            (&ps_a.k_new, qg_w, kv_w),
                            (&ps_a.v_new, qg_w + kv_w, kv_w),
                        ],
                        st,
                    ),
                }
            };

        let finish_mixer_out_mb =
            |pass: ComputePass<'a>,
             ring: &mut crate::ane_ffn::PendingRing<'a>,
             lid: usize,
             ps: &PrefillScratch,
             st: &mut crate::qwen4exp::ane_prefill::AneProjState|
             -> Result<ComputePass<'a>> {
                let layer = &self.weights.layers[lid];
                match &layer.mixer {
                    Mixer::Gdn(w) => ane.finish_mixer_out_with_gpu(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        lid,
                        &ps.gdn_gated,
                        &ps.branch_out,
                        ps.m,
                        st,
                        |p, row_start, row_count| {
                            let x_sl = ps
                                .gdn_gated
                                .view(row_start * gdn_inner, &[row_count, gdn_inner])?;
                            let out_sl =
                                ps.branch_out.view(row_start * h, &[row_count, h])?;
                            project_mat(ctx, p, &x_sl, &w.out_proj, &out_sl, &s.dequant)
                        },
                    ),
                    Mixer::Attn(w) => ane.finish_mixer_out_with_gpu(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        lid,
                        &ps.attn_gated,
                        &ps.branch_out,
                        ps.m,
                        st,
                        |p, row_start, row_count| {
                            let x_sl = ps
                                .attn_gated
                                .view(row_start * attn_hq, &[row_count, attn_hq])?;
                            let out_sl =
                                ps.branch_out.view(row_start * h, &[row_count, h])?;
                            project_mat(ctx, p, &x_sl, &w.o_proj, &out_sl, &s.dequant)
                        },
                    ),
                }
            };

        let run_pipelined_layer = |mut pass: ComputePass<'a>,
                                   ring: &mut crate::ane_ffn::PendingRing<'a>,
                                   carry: &mut PipeCarry,
                                   layer_index: usize,
                                   next_lid: Option<usize>,
                                   mixer_pass_idx: Option<usize>|
         -> Result<ComputePass<'a>> {
            let layer = &self.weights.layers[layer_index];
            let lstate = &state.layers[layer_index];
            let has_min = ane.has_mixer_in(layer_index);
            let has_mout = ane.has_mixer_out(layer_index);
            let has_shared = ane.has_shared_ffn(layer_index)
                && layer.ffn.expert_gate.gguf().is_some();
            let prefetch_nlid = next_lid.filter(|&nlid| ane.has_mixer_in(nlid));

            // Fast GPU-only layer path (e.g. pre-core / coda when only core
            // layers are loaded on ANE): runs A then B in one GPU pass, with
            // an early prefetch of `L[next_lid].mixer_in(A)` before running B
            // when entering an ANE layer.
            if !has_min && !has_mout && !has_shared {
                ensure!(
                    carry.prefetched_mixer_in_a.is_none(),
                    "unexpected prefetched mixer_in on GPU-only layer {layer_index}"
                );
                // Microbatch A
                prep_attn_read(
                    &pass,
                    layer_index,
                    ps_a,
                    carry.pending_inject_a,
                    mixer_pass_idx,
                    false,
                )?;
                carry.pending_inject_a = false;
                run_gpu_mixer_in(&pass, layer, ps_a)?;
                match (&layer.mixer, lstate) {
                    (
                        Mixer::Gdn(w),
                        LayerState::Gdn { state: gdn_st, conv_windows },
                    ) => {
                        self.gdn_batched_core_with_conv(
                            ctx,
                            &pass,
                            w,
                            ps_a,
                            gdn_st,
                            &conv_windows[conv_slot],
                            mid_conv,
                            None,
                        )?;
                    }
                    (
                        Mixer::Attn(w),
                        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                    ) => {
                        self.attn_batched_core(
                            ctx,
                            &pass,
                            w,
                            ps_a,
                            k_cache,
                            v_cache,
                            idx_keys,
                            blk_keys,
                            AttnPos::host(pos_a),
                            cfg.rope_parameters.rope_theta,
                            rope,
                        )?;
                    }
                    _ => anyhow::bail!("layer/state kind mismatch"),
                }
                run_gpu_mixer_out(&pass, layer, ps_a)?;
                self.hc_read_batched_after(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_a.hyper,
                    s,
                    ps_a,
                    true,
                )?;
                let moe_io_a = PrefillMoeIo {
                    x: &ps_a.hc.mixed,
                    out: &ps_a.branch_out,
                    stack: &ps_a.stack,
                    mlp_gate: &ps_a.mlp_gate,
                    mlp_up: &ps_a.mlp_up,
                    mlp_act: &ps_a.mlp_act,
                    dequant: &s.dequant,
                    hc_inject: None,
                };
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_a,
                    &ps_a.moe,
                )?;
                pass.level_barrier(&[&ps_a.branch_out])?;
                carry.pending_inject_a = true;

                // Prefetch next ANE layer's mixer_in(A) sub-chunk 0 while B
                // executes this GPU-only layer (does not unpack into shared
                // mixer scratch until next_lid starts).
                if let Some(nlid) = prefetch_nlid {
                    prep_attn_read(
                        &pass,
                        nlid,
                        ps_a,
                        carry.pending_inject_a,
                        mixer_pass_idx,
                        false,
                    )?;
                    carry.pending_inject_a = false;
                    let (next_pass, st) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        ring,
                        |c| self.begin_batched(c, m_max),
                        nlid,
                        &ps_a.hc.mixed,
                        m_a,
                    )?;
                    pass = next_pass;
                    carry.prefetched_mixer_in_a = Some((nlid, st));
                }

                // Microbatch B
                prep_attn_read(
                    &pass,
                    layer_index,
                    ps_b,
                    carry.pending_inject_b,
                    mixer_pass_idx,
                    true,
                )?;
                carry.pending_inject_b = false;
                run_gpu_mixer_in(&pass, layer, ps_b)?;
                match (&layer.mixer, lstate) {
                    (
                        Mixer::Gdn(w),
                        LayerState::Gdn { state: gdn_st, conv_windows },
                    ) => {
                        self.gdn_batched_core_with_conv(
                            ctx,
                            &pass,
                            w,
                            ps_b,
                            gdn_st,
                            mid_conv,
                            &conv_windows[1 - conv_slot],
                            None,
                        )?;
                    }
                    (
                        Mixer::Attn(w),
                        LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                    ) => {
                        self.attn_batched_core(
                            ctx,
                            &pass,
                            w,
                            ps_b,
                            k_cache,
                            v_cache,
                            idx_keys,
                            blk_keys,
                            AttnPos::host(pos_b),
                            cfg.rope_parameters.rope_theta,
                            rope,
                        )?;
                    }
                    _ => anyhow::bail!("layer/state kind mismatch"),
                }
                run_gpu_mixer_out(&pass, layer, ps_b)?;
                self.hc_read_batched_after(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_b.hyper,
                    s,
                    ps_b,
                    true,
                )?;
                let moe_io_b = PrefillMoeIo {
                    x: &ps_b.hc.mixed,
                    out: &ps_b.branch_out,
                    stack: &ps_b.stack,
                    mlp_gate: &ps_b.mlp_gate,
                    mlp_up: &ps_b.mlp_up,
                    mlp_act: &ps_b.mlp_act,
                    dequant: &s.dequant,
                    hc_inject: None,
                };
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_b,
                    &ps_b.moe,
                )?;
                pass.level_barrier(&[&ps_b.branch_out])?;
                carry.pending_inject_b = true;

                if next_lid.is_none() {
                    if carry.pending_inject_a {
                        hc_inject_bf16(
                            ctx,
                            &pass,
                            &ps_a.hyper,
                            &ps_a.branch_out,
                            &ps_a.hc.inj,
                            h,
                            g,
                        )?;
                        pass.level_barrier(&[&ps_a.hyper])?;
                        carry.pending_inject_a = false;
                    }
                    if carry.pending_inject_b {
                        hc_inject_bf16(
                            ctx,
                            &pass,
                            &ps_b.hyper,
                            &ps_b.branch_out,
                            &ps_b.hc.inj,
                            h,
                            g,
                        )?;
                        pass.level_barrier(&[&ps_b.hyper])?;
                        carry.pending_inject_b = false;
                    }
                }
                return Ok(pass);
            }

            // ---- Stage 1: mixer_in(A) -> kick mixer_in(B) -> GDN/Attn(A) ----
            let mut mixer_in_a_state = match carry.prefetched_mixer_in_a.take() {
                Some((plid, st)) => {
                    ensure!(
                        plid == layer_index,
                        "prefetched mixer_in layer {plid} != current layer {layer_index}"
                    );
                    Some(st)
                }
                None => {
                    prep_attn_read(
                        &pass,
                        layer_index,
                        ps_a,
                        carry.pending_inject_a,
                        mixer_pass_idx,
                        false,
                    )?;
                    carry.pending_inject_a = false;
                    if has_min {
                        let (next_pass, st) = ane.kick_mixer_in(
                            ctx,
                            pass,
                            ring,
                            |c| self.begin_batched(c, m_max),
                            layer_index,
                            &ps_a.hc.mixed,
                            m_a,
                        )?;
                        pass = next_pass;
                        Some(st)
                    } else {
                        None
                    }
                }
            };

            // Prep B's attn HC read while mixer_in(A) finishes on ANE.
            prep_attn_read(
                &pass,
                layer_index,
                ps_b,
                carry.pending_inject_b,
                mixer_pass_idx,
                true,
            )?;
            carry.pending_inject_b = false;

            if let Some(mut st_a) = mixer_in_a_state.take() {
                pass = finish_mixer_in_mb(pass, ring, layer_index, ps_a, &mut st_a)?;
            } else {
                run_gpu_mixer_in(&pass, layer, ps_a)?;
            }

            // `L[l].mixer_in` is now idle: kick mixer_in(B) on ANE before
            // running GDN/Attn_core(A) on GPU so they execute concurrently.
            let mut mixer_in_b_state = if has_min {
                let (next_pass, st_b) = ane.kick_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    &ps_b.hc.mixed,
                    m_b,
                )?;
                pass = next_pass;
                Some(st_b)
            } else {
                None
            };

            match (&layer.mixer, lstate) {
                (Mixer::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    self.gdn_batched_core_with_conv(
                        ctx,
                        &pass,
                        w,
                        ps_a,
                        gdn_st,
                        &conv_windows[conv_slot],
                        mid_conv,
                        None,
                    )?;
                }
                (
                    Mixer::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    self.attn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps_a,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        AttnPos::host(pos_a),
                        cfg.rope_parameters.rope_theta,
                        rope,
                    )?;
                }
                _ => anyhow::bail!("layer/state kind mismatch"),
            }

            // ---- Stage 2: finish mixer_in(B) -> kick mixer_out(A) -> GDN/Attn(B) ----
            if let Some(mut st_b) = mixer_in_b_state.take() {
                pass = finish_mixer_in_mb(pass, ring, layer_index, ps_b, &mut st_b)?;
            } else {
                run_gpu_mixer_in(&pass, layer, ps_b)?;
            }

            let mixer_gated_a = match &layer.mixer {
                Mixer::Gdn(_) => &ps_a.gdn_gated,
                Mixer::Attn(_) => &ps_a.attn_gated,
            };
            let mixer_gated_b = match &layer.mixer {
                Mixer::Gdn(_) => &ps_b.gdn_gated,
                Mixer::Attn(_) => &ps_b.attn_gated,
            };

            let mut mixer_out_a_state = if has_mout {
                let (next_pass, st_a) = ane.kick_mixer_out(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    mixer_gated_a,
                    m_a,
                )?;
                pass = next_pass;
                Some(st_a)
            } else {
                None
            };

            match (&layer.mixer, lstate) {
                (Mixer::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    if let Some(st_a) = mixer_out_a_state.as_mut() {
                        pass = self.gdn_batched_core_with_mid_step(
                            ctx,
                            pass,
                            w,
                            ps_b,
                            gdn_st,
                            mid_conv,
                            &conv_windows[1 - conv_slot],
                            |p| {
                                if st_a.remaining_kicks() > 0 {
                                    ane.advance_mixer_out(
                                        ctx,
                                        p,
                                        ring,
                                        |c| self.begin_batched(c, m_max),
                                        layer_index,
                                        mixer_gated_a,
                                        &ps_a.branch_out,
                                        m_a,
                                        st_a,
                                    )
                                } else {
                                    Ok(p)
                                }
                            },
                        )?;
                    } else {
                        self.gdn_batched_core_with_conv(
                            ctx,
                            &pass,
                            w,
                            ps_b,
                            gdn_st,
                            mid_conv,
                            &conv_windows[1 - conv_slot],
                            None,
                        )?;
                    }
                }
                (
                    Mixer::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    self.attn_batched_core(
                        ctx,
                        &pass,
                        w,
                        ps_b,
                        k_cache,
                        v_cache,
                        idx_keys,
                        blk_keys,
                        AttnPos::host(pos_b),
                        cfg.rope_parameters.rope_theta,
                        rope,
                    )?;
                }
                _ => anyhow::bail!("layer/state kind mismatch"),
            }

            // ---- Stage 3: finish mixer_out(A) -> kick mixer_out(B) -> MoE(A) ----
            if let Some(mut st_a) = mixer_out_a_state.take() {
                pass = finish_mixer_out_mb(pass, ring, layer_index, ps_a, &mut st_a)?;
            } else {
                run_gpu_mixer_out(&pass, layer, ps_a)?;
            }

            // `L[l].mixer_out` is now idle: kick mixer_out(B) before hc_read_mlp(A)
            // and MoE(A) so it overlaps both on ANE.
            let mut mixer_out_b_state = if has_mout {
                let (next_pass, st_b) = ane.kick_mixer_out(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    mixer_gated_b,
                    m_b,
                )?;
                pass = next_pass;
                Some(st_b)
            } else {
                None
            };

            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps_a.hyper,
                s,
                ps_a,
                true,
            )?;
            let moe_io_a = PrefillMoeIo {
                x: &ps_a.hc.mixed,
                out: &ps_a.branch_out,
                stack: &ps_a.stack,
                mlp_gate: &ps_a.mlp_gate,
                mlp_up: &ps_a.mlp_up,
                mlp_act: &ps_a.mlp_act,
                dequant: &s.dequant,
                hc_inject: None,
            };
            if has_shared {
                let (next_pass, shared_a_state) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    &ps_a.hc.mixed,
                    m_a,
                )?;
                let shared_a_cell = std::cell::RefCell::new(shared_a_state);
                let mout_b_cell = std::cell::RefCell::new(mixer_out_b_state);
                let ring_cell = std::cell::RefCell::new(&mut *ring);
                let stage_cell = std::cell::Cell::new(0usize);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    next_pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_a,
                    &ps_a.moe,
                    |mut p, shared_out| {
                        let st_idx = stage_cell.get();
                        stage_cell.set(st_idx + 1);
                        let rem_stages = total_moe_stages.saturating_sub(st_idx).max(1);
                        let mut ring_ref = ring_cell.borrow_mut();
                        if let Some(st_b) = mout_b_cell.borrow_mut().as_mut()
                            && st_b.should_advance_at_stage(rem_stages)
                        {
                            p = ane.advance_mixer_out(
                                ctx,
                                p,
                                *ring_ref,
                                |c| self.begin_batched(c, m_max),
                                layer_index,
                                mixer_gated_b,
                                &ps_b.branch_out,
                                m_b,
                                st_b,
                            )?;
                        }
                        let mut sh_a = shared_a_cell.borrow_mut();
                        if sh_a.should_advance_at_stage(
                            m_a,
                            ane.shared_chunk_m,
                            rem_stages,
                        ) {
                            p = ane.advance_shared_ffn(
                                ctx,
                                p,
                                *ring_ref,
                                |c| self.begin_batched(c, m_max),
                                layer_index,
                                &ps_a.hc.mixed,
                                shared_out,
                                m_a,
                                &mut sh_a,
                            )?;
                        }
                        Ok(p)
                    },
                    |p, shared_out| {
                        ane.finish_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m_max),
                            layer_index,
                            &ps_a.hc.mixed,
                            shared_out,
                            m_a,
                            &mut shared_a_cell.borrow_mut(),
                        )
                    },
                )?;
                mixer_out_b_state = mout_b_cell.into_inner();
            } else {
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_a,
                    &ps_a.moe,
                )?;
            }
            pass.level_barrier(&[&ps_a.branch_out])?;
            carry.pending_inject_a = true;

            if let Some(mut st_b) = mixer_out_b_state.take() {
                pass = finish_mixer_out_mb(pass, ring, layer_index, ps_b, &mut st_b)?;
            } else {
                run_gpu_mixer_out(&pass, layer, ps_b)?;
            }

            // ---- Stage 4: hc_read_mlp(B) -> shared_ffn(B) + prefetch next mixer_in(A) -> MoE(B) ----
            self.hc_read_batched_after(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps_b.hyper,
                s,
                ps_b,
                true,
            )?;
            let mut shared_b_state = if has_shared {
                let (next_pass, sh_b) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    layer_index,
                    &ps_b.hc.mixed,
                    m_b,
                )?;
                pass = next_pass;
                Some(sh_b)
            } else {
                None
            };

            let mut next_mixer_in_a = if let Some(nlid) = prefetch_nlid {
                prep_attn_read(
                    &pass,
                    nlid,
                    ps_a,
                    carry.pending_inject_a,
                    mixer_pass_idx,
                    false,
                )?;
                carry.pending_inject_a = false;
                let (next_pass, st) = ane.kick_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| self.begin_batched(c, m_max),
                    nlid,
                    &ps_a.hc.mixed,
                    m_a,
                )?;
                pass = next_pass;
                Some((nlid, st))
            } else {
                None
            };

            let moe_io_b = PrefillMoeIo {
                x: &ps_b.hc.mixed,
                out: &ps_b.branch_out,
                stack: &ps_b.stack,
                mlp_gate: &ps_b.mlp_gate,
                mlp_up: &ps_b.mlp_up,
                mlp_act: &ps_b.mlp_act,
                dequant: &s.dequant,
                hc_inject: None,
            };
            if let Some(sh_b) = shared_b_state.take() {
                let shared_b_cell = std::cell::RefCell::new(sh_b);
                let next_in_cell = std::cell::RefCell::new(next_mixer_in_a);
                let ring_cell = std::cell::RefCell::new(&mut *ring);
                let stage_cell = std::cell::Cell::new(0usize);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_b,
                    &ps_b.moe,
                    |mut p, shared_out| {
                        let st_idx = stage_cell.get();
                        stage_cell.set(st_idx + 1);
                        let rem_stages = total_moe_stages.saturating_sub(st_idx).max(1);
                        let mut ring_ref = ring_cell.borrow_mut();
                        let mut sh_b_ref = shared_b_cell.borrow_mut();
                        if sh_b_ref.should_advance_at_stage(
                            m_b,
                            ane.shared_chunk_m,
                            rem_stages,
                        ) {
                            p = ane.advance_shared_ffn(
                                ctx,
                                p,
                                *ring_ref,
                                |c| self.begin_batched(c, m_max),
                                layer_index,
                                &ps_b.hc.mixed,
                                shared_out,
                                m_b,
                                &mut sh_b_ref,
                            )?;
                        }
                        if let Some((nlid, st_next)) =
                            next_in_cell.borrow_mut().as_mut()
                            && st_next.should_advance_at_stage(rem_stages)
                        {
                            p = advance_mixer_in_a(p, *ring_ref, *nlid, st_next)?;
                        }
                        Ok(p)
                    },
                    |p, shared_out| {
                        ane.finish_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| self.begin_batched(c, m_max),
                            layer_index,
                            &ps_b.hc.mixed,
                            shared_out,
                            m_b,
                            &mut shared_b_cell.borrow_mut(),
                        )
                    },
                )?;
                next_mixer_in_a = next_in_cell.into_inner();
            } else {
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn,
                    &moe_io_b,
                    &ps_b.moe,
                )?;
            }
            pass.level_barrier(&[&ps_b.branch_out])?;
            carry.pending_inject_b = true;
            carry.prefetched_mixer_in_a = next_mixer_in_a;

            if next_lid.is_none() {
                ensure!(
                    carry.prefetched_mixer_in_a.is_none(),
                    "unexpected prefetched mixer_in at end of block (layer {layer_index})"
                );
                if carry.pending_inject_a {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps_a.hyper,
                        &ps_a.branch_out,
                        &ps_a.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps_a.hyper])?;
                    carry.pending_inject_a = false;
                }
                if carry.pending_inject_b {
                    hc_inject_bf16(
                        ctx,
                        &pass,
                        &ps_b.hyper,
                        &ps_b.branch_out,
                        &ps_b.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&ps_b.hyper])?;
                    carry.pending_inject_b = false;
                }
            }
            Ok(pass)
        };

        let mut carry = PipeCarry {
            pending_inject_a: false,
            pending_inject_b: false,
            prefetched_mixer_in_a: None,
        };
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) = sidecar_opt {
            let lp_a = lp_a_opt.ok_or_else(|| {
                anyhow::anyhow!(
                    "loop_prefill scratch missing for pipelined looped ANE prefill"
                )
            })?;
            let lp_b = lp_b_opt.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "loop_pipe scratch missing for pipelined looped ANE prefill"
                )
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;

            // Pre-core [0..cs)
            for lid in 0..cs {
                let next_lid = (lid + 1 < cs).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
            copy_words(ctx, &pass, &ps_a.hyper, &lp_a.anchor_h)?;
            copy_words(ctx, &pass, &ps_b.hyper, &lp_b.anchor_h)?;
            pass.level_barrier(&[
                &lp_a.anchor_h,
                &lp_b.anchor_h,
                &ps_a.hyper,
                &ps_b.hyper,
            ])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp_a)?;

            // Core Pass 0 (commit_p1 permanent KV / GDN state)
            for lid in cs..ce {
                let next_lid = (lid + 1 < ce).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
            sidecar.barrier_core_state(&pass, &state.layers, 1 - conv_slot, true)?;
            sidecar.snapshot_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos_a,
                m_a,
                ratio,
                lp_a,
            )?;
            sidecar.snapshot_p1_qsa_prefill(
                ctx,
                &pass,
                &state.layers,
                pos_b,
                m_b,
                ratio,
                lp_b,
            )?;
            copy_words(ctx, &pass, &ps_a.hyper, &lp_a.s_prev)?;
            copy_words(ctx, &pass, &ps_b.hyper, &lp_b.s_prev)?;
            if sidecar.adaptive {
                let out_h_b = lp_b
                    .out_h
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("loop_pipe out_h missing"))?;
                let syn1_b = lp_b
                    .syn1
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("loop_pipe syn1 missing"))?;
                copy_words(ctx, &pass, &ps_a.hyper, &lp_a.out_h)?;
                copy_words(ctx, &pass, &ps_b.hyper, out_h_b)?;
                loop_hc_syndrome(ctx, &pass, &ps_a.hyper, &lp_a.syn1, m_a, h, g)?;
                loop_hc_syndrome(ctx, &pass, &ps_b.hyper, syn1_b, m_b, h, g)?;
                pass.level_barrier(&[
                    &lp_a.s_prev,
                    &lp_b.s_prev,
                    &lp_a.out_h,
                    out_h_b,
                    &lp_a.syn1,
                    syn1_b,
                    &ps_a.hyper,
                    &ps_b.hyper,
                ])?;
            } else {
                pass.level_barrier(&[
                    &lp_a.s_prev,
                    &lp_b.s_prev,
                    &ps_a.hyper,
                    &ps_b.hyper,
                ])?;
            }

            // Extra core passes p = 1..T
            let extra = sidecar.num_passes - 1;
            let work = lp_a.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_prefill(ctx, &pass, &state.layers, lp_a)?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp_a.anchor_h,
                    &lp_a.s_prev,
                    &ps_a.hyper,
                    &work,
                    m_a,
                    true,
                )?;
                sidecar.apply_entry(
                    ctx,
                    &pass,
                    pass_idx,
                    &lp_b.anchor_h,
                    &lp_b.s_prev,
                    &ps_b.hyper,
                    &work,
                    m_b,
                    true,
                )?;
                for lid in cs..ce {
                    let next_lid = (lid + 1 < ce).then_some(lid + 1);
                    pass = run_pipelined_layer(
                        pass,
                        &mut ring,
                        &mut carry,
                        lid,
                        next_lid,
                        Some(pass_idx),
                    )?;
                }
                sidecar.barrier_core_state(
                    &pass,
                    &state.layers,
                    1 - conv_slot,
                    true,
                )?;
                if sidecar.adaptive {
                    let out_h_b = lp_b
                        .out_h
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("loop_pipe out_h missing"))?;
                    let syn1_b = lp_b
                        .syn1
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("loop_pipe syn1 missing"))?;
                    let syn2_b = lp_b
                        .syn2
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("loop_pipe syn2 missing"))?;
                    if pass_idx == 0 {
                        copy_words(ctx, &pass, &ps_a.hyper, &lp_a.s_prev)?;
                        copy_words(ctx, &pass, &ps_b.hyper, &lp_b.s_prev)?;
                        loop_hc_syndrome(
                            ctx,
                            &pass,
                            &ps_a.hyper,
                            &lp_a.syn2,
                            m_a,
                            h,
                            g,
                        )?;
                        loop_hc_syndrome(ctx, &pass, &ps_b.hyper, syn2_b, m_b, h, g)?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &lp_a.out_h,
                            &ps_a.hyper,
                            &lp_a.syn1,
                            &lp_a.syn1,
                            m_a,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            out_h_b,
                            &ps_b.hyper,
                            syn1_b,
                            syn1_b,
                            m_b,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &lp_a.s_prev,
                            &lp_b.s_prev,
                            &lp_a.syn2,
                            syn2_b,
                            &lp_a.out_h,
                            out_h_b,
                            &ps_a.hyper,
                            &ps_b.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps_a.hyper,
                            &lp_a.out_h,
                            &lp_a.syn1,
                            &lp_a.syn2,
                            m_a,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        loop_select_rows(
                            ctx,
                            &pass,
                            &ps_b.hyper,
                            out_h_b,
                            syn1_b,
                            syn2_b,
                            m_b,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[
                            &ps_a.hyper,
                            &ps_b.hyper,
                            &lp_a.out_h,
                            out_h_b,
                        ])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, &pass, &ps_a.hyper, &lp_a.s_prev)?;
                    copy_words(ctx, &pass, &ps_b.hyper, &lp_b.s_prev)?;
                    pass.level_barrier(&[
                        &lp_a.s_prev,
                        &lp_b.s_prev,
                        &ps_a.hyper,
                        &ps_b.hyper,
                    ])?;
                }
            }
            sidecar.restore_p1_prefill(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                pos_a,
                m_a,
                ratio,
                lp_a,
            )?;
            sidecar.restore_p1_qsa_prefill(
                ctx,
                &pass,
                &state.layers,
                pos_b,
                m_b,
                ratio,
                lp_b,
            )?;

            // Coda [ce..num_layers)
            for lid in ce..num_layers {
                let next_lid = (lid + 1 < num_layers).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
        } else {
            for lid in 0..num_layers {
                let next_lid = (lid + 1 < num_layers).then_some(lid + 1);
                pass = run_pipelined_layer(
                    pass, &mut ring, &mut carry, lid, next_lid, None,
                )?;
            }
        }

        if let Some(draw) = draw {
            gather_row_bf16(ctx, &pass, &ps_b.hyper, &s.hyper, m_b - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode(ctx, &pass, &self.weights.final_mixer, s)?;
            linear_gemv(ctx, &pass, &self.weights.lm_head, &s.hc.mixed, &s.logits)?;
            pass.level_barrier(&[&s.logits])?;
            let out = s.next_token.view(0, &[1])?;
            sample_f32(
                ctx,
                &pass,
                &s.logits,
                &s.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            pass.level_barrier(&[&s.next_token])?;
        }
        if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_a, s, ps_a, rope, &[])?;
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_b, s, ps_b, rope, &[])?;
        }
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }
}
