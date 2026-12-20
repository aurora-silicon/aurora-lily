//! Batched layer execution helpers (hyper-connections, PLE, GDN, attention,
//! MoE, MTP catch-up, and cache writes) for [`Qwen4ExpModel`]. Extracted from
//! `model.rs`.

use super::*;

impl Qwen4ExpModel {
    // --- prefill ------------------------------------------------------------

    /// Encodes the batched graph for the chunk `ps` at `state.pos` without
    /// committing: every layer over all rows, then the head according to
    /// `mode`. Barriers mark every inter-level data edge so the same code runs
    /// on the serial and the concurrent encoder.
    pub(in crate::qwen4exp) fn encode_batch<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        ps: &PrefillScratch,
        mode: BatchMode<'_>,
    ) -> Result<EncodedPass<'a>> {
        let m = ps.m;
        let pass = self.begin_batched(ctx, m)?;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let verify = matches!(mode, BatchMode::Verify { .. });
        pass.set_label(if verify { "verify" } else { "prefill" });
        self.set_cache_position(verify.then_some(pos));
        if !verify && m > GATED_PREFILL_ROWS {
            // Under the expert cache every MoE layer waits for its misses,
            // and a long prefill's waits add up to seconds (5.6 s for 4 096
            // rows at 40 GB), past the 4 s after which Metal releases a
            // queue wait and the pass runs on with experts not loaded. Gated,
            // the pass is submitted layer by layer as the misses are read,
            // so the queue never waits. Without the cache there are no
            // waits and nothing changes.
            pass.gate_host_waits();
        }
        if verify {
            ensure!(
                m <= self.verify_max_drafts() + 1,
                "verify batch of {m} rows exceeds {}",
                self.verify_max_drafts() + 1
            );
            #[cfg(target_os = "linux")]
            pass.set_short();
        }
        let spec = if verify { s.spec.as_ref() } else { None };
        let vision = match mode {
            BatchMode::Prefill { vision, .. } => vision,
            BatchMode::Verify { .. } => None,
        };
        // Rotary positions: each row's own 3-axis position for a chunk of a
        // prompt with an image, otherwise the sequence index plus the
        // state's delta (0 for text).
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };

        // A paged embedding's rows were staged into `x` with the ids
        // (`PrefillScratch::chunk`).
        if self.weights.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.weights.embed_tokens, &ps.ids, &ps.x)?;
        }
        if let Some(v) = vision {
            // The images' merged rows replace the placeholders' embeddings
            // before the streams are initialised from them (the reference's
            // `masked_scatter` on `inputs_embeds`).
            let overrides = row_overrides(v.images, pos, m, h)?;
            if !overrides.is_empty() {
                pass.level_barrier(&[&ps.x])?;
                override_rows(ctx, &pass, &ps.x, &overrides, h)?;
            }
        }
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let mut gdn_index = 0usize;
        let mut gdn_idx_of = Vec::with_capacity(self.weights.layers.len());
        for lstate in &state.layers {
            if matches!(lstate, LayerState::Gdn { .. }) {
                gdn_idx_of.push(Some(gdn_index));
                gdn_index += 1;
            } else {
                gdn_idx_of.push(None);
            }
        }
        let dflash2_aux = match (&self.weights.dflash2, &s.dflash2, mode) {
            (Some(_), Some(dsc), BatchMode::Verify { .. }) => {
                Some((&dsc.aux_verify, 0usize, m))
            }
            (Some(_), Some(dsc), BatchMode::Prefill { dflash2_tail, .. })
                if dflash2_tail > 0 =>
            {
                Some((&dsc.aux_prefill, m - dflash2_tail, dflash2_tail))
            }
            _ => None,
        };
        let run_batch_layer = |layer_index: usize,
                               capture_gdn: Option<usize>,
                               record_capture: bool,
                               pending_inject: bool,
                               allow_defer_next: bool|
         -> Result<bool> {
            let layer = &self.weights.layers[layer_index];
            let lstate = &state.layers[layer_index];
            let ple = match (&layer.ple, &ps.ple, &state.ple) {
                (Some(w), Some(p), Some(pst)) => Some((w.as_ref(), p, pst)),
                _ => None,
            };
            let capture = if record_capture {
                match (spec, lstate, capture_gdn) {
                    (Some(sp), LayerState::Gdn { .. }, Some(gi)) => {
                        #[cfg(target_os = "linux")]
                        let replay_mode = !sp.state_before.is_empty();
                        #[cfg(not(target_os = "linux"))]
                        let replay_mode = false;
                        let mid = (m > 1 && !replay_mode)
                            .then(|| {
                                sp.mid[gi].view(
                                    0,
                                    &[
                                        m - 1,
                                        cfg.linear_num_value_heads,
                                        GDN_HEAD_DIM,
                                        GDN_HEAD_DIM,
                                    ],
                                )
                            })
                            .transpose()?;
                        #[cfg(target_os = "linux")]
                        let state_before = (m > 1 && replay_mode)
                            .then(|| {
                                Ok::<_, anyhow::Error>((
                                    sp.state_before[gi].clone(),
                                    sp.gdn_gates[gi]
                                        .view(0, &[m, 2, cfg.linear_num_value_heads])?,
                                ))
                            })
                            .transpose()?;
                        Some(Capture {
                            mid,
                            #[cfg(target_os = "linux")]
                            state_before,
                            conv_in: prefix_rows(&sp.conv_in[gi], m)?,
                            ple_conv_in: sp
                                .ple_conv_in
                                .as_ref()
                                .map(|t| prefix_rows(t, m))
                                .transpose()?,
                        })
                    }
                    (Some(sp), LayerState::Attn { .. }, _) => Some(Capture {
                        mid: None,
                        #[cfg(target_os = "linux")]
                        state_before: None,
                        conv_in: prefix_rows(&sp.conv_in[0], 0)?,
                        ple_conv_in: sp
                            .ple_conv_in
                            .as_ref()
                            .map(|t| prefix_rows(t, m))
                            .transpose()?,
                    }),
                    _ => None,
                }
            } else {
                None
            };
            let is_hc_mean_tap = dflash2_aux.is_some()
                && self.weights.dflash2.as_ref().is_some_and(|df| {
                    df.config.tap_index_at_layer_exit(layer_index).is_some()
                });
            let defer_inject = allow_defer_next
                && layer_index + 1 < self.weights.layers.len()
                && self.weights.layers[layer_index + 1].ple.is_none()
                && s.expert_log.is_none()
                && s.trunk_log.is_none()
                && !is_hc_mean_tap;
            let next_pending = self.block_batched(
                ctx,
                &pass,
                layer_index,
                layer,
                lstate,
                &ps.hyper,
                pos,
                conv_slot,
                s,
                ps,
                ple,
                capture.as_ref(),
                rope,
                pending_inject,
                defer_inject,
                dflash2_aux,
            )?;
            if !defer_inject {
                // Keep this layer's routing (and, enabled, the predictions from
                // its gate input) before the next layer overwrites both.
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
            }
            Ok(next_pending)
        };

        let mut pending_inject = false;
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let lp = ps.loop_prefill.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_prefill scratch missing for looped batch")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            // Pre-core [0..cs)
            for (lid, &gdn_i) in gdn_idx_of[..cs].iter().enumerate() {
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < cs)?;
            }
            copy_words(ctx, &pass, &ps.hyper, &lp.anchor_h)?;
            pass.level_barrier(&[&lp.anchor_h, &ps.hyper])?;
            sidecar.snapshot_pre_prefill(ctx, &pass, &state.layers, lp)?;

            // Core Pass 0 (commit_p1 permanent KV / GDN state)
            for (off, &gdn_i) in gdn_idx_of[cs..ce].iter().enumerate() {
                let lid = cs + off;
                pending_inject =
                    run_batch_layer(lid, gdn_i, true, pending_inject, lid + 1 < ce)?;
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
                    pending_inject =
                        run_batch_layer(lid, None, false, pending_inject, allow_defer)?;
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
            for (off, &gdn_i) in gdn_idx_of[ce..num_layers].iter().enumerate() {
                let lid = ce + off;
                pending_inject = run_batch_layer(
                    lid,
                    gdn_i,
                    true,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        } else {
            for (lid, &gdn_i) in gdn_idx_of[..num_layers].iter().enumerate() {
                pending_inject = run_batch_layer(
                    lid,
                    gdn_i,
                    true,
                    pending_inject,
                    lid + 1 < num_layers,
                )?;
            }
        }

        match mode {
            BatchMode::Prefill { draw, vision, dflash2_tail } => {
                self.encode_hidden_log(ctx, &pass, s, ps, pos)?;
                if let Some(draw) = draw {
                    // Only the last prompt token feeds decoding: pull its stream
                    // row into the single-token scratch and reuse the decode
                    // head path.
                    gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
                    pass.level_barrier(&[&s.hyper])?;
                    self.hc_read_decode(ctx, &pass, &self.weights.final_mixer, s)?;
                    linear_gemv(
                        ctx,
                        &pass,
                        &self.weights.lm_head,
                        &s.hc.mixed,
                        &s.logits,
                    )?;
                    pass.level_barrier(&[&s.logits])?;
                    // Slot 0 by convention: the pipelined loop's first decode step
                    // consumes the prefill token from this slot.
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
            }
            BatchMode::Verify { params, step0 } => {
                let sp = s.spec.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("verify pass without spec scratch")
                })?;
                self.hc_read_batched(
                    ctx,
                    &pass,
                    &self.weights.final_mixer,
                    &ps.hyper,
                    s,
                    ps,
                )?;
                let logits = prefix_rows(&sp.logits, m)?;
                project_mat(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    &self.weights.lm_head,
                    &logits,
                    &s.dequant,
                )?;
                pass.level_barrier(&[&logits])?;
                VerifySampling {
                    logits: &logits,
                    tokens: &ps.ids,
                    draws: &sp.verify_tokens,
                    sampler: &s.sampler,
                    params,
                    step0,
                    rows: m,
                    use_spec: true,
                    barriers: VerifyBarriers::AfterEachLevel,
                }
                .encode(ctx, &pass, |j| sp.dists.slot(j))?;
            }
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    /// One decoder block over the rows of `ps` on the residual `hyper`
    /// (`[m, G*H]`): the optional PLE, the mixer branch, the MoE, each read
    /// and written through its hyper-connection. `capture` (verify passes)
    /// records what a rollback needs.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn block_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        layer_index: usize,
        layer: &LayerWeights,
        lstate: &LayerState,
        hyper: &Tensor,
        pos: usize,
        conv_slot: usize,
        s: &Scratch,
        ps: &PrefillScratch,
        ple: Option<(&PleWeights, &PleScratch, &PleState)>,
        capture: Option<&Capture>,
        rope: Rope<'_>,
        mut pending_inject: bool,
        defer_inject: bool,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<bool> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let fuse_epilogue = ps.m <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE
            && !crate::ablate::on(crate::ablate::Group::Inject);
        if let Some((w, p, pst)) = ple {
            if pending_inject {
                hc_inject_bf16(ctx, pass, hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
                pending_inject = false;
            }
            self.ple_batched(
                ctx,
                pass,
                w,
                p,
                pst,
                conv_slot,
                hyper,
                s,
                ps,
                capture.and_then(|c| c.ple_conv_in.as_ref()),
            )?;
        }

        self.hc_read_batched_after(
            ctx,
            pass,
            &layer.attn_hc,
            hyper,
            s,
            ps,
            pending_inject,
        )?;
        if let (Some(df), Some((dst_aux, skip, count))) =
            (&self.weights.dflash2, dflash2_aux)
            && let Some(tap) = df.config.tap_index_at_layer_entry(layer_index)
        {
            crate::kernels::dflash2::pack_aux_bf16(
                ctx,
                pass,
                &ps.hc.mixed,
                dst_aux,
                h,
                df.config.target_layer_ids.len(),
                tap,
                skip,
                count,
            )?;
        }
        let mixer_hc =
            fuse_epilogue.then_some(crate::kernels::qwen_gguf::HcInjectTarget {
                hyper,
                inj: &ps.hc.inj,
                g,
            });
        let mixer_injected = match (&layer.mixer, lstate) {
            (Mixer::Gdn(w), LayerState::Gdn { state, conv_windows }) => self
                .gdn_batched(
                    ctx,
                    pass,
                    w,
                    s,
                    ps,
                    state,
                    conv_windows,
                    conv_slot,
                    capture,
                    mixer_hc,
                )?,
            (
                Mixer::Attn(w),
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
            ) => self.attn_batched(
                ctx, pass, w, s, ps, k_cache, v_cache, idx_keys, blk_keys, pos, rope,
                mixer_hc,
            )?,
            _ => anyhow::bail!("layer/state kind mismatch"),
        };
        if mixer_injected {
            pass.level_barrier(&[hyper])?;
            self.hc_read_batched_after(ctx, pass, &layer.mlp_hc, hyper, s, ps, false)?;
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            self.hc_read_batched_after(ctx, pass, &layer.mlp_hc, hyper, s, ps, true)?;
        }
        let moe_hc = (fuse_epilogue && s.expert_pred.is_none()).then_some(
            crate::kernels::qwen_gguf::HcInjectTarget { hyper, inj: &ps.hc.inj, g },
        );
        let moe_injected = prefill_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &layer.ffn,
            &PrefillMoeIo {
                x: &ps.hc.mixed,
                out: &ps.branch_out,
                stack: &ps.stack,
                mlp_gate: &ps.mlp_gate,
                mlp_up: &ps.mlp_up,
                mlp_act: &ps.mlp_act,
                dequant: &s.dequant,
                hc_inject: moe_hc,
            },
            &ps.moe,
        )?;
        let hc_mean_tap = dflash2_aux.and_then(|aux| {
            self.weights.dflash2.as_ref().and_then(|df| {
                df.config.tap_index_at_layer_exit(layer_index).map(|tap| (df, aux, tap))
            })
        });
        if moe_injected {
            pass.level_barrier(&[hyper])?;
            if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    pass,
                    hyper,
                    dst_aux,
                    h,
                    g,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.level_barrier(&[dst_aux])?;
            }
            return Ok(false);
        }
        pass.level_barrier(&[&ps.branch_out])?;
        self.encode_read_check(ctx, pass, s, layer_index, hyper, pos, ps.m, false)?;
        if !defer_inject {
            hc_inject_bf16(ctx, pass, hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[hyper])?;
            if let Some((df, (dst_aux, skip, count), tap)) = hc_mean_tap {
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    pass,
                    hyper,
                    dst_aux,
                    h,
                    g,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                pass.level_barrier(&[dst_aux])?;
            }
        }
        Ok(defer_inject)
    }

    /// `hyper` `[m, G*H]` → `ps.hc.mixed` `[m, H]` (and the write-gate logits
    /// when the block has an inject weight). The fused affine read supports
    /// up to `HC_FUSED_MAX_ROWS` rows, or eight for compatible Vulkan
    /// verification. Larger affine batches use the skinny/GEMM chain.
    /// Leaves `mixed`/`inj` ordered.
    pub(in crate::qwen4exp) fn hc_read_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
    ) -> Result<()> {
        self.hc_read_batched_after(ctx, pass, hc, hyper, s, ps, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn hc_read_batched_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
        inject_branch: bool,
    ) -> Result<()> {
        let prev = if inject_branch { Some(&ps.branch_out) } else { None };
        self.hc_read_rows_with_inject(
            ctx, pass, hc, hyper, &ps.hc, ps.m, &s.dequant, prev, ps.verify,
        )
    }

    /// [`Self::hc_read_batched`] into any `m`-row hyper-connection scratch
    /// (the prediction log runs a later layer's read into its own).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn hc_read_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
    ) -> Result<()> {
        self.hc_read_rows_with_inject(
            ctx, pass, hc, hyper, out, m, dequant, None, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn hc_read_rows_with_inject(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
        prev_branch: Option<&Tensor>,
        verify: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        // GGUF F16/BF16/Q8_0 down + F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K up mixers:
        // fast 3-dispatch Q8_0 path (parallel inject+RMSNorm -> fused down/silu
        // -> fused up/mix over pre-normalized `out.hn`) when supported, else
        // fused 2-dispatch read.
        #[cfg(target_os = "linux")]
        if let Some((down, up, inject)) = hc.gguf_parts()
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && crate::kernels::qwen_gguf::hc_read_fast_supports(
                ctx, down, up, inject, h, g,
            )
            && (1..=crate::kernels::qwen_gguf::hc_read_fast_max_rows(
                ctx, down, up, inject, &out.hn, &out.act, h, g,
            ))
                .contains(&m)
            && hyper.binding().1.is_multiple_of(16)
            && hc.norm.binding().1.is_multiple_of(16)
            && out.hn.binding().1.is_multiple_of(16)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16))
        {
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                hyper,
                prev_branch,
                &hc.norm,
                down,
                inject,
                up,
                &out.hn,
                &out.act,
                &out.inj,
                &out.mixed,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        if let Some((down, up, inject)) = hc.gguf_parts()
            && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            && {
                use crate::gguf::GgmlType;
                let max_m = if down.ty == GgmlType::Q8_0
                    && matches!(
                        up.ty,
                        GgmlType::Bf16
                            | GgmlType::Q8_0
                            | GgmlType::Q4K
                            | GgmlType::Q5K
                            | GgmlType::Q6K
                    )
                    && ctx.shader_int8()
                {
                    crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE
                } else {
                    crate::kernels::qwen_gguf::GEMV_MAX_ROWS
                };
                let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                let up_align = match up.ty {
                    GgmlType::F16 | GgmlType::Bf16 => 8,
                    GgmlType::Q8_0 => 32,
                    _ => 256,
                };
                m <= max_m
                    && g <= 4
                    && h.is_multiple_of(down_align)
                    && down.rows.is_multiple_of(up_align)
            }
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            crate::kernels::qwen_gguf::hc_read_gguf(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                up,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                m,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        // The wide fast-up shader reads act directly, so no additional
        // shared-memory staging is needed for verification rows 5..=8.
        let wide = cfg!(target_os = "linux")
            && verify
            && self.mtp_wide_row_invariant
            && m <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
        if let Some((down, up, inject)) = hc.affine()
            && (m <= HC_FUSED_MAX_ROWS || wide)
            && fused_read_supported(down, up, inject, h, g)
        {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            hc_read_down_q8_rows(
                ctx,
                pass,
                hyper,
                &hc.norm,
                down,
                inject,
                &out.down,
                &out.inj,
                &out.inv_rms,
                &out.act,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms, &out.act])?;
            #[cfg(target_os = "linux")]
            if (wide && m > HC_FUSED_MAX_ROWS)
                || std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                    && crate::kernels::hc::hc_read_up_mix_fast_supported(
                        up, &out.act, h, g, m,
                    )
            {
                crate::kernels::hc::hc_read_up_mix_fast_q8_g4(
                    ctx,
                    pass,
                    up,
                    &out.act,
                    hyper,
                    &hc.norm,
                    &out.inv_rms,
                    &out.mixed,
                    h,
                    m,
                    NORM_WEIGHT_BIAS,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            hc_read_up_mix_q8_rows(
                ctx,
                pass,
                up,
                &out.act,
                hyper,
                &hc.norm,
                &out.inv_rms,
                &out.mixed,
                h,
                g,
                NORM_WEIGHT_BIAS,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        let inv_g = 1.0 / g as f32;
        #[cfg(target_os = "linux")]
        let fused_inj_q8 = if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
            && ctx.max_workgroup_invocations() >= 256
            && std::env::var_os("LILY_HC_FUSE_INJ").is_none_or(|v| v != "0")
            && h <= 2048
            && h.is_multiple_of(32)
            && (1..=4).contains(&g)
            && hyper.binding().1.is_multiple_of(4)
            && hc.norm.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(4))
            && let Some((_, _, Some(inject))) = hc.gguf_parts()
            && inject.ty == crate::gguf::GgmlType::Q8_0
            && inject.rows == g
            && inject.cols == g * h
        {
            Some(inject)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let fused_inj_q8: Option<&crate::kernels::qwen_gguf::QWeight> = None;

        #[cfg(target_os = "linux")]
        if let Some(inject) = fused_inj_q8 {
            if let Some(branch) = prev_branch {
                crate::kernels::qwen_gguf::hc_inject_rmsnorm_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    branch,
                    &out.inj,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[hyper, &out.hn, &out.inj])?;
            } else {
                crate::kernels::qwen_gguf::rmsnorm_grouped_inj_q8_0(
                    ctx,
                    pass,
                    hyper,
                    &hc.norm,
                    inject,
                    &out.hn,
                    &out.inj,
                    h,
                    g,
                    cfg.rms_norm_eps,
                    NORM_WEIGHT_BIAS,
                    m,
                )?;
                pass.level_barrier(&[&out.hn, &out.inj])?;
            }
            if let Some((down, _, _)) = hc.gguf_parts()
                && m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
                && !ctx.matrix_units()
                && ctx.matrix8_bf16()
                && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
                && matches!(
                    down.ty,
                    crate::gguf::GgmlType::Q8_0 | crate::gguf::GgmlType::Bf16
                )
                && down.cols.is_multiple_of(32)
                && out.hn.binding().1.is_multiple_of(4)
                && out.act.binding().1.is_multiple_of(4)
            {
                crate::kernels::qwen_gguf::hc_down_silu_prefill_m8(
                    ctx, pass, &out.hn, down, &out.act, m, inv_g,
                )?;
                pass.level_barrier(&[&out.act])?;
            } else {
                project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
                pass.level_barrier(&[&out.down])?;
                silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
                pass.level_barrier(&[&out.act])?;
            }
        } else {
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = fused_inj_q8;
            if let Some(branch) = prev_branch {
                hc_inject_bf16(ctx, pass, hyper, branch, &out.inj, h, g)?;
                pass.level_barrier(&[hyper])?;
            }
            rmsnorm_grouped_bf16(
                ctx,
                pass,
                hyper,
                &hc.norm,
                &out.hn,
                h,
                g,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
            )?;
            pass.level_barrier(&[&out.hn])?;
            project_mat(ctx, pass, &out.hn, &hc.down, &out.down, dequant)?;
            if let Some(inject) = &hc.inject {
                project_mat(ctx, pass, &out.hn, inject, &out.inj, dequant)?;
            }
            pass.level_barrier(&[&out.down, &out.inj])?;
            silu_scaled_bf16(ctx, pass, &out.down, &out.act, inv_g)?;
            pass.level_barrier(&[&out.act])?;
        }
        #[cfg(target_os = "linux")]
        if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
            && !ctx.matrix_units()
            && ctx.matrix8_bf16()
            && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
            && let Some((_, up, _)) = hc.gguf_parts()
            && matches!(
                up.ty,
                crate::gguf::GgmlType::Q8_0 | crate::gguf::GgmlType::Bf16
            )
            && g <= 4
            && h.is_multiple_of(32)
            && up.cols.is_multiple_of(32)
            && out.act.binding().1.is_multiple_of(4)
            && out.hn.binding().1.is_multiple_of(4)
            && out.mixed.binding().1.is_multiple_of(4)
        {
            crate::kernels::qwen_gguf::hc_up_mix_prefill_m8(
                ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
            )?;
            return pass.level_barrier(&[&out.mixed]);
        }
        #[cfg(target_os = "linux")]
        if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS
            && ctx.matrix_units()
            && std::env::var_os("LILY_QWEN_HC_PREFILL_UNFUSED").is_none()
            && let Some((_, up, _)) = hc.gguf_parts()
            && g <= 4
            && h.is_multiple_of(64)
            && up.cols.is_multiple_of(16)
        {
            if up.ty == crate::gguf::GgmlType::Bf16 && up.row_bytes == up.cols * 2 {
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, up, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            let elems = up.rows.saturating_mul(up.cols);
            if dequant.dtype() == DType::BF16 && dequant.numel() >= elems {
                let staged = dequant.view(0, &[up.rows, up.cols])?;
                crate::kernels::qwen_gguf::dequant_bf16(ctx, pass, up, &staged)?;
                pass.level_barrier(&[&staged])?;
                let staged_w = crate::kernels::qwen_gguf::QWeight::new(
                    staged,
                    crate::gguf::GgmlType::Bf16,
                    up.cols,
                    up.rows,
                )?;
                crate::kernels::qwen_gguf::hc_up_mix_prefill_bf16(
                    ctx, pass, &out.act, &staged_w, &out.hn, &out.mixed, m, h, g,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
        }
        project_mat(ctx, pass, &out.act, &hc.up, &out.up, dequant)?;
        pass.level_barrier(&[&out.up])?;
        hc_mix_bf16(ctx, pass, &out.up, &out.hn, &out.mixed, h, g)?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn ple_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
        conv_capture: Option<&Tensor>,
    ) -> Result<()> {
        self.ple_batched_with_conv(
            ctx,
            pass,
            w,
            p,
            &pst.conv_windows[conv_slot],
            &pst.conv_windows[1 - conv_slot],
            hyper,
            s,
            ps,
            conv_capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn ple_batched_with_conv(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        conv_in: &Tensor,
        conv_out: &Tensor,
        hyper: &Tensor,
        s: &Scratch,
        ps: &PrefillScratch,
        conv_capture: Option<&Tensor>,
    ) -> Result<()> {
        let cfg = &self.config;
        let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, ps.m)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        project_mat(ctx, pass, &p.emb, &w.key_proj, &p.key, &s.dequant)?;
        project_mat(ctx, pass, &p.emb, &w.value_proj, &p.value, &s.dequant)?;
        pass.level_barrier(&[&p.key, &p.value])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.key_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.key_n])?;
        ple::ple_gate_value_bf16(
            ctx, pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
        )?;
        pass.level_barrier(&[&p.gated])?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &p.gated,
            &w.norm_conv,
            &p.gated_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.gated_n])?;
        if let Some(keep) = conv_capture {
            copy_words(ctx, pass, &p.gated_n, keep)?;
        }
        ple::ple_conv1d_prefill(
            ctx,
            pass,
            conv_in,
            conv_out,
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[hyper, conv_out])
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn project_branch_out(
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &crate::weights::LinearWeights,
        branch_out: &Tensor,
        dequant: Option<&Tensor>,
        m: usize,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(hc) = hc_inject {
            if let Some(g) = w.gguf()
                && g.parts.len() == 1
                && crate::kernels::qwen_gguf::gemv_q8_0_hc_inject_supported(
                    ctx,
                    &g.parts[0],
                    x,
                    m,
                    hc.g,
                )
            {
                crate::kernels::qwen_gguf::gemv_q8_0_hc_inject(
                    ctx,
                    pass,
                    x,
                    &g.parts[0],
                    hc,
                    m,
                )?;
                return Ok(true);
            }
            if std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && let Ok(aw) = w.affine()
                && crate::kernels::skinny::gemm_skinny_quant_hc_inject_supported(
                    aw, x, m, hc.g,
                )
            {
                crate::kernels::skinny::gemm_skinny_quant_hc_inject(
                    ctx, pass, x, aw, hc.hyper, hc.inj, m, hc.g,
                )?;
                return Ok(true);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = hc_inject;
        match dequant {
            Some(dq) => project_mat(ctx, pass, x, w, branch_out, dq)?,
            None => linear_gemv(ctx, pass, w, x, branch_out)?,
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn gdn_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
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
        pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
        self.gdn_batched_core(
            ctx,
            pass,
            w,
            ps,
            gdn_state,
            conv_windows,
            conv_slot,
            capture,
        )?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.gdn_gated,
            &w.out_proj,
            &ps.branch_out,
            Some(&s.dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn gdn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_windows: &[Tensor; 2],
        conv_slot: usize,
        capture: Option<&Capture>,
    ) -> Result<()> {
        self.gdn_batched_core_with_conv(
            ctx,
            pass,
            w,
            ps,
            gdn_state,
            &conv_windows[conv_slot],
            &conv_windows[1 - conv_slot],
            capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn gdn_batched_core_with_conv(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        capture: Option<&Capture>,
    ) -> Result<()> {
        let cfg = &self.config;
        #[cfg(target_os = "linux")]
        let rollback = match capture {
            Some(c) => {
                if let Some((sb, gates)) = c.state_before.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Replay {
                        state_before: sb,
                        gates_out: gates,
                    }
                } else if let Some(mid) = c.mid.as_ref() {
                    crate::kernels::gdn::GdnVerifyRollback::Mid(mid)
                } else {
                    crate::kernels::gdn::GdnVerifyRollback::None
                }
            }
            None => crate::kernels::gdn::GdnVerifyRollback::None,
        };
        #[cfg(target_os = "linux")]
        let did_fused_verify = crate::kernels::gdn::gdn_verify_conv_gated_fused(
            ctx,
            pass,
            &ps.qkv,
            conv_in,
            conv_out,
            &w.conv_w,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            self.gdn_scale,
            cfg.linear_num_key_heads,
            rollback,
            capture.map(|c| &c.conv_in),
            capture.is_some(),
            cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_verify = false;
        if did_fused_verify {
            return pass.level_barrier(&[&ps.gdn_gated, gdn_state, conv_out]);
        }
        #[cfg(target_os = "linux")]
        ensure!(
            capture.is_none_or(|c| c.state_before.is_none()),
            "GDN replay rollback capture requires fused verify kernel"
        );
        if let Some(c) = capture {
            copy_words(ctx, pass, &ps.qkv, &c.conv_in)?;
        }
        conv1d_prefill(ctx, pass, conv_in, conv_out, &ps.qkv, &w.conv_w, &ps.qkv_conv)?;
        pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
        let staging = ps.gdn_stage.staging();
        gdn_prefill_mid(
            ctx,
            pass,
            &ps.qkv_conv,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            &staging,
            gdn_state,
            &ps.gdn_out,
            self.gdn_scale,
            cfg.linear_num_key_heads,
            capture.and_then(|c| c.mid.as_ref()),
        )?;
        pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
        gated_rmsnorm(
            ctx,
            pass,
            &ps.gdn_out,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])
    }

    /// Pipelined GDN core that invokes `on_after_mid` right after
    /// `gdn_prefill_mid` (before `gated_rmsnorm`) so an in-flight ANE
    /// `mixer_out(A)` can unpack into `branch_out[A]` and launch its next
    /// sub-chunk concurrently with `gated_rmsnorm(B)`.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn gdn_batched_core_with_mid_step<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        w: &GdnWeights,
        ps: &PrefillScratch,
        gdn_state: &Tensor,
        conv_in: &Tensor,
        conv_out: &Tensor,
        on_after_mid: impl FnOnce(ComputePass<'a>) -> Result<ComputePass<'a>>,
    ) -> Result<ComputePass<'a>> {
        let cfg = &self.config;
        conv1d_prefill(
            ctx,
            &pass,
            conv_in,
            conv_out,
            &ps.qkv,
            &w.conv_w,
            &ps.qkv_conv,
        )?;
        pass.level_barrier(&[&ps.qkv_conv, conv_out])?;
        let staging = ps.gdn_stage.staging();
        gdn_prefill_mid(
            ctx,
            &pass,
            &ps.qkv_conv,
            &ps.a,
            &ps.b,
            &w.a_log,
            &w.dt_bias,
            &staging,
            gdn_state,
            &ps.gdn_out,
            self.gdn_scale,
            cfg.linear_num_key_heads,
            None,
        )?;
        pass.level_barrier(&[&ps.gdn_out, gdn_state])?;
        pass = on_after_mid(pass)?;
        gated_rmsnorm(
            ctx,
            &pass,
            &ps.gdn_out,
            &ps.z,
            &w.norm_w,
            &ps.gdn_gated,
            cfg.rms_norm_eps,
            self.gdn_gate,
        )?;
        pass.level_barrier(&[&ps.gdn_gated])?;
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn attn_batched(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope: Rope<'_>,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        self.attn_batched_theta(
            ctx,
            pass,
            w,
            s,
            ps,
            k_cache,
            v_cache,
            idx_keys,
            blk_keys,
            AttnPos::host(pos),
            self.config.rope_parameters.rope_theta,
            rope,
            hc_inject,
        )
    }

    /// The attention branch over `ps.hc.mixed` at sequence indices
    /// `pos..pos+m` against the given caches, with an explicit RoPE base (the
    /// draft head declares its own) and the rule turning an index into a
    /// rotary position (`rope`). Cache slots and indexer blocks always take
    /// the sequence index.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn attn_batched_theta(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        // GGUF weights: the four projections in as few GEMVs as they allow.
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
                [(&w.q_proj, &ps.qg), (&w.k_proj, &ps.k_new), (&w.v_proj, &ps.v_new)],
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
        pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;
        self.attn_batched_core(
            ctx, pass, w, ps, k_cache, v_cache, idx_keys, blk_keys, at, theta, rope,
        )?;
        Self::project_branch_out(
            ctx,
            pass,
            &ps.attn_gated,
            &w.o_proj,
            &ps.branch_out,
            Some(&s.dequant),
            ps.m,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn attn_batched_core(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        ps: &PrefillScratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        at: AttnPos<'_>,
        theta: f32,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let (nq, hd) = (cfg.num_attention_heads, cfg.head_dim);
        let pos = at.pos;
        let ratio = idx.compress_ratio;
        #[cfg(target_os = "linux")]
        let fused_qk = hd == 256
            && m <= 65535
            && ctx.max_workgroup_invocations() >= 256
            && matches!(rope, Rope::Delta(_))
            && std::env::var_os("LILY_FUSED_QK_ROWS").is_none_or(|v| v != "0");
        #[cfg(not(target_os = "linux"))]
        let fused_qk = false;
        if fused_qk {
            #[cfg(target_os = "linux")]
            let did_fused_all = if let Rope::Delta(delta) = rope {
                crate::kernels::attention::attn_qkv_qsa_prep_q8(
                    ctx,
                    pass,
                    &ps.qg,
                    &w.q_norm,
                    &ps.q,
                    &ps.gate,
                    &ps.k_new,
                    &w.k_norm,
                    k_cache,
                    &ps.v_new,
                    v_cache,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx_keys,
                    nq,
                    idx.n_heads,
                    rot,
                    pos,
                    m,
                    theta,
                    eps,
                    delta,
                )?
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let did_fused_all = false;
            if !did_fused_all {
                #[cfg(target_os = "linux")]
                if let Rope::Delta(delta) = rope {
                    q_norm_rope_split_rows(
                        ctx, pass, &ps.qg, &w.q_norm, &ps.q, &ps.gate, rot, pos, theta,
                        eps, delta,
                    )?;
                    k_norm_rope_scatter_rows(
                        ctx, pass, &ps.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                        delta,
                    )?;
                }
                scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
                qsa::qsa_prep_q(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    &w.indexer.q_norm,
                    &ps.idx_q,
                    idx.n_heads,
                    rot,
                    pos,
                    theta,
                    eps,
                    rope,
                )?;
                qsa::qsa_scatter_keys(
                    ctx,
                    pass,
                    &ps.idx_qk,
                    idx_keys,
                    idx.n_heads,
                    pos,
                )?;
            }
            pass.level_barrier(&[
                &ps.q,
                &ps.gate,
                &k_cache.values,
                &v_cache.values,
                &ps.idx_q,
                idx_keys,
            ])?;
            let mut wrote_blocks = false;
            match (pos.arg, at.block) {
                (Arg::Const(p), _) => {
                    let first_block = p / ratio;
                    let complete = (p + m) / ratio;
                    if complete > first_block {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            first_block,
                            complete - first_block,
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                        wrote_blocks = true;
                    }
                }
                (Arg::Gpu(_), Some((block, count))) => {
                    ensure!(m == 1, "a GPU-supplied position needs a single row");
                    let first_min = pos.min / ratio;
                    let completed_end = (pos.max + 1) / ratio;
                    if completed_end > first_min {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            Pos::gpu(block, first_min, completed_end - 1),
                            Pos::gpu(count, 0, 1),
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                        wrote_blocks = true;
                    }
                }
                (Arg::Gpu(_), None) => {
                    anyhow::bail!("a GPU-supplied position needs its block words")
                }
            }
            if wrote_blocks {
                pass.level_barrier(&[blk_keys])?;
            }
        } else {
            split_q_gate(ctx, pass, &ps.qg, &ps.q, &ps.gate)?;
            rmsnorm_bf16(
                ctx,
                pass,
                &ps.k_new,
                &w.k_norm,
                &ps.k_new,
                eps,
                NORM_WEIGHT_BIAS,
            )?;
            // Indexer: queries for this chunk, raw keys into the cache.
            qsa::qsa_prep_q(
                ctx,
                pass,
                &ps.idx_qk,
                &w.indexer.q_norm,
                &ps.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                rope,
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &ps.idx_qk, idx_keys, idx.n_heads, pos)?;
            pass.level_barrier(&[&ps.q, &ps.gate, &ps.k_new, &ps.idx_q, idx_keys])?;
            rmsnorm_bf16(ctx, pass, &ps.q, &w.q_norm, &ps.q, eps, NORM_WEIGHT_BIAS)?;
            rope_neox(
                ctx,
                pass,
                &ps.k_new,
                cfg.num_key_value_heads,
                rot,
                pos,
                theta,
                rope,
            )?;
            // Block keys for every block this chunk completes.
            match (pos.arg, at.block) {
                (Arg::Const(p), _) => {
                    let first_block = p / ratio;
                    let complete = (p + m) / ratio;
                    if complete > first_block {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            first_block,
                            complete - first_block,
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                    }
                }
                (Arg::Gpu(_), Some((block, count))) => {
                    // The GPU decided whether this single row completes a block;
                    // regardless of how many blocks [pos.min, pos.max] spans (e.g.
                    // deeper speculative chains with drafts >= ratio), one row
                    // completes at most one block and the dispatch is gated by
                    // `count` (0 or 1).
                    ensure!(m == 1, "a GPU-supplied position needs a single row");
                    let first_min = pos.min / ratio;
                    let completed_end = (pos.max + 1) / ratio;
                    if completed_end > first_min {
                        qsa::qsa_block_keys(
                            ctx,
                            pass,
                            idx_keys,
                            &w.indexer.k_norm,
                            blk_keys,
                            ratio,
                            Pos::gpu(block, first_min, completed_end - 1),
                            Pos::gpu(count, 0, 1),
                            rot,
                            theta,
                            eps,
                            rope,
                        )?;
                    }
                }
                (Arg::Gpu(_), None) => {
                    anyhow::bail!("a GPU-supplied position needs its block words")
                }
            }
            pass.level_barrier(&[&ps.q, &ps.k_new, blk_keys])?;
            rope_neox(ctx, pass, &ps.q, nq, rot, pos, theta, rope)?;
            scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
            scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
            pass.level_barrier(&[&ps.q, &k_cache.values, &v_cache.values])?;
        }
        // The caches the dense kernel reads for a window of `len` rows: the
        // bf16 caches themselves, or a q8 cache's window staged as bf16 (the
        // tensor-op kernel takes bf16 device tensors only).
        let dense_kv = |len: usize| -> Result<(&Tensor, &Tensor)> {
            match &ps.kv_staging {
                None => Ok((&k_cache.values, &v_cache.values)),
                Some([ks, vs]) => {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            kv_dequant_q8(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_q8(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Nvfp4 => {
                            kv_dequant_nvfp4(ctx, pass, k_cache, ks, len)?;
                            kv_dequant_nvfp4(ctx, pass, v_cache, vs, len)?;
                        }
                        KvFormat::Bf16 => unreachable!("bf16 has no kv_staging"),
                    }
                    pass.level_barrier(&[ks, vs])?;
                    Ok((ks, vs))
                }
            }
        };
        // Dense attention over that window: a few rows (the verify pass)
        // split the keys across threadgroups, a chunk walks them in the
        // prefill kernel.
        let dense_attn =
            |q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor| -> Result<()> {
                #[cfg(target_os = "linux")]
                if ctx.matrix_units()
                    && q.shape()[0] <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_scratch_numel(
                            q.shape()[0],
                            nq,
                            hd,
                            pos.max + q.shape()[0],
                        )
                {
                    return sdpa_rows_split(
                        ctx,
                        pass,
                        q,
                        k,
                        v,
                        out,
                        pos,
                        self.attn_scale,
                        &ps.attn_rows_split,
                    );
                }
                sdpa_prefill(ctx, pass, q, k, v, out, pos, self.attn_scale)
            };

        let try_dense_split_q8 = |q: &Tensor, out: &Tensor| -> Result<bool> {
            #[cfg(target_os = "linux")]
            {
                let q_rows = q.shape()[0];
                if !ctx.matrix_units()
                    && m <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && k_cache.scales.is_some()
                    && q_rows <= SDPA_ROWS_SPLIT_MAX_ROWS
                    && 32 * (nq / cfg.num_key_value_heads)
                        <= ctx.max_workgroup_invocations()
                    && ps.attn_rows_split.numel()
                        >= sdpa_rows_split_q8_scratch_numel(
                            q_rows,
                            nq,
                            hd,
                            pos.max + q_rows,
                        )
                {
                    match k_cache.kv().format()? {
                        KvFormat::Q8 => {
                            sdpa_rows_split_q8(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        KvFormat::Nvfp4 => {
                            sdpa_rows_split_nvfp4(
                                ctx,
                                pass,
                                q,
                                k_cache,
                                v_cache,
                                out,
                                pos,
                                self.attn_scale,
                                &ps.attn_rows_split,
                            )?;
                            return Ok(true);
                        }
                        KvFormat::Bf16 => {}
                    }
                }
            }
            let _ = (q, out);
            Ok(false)
        };

        // A verification pass may straddle the dense/sparse boundary.
        // Match the decode kernel for each prefix and gate each row once.
        // With a gated dense prefix, at most MAX_DRAFTS sparse rows
        // remain. They must use Split so they too are gated in place.
        const { assert!(MAX_DRAFTS < qsa::QSA_QUERY_MIN_ROWS) };
        let dense_rows = idx.dense_limit().saturating_sub(pos.max).min(m);
        #[cfg(target_os = "linux")]
        let dense_gated = if ps.verify
            && ctx.matrix_units()
            && dense_rows > 0
            && k_cache.scales.is_some()
            && hd == 256
            && ctx.max_workgroup_invocations() >= 256
            && pos.max + dense_rows < crate::kernels::attention::GQA_FOLD_MIN_CONTEXT
            && let Arg::Const(base) = pos.arg
        {
            crate::kernels::attention::sdpa_verify_q8_gated(
                ctx,
                pass,
                &prefix_rows(&ps.q, dense_rows)?,
                k_cache,
                v_cache,
                &prefix_rows(&ps.gate, dense_rows)?,
                &prefix_rows(&ps.attn_gated, dense_rows)?,
                base,
                self.attn_scale,
                &ps.attn_rows_split,
            )?;
            if dense_rows == m {
                return pass.level_barrier(&[&ps.attn_gated]);
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let dense_gated = false;

        if pos.max + m <= idx.dense_limit() {
            // Every query sees at most the budget: the selection is the whole
            // causal window, so the dense kernel is exact.
            if !try_dense_split_q8(&ps.q, &ps.attn_o)? {
                let (k_dense, v_dense) = dense_kv(pos.max + m)?;
                dense_attn(&ps.q, k_dense, v_dense, &ps.attn_o)?;
            }
        } else {
            // Rows whose causal window still fits the budget select every
            // visible block, so the dense kernel is exact for them: the
            // chunk's prefix up to the dense limit (empty when the chunk
            // starts past it). The rest goes through the indexer.
            let sparse_rows = m.saturating_sub(dense_rows);
            let will_use_query = sparse_rows > 0
                && matches!(
                    ps.qsa.route.for_rows(sparse_rows.min(ps.qsa.n_sel.numel())),
                    SparseAttnRoute::Query
                );
            // On Linux matrix-unit GPUs, stage the Q8 KV cache into BF16 once
            // per layer when sparse attention will run the query kernel and the
            // cache fits in `kv_staging` (up to 16K tokens, 32 MB): `kv_dequant_q8`
            // takes ~0.05 ms/layer and lets both dense and sparse Flash Attention
            // read BF16 directly without inner-loop Q8 dequantization. Small
            // verify/draft batches (`SparseAttnRoute::Split`) read Q8 directly and
            // must not pay the staging cost.
            let stage_sparse_bf16 = cfg!(target_os = "linux")
                && (ctx.matrix_units() || qsa::qsa_attention_m8_supported(ctx))
                && will_use_query
                && ps
                    .kv_staging
                    .as_ref()
                    .is_some_and(|[ks, _]| pos.max + m <= ks.shape()[1])
                && std::env::var_os("LILY_QSA_STAGE_BF16").is_none_or(|v| v != "0");
            let staged_kv: Option<(&Tensor, &Tensor)> =
                if stage_sparse_bf16 { Some(dense_kv(pos.max + m)?) } else { None };
            if dense_rows > 0 && !dense_gated {
                let q = ps.q.view(0, &[dense_rows, nq, hd])?;
                let out = ps.attn_o.view(0, &[dense_rows, nq, hd])?;
                if staged_kv.is_some() || !try_dense_split_q8(&q, &out)? {
                    let (k_dense, v_dense) = match staged_kv {
                        Some(kv) => kv,
                        None => dense_kv(pos.max + dense_rows)?,
                    };
                    dense_attn(&q, k_dense, v_dense, &out)?;
                }
            }
            let mut gated_in_place = false;
            let qb_cap = ps.qsa.n_sel.numel();
            for q0 in (dense_rows..m).step_by(qb_cap) {
                let qb = qb_cap.min(m - q0);
                let base = pos.offset(q0)?;
                let nb_max = qsa::visible_blocks(base.max + qb - 1, idx.compress_ratio);
                let idx_q = ps.idx_q.view(
                    q0 * idx.n_heads * INDEXER_D,
                    &[qb, idx.n_heads, INDEXER_D],
                )?;
                let q = ps.q.view(q0 * nq * hd, &[qb, nq, hd])?;
                let out = ps.attn_o.view(q0 * nq * hd, &[qb, nq, hd])?;
                qsa::qsa_scores(
                    ctx,
                    pass,
                    &idx_q,
                    blk_keys,
                    &ps.qsa.scores,
                    idx.n_heads,
                    nb_max,
                    base,
                    idx.compress_ratio,
                )?;
                pass.level_barrier(&[&ps.qsa.scores])?;
                qsa::qsa_select_blocks(
                    ctx,
                    pass,
                    &ps.qsa.scores,
                    &ps.qsa.sel,
                    &ps.qsa.n_sel,
                    qb,
                    nb_max,
                    base,
                    idx.compress_ratio,
                    idx.block_topk(),
                )?;
                pass.level_barrier(&[&ps.qsa.sel, &ps.qsa.n_sel])?;
                match ps.qsa.route.for_rows(qb) {
                    SparseAttnRoute::Split
                        if dense_gated || (dense_rows == 0 && qb == m) =>
                    {
                        qsa::qsa_attention_bf16_gated(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &ps.gate.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &ps.attn_gated.view(q0 * nq * hd, &[qb, nq, hd])?,
                            &out,
                            &ps.qsa.split_scratch(),
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?;
                        gated_in_place = true;
                    }
                    SparseAttnRoute::Split => qsa::qsa_attention(
                        ctx,
                        pass,
                        &q,
                        k_cache,
                        v_cache,
                        &ps.qsa.sel,
                        &ps.qsa.n_sel,
                        &out,
                        &ps.qsa.split_scratch(),
                        qb,
                        idx.block_topk(),
                        idx.compress_ratio,
                        base,
                        self.attn_scale,
                    )?,
                    SparseAttnRoute::Query => match staged_kv {
                        Some((ks, vs)) => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            ks,
                            vs,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                        None if k_cache.kv().format()? == KvFormat::Nvfp4
                            || (!ctx.matrix_units()
                                && k_cache.scales.is_some()
                                && !ctx.shader_int8()) =>
                        {
                            qsa::qsa_attention(
                                ctx,
                                pass,
                                &q,
                                k_cache,
                                v_cache,
                                &ps.qsa.sel,
                                &ps.qsa.n_sel,
                                &out,
                                &ps.qsa.split_scratch(),
                                qb,
                                idx.block_topk(),
                                idx.compress_ratio,
                                base,
                                self.attn_scale,
                            )?
                        }
                        None => qsa::qsa_attention_query(
                            ctx,
                            pass,
                            &q,
                            k_cache,
                            v_cache,
                            &ps.qsa.sel,
                            &ps.qsa.n_sel,
                            &out,
                            qb,
                            idx.block_topk(),
                            idx.compress_ratio,
                            base,
                            self.attn_scale,
                        )?,
                    },
                }
                // The next sub-batch reuses the score and selection scratch.
                if q0 + qb < m {
                    pass.level_barrier(&[&out])?;
                }
            }
            if gated_in_place {
                return pass.level_barrier(&[&ps.attn_gated]);
            }
        }
        pass.level_barrier(&[&ps.attn_o])?;
        sigmoid_mul_bf16(ctx, pass, &ps.gate, &ps.attn_o, &ps.attn_gated)?;
        pass.level_barrier(&[&ps.attn_gated])
    }

    // --- draft head -----------------------------------------------------------

    /// Runs the draft head over the chunk during prefill so its caches keep up
    /// with the trunk: row `j` pairs the trunk hidden of token `pos+j-1` with
    /// token `pos+j` (the previous chunk's last hidden comes from the state;
    /// at position 0 there is no earlier hidden, so that row is skipped).
    /// Afterwards the state's hidden holds the chunk's last row. Row `j`'s
    /// token is `pos+j`; when that is an image placeholder the head is fed
    /// the image's row instead of the placeholder's embedding (`images`), as
    /// the trunk was.
    ///
    /// Only the head's cache writes are ever read again: the state's hidden
    /// is overwritten with the trunk's right after, and the speculative
    /// step's head work runs its own full block. So the catch-up stops after
    /// them ([`Self::mtp_block_caches`]): no query, attention, output
    /// projection, injects or MoE. The caches come out bit-identical to the
    /// full block's (measured 2 to 4 % less prefill wall time, 2026-10).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn mtp_catch_up(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        mst: &MtpState,
        pos: usize,
        s: &Scratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        images: &[ImageEmbeds<'_>],
    ) -> Result<()> {
        let wide = self.config.hc_width();
        let m = ps.m;
        let hidden_in = ps
            .mtp_hidden_in
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without prefill scratch"))?;
        let (rows, pos0) = if pos > 0 { (m, pos - 1) } else { (m - 1, 0) };
        if rows > 0 {
            if pos > 0 {
                copy_words(ctx, pass, &mst.hidden, &hidden_in.view(0, &[wide])?)?;
                if m > 1 {
                    copy_words(
                        ctx,
                        pass,
                        &ps.hyper.view(0, &[m - 1, wide])?,
                        &hidden_in.view(wide, &[m - 1, wide])?,
                    )?;
                }
            } else {
                copy_words(
                    ctx,
                    pass,
                    &ps.hyper.view(0, &[m - 1, wide])?,
                    &hidden_in.view(0, &[m - 1, wide])?,
                )?;
            }
            let (ids, first_token) = if pos > 0 {
                (ps.ids.view(0, &[m])?, pos)
            } else {
                (ps.ids.view(1, &[m - 1])?, 1)
            };
            let overrides =
                row_overrides(images, first_token, rows, self.config.hidden_size)?;
            pass.level_barrier(&[hidden_in])?;
            let ps_rows = ps.rows(rows)?;
            let hidden = hidden_in.view(0, &[rows, wide])?;
            // With a paged embedding the chunk's x holds its own tokens'
            // rows (staged for the trunk, which read them at the pass's
            // start): they are the catch-up's ids, shifted by one in the
            // first chunk, so the draft head embeds them exactly instead of
            // from its narrow rows.
            let x_staged = self.weights.embed_paged.is_some();
            if x_staged && pos == 0 {
                let h = self.config.hidden_size;
                let shifted = ps.branch_out.view(0, &[rows, h])?;
                copy_words(ctx, pass, &ps.x.view(h, &[rows, h])?, &shifted)?;
                pass.level_barrier(&[&shifted])?;
                copy_words(ctx, pass, &shifted, &ps_rows.x)?;
            }
            self.mtp_block_caches(
                ctx, pass, mtp, mst, &hidden, &ids, pos0, s, &ps_rows, rope,
                &overrides, x_staged,
            )?;
        }
        // The chunk's last trunk hidden pairs with the next token, whenever
        // it arrives. (Ordered after the reads above by the block's barriers,
        // or trivially when no row ran.)
        copy_words(ctx, pass, &ps.hyper.view((m - 1) * wide, &[wide])?, &mst.hidden)?;
        pass.level_barrier(&[&mst.hidden])
    }

    /// The draft head's block over `rows` inputs: `hidden` (`[rows, G*H]`
    /// trunk or head residuals) and `ids` (`[rows]`, the tokens following
    /// them) become the head's residual in `ps.mtp_hyper`, and the block runs
    /// at head positions `pos0..pos0+rows` against the head's caches, roped
    /// by `rope`; `overrides` are the image rows standing in for placeholder
    /// ids among `ids`; with `x_staged`, `ps.x` already holds the ids' rows.
    /// Leaves `ps.mtp_hyper` ordered.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn mtp_block(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: AttnPos<'_>,
        s: &Scratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let theta = self.mtp_theta();

        // The block itself: a trunk-style attention layer with its own RoPE base.
        let Mixer::Attn(w) = &mtp.layer.mixer else {
            anyhow::bail!("draft head block is not attention")
        };
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = &mst.layer
        else {
            anyhow::bail!("draft head state is not attention")
        };
        self.hc_read_batched(ctx, pass, &mtp.layer.attn_hc, hyper, s, ps)?;
        let mtp_fuse = ps.m <= crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
        let mtp_hc = mtp_fuse.then_some(crate::kernels::qwen_gguf::HcInjectTarget {
            hyper,
            inj: &ps.hc.inj,
            g,
        });
        let attn_injected = self.attn_batched_theta(
            ctx, pass, w, s, ps, k_cache, v_cache, idx_keys, blk_keys, pos0, theta,
            rope, mtp_hc,
        )?;
        if attn_injected {
            pass.level_barrier(&[hyper])?;
            self.hc_read_batched_after(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                s,
                ps,
                false,
            )?;
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            self.hc_read_batched_after(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                s,
                ps,
                true,
            )?;
        }
        let moe_injected = prefill_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &mtp.layer.ffn,
            &PrefillMoeIo {
                x: &ps.hc.mixed,
                out: &ps.branch_out,
                stack: &ps.stack,
                mlp_gate: &ps.mlp_gate,
                mlp_up: &ps.mlp_up,
                mlp_act: &ps.mlp_act,
                dequant: &s.dequant,
                hc_inject: mtp_hc,
            },
            &ps.moe,
        )?;
        if moe_injected {
            pass.level_barrier(&[hyper])
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            hc_inject_bf16(ctx, pass, hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[hyper])
        }
    }

    /// The draft head's RoPE base (its own when the config declares one).
    pub(in crate::qwen4exp) fn mtp_theta(&self) -> f32 {
        let cfg = &self.config;
        cfg.mtp.map_or(cfg.rope_parameters.rope_theta, |m| m.rope_theta)
    }

    /// The draft head's input over `ps.m` rows: `hidden` (`[rows, G*H]`)
    /// and `ids` become the residual (per stream `fc_hidden(norm(stream))`
    /// plus the broadcast `fc_embedding(norm(embed(id)))`) in
    /// `ps.mtp_hyper`, which is returned ordered. `overrides` replace
    /// placeholder rows' embeddings.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn mtp_input<'p>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        hidden: &Tensor,
        ids: &Tensor,
        s: &Scratch,
        ps: &'p PrefillScratch,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<&'p Tensor> {
        let cfg = &self.config;
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        let rows = ps.m;
        ensure!(
            hidden.shape() == [rows, g * h] && ids.numel() == rows,
            "draft head input shape mismatch"
        );
        let hyper = ps
            .mtp_hyper
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft head without scratch"))?;

        // Per stream: fc_hidden(norm(stream)); shared: fc_embedding(norm(emb)).
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            hidden,
            &mtp.norm_hidden,
            &ps.hc.hn,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        // `x_staged`: `ps.x` already holds these ids' rows (a paged
        // embedding's rows staged by the host or picked from them).
        if !x_staged {
            self.embed_draft_rows(ctx, pass, ids, &ps.x)?;
        }
        if !overrides.is_empty() {
            pass.level_barrier(&[&ps.x])?;
            override_rows(ctx, pass, &ps.x, overrides, h)?;
        }
        pass.level_barrier(&[&ps.hc.hn, &ps.x])?;
        let hn_streams = ps.hc.hn.view(0, &[rows * g, h])?;
        let hyper_streams = hyper.view(0, &[rows * g, h])?;
        project_mat(
            ctx,
            pass,
            &hn_streams,
            &mtp.fc_hidden,
            &hyper_streams,
            &s.dequant,
        )?;
        rmsnorm_bf16(
            ctx,
            pass,
            &ps.x,
            &mtp.norm_embedding,
            &ps.x,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[hyper, &ps.x])?;
        project_mat(ctx, pass, &ps.x, &mtp.fc_embedding, &ps.branch_out, &s.dequant)?;
        pass.level_barrier(&[&ps.branch_out])?;
        hc_broadcast_bf16(ctx, pass, &ps.branch_out, &ps.hc.up, h, g)?;
        pass.level_barrier(&[&ps.hc.up])?;
        add_bf16(ctx, pass, hyper, &ps.hc.up, hyper)?;
        pass.level_barrier(&[hyper])?;
        Ok(hyper)
    }

    /// The catch-up's block: what [`Self::mtp_block`]
    /// writes into the head's caches at sequence indices `pos0..pos0+ps.m`,
    /// and nothing else. The head's input and its attention read run as in
    /// the full block (they produce the attention layer's input), then
    /// [`Self::attn_cache_writes`]. The residual left in `ps.mtp_hyper` is
    /// the block's input, not its output, so only a catch-up, which never
    /// reads it, may call this.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn mtp_block_caches(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpWeights,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: usize,
        s: &Scratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let Mixer::Attn(w) = &mtp.layer.mixer else {
            anyhow::bail!("draft head block is not attention")
        };
        self.hc_read_batched(ctx, pass, &mtp.layer.attn_hc, hyper, s, ps)?;
        self.attn_cache_writes(ctx, pass, w, s, ps, &mst.layer, pos0, rope)
    }

    /// The cache writes of [`Self::attn_batched_theta`] over `ps.hc.mixed`
    /// at sequence indices `pos..pos+m` and the draft head's RoPE base, with
    /// the same kernels on the same inputs: K and V projected (their slices
    /// of `qkv_proj`; the fused stack is taken only when every slice picks
    /// the stack's skinny variant, so a slice alone reduces exactly as in
    /// the stack), K normed and roped, both scattered into the caches, the
    /// indexer's raw keys scattered and the block keys of every block the
    /// rows complete. No query, attention, output gate or output
    /// projection: `ps.branch_out` is not written. Leaves the caches
    /// ordered.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn attn_cache_writes(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        ps: &PrefillScratch,
        layer: &LayerState,
        pos: usize,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let theta = self.mtp_theta();
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = layer else {
            anyhow::bail!("draft head state is not attention")
        };

        let grouped = crate::moe_ffn::gguf_project_sets(
            ctx,
            pass,
            &ps.hc.mixed,
            &[
                (&w.k_proj, &ps.k_new),
                (&w.v_proj, &ps.v_new),
                (&w.indexer.qk_proj, &ps.idx_qk),
            ],
        )?;
        if !grouped {
            project_mat(ctx, pass, &ps.hc.mixed, &w.k_proj, &ps.k_new, &s.dequant)?;
            project_mat(ctx, pass, &ps.hc.mixed, &w.v_proj, &ps.v_new, &s.dequant)?;
            project_mat(
                ctx,
                pass,
                &ps.hc.mixed,
                &w.indexer.qk_proj,
                &ps.idx_qk,
                &s.dequant,
            )?;
        }
        pass.level_barrier(&[&ps.k_new, &ps.v_new, &ps.idx_qk])?;
        rmsnorm_bf16(
            ctx,
            pass,
            &ps.k_new,
            &w.k_norm,
            &ps.k_new,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        qsa::qsa_scatter_keys(ctx, pass, &ps.idx_qk, idx_keys, idx.n_heads, pos)?;
        pass.level_barrier(&[&ps.k_new, idx_keys])?;
        rope_neox(
            ctx,
            pass,
            &ps.k_new,
            cfg.num_key_value_heads,
            rot,
            pos,
            theta,
            rope,
        )?;
        // Block keys for every block this chunk completes.
        let ratio = idx.compress_ratio;
        let first_block = pos / ratio;
        let complete = (pos + m) / ratio;
        if complete > first_block {
            qsa::qsa_block_keys(
                ctx,
                pass,
                idx_keys,
                &w.indexer.k_norm,
                blk_keys,
                ratio,
                first_block,
                complete - first_block,
                rot,
                theta,
                eps,
                rope,
            )?;
        }
        pass.level_barrier(&[&ps.k_new, blk_keys])?;
        scatter_kv(ctx, pass, k_cache, &ps.k_new, pos)?;
        scatter_kv(ctx, pass, v_cache, &ps.v_new, pos)?;
        pass.level_barrier(&[&k_cache.values, &v_cache.values])
    }
}
