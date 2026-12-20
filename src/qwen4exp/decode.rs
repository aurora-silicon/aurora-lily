//! Single-token and adaptive decode graph encoding helpers for
//! [`Qwen4ExpModel`]. Extracted from `model.rs`.

use super::*;

impl Qwen4ExpModel {
    /// Encodes one decode step reading `next_token[slot_in]` and drawing
    /// into `next_token[slot_out]`, without committing. Without `park` the
    /// caller stages the token's n-gram rows first, then commits and advances
    /// `pos`. With `park` (a value from [`StepSync::arm`]) the pass waits on
    /// the step sync right before the n-gram gather, so it can be committed
    /// at once and released after staging.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
        park: Option<u64>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(state.spec.is_none(), "decode step during a pending speculative step");
        let pass = ctx.begin_concurrent()?;
        pass.set_label("decode");
        self.encode_decode_graph(ctx, &pass, state, s, slot_in, slot_out, draw, park)?;
        pass.end()
    }

    /// The draft head's embedding of `ids` (GPU-written token ids) into
    /// `out`: the table, or with a paged embedding its resident narrow rows,
    /// which embed an id outside the draft head's narrow LM head as zeros
    /// (`super::embed`; the trunk never reads these).
    pub(in crate::qwen4exp) fn embed_draft_rows(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        ids: &Tensor,
        out: &Tensor,
    ) -> Result<()> {
        if self.weights.embed_paged.is_none() {
            return embed_rows(ctx, pass, &self.weights.embed_tokens, ids, out);
        }
        crate::kernels::qwen_gguf::embed_narrow_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            crate::qwen4exp::spec::DRAFT_LOW_ROWS,
            crate::qwen4exp::spec::DRAFT_SPECIAL_FROM,
            ids,
            out,
            ids.numel(),
        )
    }

    /// With a paged embedding, the draft pass's embedding of a verify pass's
    /// `draws` into `ps.x`, which holds the rows of the pass's `inputs`: a
    /// draw equal to the next input (an accepted draft) takes that input's
    /// exact row, any other its narrow row. Uses `ps.branch_out`; `ps.x` is
    /// ordered by the head's input.
    pub(in crate::qwen4exp) fn embed_draws_staged(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        draws: &Tensor,
        inputs: &Tensor,
        ps: &PrefillScratch,
    ) -> Result<()> {
        crate::kernels::qwen_gguf::embed_draws_bf16(
            ctx,
            pass,
            self.narrow_embed()?,
            crate::qwen4exp::spec::DRAFT_LOW_ROWS,
            crate::qwen4exp::spec::DRAFT_SPECIAL_FROM,
            draws,
            inputs,
            &ps.x,
            &ps.branch_out,
            ps.m,
        )?;
        pass.level_barrier(&[&ps.branch_out])?;
        copy_words(ctx, pass, &ps.branch_out, &ps.x)
    }

    /// With a paged embedding, writes the rows of `ids` into the prefill
    /// scratch's x for a host-driven draft pass's catch-up over them. The
    /// GPU must not be using the prefill scratch.
    pub(in crate::qwen4exp) fn stage_draft_rows(
        &self,
        s: &Scratch,
        ids: &[u32],
    ) -> Result<()> {
        if let (Some(e), Some(ps)) = (&self.weights.embed_paged, &s.prefill) {
            e.fill(ids, &ps.x)?;
        }
        Ok(())
    }

    /// The draft head's resident narrow rows of a paged embedding.
    pub(in crate::qwen4exp) fn narrow_embed(
        &self,
    ) -> Result<&crate::kernels::qwen_gguf::QWeight> {
        self.weights
            .embed_tokens
            .gguf()
            .and_then(|g| g.parts.first())
            .ok_or_else(|| anyhow::anyhow!("a paged embedding without its narrow rows"))
    }

    /// Host work for the step consuming `token`: stage its n-gram rows and
    /// advance the hash history.
    pub fn prepare_step_inputs(
        &self,
        state: &mut DecodeState,
        s: &Scratch,
        token: u32,
    ) -> Result<()> {
        ensure!(
            (token as usize) < self.config.vocab_size,
            "token id {token} is outside the vocabulary of {}",
            self.config.vocab_size
        );
        if let (Some(pst), Some(p)) = (&mut state.ple, &s.ple) {
            let w = self
                .weights
                .layers
                .iter()
                .find_map(|l| l.ple.as_deref())
                .expect("PLE state without weights");
            self.stage_ngram(w, p, &[token], pst.hist)?;
            pst.hist = NgramHasher::advance(pst.hist, &[token]);
        }
        if let (Some(e), Some(row)) = (&self.weights.embed_paged, &s.embed_row) {
            e.fill(&[token], row)?;
        }
        Ok(())
    }

    // --- decode -------------------------------------------------------------

    /// Encodes one concurrent-dispatch decode graph at `state.pos`. The
    /// concurrent encoder has no implicit dispatch ordering: `level_barrier`
    /// marks every true inter-level data edge.
    /// Encodes one trunk decoder layer for single-token decode.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn encode_decode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DecodeState,
        s: &Scratch,
        layer_index: usize,
        park: Option<u64>,
        mut pending_inject: bool,
        allow_defer_next: bool,
        record_logs: bool,
    ) -> Result<bool> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let conv_slot = state.conv_slot;
        let layer = &self.weights.layers[layer_index];
        let lstate = &state.layers[layer_index];

        if let (Some(ple_w), Some(ple_s), Some(pst)) = (&layer.ple, &s.ple, &state.ple)
        {
            if let Some(value) = park.filter(|_| s.embed_row.is_none()) {
                // First use of host-staged data: the n-gram rows. The
                // embedding and the layers above ran while the host
                // read the token and staged them.
                s.sync.encode_wait(pass, value)?;
            }
            if !crate::ablate::on(crate::ablate::Group::Ple) {
                self.ple_decode(ctx, pass, ple_w, ple_s, pst, conv_slot, s)?;
            }
        }

        self.hc_read_decode_after(ctx, pass, &layer.attn_hc, s, pending_inject)?;
        pending_inject = false;
        if record_logs
            && let (Some(df), Some(dsc)) = (&self.weights.dflash2, &s.dflash2)
            && let Some(tap) = df.config.tap_index_at_layer_entry(layer_index)
        {
            crate::kernels::dflash2::pack_aux_bf16(
                ctx,
                pass,
                &s.hc.mixed,
                &dsc.aux_verify,
                h,
                df.config.target_layer_ids.len(),
                tap,
                0,
                1,
            )?;
        }
        let decode_hc = (!crate::ablate::on(crate::ablate::Group::Inject)).then_some(
            crate::kernels::qwen_gguf::HcInjectTarget {
                hyper: &s.hyper,
                inj: &s.hc.inj,
                g,
            },
        );
        let mixer_injected = match (&layer.mixer, lstate) {
            (Mixer::Gdn(w), LayerState::Gdn { state, conv_windows }) => self
                .gdn_decode_branch(
                    ctx,
                    pass,
                    w,
                    s,
                    state,
                    &conv_windows[conv_slot],
                    decode_hc,
                )?,
            (
                Mixer::Attn(w),
                LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
            ) => self.attn_decode_branch(
                ctx,
                pass,
                w,
                s,
                k_cache,
                v_cache,
                idx_keys,
                blk_keys,
                state.pos,
                state.rope_delta,
                decode_hc,
            )?,
            _ => anyhow::bail!("layer/state kind mismatch"),
        };
        let defer_attn_inject = if mixer_injected {
            pass.level_barrier(&[&s.hyper])?;
            false
        } else {
            pass.level_barrier(&[&s.branch_out])?;
            let defer = !crate::ablate::on(crate::ablate::Group::Inject)
                && !crate::ablate::on(crate::ablate::Group::Hc)
                && self.hc_read_fast_supported(
                    ctx,
                    &layer.mlp_hc,
                    &s.hyper,
                    &s.hc,
                    Some(&s.branch_out),
                );
            if !defer && !crate::ablate::on(crate::ablate::Group::Inject) {
                hc_inject_bf16(ctx, pass, &s.hyper, &s.branch_out, &s.hc.inj, h, g)?;
                pass.level_barrier(&[&s.hyper])?;
            }
            defer
        };

        self.hc_read_decode_after(ctx, pass, &layer.mlp_hc, s, defer_attn_inject)?;
        let moe_hc = (!record_logs
            || (s.expert_pred.is_none()
                && s.expert_log.is_none()
                && s.trunk_log.is_none()))
        .then_some(decode_hc)
        .flatten();
        let moe_injected = decode_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &layer.ffn,
            &DecodeMoeIo {
                x: &s.hc.mixed,
                out: &s.branch_out,
                mlp_gu: &s.mlp_gu,
                mlp_gate: &s.mlp_gate,
                mlp_up: &s.mlp_up,
                mlp_act: &s.mlp_act,
                hc_inject: moe_hc,
            },
            &s.moe,
        )?;
        let hc_mean_tap = record_logs
            .then(|| {
                s.dflash2.as_ref().and_then(|dsc| {
                    self.weights.dflash2.as_ref().and_then(|df| {
                        df.config
                            .tap_index_at_layer_exit(layer_index)
                            .map(|tap| (df, dsc, tap))
                    })
                })
            })
            .flatten();
        if moe_injected {
            pass.level_barrier(&[&s.hyper])?;
            if let Some((df, dsc, tap)) = hc_mean_tap {
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    pass,
                    &s.hyper,
                    &dsc.aux_verify,
                    h,
                    g,
                    df.config.target_layer_ids.len(),
                    tap,
                    0,
                    1,
                )?;
                pass.level_barrier(&[&dsc.aux_verify])?;
            }
        } else {
            pass.level_barrier(&[&s.branch_out])?;
            if record_logs {
                self.encode_read_check(
                    ctx,
                    pass,
                    s,
                    layer_index,
                    &s.hyper,
                    state.pos,
                    1,
                    true,
                )?;
            }
            let next_hc = if layer_index + 1 < self.weights.layers.len() {
                self.weights.layers[layer_index + 1]
                    .ple
                    .is_none()
                    .then_some(&self.weights.layers[layer_index + 1].attn_hc)
            } else {
                Some(&self.weights.final_mixer)
            };
            let defer_mlp_inject = allow_defer_next
                && !crate::ablate::on(crate::ablate::Group::Inject)
                && !crate::ablate::on(crate::ablate::Group::Hc)
                && (!record_logs || (s.expert_log.is_none() && s.trunk_log.is_none()))
                && hc_mean_tap.is_none()
                && next_hc.is_some_and(|hc| {
                    self.hc_read_fast_supported(
                        ctx,
                        hc,
                        &s.hyper,
                        &s.hc,
                        Some(&s.branch_out),
                    )
                });
            if defer_mlp_inject {
                pending_inject = true;
            } else {
                if !crate::ablate::on(crate::ablate::Group::Inject) {
                    hc_inject_bf16(
                        ctx,
                        pass,
                        &s.hyper,
                        &s.branch_out,
                        &s.hc.inj,
                        h,
                        g,
                    )?;
                    pass.level_barrier(&[&s.hyper])?;
                }
                if let Some((df, dsc, tap)) = hc_mean_tap {
                    crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                        ctx,
                        pass,
                        &s.hyper,
                        &dsc.aux_verify,
                        h,
                        g,
                        df.config.target_layer_ids.len(),
                        tap,
                        0,
                        1,
                    )?;
                    pass.level_barrier(&[&dsc.aux_verify])?;
                }
                if record_logs {
                    self.encode_routing_log(
                        ctx,
                        pass,
                        s,
                        layer_index,
                        &s.hc.mixed,
                        &s.hyper,
                        &s.moe.indices,
                        state.pos,
                        1,
                        true,
                    )?;
                }
            }
        }
        Ok(pending_inject)
    }

    /// Encodes the token embedding + 4-stream HC broadcast for one decode step.
    pub(in crate::qwen4exp) fn encode_decode_embed(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        s: &Scratch,
        slot_in: usize,
        park: Option<u64>,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let ids = s.next_token.view(slot_in, &[1])?;
        match &s.embed_row {
            // A paged embedding: the host stages the token's row once it has
            // read the token, so a parked step waits for its release here,
            // before the first level, rather than before the n-gram gather.
            Some(row) => {
                if let Some(value) = park {
                    s.sync.encode_wait(pass, value)?;
                }
                copy_words(ctx, pass, row, &s.x)?;
            }
            None => embed_rows(ctx, pass, &self.weights.embed_tokens, &ids, &s.x)?,
        }
        pass.level_barrier(&[&s.x])?;
        hc_broadcast_bf16(ctx, pass, &s.x, &s.hyper, h, g)?;
        pass.level_barrier(&[&s.hyper])
    }

    /// Encodes the final mixer, LM head, sampling, and completion signal for
    /// one decode step.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn encode_decode_head(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DecodeState,
        s: &Scratch,
        slot_out: usize,
        draw: Draw<'_>,
        pending_inject: bool,
    ) -> Result<()> {
        self.hc_read_decode_after(
            ctx,
            pass,
            &self.weights.final_mixer,
            s,
            pending_inject,
        )?;
        if !crate::ablate::on(crate::ablate::Group::Head) {
            linear_gemv(ctx, pass, &self.weights.lm_head, &s.hc.mixed, &s.logits)?;
            pass.level_barrier(&[&s.logits])?;
        }
        let out = s.next_token.view(slot_out, &[1])?;
        sample_f32(ctx, pass, &s.logits, &s.sampler, draw.params, draw.step, &out)?;
        pass.level_barrier(&[&s.next_token])?;
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.weights.dflash2, &state.dflash2, &s.dflash2)
        {
            // Plain decode does not update `blk.40` MTP's caches, so disable
            // hybrid fallback to MTP on this state until reset/restored cleanly.
            if let Some(h) = &state.hybrid {
                h.invalidate_mtp();
            }
            pass.level_barrier(&[&dsc.aux_verify])?;
            df.materialize_ctx(
                ctx,
                pass,
                dst,
                dsc,
                &dsc.aux_verify,
                1,
                Arg::Const(1),
                state.pos,
                0,
                &s.dequant,
            )?;
        }
        s.sync.signal_done(pass)
    }

    /// Encodes the full single-token decode graph into one compute pass (used
    /// for unlooped decode, fixed-depth looped decode, warm-up, and probes).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn encode_decode_graph(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &DecodeState,
        s: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
        park: Option<u64>,
    ) -> Result<()> {
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let conv_slot = state.conv_slot;
        self.set_cache_position(Some(state.pos));

        self.encode_decode_embed(ctx, pass, s, slot_in, park)?;

        let mut pending_inject = false;
        let num_layers = self.weights.layers.len();
        if let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.num_passes > 1)
        {
            let ld = s.loop_decode.as_ref().ok_or_else(|| {
                anyhow::anyhow!("loop_decode scratch missing for looped decode")
            })?;
            let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
            let ratio = cfg.indexer.compress_ratio;
            for lid in 0..cs {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    park,
                    pending_inject,
                    lid + 1 < cs,
                    true,
                )?;
            }
            copy_words(ctx, pass, &s.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &s.hyper])?;
            sidecar.snapshot_pre_decode(ctx, pass, &state.layers, conv_slot, ld)?;

            for lid in cs..ce {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    None,
                    pending_inject,
                    lid + 1 < ce,
                    true,
                )?;
            }
            sidecar.barrier_core_state(pass, &state.layers, conv_slot, true)?;
            sidecar.snapshot_p1_decode(
                ctx,
                pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            copy_words(ctx, pass, &s.hyper, &ld.s_prev)?;
            if sidecar.adaptive {
                copy_words(ctx, pass, &s.hyper, &ld.out_h)?;
                loop_hc_syndrome(ctx, pass, &s.hyper, &ld.syn1, 1, h, g)?;
                pass.level_barrier(&[&ld.s_prev, &ld.out_h, &ld.syn1, &s.hyper])?;
            } else {
                pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
            }

            let extra = sidecar.num_passes - 1;
            let work = ld.work_bufs();
            for pass_idx in 0..extra {
                sidecar.restore_pre_decode(ctx, pass, &state.layers, conv_slot, ld)?;
                sidecar.apply_entry(
                    ctx,
                    pass,
                    pass_idx,
                    &ld.anchor_h,
                    &ld.s_prev,
                    &s.hyper,
                    &work,
                    1,
                    false,
                )?;
                for lid in cs..ce {
                    if sidecar.has_mixer(lid) {
                        sidecar.apply_mixer(
                            ctx, pass, pass_idx, lid, &s.hyper, &ld.s_prev, &work, 1,
                            false,
                        )?;
                    }
                    let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                    pending_inject = self.encode_decode_layer(
                        ctx,
                        pass,
                        state,
                        s,
                        lid,
                        None,
                        pending_inject,
                        allow_defer,
                        false,
                    )?;
                }
                sidecar.barrier_core_state(pass, &state.layers, conv_slot, true)?;
                if sidecar.adaptive {
                    if pass_idx == 0 {
                        copy_words(ctx, pass, &s.hyper, &ld.s_prev)?;
                        loop_hc_syndrome(ctx, pass, &s.hyper, &ld.syn2, 1, h, g)?;
                        loop_select_rows(
                            ctx,
                            pass,
                            &ld.out_h,
                            &s.hyper,
                            &ld.syn1,
                            &ld.syn1,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            0,
                        )?;
                        pass.level_barrier(&[
                            &ld.s_prev, &ld.syn2, &ld.out_h, &s.hyper,
                        ])?;
                    } else {
                        loop_select_rows(
                            ctx,
                            pass,
                            &s.hyper,
                            &ld.out_h,
                            &ld.syn1,
                            &ld.syn2,
                            1,
                            g * h,
                            sidecar.tau_p1,
                            sidecar.tau_p2,
                            1,
                        )?;
                        pass.level_barrier(&[&s.hyper, &ld.out_h])?;
                    }
                } else if pass_idx + 1 < extra {
                    copy_words(ctx, pass, &s.hyper, &ld.s_prev)?;
                    pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
                }
            }
            sidecar.restore_p1_decode(
                ctx,
                pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            for lid in ce..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    None,
                    pending_inject,
                    true,
                    true,
                )?;
            }
        } else {
            for lid in 0..num_layers {
                pending_inject = self.encode_decode_layer(
                    ctx,
                    pass,
                    state,
                    s,
                    lid,
                    park,
                    pending_inject,
                    true,
                    true,
                )?;
            }
        }

        self.encode_decode_head(ctx, pass, state, s, slot_out, draw, pending_inject)
    }

    /// True early-exit adaptive decode step for `Adaptive-Looped-Qwen4`
    /// (`adaptive && T == 3`): stops after Pass 1 (`syn1 <= tau_p1`, skipping
    /// both extra passes and Pass-1 cache snapshots) or Pass 2 (`syn2 <= tau_p2`,
    /// skipping Pass 3).
    #[allow(clippy::too_many_arguments)]
    pub fn run_adaptive_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut DecodeState,
        s: &Scratch,
        slot_in: usize,
        slot_out: usize,
        token: u32,
        draw: Draw<'_>,
    ) -> Result<Option<PendingPass<'a>>> {
        let Some(sidecar) =
            self.weights.loop_sidecar.as_deref().filter(|sc| sc.uses_adaptive_decode())
        else {
            return Ok(None);
        };
        ensure!(state.spec.is_none(), "decode step during a pending speculative step");
        ensure!(state.pos < state.capacity, "sequence full ({})", state.capacity);
        let ld = s.loop_decode.as_ref().ok_or_else(|| {
            anyhow::anyhow!("loop_decode scratch missing for adaptive decode")
        })?;

        self.prepare_step_inputs(state, s, token)?;
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let (cs, ce) = (sidecar.config.core_start, sidecar.config.core_end);
        let num_layers = self.weights.layers.len();
        let conv_slot = state.conv_slot;
        let ratio = cfg.indexer.compress_ratio;
        let work = ld.work_bufs();
        self.set_cache_position(Some(state.pos));

        // Pass A: embed + pre-core + core Pass 0 + syndrome 1.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p1");
            self.encode_decode_embed(ctx, &pass, s, slot_in, None)?;
            let mut pending = false;
            for lid in 0..cs {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    None,
                    pending,
                    lid + 1 < cs,
                    true,
                )?;
            }
            copy_words(ctx, &pass, &s.hyper, &ld.anchor_h)?;
            pass.level_barrier(&[&ld.anchor_h, &s.hyper])?;
            sidecar.snapshot_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
            for lid in cs..ce {
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    None,
                    pending,
                    lid + 1 < ce,
                    true,
                )?;
            }
            loop_hc_syndrome(ctx, &pass, &s.hyper, &ld.syn1, 1, h, g)?;
            pass.level_barrier(&[&ld.syn1, &s.hyper])?;
            pass.end()?.commit()?.wait_polled()?;
        }

        let syn1 = ld.syn1.to_f32()?[0];
        if syn1 <= sidecar.tau_p1 {
            sidecar.stats.record(1);
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-coda-p1");
            let mut pending = false;
            for lid in ce..num_layers {
                pending = self.encode_decode_layer(
                    ctx, &pass, state, s, lid, None, pending, true, true,
                )?;
            }
            self.encode_decode_head(ctx, &pass, state, s, slot_out, draw, pending)?;
            let committed = pass.end()?.commit()?;
            state.advance(1);
            return Ok(Some(committed));
        }

        // Pass B: snapshot commit_p1 + restore pre-core + Entry(0) + core Pass 1 + syndrome 2.
        {
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-p2");
            copy_words(ctx, &pass, &s.hyper, &ld.s_prev)?;
            pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
            sidecar.snapshot_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
            sidecar.apply_entry(
                ctx,
                &pass,
                0,
                &ld.anchor_h,
                &ld.s_prev,
                &s.hyper,
                &work,
                1,
                false,
            )?;
            let mut pending = false;
            for lid in cs..ce {
                if sidecar.has_mixer(lid) {
                    sidecar.apply_mixer(
                        ctx, &pass, 0, lid, &s.hyper, &ld.s_prev, &work, 1, false,
                    )?;
                }
                let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
                pending = self.encode_decode_layer(
                    ctx,
                    &pass,
                    state,
                    s,
                    lid,
                    None,
                    pending,
                    allow_defer,
                    false,
                )?;
            }
            loop_hc_syndrome(ctx, &pass, &s.hyper, &ld.syn2, 1, h, g)?;
            pass.level_barrier(&[&ld.syn2, &s.hyper])?;
            pass.end()?.commit()?.wait_polled()?;
        }

        let syn2 = ld.syn2.to_f32()?[0];
        if syn2 <= sidecar.tau_p2 {
            sidecar.stats.record(2);
            let pass = ctx.begin_concurrent()?;
            pass.set_label("decode-loop-coda-p2");
            sidecar.restore_p1_decode(
                ctx,
                &pass,
                &state.layers,
                conv_slot,
                state.pos,
                ratio,
                ld,
            )?;
            let mut pending = false;
            for lid in ce..num_layers {
                pending = self.encode_decode_layer(
                    ctx, &pass, state, s, lid, None, pending, true, true,
                )?;
            }
            self.encode_decode_head(ctx, &pass, state, s, slot_out, draw, pending)?;
            let committed = pass.end()?.commit()?;
            state.advance(1);
            return Ok(Some(committed));
        }

        // Pass C + Coda: restore pre-core + Entry(1) + core Pass 2 + restore commit_p1 + coda.
        sidecar.stats.record(3);
        let pass = ctx.begin_concurrent()?;
        pass.set_label("decode-loop-p3-coda");
        copy_words(ctx, &pass, &s.hyper, &ld.s_prev)?;
        pass.level_barrier(&[&ld.s_prev, &s.hyper])?;
        sidecar.restore_pre_decode(ctx, &pass, &state.layers, conv_slot, ld)?;
        sidecar.apply_entry(
            ctx,
            &pass,
            1,
            &ld.anchor_h,
            &ld.s_prev,
            &s.hyper,
            &work,
            1,
            false,
        )?;
        let mut pending = false;
        for lid in cs..ce {
            if sidecar.has_mixer(lid) {
                sidecar.apply_mixer(
                    ctx, &pass, 1, lid, &s.hyper, &ld.s_prev, &work, 1, false,
                )?;
            }
            let allow_defer = lid + 1 < ce && !sidecar.has_mixer(lid + 1);
            pending = self.encode_decode_layer(
                ctx,
                &pass,
                state,
                s,
                lid,
                None,
                pending,
                allow_defer,
                false,
            )?;
        }
        sidecar.barrier_core_state(&pass, &state.layers, conv_slot, true)?;
        sidecar.restore_p1_decode(
            ctx,
            &pass,
            &state.layers,
            conv_slot,
            state.pos,
            ratio,
            ld,
        )?;
        for lid in ce..num_layers {
            pending = self.encode_decode_layer(
                ctx, &pass, state, s, lid, None, pending, true, true,
            )?;
        }
        self.encode_decode_head(ctx, &pass, state, s, slot_out, draw, pending)?;
        let committed = pass.end()?.commit()?;
        state.advance(1);
        Ok(Some(committed))
    }

    /// Single-row hyper-connection read: `s.hyper` → `s.hc.mixed` (+ `inj`).
    /// Two fused dispatches (norm + down/inject GEMV; SiLU + up GEMV + mix)
    /// standing in for the six-kernel batched read; the down half keeps the
    /// normalized stream in f32 where the batched path rounds it to bf16, so
    /// the two differ at bf16 rounding level. Leaves `mixed`/`inj` ordered
    /// for the caller.
    pub(in crate::qwen4exp) fn hc_read_fast_supported(
        &self,
        ctx: &MetalContext,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
        prev_branch: Option<&Tensor>,
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            let cfg = &self.config;
            let (h, g) = (cfg.hidden_size, cfg.hc_count);
            if let Some((down, up, inject)) = hc.gguf_parts()
                && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
            {
                return crate::kernels::qwen_gguf::hc_read_fast_supports(
                    ctx, down, up, inject, h, g,
                ) && hyper.binding().1.is_multiple_of(16)
                    && hc.norm.binding().1.is_multiple_of(16)
                    && out.hn.binding().1.is_multiple_of(16)
                    && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16));
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (ctx, hc, hyper, out, prev_branch);
            false
        }
    }

    pub(in crate::qwen4exp) fn hc_read_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        s: &Scratch,
    ) -> Result<()> {
        self.hc_read_decode_after(ctx, pass, hc, s, false)
    }

    pub(in crate::qwen4exp) fn hc_read_decode_after(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        s: &Scratch,
        inject_branch: bool,
    ) -> Result<()> {
        if crate::ablate::on(crate::ablate::Group::Hc) {
            return Ok(());
        }
        let prev = if inject_branch { Some(&s.branch_out) } else { None };
        #[cfg(target_os = "linux")]
        if self.hc_read_fast_supported(ctx, hc, &s.hyper, &s.hc, prev) {
            let cfg = &self.config;
            let (down, up, inject) = hc.gguf_parts().unwrap();
            crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                ctx,
                pass,
                &s.hyper,
                prev,
                &hc.norm,
                down,
                inject,
                up,
                &s.hc.hn,
                &s.hc.act,
                &s.hc.inj,
                &s.hc.mixed,
                cfg.hidden_size,
                cfg.hc_count,
                cfg.rms_norm_eps,
                NORM_WEIGHT_BIAS,
                1,
            )?;
            return pass.level_barrier(&[&s.hc.mixed]);
        }
        if let Some(branch) = prev {
            hc_inject_bf16(
                ctx,
                pass,
                &s.hyper,
                branch,
                &s.hc.inj,
                self.config.hidden_size,
                self.config.hc_count,
            )?;
            pass.level_barrier(&[&s.hyper])?;
        }
        self.hc_read_one(ctx, pass, hc, &s.hyper, &s.hc)
    }

    /// [`Self::hc_read_decode`] of the one-row `hyper` into `out` (the
    /// prediction log runs a later layer's read into its own scratch).
    pub(in crate::qwen4exp) fn hc_read_one(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcWeights,
        hyper: &Tensor,
        out: &HcScratch,
    ) -> Result<()> {
        let cfg = &self.config;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let Some((down, up, inject)) = hc.affine() else {
            // GGUF F16/BF16/Q8_0 down + F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K up mixers:
            // fused read (LILY_QWEN_HC_UNFUSED=1: the unfused one, by the GEMVs).
            if let Some((down, up, inject)) = hc.gguf_parts()
                && std::env::var_os("LILY_QWEN_HC_UNFUSED").is_none()
                && {
                    use crate::gguf::GgmlType;
                    let down_align = if down.ty == GgmlType::Q8_0 { 32 } else { 8 };
                    let up_align = match up.ty {
                        GgmlType::F16 | GgmlType::Bf16 => 8,
                        GgmlType::Q8_0 => 32,
                        _ => 256,
                    };
                    g <= 4
                        && h.is_multiple_of(down_align)
                        && down.rows.is_multiple_of(up_align)
                }
            {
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
                    1,
                )?;
                return pass.level_barrier(&[&out.mixed]);
            }
            return self.hc_read_rows(ctx, pass, hc, hyper, out, 1, hyper);
        };
        hc_read_down_q8(
            ctx,
            pass,
            hyper,
            &hc.norm,
            down,
            inject,
            &out.down,
            &out.inj,
            &out.inv_rms,
            h,
            g,
            cfg.rms_norm_eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.down, &out.inj, &out.inv_rms])?;
        hc_read_up_mix_q8(
            ctx,
            pass,
            up,
            &out.down,
            hyper,
            &hc.norm,
            &out.inv_rms,
            &out.mixed,
            h,
            g,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&out.mixed])
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn ple_decode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleWeights,
        p: &PleScratch,
        pst: &PleState,
        conv_slot: usize,
        s: &Scratch,
    ) -> Result<()> {
        let cfg = &self.config;
        let ple = cfg.ple.as_ref().expect("PLE weights without PLE config");
        let (h, g, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        self.gather_ngram(ctx, pass, w, p, 1)?;
        rmsnorm_grouped_bf16(
            ctx,
            pass,
            &s.hyper,
            &w.norm_query,
            &p.query_n,
            h,
            g,
            eps,
            NORM_WEIGHT_BIAS,
        )?;
        pass.level_barrier(&[&p.emb, &p.query_n])?;
        linear_gemv_sets(
            ctx,
            pass,
            &p.emb,
            &[(&w.key_proj, &p.key), (&w.value_proj, &p.value)],
        )?;
        pass.level_barrier(&[&p.key, &p.value])?;
        if ple::ple_decode_fused_step(
            ctx,
            pass,
            &p.key,
            &w.norm_key,
            &p.query_n,
            &p.value,
            &w.norm_conv,
            &pst.conv_windows[conv_slot],
            &w.conv_w,
            &s.hyper,
            h,
            g,
            ple.ngram_size,
            eps,
            NORM_WEIGHT_BIAS,
        )? {
            return pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]]);
        }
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
        ple::ple_conv1d_step(
            ctx,
            pass,
            &pst.conv_windows[conv_slot],
            &p.gated_n,
            &w.conv_w,
            &p.gated,
            &s.hyper,
            ple.ngram_size,
        )?;
        pass.level_barrier(&[&s.hyper, &pst.conv_windows[conv_slot]])
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn gdn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &GdnWeights,
        s: &Scratch,
        gdn_state: &Tensor,
        conv_window: &Tensor,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        if !crate::ablate::on(crate::ablate::Group::GdnProj) {
            linear_gemv(ctx, pass, &w.in_proj, &s.hc.mixed, &s.gdn_in)?;
            pass.level_barrier(&[&s.gdn_in])?;
        }
        if crate::ablate::on(crate::ablate::Group::GdnStep) {
            return Ok(false);
        }
        #[cfg(target_os = "linux")]
        let did_fused_step = crate::kernels::gdn::gdn_step_conv_gated_fused(
            ctx,
            pass,
            &s.qkv,
            conv_window,
            &w.conv_w,
            &s.a,
            &s.b,
            &w.a_log,
            &w.dt_bias,
            gdn_state,
            &s.z,
            &w.norm_w,
            &s.gdn_gated,
            self.gdn_scale,
            self.config.linear_num_key_heads,
            self.config.rms_norm_eps,
            self.gdn_gate,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_step = false;
        if did_fused_step {
            pass.level_barrier(&[&s.gdn_gated, gdn_state, conv_window])?;
        } else {
            conv1d_step(ctx, pass, conv_window, &s.qkv, &w.conv_w, &s.qkv_conv)?;
            pass.level_barrier(&[&s.qkv_conv, conv_window])?;
            gdn_step_gated_fused(
                ctx,
                pass,
                &s.qkv_conv,
                &s.a,
                &s.b,
                &w.a_log,
                &w.dt_bias,
                gdn_state,
                &s.z,
                &w.norm_w,
                &s.gdn_gated,
                self.gdn_scale,
                self.config.linear_num_key_heads,
                self.config.rms_norm_eps,
                self.gdn_gate,
            )?;
            pass.level_barrier(&[&s.gdn_gated, gdn_state])?;
        }
        if crate::ablate::on(crate::ablate::Group::GdnProj) {
            return Ok(false);
        }
        Self::project_branch_out(
            ctx,
            pass,
            &s.gdn_gated,
            &w.out_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4exp) fn attn_decode_branch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnWeights,
        s: &Scratch,
        k_cache: &KvCache,
        v_cache: &KvCache,
        idx_keys: &Tensor,
        blk_keys: &Tensor,
        pos: usize,
        rope_delta: i64,
        hc_inject: Option<crate::kernels::qwen_gguf::HcInjectTarget<'_>>,
    ) -> Result<bool> {
        let cfg = &self.config;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_parameters.rope_theta;
        let idx = &cfg.indexer;
        let len = pos + 1;
        // The token sits at cache slot `pos` and rotates at `pos + delta`
        // (equal for text; VISION.md `rope_deltas` after an image).
        ensure!(
            pos as i64 + rope_delta >= 0,
            "rotary position {} + {rope_delta} is negative",
            pos
        );

        if crate::ablate::on(crate::ablate::Group::Attn) {
            return Ok(false);
        }
        linear_gemv_sets(
            ctx,
            pass,
            &s.hc.mixed,
            &[(&w.qkv_proj, &s.attn_qkv), (&w.indexer.qk_proj, &s.idx_qk)],
        )?;
        pass.level_barrier(&[&s.attn_qkv, &s.idx_qk])?;
        #[cfg(target_os = "linux")]
        let did_fused_prep = crate::kernels::attention::attn_qkv_qsa_prep_q8(
            ctx,
            pass,
            &s.qg,
            &w.q_norm,
            &s.q,
            &s.gate,
            &s.k_new,
            &w.k_norm,
            k_cache,
            &s.v_new,
            v_cache,
            &s.idx_qk,
            &w.indexer.q_norm,
            &s.idx_q,
            idx_keys,
            cfg.num_attention_heads,
            idx.n_heads,
            rot,
            pos,
            1,
            theta,
            eps,
            rope_delta,
        )?;
        #[cfg(not(target_os = "linux"))]
        let did_fused_prep = false;
        if !did_fused_prep {
            q_norm_rope_split_decode(
                ctx, pass, &s.qg, &w.q_norm, &s.q, &s.gate, rot, pos, theta, eps,
                rope_delta,
            )?;
            k_norm_rope_scatter_decode(
                ctx, pass, &s.k_new, &w.k_norm, k_cache, rot, pos, theta, eps,
                rope_delta,
            )?;
            scatter_kv(ctx, pass, v_cache, &s.v_new, pos)?;
            qsa::qsa_prep_q(
                ctx,
                pass,
                &s.idx_qk,
                &w.indexer.q_norm,
                &s.idx_q,
                idx.n_heads,
                rot,
                pos,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            qsa::qsa_scatter_keys(ctx, pass, &s.idx_qk, idx_keys, idx.n_heads, pos)?;
        }
        pass.level_barrier(&[
            &s.q,
            &s.gate,
            &k_cache.values,
            &v_cache.values,
            &s.idx_q,
            idx_keys,
        ])?;
        if len.is_multiple_of(idx.compress_ratio) {
            // This token completes a block: its key becomes selectable from
            // the next position on (and this one, beyond the dense limit).
            let block = len / idx.compress_ratio - 1;
            qsa::qsa_block_keys(
                ctx,
                pass,
                idx_keys,
                &w.indexer.k_norm,
                blk_keys,
                idx.compress_ratio,
                block,
                1,
                rot,
                theta,
                eps,
                Rope::Delta(rope_delta),
            )?;
            pass.level_barrier(&[blk_keys])?;
        }

        if len <= idx.dense_limit() {
            crate::kernels::attention::sdpa_decode_split64_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                len,
                self.attn_scale,
                (&s.sdpa_partials, &s.sdpa_stats),
            )?;
        } else {
            let nb = qsa::visible_blocks(pos, idx.compress_ratio);
            qsa::qsa_scores(
                ctx,
                pass,
                &s.idx_q,
                blk_keys,
                &s.qsa.scores,
                idx.n_heads,
                nb,
                pos,
                idx.compress_ratio,
            )?;
            pass.level_barrier(&[&s.qsa.scores])?;
            qsa::qsa_select_blocks(
                ctx,
                pass,
                &s.qsa.scores,
                &s.qsa.sel,
                &s.qsa.n_sel,
                1,
                nb,
                pos,
                idx.compress_ratio,
                idx.block_topk(),
            )?;
            pass.level_barrier(&[&s.qsa.sel, &s.qsa.n_sel])?;
            qsa::qsa_attention_bf16_gated(
                ctx,
                pass,
                &s.q,
                k_cache,
                v_cache,
                &s.qsa.sel,
                &s.qsa.n_sel,
                &s.gate,
                &s.attn_gated,
                &s.attn_o,
                &s.qsa.split_scratch(),
                1,
                idx.block_topk(),
                idx.compress_ratio,
                pos,
                self.attn_scale,
            )?;
        }
        pass.level_barrier(&[&s.attn_gated])?;
        Self::project_branch_out(
            ctx,
            pass,
            &s.attn_gated,
            &w.o_proj,
            &s.branch_out,
            None,
            1,
            hc_inject,
        )
    }
}
