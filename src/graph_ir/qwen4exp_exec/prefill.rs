//! ANE/pipelined prefill, vision/M-RoPE prefill, and chunked prefill entry
//! points for [`Qwen4ExpGraphExec`].

use anyhow::Context as _;

use super::forward::LayerSpan;
use super::state::LayerGroupScratch;
#[cfg(target_os = "linux")]
use super::state::PrefillPipelineScratch;
use super::state::PrefillScratch;
use super::*;

impl Qwen4ExpGraphExec {
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ane(
        &self,
        ctx: &MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps: &PrefillScratch,
        logits: Logits,
        draw: Option<Draw<'_>>,
        vision: Option<&PrefillVision<'_>>,
        dflash2_tail: usize,
        ane: &Qwen4AnePrefill,
    ) -> Result<()> {
        ensure!(state.deferred_gdn.is_none(), "deferred GDN state is still pending");
        ensure!(
            state.tree.as_ref().is_none_or(|t| !t.has_deferred()),
            "deferred tree GDN state is still pending"
        );
        let m = ps.m;
        ensure!(state.pos + m <= state.capacity, "sequence full ({})", state.capacity);
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let pos = state.pos;
        let conv_slot = state.conv_slot;
        let rope = match vision {
            Some(v) => v.rope(),
            None => Rope::Delta(state.rope_delta),
        };

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_batched(ctx, m)?;
        pass.set_label("qwen4exp graph prefill ane");

        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps.ids, &ps.x)?;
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

        let mut pending_inject = false;
        let num_layers = self.layers.len();
        let last_rows_unread =
            self.last_rows_unread(logits, draw.is_some(), dflash2_tail);
        for (li, (layer, lstate)) in self.layers.iter().zip(&state.layers).enumerate() {
            if let (Some(w), Some(p), Some(pst)) = (&layer.ple, &ps.ple, &state.ple) {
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
                    ctx,
                    &pass,
                    w,
                    p,
                    &pst.conv_windows[conv_slot],
                    &pst.conv_windows[1 - conv_slot],
                    &ps.hyper,
                    &s.dequant,
                    m,
                    None,
                )?;
            }

            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                prev,
                false,
            )?;
            if dflash2_tail > 0
                && let (Some(df), Some(dsc)) = (&self.dflash2, &s.dflash2)
                && let Some(tap) = df.config.tap_index_at_layer_entry(li)
            {
                let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                let skip = m - tail;
                pack_aux_bf16(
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
                (MixerW::Gdn(w), LayerState::Gdn { state: gdn_st, conv_windows }) => {
                    if ane.has_mixer_in(li) {
                        let qkv_w = cfg.gdn_conv_channels();
                        let z_w =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                    if ane.has_mixer_out(li) {
                        let gdn_inner =
                            cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                    MixerW::Attn(w),
                    LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
                ) => {
                    if ane.has_mixer_in(li) {
                        let qg_w = 2 * cfg.num_attention_heads * cfg.head_dim;
                        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
                        pass = ane.run_mixer_in(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                        let grouped = gguf_project_sets(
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
                    if last_rows_unread && li + 1 == num_layers {
                        self.attn_batched_fill_caches(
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
                        pending_inject = false;
                        break;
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
                    if ane.has_mixer_out(li) {
                        let attn_hq = cfg.num_attention_heads * cfg.head_dim;
                        pass = ane.run_mixer_out(
                            ctx,
                            pass,
                            &mut ring,
                            |c| begin_batched(c, m),
                            li,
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
                _ => bail!("layer/state kind mismatch at layer {li}"),
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                m,
                &s.dequant,
                Some(&ps.branch_out),
                false,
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
            if ane.has_shared_ffn(li) && layer.ffn.home().expert_gate.gguf().is_some() {
                let (next_pass, shared_state) = ane.kick_shared_ffn(
                    ctx,
                    pass,
                    &mut ring,
                    |c| begin_batched(c, m),
                    li,
                    &ps.hc.mixed,
                    m,
                )?;
                let shared_state_cell = std::cell::RefCell::new(shared_state);
                let ring_cell = std::cell::RefCell::new(&mut ring);
                pass = crate::moe_ffn::prefill_moe_ane_shared(
                    ctx,
                    next_pass,
                    &moe_dims(cfg),
                    &layer.ffn.get(),
                    &moe_io,
                    &ps.moe,
                    |p, shared_out| {
                        ane.advance_shared_ffn(
                            ctx,
                            p,
                            *ring_cell.borrow_mut(),
                            |c| begin_batched(c, m),
                            li,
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
                            |c| begin_batched(c, m),
                            li,
                            &ps.hc.mixed,
                            shared_out,
                            m,
                            &mut shared_state_cell.borrow_mut(),
                        )
                    },
                )?;
            } else {
                prefill_moe(
                    ctx,
                    &pass,
                    &moe_dims(cfg),
                    &layer.ffn.get(),
                    &moe_io,
                    &ps.moe,
                )?;
            }
            pass.level_barrier(&[&ps.branch_out])?;

            let hc_mean_tap = (dflash2_tail > 0)
                .then(|| {
                    self.dflash2
                        .as_ref()
                        .and_then(|df| df.config.tap_index_at_layer_exit(li))
                })
                .flatten();
            let defer = li + 1 < num_layers
                && self.layers[li + 1].ple.is_none()
                && hc_mean_tap.is_none();
            if defer {
                pending_inject = true;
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
                    (hc_mean_tap, &self.dflash2, &s.dflash2)
                {
                    let tail = dflash2_tail.min(df.config.sliding_window).min(m);
                    let skip = m - tail;
                    pack_aux_hc_mean_bf16(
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
                pending_inject = false;
            }
        }

        if pending_inject {
            hc_inject_bf16(ctx, &pass, &ps.hyper, &ps.branch_out, &ps.hc.inj, h, g)?;
            pass.level_barrier(&[&ps.hyper])?;
        }
        if logits == Logits::Last || draw.is_some() {
            gather_row_bf16(ctx, &pass, &ps.hyper, &s.hyper, m - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode_after(ctx, &pass, &self.final_mixer, s, false)?;
            linear_gemv(ctx, &pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
            pass.level_barrier(&[&core.logits])?;
            if let Some(draw) = draw {
                let out = core.next_token.view(0, &[1])?;
                sample_f32(
                    ctx,
                    &pass,
                    &core.logits,
                    &core.sampler,
                    draw.params,
                    draw.step,
                    &out,
                )?;
                pass.level_barrier(&[&core.next_token])?;
            }
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            let images = vision.map_or(&[][..], |v| v.images);
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos, s, ps, rope, images)?;
        }
        if dflash2_tail > 0
            && let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &s.dflash2)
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
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_ane_pipelined<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        ps_a: &PrefillScratch,
        ps_b: &PrefillScratch,
        pipe: &PrefillPipelineScratch,
        logits_last: bool,
        ane: &Qwen4AnePrefill,
    ) -> Result<()> {
        ensure!(state.deferred_gdn.is_none(), "deferred GDN state is still pending");
        ensure!(
            state.tree.as_ref().is_none_or(|t| !t.has_deferred()),
            "deferred tree GDN state is still pending"
        );
        let (m_a, m_b) = (ps_a.m, ps_b.m);
        let m_max = m_a.max(m_b);
        let m_total = m_a + m_b;
        ensure!(
            state.pos + m_total <= state.capacity,
            "sequence full ({})",
            state.capacity
        );
        let cfg = &self.cfg;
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
        let total_moe_stages: usize = if use_g16_kernels(ctx) { 3 } else { 2 };

        let mut ring =
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING);
        let mut pass = begin_batched(ctx, m_max)?;
        pass.set_label("qwen4exp graph prefill ane_pipe");

        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps_a.ids, &ps_a.x)?;
            pass.level_barrier(&[&ps_a.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_a.x, &ps_a.hyper, h, g)?;
        pass.level_barrier(&[&ps_a.hyper, &ps_a.x])?;
        if self.embed_paged.is_none() {
            embed_rows(ctx, &pass, &self.embed_tokens, &ps_b.ids, &ps_b.x)?;
            pass.level_barrier(&[&ps_b.x])?;
        }
        hc_broadcast_bf16(ctx, &pass, &ps_b.x, &ps_b.hyper, h, g)?;
        pass.level_barrier(&[&ps_b.hyper])?;

        let run_gpu_mixer_in = |pass: &ComputePass<'a>,
                                layer: &LayerW,
                                ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                MixerW::Gdn(w) => {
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
                MixerW::Attn(w) => {
                    let grouped = gguf_project_sets(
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
                                 layer: &LayerW,
                                 ps: &PrefillScratch|
         -> Result<()> {
            match &layer.mixer {
                MixerW::Gdn(w) => project_mat(
                    ctx,
                    pass,
                    &ps.gdn_gated,
                    &w.out_proj,
                    &ps.branch_out,
                    &s.dequant,
                )?,
                MixerW::Attn(w) => project_mat(
                    ctx,
                    pass,
                    &ps.attn_gated,
                    &w.o_proj,
                    &ps.branch_out,
                    &s.dequant,
                )?,
            }
            pass.level_barrier(&[&ps.branch_out])
        };

        let prep_attn_read = |pass: &ComputePass<'a>,
                              lid: usize,
                              ps: &PrefillScratch,
                              mut pending_inject: bool,
                              is_b: bool|
         -> Result<()> {
            let layer = &self.layers[lid];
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
                self.ple_batched(
                    ctx, pass, w, p, ple_in, ple_out, &ps.hyper, &s.dequant, ps.m, None,
                )?;
            }
            let prev = if pending_inject { Some(&ps.branch_out) } else { None };
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                ps.m,
                &s.dequant,
                prev,
                false,
            )
        };

        let finish_mixer_in_mb = |pass: ComputePass<'a>,
                                  ring: &mut crate::ane_ffn::PendingRing<'a>,
                                  lid: usize,
                                  ps: &PrefillScratch,
                                  st: &mut AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.layers[lid].mixer {
                MixerW::Gdn(w) => ane.finish_mixer_in_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                        let x_sl = ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                        let qkv_sl =
                            ps.qkv.view(row_start * qkv_w, &[row_count, qkv_w])?;
                        let z_sl =
                            ps.z.view(row_start * gdn_inner, &[row_count, gdn_inner])?;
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
                MixerW::Attn(w) => ane.finish_mixer_in_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                        let x_sl = ps.hc.mixed.view(row_start * h, &[row_count, h])?;
                        let qg_sl = ps.qg.view(row_start * qg_w, &[row_count, qg_w])?;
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

        let advance_mixer_in_a = |pass: ComputePass<'a>,
                                  ring: &mut crate::ane_ffn::PendingRing<'a>,
                                  lid: usize,
                                  st: &mut AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.layers[lid].mixer {
                MixerW::Gdn(_) => ane.advance_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
                    lid,
                    &ps_a.hc.mixed,
                    m_a,
                    &[(&ps_a.qkv, 0, qkv_w), (&ps_a.z, qkv_w, gdn_inner)],
                    st,
                ),
                MixerW::Attn(_) => ane.advance_mixer_in(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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

        let finish_mixer_out_mb = |pass: ComputePass<'a>,
                                   ring: &mut crate::ane_ffn::PendingRing<'a>,
                                   lid: usize,
                                   ps: &PrefillScratch,
                                   st: &mut AneProjState|
         -> Result<ComputePass<'a>> {
            match &self.layers[lid].mixer {
                MixerW::Gdn(w) => ane.finish_mixer_out_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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
                MixerW::Attn(w) => ane.finish_mixer_out_with_gpu(
                    ctx,
                    pass,
                    ring,
                    |c| begin_batched(c, m_max),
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

        let mut pending_inject_a = false;
        let mut pending_inject_b = false;
        let mut prefetched_mixer_in_a: Option<(usize, AneProjState)> = None;
        let num_layers = self.layers.len();

        for li in 0..num_layers {
            let layer = &self.layers[li];
            let lstate = &state.layers[li];
            let next_lid = (li + 1 < num_layers).then_some(li + 1);
            let has_min = ane.has_mixer_in(li);
            let has_mout = ane.has_mixer_out(li);
            let has_shared =
                ane.has_shared_ffn(li) && layer.ffn.home().expert_gate.gguf().is_some();
            let prefetch_nlid = next_lid.filter(|&nlid| ane.has_mixer_in(nlid));

            if !has_min && !has_mout && !has_shared {
                ensure!(
                    prefetched_mixer_in_a.is_none(),
                    "unexpected prefetched mixer_in on GPU-only layer {li}"
                );
                prep_attn_read(&pass, li, ps_a, pending_inject_a, false)?;
                run_gpu_mixer_in(&pass, layer, ps_a)?;
                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }
                run_gpu_mixer_out(&pass, layer, ps_a)?;
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_a.hyper,
                    &ps_a.hc,
                    m_a,
                    &s.dequant,
                    Some(&ps_a.branch_out),
                    false,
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
                    &layer.ffn.get(),
                    &moe_io_a,
                    &ps_a.moe,
                )?;
                pass.level_barrier(&[&ps_a.branch_out])?;
                pending_inject_a = true;

                if let Some(nlid) = prefetch_nlid {
                    prep_attn_read(&pass, nlid, ps_a, pending_inject_a, false)?;
                    pending_inject_a = false;
                    let (next_pass, st) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        nlid,
                        &ps_a.hc.mixed,
                        m_a,
                    )?;
                    pass = next_pass;
                    prefetched_mixer_in_a = Some((nlid, st));
                }

                prep_attn_read(&pass, li, ps_b, pending_inject_b, true)?;
                run_gpu_mixer_in(&pass, layer, ps_b)?;
                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }
                run_gpu_mixer_out(&pass, layer, ps_b)?;
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_b.hyper,
                    &ps_b.hc,
                    m_b,
                    &s.dequant,
                    Some(&ps_b.branch_out),
                    false,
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
                    &layer.ffn.get(),
                    &moe_io_b,
                    &ps_b.moe,
                )?;
                pass.level_barrier(&[&ps_b.branch_out])?;
                pending_inject_b = true;
            } else {
                // Stage 1: mixer_in(A) -> kick mixer_in(B) -> GDN/Attn(A)
                let mut mixer_in_a_state = match prefetched_mixer_in_a.take() {
                    Some((plid, st)) => {
                        ensure!(
                            plid == li,
                            "prefetched mixer_in layer {plid} != current layer {li}"
                        );
                        Some(st)
                    }
                    None => {
                        prep_attn_read(&pass, li, ps_a, pending_inject_a, false)?;
                        if has_min {
                            let (next_pass, st) = ane.kick_mixer_in(
                                ctx,
                                pass,
                                &mut ring,
                                |c| begin_batched(c, m_max),
                                li,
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
                prep_attn_read(&pass, li, ps_b, pending_inject_b, true)?;

                if let Some(mut st_a) = mixer_in_a_state.take() {
                    pass = finish_mixer_in_mb(pass, &mut ring, li, ps_a, &mut st_a)?;
                } else {
                    run_gpu_mixer_in(&pass, layer, ps_a)?;
                }
                let mut mixer_in_b_state = if has_min {
                    let (next_pass, st_b) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        &ps_b.hc.mixed,
                        m_b,
                    )?;
                    pass = next_pass;
                    Some(st_b)
                } else {
                    None
                };

                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }

                // Stage 2: finish mixer_in(B) -> kick mixer_out(A) -> GDN/Attn(B)
                if let Some(mut st_b) = mixer_in_b_state.take() {
                    pass = finish_mixer_in_mb(pass, &mut ring, li, ps_b, &mut st_b)?;
                } else {
                    run_gpu_mixer_in(&pass, layer, ps_b)?;
                }
                let mixer_gated_a = match &layer.mixer {
                    MixerW::Gdn(_) => &ps_a.gdn_gated,
                    MixerW::Attn(_) => &ps_a.attn_gated,
                };
                let mixer_gated_b = match &layer.mixer {
                    MixerW::Gdn(_) => &ps_b.gdn_gated,
                    MixerW::Attn(_) => &ps_b.attn_gated,
                };
                let mut mixer_out_a_state = if has_mout {
                    let (next_pass, st_a) = ane.kick_mixer_out(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        mixer_gated_a,
                        m_a,
                    )?;
                    pass = next_pass;
                    Some(st_a)
                } else {
                    None
                };

                match (&layer.mixer, lstate) {
                    (
                        MixerW::Gdn(w),
                        LayerState::Gdn { state: gdn_st, conv_windows },
                    ) => {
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
                                            &mut ring,
                                            |c| begin_batched(c, m_max),
                                            li,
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
                        MixerW::Attn(w),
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
                    _ => bail!("layer/state kind mismatch at layer {li}"),
                }

                // Stage 3: finish mixer_out(A) -> kick mixer_out(B) -> MoE(A)
                if let Some(mut st_a) = mixer_out_a_state.take() {
                    pass = finish_mixer_out_mb(pass, &mut ring, li, ps_a, &mut st_a)?;
                } else {
                    run_gpu_mixer_out(&pass, layer, ps_a)?;
                }
                let mut mixer_out_b_state = if has_mout {
                    let (next_pass, st_b) = ane.kick_mixer_out(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        mixer_gated_b,
                        m_b,
                    )?;
                    pass = next_pass;
                    Some(st_b)
                } else {
                    None
                };

                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_a.hyper,
                    &ps_a.hc,
                    m_a,
                    &s.dequant,
                    Some(&ps_a.branch_out),
                    false,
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
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        &ps_a.hc.mixed,
                        m_a,
                    )?;
                    let shared_a_cell = std::cell::RefCell::new(shared_a_state);
                    let mout_b_cell = std::cell::RefCell::new(mixer_out_b_state);
                    let ring_cell = std::cell::RefCell::new(&mut ring);
                    let stage_cell = std::cell::Cell::new(0usize);
                    pass = crate::moe_ffn::prefill_moe_ane_shared(
                        ctx,
                        next_pass,
                        &moe_dims(cfg),
                        &layer.ffn.get(),
                        &moe_io_a,
                        &ps_a.moe,
                        |mut p, shared_out| {
                            let st_idx = stage_cell.get();
                            stage_cell.set(st_idx + 1);
                            let rem_stages =
                                total_moe_stages.saturating_sub(st_idx).max(1);
                            let mut ring_ref = ring_cell.borrow_mut();
                            if let Some(st_b) = mout_b_cell.borrow_mut().as_mut()
                                && st_b.should_advance_at_stage(rem_stages)
                            {
                                p = ane.advance_mixer_out(
                                    ctx,
                                    p,
                                    *ring_ref,
                                    |c| begin_batched(c, m_max),
                                    li,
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
                                    |c| begin_batched(c, m_max),
                                    li,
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
                                |c| begin_batched(c, m_max),
                                li,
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
                        &layer.ffn.get(),
                        &moe_io_a,
                        &ps_a.moe,
                    )?;
                }
                pass.level_barrier(&[&ps_a.branch_out])?;
                pending_inject_a = true;

                if let Some(mut st_b) = mixer_out_b_state.take() {
                    pass = finish_mixer_out_mb(pass, &mut ring, li, ps_b, &mut st_b)?;
                } else {
                    run_gpu_mixer_out(&pass, layer, ps_b)?;
                }

                // Stage 4: hc_read_mlp(B) -> shared_ffn(B) + prefetch next mixer_in(A) -> MoE(B)
                self.hc_read_rows_with_inject(
                    ctx,
                    &pass,
                    &layer.mlp_hc,
                    &ps_b.hyper,
                    &ps_b.hc,
                    m_b,
                    &s.dequant,
                    Some(&ps_b.branch_out),
                    false,
                )?;
                let mut shared_b_state = if has_shared {
                    let (next_pass, sh_b) = ane.kick_shared_ffn(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
                        li,
                        &ps_b.hc.mixed,
                        m_b,
                    )?;
                    pass = next_pass;
                    Some(sh_b)
                } else {
                    None
                };
                let mut next_mixer_in_a = if let Some(nlid) = prefetch_nlid {
                    prep_attn_read(&pass, nlid, ps_a, pending_inject_a, false)?;
                    pending_inject_a = false;
                    let (next_pass, st) = ane.kick_mixer_in(
                        ctx,
                        pass,
                        &mut ring,
                        |c| begin_batched(c, m_max),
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
                    let ring_cell = std::cell::RefCell::new(&mut ring);
                    let stage_cell = std::cell::Cell::new(0usize);
                    pass = crate::moe_ffn::prefill_moe_ane_shared(
                        ctx,
                        pass,
                        &moe_dims(cfg),
                        &layer.ffn.get(),
                        &moe_io_b,
                        &ps_b.moe,
                        |mut p, shared_out| {
                            let st_idx = stage_cell.get();
                            stage_cell.set(st_idx + 1);
                            let rem_stages =
                                total_moe_stages.saturating_sub(st_idx).max(1);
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
                                    |c| begin_batched(c, m_max),
                                    li,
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
                                |c| begin_batched(c, m_max),
                                li,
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
                        &layer.ffn.get(),
                        &moe_io_b,
                        &ps_b.moe,
                    )?;
                }
                pass.level_barrier(&[&ps_b.branch_out])?;
                pending_inject_b = true;
                prefetched_mixer_in_a = next_mixer_in_a;
            }
        }

        ensure!(
            prefetched_mixer_in_a.is_none(),
            "unexpected prefetched mixer_in at end of pipelined ANE prefill"
        );
        if pending_inject_a {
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
        }
        if pending_inject_b {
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
        }
        if logits_last {
            gather_row_bf16(ctx, &pass, &ps_b.hyper, &s.hyper, m_b - 1)?;
            pass.level_barrier(&[&s.hyper])?;
            self.hc_read_decode_after(ctx, &pass, &self.final_mixer, s, false)?;
            linear_gemv(ctx, &pass, &self.lm_head, &s.hc.mixed, &core.logits)?;
            pass.level_barrier(&[&core.logits])?;
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_a, s, ps_a, rope, &[])?;
            self.mtp_catch_up(ctx, &pass, mtp, mst, pos_b, s, ps_b, rope, &[])?;
        }
        ring.drain()?;
        s.sync.signal_done(&pass)?;
        pass.commit_wait()?;
        Ok(())
    }

    /// Reports whether the checkpoint carries a vision tower and whether it is
    /// resident on the GPU.
    pub(crate) fn vision_tower(&self) -> Option<VisionTower> {
        self.vision.vision_tower().or(Some(match &self.cfg.vision {
            None => VisionTower::Absent,
            Some(_) => VisionTower::Off,
        }))
    }

    /// Runs the vision tower over raw preprocessed patch rows (`[grid_h * grid_w,
    /// patch_dim]` f32) and returns an owned bf16 `[grid_h * grid_w / 4,
    /// hidden_size]` tensor without copying the pixel buffer.
    pub(crate) fn encode_image_raw(
        &self,
        ctx: &MetalContext,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        pixels: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        self.vision.encode_image(ctx, &mut scratch.core.vision, pixels, grid_h, grid_w)
    }

    /// Feeds prompt `tokens` for a request that may carry images: every row
    /// takes its 3-axis rotary position from `vision.positions`, placeholder
    /// embeddings are replaced by merged vision rows in both the trunk and the
    /// draft head catch-up, and `state.rope_delta` is updated to the prompt's
    /// delta. With `draw`, the final token is sampled into `next_token[0]`.
    pub(crate) fn prefill_with_vision(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(
            ctx,
            state,
            scratch,
            tokens,
            Logits::None,
            draw,
            vision,
            None,
        )
        .map(drop)
    }

    /// Interruptible variant of [`Self::prefill_with_vision`] without a draw:
    /// checks `stop` before every chunk (including the first) and returns the
    /// number of tokens fed.
    pub(crate) fn prefill_until_vision(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        vision: Option<&VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        self.prefill_chunks(
            ctx,
            state,
            scratch,
            tokens,
            Logits::None,
            None,
            vision,
            Some(stop),
        )
        .map(|(fed, _)| fed)
    }

    /// Feeds prompt `tokens` in chunks of up to `prefill_chunk`. When `logits`
    /// is true, returns the final row's vocab-sized F32 logits.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let want = if logits { Logits::Last } else { Logits::None };
        self.prefill_logits(ctx, state, scratch, tokens, want)
    }

    /// Feeds prompt `tokens` in chunks, returning `None`, the final row's
    /// logits, or all rows' logits according to `want`.
    pub(crate) fn prefill_logits(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        want: Logits,
    ) -> Result<Option<Vec<f32>>> {
        self.prefill_chunks(ctx, state, scratch, tokens, want, None, None, None)
            .map(|(_, out)| out)
    }

    /// Prefills `tokens`, several chunks, one layer at a time: every chunk
    /// passes a layer before the first enters the next. With experts
    /// streamed from the SSD a layer's experts are then read once for the
    /// whole group, not again for each chunk that comes back to the layer
    /// after the cache has moved on. Each chunk's streams wait in
    /// [`LayerGroupScratch`]; everything else is the chunk's as before, in
    /// the same order per layer, so the result is the same.
    ///
    /// The layers up to the n-gram embedding run chunk by chunk, as the host
    /// stages its rows, and so does what follows the last layer. `after` is
    /// the number of prompt tokens the caller still feeds.
    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_major(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        cap: &PrefillScratch,
        group: &LayerGroupScratch,
        tokens: &[u32],
        after: usize,
        want: Logits,
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        struct Chunk<'t> {
            tokens: &'t [u32],
            pos: usize,
            conv_slot: usize,
            hyper: Tensor,
            aux: Option<Tensor>,
            tail: usize,
            last_rows_unread: bool,
        }
        let wide = self.cfg.hc_width();
        let window = self.dflash2.as_ref().map_or(0, |df| df.config.sliding_window);
        let (mut off, mut aux_rows) = (0usize, 0usize);
        let mut chunks = Vec::new();
        for (ci, part) in tokens.chunks(self.prefill_chunk).enumerate() {
            let left = tokens.len() - off - part.len() + after;
            let tail = window.saturating_sub(left).min(part.len());
            let aux = match &group.aux {
                Some(t) if tail > 0 => {
                    let w = t.shape()[1];
                    let rows = t.view(aux_rows * w, &[tail, w])?;
                    aux_rows += tail;
                    Some(rows)
                }
                _ => None,
            };
            chunks.push(Chunk {
                tokens: part,
                pos: state.pos + off,
                conv_slot: (state.conv_slot + ci) % 2,
                hyper: group.hyper.view(off * wide, &[part.len(), wide])?,
                aux,
                tail,
                last_rows_unread: {
                    let last = off + part.len() == tokens.len();
                    let logits = if last { want } else { Logits::None };
                    self.last_rows_unread(logits, last && draw.is_some(), tail)
                },
            });
            off += part.len();
        }
        let mode = |c: &Chunk<'_>| BatchMode::Prefill {
            logits: Logits::None,
            draw: None,
            vision: None,
            dflash2_tail: c.tail,
        };
        let layers = self.layers.len();
        let ple = self.layers.iter().rposition(|l| l.ple.is_some());
        let staged = ple.map_or(0, |l| l + 1);
        let mut ple_hist = state.ple.as_ref().map(|pst| pst.hist);

        for c in &chunks {
            let mut ps = cap.chunk(c.tokens)?;
            ps.hyper = c.hyper.clone();
            if let (Some(w), Some(p), Some(hist)) = (
                ple.and_then(|l| self.layers[l].ple.as_deref()),
                &ps.ple,
                &mut ple_hist,
            ) {
                self.stage_ngram(w, p, c.tokens, *hist)?;
                *hist = NgramHasher::advance(*hist, c.tokens);
            }
            let pass = begin_batched(ctx, ps.m)?;
            let span = LayerSpan {
                layers: 0..staged,
                pos: c.pos,
                conv_slot: c.conv_slot,
                prologue: true,
                epilogue: false,
                aux: c.aux.as_ref(),
                last_rows_unread: c.last_rows_unread,
            };
            self.encode_batch_span(
                ctx,
                &pass,
                state,
                s,
                core,
                &ps,
                mode(c),
                None,
                &span,
            )?;
            s.sync.signal_done(&pass)?;
            let pending = pass.end()?.commit()?;
            #[cfg(target_os = "linux")]
            {
                state.deferred_gdn = None;
            }
            pending.wait_polled()?;
        }

        let views = chunks
            .iter()
            .map(|c| {
                let mut ps = cap.rows(c.tokens.len())?;
                ps.hyper = c.hyper.clone();
                Ok(ps)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut running = None;
        for layer in staged..layers {
            let pass = begin_batched(ctx, self.prefill_chunk)?;
            for (c, ps) in chunks.iter().zip(&views) {
                let span = LayerSpan {
                    layers: layer..layer + 1,
                    pos: c.pos,
                    conv_slot: c.conv_slot,
                    prologue: false,
                    epilogue: false,
                    aux: c.aux.as_ref(),
                    last_rows_unread: c.last_rows_unread,
                };
                self.encode_batch_span(
                    ctx,
                    &pass,
                    state,
                    s,
                    core,
                    ps,
                    mode(c),
                    None,
                    &span,
                )?;
                // The next chunk reads this one's state and reuses its
                // scratch.
                pass.level_barrier(&[&ps.hyper])?;
            }
            s.sync.signal_done(&pass)?;
            // The next layer is encoded while this one runs.
            let previous = running.replace(pass.end()?.commit()?);
            if let Some(p) = previous {
                p.wait_polled()?;
            }
        }
        if let Some(p) = running {
            p.wait_polled()?;
        }

        for (ci, c) in chunks.iter().enumerate() {
            let last = ci + 1 == chunks.len();
            if !last && self.mtp.is_none() && c.tail == 0 {
                continue;
            }
            let mut ps = cap.chunk(c.tokens)?;
            ps.hyper = c.hyper.clone();
            let pass = begin_batched(ctx, ps.m)?;
            let span = LayerSpan {
                layers: layers..layers,
                pos: c.pos,
                conv_slot: c.conv_slot,
                prologue: false,
                epilogue: true,
                aux: c.aux.as_ref(),
                last_rows_unread: c.last_rows_unread,
            };
            let mode = BatchMode::Prefill {
                logits: if last { want } else { Logits::None },
                draw: if last { draw } else { None },
                vision: None,
                dflash2_tail: c.tail,
            };
            self.encode_batch_span(ctx, &pass, state, s, core, &ps, mode, None, &span)?;
            s.sync.signal_done(&pass)?;
            pass.end()?.commit()?.wait_polled()?;
        }
        state.pos += tokens.len();
        state.conv_slot = (state.conv_slot + chunks.len()) % 2;
        if let (Some(pst), Some(hist)) = (&mut state.ple, ple_hist) {
            pst.hist = hist;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        scratch: &mut Qwen4ExpGraphBatchScratch,
        tokens: &[u32],
        want: Logits,
        draw: Option<Draw<'_>>,
        vision: Option<&VisionInput<'_>>,
        stop: Option<&dyn Fn() -> bool>,
    ) -> Result<(usize, Option<Vec<f32>>)> {
        let core = &scratch.core;
        let scratch = &mut scratch.scratch;
        ensure!(!tokens.is_empty(), "empty Qwen4Exp graph prefill");
        ensure!(state.spec.is_none(), "prefill during a pending speculative step");
        check_tokens(tokens, self.cfg.vocab_size)?;
        state.draft_vocab.note(state.pos, tokens);
        let h = self.cfg.hidden_size;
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
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        scratch.ensure_prefill(ctx, self, tokens.len())?;
        let ratio = self.cfg.indexer.compress_ratio;
        if vision.is_some() {
            let max_chunk = tokens.len().min(self.prefill_chunk);
            scratch.ensure_vision_positions(
                ctx,
                max_chunk + ratio,
                self.prefill_chunk + ratio,
            )?;
        }
        let vocab = self.cfg.vocab_size;
        let all_buf = (want == Logits::All)
            .then(|| {
                let rows = tokens.len().min(LOGITS_ALL_CHUNK);
                let shape = [rows, vocab];
                let bytes = shape.iter().product::<usize>() * DType::F32.size();
                self.make_room(ctx, bytes as u64)?;
                Tensor::zeros(ctx, &shape, DType::F32)
            })
            .transpose()?;
        // Last: what is allocated above is not there to lend.
        state.lend_idle(ctx)?;

        let s = &*scratch;
        let cap = s.prefill.as_ref().context("prefill scratch missing after growth")?;
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        let mut all_logits =
            (want == Logits::All).then(|| Vec::with_capacity(tokens.len() * vocab));
        let mut fed = 0usize;

        let looped = self.loop_sidecar.as_deref().is_some_and(|sc| sc.num_passes > 1);
        #[cfg(target_os = "linux")]
        if !looped
            && want != Logits::All
            && draw.is_none()
            && vision.is_none()
            && stop.is_none()
            && self.dflash2.is_none()
            && let Some(ane) = self.ane_prefill.as_ref().filter(|a| {
                a.pipeline_enabled
                    && a.dmabuf_sync
                    && a.has_any_healthy_mixer()
                    && tokens.len() >= a.pipeline_min_mb.saturating_mul(2)
            })
            && let Some(pipe) = s.prefill_pipe.as_ref()
        {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let rem = tokens.len() - offset;
                match plan_ane_pipeline_step(
                    rem,
                    self.prefill_chunk,
                    ane.pipeline_min_mb,
                ) {
                    PrefillStepPlan::Pipelined { m_a, m_b } => {
                        let step_len = m_a + m_b;
                        let chunk_a = &tokens[offset..offset + m_a];
                        let chunk_b = &tokens[offset + m_a..offset + step_len];
                        let is_last = offset + step_len == tokens.len();
                        let ps_a = cap.chunk(chunk_a)?;
                        let ps_b = pipe.microbatch_b_view(&self.cfg, cap, chunk_b)?;
                        if let (Some(w), Some(p_a), Some(p_b), Some(pst)) =
                            (ple_w, &ps_a.ple, &ps_b.ple, &state.ple)
                        {
                            self.stage_ngram(w, p_a, chunk_a, pst.hist)?;
                            let hist_mid = NgramHasher::advance(pst.hist, chunk_a);
                            self.stage_ngram(w, p_b, chunk_b, hist_mid)?;
                        }
                        self.run_prefill_ane_pipelined(
                            ctx,
                            state,
                            s,
                            core,
                            &ps_a,
                            &ps_b,
                            pipe,
                            want == Logits::Last && is_last,
                            ane,
                        )?;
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
                    PrefillStepPlan::Single(m) => {
                        let chunk = &tokens[offset..offset + m];
                        let is_last = offset + m == tokens.len();
                        let ps = cap.chunk(chunk)?;
                        if let (Some(w), Some(p), Some(pst)) =
                            (ple_w, &ps.ple, &state.ple)
                        {
                            self.stage_ngram(w, p, chunk, pst.hist)?;
                        }
                        let chunk_want = if is_last { want } else { Logits::None };
                        if m >= ane.min_rows {
                            self.run_prefill_ane(
                                ctx, state, s, core, &ps, chunk_want, None, None, 0,
                                ane,
                            )?;
                        } else {
                            let mode = BatchMode::Prefill {
                                logits: chunk_want,
                                draw: None,
                                vision: None,
                                dflash2_tail: 0,
                            };
                            self.encode_batch(ctx, state, s, core, &ps, mode)?
                                .commit()?
                                .wait_polled()?;
                            #[cfg(target_os = "linux")]
                            {
                                state.deferred_gdn = None;
                            }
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
            return Ok((
                fed,
                match want {
                    Logits::None => None,
                    Logits::Last => Some(core.logits.to_f32()?),
                    Logits::All => unreachable!(),
                },
            ));
        }

        #[cfg(target_os = "linux")]
        let use_ane_any = !looped
            && self
                .ane_prefill
                .as_ref()
                .is_some_and(|a| tokens.len().min(self.prefill_chunk) >= a.min_rows);
        #[cfg(not(target_os = "linux"))]
        let use_ane_any = false;
        let ahead = !use_ane_any
            && tokens.len() > self.prefill_chunk
            && ple_w.is_some_and(|w| w.table.is_paged())
            && cap.ple.as_ref().is_some_and(|p| p.stage_alt.is_some());
        let buffer = |k: usize| if ahead { k % 2 } else { 0 };
        let mut staged_ahead = false;
        let mut remaining = tokens.len();
        let mut tokens = tokens;
        if let Some(group) = &s.layer_group
            && !looped
            && !use_ane_any
            && vision.is_none()
            && want != Logits::All
        {
            while tokens.len() > self.prefill_chunk {
                if stop.is_some_and(|f| f()) {
                    return Ok((fed, all_logits));
                }
                let (now, later) = tokens.split_at(tokens.len().min(group.rows));
                remaining -= now.len();
                let last = remaining == 0;
                self.prefill_layer_major(
                    ctx,
                    state,
                    s,
                    core,
                    cap,
                    group,
                    now,
                    // A cancelled prefill may end here, and leaves the
                    // drafter a full window.
                    if stop.is_some() { 0 } else { remaining },
                    if last { want } else { Logits::None },
                    if last { draw } else { None },
                )?;
                fed += now.len();
                tokens = later;
            }
        }
        let chunks: Vec<&[u32]> = tokens.chunks(self.prefill_chunk).collect();

        for (ci, &chunk) in chunks.iter().enumerate() {
            if stop.is_some_and(|f| f()) {
                return Ok((fed, all_logits));
            }
            remaining -= chunk.len();
            let is_last = remaining == 0;
            let mut ps = cap.chunk(chunk)?;
            ps.ple = cap
                .ple
                .as_ref()
                .map(|p| p.rows_on(chunk.len(), buffer(ci)))
                .transpose()?;
            if !staged_ahead
                && let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple)
            {
                self.stage_ngram(w, p, chunk, pst.hist)?;
            }
            let chunk_vision = match vision {
                Some(v) => {
                    let pos = state.pos;
                    let lo = pos.saturating_sub(1) / ratio * ratio;
                    let hi = pos + chunk.len();
                    let pos_buf = s
                        .vision_positions
                        .as_ref()
                        .context("vision positions scratch missing after growth")?;
                    let positions = pos_buf.view(0, &[hi - lo, 3])?;
                    positions
                        .write_bytes(bytemuck::cast_slice(&v.positions.flat(lo..hi)))?;
                    Some(PrefillVision { positions, base: lo, images: v.images })
                }
                None => None,
            };
            let dflash2_tail = self.dflash2.as_ref().map_or(0, |df| {
                if stop.is_some() {
                    chunk.len().min(df.config.sliding_window)
                } else {
                    df.config.sliding_window.saturating_sub(remaining).min(chunk.len())
                }
            });
            let chunk_want = match want {
                Logits::All => Logits::All,
                Logits::Last if is_last => Logits::Last,
                _ => Logits::None,
            };
            let chunk_draw = if is_last { draw } else { None };
            #[cfg(target_os = "linux")]
            let ran_ane = if !looped
                && let Some(ane) =
                    self.ane_prefill.as_ref().filter(|a| chunk.len() >= a.min_rows)
            {
                self.run_prefill_ane(
                    ctx,
                    state,
                    s,
                    core,
                    &ps,
                    chunk_want,
                    chunk_draw,
                    chunk_vision.as_ref(),
                    dflash2_tail,
                    ane,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ran_ane = false;
            if !ran_ane {
                let mode = BatchMode::Prefill {
                    logits: chunk_want,
                    draw: chunk_draw,
                    vision: chunk_vision.as_ref(),
                    dflash2_tail,
                };
                let pending =
                    self.encode_batch(ctx, state, s, core, &ps, mode)?.commit()?;
                #[cfg(target_os = "linux")]
                {
                    state.deferred_gdn = None;
                }
                staged_ahead = false;
                if ahead
                    && let Some(&next) = chunks.get(ci + 1)
                    && let (Some(w), Some(ple_cap), Some(pst)) =
                        (ple_w, &cap.ple, &state.ple)
                {
                    let hist_next = NgramHasher::advance(pst.hist, chunk);
                    let next_view = ple_cap.rows_on(next.len(), buffer(ci + 1))?;
                    self.stage_ngram(w, &next_view, next, hist_next)?;
                    staged_ahead = true;
                }
                pending.wait_polled()?;
            }
            if let (Some(buf), Some(out)) = (all_buf.as_ref(), all_logits.as_mut()) {
                self.project_all_logits(ctx, s, &ps, buf, out)?;
            }
            state.pos += chunk.len();
            fed += chunk.len();
            if let Some(pst) = &mut state.ple {
                pst.hist = NgramHasher::advance(pst.hist, chunk);
            }
            state.conv_slot = 1 - state.conv_slot;
        }

        Ok((
            fed,
            match want {
                Logits::None => None,
                Logits::Last => Some(core.logits.to_f32()?),
                Logits::All => all_logits,
            },
        ))
    }
}
