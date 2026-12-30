//! Forward passes, prefill, decode, and batched row execution for
//! [`Inkling2GraphExec`].

use super::*;

/// [`linear_bx`] for an attention projection: prompt runs over IQ4_XS weights
/// take the cooperative-matrix GEMM where the GPU has 8x8x8 matrices only.
pub(super) fn project_bx(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    xb: Option<&Tensor>,
    y: &Tensor,
    rows: usize,
) -> Result<()> {
    if ik::gemm_iq4_xs_m8_supported(ctx, w, x, y, rows) {
        ik::gemm_iq4_xs_m8(ctx, pass, w, x, y, rows)?;
        return crate::lora::apply_lora_qweight_sets(ctx, pass, &[(w, y)], x, rows);
    }
    linear_bx(ctx, pass, w, x, xb, y, rows)
}

/// [`linear_multi_bx`] with the choice of [`project_bx`] for each weight.
pub(super) fn project_multi_bx(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    xb: Option<&Tensor>,
    sets: &[(&QWeight, &Tensor)],
    rows: usize,
) -> Result<()> {
    let m8 = |&(w, y): &(&QWeight, &Tensor)| {
        ik::gemm_iq4_xs_m8_supported(ctx, w, x, y, rows)
    };
    if !sets.iter().any(m8) {
        return linear_multi_bx(ctx, pass, x, xb, sets, rows);
    }
    let (taken, rest): (Vec<_>, Vec<_>) = sets.iter().copied().partition(m8);
    if !rest.is_empty() {
        linear_multi_bx(ctx, pass, x, xb, &rest, rows)?;
    }
    for &(w, y) in &taken {
        ik::gemm_iq4_xs_m8(ctx, pass, w, x, y, rows)?;
    }
    crate::lora::apply_lora_qweight_sets(ctx, pass, &taken, x, rows)
}

impl Inkling2GraphExec {
    #[allow(clippy::too_many_arguments)]
    fn forward_rows_prefill_with_aux(
        &self,
        ctx: &MetalContext,
        state: &Inkling2GraphState,
        core: &UnifiedScratch,
        sc: &Inkling2GraphScratch,
        rows: usize,
        compute_logits: bool,
        capture_dspark: bool,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        if let Some(cache) = &self.expert_cache {
            cache
                .link()
                .set_position((rows <= ATTN_SPLIT_MAX_ROWS).then_some(state.pos));
        }
        let cp = ctx.begin_concurrent()?;
        if self.expert_cache.is_some() {
            cp.gate_host_waits();
        }
        let layout = ExecLayout::sequence(state, rows);
        let logits_mode = if compute_logits { Logits::Last } else { Logits::None };
        #[cfg(target_os = "linux")]
        let use_owned = self.expert_cache.is_some()
            || self.ane.as_ref().is_some_and(|ane| rows >= ane.min_rows);
        #[cfg(not(target_os = "linux"))]
        let use_owned = self.expert_cache.is_some();
        if use_owned {
            #[cfg(target_os = "linux")]
            let mut ring = crate::ane_ffn::PendingRing::new(
                crate::ane_ffn::SEM_RING_SLOTS.saturating_sub(3).max(1),
            );
            #[cfg(target_os = "linux")]
            let mut fp = ForwardPass::Owned { pass: Some(cp), ring: &mut ring };
            #[cfg(not(target_os = "linux"))]
            let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
            #[cfg(not(target_os = "linux"))]
            let mut fp = ForwardPass::Owned { pass: Some(cp), pending: &mut pending };
            self.encode_forward_rows_pass(
                ctx,
                &mut fp,
                &layout,
                core,
                sc,
                &sc.ids,
                logits_mode,
                None,
                capture_dspark,
                false,
                None,
                dflash2_aux,
            )?;
            let pass = fp.into_owned();
            #[cfg(target_os = "linux")]
            ring.drain()?;
            #[cfg(not(target_os = "linux"))]
            for p in pending {
                p.wait()?;
            }
            return pass.commit_wait();
        }
        let mut fp = ForwardPass::Borrowed(&cp);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            sc,
            &sc.ids,
            logits_mode,
            None,
            capture_dspark,
            false,
            None,
            dflash2_aux,
        )?;
        cp.commit_wait()
    }

    /// Feeds prompt `tokens` in chunks of `prefill_rows`, dispatching dense
    /// attention projections onto ANE when active and capturing DSpark/DFlash2
    /// context when drafters are loaded. Returns the last row's unpadded
    /// softcapped logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2GraphState,
        batch_scratch: &mut Inkling2GraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let core = &batch_scratch.core;
        let scratch = &mut batch_scratch.scratch;
        ensure!(!tokens.is_empty(), "empty Inkling 2 graph prefill");
        check_tokens(tokens, self.cfg.vocab_unpadded)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let n_chunks = tokens.len().div_ceil(scratch.max_rows);
        for (i, chunk) in tokens.chunks(scratch.max_rows).enumerate() {
            scratch.stage_tokens(chunk)?;
            let want_logits = logits && i + 1 == n_chunks;
            let has_ds = self.dspark.is_some();
            let df_aux = scratch
                .dflash2
                .as_ref()
                .map(|dsc| (&dsc.aux_prefill, 0usize, chunk.len()));
            self.forward_rows_prefill_with_aux(
                ctx,
                state,
                core,
                scratch,
                chunk.len(),
                want_logits,
                has_ds,
                df_aux,
            )?;
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2)
            {
                let cp = ctx.begin_concurrent()?;
                df.materialize_ctx(
                    ctx,
                    &cp,
                    dst,
                    dsc,
                    &dsc.aux_prefill,
                    chunk.len(),
                    crate::kernels::Arg::Const(chunk.len()),
                    state.pos,
                    0,
                    &scratch.dflash2_dequant,
                )?;
                cp.commit_wait()?;
            }
            if let (Some(ds), Some(ds_state), Some(cap_buf)) =
                (&self.dspark, &mut state.dspark, &scratch.dspark_cap)
            {
                ds.inject_gpu(
                    ctx,
                    ds_state,
                    cap_buf,
                    scratch.max_rows,
                    chunk.len(),
                    state.pos,
                )?;
            }
            state.pos += chunk.len();
        }
        if logits { Ok(Some(core.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting unpadded vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2GraphState,
        batch_scratch: &mut Inkling2GraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        let core = &batch_scratch.core;
        let scratch = &mut batch_scratch.scratch;
        check_tokens(&[token], self.cfg.vocab_unpadded)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        scratch.stage_tokens(&[token])?;
        let layout = ExecLayout::sequence(state, 1);
        let cp = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        cp.set_short();
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let mut fp = ForwardPass::Borrowed(&cp);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            scratch,
            &scratch.ids,
            Logits::Last,
            None,
            false,
            false,
            None,
            df_aux,
        )?;
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &scratch.dflash2)
        {
            df.materialize_ctx(
                ctx,
                &cp,
                dst,
                dsc,
                &dsc.aux_verify,
                1,
                crate::kernels::Arg::Const(1),
                state.pos,
                0,
                &scratch.dflash2_dequant,
            )?;
        }
        cp.commit_wait()?;
        state.pos += 1;
        core.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from GPU
    /// buffer `token_buf` and writing unpadded vocab-sized F32 logits into
    /// `out_logits`, returning the open [`ComputePass`] so callers can append
    /// GPU sampling before committing.
    ///
    /// Callers with a file-backed `token_embd` must call
    /// [`Self::prepare_step_inputs`] after the previous pass finishes and
    /// before committing this pass.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Inkling2GraphState,
        batch_scratch: &Inkling2GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let core = &batch_scratch.core;
        let scratch = &batch_scratch.scratch;
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32
                && out_logits.numel() >= self.cfg.vocab_unpadded,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab_unpadded
        );
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        let pass = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        let layout = ExecLayout::sequence(state, 1);
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let mut fp = ForwardPass::Borrowed(&pass);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            scratch,
            token_buf,
            Logits::Last,
            Some(out_logits),
            false,
            false,
            None,
            df_aux,
        )?;
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &scratch.dflash2)
        {
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_verify,
                1,
                crate::kernels::Arg::Const(1),
                state.pos,
                0,
                &scratch.dflash2_dequant,
            )?;
        }
        Ok(pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Inkling2GraphState,
        batch_scratch: &Inkling2GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, batch_scratch, token_buf, out_logits)?
            .commit()
    }

    /// Encodes a continuous batch matching [`rows::DeviceGraph::encode_batch`]
    /// and returns the open [`ComputePass`] so [`rows`] can append sampling.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        layout: rows::Layout<'_, Inkling2GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        runs: Vec<(&Inkling2GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            sessions,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        ensure!(
            self.tok_embd_paged.is_none(),
            "batched decode over paged token_embd is unsupported"
        );
        for run in &exec_layout.runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched Inkling step exceeds session cache capacity"
            );
        }
        let pass = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        pass.set_label("decode rows");
        let mut fp = ForwardPass::Borrowed(&pass);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            exec_layout,
            &batch_scratch.core,
            sc,
            ids,
            Logits::All,
            None,
            false,
            false,
            None,
            None,
        )?;
        pass.memory_barrier()?;
        Ok(pass)
    }

    /// Encodes and commits a continuous batch of 1-token decode rows across
    /// `states` with host `tokens`, returning the in-flight [`PendingPass`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        states: &mut [&mut Inkling2GraphState],
        tokens: &[u32],
    ) -> Result<PendingPass<'c>> {
        let n = states.len();
        ensure!(n == tokens.len(), "batch states ({n}) != tokens ({})", tokens.len());
        ensure!(
            (1..=self.max_batch_rows()).contains(&n),
            "batch of {n} rows exceeds max_batch_rows {}",
            self.max_batch_rows()
        );
        check_tokens(tokens, self.cfg.vocab_unpadded)?;
        for st in states.iter_mut() {
            st.ensure_capacity(ctx, st.pos + 1)?;
        }
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(tokens)?;
        let runs: Vec<ExecRun<'_>> = states
            .iter()
            .enumerate()
            .map(|(i, st)| ExecRun { state: st, offset: i, len: 1 })
            .collect();
        let exec_layout = ExecLayout { runs, total_len: n, sessions: true };
        let pass =
            self.encode_exec_layout(ctx, batch_scratch, &exec_layout, &sc.ids)?;
        pass.commit()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_forward_rows_pass<'a, 'b>(
        &self,
        ctx: &'a MetalContext,
        fp: &mut ForwardPass<'a, 'b>,
        layout: &ExecLayout<'_>,
        core: &UnifiedScratch,
        sc: &Inkling2GraphScratch,
        ids: &Tensor,
        logits_mode: Logits,
        out_logits: Option<&Tensor>,
        capture_dspark: bool,
        verify_mode: bool,
        pos_gpu: Option<(&Tensor, usize)>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let rows = layout.total_len;
        let sessions = layout.sessions;
        const { assert!(scheduling::DEFAULT_MAX_BATCH <= 4) };
        ensure!(
            rows >= 1 && rows <= sc.max_rows,
            "forward_rows {rows} > {}",
            sc.max_rows
        );
        if !sessions {
            let st = layout.state_at(0);
            let pos0 = pos_gpu.map_or(st.pos, |(_, p)| p);
            ensure!(
                pos0 + rows <= st.capacity,
                "forward_rows pos {pos0} + {rows} > capacity {}",
                st.capacity
            );
        }
        let pos_param = pos_gpu.map(|(t, _)| {
            let (b, o) = t.binding();
            Param::Gpu(b, o)
        });
        let h = self.cfg.hidden;
        let row_elems = rows * h;

        // 1. Embedding + token_embd_norm.
        {
            let cp = fp.as_pass();
            let emb_src = if let Some(staged) = &sc.embed_staging {
                staged
            } else {
                ik::embed(ctx, cp, ids, &self.tok_embd, &sc.cur, rows)?;
                cp.memory_barrier()?;
                &sc.cur
            };
            ik::rms_norm(
                ctx,
                cp,
                emb_src,
                Some(&self.tok_norm),
                &sc.cur,
                rows,
                h,
                self.cfg.rms_eps,
            )?;
            cp.memory_barrier()?;
        }

        let target_layers: &[usize] =
            self.dspark.as_ref().map_or(&[], |d| d.cfg.target_layers.as_slice());

        let gated = self.expert_cache.is_some();
        // Keep deferred reads inside a single borrowed pass. An owned
        // encoder can split at visit boundaries. Scratch from another
        // load may lack disjoint views, so fall back for the whole pass.
        let defer_routes = rows == 1
            && !fp.is_owned()
            && self.decode_delays.len() == self.schedule.len()
            && route_views_match(
                &sc.decode_routes,
                self.schedule.len(),
                self.cfg.n_expert_used,
            );
        for (visit_idx, &(slot, ip, pass_idx)) in self.schedule.iter().enumerate() {
            let cp = fp.as_pass();
            let plan = &sc.visit_plans[visit_idx];

            match plan.loop_action {
                LoopAction::None => {}
                LoopAction::SavePrelude => {
                    ik::copy_f32(ctx, cp, &sc.cur, &sc.prelude_cur, row_elems)?;
                    cp.memory_barrier()?;
                }
                LoopAction::RestorePrelude => {
                    ik::copy_f32(ctx, cp, &sc.cur, &sc.bank_out, row_elems)?;
                    cp.memory_barrier()?;
                    ik::copy_f32(ctx, cp, &sc.prelude_cur, &sc.cur, row_elems)?;
                    cp.memory_barrier()?;
                }
            }

            if capture_dspark
                && let Some(cap_buf) = &sc.dspark_cap
                && let Some(ti) = target_layers.iter().position(|&l| l == visit_idx)
            {
                let dst = cap_buf.view(ti * sc.max_rows * h, &[rows, h])?;
                ik::copy_f32(ctx, cp, &sc.cur, &dst, row_elems)?;
            }
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) =
                    df.config.target_layer_ids.iter().position(|&l| l == visit_idx)
            {
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    cp,
                    &sc.cur,
                    dst_aux,
                    h,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
            }

            let layer = &self.layers[ip];
            let nh = self.cfg.n_head[ip];
            let nkv = self.cfg.n_head_kv[ip];
            let ext = self.cfg.rel_extent_of(ip);
            let has_msg = pass_idx > 0 && layer.loop_core.is_some();

            if let Some((off, n_states)) = plan.msg_ptrs {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("msg_ptrs present without loop_core")?;
                let ptrs = sc.ptrs_table.view(off, &[32])?;
                ik::attn_res_mix(
                    ctx,
                    cp,
                    &ptrs,
                    &lc.msg_query,
                    &sc.msg_out,
                    rows,
                    h,
                    n_states,
                    4,
                    1e-6,
                )?;
            }

            let bf16_attn_all =
                layer.wq.ty == GgmlType::Bf16
                    && layer.wk.ty == GgmlType::Bf16
                    && layer.wv.ty == GgmlType::Bf16
                    && layer.attn_rel.ty == GgmlType::Bf16
                    && layer.attn_sink_proj.ty == GgmlType::Bf16
                    && layer.attn_gate.ty == GgmlType::Bf16
                    && layer.wk.cols == layer.wq.cols
                    && layer.wv.cols == layer.wq.cols
                    && layer.attn_rel.cols == layer.wq.cols
                    && layer.attn_sink_proj.cols == layer.wq.cols
                    && layer.attn_gate.cols == layer.wq.cols
                    && layer.attn_k_conv_proj.as_ref().is_none_or(|w| {
                        w.ty == GgmlType::Bf16 && w.cols == layer.wq.cols
                    })
                    && layer.attn_v_conv_proj.as_ref().is_none_or(|w| {
                        w.ty == GgmlType::Bf16 && w.cols == layer.wq.cols
                    });
            let can_cmat_x3 = ctx.matrix_units()
                && rows <= 16
                && bf16_attn_all
                && layer.wq.cols.is_multiple_of(64);
            let can_bf16_x3 = !ctx.matrix_units()
                && rows <= 8
                && bf16_attn_all
                && layer.wq.cols.is_multiple_of(8);
            let can_mix_q1_bf16 = h.is_multiple_of(4)
                && h <= 4096
                && (h / 4).div_ceil(32) * 32 <= ctx.max_workgroup_invocations()
                && (h / 4).div_ceil(32) <= 20
                && plan.attn_ptrs.is_none_or(|(_, ns)| ns <= 8);
            let use_qkv_bf16 = can_cmat_x3
                && sc.attn_in_bf16.is_some()
                && rows <= ATTN_SPLIT_MAX_ROWS
                && h.is_multiple_of(4)
                && (!layer.is_swa || has_msg || can_mix_q1_bf16);
            let qkv_out_0 = if use_qkv_bf16 {
                &sc.attn_in_bf16.as_ref().unwrap()[0]
            } else {
                &sc.attn_in[0]
            };
            let qkv_out_1 = if use_qkv_bf16 {
                &sc.attn_in_bf16.as_ref().unwrap()[1]
            } else {
                &sc.attn_in[1]
            };
            let qkv_out_2 = if use_qkv_bf16 {
                &sc.attn_in_bf16.as_ref().unwrap()[2]
            } else {
                &sc.attn_in[2]
            };
            let mix_direct_global =
                !layer.is_swa && !has_msg && layer.attn_res_query.is_some();
            let mix_direct_msg = has_msg && layer.attn_res_query.is_some();
            let mut swa_norm_fused = false;
            if let (Some(q_res), Some((off, n_states))) =
                (&layer.attn_res_query, plan.attn_ptrs)
            {
                let n_q = if layer.is_swa { 1 } else { 3 };
                let ptrs = sc.ptrs_table.view(off, &[32])?;
                if layer.is_swa && !has_msg {
                    ik::attn_res_mix_fused(
                        ctx,
                        cp,
                        &ptrs,
                        q_res,
                        qkv_out_0,
                        Some(&sc.inp_sa),
                        layer.attn_norm.as_ref(),
                        rows,
                        h,
                        n_states,
                        1,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    swa_norm_fused = true;
                } else if mix_direct_global
                    && can_mix_q1_bf16
                    && let (Some(qn), Some(kn), Some(vn)) = (
                        layer.attn_q_inp_norm.as_ref(),
                        layer.attn_k_inp_norm.as_ref(),
                        layer.attn_v_inp_norm.as_ref(),
                    )
                {
                    ik::attn_res_mix_q3_norm(
                        ctx,
                        cp,
                        &ptrs,
                        q_res,
                        Some(&sc.inp_sa),
                        [qn, kn, vn],
                        [qkv_out_0, qkv_out_1, qkv_out_2],
                        rows,
                        h,
                        n_states,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    swa_norm_fused = true;
                } else {
                    ik::attn_res_mix_fused(
                        ctx,
                        cp,
                        &ptrs,
                        q_res,
                        &sc.mix_out,
                        Some(&sc.inp_sa),
                        None,
                        rows,
                        h,
                        n_states,
                        n_q,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    if !mix_direct_global && !mix_direct_msg {
                        cp.memory_barrier()?;
                        for j in 0..3 {
                            let src_j = if layer.is_swa { 0 } else { j };
                            let src_v =
                                sc.mix_out.view(src_j * row_elems, &[rows, h])?;
                            ik::copy_f32(ctx, cp, &src_v, &sc.attn_in[j], row_elems)?;
                        }
                    }
                }
            } else if layer.is_swa && !has_msg {
                let norm =
                    layer.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                ik::copy_f32(ctx, cp, &sc.cur, &sc.inp_sa, row_elems)?;
                ik::rms_norm(
                    ctx,
                    cp,
                    &sc.cur,
                    Some(norm),
                    qkv_out_0,
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                swa_norm_fused = true;
            } else {
                ik::copy_f32(ctx, cp, &sc.cur, &sc.inp_sa, row_elems)?;
                let n_copies = if layer.is_swa && !has_msg { 1 } else { 3 };
                for j in 0..n_copies {
                    ik::copy_f32(ctx, cp, &sc.cur, &sc.attn_in[j], row_elems)?;
                }
            }
            cp.memory_barrier()?;

            let mut attn_norm_fused = swa_norm_fused;
            if has_msg {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("has_msg set without loop_core")?;
                let ctrl_ty = lc.ctrl[0].down.ty;
                let all_fused = matches!(ctrl_ty, GgmlType::F32 | GgmlType::Bf16)
                    && (0..3).all(|j| {
                        lc.ctrl[j].down.ty == ctrl_ty
                            && lc.ctrl[j].gain.ty == ctrl_ty
                            && lc.ctrl[j].forget.ty == ctrl_ty
                    });
                let rank = self.cfg.loop_gate_rank;
                if rows > 4
                    && rows <= 8
                    && all_fused
                    && ctx.matrix_units()
                    && ik::ctrl_full3_norm_supported(ctx, h, rank).is_some()
                {
                    let c0 = if mix_direct_msg {
                        sc.mix_out.view(0, &[rows, h])?
                    } else {
                        sc.attn_in[0].view(0, &[rows, h])?
                    };
                    let c1 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[1].view(0, &[rows, h])?
                    };
                    let c2 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { 2 * row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[2].view(0, &[rows, h])?
                    };
                    let norms: [&Tensor; 3] = if layer.is_swa {
                        let norm = layer
                            .attn_norm
                            .as_ref()
                            .context("SWA layer missing attn_norm")?;
                        [norm, norm, norm]
                    } else {
                        [
                            layer
                                .attn_q_inp_norm
                                .as_ref()
                                .context("global layer missing attn_q_inp_norm")?,
                            layer
                                .attn_k_inp_norm
                                .as_ref()
                                .context("global layer missing attn_k_inp_norm")?,
                            layer
                                .attn_v_inp_norm
                                .as_ref()
                                .context("global layer missing attn_v_inp_norm")?,
                        ]
                    };
                    ik::ctrl_full3_norm(
                        ctx,
                        cp,
                        [&c0, &c1, &c2],
                        &sc.msg_out,
                        [&lc.ctrl[0].down, &lc.ctrl[1].down, &lc.ctrl[2].down],
                        [&lc.ctrl[0].gain, &lc.ctrl[1].gain, &lc.ctrl[2].gain],
                        [&lc.ctrl[0].forget, &lc.ctrl[1].forget, &lc.ctrl[2].forget],
                        Some(norms),
                        [qkv_out_0, qkv_out_1, qkv_out_2],
                        rows,
                        h,
                        rank,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    cp.memory_barrier()?;
                    attn_norm_fused = true;
                } else if rows <= 8
                    && all_fused
                    && rank <= 128
                    && rank.is_multiple_of(4)
                    && h.is_multiple_of(4)
                {
                    let c0 = if mix_direct_msg {
                        sc.mix_out.view(0, &[rows, h])?
                    } else {
                        sc.attn_in[0].view(0, &[rows, h])?
                    };
                    let c1 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[1].view(0, &[rows, h])?
                    };
                    let c2 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { 2 * row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[2].view(0, &[rows, h])?
                    };
                    ik::ctrl_down3_f32(
                        ctx,
                        cp,
                        [&c0, &c1, &c2],
                        &sc.msg_out,
                        [&lc.ctrl[0].down, &lc.ctrl[1].down, &lc.ctrl[2].down],
                        &sc.ctrl_mid,
                        rows,
                        h,
                        rank,
                        1e-6,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                    ik::ctrl_blend3_f32(
                        ctx,
                        cp,
                        [&c0, &c1, &c2],
                        &sc.msg_out,
                        &sc.ctrl_mid,
                        [&lc.ctrl[0].gain, &lc.ctrl[1].gain, &lc.ctrl[2].gain],
                        [&lc.ctrl[0].forget, &lc.ctrl[1].forget, &lc.ctrl[2].forget],
                        [&sc.attn_in[0], &sc.attn_in[1], &sc.attn_in[2]],
                        rows,
                        h,
                        rank,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                } else {
                    for j in 0..3 {
                        let cw = lc.unfused(ctx, cp, j, sc.ctrl_widen.as_ref())?;
                        let cur_j = if mix_direct_msg {
                            let src_j = if layer.is_swa { 0 } else { j };
                            sc.mix_out.view(src_j * row_elems, &[rows, h])?
                        } else {
                            sc.attn_in[j].view(0, &[rows, h])?
                        };
                        let msg_j = sc.msg_out.view(j * row_elems, &[rows, h])?;
                        let mut fused_down = false;
                        #[cfg(target_os = "linux")]
                        if ik::ctrl_down_prefill_bf16_m8_supported(
                            ctx,
                            &cw.down,
                            &cur_j,
                            &msg_j,
                            &sc.ctrl_mid,
                            rows,
                            h,
                            rank,
                        ) {
                            ik::ctrl_down_prefill_bf16_m8(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &cw.down,
                                &sc.ctrl_mid,
                                rows,
                                h,
                                rank,
                                1e-6,
                            )?;
                            cp.memory_barrier()?;
                            fused_down = true;
                        }
                        if !fused_down {
                            ik::ctrl_concat_norm(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &sc.ctrl_cat,
                                rows,
                                h,
                                1e-6,
                            )?;
                            cp.memory_barrier()?;
                            linear_bx(
                                ctx,
                                cp,
                                &cw.down,
                                &sc.ctrl_cat,
                                sc.xb.as_ref(),
                                &sc.ctrl_mid,
                                rows,
                            )?;
                            cp.memory_barrier()?;
                        }
                        let mut fused_blend = false;
                        #[cfg(target_os = "linux")]
                        if ik::ctrl_blend_prefill_bf16_m8_supported(
                            ctx,
                            &cw.gain,
                            &cw.forget,
                            &cur_j,
                            &msg_j,
                            &sc.ctrl_mid,
                            &sc.attn_in[j],
                            rows,
                            h,
                            rank,
                        ) {
                            ik::ctrl_blend_prefill_bf16_m8(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &sc.ctrl_mid,
                                &cw.gain,
                                &cw.forget,
                                &sc.attn_in[j],
                                rows,
                                h,
                                rank,
                            )?;
                            cp.memory_barrier()?;
                            fused_blend = true;
                        }
                        if !fused_blend {
                            linear_multi_bx(
                                ctx,
                                cp,
                                &sc.ctrl_mid,
                                sc.xb.as_ref(),
                                &[
                                    (&cw.gain, &sc.ctrl_gain),
                                    (&cw.forget, &sc.ctrl_forget),
                                ],
                                rows,
                            )?;
                            cp.memory_barrier()?;
                            ik::ctrl_blend(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &sc.ctrl_gain,
                                &sc.ctrl_forget,
                                &sc.attn_in[j],
                                row_elems,
                            )?;
                            cp.memory_barrier()?;
                        }
                    }
                }
            }

            if attn_norm_fused {
                // Already normalized and barrier-synchronized above.
            } else if layer.is_swa && has_msg {
                let norm =
                    layer.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                ik::rms_norm3(
                    ctx,
                    cp,
                    [&sc.attn_in[0], &sc.attn_in[1], &sc.attn_in[2]],
                    [norm, norm, norm],
                    [qkv_out_0, qkv_out_1, qkv_out_2],
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            } else if layer.is_swa {
                let norm =
                    layer.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                ik::rms_norm(
                    ctx,
                    cp,
                    &sc.attn_in[0],
                    Some(norm),
                    qkv_out_0,
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            } else if mix_direct_global {
                let m0 = sc.mix_out.view(0, &[rows, h])?;
                let m1 = sc.mix_out.view(row_elems, &[rows, h])?;
                let m2 = sc.mix_out.view(2 * row_elems, &[rows, h])?;
                let qn = layer
                    .attn_q_inp_norm
                    .as_ref()
                    .context("global layer missing attn_q_inp_norm")?;
                let kn = layer
                    .attn_k_inp_norm
                    .as_ref()
                    .context("global layer missing attn_k_inp_norm")?;
                let vn = layer
                    .attn_v_inp_norm
                    .as_ref()
                    .context("global layer missing attn_v_inp_norm")?;
                ik::rms_norm3(
                    ctx,
                    cp,
                    [&m0, &m1, &m2],
                    [qn, kn, vn],
                    [qkv_out_0, qkv_out_1, qkv_out_2],
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            } else {
                let qn = layer
                    .attn_q_inp_norm
                    .as_ref()
                    .context("global layer missing attn_q_inp_norm")?;
                let kn = layer
                    .attn_k_inp_norm
                    .as_ref()
                    .context("global layer missing attn_k_inp_norm")?;
                let vn = layer
                    .attn_v_inp_norm
                    .as_ref()
                    .context("global layer missing attn_v_inp_norm")?;
                ik::rms_norm3(
                    ctx,
                    cp,
                    [&sc.attn_in[0], &sc.attn_in[1], &sc.attn_in[2]],
                    [qn, kn, vn],
                    [qkv_out_0, qkv_out_1, qkv_out_2],
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            }

            let inp_q = qkv_out_0;
            let inp_k = if layer.is_swa && !has_msg { qkv_out_0 } else { qkv_out_1 };
            let inp_v = if layer.is_swa && !has_msg { qkv_out_0 } else { qkv_out_2 };

            let xb = sc.xb.as_ref();
            #[cfg(target_os = "linux")]
            let ane_q_gate_done = if !use_qkv_bf16
                && fp.is_owned()
                && let Some(ane) = &self.ane
                && rows >= ane.min_rows
                && ane.has_q_gate(ip)
            {
                fp.run_ane(|pass, ring| {
                    ane.run_q_gate(
                        ctx,
                        pass,
                        ring,
                        |c| c.begin_concurrent(),
                        ip,
                        inp_q,
                        &sc.q,
                        &sc.attn_gate,
                        rows,
                        |p, sub_idx, n_subs| {
                            if n_subs == 1 {
                                if layer.is_swa && !has_msg {
                                    project_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.wk, &sc.k_raw),
                                            (&layer.wv, &sc.v_raw),
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )
                                } else {
                                    project_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )?;
                                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                                        p.memory_barrier()?;
                                    }
                                    if let (Some(kp), Some(vp)) = (
                                        &layer.attn_k_conv_proj,
                                        &layer.attn_v_conv_proj,
                                    ) {
                                        project_multi_bx(
                                            ctx,
                                            p,
                                            inp_k,
                                            xb,
                                            &[(&layer.wk, &sc.k_raw), (kp, &sc.k_dyn)],
                                            rows,
                                        )?;
                                        if rows > 16
                                            && ctx.matrix_units()
                                            && xb.is_some()
                                        {
                                            p.memory_barrier()?;
                                        }
                                        project_multi_bx(
                                            ctx,
                                            p,
                                            inp_v,
                                            xb,
                                            &[(&layer.wv, &sc.v_raw), (vp, &sc.v_dyn)],
                                            rows,
                                        )
                                    } else {
                                        project_bx(
                                            ctx, p, &layer.wk, inp_k, xb, &sc.k_raw,
                                            rows,
                                        )?;
                                        if rows > 16
                                            && ctx.matrix_units()
                                            && xb.is_some()
                                        {
                                            p.memory_barrier()?;
                                        }
                                        project_bx(
                                            ctx, p, &layer.wv, inp_v, xb, &sc.v_raw,
                                            rows,
                                        )
                                    }
                                }
                            } else if sub_idx == 0 {
                                if layer.is_swa && !has_msg {
                                    project_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.wk, &sc.k_raw),
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )
                                } else {
                                    project_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )?;
                                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                                        p.memory_barrier()?;
                                    }
                                    if let Some(kp) = &layer.attn_k_conv_proj {
                                        project_multi_bx(
                                            ctx,
                                            p,
                                            inp_k,
                                            xb,
                                            &[(&layer.wk, &sc.k_raw), (kp, &sc.k_dyn)],
                                            rows,
                                        )
                                    } else {
                                        project_bx(
                                            ctx, p, &layer.wk, inp_k, xb, &sc.k_raw,
                                            rows,
                                        )
                                    }
                                }
                            } else if sub_idx == 1 {
                                if let Some(vp) = &layer.attn_v_conv_proj {
                                    project_multi_bx(
                                        ctx,
                                        p,
                                        inp_v,
                                        xb,
                                        &[(&layer.wv, &sc.v_raw), (vp, &sc.v_dyn)],
                                        rows,
                                    )
                                } else {
                                    project_bx(
                                        ctx, p, &layer.wv, inp_v, xb, &sc.v_raw, rows,
                                    )
                                }
                            } else {
                                Ok(())
                            }
                        },
                    )
                })?;
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ane_q_gate_done = false;

            let cp = fp.as_pass();
            if ane_q_gate_done {
                // ANE q_gate + concurrent GPU wk/wv/rel/sinks/dyn already ended with a memory barrier.
            } else if can_cmat_x3 || can_bf16_x3 {
                let mut proj_sets: [(&QWeight, &Tensor, u8); 8] = [
                    (&layer.wq, &sc.q, 0),
                    (&layer.wk, &sc.k_raw, 1),
                    (&layer.wv, &sc.v_raw, 2),
                    (&layer.attn_rel, &sc.r_proj, 0),
                    (&layer.attn_sink_proj, &sc.sinks, 0),
                    (&layer.attn_gate, &sc.attn_gate, 0),
                    (&layer.wq, &sc.q, 0),
                    (&layer.wq, &sc.q, 0),
                ];
                let count = if let (Some(kp), Some(vp)) =
                    (&layer.attn_k_conv_proj, &layer.attn_v_conv_proj)
                {
                    proj_sets[6] = (kp, &sc.k_dyn, 1);
                    proj_sets[7] = (vp, &sc.v_dyn, 2);
                    8
                } else {
                    6
                };
                if can_cmat_x3 {
                    k::gemv_cmat_bf16_sets_x3(
                        ctx,
                        cp,
                        [inp_q, inp_k, inp_v],
                        &proj_sets[..count],
                        rows,
                    )?;
                } else {
                    k::gemv_bf16_sets_x3(
                        ctx,
                        cp,
                        [inp_q, inp_k, inp_v],
                        &proj_sets[..count],
                        rows,
                    )?;
                }
                let inps = [inp_q, inp_k, inp_v];
                for &(w, y, idx) in &proj_sets[..count] {
                    if w.lora.is_some() {
                        crate::lora::apply_lora_qweight_sets(
                            ctx,
                            cp,
                            &[(w, y)],
                            inps[idx as usize],
                            rows,
                        )?;
                    }
                }
            } else if layer.is_swa && !has_msg {
                project_multi_bx(
                    ctx,
                    cp,
                    inp_q,
                    xb,
                    &[
                        (&layer.wq, &sc.q),
                        (&layer.wk, &sc.k_raw),
                        (&layer.wv, &sc.v_raw),
                        (&layer.attn_rel, &sc.r_proj),
                        (&layer.attn_sink_proj, &sc.sinks),
                        (&layer.attn_gate, &sc.attn_gate),
                    ],
                    rows,
                )?;
            } else {
                project_multi_bx(
                    ctx,
                    cp,
                    inp_q,
                    xb,
                    &[
                        (&layer.wq, &sc.q),
                        (&layer.attn_rel, &sc.r_proj),
                        (&layer.attn_sink_proj, &sc.sinks),
                        (&layer.attn_gate, &sc.attn_gate),
                    ],
                    rows,
                )?;
                if rows > 16 && ctx.matrix_units() && xb.is_some() {
                    cp.memory_barrier()?;
                }
                if let (Some(kp), Some(vp)) =
                    (&layer.attn_k_conv_proj, &layer.attn_v_conv_proj)
                {
                    project_multi_bx(
                        ctx,
                        cp,
                        inp_k,
                        xb,
                        &[(&layer.wk, &sc.k_raw), (kp, &sc.k_dyn)],
                        rows,
                    )?;
                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                        cp.memory_barrier()?;
                    }
                    project_multi_bx(
                        ctx,
                        cp,
                        inp_v,
                        xb,
                        &[(&layer.wv, &sc.v_raw), (vp, &sc.v_dyn)],
                        rows,
                    )?;
                } else {
                    project_bx(ctx, cp, &layer.wk, inp_k, xb, &sc.k_raw, rows)?;
                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                        cp.memory_barrier()?;
                    }
                    project_bx(ctx, cp, &layer.wv, inp_v, xb, &sc.v_raw, rows)?;
                }
            }
            if !ane_q_gate_done {
                cp.memory_barrier()?;
            }

            let tr = if verify_mode {
                sc.verify.as_ref().map(|v| &v.trace[slot])
            } else {
                None
            };
            let (lf, la) = if layer.is_swa {
                (0, 0.0)
            } else {
                (self.cfg.log_scale_floor, self.cfg.log_scale_alpha)
            };
            let parallel_sconv = rows > 8 && tr.is_none();
            let hist_len = self.cfg.sconv_l_cache - 1;
            let q_w = nh * self.cfg.head_dim;
            let kv_w = nkv * self.cfg.head_dim;
            let dyn_w = nkv * self.cfg.sconv_l_cache;
            let rel_w = nh * self.cfg.rel_len;

            let use_wo_bf16 = ctx.matrix_units()
                && rows <= ATTN_SPLIT_MAX_ROWS
                && self.cfg.head_dim == 128
                && layer.wo.ty == GgmlType::Bf16
                && layer.wo.cols.is_multiple_of(64)
                && sc.xb.is_some();
            let attn_out = if use_wo_bf16 {
                sc.xb.as_ref().expect("BF16 attention scratch")
            } else {
                &sc.attn_out
            };

            let slots = layout.state_at(0).slots[slot].slots;
            let mu = ctx.matrix_units()
                && self.cfg.head_dim == 128
                && (!layer.is_swa || slots >= 128);
            let m8 = gated::attention_m8_split_supported(ctx)
                && self.cfg.head_dim == 128
                && (!layer.is_swa || slots >= 64);
            let m8_prefill = !ctx.matrix_units()
                && ctx.matrix8_f16()
                && ctx.max_workgroup_invocations() >= 128
                && self.cfg.head_dim == 128
                && (!layer.is_swa || slots >= 64);
            let can_fuse =
                self.cfg.rel_len == 16 && layer.attn_rel_bias.ty == GgmlType::F32;
            let fused = |sub: usize| {
                can_fuse
                    && (mu || if sub <= ATTN_SPLIT_MAX_ROWS { m8 } else { m8_prefill })
            };
            let extent = |pos: usize, sub: usize| {
                if layer.is_swa
                    || (fused(sub) && sub <= ATTN_SPLIT_MAX_ROWS && pos_param.is_some())
                {
                    ext
                } else {
                    ext.min((pos + sub).max(1))
                }
            };

            let grouped = sessions && rows > 1 && self.cfg.rel_len <= 16;
            debug_assert!(!grouped || rows <= ATTN_SPLIT_MAX_ROWS);
            let table_for = |run: &ExecRun<'_>| -> Result<Cow<'_, Tensor>> {
                let rel = sc
                    .rel_table
                    .as_ref()
                    .context("rel_table scratch not allocated for unfused attention")?;
                if grouped && !fused(1) {
                    run.packed(rel, nh * ext)
                } else {
                    Ok(Cow::Borrowed(rel))
                }
            };
            let prepare = |run: &ExecRun<'_>, within: usize| -> Result<()> {
                let slot_cache = &run.state.slots[slot];
                let sub_off = run.offset;
                let sub = run.len;
                let sub_pos0 = pos_gpu.map_or(run.state.pos, |(_, p)| p) + within;
                let sub_parallel = sub > 8 && tr.is_none();

                let k_sub = sc.k_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                let v_sub = sc.v_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                let k_dyn_sub = if layer.is_swa {
                    None
                } else {
                    Some(sc.k_dyn.view(sub_off * dyn_w, &[sub, dyn_w])?)
                };
                let v_dyn_sub = if layer.is_swa {
                    None
                } else {
                    Some(sc.v_dyn.view(sub_off * dyn_w, &[sub, dyn_w])?)
                };
                if sub_parallel {
                    ik::kv_prep_prefill(
                        ctx,
                        cp,
                        &k_sub,
                        &v_sub,
                        &layer.attn_k_conv,
                        &layer.attn_v_conv,
                        k_dyn_sub.as_ref(),
                        v_dyn_sub.as_ref(),
                        &slot_cache.k_hist,
                        &slot_cache.v_hist,
                        &slot_cache.k,
                        &slot_cache.v,
                        sub,
                        nkv,
                        self.cfg.sconv_l_cache,
                        layer.is_swa,
                        sub_pos0,
                        slot_cache.slots,
                        self.cfg.qk_clip,
                        self.cfg.rms_eps,
                    )?;
                } else {
                    let kv_pos = if within == 0 {
                        pos_param.unwrap_or(Param::U32(sub_pos0 as u32))
                    } else {
                        Param::U32(sub_pos0 as u32)
                    };
                    ik::kv_prep_dyn(
                        ctx,
                        cp,
                        &k_sub,
                        &v_sub,
                        &layer.attn_k_conv,
                        &layer.attn_v_conv,
                        k_dyn_sub.as_ref(),
                        v_dyn_sub.as_ref(),
                        &slot_cache.k_hist,
                        &slot_cache.v_hist,
                        &slot_cache.k,
                        &slot_cache.v,
                        tr.map(|t| &t[0]),
                        tr.map(|t| &t[1]),
                        sub,
                        nkv,
                        self.cfg.sconv_l_cache,
                        layer.is_swa,
                        kv_pos,
                        slot_cache.slots,
                        self.cfg.qk_clip,
                        self.cfg.rms_eps,
                    )?;
                }
                if fused(sub) {
                    return Ok(());
                }
                let table = table_for(run)?;
                let active_ext = extent(sub_pos0, sub);
                let r_sub = sc.r_proj.view(sub_off * rel_w, &[sub, rel_w])?;
                if self.cfg.rel_len <= 16 {
                    ik::rel_bias_clipped_ext(
                        ctx,
                        cp,
                        &r_sub,
                        &layer.attn_rel_bias,
                        &table,
                        Some(&layer.attn_rel_clip),
                        sub * nh,
                        nh,
                        active_ext,
                        self.cfg.rel_clip,
                        sub_pos0,
                        lf,
                        la,
                    )?;
                } else {
                    ik::l2_clip(
                        ctx,
                        cp,
                        &r_sub,
                        Some(&layer.attn_rel_clip),
                        &r_sub,
                        sub,
                        nh,
                        self.cfg.rel_len,
                        self.cfg.rel_clip,
                        sub_pos0,
                        lf,
                        la,
                    )?;
                    cp.memory_barrier()?;
                    ik::rel_bias_clipped_ext(
                        ctx,
                        cp,
                        &r_sub,
                        &layer.attn_rel_bias,
                        &table,
                        None,
                        sub * nh,
                        nh,
                        active_ext,
                        0.0,
                        0,
                        0,
                        0.0,
                    )?;
                }
                Ok(())
            };
            if grouped {
                for run in &layout.runs {
                    prepare(run, 0)?;
                }
                cp.memory_barrier()?;
            }

            let mut counts = [0; ATTN_SPLIT_MAX_ROWS];
            let mut used = 0;
            for (run, within) in layout.chunks(ATTN_ROWS) {
                if !grouped {
                    prepare(&run, within)?;
                    cp.memory_barrier()?;
                }
                let slot_cache = &run.state.slots[slot];
                let sub_off = run.offset;
                let sub = run.len;
                let sub_pos0 = pos_gpu.map_or(run.state.pos, |(_, p)| p) + within;
                let sub_parallel = sub > 8 && tr.is_none();

                let q_sub = sc.q.view(sub_off * q_w, &[sub, q_w])?;
                let r_sub = sc.r_proj.view(sub_off * rel_w, &[sub, rel_w])?;
                let sinks_sub = sc.sinks.view(sub_off * nh, &[sub, nh])?;
                let ao_sub = attn_out.view(sub_off * q_w, &[sub, q_w])?;
                let gate_sub = sc.attn_gate.view(sub_off * q_w, &[sub, q_w])?;
                let table = (!fused(sub)).then(|| table_for(&run)).transpose()?;
                let active_ext = extent(sub_pos0, sub);
                if sub_parallel {
                    let k_sub = sc.k_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                    let v_sub = sc.v_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                    ik::short_conv_hist_update(
                        ctx,
                        cp,
                        &k_sub,
                        &slot_cache.k_hist,
                        sub,
                        kv_w,
                        hist_len,
                    )?;
                    ik::short_conv_hist_update(
                        ctx,
                        cp,
                        &v_sub,
                        &slot_cache.v_hist,
                        sub,
                        kv_w,
                        hist_len,
                    )?;
                }

                if sub <= ATTN_SPLIT_MAX_ROWS && self.cfg.head_dim == 128 {
                    let slice;
                    let (partial, deferred) = if grouped {
                        slice = sc.attn_partial.view(
                            used,
                            &[nh * gated::ATTN_SPLIT_MAX_CHUNKS * gated::PARTIAL_WIDTH],
                        )?;
                        (&slice, Some(&mut counts[sub_off]))
                    } else {
                        (&sc.attn_partial, None)
                    };
                    if mu || m8 {
                        let dispatch = if mu {
                            gated::attention_mu_split_inner
                        } else {
                            gated::attention_m8_split_inner
                        };
                        let rel = fused(sub).then_some((
                            &r_sub,
                            &layer.attn_rel_bias,
                            Some(&layer.attn_rel_clip),
                            self.cfg.rel_clip,
                        ));
                        let mut pos = Param::U32(sub_pos0 as u32);
                        if within == 0 && rel.is_some() {
                            pos = pos_param.unwrap_or(pos);
                        }
                        let rel_input = if rel.is_some() {
                            &r_sub
                        } else {
                            table.as_deref().context(
                                "rel_table scratch missing for unfused split attention",
                            )?
                        };
                        dispatch(
                            deferred,
                            ctx,
                            cp,
                            &q_sub,
                            &slot_cache.k,
                            &slot_cache.v,
                            rel_input,
                            &sinks_sub,
                            partial,
                            &ao_sub,
                            Some(&gate_sub),
                            Some(&layer.attn_q_clip),
                            rel,
                            sub,
                            nh,
                            nkv,
                            pos,
                            sub_pos0,
                            slot_cache.slots,
                            layer.is_swa,
                            self.cfg.window,
                            active_ext,
                            self.cfg.qk_clip,
                            lf,
                            la,
                        )?;
                    } else {
                        let table = table.as_deref().context(
                            "rel_table scratch missing for scalar split attention",
                        )?;
                        gated::attention_split_inner::<true>(
                            deferred,
                            ctx,
                            cp,
                            &q_sub,
                            &slot_cache.k,
                            &slot_cache.v,
                            table,
                            &sinks_sub,
                            partial,
                            &ao_sub,
                            Some(&gate_sub),
                            Some(&layer.attn_q_clip),
                            None,
                            sub,
                            nh,
                            nkv,
                            sub_pos0,
                            slot_cache.slots,
                            layer.is_swa,
                            self.cfg.window,
                            active_ext,
                            self.cfg.qk_clip,
                            lf,
                            la,
                        )?;
                    }
                } else if mu && can_fuse {
                    ensure!(
                        slot_cache.k.dtype() == DType::F16
                            && slot_cache.v.dtype() == DType::F16,
                        "inkling2_attn_mu_rel_f32 requires F16 KV cache"
                    );
                    ensure!(
                        nh.is_multiple_of(nkv),
                        "inkling2_attn_mu_rel_f32 H={nh} kvh={nkv}"
                    );
                    let g = nh / nkv;
                    let p = ctx.pipeline(
                        "inkling2_attn_mu_rel_f32",
                        "",
                        crate::metal::MslVersion::V3_1,
                    )?;
                    cp.dispatch_at(
                        &p,
                        &[
                            q_sub.binding(),
                            slot_cache.k.binding(),
                            slot_cache.v.binding(),
                            r_sub.binding(),
                            sinks_sub.binding(),
                            ao_sub.binding(),
                            gate_sub.binding(),
                            layer.attn_q_clip.binding(),
                            r_sub.binding(),
                            layer.attn_rel_bias.t.binding(),
                            layer.attn_rel_clip.binding(),
                        ],
                        &[
                            &crate::kernels::u32_bytes(nh),
                            &crate::kernels::u32_bytes(nkv),
                            &crate::kernels::u32_bytes(sub_pos0),
                            &crate::kernels::u32_bytes(slot_cache.slots),
                            &crate::kernels::u32_bytes(usize::from(layer.is_swa)),
                            &crate::kernels::u32_bytes(self.cfg.window),
                            &crate::kernels::u32_bytes(active_ext),
                            &crate::kernels::u32_bytes(sub),
                            &crate::kernels::u32_bytes(1),
                            &crate::kernels::u32_bytes(1),
                            &crate::kernels::f32_bytes(self.cfg.qk_clip),
                            &crate::kernels::u32_bytes(lf),
                            &crate::kernels::f32_bytes(la),
                            &crate::kernels::u32_bytes(0),
                            &crate::kernels::f32_bytes(self.cfg.rel_clip),
                            &crate::kernels::u32_bytes(usize::from(
                                ao_sub.dtype() == DType::BF16,
                            )),
                        ],
                        crate::metal::Grid::Threadgroups {
                            groups: ((sub * g).div_ceil(16), nkv, 1),
                            threadgroup: (128, 1, 1),
                        },
                    )?;
                } else if mu {
                    let table = table.as_deref().context(
                        "rel_table scratch missing for matrix-unit prefill attention",
                    )?;
                    gated::attention_mu(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        table,
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        lf,
                        la,
                    )?;
                } else if m8_prefill && can_fuse {
                    gated::attention_m8_rel(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        &r_sub,
                        &layer.attn_rel_bias,
                        Some(&layer.attn_rel_clip),
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        self.cfg.rel_clip,
                        lf,
                        la,
                    )?;
                } else if m8_prefill {
                    let table = table.as_deref().context(
                        "rel_table scratch missing for unfused m8 prefill attention",
                    )?;
                    gated::attention_m8(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        table,
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        lf,
                        la,
                    )?;
                } else {
                    let table = table.as_deref().context(
                        "rel_table scratch missing for fused scalar attention",
                    )?;
                    gated::attention_fused(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        table,
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        lf,
                        la,
                    )?;
                }
                if grouped {
                    used += counts[sub_off] * nh * gated::PARTIAL_WIDTH;
                } else {
                    cp.memory_barrier()?;
                }
            }
            if grouped {
                gated::combine_sessions(
                    ctx,
                    cp,
                    &sc.attn_partial,
                    attn_out,
                    &sc.attn_gate,
                    nh,
                    &counts[..rows],
                )?;
                cp.memory_barrier()?;
            }

            #[cfg(target_os = "linux")]
            let ane_wo_done = if !use_wo_bf16
                && fp.is_owned()
                && let Some(ane) = &self.ane
                && rows >= ane.min_rows
                && ane.has_wo(ip)
            {
                fp.run_ane(|pass, ring| {
                    ane.run_wo(
                        ctx,
                        pass,
                        ring,
                        |c| c.begin_concurrent(),
                        ip,
                        &sc.attn_out,
                        &sc.wo_out,
                        rows,
                        |p, start, count| {
                            let x_slice =
                                sc.attn_out.view(start * q_w, &[count, q_w])?;
                            let y_slice = sc.wo_out.view(start * h, &[count, h])?;
                            project_bx(ctx, p, &layer.wo, &x_slice, xb, &y_slice, count)
                        },
                    )
                })?;
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ane_wo_done = false;

            let cp = fp.as_pass();
            let slot_cache = &layout.state_at(0).slots[slot];
            let owners = if sessions { rows } else { 1 };
            let histories = |select: fn(&SlotCache) -> &Tensor| {
                let mut hs = [select(slot_cache); 4];
                for (r, hist) in hs[..owners].iter_mut().enumerate().skip(1) {
                    *hist = select(&layout.state_at(r).slots[slot]);
                }
                hs
            };
            let attn_res =
                if plan.block_save_idx.is_none() { Some(&sc.inp_sa) } else { None };
            #[cfg(target_os = "linux")]
            let wo_sconv_fused = !ane_wo_done
                && !use_wo_bf16
                && !parallel_sconv
                && ik::wo_sconv4_bf16_supported(
                    &layer.wo,
                    &sc.attn_out,
                    &layer.attn_post_conv,
                    &slot_cache.attn_hist,
                    &sc.cur,
                    tr.map(|t| &t[2]),
                    attn_res,
                    rows,
                    h,
                    self.cfg.sconv_l_cache,
                );
            #[cfg(not(target_os = "linux"))]
            let wo_sconv_fused = false;

            if wo_sconv_fused {
                #[cfg(target_os = "linux")]
                {
                    ik::wo_sconv4_bf16_rows(
                        ctx,
                        cp,
                        &sc.attn_out,
                        &layer.wo,
                        &layer.attn_post_conv,
                        &histories(|c| &c.attn_hist)[..owners],
                        &sc.cur,
                        tr.map(|t| &t[2]),
                        attn_res,
                        rows,
                        h,
                    )?;
                }
            } else {
                if ane_wo_done {
                    // ANE wo + concurrent GPU tail slice already ended with a memory barrier.
                } else if use_wo_bf16 {
                    let wo_x = sc.xb.as_ref().unwrap().view(0, &[rows, q_w])?;
                    k::gemv_cmat_bf16_sets_x3(
                        ctx,
                        cp,
                        [&wo_x, &wo_x, &wo_x],
                        &[(&layer.wo, &sc.wo_out, 0)],
                        rows,
                    )?;
                    crate::lora::apply_lora_qweight_sets(
                        ctx,
                        cp,
                        &[(&layer.wo, &sc.wo_out)],
                        &wo_x,
                        rows,
                    )?;
                    cp.memory_barrier()?;
                } else {
                    project_bx(ctx, cp, &layer.wo, &sc.attn_out, xb, &sc.wo_out, rows)?;
                    cp.memory_barrier()?;
                }
                if parallel_sconv {
                    ik::short_conv_prefill(
                        ctx,
                        cp,
                        &sc.wo_out,
                        &layer.attn_post_conv,
                        None,
                        &slot_cache.attn_hist,
                        &sc.cur,
                        attn_res,
                        rows,
                        h,
                        self.cfg.sconv_l_cache,
                        0,
                    )?;
                } else {
                    for run in &layout.runs {
                        let residual =
                            attn_res.map(|t| run.packed(t, h)).transpose()?;
                        ik::short_conv_fused(
                            ctx,
                            cp,
                            &*run.packed(&sc.wo_out, h)?,
                            &layer.attn_post_conv,
                            None,
                            &run.state.slots[slot].attn_hist,
                            &*run.packed(&sc.cur, h)?,
                            tr.map(|t| &t[2]),
                            residual.as_deref(),
                            run.len,
                            h,
                            self.cfg.sconv_l_cache,
                            0,
                        )?;
                    }
                }
            }
            if let Some(b_idx) = plan.block_save_idx {
                ik::copy_f32(ctx, cp, &sc.inp_sa, &sc.block_bufs[b_idx], row_elems)?;
            }
            cp.memory_barrier()?;
            if parallel_sconv {
                ik::short_conv_hist_update(
                    ctx,
                    cp,
                    &sc.wo_out,
                    &slot_cache.attn_hist,
                    rows,
                    h,
                    hist_len,
                )?;
            }

            let (ffn_off, ffn_n_states) = plan.ffn_ptrs;
            let ffn_ptrs = sc.ptrs_table.view(ffn_off, &[32])?;
            let ffn_mix_ctrl_fused =
                if has_msg && rows > 4 && rows <= 8 && ctx.matrix_units() {
                    layer.loop_core.as_ref().is_some_and(|lc| {
                        let ty = lc.ctrl[3].down.ty;
                        matches!(ty, GgmlType::F32 | GgmlType::Bf16)
                            && lc.ctrl[3].gain.ty == ty
                            && lc.ctrl[3].forget.ty == ty
                            && ik::ctrl_full_norm_supported(
                                ctx,
                                h,
                                self.cfg.loop_gate_rank,
                                ffn_n_states,
                            )
                            .is_some()
                    })
                } else {
                    false
                };

            let mut ffn_norm_fused = !has_msg;
            if ffn_mix_ctrl_fused {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("has_msg set without loop_core")?;
                let msg_ffn = sc.msg_out.view(3 * row_elems, &[rows, h])?;
                ik::ctrl_full_norm(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    &msg_ffn,
                    &lc.ctrl[3].down,
                    &lc.ctrl[3].gain,
                    &lc.ctrl[3].forget,
                    Some(&layer.ffn_norm),
                    &sc.ffn_normed,
                    Some((
                        &ffn_ptrs,
                        &layer.ffn_res_query,
                        Some(&sc.ffn_inp),
                        ffn_n_states,
                    )),
                    rows,
                    h,
                    self.cfg.loop_gate_rank,
                    1e-6,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
                ffn_norm_fused = true;
            } else {
                ik::attn_res_mix_fused(
                    ctx,
                    cp,
                    &ffn_ptrs,
                    &layer.ffn_res_query,
                    &sc.ffn_normed,
                    Some(&sc.ffn_inp),
                    if ffn_norm_fused { Some(&layer.ffn_norm) } else { None },
                    rows,
                    h,
                    ffn_n_states,
                    1,
                    1e-6,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            }

            if has_msg && !ffn_mix_ctrl_fused {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("has_msg set without loop_core")?;
                let msg_ffn = sc.msg_out.view(3 * row_elems, &[rows, h])?;
                let rank = self.cfg.loop_gate_rank;
                let ffn_ctrl_ty = lc.ctrl[3].down.ty;
                if rows > 4
                    && rows <= 8
                    && ctx.matrix_units()
                    && matches!(ffn_ctrl_ty, GgmlType::F32 | GgmlType::Bf16)
                    && lc.ctrl[3].gain.ty == ffn_ctrl_ty
                    && lc.ctrl[3].forget.ty == ffn_ctrl_ty
                    && ik::ctrl_full_norm_supported(ctx, h, rank, 0).is_some()
                {
                    ik::ctrl_full_norm(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &lc.ctrl[3].down,
                        &lc.ctrl[3].gain,
                        &lc.ctrl[3].forget,
                        Some(&layer.ffn_norm),
                        &sc.ffn_normed,
                        None,
                        rows,
                        h,
                        rank,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    cp.memory_barrier()?;
                    ffn_norm_fused = true;
                } else if rows <= 8
                    && matches!(ffn_ctrl_ty, GgmlType::F32 | GgmlType::Bf16)
                    && lc.ctrl[3].gain.ty == ffn_ctrl_ty
                    && lc.ctrl[3].forget.ty == ffn_ctrl_ty
                    && rank <= 128
                    && rank.is_multiple_of(4)
                    && h.is_multiple_of(4)
                {
                    let mid_0 = sc.ctrl_mid.view(0, &[rows, rank])?;
                    ik::ctrl_down_f32(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &lc.ctrl[3].down,
                        &mid_0,
                        rows,
                        h,
                        rank,
                        1e-6,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                    ik::ctrl_blend_f32(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &mid_0,
                        &lc.ctrl[3].gain,
                        &lc.ctrl[3].forget,
                        &sc.ffn_normed,
                        rows,
                        h,
                        rank,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                } else {
                    let cw = lc.unfused(ctx, cp, 3, sc.ctrl_widen.as_ref())?;
                    let mut fused_down = false;
                    #[cfg(target_os = "linux")]
                    if ik::ctrl_down_prefill_bf16_m8_supported(
                        ctx,
                        &cw.down,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &sc.ctrl_mid,
                        rows,
                        h,
                        rank,
                    ) {
                        ik::ctrl_down_prefill_bf16_m8(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &cw.down,
                            &sc.ctrl_mid,
                            rows,
                            h,
                            rank,
                            1e-6,
                        )?;
                        cp.memory_barrier()?;
                        fused_down = true;
                    }
                    if !fused_down {
                        ik::ctrl_concat_norm(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &sc.ctrl_cat,
                            rows,
                            h,
                            1e-6,
                        )?;
                        cp.memory_barrier()?;
                        linear_bx(
                            ctx,
                            cp,
                            &cw.down,
                            &sc.ctrl_cat,
                            sc.xb.as_ref(),
                            &sc.ctrl_mid,
                            rows,
                        )?;
                        cp.memory_barrier()?;
                    }
                    let mut fused_blend = false;
                    #[cfg(target_os = "linux")]
                    if ik::ctrl_blend_prefill_bf16_m8_supported(
                        ctx,
                        &cw.gain,
                        &cw.forget,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &sc.ctrl_mid,
                        &sc.ffn_normed,
                        rows,
                        h,
                        rank,
                    ) {
                        ik::ctrl_blend_prefill_bf16_m8(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &sc.ctrl_mid,
                            &cw.gain,
                            &cw.forget,
                            &sc.ffn_normed,
                            rows,
                            h,
                            rank,
                        )?;
                        cp.memory_barrier()?;
                        fused_blend = true;
                    }
                    if !fused_blend {
                        linear_multi_bx(
                            ctx,
                            cp,
                            &sc.ctrl_mid,
                            sc.xb.as_ref(),
                            &[(&cw.gain, &sc.ctrl_gain), (&cw.forget, &sc.ctrl_forget)],
                            rows,
                        )?;
                        cp.memory_barrier()?;
                        ik::ctrl_blend(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &sc.ctrl_gain,
                            &sc.ctrl_forget,
                            &sc.ffn_normed,
                            row_elems,
                        )?;
                        cp.memory_barrier()?;
                    }
                }
            }

            if !ffn_norm_fused {
                ik::rms_norm(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    Some(&layer.ffn_norm),
                    &sc.ffn_normed,
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            }

            let rows_k = rows * self.cfg.n_expert_used;
            let has_mlx_moe =
                layer.gate_up_exps.mlx.is_some() || layer.down_exps.mlx.is_some();
            let use_moe_mu = !has_mlx_moe
                && moe_rows_use_mu(
                    rows,
                    ctx.matrix_units(),
                    layer.slotted_with_scales(),
                )
                && h.is_multiple_of(64)
                && self.cfg.ff_expert.is_multiple_of(64)
                && sc.xb.is_some()
                && sc.moe_mid_bf16.is_some()
                && sc.moe_group_tiles.is_some();
            let use_moe_sgemm = !use_moe_mu
                && !has_mlx_moe
                && rows > ATTN_SPLIT_MAX_ROWS
                && h.is_multiple_of(64)
                && self.cfg.ff_expert.is_multiple_of(64)
                && 2 * self.cfg.ff_expert <= h
                && self.cfg.n_expert_used.is_power_of_two()
                && sc.moe_group_tiles.is_some()
                && ik::sgemm_moe_name(layer.gate_up_exps.ty).is_some()
                && ik::sgemm_moe_name(layer.down_exps.ty).is_some();
            let share_gate = sessions
                && !has_mlx_moe
                && cfg!(target_os = "linux")
                && matches!(layer.gate_up_exps.ty, GgmlType::Nvfp4 | GgmlType::Q8_0);
            let gate_grid =
                ik::GateGrid::new(layer.gate_up_exps.ty, self.cfg.ff_expert, sessions);
            let fused_router_bucket = (!sessions || share_gate)
                && !has_mlx_moe
                && moe_rows_fuse_router(rows, layer.slot_of.is_some())
                && !use_moe_mu
                && self.cfg.n_expert <= 256
                && self.cfg.n_expert_used <= 16;

            linear_bx(
                ctx,
                cp,
                &layer.router,
                &sc.ffn_normed,
                sc.xb.as_ref(),
                &sc.router_logits,
                rows,
            )?;
            cp.memory_barrier()?;
            let (route_ids, delay) = if defer_routes {
                (&sc.decode_routes[visit_idx], self.decode_delays[visit_idx])
            } else {
                (&sc.exp_ids, 0)
            };
            if fused_router_bucket {
                let gx_down = ik::down_m4_groups(layer.down_exps.ty, h);
                ik::router_bucket_ex(
                    ctx,
                    cp,
                    &sc.router_logits,
                    layer.exp_probs_b.as_ref(),
                    &sc.exp_ids,
                    &sc.exp_w,
                    &sc.sorted_rk,
                    &sc.moe_tiles,
                    &sc.moe_n_tiles,
                    rows,
                    self.cfg.n_expert,
                    self.cfg.n_expert_used,
                    self.cfg.route_scale,
                    Some((gate_grid.groups, gx_down)),
                )?;
                cp.memory_barrier_indirect()?;
            } else {
                ik::router(
                    ctx,
                    cp,
                    &sc.router_logits,
                    layer.exp_probs_b.as_ref(),
                    route_ids,
                    &sc.exp_w,
                    rows,
                    self.cfg.n_expert,
                    self.cfg.n_expert_used,
                    self.cfg.route_scale,
                )?;
                cp.memory_barrier()?;
                if let Some(cache) = &self.expert_cache
                    && layer.slot_of.is_some()
                {
                    let link = cache.link();
                    if !defer_routes || waits_alone(&self.decode_delays, visit_idx) {
                        let request = link.encode_request(cp, ip, route_ids, rows_k)?;
                        link.encode_request_wait(cp, request)?;
                    } else {
                        let seq = link.enqueue_after(ip, route_ids, rows_k, delay);
                        cp.on_abandon(link.canceller(seq));
                        if delay == 0 {
                            cp.signal_event(&link.routed, seq)?;
                            cp.wait_event(&link.ready, seq)?;
                        }
                    }
                }
            }

            let fuse_decode_sconv4 =
                (rows == 1 || sessions) && self.cfg.sconv_l_cache == 4 && tr.is_none();
            let use_scalar_moe = sessions
                || rows == 1
                || (layer.slot_of.is_some() && !use_moe_mu && !use_moe_sgemm);
            let max_tiles = rows_k.min((rows_k + 7 * self.cfg.n_expert) / 8);
            let grouped_gate = || {
                gate_grid.encode(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    &layer.gate_up_exps,
                    &sc.sorted_rk,
                    &sc.moe_tiles,
                    &sc.moe_n_tiles,
                    fused_router_bucket.then_some(16),
                    layer.gate_up_scale.as_ref(),
                    &sc.situ_out,
                    max_tiles,
                    self.cfg.n_expert_used,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )
            };
            if use_scalar_moe {
                let (exp_for_weights, gu_scale_arg, dn_scale_arg, per_rk_scale) =
                    if let Some(slot_of) = &layer.slot_of {
                        let (Some(moe_slots), Some(gu_rk), Some(dn_rk)) =
                            (&sc.moe_slots, &sc.moe_gu_scale_rk, &sc.moe_dn_scale_rk)
                        else {
                            bail!(
                                "inkling2: expert cache attached without slotted MoE scratch buffers"
                            );
                        };
                        ik::moe_remap_slots_scales(
                            ctx,
                            cp,
                            route_ids,
                            slot_of,
                            layer.gate_up_scale.as_ref(),
                            layer.down_scale.as_ref(),
                            moe_slots,
                            gu_rk,
                            dn_rk,
                            rows_k,
                        )?;
                        cp.memory_barrier()?;
                        (
                            moe_slots,
                            layer.gate_up_scale.as_ref().map(|_| gu_rk),
                            layer.down_scale.as_ref().map(|_| dn_rk),
                            true,
                        )
                    } else {
                        (
                            &sc.exp_ids,
                            layer.gate_up_scale.as_ref(),
                            layer.down_scale.as_ref(),
                            false,
                        )
                    };
                if fused_router_bucket {
                    grouped_gate()?;
                } else {
                    ik::moe_gate_up_situ_ex(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &layer.gate_up_exps,
                        exp_for_weights,
                        gu_scale_arg,
                        per_rk_scale,
                        &sc.situ_out,
                        rows_k,
                        self.cfg.ff_expert,
                        self.cfg.n_expert_used,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                    )?;
                }
                cp.memory_barrier()?;
                if fuse_decode_sconv4 {
                    ik::moe_down_rows(
                        ctx,
                        cp,
                        &sc.situ_out,
                        &layer.down_exps,
                        exp_for_weights,
                        &sc.exp_w,
                        dn_scale_arg,
                        per_rk_scale,
                        &sc.cur,
                        Some((
                            &layer.ffn_post_conv,
                            &histories(|c| &c.ffn_hist)[..owners],
                            &sc.ffn_inp,
                        )),
                        rows,
                        self.cfg.n_expert_used,
                        h,
                    )?;
                    cp.memory_barrier()?;
                } else {
                    ik::moe_down_sum_sconv4_ex(
                        ctx,
                        cp,
                        &sc.situ_out,
                        &layer.down_exps,
                        exp_for_weights,
                        &sc.exp_w,
                        dn_scale_arg,
                        per_rk_scale,
                        &sc.moe_out,
                        None,
                        rows,
                        self.cfg.n_expert_used,
                        h,
                    )?;
                }
            } else if use_moe_mu
                && let (Some(xb), Some(mid_bf16), Some(gtiles)) = (
                    sc.xb.as_ref(),
                    sc.moe_mid_bf16.as_ref(),
                    sc.moe_group_tiles.as_ref(),
                )
            {
                let slot_arg = layer.slot_of.as_ref().map(|t| (t, layer.n_slots));
                let use_moe_i8 = ik::moe_grouped_mu_i8_supported(
                    ctx,
                    &layer.gate_up_exps,
                    &layer.down_exps,
                    layer.gate_up_scale.as_ref(),
                    layer.down_scale.as_ref(),
                    slot_arg,
                    rows,
                    h,
                    self.cfg.ff_expert,
                    self.cfg.n_expert_used,
                ) && ik::moe_i8_act_bytes(rows, h)
                    .is_some_and(|need| xb.byte_len() >= need)
                    && ik::moe_i8_act_bytes(rows_k, self.cfg.ff_expert)
                        .is_some_and(|need| mid_bf16.byte_len() >= need);
                if use_moe_i8 {
                    ik::moe_grouped_mu_i8_slotted(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        xb,
                        &layer.gate_up_exps,
                        layer.gate_up_scale.as_ref(),
                        &layer.down_exps,
                        layer.down_scale.as_ref(),
                        &sc.exp_ids,
                        &sc.exp_w,
                        &sc.sorted_rk,
                        gtiles,
                        &sc.moe_n_tiles,
                        mid_bf16,
                        &sc.down_out,
                        &sc.moe_out,
                        slot_arg,
                        rows,
                        h,
                        self.cfg.ff_expert,
                        self.cfg.n_expert,
                        self.cfg.n_expert_used,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                    )?;
                } else {
                    ik::moe_grouped_mu_slotted(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        xb,
                        &layer.gate_up_exps,
                        layer.gate_up_scale.as_ref(),
                        &layer.down_exps,
                        layer.down_scale.as_ref(),
                        &sc.exp_ids,
                        &sc.exp_w,
                        &sc.sorted_rk,
                        gtiles,
                        &sc.moe_n_tiles,
                        mid_bf16,
                        &sc.down_out,
                        &sc.moe_out,
                        slot_arg,
                        rows,
                        h,
                        self.cfg.ff_expert,
                        self.cfg.n_expert,
                        self.cfg.n_expert_used,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                        None,
                    )?;
                }
            } else if use_moe_sgemm && let Some(gtiles) = sc.moe_group_tiles.as_ref() {
                let slot_arg = layer.slot_of.as_ref().map(|t| (t, layer.n_slots));
                ik::moe_grouped_sgemm_slotted(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    &layer.gate_up_exps,
                    layer.gate_up_scale.as_ref(),
                    &layer.down_exps,
                    layer.down_scale.as_ref(),
                    &sc.exp_ids,
                    &sc.exp_w,
                    &sc.sorted_rk,
                    gtiles,
                    &sc.moe_n_tiles,
                    &sc.situ_out,
                    &sc.down_out,
                    &sc.moe_out,
                    slot_arg,
                    rows,
                    h,
                    self.cfg.ff_expert,
                    self.cfg.n_expert,
                    self.cfg.n_expert_used,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )?;
            } else {
                if !fused_router_bucket {
                    ik::moe_bucket(
                        ctx,
                        cp,
                        &sc.exp_ids,
                        &sc.sorted_rk,
                        &sc.moe_tiles,
                        &sc.moe_n_tiles,
                        rows_k,
                        self.cfg.n_expert,
                    )?;
                    cp.memory_barrier()?;
                }
                grouped_gate()?;
                cp.memory_barrier()?;
                ik::moe_down_m4_ex(
                    ctx,
                    cp,
                    &sc.situ_out,
                    &layer.down_exps,
                    &sc.sorted_rk,
                    &sc.moe_tiles,
                    &sc.moe_n_tiles,
                    fused_router_bucket.then_some(32),
                    &sc.down_out,
                    max_tiles,
                    h,
                )?;
                cp.memory_barrier()?;
                if !parallel_sconv {
                    ik::moe_sum_sconv(
                        ctx,
                        cp,
                        &sc.down_out,
                        &sc.exp_ids,
                        &sc.exp_w,
                        layer.down_scale.as_ref(),
                        &layer.ffn_post_conv,
                        &slot_cache.ffn_hist,
                        &sc.cur,
                        tr.map(|t| &t[3]),
                        Some(&sc.ffn_inp),
                        rows,
                        self.cfg.n_expert_used,
                        h,
                        self.cfg.sconv_l_cache,
                    )?;
                    cp.memory_barrier()?;
                } else {
                    ik::moe_sum(
                        ctx,
                        cp,
                        &sc.down_out,
                        &sc.exp_ids,
                        &sc.exp_w,
                        layer.down_scale.as_ref(),
                        &sc.moe_out,
                        rows,
                        self.cfg.n_expert_used,
                        h,
                    )?;
                    cp.memory_barrier()?;
                }
            }

            let skip_ffn_sconv = fuse_decode_sconv4
                || (!use_scalar_moe
                    && rows >= 2
                    && !use_moe_mu
                    && !use_moe_sgemm
                    && !parallel_sconv);
            if !skip_ffn_sconv {
                if use_scalar_moe || use_moe_mu || use_moe_sgemm {
                    cp.memory_barrier()?;
                }
                if parallel_sconv {
                    ik::short_conv_prefill(
                        ctx,
                        cp,
                        &sc.moe_out,
                        &layer.ffn_post_conv,
                        None,
                        &slot_cache.ffn_hist,
                        &sc.cur,
                        Some(&sc.ffn_inp),
                        rows,
                        h,
                        self.cfg.sconv_l_cache,
                        0,
                    )?;
                    cp.memory_barrier()?;
                    ik::short_conv_hist_update(
                        ctx,
                        cp,
                        &sc.moe_out,
                        &slot_cache.ffn_hist,
                        rows,
                        h,
                        hist_len,
                    )?;
                } else {
                    for run in &layout.runs {
                        let residual = run.packed(&sc.ffn_inp, h)?;
                        ik::short_conv_fused(
                            ctx,
                            cp,
                            &*run.packed(&sc.moe_out, h)?,
                            &layer.ffn_post_conv,
                            None,
                            &run.state.slots[slot].ffn_hist,
                            &*run.packed(&sc.cur, h)?,
                            tr.map(|t| &t[3]),
                            Some(&residual),
                            run.len,
                            h,
                            self.cfg.sconv_l_cache,
                            0,
                        )?;
                    }
                    cp.memory_barrier()?;
                }
            }
            if gated && fp.is_owned() {
                fp.commit_and_begin(ctx, true, || {})?;
            }
        }

        let cp = fp.as_pass();
        let compute_logits = logits_mode != Logits::None;
        let df_final_tap = match (&self.dflash2, dflash2_aux) {
            (Some(df), Some(_)) => {
                df.config.target_layer_ids.iter().position(|&l| l == self.cfg.n_visits)
            }
            _ => None,
        };
        let need_final_norm = compute_logits
            || (capture_dspark && target_layers.contains(&self.cfg.n_visits))
            || df_final_tap.is_some();
        if need_final_norm {
            let (off, n_states) = sc.output_ptrs;
            let ptrs = sc.ptrs_table.view(off, &[32])?;
            ik::attn_res_mix_fused(
                ctx,
                cp,
                &ptrs,
                &self.output_res_query,
                &sc.ffn_normed,
                None,
                Some(&self.output_norm),
                rows,
                h,
                n_states,
                1,
                1e-6,
                self.cfg.rms_eps,
            )?;
            let cap_final = (capture_dspark
                && target_layers.contains(&self.cfg.n_visits)
                && sc.dspark_cap.is_some())
                || df_final_tap.is_some();
            if cap_final || compute_logits {
                cp.memory_barrier()?;
            }
            if capture_dspark
                && let Some(cap_buf) = &sc.dspark_cap
                && let Some(ti) =
                    target_layers.iter().position(|&l| l == self.cfg.n_visits)
            {
                let dst = cap_buf.view(ti * sc.max_rows * h, &[rows, h])?;
                ik::copy_f32(ctx, cp, &sc.ffn_normed, &dst, row_elems)?;
            }
            if let (Some(tap), Some(df), Some((dst_aux, skip, count))) =
                (df_final_tap, &self.dflash2, dflash2_aux)
            {
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    dst_aux,
                    h,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                if !compute_logits {
                    cp.level_barrier(&[dst_aux])?;
                }
            }
            if compute_logits {
                let (count, raw, logits) = match logits_mode {
                    Logits::All if sessions => {
                        (rows, &sc.logits_raw, &core.batch_logits)
                    }
                    Logits::All if verify_mode => {
                        let vs = sc.verify.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("verify logits requested without scratch")
                        })?;
                        (rows, &vs.logits_raw, &vs.logits)
                    }
                    Logits::All => {
                        if let Some(vs) =
                            sc.verify.as_ref().filter(|v| rows <= v.max_rows)
                        {
                            (rows, &vs.logits_raw, out_logits.unwrap_or(&vs.logits))
                        } else {
                            ensure!(
                                rows <= sc.logits_raw.shape()[0],
                                "Logits::All rows {rows} exceeds logits_raw capacity {}",
                                sc.logits_raw.shape()[0]
                            );
                            (
                                rows,
                                &sc.logits_raw,
                                out_logits.unwrap_or(&core.batch_logits),
                            )
                        }
                    }
                    Logits::Last => {
                        (1, &sc.logits_raw, out_logits.unwrap_or(&core.logits))
                    }
                    Logits::None => unreachable!(),
                };
                let input = sc.ffn_normed.view((rows - count) * h, &[count, h])?;
                if ctx.matrix_units()
                    && self.output.ty == GgmlType::Bf16
                    && self.output.cols.is_multiple_of(64)
                    && count <= 16
                    && let Some(xb) = &sc.xb
                {
                    let xb_rows = xb.view(0, &[count, h])?;
                    k::to_bf16(ctx, cp, &input, &xb_rows, count * h)?;
                    cp.memory_barrier()?;
                    k::gemv_cmat_bf16_sets(
                        ctx,
                        cp,
                        &[(&self.output, raw)],
                        &xb_rows,
                        count,
                    )?;
                    crate::lora::apply_lora_qweight_sets(
                        ctx,
                        cp,
                        &[(&self.output, raw)],
                        &xb_rows,
                        count,
                    )?;
                } else {
                    linear_bx(
                        ctx,
                        cp,
                        &self.output,
                        &input,
                        sc.xb.as_ref(),
                        raw,
                        count,
                    )?;
                }
                cp.memory_barrier()?;
                ik::softcap(
                    ctx,
                    cp,
                    raw,
                    logits,
                    count,
                    self.cfg.vocab_padded,
                    self.cfg.vocab_unpadded,
                    self.cfg.final_logit_softcapping,
                )?;
            }
        }

        Ok(())
    }
}
