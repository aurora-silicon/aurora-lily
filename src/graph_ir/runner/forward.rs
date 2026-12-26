//! Forward execution, linear/MoE/GDN block dispatch, ANE ring helpers,
//! and logit projection for [`LoadedGraph`].

use super::*;

impl LoadedGraph {
    /// Runs a single chunk (`1..=exec.max_m()` tokens) against caller-owned KV
    /// caches and execution scratch, committing and waiting before returning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        tokens: &[u32],
        need_logits: bool,
    ) -> Result<()> {
        let mut pass = None;
        let mut pending = std::collections::VecDeque::new();
        self.forward_chunk_pass(
            ctx,
            state,
            exec,
            logits_buf,
            tokens,
            need_logits,
            &mut pass,
            Some(&mut pending),
        )?;
        flush_pass(&mut pass)?;
        for p in pending {
            p.wait()?;
        }
        Ok(())
    }

    /// Encodes a single chunk (`1..=exec.max_m()` tokens) into one reusable
    /// concurrent [`ComputePass`] (or pipelined 4-layer passes when `pending`
    /// is supplied for a fully GPU-resident prefill chunk), delegating to
    /// [`Self::forward_layout_pass`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut UnifiedState,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        tokens: &[u32],
        need_logits: bool,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
    ) -> Result<()> {
        let runs = [SessionRun { state: &*state, pos: state.pos(), len: tokens.len() }];
        let mode = if need_logits { LogitsMode::Last } else { LogitsMode::None };
        self.forward_layout_pass(
            ctx,
            pass,
            pending,
            &runs,
            exec,
            None,
            Some(tokens),
            logits_buf,
            mode,
        )?;
        state.advance(tokens.len());
        Ok(())
    }

    /// Encodes one packed batch of session runs (`1..=exec.max_m()` total rows)
    /// into one reusable concurrent [`ComputePass`], borrowing `exec` immutably.
    /// When `pending` is `Some` for a single-run GPU-resident prefill chunk
    /// (`m > MAX_BATCH_ROWS`), commits a pass every 4 layers (up to 2 in flight)
    /// so CPU encode overlaps GPU execution, leaving the final layers, norm,
    /// and `lm_head` in `pass`.
    ///
    /// Dense ops, fused Residual+RMSNorm ops, and GDN/attention projections run
    /// once across all packed rows while RoPE, KV scatter/SDPA, and recurrent
    /// GDN updates run per session slice against each run's disjoint state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layout_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
    ) -> Result<()> {
        self.forward_layout_pass_with_spec(
            ctx,
            pass,
            pending,
            runs,
            exec,
            tokens_gpu,
            tokens_host,
            logits_buf,
            logits_mode,
            None,
            None,
            None,
        )
    }

    /// Generalized [`Self::forward_layout_pass`] with optional GDN rollback
    /// snapshot row, DFlash2 auxiliary tap capture, and tiled-GDN replay
    /// capture buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layout_pass_with_spec<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
        snap_row: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        gdn_replay: Option<&GdnReplayScratch>,
    ) -> Result<()> {
        self.forward_layout_pass_inner(
            ctx,
            pass,
            pending,
            runs,
            exec,
            tokens_gpu,
            tokens_host,
            logits_buf,
            logits_mode,
            snap_row,
            dflash2_aux,
            gdn_replay,
            None,
        )
    }

    /// [`Self::forward_layout_pass_with_spec`] that also captures the normed
    /// final trunk hidden rows (`[m, h]` BF16) into `mtp_hidden_out` for
    /// companion MTP catch-up and batch prefix updates.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layout_pass_with_mtp<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
        snap_row: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        gdn_replay: Option<&GdnReplayScratch>,
        mtp_hidden_out: Option<&Tensor>,
    ) -> Result<()> {
        self.forward_layout_pass_inner(
            ctx,
            pass,
            pending,
            runs,
            exec,
            tokens_gpu,
            tokens_host,
            logits_buf,
            logits_mode,
            snap_row,
            dflash2_aux,
            gdn_replay,
            mtp_hidden_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_layout_pass_inner<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        mut pending: Option<
            &mut std::collections::VecDeque<crate::metal::PendingPass<'a>>,
        >,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        tokens_gpu: Option<&Tensor>,
        tokens_host: Option<&[u32]>,
        logits_buf: &Tensor,
        logits_mode: LogitsMode,
        snap_row: Option<usize>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
        gdn_replay: Option<&GdnReplayScratch>,
        mtp_hidden_out: Option<&Tensor>,
    ) -> Result<()> {
        ensure!(!runs.is_empty(), "forward_layout_pass requires at least one run");
        let mut m = 0usize;
        let expected_slots = self.kv_shapes.len() + self.gdn_shapes.len();
        for run in runs {
            ensure!(run.len >= 1, "session run len must be >= 1");
            ensure!(
                run.state.slots().len() == expected_slots,
                "state slot count {} != graph {expected_slots}",
                run.state.slots().len()
            );
            m = m.checked_add(run.len).context("packed batch row count overflow")?;
        }
        ensure!(
            m > 0 && m <= exec.max_m,
            "packed row count {m} out of 1..={}",
            exec.max_m
        );
        ensure!(
            tokens_gpu.is_some() ^ tokens_host.is_some(),
            "provide exactly one of tokens_gpu or tokens_host"
        );
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        if let Some(ids_gpu) = tokens_gpu {
            ensure!(
                ids_gpu.dtype() == DType::U32 && ids_gpu.numel() >= m,
                "tokens_gpu must be U32 with at least {m} elements"
            );
        }
        if let Some(ids_host) = tokens_host {
            ensure!(
                ids_host.len() == m,
                "tokens_host len {} != packed rows {m}",
                ids_host.len()
            );
            for &tok in ids_host {
                ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
            }
        }
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::Last => {
                ensure!(
                    logits_buf.numel() >= vocab,
                    "logits_buf numel {} < vocab {vocab}",
                    logits_buf.numel()
                );
            }
            LogitsMode::All => {
                ensure!(
                    m <= MAX_BATCH_ROWS,
                    "LogitsMode::All row count {m} exceeds MAX_BATCH_ROWS {MAX_BATCH_ROWS}"
                );
                ensure!(
                    logits_buf.numel() >= m.saturating_mul(vocab),
                    "logits_buf numel {} < {m} * {vocab}",
                    logits_buf.numel()
                );
            }
        }

        let mut pool = exec.acts.state();

        // 1. Token embedding lookup -> activation "x" [m, h].
        let x_init = pool.alloc_out("x", h, m, &[])?;
        match (tokens_gpu, tokens_host) {
            (Some(ids_gpu), None) => match &self.embed {
                EmbedTable::Bf16(table) => {
                    let ids = ids_gpu.view(0, &[m])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::gather_rows_bf16(ctx, p, table, &ids, &x_init)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => {
                    let ids = ids_gpu.view(0, &[m])?;
                    let p = open_pass(ctx, pass)?;
                    quant::gather_rows_quant(ctx, p, qw, &ids, &x_init)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                    let ids = ids_gpu.view(0, &[m])?;
                    let p = open_pass(ctx, pass)?;
                    qwen_gguf::embed_bf16(ctx, p, q, &ids, &x_init, m)?;
                    p.memory_barrier()?;
                }
                EmbedTable::Affine(qw) => {
                    flush_pass_and_pending(pass, &mut pending)?;
                    let host_ids = ids_gpu.to_u32()?;
                    embed_affine_host(qw, &host_ids[..m], h, &x_init)?;
                }
                EmbedTable::Gguf(q) => {
                    flush_pass_and_pending(pass, &mut pending)?;
                    let host_ids = ids_gpu.to_u32()?;
                    embed_gguf_host(q, &host_ids[..m], h, &x_init)?;
                }
            },
            (None, Some(tokens)) => {
                // Ensure no prior GPU work touches scratch buffers before host writes.
                flush_pass_and_pending(pass, &mut pending)?;
                match &self.embed {
                    EmbedTable::Bf16(table) => {
                        let ids = exec.ids_buf.view(0, &[m])?;
                        ids.write_bytes(bytemuck::cast_slice(tokens))?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::gather_rows_bf16(ctx, p, table, &ids, &x_init)?;
                        p.memory_barrier()?;
                    }
                    EmbedTable::Affine(qw) => {
                        embed_affine_host(qw, tokens, h, &x_init)?;
                    }
                    EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                        let ids = exec.ids_buf.view(0, &[m])?;
                        ids.write_bytes(bytemuck::cast_slice(tokens))?;
                        let p = open_pass(ctx, pass)?;
                        qwen_gguf::embed_bf16(ctx, p, q, &ids, &x_init, m)?;
                        p.memory_barrier()?;
                    }
                    EmbedTable::Gguf(q) => {
                        embed_gguf_host(q, tokens, h, &x_init)?;
                    }
                }
            }
            _ => bail!("invalid token input combination"),
        }
        if let Some(s) = self.spec.embeddings.embed_scale
            && s != 1.0
        {
            let scaled = pool.alloc_out("x", h, m, &["x"])?;
            let p = open_pass(ctx, pass)?;
            elementwise::scale_bf16(ctx, p, &x_init, &scaled, s)?;
            p.memory_barrier()?;
        }

        let scratch_bytes = exec.dequant_scratch.byte_len();
        let f32_scratch_elems = exec.f32_gemm_scratch.numel();
        let is_short = m <= MAX_BATCH_ROWS;
        #[cfg(target_os = "linux")]
        if is_short && let Some(p) = pass.as_ref() {
            p.set_short();
        }
        #[cfg(target_os = "linux")]
        let ane_active = self.ane_ffn.as_ref().filter(|a| {
            runs.len() == 1
                && logits_mode != LogitsMode::All
                && snap_row.is_none()
                && m >= a.min_rows
                && m <= a.chunk_m
                && exec.ane.is_some()
        });
        #[cfg(target_os = "linux")]
        let mut ane_ring = AneRingGuard(ane_active.map(|_| {
            crate::ane_ffn::PendingRing::new(crate::ane_ffn::DEFAULT_PENDING_RING)
        }));
        let pipeline_every: usize = if pending.is_some()
            && m > MAX_BATCH_ROWS
            && tokens_gpu.is_none()
            && runs.len() == 1
            && {
                #[cfg(target_os = "linux")]
                let no_ane = ane_active.is_none();
                #[cfg(not(target_os = "linux"))]
                let no_ane = true;
                no_ane
            }
            && self.layers_fully_gpu_for_prefill(
                ctx,
                &exec.final_norm_out,
                m,
                scratch_bytes,
                f32_scratch_elems,
            ) {
            4
        } else {
            if let Some(q) = pending.as_deref_mut() {
                while let Some(p) = q.pop_front() {
                    p.wait()?;
                }
            }
            0
        };
        let mut skip_first_norm = false;
        let mut final_norm_done = false;
        let final_norm_w_bias =
            if self.spec.embeddings.final_norm_zero_centered { 1.0 } else { 0.0 };

        // 2. Execute each layer in schedule order, fusing Residual Add + RMSNorm
        //    (intra-layer, cross-layer, and into the model's final norm).
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mut op_idx = 0usize;
            while op_idx < layer.ops.len() {
                if op_idx == 0 && skip_first_norm {
                    skip_first_norm = false;
                    op_idx += 1;
                    continue;
                }
                #[cfg(target_os = "linux")]
                if let Some(ane) = ane_active
                    && ane.has_layer(layer_idx)
                    && let Some(ane_sc) = exec.ane.as_ref()
                    && let Some(ffn) = match_dense_ffn_at(&layer.ops, op_idx)
                {
                    let inp_bf = pool.get(ffn.inp_name, m)?;
                    let xn_f32 = ane_sc.xn_f32.view(0, &[m, h])?;
                    let sout_f32 = ane_sc.sout_f32.view(0, &[m, h])?;
                    let chan_slice = if ane.i_gpu > 0
                        && let Some(gs) =
                            self.ane_gpu_ffn.get(layer_idx).and_then(|o| o.as_ref())
                        && let (Some(sg_b), Some(su_b), Some(sa_b), Some(so_b)) = (
                            &ane_sc.split_g,
                            &ane_sc.split_u,
                            &ane_sc.split_act,
                            &ane_sc.split_out_bf16,
                        ) {
                        Some((gs, sg_b, su_b, sa_b, so_b))
                    } else {
                        None
                    };
                    let token_split_rows = if chan_slice.is_some() {
                        m
                    } else {
                        ane.token_split_ane_rows(m)
                    };
                    let gpu_tail_ok = chan_slice.is_none()
                        && ane.i_gpu == 0
                        && token_split_rows < m
                        && dense_ffn_token_split_gpu_ok(
                            ctx,
                            &ffn,
                            &inp_bf,
                            m - token_split_rows,
                            scratch_bytes,
                            f32_scratch_elems,
                        );
                    let dispatch = plan_dense_ffn_ane_dispatch(
                        ane.i_gpu,
                        chan_slice.is_some(),
                        m,
                        token_split_rows,
                        gpu_tail_ok,
                    );
                    let (out_bf, next_pass, cast_rows) = match dispatch {
                        DenseFfnAneDispatch::ChannelSplit => {
                            let (gs, sg_b, su_b, sa_b, so_b) =
                                chan_slice.context("ANE FFN missing channel slice")?;
                            let out_bf =
                                pool.alloc_out(ffn.out_name, h, m, &[ffn.inp_name])?;
                            {
                                let p = open_pass(ctx, pass)?;
                                crate::kernels::dflash2::cast_bf16_to_f32(
                                    ctx,
                                    p,
                                    &inp_bf,
                                    &xn_f32,
                                    m * h,
                                )?;
                                p.memory_barrier()?;
                            }
                            let owned_pass =
                                pass.take().context("ANE FFN missing pass")?;
                            let ring =
                                ane_ring.0.as_mut().context("ANE FFN missing ring")?;
                            let i_gpu = gs.i_gpu;
                            let sg = sg_b.view(0, &[m, i_gpu])?;
                            let su = su_b.view(0, &[m, i_gpu])?;
                            let sa = sa_b.view(0, &[m, i_gpu])?;
                            let so = so_b.view(0, &[m, h])?;
                            let next_pass = ane.run_ffn_layer_split(
                                ctx,
                                owned_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &xn_f32,
                                &sout_f32,
                                m,
                                |p| {
                                    let g_route = dispatch_qweight(
                                        ctx,
                                        p,
                                        &gs.gate,
                                        &inp_bf,
                                        &sg,
                                        m,
                                        &exec.dequant_scratch,
                                        &exec.f32_gemm_scratch,
                                    )?;
                                    if route_uses_dequant_scratch(g_route)
                                        || route_uses_f32_scratch(g_route)
                                    {
                                        p.level_barrier(&[
                                            &sg,
                                            &exec.f32_gemm_scratch,
                                        ])?;
                                    }
                                    dispatch_qweight(
                                        ctx,
                                        p,
                                        &gs.up,
                                        &inp_bf,
                                        &su,
                                        m,
                                        &exec.dequant_scratch,
                                        &exec.f32_gemm_scratch,
                                    )?;
                                    p.memory_barrier()?;
                                    elementwise::silu_mul_bf16(ctx, p, &sg, &su, &sa)?;
                                    p.memory_barrier()?;
                                    dispatch_qweight(
                                        ctx,
                                        p,
                                        &gs.down,
                                        &sa,
                                        &so,
                                        m,
                                        &exec.dequant_scratch,
                                        &exec.f32_gemm_scratch,
                                    )?;
                                    p.memory_barrier()?;
                                    crate::kernels::dflash2::cast_bf16_to_f32(
                                        ctx,
                                        p,
                                        &so,
                                        &sout_f32,
                                        m * h,
                                    )?;
                                    p.memory_barrier()
                                },
                            )?;
                            (out_bf, next_pass, m)
                        }
                        DenseFfnAneDispatch::TokenSplit { ane_rows } => {
                            let ff_w = ffn.gate_weight.rows;
                            let gate_buf = pool.alloc_out(
                                ffn.gate_name,
                                ff_w,
                                m,
                                &[ffn.inp_name],
                            )?;
                            let up_buf = pool.alloc_out(
                                ffn.up_name,
                                ff_w,
                                m,
                                &[ffn.inp_name, ffn.gate_name],
                            )?;
                            let act_buf = pool.alloc_out(
                                ffn.act_name,
                                ff_w,
                                m,
                                &[ffn.inp_name, ffn.gate_name, ffn.up_name],
                            )?;
                            let out_bf = pool.alloc_out(
                                ffn.out_name,
                                h,
                                m,
                                &[
                                    ffn.inp_name,
                                    ffn.gate_name,
                                    ffn.up_name,
                                    ffn.act_name,
                                ],
                            )?;
                            if ane_rows > 0 {
                                let p = open_pass(ctx, pass)?;
                                let inp_ane = inp_bf.view(0, &[ane_rows, h])?;
                                let xn_ane = xn_f32.view(0, &[ane_rows, h])?;
                                crate::kernels::dflash2::cast_bf16_to_f32(
                                    ctx,
                                    p,
                                    &inp_ane,
                                    &xn_ane,
                                    ane_rows * h,
                                )?;
                                p.memory_barrier()?;
                            } else {
                                let _ = open_pass(ctx, pass)?;
                            }
                            let owned_pass =
                                pass.take().context("ANE FFN missing pass")?;
                            let ring =
                                ane_ring.0.as_mut().context("ANE FFN missing ring")?;
                            let next_pass = ane.run_ffn_layer_token_split(
                                ctx,
                                owned_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &xn_f32,
                                &sout_f32,
                                m,
                                |p, row_start, row_count| {
                                    let x_sl =
                                        inp_bf.view(row_start * h, &[row_count, h])?;
                                    let g_sl = gate_buf
                                        .view(row_start * ff_w, &[row_count, ff_w])?;
                                    let u_sl = up_buf
                                        .view(row_start * ff_w, &[row_count, ff_w])?;
                                    let a_sl = act_buf
                                        .view(row_start * ff_w, &[row_count, ff_w])?;
                                    let o_sl =
                                        out_bf.view(row_start * h, &[row_count, h])?;
                                    let g_route = dispatch_qweight(
                                        ctx,
                                        p,
                                        ffn.gate_weight,
                                        &x_sl,
                                        &g_sl,
                                        row_count,
                                        &exec.dequant_scratch,
                                        &exec.f32_gemm_scratch,
                                    )?;
                                    if route_uses_dequant_scratch(g_route)
                                        || route_uses_f32_scratch(g_route)
                                    {
                                        p.level_barrier(&[
                                            &g_sl,
                                            &exec.f32_gemm_scratch,
                                        ])?;
                                    }
                                    dispatch_qweight(
                                        ctx,
                                        p,
                                        ffn.up_weight,
                                        &x_sl,
                                        &u_sl,
                                        row_count,
                                        &exec.dequant_scratch,
                                        &exec.f32_gemm_scratch,
                                    )?;
                                    p.memory_barrier()?;
                                    elementwise::silu_mul_bf16(
                                        ctx, p, &g_sl, &u_sl, &a_sl,
                                    )?;
                                    p.memory_barrier()?;
                                    dispatch_qweight(
                                        ctx,
                                        p,
                                        ffn.down_weight,
                                        &a_sl,
                                        &o_sl,
                                        row_count,
                                        &exec.dequant_scratch,
                                        &exec.f32_gemm_scratch,
                                    )?;
                                    p.memory_barrier()
                                },
                            )?;
                            (out_bf, next_pass, ane_rows)
                        }
                        DenseFfnAneDispatch::FullAne => {
                            let out_bf =
                                pool.alloc_out(ffn.out_name, h, m, &[ffn.inp_name])?;
                            {
                                let p = open_pass(ctx, pass)?;
                                crate::kernels::dflash2::cast_bf16_to_f32(
                                    ctx,
                                    p,
                                    &inp_bf,
                                    &xn_f32,
                                    m * h,
                                )?;
                                p.memory_barrier()?;
                            }
                            let owned_pass =
                                pass.take().context("ANE FFN missing pass")?;
                            let ring =
                                ane_ring.0.as_mut().context("ANE FFN missing ring")?;
                            let next_pass = ane.run_ffn_layer(
                                ctx,
                                owned_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &xn_f32,
                                &sout_f32,
                                m,
                            )?;
                            (out_bf, next_pass, m)
                        }
                    };
                    if cast_rows > 0 {
                        let sout_ane = sout_f32.view(0, &[cast_rows, h])?;
                        let out_ane = out_bf.view(0, &[cast_rows, h])?;
                        elementwise::cast_f32_to_bf16(
                            ctx, &next_pass, &sout_ane, &out_ane,
                        )?;
                        next_pass.memory_barrier()?;
                    }
                    *pass = Some(next_pass);
                    op_idx += ffn.ops_consumed;
                    continue;
                }
                #[cfg(target_os = "linux")]
                if let Some(ane) = ane_active
                    && ane.has_mixer_in(layer_idx)
                    && m > MAX_BATCH_ROWS
                    && !self.spec.rope.traditional
                    && let Some(ane_sc) = exec.ane.as_ref()
                    && let (
                        Some((q_norm_f32, k_norm_f32)),
                        Some(qg_buf),
                        Some(k_buf),
                        Some(v_buf),
                        Some(y_buf),
                    ) = (
                        self.ane_attn_norms.get(layer_idx).and_then(|o| o.as_ref()),
                        ane_sc.attn_qg_f32.as_ref(),
                        ane_sc.attn_k_f32.as_ref(),
                        ane_sc.attn_v_f32.as_ref(),
                        ane_sc.attn_y_f32.as_ref(),
                    )
                    && let Some(m_attn) = match_dense_attn_at(&layer.ops, op_idx, h)
                {
                    let (nq, nkv, hd) =
                        (m_attn.num_q_heads, m_attn.num_kv_heads, m_attn.head_dim);
                    let q_w = nq * hd;
                    let qg_w = 2 * q_w;
                    let kv_w = nkv * hd;
                    if qg_buf.numel() >= m * qg_w
                        && k_buf.numel() >= m * kv_w
                        && v_buf.numel() >= m * kv_w
                        && y_buf.numel() >= m * q_w
                        && (self.kv_format == KvFormat::Bf16
                            || exec.kv_staging.as_ref().is_some_and(|[ks, _]| {
                                runs[0].pos + m <= ks.shape()[1]
                            }))
                    {
                        let inp_bf = pool.get(m_attn.inp_name, m)?;
                        let qb_t =
                            pool.alloc_out(m_attn.q_name, q_w, m, &[m_attn.inp_name])?;
                        let kb_t = pool.alloc_out(
                            m_attn.k_name,
                            kv_w,
                            m,
                            &[m_attn.inp_name, m_attn.q_name],
                        )?;
                        let vb_t = pool.alloc_out(
                            m_attn.v_name,
                            kv_w,
                            m,
                            &[m_attn.inp_name, m_attn.q_name, m_attn.k_name],
                        )?;
                        let attn_bf = pool.alloc_out(
                            m_attn.attn_out_name,
                            q_w,
                            m,
                            &[m_attn.q_name, m_attn.k_name, m_attn.v_name],
                        )?;
                        let o_bf = pool.alloc_out(
                            m_attn.o_out_name,
                            h,
                            m,
                            &[m_attn.attn_out_name],
                        )?;
                        let xn_f32 = ane_sc.xn_f32.view(0, &[m, h])?;
                        let qg_f32 = qg_buf.view(0, &[m, qg_w])?;
                        let k_f32 = k_buf.view(0, &[m, kv_w])?;
                        let v_f32 = v_buf.view(0, &[m, kv_w])?;
                        let y_f32 = y_buf.view(0, &[m, q_w])?;
                        let sout_f32 = ane_sc.sout_f32.view(0, &[m, h])?;
                        {
                            let p = open_pass(ctx, pass)?;
                            crate::kernels::dflash2::cast_bf16_to_f32(
                                ctx,
                                p,
                                &inp_bf,
                                &xn_f32,
                                m * h,
                            )?;
                            p.memory_barrier()?;
                        }
                        let owned_pass =
                            pass.take().context("ANE attn in missing pass")?;
                        let ring =
                            ane_ring.0.as_mut().context("ANE attn in missing ring")?;
                        let mid_pass = ane.run_mixer_in(
                            ctx,
                            owned_pass,
                            ring,
                            |c| c.begin_concurrent(),
                            layer_idx,
                            &xn_f32,
                            m,
                            &[
                                (&qg_f32, 0, qg_w),
                                (&k_f32, qg_w, kv_w),
                                (&v_f32, qg_w + kv_w, kv_w),
                            ],
                            |_| Ok(()),
                        )?;
                        let run = &runs[0];
                        let (kv_k, kv_v) = kv_slot(run.state, m_attn.kv_index)?;
                        qwen36::attn_prep(
                            ctx,
                            &mid_pass,
                            &qg_f32,
                            &k_f32,
                            &v_f32,
                            q_norm_f32,
                            k_norm_f32,
                            &qb_t,
                            &kb_t,
                            &vb_t,
                            m,
                            nq,
                            nkv,
                            run.pos,
                            m_attn.rot,
                            self.spec.rope.theta,
                            m_attn.eps,
                        )?;
                        mid_pass.memory_barrier()?;
                        let kb_v = kb_t.view(0, &[m, nkv, hd])?;
                        let vb_v = vb_t.view(0, &[m, nkv, hd])?;
                        attention::scatter_kv(ctx, &mid_pass, kv_k, &kb_v, run.pos)?;
                        attention::scatter_kv(ctx, &mid_pass, kv_v, &vb_v, run.pos)?;
                        mid_pass.memory_barrier()?;
                        let qb_v = qb_t.view(0, &[m, nq, hd])?;
                        let attn_v = attn_bf.view(0, &[m, nq, hd])?;
                        if kv_k.scales.is_some() {
                            let [ks, vs] = exec
                                .kv_staging
                                .as_ref()
                                .context("q4 ANE prefill missing kv_staging")?;
                            let cap = ks.shape()[1];
                            let ks_v = ks.view(0, &[nkv, cap, hd])?;
                            let vs_v = vs.view(0, &[nkv, cap, hd])?;
                            let total_len = run.pos + m;
                            attention::kv_dequant_q4(
                                ctx, &mid_pass, kv_k, &ks_v, total_len,
                            )?;
                            attention::kv_dequant_q4(
                                ctx, &mid_pass, kv_v, &vs_v, total_len,
                            )?;
                            mid_pass.memory_barrier()?;
                            attention::sdpa_prefill(
                                ctx,
                                &mid_pass,
                                &qb_v,
                                &ks_v,
                                &vs_v,
                                &attn_v,
                                run.pos,
                                m_attn.scale,
                            )?;
                        } else {
                            attention::sdpa_prefill(
                                ctx,
                                &mid_pass,
                                &qb_v,
                                &kv_k.values,
                                &kv_v.values,
                                &attn_v,
                                run.pos,
                                m_attn.scale,
                            )?;
                        }
                        mid_pass.memory_barrier()?;
                        qwen36::attn_gate(
                            ctx, &mid_pass, &attn_bf, &qg_f32, &y_f32, m, nq,
                        )?;
                        mid_pass.memory_barrier()?;
                        if ane.has_mixer_out(layer_idx) {
                            let out_pass = ane.run_mixer_out(
                                ctx,
                                mid_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &y_f32,
                                &sout_f32,
                                m,
                            )?;
                            elementwise::cast_f32_to_bf16(
                                ctx, &out_pass, &sout_f32, &o_bf,
                            )?;
                            out_pass.memory_barrier()?;
                            *pass = Some(out_pass);
                        } else {
                            elementwise::cast_f32_to_bf16(
                                ctx, &mid_pass, &y_f32, &attn_bf,
                            )?;
                            mid_pass.memory_barrier()?;
                            *pass = Some(mid_pass);
                            dispatch_linear_pass(
                                ctx,
                                pass,
                                m_attn.o_weight,
                                &attn_bf,
                                &o_bf,
                                m,
                                &exec.dequant_scratch,
                                &exec.f32_gemm_scratch,
                            )?;
                            open_pass(ctx, pass)?.memory_barrier()?;
                        }
                        op_idx += m_attn.ops_consumed;
                        continue;
                    }
                }
                if op_idx + 2 < layer.ops.len()
                    && let (
                        LoadedOp::SplitQGate {
                            input: qg_name,
                            q: sq_q,
                            gate: sq_gate,
                            num_q_heads: sq_nq,
                            head_dim: sq_hd,
                        },
                        LoadedOp::QkNorm {
                            q: qn_q,
                            k: qn_k,
                            q_weight,
                            k_weight,
                            head_dim: qn_hd,
                            num_q_heads: qn_nq,
                            num_kv_heads: qn_nkv,
                            eps,
                            w_bias,
                        },
                        LoadedOp::Rope {
                            q: rp_q,
                            k: rp_k,
                            head_dim: rp_hd,
                            num_q_heads: rp_nq,
                            num_kv_heads: rp_nkv,
                            rot,
                        },
                    ) = (
                        &layer.ops[op_idx],
                        &layer.ops[op_idx + 1],
                        &layer.ops[op_idx + 2],
                    )
                    && sq_q == qn_q
                    && qn_q == rp_q
                    && qn_k == rp_k
                    && sq_q != qn_k
                    && sq_gate != qn_k
                    && sq_q != sq_gate
                    && qg_name != qn_k
                    && qg_name != sq_q
                    && qg_name != sq_gate
                    && sq_nq == qn_nq
                    && qn_nq == rp_nq
                    && qn_nkv == rp_nkv
                    && *sq_hd == qwen36::HEAD_DIM
                    && *qn_hd == qwen36::HEAD_DIM
                    && *rp_hd == qwen36::HEAD_DIM
                    && !self.spec.rope.traditional
                    && *rot > 0
                    && *rot <= qwen36::HEAD_DIM
                    && rot.is_multiple_of(64)
                    && q_weight.dtype() == DType::BF16
                    && k_weight.dtype() == DType::BF16
                {
                    let q_stride = sq_nq * sq_hd;
                    let kv_stride = qn_nkv * qn_hd;
                    let qg_t = pool.get(qg_name, m)?;
                    let k_in_t = pool.get(qn_k, m)?;
                    let q_out_t =
                        pool.alloc_out(sq_q, q_stride, m, &[qg_name, qn_k])?;
                    let gate_out_t =
                        pool.alloc_out(sq_gate, q_stride, m, &[qg_name, qn_k, sq_q])?;
                    let k_out_t = pool.alloc_out(
                        qn_k,
                        kv_stride,
                        m,
                        &[qg_name, qn_k, sq_q, sq_gate],
                    )?;
                    let p = open_pass(ctx, pass)?;
                    let mut off = 0usize;
                    for run in runs {
                        let qg_r = qg_t
                            .view(off * 2 * q_stride, &[run.len, *sq_nq, 2 * *sq_hd])?;
                        let k_in_r = k_in_t
                            .view(off * kv_stride, &[run.len, *qn_nkv, *qn_hd])?;
                        let q_out_r =
                            q_out_t.view(off * q_stride, &[run.len, *sq_nq, *sq_hd])?;
                        let k_out_r = k_out_t
                            .view(off * kv_stride, &[run.len, *qn_nkv, *qn_hd])?;
                        let gate_out_r = gate_out_t
                            .view(off * q_stride, &[run.len, *sq_nq, *sq_hd])?;
                        qwen36::attn_prep_bf16(
                            ctx,
                            p,
                            &qg_r,
                            &k_in_r,
                            q_weight,
                            k_weight,
                            &q_out_r,
                            &k_out_r,
                            &gate_out_r,
                            run.len,
                            *sq_nq,
                            *qn_nkv,
                            run.pos,
                            *rot,
                            self.spec.rope.theta,
                            *eps,
                            *w_bias,
                        )?;
                        off += run.len;
                    }
                    p.memory_barrier()?;
                    op_idx += 3;
                    continue;
                }
                match &layer.ops[op_idx] {
                    LoadedOp::RmsNorm { input, output, weight, eps, w_bias } => {
                        let inp = pool.get(input, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(ctx, p, &inp, weight, &out, *eps, *w_bias)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::Linear { input, output, weight, bias } => {
                        #[cfg(target_os = "linux")]
                        if bias.is_none()
                            && op_idx > 0
                            && let Some(ane) = ane_active
                            && ane.has_mixer_out(layer_idx)
                            && !ane.has_mixer_in(layer_idx)
                            && let Some(ane_sc) = exec.ane.as_ref()
                            && let Some(attn_y_buf) = ane_sc.attn_y_f32.as_ref()
                            && let LoadedOp::GqaAttention {
                                output: ga_out,
                                num_q_heads,
                                head_dim,
                                ..
                            } = &layer.ops[op_idx - 1]
                            && input == ga_out
                            && weight.out_features() == h
                            && weight.in_features() == num_q_heads * head_dim
                            && attn_y_buf.numel() >= m * weight.in_features()
                        {
                            let inp_bf = pool.get(input, m)?;
                            let out_bf = pool.alloc_out(output, h, m, &[input])?;
                            let y_w = weight.in_features();
                            let y_f32 = attn_y_buf.view(0, &[m, y_w])?;
                            let sout_f32 = ane_sc.sout_f32.view(0, &[m, h])?;
                            {
                                let p = open_pass(ctx, pass)?;
                                crate::kernels::dflash2::cast_bf16_to_f32(
                                    ctx,
                                    p,
                                    &inp_bf,
                                    &y_f32,
                                    m * y_w,
                                )?;
                                p.memory_barrier()?;
                            }
                            let owned_pass =
                                pass.take().context("ANE attn out missing pass")?;
                            let ring = ane_ring
                                .0
                                .as_mut()
                                .context("ANE attn out missing ring")?;
                            let next_pass = ane.run_mixer_out(
                                ctx,
                                owned_pass,
                                ring,
                                |c| c.begin_concurrent(),
                                layer_idx,
                                &y_f32,
                                &sout_f32,
                                m,
                            )?;
                            elementwise::cast_f32_to_bf16(
                                ctx, &next_pass, &sout_f32, &out_bf,
                            )?;
                            next_pass.memory_barrier()?;
                            *pass = Some(next_pass);
                            op_idx += 1;
                            continue;
                        }
                        let inp = pool.get(input, m)?;
                        let out_f = weight.out_features();
                        let out = pool.alloc_out(output, out_f, m, &[input])?;
                        if linear_uses_gpu_for(
                            ctx,
                            weight,
                            &inp,
                            m,
                            out.dtype(),
                            scratch_bytes,
                            f32_scratch_elems,
                        ) {
                            let p = open_pass(ctx, pass)?;
                            dispatch_linear(
                                ctx,
                                p,
                                weight,
                                &inp,
                                &out,
                                m,
                                &exec.dequant_scratch,
                                &exec.f32_gemm_scratch,
                            )?;
                            p.memory_barrier()?;
                        } else {
                            flush_pass_and_pending(pass, &mut pending)?;
                            dispatch_linear_host(weight, &inp, &out, m)?;
                        }
                        if let Some(b) = bias {
                            let p = open_pass(ctx, pass)?;
                            elementwise::add_bias_rows_bf16(ctx, p, &out, b, m, out_f)?;
                            p.memory_barrier()?;
                        }
                    }
                    LoadedOp::FusedLinear { input, outputs, weight, total_out } => {
                        let inp = pool.get(input, m)?;
                        let mut out_tensors = Vec::with_capacity(outputs.len());
                        for (out_name, out_f) in outputs {
                            out_tensors.push(pool.alloc_out(
                                out_name,
                                *out_f,
                                m,
                                &[input],
                            )?);
                        }
                        dispatch_fused_linear_pass(
                            ctx,
                            pass,
                            pending.as_deref_mut(),
                            weight,
                            &inp,
                            &out_tensors,
                            *total_out,
                            m,
                            exec,
                        )?;
                    }
                    LoadedOp::Rope {
                        q,
                        k,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        rot,
                    } => {
                        let q_t = pool.get(q, m)?;
                        let k_t = pool.get(k, m)?;
                        let q_stride = num_q_heads * head_dim;
                        let k_stride = num_kv_heads * head_dim;
                        let p = open_pass(ctx, pass)?;
                        let mut off = 0usize;
                        for run in runs {
                            let q_v = q_t.view(
                                off * q_stride,
                                &[run.len, *num_q_heads, *head_dim],
                            )?;
                            let k_v = k_t.view(
                                off * k_stride,
                                &[run.len, *num_kv_heads, *head_dim],
                            )?;
                            if !self.spec.rope.traditional {
                                attention::rope_neox(
                                    ctx,
                                    p,
                                    &q_v,
                                    *num_q_heads,
                                    *rot,
                                    run.pos,
                                    self.spec.rope.theta,
                                    Rope::Delta(0),
                                )?;
                                if q == k {
                                    p.memory_barrier()?;
                                }
                                attention::rope_neox(
                                    ctx,
                                    p,
                                    &k_v,
                                    *num_kv_heads,
                                    *rot,
                                    run.pos,
                                    self.spec.rope.theta,
                                    Rope::Delta(0),
                                )?;
                            } else {
                                attention::rope_traditional(
                                    ctx,
                                    p,
                                    &q_v,
                                    *num_q_heads,
                                    *rot,
                                    run.pos,
                                    self.spec.rope.theta,
                                )?;
                                if q == k {
                                    p.memory_barrier()?;
                                }
                                attention::rope_traditional(
                                    ctx,
                                    p,
                                    &k_v,
                                    *num_kv_heads,
                                    *rot,
                                    run.pos,
                                    self.spec.rope.theta,
                                )?;
                            }
                            off += run.len;
                        }
                        p.memory_barrier()?;
                    }
                    LoadedOp::QkNorm {
                        q,
                        k,
                        q_weight,
                        k_weight,
                        head_dim,
                        num_q_heads,
                        num_kv_heads,
                        eps,
                        w_bias,
                    } => {
                        let q_in =
                            pool.get(q, m)?.view(0, &[m * num_q_heads, *head_dim])?;
                        let q_out = pool
                            .alloc_out(q, num_q_heads * head_dim, m, &[q])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let k_in =
                            pool.get(k, m)?.view(0, &[m * num_kv_heads, *head_dim])?;
                        let k_out = pool
                            .alloc_out(k, num_kv_heads * head_dim, m, &[k])?
                            .view(0, &[m * num_kv_heads, *head_dim])?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(
                            ctx, p, &q_in, q_weight, &q_out, *eps, *w_bias,
                        )?;
                        if q == k {
                            p.memory_barrier()?;
                        }
                        norm::rmsnorm_bf16(
                            ctx, p, &k_in, k_weight, &k_out, *eps, *w_bias,
                        )?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SplitQGate { input, q, gate, num_q_heads, head_dim } => {
                        let inp_v = pool
                            .get(input, m)?
                            .view(0, &[m * num_q_heads, 2 * head_dim])?;
                        let width = num_q_heads * head_dim;
                        let q_v = pool
                            .alloc_out(q, width, m, &[input])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let gate_v = pool
                            .alloc_out(gate, width, m, &[input, q])?
                            .view(0, &[m * num_q_heads, *head_dim])?;
                        let p = open_pass(ctx, pass)?;
                        attention::split_q_gate(ctx, p, &inp_v, &q_v, &gate_v)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GqaAttention {
                        kv_index,
                        shared_kv,
                        q,
                        k,
                        v,
                        output,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        scale,
                        sliding_window,
                        logit_softcap,
                        gate,
                    } => {
                        let q_t = pool.get(q, m)?;
                        let kv_inputs = if !*shared_kv {
                            Some((pool.get(k, m)?, pool.get(v, m)?))
                        } else {
                            None
                        };
                        let gate_t = match gate.as_deref() {
                            Some(gn) => Some((gn, pool.get(gn, m)?)),
                            None => None,
                        };
                        let q_stride = num_q_heads * head_dim;
                        let kv_stride = num_kv_heads * head_dim;
                        let out_t = match gate.as_deref() {
                            Some(gn) => {
                                pool.alloc_out(output, q_stride, m, &[q, k, v, gn])?
                            }
                            None => pool.alloc_out(output, q_stride, m, &[q, k, v])?,
                        };

                        // Step A: scatter new K/V tokens for all runs in parallel.
                        if let Some((k_t, v_t)) = kv_inputs {
                            let p = open_pass(ctx, pass)?;
                            let mut off = 0usize;
                            let mut touched: Vec<&Tensor> =
                                Vec::with_capacity(runs.len() * 2);
                            for run in runs {
                                let (kv_k, kv_v) = kv_slot(run.state, *kv_index)?;
                                let k_v = k_t.view(
                                    off * kv_stride,
                                    &[run.len, *num_kv_heads, *head_dim],
                                )?;
                                let v_v = v_t.view(
                                    off * kv_stride,
                                    &[run.len, *num_kv_heads, *head_dim],
                                )?;
                                attention::scatter_kv(ctx, p, kv_k, &k_v, run.pos)?;
                                attention::scatter_kv(ctx, p, kv_v, &v_v, run.pos)?;
                                touched.push(&kv_k.values);
                                touched.push(&kv_v.values);
                                if let Some(s) = kv_k.scales.as_ref() {
                                    touched.push(s);
                                }
                                if let Some(s) = kv_v.scales.as_ref() {
                                    touched.push(s);
                                }
                                off += run.len;
                            }
                            p.level_barrier(&touched)?;
                        }

                        // Step B: SDPA for each session run.
                        // Route decode and speculative verify rows (m <= MAX_BATCH_ROWS)
                        // through the batched split64 decode kernel (fused gate, bit-exact
                        // with m == 1 decode so speculation matches plain greedy).
                        let need_masked_any = runs.iter().any(|r| {
                            logit_softcap.is_some()
                                || sliding_window.is_some_and(|w| r.pos + r.len > w)
                        });
                        let all_decode_or_verify_unmasked =
                            !need_masked_any && m <= MAX_BATCH_ROWS;
                        let mut gate_fused = false;
                        if all_decode_or_verify_unmasked {
                            let p = open_pass(ctx, pass)?;
                            let mut row_map: [(usize, usize); MAX_BATCH_ROWS] =
                                [(0, 0); MAX_BATCH_ROWS];
                            let mut row_i = 0usize;
                            for (run_idx, run) in runs.iter().enumerate() {
                                for within in 0..run.len {
                                    row_map[row_i] = (run_idx, within);
                                    row_i += 1;
                                }
                            }
                            if let Some((_, ref g_t)) = gate_t {
                                let q_m = q_t.view(0, &[m, *num_q_heads, *head_dim])?;
                                let g_m = g_t.view(0, &[m, *num_q_heads, *head_dim])?;
                                let o_m =
                                    out_t.view(0, &[m, *num_q_heads, *head_dim])?;
                                attention::sdpa_decode_split64_bf16_gated_rows(
                                    ctx,
                                    p,
                                    &q_m,
                                    |r| {
                                        let (run_idx, within) = row_map[r];
                                        let run = &runs[run_idx];
                                        let (kv_k, kv_v) =
                                            kv_slot(run.state, *kv_index)?;
                                        Ok((
                                            kv_k.into(),
                                            kv_v.into(),
                                            run.pos + within + 1,
                                        ))
                                    },
                                    &g_m,
                                    &o_m,
                                    &exec.attn_gated_scratch,
                                    exec.attn_gated_scratch_per_slot,
                                    *scale,
                                    &exec.split_partials,
                                    exec.split_partials_per_slot,
                                    &exec.split_stats,
                                    exec.split_stats_per_slot,
                                )?;
                                gate_fused = true;
                            } else {
                                for (r, &(run_idx, within)) in
                                    row_map[..m].iter().enumerate()
                                {
                                    let run = &runs[run_idx];
                                    let (kv_k, kv_v) = kv_slot(run.state, *kv_index)?;
                                    let q_r = q_t.view(
                                        r * q_stride,
                                        &[*num_q_heads, *head_dim],
                                    )?;
                                    let o_r = out_t.view(
                                        r * q_stride,
                                        &[*num_q_heads, *head_dim],
                                    )?;
                                    let sp = exec.split_partials.view(
                                        r * exec.split_partials_per_slot,
                                        &[exec.split_partials_per_slot],
                                    )?;
                                    let ss = exec.split_stats.view(
                                        r * exec.split_stats_per_slot,
                                        &[exec.split_stats_per_slot],
                                    )?;
                                    attention::sdpa_decode_split64(
                                        ctx,
                                        p,
                                        &q_r,
                                        kv_k,
                                        kv_v,
                                        &o_r,
                                        run.pos + within + 1,
                                        *scale,
                                        (&sp, &ss),
                                    )?;
                                }
                            }
                            p.memory_barrier()?;
                        } else {
                            let p = open_pass(ctx, pass)?;
                            let mut off = 0usize;
                            let mut split_dirty = false;
                            let mut staging_dirty = false;
                            for run in runs {
                                let (kv_k, kv_v) = kv_slot(run.state, *kv_index)?;
                                let is_q4 = kv_k.kv().format()? == KvFormat::Q4;
                                let q_v = q_t.view(
                                    off * q_stride,
                                    &[run.len, *num_q_heads, *head_dim],
                                )?;
                                let out_v = out_t.view(
                                    off * q_stride,
                                    &[run.len, *num_q_heads, *head_dim],
                                )?;
                                let need_masked_sdpa = logit_softcap.is_some()
                                    || sliding_window
                                        .is_some_and(|w| run.pos + run.len > w);
                                if need_masked_sdpa {
                                    #[cfg(target_os = "linux")]
                                    let use_row_own_swa = !ctx.matrix_units()
                                        && *head_dim <= 256
                                        && if is_q4 {
                                            head_dim
                                                .is_multiple_of(attention::KV_Q4_GROUP)
                                        } else {
                                            head_dim.is_multiple_of(4)
                                        };
                                    #[cfg(not(target_os = "linux"))]
                                    let use_row_own_swa = false;
                                    if use_row_own_swa {
                                        if is_q4 {
                                            crate::kernels::vision::sdpa_swa_non_nax_q4(
                                                ctx,
                                                p,
                                                &q_v,
                                                kv_k,
                                                kv_v,
                                                &out_v,
                                                run.pos,
                                                *scale,
                                                *sliding_window,
                                                *logit_softcap,
                                            )?;
                                        } else {
                                            crate::kernels::vision::sdpa_swa_non_nax_bf16(
                                                ctx,
                                                p,
                                                &q_v,
                                                kv_k,
                                                kv_v,
                                                &out_v,
                                                run.pos,
                                                *scale,
                                                *sliding_window,
                                                *logit_softcap,
                                            )?;
                                        }
                                    } else if is_q4 {
                                        attention::sdpa_masked_q4(
                                            ctx,
                                            p,
                                            &q_v,
                                            kv_k,
                                            kv_v,
                                            &out_v,
                                            run.pos,
                                            *scale,
                                            *sliding_window,
                                            *logit_softcap,
                                        )?;
                                    } else {
                                        attention::sdpa_masked_bf16(
                                            ctx,
                                            p,
                                            &q_v,
                                            kv_k,
                                            kv_v,
                                            &out_v,
                                            run.pos,
                                            *scale,
                                            *sliding_window,
                                            *logit_softcap,
                                        )?;
                                    }
                                } else if run.len == 1 {
                                    let len_t = run.pos + 1;
                                    if split_dirty && len_t > attention::SDPA_SPLIT {
                                        p.level_barrier(&[
                                            &exec.split_partials,
                                            &exec.split_stats,
                                        ])?;
                                        split_dirty = false;
                                    }
                                    attention::sdpa_decode(
                                        ctx,
                                        p,
                                        &q_v,
                                        kv_k,
                                        kv_v,
                                        &out_v,
                                        len_t,
                                        *scale,
                                        Some((&exec.split_partials, &exec.split_stats)),
                                    )?;
                                    if len_t > attention::SDPA_SPLIT {
                                        split_dirty = true;
                                    }
                                } else if *head_dim == 256
                                    && *num_q_heads / *num_kv_heads <= 8
                                    && (!is_q4
                                        || exec.kv_staging.as_ref().is_some_and(
                                            |[ks, _]| {
                                                run.pos + run.len <= ks.shape()[1]
                                            },
                                        ))
                                {
                                    if is_q4 {
                                        let [ks, vs] = exec
                                            .kv_staging
                                            .as_ref()
                                            .context("q4 prefill missing kv_staging")?;
                                        let cap = ks.shape()[1];
                                        let ks_v = ks.view(
                                            0,
                                            &[*num_kv_heads, cap, *head_dim],
                                        )?;
                                        let vs_v = vs.view(
                                            0,
                                            &[*num_kv_heads, cap, *head_dim],
                                        )?;
                                        let total_len = run.pos + run.len;
                                        if staging_dirty {
                                            p.level_barrier(&[&ks_v, &vs_v])?;
                                        }
                                        attention::kv_dequant_q4(
                                            ctx, p, kv_k, &ks_v, total_len,
                                        )?;
                                        attention::kv_dequant_q4(
                                            ctx, p, kv_v, &vs_v, total_len,
                                        )?;
                                        p.level_barrier(&[&ks_v, &vs_v])?;
                                        attention::sdpa_prefill(
                                            ctx, p, &q_v, &ks_v, &vs_v, &out_v,
                                            run.pos, *scale,
                                        )?;
                                        staging_dirty = true;
                                    } else {
                                        attention::sdpa_prefill(
                                            ctx,
                                            p,
                                            &q_v,
                                            &kv_k.values,
                                            &kv_v.values,
                                            &out_v,
                                            run.pos,
                                            *scale,
                                        )?;
                                    }
                                } else {
                                    // `sdpa_prefill` requires head_dim == 256; run causal
                                    // `sdpa_decode` per query row for arbitrary head dims.
                                    for t in 0..run.len {
                                        let len_t = run.pos + t + 1;
                                        if split_dirty && len_t > attention::SDPA_SPLIT
                                        {
                                            p.level_barrier(&[
                                                &exec.split_partials,
                                                &exec.split_stats,
                                            ])?;
                                            split_dirty = false;
                                        }
                                        let q_row = q_v.view(
                                            t * q_stride,
                                            &[*num_q_heads, *head_dim],
                                        )?;
                                        let o_row = out_v.view(
                                            t * q_stride,
                                            &[*num_q_heads, *head_dim],
                                        )?;
                                        attention::sdpa_decode(
                                            ctx,
                                            p,
                                            &q_row,
                                            kv_k,
                                            kv_v,
                                            &o_row,
                                            len_t,
                                            *scale,
                                            Some((
                                                &exec.split_partials,
                                                &exec.split_stats,
                                            )),
                                        )?;
                                        if len_t > attention::SDPA_SPLIT {
                                            split_dirty = true;
                                        }
                                    }
                                }
                                off += run.len;
                            }
                            p.memory_barrier()?;
                        }

                        // Step C: optional sigmoid gate over all packed rows at once.
                        if !gate_fused && let Some((gate_name, g_t)) = gate_t {
                            let gated = pool.alloc_out(
                                output,
                                q_stride,
                                m,
                                &[output, gate_name],
                            )?;
                            let o_flat = out_t.view(0, &[m, q_stride])?;
                            let p = open_pass(ctx, pass)?;
                            elementwise::sigmoid_mul_bf16(
                                ctx, p, &g_t, &o_flat, &gated,
                            )?;
                            p.memory_barrier()?;
                        }
                    }
                    LoadedOp::SiluMul { gate, up, output } => {
                        let g = pool.get(gate, m)?;
                        let u = pool.get(up, m)?;
                        let width = g.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[gate, up])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::silu_mul_bf16(ctx, p, &g, &u, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GeluMul { gate, up, output } => {
                        let g = pool.get(gate, m)?;
                        let u = pool.get(up, m)?;
                        let width = g.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[gate, up])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::gelu_mul_bf16(ctx, p, &g, &u, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SigmoidMul { input, gate, output } => {
                        let inp = pool.get(input, m)?;
                        let g = pool.get(gate, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input, gate])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::sigmoid_mul_bf16(ctx, p, &g, &inp, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::SquaredRelu { input, output, tanh_clamp_scale } => {
                        let inp = pool.get(input, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::squared_relu_bf16(
                            ctx,
                            p,
                            &inp,
                            &out,
                            *tanh_clamp_scale,
                        )?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::GdnBlock { gdn_index, input, output, gdn } => {
                        let inp = pool.get(input, m)?;
                        let out = pool.alloc_out(output, h, m, &[input])?;
                        #[cfg(target_os = "linux")]
                        let ane_gdn = match (
                            ane_active,
                            exec.ane.as_ref(),
                            ane_ring.0.as_mut(),
                        ) {
                            (Some(ane), Some(ane_sc), Some(ring))
                                if ane.has_mixer_layer(layer_idx) =>
                            {
                                Some(AneGdnCtx {
                                    ane,
                                    layer_idx,
                                    ring,
                                    scratch: ane_sc,
                                })
                            }
                            _ => None,
                        };
                        run_gdn_block_layout(
                            ctx,
                            pass,
                            gdn,
                            runs,
                            self.kv_shapes.len(),
                            *gdn_index,
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
                            &exec.f32_gemm_scratch,
                            exec.gdn.as_ref(),
                            snap_row,
                            gdn_replay,
                            #[cfg(target_os = "linux")]
                            ane_gdn,
                        )?;
                    }
                    LoadedOp::Add { a, b, output } => {
                        let mut fused_handled = false;
                        if a != b && (output == a || output == b) {
                            let (x_name, addend_name) =
                                if output == a { (a, b) } else { (b, a) };
                            let next_same_layer = layer.ops.get(op_idx + 1);
                            let next_cross_layer = if op_idx + 1 == layer.ops.len() {
                                self.layers
                                    .get(layer_idx + 1)
                                    .and_then(|nl| nl.ops.first())
                            } else {
                                None
                            };
                            if let Some(LoadedOp::RmsNorm {
                                input: norm_in,
                                output: norm_out,
                                weight,
                                eps,
                                w_bias,
                            }) = next_same_layer.or(next_cross_layer)
                                && norm_in == x_name
                                && norm_out != x_name
                                && norm_out != addend_name
                            {
                                let x_t = pool.get(x_name, m)?;
                                let add_t = pool.get(addend_name, m)?;
                                let width = x_t.shape()[1];
                                if width == add_t.shape()[1]
                                    && !same_binding(&x_t, &add_t)
                                    && x_t.dtype() == DType::BF16
                                    && add_t.dtype() == DType::BF16
                                    && weight.dtype() == DType::BF16
                                    && weight.numel() == width
                                {
                                    // `x_t` is updated in place; keep `x_name` bound to its slot.
                                    let out_t = pool.alloc_out(
                                        norm_out,
                                        width,
                                        m,
                                        &[x_name, addend_name],
                                    )?;
                                    ensure!(
                                        !same_binding(&out_t, &x_t)
                                            && !same_binding(&out_t, &add_t),
                                        "add_rmsnorm_bf16 output aliases an input"
                                    );
                                    let p = open_pass(ctx, pass)?;
                                    norm::add_rmsnorm_bf16(
                                        ctx, p, &x_t, &add_t, weight, &out_t, *eps,
                                        *w_bias,
                                    )?;
                                    p.memory_barrier()?;
                                    if next_same_layer.is_some() {
                                        op_idx += 2;
                                    } else {
                                        skip_first_norm = true;
                                        op_idx += 1;
                                    }
                                    fused_handled = true;
                                }
                            } else if layer_idx + 1 == self.layers.len()
                                && op_idx + 1 == layer.ops.len()
                                && x_name == "x"
                                && logits_mode != LogitsMode::None
                                && (m == 1 || logits_mode == LogitsMode::All)
                            {
                                let x_t = pool.get(x_name, m)?;
                                let add_t = pool.get(addend_name, m)?;
                                let width = x_t.shape()[1];
                                if width == h
                                    && add_t.shape()[1] == h
                                    && !same_binding(&x_t, &add_t)
                                    && x_t.dtype() == DType::BF16
                                    && add_t.dtype() == DType::BF16
                                    && self.final_norm.dtype() == DType::BF16
                                    && self.final_norm.numel() == h
                                {
                                    let norm_out_t = if logits_mode == LogitsMode::All {
                                        exec.final_norm_out_batch.view(0, &[m, h])?
                                    } else {
                                        exec.final_norm_out.view(0, &[1, h])?
                                    };
                                    ensure!(
                                        !same_binding(&norm_out_t, &x_t)
                                            && !same_binding(&norm_out_t, &add_t),
                                        "final add_rmsnorm_bf16 output aliases an input"
                                    );
                                    let p = open_pass(ctx, pass)?;
                                    norm::add_rmsnorm_bf16(
                                        ctx,
                                        p,
                                        &x_t,
                                        &add_t,
                                        &self.final_norm,
                                        &norm_out_t,
                                        self.spec.dims.rms_norm_eps,
                                        final_norm_w_bias,
                                    )?;
                                    p.memory_barrier()?;
                                    final_norm_done = true;
                                    op_idx += 1;
                                    fused_handled = true;
                                }
                            }
                        }
                        if fused_handled {
                            continue;
                        }
                        let ta = pool.get(a, m)?;
                        let tb = pool.get(b, m)?;
                        let width = ta.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[a, b])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::add_bf16(ctx, p, &ta, &tb, &out)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::Scale { input, output, factor } => {
                        let inp = pool.get(input, m)?;
                        let width = inp.shape()[1];
                        let out = pool.alloc_out(output, width, m, &[input])?;
                        let p = open_pass(ctx, pass)?;
                        elementwise::scale_bf16(ctx, p, &inp, &out, *factor)?;
                        p.memory_barrier()?;
                    }
                    LoadedOp::MoeBlock { input, output, moe: m_cfg } => {
                        let inp = pool.get(input, m)?;
                        let out = pool.alloc_out(output, h, m, &[input])?;
                        run_moe_block(
                            ctx,
                            pass,
                            m_cfg,
                            &inp,
                            &out,
                            m,
                            h,
                            &exec.dequant_scratch,
                            &exec.f32_gemm_scratch,
                            exec.moe.as_ref().context("MoE scratch missing")?,
                        )?;
                    }
                }
                op_idx += 1;
            }
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) =
                    df.config.target_layer_ids.iter().position(|&t| t == layer_idx)
            {
                let x_t = pool.get("x", m)?;
                let p = open_pass(ctx, pass)?;
                crate::kernels::dflash2::pack_aux_hc_mean_bf16(
                    ctx,
                    p,
                    &x_t,
                    dst_aux,
                    h,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                p.level_barrier(&[dst_aux])?;
            }
            if pipeline_every > 0
                && (layer_idx + 1).is_multiple_of(pipeline_every)
                && layer_idx + 1 < self.layers.len()
                && let (Some(q), Some(p)) = (pending.as_deref_mut(), pass.take())
            {
                while q.len() >= 2 {
                    q.pop_front().context("in-flight prefill pass")?.wait()?;
                }
                q.push_back(p.commit()?);
                // Immediately open the next pass so `pass` is never `None` while
                // `pending` is non-empty: if any downstream helper hits a host
                // fallback and calls `flush_pass(pass)`, committing and waiting on
                // this pass orders after every earlier pass in `pending`.
                let _ = open_pass(ctx, pass)?;
            }
        }

        // 3. Final norm + lm_head -> F32 logits (and optional MTP hidden rows).
        let logits_res = match logits_mode {
            LogitsMode::None => {
                if let Some(dst) = mtp_hidden_out {
                    let x_final = pool.get("x", m)?;
                    let dst_v = dst.view(0, &[m, h])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx,
                        p,
                        &x_final,
                        &self.final_norm,
                        &dst_v,
                        self.spec.dims.rms_norm_eps,
                        final_norm_w_bias,
                    )?;
                    p.level_barrier(&[&dst_v])?;
                }
                Ok(())
            }
            LogitsMode::Last => {
                if let Some(dst) = mtp_hidden_out {
                    let dst_v = dst.view(0, &[m, h])?;
                    if !final_norm_done {
                        let x_final = pool.get("x", m)?;
                        let p = open_pass(ctx, pass)?;
                        norm::rmsnorm_bf16(
                            ctx,
                            p,
                            &x_final,
                            &self.final_norm,
                            &dst_v,
                            self.spec.dims.rms_norm_eps,
                            final_norm_w_bias,
                        )?;
                        p.level_barrier(&[&dst_v])?;
                        let last_src = dst_v.view((m - 1) * h, &[1, h])?;
                        elementwise::copy_words(
                            ctx,
                            p,
                            &last_src,
                            &exec.final_norm_out,
                        )?;
                        p.level_barrier(&[&exec.final_norm_out])?;
                        final_norm_done = true;
                    } else {
                        // Fused final norm (m == 1) wrote only `exec.final_norm_out`.
                        let p = open_pass(ctx, pass)?;
                        elementwise::copy_words(ctx, p, &exec.final_norm_out, &dst_v)?;
                    }
                }
                if !final_norm_done {
                    let x_final = pool.get("x", m)?;
                    let x_last = x_final.view((m - 1) * h, &[1, h])?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx,
                        p,
                        &x_last,
                        &self.final_norm,
                        &exec.final_norm_out,
                        self.spec.dims.rms_norm_eps,
                        final_norm_w_bias,
                    )?;
                    p.level_barrier(&[&exec.final_norm_out])?;
                }
                let out_view = logits_buf.view(0, &[1, vocab])?;
                self.project_logits_pass(
                    ctx,
                    pass,
                    &exec.final_norm_out,
                    &out_view,
                    1,
                    exec,
                )?;
                self.apply_logit_post_pass(ctx, pass, &out_view)
            }
            LogitsMode::All => {
                let norm_out = exec.final_norm_out_batch.view(0, &[m, h])?;
                if !final_norm_done {
                    let x_final = pool.get("x", m)?;
                    let p = open_pass(ctx, pass)?;
                    norm::rmsnorm_bf16(
                        ctx,
                        p,
                        &x_final,
                        &self.final_norm,
                        &norm_out,
                        self.spec.dims.rms_norm_eps,
                        final_norm_w_bias,
                    )?;
                    p.level_barrier(&[&norm_out])?;
                }
                if let Some(dst) = mtp_hidden_out {
                    let dst_v = dst.view(0, &[m, h])?;
                    let p = open_pass(ctx, pass)?;
                    elementwise::copy_words(ctx, p, &norm_out, &dst_v)?;
                }
                let out_view = logits_buf.view(0, &[m, vocab])?;
                self.project_logits_pass(ctx, pass, &norm_out, &out_view, m, exec)?;
                let flat_logits = logits_buf.view(0, &[m * vocab])?;
                self.apply_logit_post_pass(ctx, pass, &flat_logits)
            }
        };
        #[cfg(target_os = "linux")]
        if is_short && let Some(p) = pass.as_ref() {
            p.set_short();
        }
        #[cfg(target_os = "linux")]
        if let Err(e) = ane_ring.finish(pass) {
            return logits_res.and(Err(e));
        }
        let _ = is_short;
        logits_res
    }

    fn project_logits_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        norm_in: &Tensor,
        logits_out: &Tensor,
        m: usize,
        exec: &ExecScratch,
    ) -> Result<()> {
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        match &self.lm_head {
            Some(w) => dispatch_linear_pass(
                ctx,
                pass,
                w,
                norm_in,
                logits_out,
                m,
                &exec.dequant_scratch,
                &exec.f32_gemm_scratch,
            ),
            None => match &self.embed {
                EmbedTable::Affine(qw) => {
                    let lw = LinearWeights::Affine(qw.clone());
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        &lw,
                        norm_in,
                        logits_out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )
                }
                EmbedTable::Bf16(table) => {
                    let q = QWeight::new(table.clone(), GgmlType::Bf16, h, vocab)?;
                    let lw = LinearWeights::Gguf(GgufLinear { parts: vec![q] });
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        &lw,
                        norm_in,
                        logits_out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )
                }
                EmbedTable::Gguf(q) => {
                    let lw = LinearWeights::Gguf(GgufLinear { parts: vec![q.clone()] });
                    dispatch_linear_pass(
                        ctx,
                        pass,
                        &lw,
                        norm_in,
                        logits_out,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )
                }
            },
        }
    }

    fn apply_logit_post_pass<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: &mut Option<ComputePass<'a>>,
        logits: &Tensor,
    ) -> Result<()> {
        let scale = self.spec.embeddings.logit_scale;
        let cap = self.spec.embeddings.logit_softcap.filter(|&c| c > 0.0);
        if scale.is_some() || cap.is_some() {
            let p = open_pass(ctx, pass)?;
            elementwise::scale_softcap_f32(
                ctx,
                p,
                logits,
                scale.unwrap_or(1.0),
                cap.unwrap_or(0.0),
            )?;
            p.memory_barrier()?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn gdn_f32_proj_gpu_ok(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
    proj_bf16_elems: usize,
) -> bool {
    if linear_uses_gpu_for(ctx, w, x, m, DType::F32, scratch_bytes, f32_scratch_elems) {
        return true;
    }
    matches!(w, LinearWeights::Affine(_))
        && m > skinny::DENSE_SMALLM_THRESHOLD
        && linear_uses_gpu_for(
            ctx,
            w,
            x,
            m,
            DType::BF16,
            scratch_bytes,
            f32_scratch_elems,
        )
        && proj_bf16_elems >= m.saturating_mul(w.out_features())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gdn_f32_proj(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    w: &LinearWeights,
    inp: &Tensor,
    dst_f32: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    proj_bf16: &Tensor,
) -> Result<bool> {
    if linear_uses_gpu_for(
        ctx,
        w,
        inp,
        m,
        DType::F32,
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    ) {
        dispatch_linear(ctx, p, w, inp, dst_f32, m, dequant_scratch, f32_gemm_scratch)?;
        return Ok(linear_uses_dequant_scratch(
            ctx,
            w,
            inp,
            m,
            DType::F32,
            dequant_scratch.byte_len(),
            f32_gemm_scratch.numel(),
        ));
    }
    let out_f = w.out_features();
    let bf_view = proj_bf16.view(0, &[m, out_f])?;
    dispatch_linear(ctx, p, w, inp, &bf_view, m, dequant_scratch, f32_gemm_scratch)?;
    p.level_barrier(&[&bf_view])?;
    crate::kernels::dflash2::cast_bf16_to_f32(ctx, p, &bf_view, dst_f32, m * out_f)?;
    p.level_barrier(&[dst_f32, &bf_view])?;
    Ok(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GgufRoute {
    Gemv,
    Glm53Bx,
    Glm53BxToBf16,
    #[cfg(target_os = "linux")]
    I8Q4k,
    #[cfg(target_os = "linux")]
    I8Q8_0,
    DequantBf16Gemm,
    Sgemm,
    Bf16Gemm,
}

fn route_uses_dequant_scratch(route: GgufRoute) -> bool {
    match route {
        GgufRoute::DequantBf16Gemm => true,
        #[cfg(target_os = "linux")]
        GgufRoute::I8Q4k | GgufRoute::I8Q8_0 => true,
        _ => false,
    }
}

fn route_uses_f32_scratch(route: GgufRoute) -> bool {
    matches!(route, GgufRoute::Glm53BxToBf16)
}

#[allow(clippy::too_many_arguments)]
fn linear_uses_dequant_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => m > skinny::DENSE_SMALLM_THRESHOLD,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some_and(route_uses_dequant_scratch)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_uses_f32_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => false,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some_and(route_uses_f32_scratch)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gguf_part_if_gemv<'a>(
    ctx: &MetalContext,
    w: &'a LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> Option<&'a QWeight> {
    let LinearWeights::Gguf(gw) = w else {
        return None;
    };
    let [q] = gw.parts.as_slice() else {
        return None;
    };
    (qweight_route(ctx, q, x, m, out_dtype, scratch_bytes, f32_scratch_elems)
        == Some(GgufRoute::Gemv))
    .then_some(q)
}

fn dispatch_gguf_gemv_grouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    let mut done = vec![false; sets.len()];
    let mut group: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(4);
    for i in 0..sets.len() {
        if done[i] {
            continue;
        }
        group.clear();
        let (w0, _y0) = sets[i];
        let key = (w0.ty, w0.layout, w0.cols, w0.row_bytes);
        for j in i..sets.len() {
            if done[j] {
                continue;
            }
            let (wj, yj) = sets[j];
            if (wj.ty, wj.layout, wj.cols, wj.row_bytes) == key {
                done[j] = true;
                group.push((wj, yj));
                if group.len() == 4 {
                    break;
                }
            }
        }
        if group.len() == 1 {
            qwen_gguf::gemv(ctx, pass, group[0].0, x, group[0].1, m)?;
        } else {
            qwen_gguf::gemv_sets(ctx, pass, x, &group, m, w0.cols, None)?;
        }
    }
    crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qweight_route(
    ctx: &MetalContext,
    q: &QWeight,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> Option<GgufRoute> {
    if m == 0
        || x.dtype() != DType::BF16
        || !matches!(out_dtype, DType::BF16 | DType::F32)
    {
        return None;
    }
    let gemv_ty_ok = matches!(
        q.ty,
        GgmlType::Bf16
            | GgmlType::F16
            | GgmlType::F32
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Nl
    );
    if m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
        && gemv_ty_ok
        && q.rows > 0
        && q.cols > 0
        && q.cols.is_multiple_of(32)
        && qwen_gguf::gemv_supports_part(ctx, q, x, m)
    {
        return Some(GgufRoute::Gemv);
    }
    if q.ty == GgmlType::Bf16
        && out_dtype == DType::BF16
        && q.rows > 0
        && q.cols > 0
        && q.row_bytes == q.cols * 2
    {
        // On non-matrix-unit GPUs without BF16 8x8 matrix ops (M1/M2 G13/G14),
        // route multi-row BF16 prompt projections through the FP16-operand
        // tiled `qg_sgemm_bf16` kernel (2x FP16 FMA throughput with automatic
        // exact-FP32 overflow/subnormal fallback) instead of FP32 scalar GEMM.
        #[cfg(target_os = "linux")]
        if !ctx.matrix_units()
            && !ctx.matrix8_bf16()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
            && q.cols.is_multiple_of(32)
        {
            return Some(GgufRoute::Sgemm);
        }
        return Some(GgufRoute::Bf16Gemm);
    }
    if ctx.matrix_units() && m > qwen_gguf::GEMV_MAX_ROWS_CMAT {
        if out_dtype == DType::F32
            && q.rows > 0
            && q.cols > 0
            && q.cols.is_multiple_of(64)
            && q.layout == glm53::QWeightLayout::RowMajor
            && glm53::gemm_bx_takes(q)
        {
            return Some(GgufRoute::Glm53Bx);
        }
        if out_dtype == DType::BF16 && q.rows > 0 && q.cols > 0 {
            #[cfg(target_os = "linux")]
            let i8_q4k_ok = q.ty == GgmlType::Q4K
                && q.layout == glm53::QWeightLayout::RowMajor
                && qwen_gguf::i8_q4k_dense_enabled(ctx)
                && q.cols.is_multiple_of(256)
                && q.t.binding().1.is_multiple_of(2)
                && qwen_gguf::gemm_q4_k_i8_scratch_bytes(m, q.cols)
                    .is_some_and(|need| scratch_bytes >= need);
            #[cfg(target_os = "linux")]
            {
                if i8_q4k_ok && qwen_gguf::i8_q4k_force_before_bx() {
                    return Some(GgufRoute::I8Q4k);
                }
                if q.ty == GgmlType::Q8_0
                    && qwen_gguf::i8_dense_enabled(ctx)
                    && q.cols.is_multiple_of(32)
                    && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, q.cols)
                        .is_some_and(|need| scratch_bytes >= need)
                {
                    return Some(GgufRoute::I8Q8_0);
                }
            }
            if glm53::gemm_bx_takes(q)
                && q.cols.is_multiple_of(64)
                && q.layout == glm53::QWeightLayout::RowMajor
                && 2 * m < q.cols
                && m.checked_mul(q.rows).is_some_and(|need| f32_scratch_elems >= need)
            {
                return Some(GgufRoute::Glm53BxToBf16);
            }
            #[cfg(target_os = "linux")]
            if i8_q4k_ok {
                return Some(GgufRoute::I8Q4k);
            }
            if matches!(
                q.ty,
                GgmlType::Q8_0
                    | GgmlType::F16
                    | GgmlType::F32
                    | GgmlType::Bf16
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Iq4Nl
                    | GgmlType::Q5_1
            ) && q.cols.is_multiple_of(32)
                && q.rows
                    .checked_mul(q.cols)
                    .and_then(|e| e.checked_mul(2))
                    .is_some_and(|need| scratch_bytes >= need)
            {
                return Some(GgufRoute::DequantBf16Gemm);
            }
        }
    }
    if qwen_gguf::sgemm_supports_type(q.ty)
        && q.rows > 0
        && q.cols > 0
        && q.cols.is_multiple_of(32)
    {
        return Some(GgufRoute::Sgemm);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn dispatch_qweight(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<GgufRoute> {
    let route = qweight_route(
        ctx,
        q,
        x,
        m,
        y.dtype(),
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    );
    let chosen = match route {
        Some(GgufRoute::Gemv) => {
            qwen_gguf::gemv(ctx, pass, q, x, y, m)?;
            GgufRoute::Gemv
        }
        Some(GgufRoute::Glm53Bx) => {
            glm53::gemm_bx(ctx, pass, q, x, y, m)?;
            GgufRoute::Glm53Bx
        }
        Some(GgufRoute::Glm53BxToBf16) => {
            let tmp = f32_gemm_scratch.view(0, &[m * q.rows])?;
            glm53::gemm_bx(ctx, pass, q, x, &tmp, m)?;
            pass.level_barrier(&[&tmp])?;
            elementwise::cast_f32_to_bf16(ctx, pass, &tmp, y)?;
            GgufRoute::Glm53BxToBf16
        }
        #[cfg(target_os = "linux")]
        Some(GgufRoute::I8Q4k) => {
            let x2 = x.view(0, &[m, q.cols])?;
            qwen_gguf::gemm_q4_k_i8_sets(
                ctx,
                pass,
                &x2,
                &[(std::slice::from_ref(q), y)],
                dequant_scratch,
            )?;
            GgufRoute::I8Q4k
        }
        #[cfg(target_os = "linux")]
        Some(GgufRoute::I8Q8_0) => {
            let x2 = x.view(0, &[m, q.cols])?;
            qwen_gguf::gemm_q8_0_i8_sets(
                ctx,
                pass,
                &x2,
                &[(std::slice::from_ref(q), y)],
                dequant_scratch,
            )?;
            GgufRoute::I8Q8_0
        }
        Some(GgufRoute::DequantBf16Gemm) => {
            let x2 = x.view(0, &[m, q.cols])?;
            let staged = dequant_scratch.view(0, &[q.rows, q.cols])?;
            qwen_gguf::dequant_bf16(ctx, pass, q, &staged)?;
            pass.level_barrier(&[&staged])?;
            gemm::gemm_bf16_nt_prefill(ctx, pass, &x2, &staged, y)?;
            GgufRoute::DequantBf16Gemm
        }
        Some(GgufRoute::Sgemm) => {
            qwen_gguf::sgemm_part(ctx, pass, x, q, y, m, q.cols, q.rows, 0)?;
            GgufRoute::Sgemm
        }
        Some(GgufRoute::Bf16Gemm) => {
            let x2 = x.view(0, &[m, q.cols])?;
            gemm::gemm_bf16_nt_raw(ctx, pass, &x2, q, y)?;
            GgufRoute::Bf16Gemm
        }
        None => bail!(
            "no GPU route for GGUF {:?} [{}, {}] m={m} out={:?}",
            q.ty,
            q.rows,
            q.cols,
            y.dtype()
        ),
    };
    if let Some(ref lora) = q.lora {
        crate::lora::apply_lora_single(ctx, pass, lora, x, y, m, q.cols, q.rows)?;
    }
    Ok(chosen)
}

/// Returns true when [`dispatch_linear`] encodes GPU kernels into `pass`
/// without reading `x` or writing `y` on the host.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_uses_gpu_for(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => {
            if x.dtype() != DType::BF16 {
                return false;
            }
            if m <= skinny::DENSE_SMALLM_THRESHOLD {
                matches!(out_dtype, DType::BF16 | DType::F32)
            } else {
                out_dtype == DType::BF16
            }
        }
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some()
        }
    }
}

fn dispatch_linear_host(
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    let LinearWeights::Gguf(gw) = w else {
        bail!("host linear fallback called on non-GGUF weight");
    };
    let x_f = x.to_f32()?;
    let k = gw.in_features();
    let total_out = gw.out_features();
    let mut y_f = vec![0.0f32; m * total_out];
    let mut row_off = 0usize;
    for q in &gw.parts {
        let mut w_row = vec![0.0f32; q.cols];
        for r in 0..q.rows {
            let start = r * q.row_bytes;
            gguf::dequantize(
                q.ty,
                &q.t.raw_bytes()[start..start + q.row_bytes],
                &mut w_row,
            )?;
            for t in 0..m {
                let xr = &x_f[t * k..(t + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += xr[c] * w_row[c];
                }
                y_f[t * total_out + row_off + r] = acc;
            }
        }
        if let Some(ref lora) = q.lora {
            crate::lora::apply_lora_host(
                lora, &x_f, &mut y_f, m, k, row_off, total_out,
            )?;
        }
        row_off += q.rows;
    }
    if y.dtype() == DType::F32 {
        y.write_bytes(bytemuck::cast_slice(&y_f))
    } else {
        let y_bf: Vec<bf16> = y_f.into_iter().map(bf16::from_f32).collect();
        y.write_bytes(bytemuck::cast_slice(&y_bf))
    }
}

fn dispatch_linear_affine_base(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qw: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    if m == 1 {
        quant::gemv_quant(ctx, pass, qw, x, y)
    } else if m <= skinny::DENSE_SMALLM_THRESHOLD {
        let x2 = x.view(0, &[m, qw.in_features()])?;
        #[cfg(target_os = "linux")]
        match qw.mode() {
            QuantMode::Mxfp8 => {
                return mlx_ext::mlx_gemv_mxfp8(
                    ctx,
                    pass,
                    &qw.codes,
                    &qw.scales,
                    qw.in_features(),
                    qw.out_features(),
                    &x2,
                    y,
                );
            }
            QuantMode::Affine if matches!(qw.bits, 2 | 3 | 5 | 6) => {
                return mlx_ext::mlx_gemv_ext(
                    ctx,
                    pass,
                    &qw.codes,
                    &qw.scales,
                    &qw.biases,
                    qw.bits,
                    qw.group_size,
                    qw.in_features(),
                    qw.out_features(),
                    &x2,
                    y,
                );
            }
            _ => {}
        }
        match qw.bits {
            4 if qw.mode() == QuantMode::Affine => {
                skinny::gemm_skinny_q4_nt(ctx, pass, &x2, qw, y)
            }
            8 if qw.mode() == QuantMode::Affine => {
                skinny::gemm_skinny_q8_nt(ctx, pass, &x2, qw, y)
            }
            other => bail!("unsupported quantized linear {:?} {other}-bit", qw.mode()),
        }
    } else {
        let x2 = x.view(0, &[m, qw.in_features()])?;
        #[cfg(target_os = "linux")]
        if m >= 128
            && qw.out_features() >= 512
            && quant::affine_i8_dense_enabled(ctx)
            && quant::affine_i8_dense_takes(&x2, qw, y)
            && quant::i8_b_qs_scratch_bytes(m, qw.in_features())
                .is_some_and(|need| dequant_scratch.byte_len() >= need)
        {
            return quant::gemm_quant_i8_nt(ctx, pass, &x2, qw, y, dequant_scratch);
        }
        quant::gemm_quant_bf16_nt(ctx, pass, &x2, qw, y, dequant_scratch)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_linear(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    match w {
        LinearWeights::Affine(qw) => {
            dispatch_linear_affine_base(ctx, pass, qw, x, y, m, dequant_scratch)?;
            if let Some(ref lora) = qw.lora {
                crate::lora::apply_lora_single(
                    ctx,
                    pass,
                    lora,
                    x,
                    y,
                    m,
                    qw.in_features(),
                    qw.out_features(),
                )?;
            }
            Ok(())
        }
        LinearWeights::Gguf(gw) => {
            if gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    y.dtype(),
                    dequant_scratch.byte_len(),
                    f32_gemm_scratch.numel(),
                )
                .is_some()
            {
                return dispatch_qweight(
                    ctx,
                    pass,
                    &gw.parts[0],
                    x,
                    y,
                    m,
                    dequant_scratch,
                    f32_gemm_scratch,
                )
                .map(|_| ());
            }
            // Exact host fallback for multi-part fused GGUF linears or types
            // outside the native GEMV/SGEMM/BF16-GEMM fast paths (callers that
            // hold an open pass check `linear_uses_gpu_for` and flush before
            // calling `dispatch_linear_host`).
            dispatch_linear_host(w, x, y, m)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_fused_linear_pass<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    mut pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
    weight: &LinearWeights,
    inp: &Tensor,
    out_tensors: &[Tensor],
    total_out: usize,
    m: usize,
    exec: &ExecScratch,
) -> Result<()> {
    let scratch_bytes = exec.dequant_scratch.byte_len();
    let f32_scratch_elems = exec.f32_gemm_scratch.numel();
    if let LinearWeights::Gguf(gw) = weight
        && gw.parts.len() == out_tensors.len()
        && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
            qweight_route(
                ctx,
                part,
                inp,
                m,
                dst.dtype(),
                scratch_bytes,
                f32_scratch_elems,
            )
            .is_some()
        })
    {
        let p = open_pass(ctx, pass)?;
        let all_gemv = m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
            && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::Gemv)
            });
        let dispatched_grouped = if all_gemv {
            let sets: Vec<(&QWeight, &Tensor)> =
                gw.parts.iter().zip(out_tensors).collect();
            dispatch_gguf_gemv_grouped(ctx, p, inp, &sets, m)?;
            true
        } else {
            false
        };
        #[cfg(target_os = "linux")]
        let dispatched_i8 = if !dispatched_grouped
            && ctx.matrix_units()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
        {
            let mut q4k_sets: Vec<(&[QWeight], &Tensor)> = Vec::new();
            let mut q8_sets: Vec<(&[QWeight], &Tensor)> = Vec::new();
            let mut other_parts: Vec<(&QWeight, &Tensor)> = Vec::new();
            for (part, dst) in gw.parts.iter().zip(out_tensors) {
                match qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) {
                    Some(GgufRoute::I8Q4k) => {
                        q4k_sets.push((std::slice::from_ref(part), dst));
                    }
                    Some(GgufRoute::I8Q8_0) => {
                        q8_sets.push((std::slice::from_ref(part), dst));
                    }
                    _ => other_parts.push((part, dst)),
                }
            }
            if !q4k_sets.is_empty() || !q8_sets.is_empty() {
                if !q4k_sets.is_empty() {
                    qwen_gguf::gemm_q4_k_i8_sets(
                        ctx,
                        p,
                        inp,
                        &q4k_sets,
                        &exec.dequant_scratch,
                    )?;
                    let lora_pairs: Vec<(&QWeight, &Tensor)> =
                        q4k_sets.iter().map(|&(parts, dst)| (&parts[0], dst)).collect();
                    crate::lora::apply_lora_qweight_sets(ctx, p, &lora_pairs, inp, m)?;
                    if !q8_sets.is_empty() || !other_parts.is_empty() {
                        p.level_barrier(&[&exec.dequant_scratch])?;
                    }
                }
                if !q8_sets.is_empty() {
                    qwen_gguf::gemm_q8_0_i8_sets(
                        ctx,
                        p,
                        inp,
                        &q8_sets,
                        &exec.dequant_scratch,
                    )?;
                    let lora_pairs: Vec<(&QWeight, &Tensor)> =
                        q8_sets.iter().map(|&(parts, dst)| (&parts[0], dst)).collect();
                    crate::lora::apply_lora_qweight_sets(ctx, p, &lora_pairs, inp, m)?;
                    if !other_parts.is_empty() {
                        p.level_barrier(&[&exec.dequant_scratch])?;
                    }
                }
                let last_idx = other_parts.len().saturating_sub(1);
                for (i, &(part, dst)) in other_parts.iter().enumerate() {
                    let route = dispatch_qweight(
                        ctx,
                        p,
                        part,
                        inp,
                        dst,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )?;
                    if i < last_idx {
                        if route_uses_f32_scratch(route) {
                            p.level_barrier(&[dst, &exec.f32_gemm_scratch])?;
                        } else if route_uses_dequant_scratch(route) {
                            p.level_barrier(&[dst, &exec.dequant_scratch])?;
                        }
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let dispatched_i8 = false;
        let all_bx_bf16 = !dispatched_grouped
            && !dispatched_i8
            && ctx.matrix_units()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
            && m.checked_mul(total_out)
                .is_some_and(|need| exec.f32_gemm_scratch.numel() >= need)
            && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::Glm53BxToBf16)
            });
        let dispatched_bx_bf16 = if all_bx_bf16 {
            let mut tmps = Vec::with_capacity(gw.parts.len());
            let mut off = 0usize;
            for part in &gw.parts {
                let elems = m * part.rows;
                let tmp = exec.f32_gemm_scratch.view(off, &[elems])?;
                glm53::gemm_bx(ctx, p, part, inp, &tmp, m)?;
                tmps.push(tmp);
                off += elems;
            }
            p.level_barrier(&[&exec.f32_gemm_scratch])?;
            for (tmp, dst) in tmps.iter().zip(out_tensors) {
                elementwise::cast_f32_to_bf16(ctx, p, tmp, dst)?;
            }
            let lora_pairs: Vec<(&QWeight, &Tensor)> =
                gw.parts.iter().zip(out_tensors).collect();
            crate::lora::apply_lora_qweight_sets(ctx, p, &lora_pairs, inp, m)?;
            true
        } else {
            false
        };
        if !dispatched_grouped && !dispatched_i8 && !dispatched_bx_bf16 {
            let last_idx = gw.parts.len().saturating_sub(1);
            for (i, (part, dst)) in gw.parts.iter().zip(out_tensors).enumerate() {
                let route = dispatch_qweight(
                    ctx,
                    p,
                    part,
                    inp,
                    dst,
                    m,
                    &exec.dequant_scratch,
                    &exec.f32_gemm_scratch,
                )?;
                if i < last_idx {
                    if route_uses_f32_scratch(route) {
                        p.level_barrier(&[dst, &exec.f32_gemm_scratch])?;
                    } else if route_uses_dequant_scratch(route) {
                        p.level_barrier(&[dst, &exec.dequant_scratch])?;
                    }
                }
            }
        }
        return p.memory_barrier();
    }
    let fused_out = exec.fused_scratch.view(0, &[m, total_out])?;
    let dst_refs: Vec<&Tensor> = out_tensors.iter().collect();
    if linear_uses_gpu_for(
        ctx,
        weight,
        inp,
        m,
        DType::BF16,
        scratch_bytes,
        f32_scratch_elems,
    ) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(
            ctx,
            p,
            weight,
            inp,
            &fused_out,
            m,
            &exec.dequant_scratch,
            &exec.f32_gemm_scratch,
        )?;
        p.level_barrier(&[&fused_out])?;
        if (2..=4).contains(&dst_refs.len()) {
            elementwise::split_cols_bf16(ctx, p, &fused_out, &dst_refs)?;
            p.memory_barrier()
        } else {
            flush_pass_and_pending(pass, &mut pending)?;
            split_cols_host(&fused_out, &dst_refs, m)
        }
    } else {
        flush_pass_and_pending(pass, &mut pending)?;
        dispatch_linear_host(weight, inp, &fused_out, m)?;
        split_cols_host(&fused_out, &dst_refs, m)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_linear_pass<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    if linear_uses_gpu_for(
        ctx,
        w,
        x,
        m,
        y.dtype(),
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    ) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(ctx, p, w, x, y, m, dequant_scratch, f32_gemm_scratch)?;
        p.memory_barrier()
    } else {
        flush_pass(pass)?;
        dispatch_linear_host(w, x, y, m)
    }
}

pub(super) fn gguf_moe_gate_up_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Iq2Xxs
            | GgmlType::Q4K
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq1M
            | GgmlType::Iq1S
            | GgmlType::Bf16
    )
}

pub(super) fn gguf_moe_down_supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K
            | GgmlType::Mxfp4
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
            | GgmlType::Q4K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Bf16
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_shared_expert<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    shared_buf: &Tensor,
    shared_gate_f32: &Tensor,
    ms: &MoeScratch,
) -> Result<bool> {
    let (Some(sg), Some(su), Some(sd)) =
        (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
    else {
        return Ok(false);
    };
    let si = sg.out_features();
    let g_s =
        ms.shared_g.as_ref().context("shared_g scratch missing")?.view(0, &[m, si])?;
    let u_s =
        ms.shared_u.as_ref().context("shared_u scratch missing")?.view(0, &[m, si])?;
    let a_s =
        ms.shared_a.as_ref().context("shared_a scratch missing")?.view(0, &[m, si])?;
    dispatch_linear_pass(
        ctx,
        pass,
        sg,
        inp,
        &g_s,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        pass,
        su,
        inp,
        &u_s,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    {
        let p = open_pass(ctx, pass)?;
        elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
        p.level_barrier(&[&a_s])?;
    }
    dispatch_linear_pass(
        ctx,
        pass,
        sd,
        &a_s,
        shared_buf,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    if let Some(seg) = &m_cfg.shared_expert_gate {
        dispatch_linear_pass(
            ctx,
            pass,
            seg,
            inp,
            shared_gate_f32,
            m,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_moe_block<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    m_cfg: &LoadedMoe,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    ms: &MoeScratch,
) -> Result<()> {
    let e = m_cfg.num_experts;
    let k = m_cfg.top_k;
    let inter = m_cfg.intermediate_size;

    let router_logits = ms.router_logits.view(0, &[m, e])?;
    let topk_idx = ms.topk_idx.view(0, &[m, k])?;
    let topk_scores = ms.topk_scores.view(0, &[m, k])?;
    let expert_act = ms.expert_act.view(0, &[m * k, inter])?;
    let shared_buf = ms.shared_buf.view(0, &[m, h])?;
    let shared_zero_buf = ms.shared_zero_buf.view(0, &[m, h])?;
    let shared_gate_f32 = ms.shared_gate_f32.view(0, &[m])?;
    let shared_gate_open = ms.shared_gate_open.view(0, &[m])?;

    let scratch_bytes = dequant_scratch.byte_len();
    let f32_scratch_elems = f32_gemm_scratch.numel();

    // Decode/verify MoE wave fusion: when router and shared expert input
    // projections all route through GGUF GEMV (zero scratch usage), launch them
    // in one unbarriered wave, then overlap top-k selection with either fused
    // SwiGLU+Q8_0 shared_down or shared silu_mul_bf16 before a single barrier.
    let mut shared_act_ready: Option<Tensor> = None;
    let mut shared_down_done = false;
    let fused_wave1 = if let (Some(sg), Some(su), Some(sd)) =
        (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        && let (Some(rq), Some(sgq), Some(suq)) = (
            gguf_part_if_gemv(
                ctx,
                &m_cfg.router,
                inp,
                m,
                DType::F32,
                scratch_bytes,
                f32_scratch_elems,
            ),
            gguf_part_if_gemv(
                ctx,
                sg,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            ),
            gguf_part_if_gemv(
                ctx,
                su,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            ),
        ) {
        let seg_part = match &m_cfg.shared_expert_gate {
            Some(seg) => gguf_part_if_gemv(
                ctx,
                seg,
                inp,
                m,
                DType::F32,
                scratch_bytes,
                f32_scratch_elems,
            ),
            None => None,
        };
        if m_cfg.shared_expert_gate.is_none() || seg_part.is_some() {
            let si = sg.out_features();
            let g_s = ms
                .shared_g
                .as_ref()
                .context("shared_g scratch missing")?
                .view(0, &[m, si])?;
            let u_s = ms
                .shared_u
                .as_ref()
                .context("shared_u scratch missing")?
                .view(0, &[m, si])?;
            let a_s = ms
                .shared_a
                .as_ref()
                .context("shared_a scratch missing")?
                .view(0, &[m, si])?;
            let mut wave1: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(4);
            wave1.push((rq, &router_logits));
            wave1.push((sgq, &g_s));
            wave1.push((suq, &u_s));
            if let Some(segq) = seg_part {
                wave1.push((segq, &shared_gate_f32));
            }
            let p = open_pass(ctx, pass)?;
            dispatch_gguf_gemv_grouped(ctx, p, inp, &wave1, m)?;
            if seg_part.is_some() {
                p.level_barrier(&[&router_logits, &g_s, &u_s, &shared_gate_f32])?;
            } else {
                p.level_barrier(&[&router_logits, &g_s, &u_s])?;
            }
            if m == 1 {
                let rl1 = router_logits.view(0, &[e])?;
                let idx1 = topk_idx.view(0, &[k])?;
                let sc1 = topk_scores.view(0, &[k])?;
                moe::moe_router_topk(ctx, p, &rl1, &idx1, &sc1, m_cfg.norm_topk_prob)?;
            } else {
                moe::moe_router_topk_rows(
                    ctx,
                    p,
                    &router_logits,
                    &topk_idx,
                    &topk_scores,
                    m_cfg.norm_topk_prob,
                )?;
            }
            #[cfg(target_os = "linux")]
            let fused_sd = match sd {
                LinearWeights::Gguf(gw)
                    if gw.parts.len() == 1
                        && qwen_gguf::gemv_q8_0_from_swiglu_supported(
                            ctx,
                            &gw.parts[0],
                            &g_s,
                            &u_s,
                            m,
                        ) =>
                {
                    Some(&gw.parts[0])
                }
                _ => None,
            };
            #[cfg(not(target_os = "linux"))]
            let fused_sd: Option<&QWeight> = None;
            if let Some(sdq) = fused_sd {
                #[cfg(target_os = "linux")]
                qwen_gguf::gemv_q8_0_from_swiglu(
                    ctx,
                    p,
                    &g_s,
                    &u_s,
                    sdq,
                    &shared_buf,
                    m,
                )?;
                let _ = sdq;
                shared_down_done = true;
                p.level_barrier(&[&topk_idx, &topk_scores, &shared_buf])?;
            } else {
                elementwise::silu_mul_bf16(ctx, p, &g_s, &u_s, &a_s)?;
                p.level_barrier(&[&topk_idx, &topk_scores, &a_s])?;
                shared_act_ready = Some(a_s);
            }
            true
        } else {
            false
        }
    } else {
        false
    };

    if !fused_wave1 {
        dispatch_linear_pass(
            ctx,
            pass,
            &m_cfg.router,
            inp,
            &router_logits,
            m,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
        let p = open_pass(ctx, pass)?;
        if m == 1 {
            let rl1 = router_logits.view(0, &[e])?;
            let idx1 = topk_idx.view(0, &[k])?;
            let sc1 = topk_scores.view(0, &[k])?;
            moe::moe_router_topk(ctx, p, &rl1, &idx1, &sc1, m_cfg.norm_topk_prob)?;
        } else {
            moe::moe_router_topk_rows(
                ctx,
                p,
                &router_logits,
                &topk_idx,
                &topk_scores,
                m_cfg.norm_topk_prob,
            )?;
        }
        p.level_barrier(&[&topk_idx, &topk_scores])?;
    }

    let finish_shared = |pass: &mut Option<ComputePass<'a>>| -> Result<bool> {
        if shared_down_done {
            return Ok(true);
        }
        if let Some(a_s) = &shared_act_ready {
            let sd = m_cfg.shared_down.as_ref().context("shared_down missing")?;
            dispatch_linear_pass(
                ctx,
                pass,
                sd,
                a_s,
                &shared_buf,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            )?;
            return Ok(true);
        }
        dispatch_shared_expert(
            ctx,
            pass,
            m_cfg,
            inp,
            m,
            dequant_scratch,
            f32_gemm_scratch,
            &shared_buf,
            &shared_gate_f32,
            ms,
        )
    };

    #[cfg(target_os = "linux")]
    let ext_moe_ok = match (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down) {
        (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) => {
            g.mode() == QuantMode::Affine
                && u.mode() == QuantMode::Affine
                && d.mode() == QuantMode::Affine
                && matches!(g.bits, 2 | 3 | 5 | 6)
                && u.bits == g.bits
                && u.group_size == g.group_size
                && matches!(d.bits, 2 | 3 | 5 | 6)
                && matches!(g.group_size, 32 | 64 | 128)
                && matches!(d.group_size, 32 | 64 | 128)
        }
        _ => false,
    };
    #[cfg(target_os = "linux")]
    if ext_moe_ok {
        let (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) = (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        else {
            unreachable!()
        };
        {
            let p = open_pass(ctx, pass)?;
            mlx_ext::moe_mlx_gate_up_ext(
                ctx,
                p,
                &g.codes,
                &g.scales,
                &g.biases,
                &u.codes,
                &u.scales,
                &u.biases,
                g.bits,
                g.group_size,
                h,
                inter,
                inp,
                &topk_idx,
                &expert_act,
            )?;
            p.level_barrier(&[&expert_act])?;
        }
        let has_shared = finish_shared(pass)?;
        let shared_gate = if m_cfg.shared_expert_gate.is_some() {
            &shared_gate_f32
        } else {
            &shared_gate_open
        };
        let shared_pair = has_shared.then_some((&shared_buf, shared_gate));
        let p = open_pass(ctx, pass)?;
        mlx_ext::moe_mlx_down_combine_ext(
            ctx,
            p,
            &d.codes,
            &d.scales,
            &d.biases,
            d.bits,
            d.group_size,
            inter,
            h,
            &expert_act,
            &topk_idx,
            &topk_scores,
            shared_pair,
            out,
        )?;
        return p.memory_barrier();
    }

    let affine_ok = match (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down) {
        (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) => {
            let bits_ok = if cfg!(target_os = "linux") {
                g.mode() == QuantMode::Affine
                    && u.mode() == QuantMode::Affine
                    && d.mode() == QuantMode::Affine
                    && g.bits == u.bits
                    && g.bits == d.bits
                    && matches!(g.bits, 4 | 8)
            } else {
                g.mode() == QuantMode::Affine
                    && u.mode() == QuantMode::Affine
                    && d.mode() == QuantMode::Affine
                    && g.bits == 4
                    && u.bits == 4
                    && d.bits == 4
            };
            bits_ok
                && g.group_size.is_multiple_of(32)
                && u.group_size.is_multiple_of(32)
                && d.group_size.is_multiple_of(32)
                && m == 1
        }
        _ => false,
    };

    if affine_ok {
        let (
            LinearWeights::Affine(g),
            LinearWeights::Affine(u),
            LinearWeights::Affine(d),
        ) = (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        else {
            unreachable!()
        };
        {
            let p = open_pass(ctx, pass)?;
            moe::moe_gather_gemv_gate_up(
                ctx,
                p,
                g,
                u,
                inter,
                inp,
                &topk_idx,
                &expert_act,
            )?;
            p.level_barrier(&[&expert_act])?;
        }
        let has_shared = finish_shared(pass)?;
        let shared_gate = if m_cfg.shared_expert_gate.is_some() {
            &shared_gate_f32
        } else {
            &shared_gate_open
        };
        let shared_pair = has_shared.then_some((&shared_buf, shared_gate));
        let out1 = out.view(0, &[h])?;
        let idx1 = topk_idx.view(0, &[k])?;
        let sc1 = topk_scores.view(0, &[k])?;
        let p = open_pass(ctx, pass)?;
        moe::moe_gather_gemv_down_combine(
            ctx,
            p,
            d,
            h,
            &expert_act,
            &idx1,
            &sc1,
            shared_pair,
            &out1,
        )?;
        return p.memory_barrier();
    }

    if let (LinearWeights::Gguf(g), LinearWeights::Gguf(u), LinearWeights::Gguf(d)) =
        (&m_cfg.expert_gate, &m_cfg.expert_up, &m_cfg.expert_down)
        && g.parts.len() == 1
        && u.parts.len() == 1
        && d.parts.len() == 1
    {
        let (gq, uq, dq) = (&g.parts[0], &u.parts[0], &d.parts[0]);
        let shapes_match = gq.ty == uq.ty
            && gq.cols == uq.cols
            && gq.row_bytes == uq.row_bytes
            && gq.rows == e * inter
            && uq.rows == e * inter
            && dq.rows == e * h
            && inter <= dq.cols
            && inter > 0
            && h > 0
            && e > 0;
        #[cfg(target_os = "linux")]
        let grouped_i8 = m >= 16
            && shapes_match
            && e <= 512
            && ctx.matrix16_int8()
            && qwen_gguf::i8_moe_enabled(ctx)
            && qwen_gguf::moe_grouped_i8_supports(gq.ty, dq.ty)
            && inter == dq.cols
            && inter.is_multiple_of(if dq.ty == GgmlType::Q2K { 64 } else { 32 })
            && h.is_multiple_of(64)
            && gq.cols.is_multiple_of(
                if matches!(gq.ty, GgmlType::Q4K | GgmlType::Q2K | GgmlType::Iq2Xxs) {
                    256
                } else {
                    64
                },
            )
            && dq.cols.is_multiple_of(
                if matches!(dq.ty, GgmlType::Q4K | GgmlType::Q2K) { 256 } else { 64 },
            )
            && gq.t.binding().1.is_multiple_of(2)
            && uq.t.binding().1.is_multiple_of(2)
            && dq.t.binding().1.is_multiple_of(2)
            && dequant_scratch.binding().1.is_multiple_of(8)
            && qwen_gguf::moe_grouped_i8_x_bytes_for(m, gq.cols, gq.ty)
                .is_some_and(|need| dequant_scratch.byte_len() >= need)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| {
                sc.capacity() >= m * k
                    && sc.act.binding().1.is_multiple_of(8)
                    && qwen_gguf::moe_grouped_i8_x_bytes_for(
                        sc.capacity(),
                        inter,
                        dq.ty,
                    )
                    .is_some_and(|need| sc.act.byte_len() >= need)
            });
        #[cfg(not(target_os = "linux"))]
        let grouped_i8 = false;
        let grouped_cmat = m > 1
            && shapes_match
            && e <= 512
            && ctx.matrix_units()
            && qwen_gguf::moe_grouped_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(64)
            && dq.cols.is_multiple_of(64)
            && inter.is_multiple_of(32)
            && h.is_multiple_of(64)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| sc.capacity() >= m * k);
        let grouped_sgemm = m > 1
            && shapes_match
            && e <= 512
            && !ctx.matrix_units()
            && qwen_gguf::moe_grouped_sgemm_supports(gq.ty, dq.ty)
            && gq.cols.is_multiple_of(32)
            && dq.cols.is_multiple_of(32)
            && ms.gguf_group(dq.cols, h).is_some_and(|sc| sc.capacity() >= m * k);
        if grouped_i8 || grouped_cmat || grouped_sgemm {
            let has_shared = finish_shared(pass)?;
            let shared = if has_shared {
                let sg = if m_cfg.shared_expert_gate.is_some() {
                    &shared_gate_f32
                } else {
                    &shared_gate_open
                };
                qwen_gguf::SharedAdd { out: &shared_buf, gate: sg }
            } else {
                qwen_gguf::SharedAdd { out: &shared_zero_buf, gate: &shared_gate_open }
            };
            let sc = ms.gguf_group(dq.cols, h).context("MoE group scratch missing")?;
            let p = open_pass(ctx, pass)?;
            #[cfg(target_os = "linux")]
            if grouped_i8 {
                qwen_gguf::moe_grouped_i8(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    dequant_scratch,
                    None,
                    m,
                    k,
                    e,
                )?;
                return p.memory_barrier();
            }
            if grouped_cmat {
                qwen_gguf::moe_grouped(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    None,
                    m,
                    k,
                    e,
                )?;
            } else {
                qwen_gguf::moe_grouped_sgemm(
                    ctx,
                    p,
                    gq,
                    uq,
                    dq,
                    inter,
                    h,
                    inp,
                    &topk_idx,
                    &topk_scores,
                    shared,
                    out,
                    sc,
                    None,
                    m,
                    k,
                    e,
                )?;
            }
            return p.memory_barrier();
        }
        let ungrouped_ok = shapes_match
            && gguf_moe_gate_up_supports(gq.ty)
            && gguf_moe_down_supports(dq.ty)
            && gq.cols.is_multiple_of(32)
            && inter.is_multiple_of(32);
        if ungrouped_ok {
            let has_shared = if shared_down_done {
                let p = open_pass(ctx, pass)?;
                qwen_gguf::moe_gate_up(
                    ctx,
                    p,
                    gq,
                    uq,
                    inter,
                    inp,
                    &topk_idx,
                    &expert_act,
                    m,
                    k,
                )?;
                p.level_barrier(&[&expert_act])?;
                true
            } else if let Some(a_s) = &shared_act_ready
                && let Some(sd) = &m_cfg.shared_down
                && linear_uses_gpu_for(
                    ctx,
                    sd,
                    a_s,
                    m,
                    shared_buf.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                )
            {
                let p = open_pass(ctx, pass)?;
                qwen_gguf::moe_gate_up(
                    ctx,
                    p,
                    gq,
                    uq,
                    inter,
                    inp,
                    &topk_idx,
                    &expert_act,
                    m,
                    k,
                )?;
                dispatch_linear(
                    ctx,
                    p,
                    sd,
                    a_s,
                    &shared_buf,
                    m,
                    dequant_scratch,
                    f32_gemm_scratch,
                )?;
                p.level_barrier(&[&expert_act, &shared_buf])?;
                true
            } else {
                {
                    let p = open_pass(ctx, pass)?;
                    qwen_gguf::moe_gate_up(
                        ctx,
                        p,
                        gq,
                        uq,
                        inter,
                        inp,
                        &topk_idx,
                        &expert_act,
                        m,
                        k,
                    )?;
                    p.level_barrier(&[&expert_act])?;
                }
                finish_shared(pass)?
            };
            let shared = has_shared.then(|| {
                let sg = if m_cfg.shared_expert_gate.is_some() {
                    &shared_gate_f32
                } else {
                    &shared_gate_open
                };
                qwen_gguf::SharedAdd { out: &shared_buf, gate: sg }
            });
            let p = open_pass(ctx, pass)?;
            qwen_gguf::moe_down(
                ctx,
                p,
                dq,
                inter,
                h,
                &expert_act,
                &topk_idx,
                &topk_scores,
                shared,
                out,
                m,
                k,
            )?;
            return p.memory_barrier();
        }
    }

    // Exact f32 fallback for unsupported expert formats or tiny synthetic dims.
    flush_pass(pass)?;
    let indices = topk_idx.to_u32()?;
    let scores = topk_scores.to_f32()?;
    let inp_f32 = inp.to_f32()?;
    let mut out_f32 = vec![0.0f32; m * h];
    for r in 0..m {
        let x_row = &inp_f32[r * h..(r + 1) * h];
        let acc = &mut out_f32[r * h..(r + 1) * h];
        for s in 0..k {
            let ex = indices[r * k + s] as usize;
            let w_s = scores[r * k + s];
            let mut gate_v = vec![0.0f32; inter];
            let mut up_v = vec![0.0f32; inter];
            let mut act_v = vec![0.0f32; inter];
            matvec_linear_rows(
                &m_cfg.expert_gate,
                ex * inter,
                inter,
                x_row,
                &mut gate_v,
            )?;
            matvec_linear_rows(&m_cfg.expert_up, ex * inter, inter, x_row, &mut up_v)?;
            for i in 0..inter {
                let gv = gate_v[i];
                act_v[i] = (gv / (1.0 + (-gv).exp())) * up_v[i];
            }
            let mut down_v = vec![0.0f32; h];
            matvec_linear_rows(&m_cfg.expert_down, ex * h, h, &act_v, &mut down_v)?;
            for i in 0..h {
                acc[i] += w_s * down_v[i];
            }
        }
        if let (Some(sg), Some(su), Some(sd)) =
            (&m_cfg.shared_gate, &m_cfg.shared_up, &m_cfg.shared_down)
        {
            let si = sg.out_features();
            let mut g_v = vec![0.0f32; si];
            let mut u_v = vec![0.0f32; si];
            let mut a_v = vec![0.0f32; si];
            let mut d_v = vec![0.0f32; h];
            matvec_linear_rows(sg, 0, si, x_row, &mut g_v)?;
            matvec_linear_rows(su, 0, si, x_row, &mut u_v)?;
            for i in 0..si {
                let gv = g_v[i];
                a_v[i] = (gv / (1.0 + (-gv).exp())) * u_v[i];
            }
            matvec_linear_rows(sd, 0, h, &a_v, &mut d_v)?;
            let scale = if let Some(seg) = &m_cfg.shared_expert_gate {
                let mut sg_out = [0.0f32; 1];
                matvec_linear_rows(seg, 0, 1, x_row, &mut sg_out)?;
                1.0 / (1.0 + (-sg_out[0]).exp())
            } else {
                1.0
            };
            for i in 0..h {
                acc[i] += scale * d_v[i];
            }
        }
    }
    let out_bf16: Vec<bf16> = out_f32.into_iter().map(bf16::from_f32).collect();
    out.write_bytes(bytemuck::cast_slice(&out_bf16))
}

fn matvec_linear_rows(
    w: &LinearWeights,
    row_start: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let k = x.len();
    match w {
        LinearWeights::Affine(qw) => {
            let mut row_buf = vec![bf16::from_f32(0.0); k];
            for (r, slot) in out.iter_mut().take(rows).enumerate() {
                dequant_affine_row_into(qw, row_start + r, &mut row_buf)?;
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += row_buf[i].to_f32() * x[i];
                }
                *slot = acc;
            }
        }
        LinearWeights::Gguf(gw) => {
            let mut remaining = rows;
            let mut cur_start = row_start;
            let mut out_off = 0usize;
            for q in &gw.parts {
                if cur_start >= q.rows {
                    cur_start -= q.rows;
                    continue;
                }
                let take = remaining.min(q.rows - cur_start);
                let mut row_f = vec![0.0f32; k];
                for r in 0..take {
                    let start = (cur_start + r) * q.row_bytes;
                    gguf::dequantize(
                        q.ty,
                        &q.t.raw_bytes()[start..start + q.row_bytes],
                        &mut row_f,
                    )?;
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += row_f[i] * x[i];
                    }
                    out[out_off + r] = acc;
                }
                out_off += take;
                remaining -= take;
                cur_start = 0;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn dequant_affine_row_into(
    qw: &QuantWeights,
    row: usize,
    dst: &mut [bf16],
) -> Result<()> {
    let k = qw.in_features();
    ensure!(dst.len() == k, "row buffer len {} != K {k}", dst.len());
    if qw.mode() == QuantMode::Mxfp8 {
        let groups = k / 32;
        let code_bytes = qw.codes.raw_bytes();
        let scale_bytes = qw.scales.raw_bytes();
        let c_row = &code_bytes[row * k..(row + 1) * k];
        let s_row = &scale_bytes[row * groups..(row + 1) * groups];
        for (i, d) in dst.iter_mut().enumerate() {
            let b = c_row[i];
            let s = match s_row[i / 32] {
                0 => f32::from_bits(0x0040_0000),
                255 => f32::NAN,
                e => f32::from_bits(u32::from(e) << 23),
            };
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0x0f;
            let man = f32::from(b & 0x07);
            let q = if exp == 15 && (b & 0x07) == 7 {
                f32::NAN
            } else if exp == 0 {
                sign * man * f32::from_bits((127 - 9) << 23)
            } else {
                sign * (1.0 + man / 8.0)
                    * f32::from_bits((127 + u32::from(exp) - 7) << 23)
            };
            *d = bf16::from_f32(q * s);
        }
        return Ok(());
    }
    let gs = qw.group_size;
    let groups = k / gs;
    let words = qw.codes.shape()[1];
    let codes: &[u32] = bytemuck::cast_slice(qw.codes.raw_bytes());
    let scales: &[bf16] = bytemuck::cast_slice(qw.scales.raw_bytes());
    let biases: &[bf16] = bytemuck::cast_slice(qw.biases.raw_bytes());
    let c_row = &codes[row * words..(row + 1) * words];
    let s_row = &scales[row * groups..(row + 1) * groups];
    let b_row = &biases[row * groups..(row + 1) * groups];
    let bits = qw.bits;
    let mask = (1u32 << bits) - 1;
    for (i, d) in dst.iter_mut().enumerate() {
        let g = i / gs;
        let bit_pos = i * bits;
        let w_idx = bit_pos >> 5;
        let bit_off = bit_pos & 31;
        let mut q = (c_row[w_idx] >> bit_off) & mask;
        if bit_off + bits > 32 {
            q |= (c_row[w_idx + 1] << (32 - bit_off)) & mask;
        }
        let w = s_row[g].to_f32() * (q as f32) + b_row[g].to_f32();
        *d = bf16::from_f32(w);
    }
    Ok(())
}

fn split_cols_host(src: &Tensor, dsts: &[&Tensor], m: usize) -> Result<()> {
    let total: usize = src.numel() / m;
    let raw: &[bf16] = bytemuck::cast_slice(src.raw_bytes());
    let mut col_off = 0usize;
    for d in dsts {
        let w = d.numel() / m;
        let mut out = vec![bf16::from_f32(0.0); m * w];
        for r in 0..m {
            out[r * w..(r + 1) * w]
                .copy_from_slice(&raw[r * total + col_off..r * total + col_off + w]);
        }
        d.write_bytes(bytemuck::cast_slice(&out))?;
        col_off += w;
    }
    Ok(())
}

/// Guard that drains any pending Linux ANE passes on exit or early error.
#[cfg(target_os = "linux")]
struct AneRingGuard<'a>(Option<crate::ane_ffn::PendingRing<'a>>);

#[cfg(target_os = "linux")]
impl<'a> AneRingGuard<'a> {
    fn finish(&mut self, pass: &mut Option<ComputePass<'a>>) -> Result<()> {
        if let Some(mut ring) = self.0.take() {
            if let Some(p) = pass.take() {
                ring.push(p.commit()?)?;
            }
            ring.wait_all()?;
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for AneRingGuard<'_> {
    fn drop(&mut self) {
        if let Some(ring) = self.0.take() {
            let _ = ring.wait_all();
        }
    }
}

/// Selected Linux ANE dense SwiGLU FFN dispatch mode for one prefill chunk.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DenseFfnAneDispatch {
    /// Channel-split (`i_gpu > 0`): ANE runs `0..i_ane` while GPU runs
    /// `i_ane..ff` concurrently and accumulates into `sout_f32`.
    ChannelSplit,
    /// Token-split (`i_gpu == 0`, `ane_rows < m`): ANE runs rows `0..ane_rows`
    /// while GPU runs rows `ane_rows..m` directly into BF16 `out_bf`
    /// concurrently (`ane_rows == 0` runs GPU-only).
    TokenSplit { ane_rows: usize },
    /// Full ANE (`i_gpu == 0`, `ane_rows == m` or GPU tail unsupported):
    /// falls back to `AneDenseFfn::run_ffn_layer`.
    FullAne,
}

/// Chooses between channel-split, simultaneous token-split, and full-ANE
/// execution for a dense SwiGLU FFN layer.
#[cfg(target_os = "linux")]
fn plan_dense_ffn_ane_dispatch(
    i_gpu: usize,
    has_channel_slice: bool,
    m: usize,
    token_split_rows: usize,
    gpu_tail_ok: bool,
) -> DenseFfnAneDispatch {
    if i_gpu > 0 && has_channel_slice {
        return DenseFfnAneDispatch::ChannelSplit;
    }
    if i_gpu == 0 && token_split_rows < m && gpu_tail_ok {
        return DenseFfnAneDispatch::TokenSplit { ane_rows: token_split_rows };
    }
    DenseFfnAneDispatch::FullAne
}

/// Matched dense SwiGLU FFN sequence (`gate` + `up` -> `SiluMul` -> `down`)
/// in either fused (3-op) or unfused (4-op) GGUF form.
#[cfg(target_os = "linux")]
struct DenseFfnMatch<'a> {
    inp_name: &'a str,
    gate_name: &'a str,
    up_name: &'a str,
    act_name: &'a str,
    out_name: &'a str,
    gate_weight: &'a QWeight,
    up_weight: &'a QWeight,
    down_weight: &'a QWeight,
    ops_consumed: usize,
}

/// Checks whether a matched dense SwiGLU FFN's full-channel GGUF weights and
/// intermediate activation names can safely run the `[split..m)` GPU tail slice
/// concurrently with ANE.
#[cfg(target_os = "linux")]
fn dense_ffn_token_split_gpu_ok(
    ctx: &MetalContext,
    ffn: &DenseFfnMatch<'_>,
    inp_bf: &Tensor,
    m_gpu: usize,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    if m_gpu == 0
        || ffn.gate_name == ffn.up_name
        || ffn.gate_name == ffn.inp_name
        || ffn.up_name == ffn.inp_name
        || ffn.act_name == ffn.inp_name
        || ffn.gate_name == ffn.out_name
        || ffn.up_name == ffn.out_name
        || ffn.act_name == ffn.out_name
        || ffn.gate_weight.rows != ffn.up_weight.rows
        || ffn.gate_weight.rows != ffn.down_weight.cols
    {
        return false;
    }
    qweight_route(
        ctx,
        ffn.gate_weight,
        inp_bf,
        m_gpu,
        DType::BF16,
        scratch_bytes,
        f32_scratch_elems,
    )
    .is_some()
        && qweight_route(
            ctx,
            ffn.up_weight,
            inp_bf,
            m_gpu,
            DType::BF16,
            scratch_bytes,
            f32_scratch_elems,
        )
        .is_some()
        && qweight_route(
            ctx,
            ffn.down_weight,
            inp_bf,
            m_gpu,
            DType::BF16,
            scratch_bytes,
            f32_scratch_elems,
        )
        .is_some()
}

/// Matches a dense SwiGLU FFN sequence (`gate` + `up` -> `SiluMul` -> `down`)
/// starting at `op_idx` in either fused (3-op) or unfused (4-op) form.
#[cfg(target_os = "linux")]
fn match_dense_ffn_at<'a>(
    ops: &'a [LoadedOp],
    op_idx: usize,
) -> Option<DenseFfnMatch<'a>> {
    if op_idx + 2 < ops.len()
        && let (
            LoadedOp::FusedLinear {
                input,
                outputs,
                weight: LinearWeights::Gguf(gw),
                ..
            },
            LoadedOp::SiluMul { gate, up, output: act_out },
            LoadedOp::Linear {
                input: down_in,
                output: ffn_out,
                weight: LinearWeights::Gguf(dw),
                bias: None,
            },
        ) = (&ops[op_idx], &ops[op_idx + 1], &ops[op_idx + 2])
        && outputs.len() == 2
        && gw.parts.len() == 2
        && dw.parts.len() == 1
        && down_in == act_out
    {
        if gate == &outputs[0].0 && up == &outputs[1].0 {
            return Some(DenseFfnMatch {
                inp_name: input.as_str(),
                gate_name: outputs[0].0.as_str(),
                up_name: outputs[1].0.as_str(),
                act_name: act_out.as_str(),
                out_name: ffn_out.as_str(),
                gate_weight: &gw.parts[0],
                up_weight: &gw.parts[1],
                down_weight: &dw.parts[0],
                ops_consumed: 3,
            });
        }
        if gate == &outputs[1].0 && up == &outputs[0].0 {
            return Some(DenseFfnMatch {
                inp_name: input.as_str(),
                gate_name: outputs[1].0.as_str(),
                up_name: outputs[0].0.as_str(),
                act_name: act_out.as_str(),
                out_name: ffn_out.as_str(),
                gate_weight: &gw.parts[1],
                up_weight: &gw.parts[0],
                down_weight: &dw.parts[0],
                ops_consumed: 3,
            });
        }
    }
    if op_idx + 3 < ops.len()
        && let (
            LoadedOp::Linear {
                input: g_in,
                output: g_out,
                weight: LinearWeights::Gguf(gw),
                bias: None,
            },
            LoadedOp::Linear {
                input: u_in,
                output: u_out,
                weight: LinearWeights::Gguf(uw),
                bias: None,
            },
            LoadedOp::SiluMul { gate, up, output: act_out },
            LoadedOp::Linear {
                input: down_in,
                output: ffn_out,
                weight: LinearWeights::Gguf(dw),
                bias: None,
            },
        ) = (&ops[op_idx], &ops[op_idx + 1], &ops[op_idx + 2], &ops[op_idx + 3])
        && g_in == u_in
        && gw.parts.len() == 1
        && uw.parts.len() == 1
        && dw.parts.len() == 1
        && down_in == act_out
    {
        if gate == g_out && up == u_out {
            return Some(DenseFfnMatch {
                inp_name: g_in.as_str(),
                gate_name: g_out.as_str(),
                up_name: u_out.as_str(),
                act_name: act_out.as_str(),
                out_name: ffn_out.as_str(),
                gate_weight: &gw.parts[0],
                up_weight: &uw.parts[0],
                down_weight: &dw.parts[0],
                ops_consumed: 4,
            });
        }
        if gate == u_out && up == g_out {
            return Some(DenseFfnMatch {
                inp_name: g_in.as_str(),
                gate_name: u_out.as_str(),
                up_name: g_out.as_str(),
                act_name: act_out.as_str(),
                out_name: ffn_out.as_str(),
                gate_weight: &uw.parts[0],
                up_weight: &gw.parts[0],
                down_weight: &dw.parts[0],
                ops_consumed: 4,
            });
        }
    }
    None
}

/// Extracts `(gate, up, down)` GGUF `QWeight` references from a dense SwiGLU
/// layer for ANE/GPU channel-split slicing.
#[cfg(target_os = "linux")]
pub(super) fn find_dense_ffn_qweights(
    ops: &[LoadedOp],
) -> Option<(&QWeight, &QWeight, &QWeight)> {
    (0..ops.len()).find_map(|op_idx| {
        let m = match_dense_ffn_at(ops, op_idx)?;
        Some((m.gate_weight, m.up_weight, m.down_weight))
    })
}

/// Matched full-attention dense mixer sequence (`q`/`k`/`v` projections in
/// fused or unfused form, followed by `SplitQGate -> QkNorm -> Rope ->
/// GqaAttention -> Linear(o)`).
#[cfg(target_os = "linux")]
pub(super) struct DenseAttnMatch<'a> {
    inp_name: &'a str,
    q_name: &'a str,
    k_name: &'a str,
    v_name: &'a str,
    attn_out_name: &'a str,
    o_out_name: &'a str,
    o_weight: &'a LinearWeights,
    kv_index: usize,
    pub(super) num_q_heads: usize,
    pub(super) num_kv_heads: usize,
    pub(super) head_dim: usize,
    rot: usize,
    eps: f32,
    scale: f32,
    ops_consumed: usize,
}

/// Matches a Qwen3.5/3.6 gated full-attention block starting at `op_idx`
/// regardless of how `optimize_spec_gguf` partitioned `attn_q`/`attn_k`/
/// `attn_v` across `Linear` and `FusedLinear` ops.
#[cfg(target_os = "linux")]
pub(super) fn match_dense_attn_at<'a>(
    ops: &'a [LoadedOp],
    op_idx: usize,
    hidden: usize,
) -> Option<DenseAttnMatch<'a>> {
    let mut proj_end = op_idx;
    let mut inp_name: Option<&'a str> = None;
    let mut proj_outs: Vec<(&'a str, usize)> = Vec::with_capacity(3);
    while proj_end < ops.len() && proj_outs.len() < 3 {
        match &ops[proj_end] {
            LoadedOp::Linear { input, output, weight, bias: None } => {
                if let Some(prev) = inp_name {
                    if prev != input.as_str() {
                        return None;
                    }
                } else {
                    inp_name = Some(input.as_str());
                }
                if output == input || proj_outs.iter().any(|&(o, _)| o == output) {
                    return None;
                }
                proj_outs.push((output.as_str(), weight.out_features()));
            }
            LoadedOp::FusedLinear { input, outputs, .. } => {
                if let Some(prev) = inp_name {
                    if prev != input.as_str() {
                        return None;
                    }
                } else {
                    inp_name = Some(input.as_str());
                }
                if proj_outs.len() + outputs.len() > 3 {
                    return None;
                }
                for (output, out_f) in outputs {
                    if output == input || proj_outs.iter().any(|&(o, _)| o == output) {
                        return None;
                    }
                    proj_outs.push((output.as_str(), *out_f));
                }
            }
            _ => break,
        }
        proj_end += 1;
    }
    let inp_name = inp_name?;
    if proj_outs.len() != 3 || proj_end + 4 >= ops.len() {
        return None;
    }
    let (
        LoadedOp::SplitQGate {
            input: sq_in,
            q: sq_q,
            gate: sq_gate,
            num_q_heads: sq_nq,
            head_dim: sq_hd,
        },
        LoadedOp::QkNorm {
            q: qn_q,
            k: qn_k,
            num_q_heads: qn_nq,
            num_kv_heads: qn_nkv,
            head_dim: qn_hd,
            eps,
            w_bias,
            ..
        },
        LoadedOp::Rope {
            q: rp_q,
            k: rp_k,
            head_dim: rp_hd,
            num_q_heads: rp_nq,
            num_kv_heads: rp_nkv,
            rot,
        },
        LoadedOp::GqaAttention {
            kv_index,
            shared_kv: false,
            q: ga_q,
            k: ga_k,
            v: ga_v,
            output: ga_out,
            num_q_heads: ga_nq,
            num_kv_heads: ga_nkv,
            head_dim: ga_hd,
            scale,
            sliding_window: None,
            logit_softcap: None,
            gate: Some(ga_gate),
        },
        LoadedOp::Linear { input: o_in, output: o_out, weight: o_weight, bias: None },
    ) = (
        &ops[proj_end],
        &ops[proj_end + 1],
        &ops[proj_end + 2],
        &ops[proj_end + 3],
        &ops[proj_end + 4],
    )
    else {
        return None;
    };
    if *sq_nq == 0
        || *qn_nkv == 0
        || *sq_nq != *qn_nq
        || *qn_nq != *rp_nq
        || *rp_nq != *ga_nq
        || *qn_nkv != *rp_nkv
        || *rp_nkv != *ga_nkv
        || *sq_hd != qwen36::HEAD_DIM
        || *qn_hd != qwen36::HEAD_DIM
        || *rp_hd != qwen36::HEAD_DIM
        || *ga_hd != qwen36::HEAD_DIM
        || sq_q != qn_q
        || qn_q != rp_q
        || rp_q != ga_q
        || qn_k != rp_k
        || rp_k != ga_k
        || sq_gate != ga_gate
        || sq_q == sq_gate
        || sq_q == qn_k
        || sq_gate == qn_k
        || ga_out != o_in
        || *w_bias != 0.0
        || *rot == 0
        || *rot > qwen36::HEAD_DIM
        || !rot.is_multiple_of(2)
        || o_weight.in_features() != sq_nq * sq_hd
        || o_weight.out_features() != hidden
        || sq_in == qn_k
        || sq_in == ga_v
        || qn_k == ga_v
    {
        return None;
    }
    let qg_w = 2 * sq_nq * sq_hd;
    let kv_w = qn_nkv * qn_hd;
    let has_out = |name: &str, width: usize| {
        proj_outs.iter().any(|&(o, w)| o == name && w == width)
    };
    if !has_out(sq_in.as_str(), qg_w)
        || !has_out(qn_k.as_str(), kv_w)
        || !has_out(ga_v.as_str(), kv_w)
    {
        return None;
    }
    Some(DenseAttnMatch {
        inp_name,
        q_name: sq_q.as_str(),
        k_name: qn_k.as_str(),
        v_name: ga_v.as_str(),
        attn_out_name: ga_out.as_str(),
        o_out_name: o_out.as_str(),
        o_weight,
        kv_index: *kv_index,
        num_q_heads: *sq_nq,
        num_kv_heads: *qn_nkv,
        head_dim: *sq_hd,
        rot: *rot,
        eps: *eps,
        scale: *scale,
        ops_consumed: (proj_end + 5) - op_idx,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block_layout<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    gdn: &LoadedGdn,
    runs: &[SessionRun<'_>],
    kv_count: usize,
    gdn_index: usize,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    h: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    scratch: Option<&GdnScratch>,
    snap_row: Option<usize>,
    gdn_replay: Option<&GdnReplayScratch>,
    #[cfg(target_os = "linux")] mut ane_ctx: Option<AneGdnCtx<'_, 'a>>,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let scratch_bytes = dequant_scratch.byte_len();
    let f32_scratch_elems = f32_gemm_scratch.numel();

    if gdn.head_dim == qwen36::GDN_DIM
        && gdn.conv_kernel == 4
        && gdn.k_heads > 0
        && gdn.v_heads.is_multiple_of(gdn.k_heads)
        && let Some(gdn_sc) = scratch
    {
        #[cfg(target_os = "linux")]
        let (use_ane_in, use_ane_out) = match ane_ctx.as_ref() {
            Some(ac) => {
                let common =
                    m <= ac.ane.chunk_m && runs.len() == 1 && snap_row.is_none();
                let u_in = common
                    && ac.ane.has_mixer_in(ac.layer_idx)
                    && ac.scratch.xn_f32.numel() >= m * h
                    && gdn_sc.tiled.as_ref().is_some_and(|gs| {
                        gs.qkv_f32.numel() >= m * qkv_dim
                            && gs.gate_f32.numel() >= m * v_dim
                    });
                let u_out = common
                    && ac.ane.has_mixer_out(ac.layer_idx)
                    && ac.scratch.sout_f32.numel() >= m * h
                    && ac
                        .scratch
                        .gdn_y_f32
                        .as_ref()
                        .is_some_and(|t| t.numel() >= m * v_dim);
                (u_in, u_out)
            }
            None => (false, false),
        };
        #[cfg(not(target_os = "linux"))]
        let (use_ane_in, use_ane_out) = (false, false);

        if gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.tiled
            && (use_ane_in
                || (gdn_f32_proj_gpu_ok(
                    ctx,
                    &gdn.qkv,
                    inp,
                    m,
                    scratch_bytes,
                    f32_scratch_elems,
                    gs.proj_bf16.numel(),
                ) && gdn_f32_proj_gpu_ok(
                    ctx,
                    &gdn.gate,
                    inp,
                    m,
                    scratch_bytes,
                    f32_scratch_elems,
                    gs.proj_bf16.numel(),
                )))
            && gdn_f32_proj_gpu_ok(
                ctx,
                &gdn.alpha,
                inp,
                m,
                scratch_bytes,
                f32_scratch_elems,
                gs.proj_bf16.numel(),
            )
            && gdn_f32_proj_gpu_ok(
                ctx,
                &gdn.beta,
                inp,
                m,
                scratch_bytes,
                f32_scratch_elems,
                gs.proj_bf16.numel(),
            )
        {
            let rep_buf = if snap_row.is_some() && m <= MAX_BATCH_ROWS {
                gdn_replay
                    .and_then(|r| r.layers.get(gdn_index))
                    .and_then(|o| o.as_ref())
            } else {
                None
            };
            let qkv_f =
                rep_buf.map_or(&gs.qkv_f32, |b| &b.qkv_f32).view(0, &[m * qkv_dim])?;
            let gate_f =
                rep_buf.map_or(&gs.gate_f32, |b| &b.gate_f32).view(0, &[m * v_dim])?;
            let alpha_f = rep_buf
                .map_or(&gs.alpha_f32, |b| &b.alpha_f32)
                .view(0, &[m * gdn.v_heads])?;
            let beta_f = rep_buf
                .map_or(&gs.beta_f32, |b| &b.beta_f32)
                .view(0, &[m * gdn.v_heads])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            #[cfg(target_os = "linux")]
            let y_f32 = if use_ane_out {
                Some(
                    ane_ctx
                        .as_ref()
                        .context("ANE GDN out missing ctx")?
                        .scratch
                        .gdn_y_f32
                        .as_ref()
                        .context("ANE GDN out missing y_f32")?
                        .view(0, &[m, v_dim])?,
                )
            } else {
                None
            };
            #[cfg(not(target_os = "linux"))]
            let y_f32: Option<Tensor> = None;
            let y_target = y_f32.as_ref().unwrap_or(&y_bf);

            #[cfg(target_os = "linux")]
            if use_ane_in && let Some(ac) = ane_ctx.as_mut() {
                let xn_f32 = ac.scratch.xn_f32.view(0, &[m, h])?;
                {
                    let p = open_pass(ctx, pass)?;
                    crate::kernels::dflash2::cast_bf16_to_f32(
                        ctx,
                        p,
                        inp,
                        &xn_f32,
                        m * h,
                    )?;
                    p.memory_barrier()?;
                }
                let owned_pass = pass.take().context("ANE GDN in missing pass")?;
                let next_pass = ac.ane.run_mixer_in(
                    ctx,
                    owned_pass,
                    ac.ring,
                    |c| c.begin_concurrent(),
                    ac.layer_idx,
                    &xn_f32,
                    m,
                    &[(&qkv_f, 0, qkv_dim), (&gate_f, qkv_dim, v_dim)],
                    |p| {
                        dispatch_linear(
                            ctx,
                            p,
                            &gdn.alpha,
                            inp,
                            &alpha_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                        )?;
                        if linear_uses_dequant_scratch(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ) || linear_uses_f32_scratch(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ) {
                            p.level_barrier(&[&alpha_f])?;
                        }
                        dispatch_linear(
                            ctx,
                            p,
                            &gdn.beta,
                            inp,
                            &beta_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                        )
                    },
                )?;
                *pass = Some(next_pass);
            }
            {
                let p = open_pass(ctx, pass)?;
                if !use_ane_in {
                    if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.qkv,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.gate,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.alpha,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                        gguf_part_if_gemv(
                            ctx,
                            &gdn.beta,
                            inp,
                            m,
                            DType::F32,
                            scratch_bytes,
                            f32_scratch_elems,
                        ),
                    ) {
                        dispatch_gguf_gemv_grouped(
                            ctx,
                            p,
                            inp,
                            &[
                                (qq, &qkv_f),
                                (qg, &gate_f),
                                (qa, &alpha_f),
                                (qb, &beta_f),
                            ],
                            m,
                        )?;
                    } else {
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.qkv,
                            inp,
                            &qkv_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&qkv_f])?;
                        }
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.gate,
                            inp,
                            &gate_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&gate_f])?;
                        }
                        if dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.alpha,
                            inp,
                            &alpha_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )? {
                            p.level_barrier(&[&alpha_f])?;
                        }
                        dispatch_gdn_f32_proj(
                            ctx,
                            p,
                            &gdn.beta,
                            inp,
                            &beta_f,
                            m,
                            dequant_scratch,
                            f32_gemm_scratch,
                            &gs.proj_bf16,
                        )?;
                    }
                    p.memory_barrier()?;
                }
                let params = qwen36::GdnParams {
                    conv_w: &gdn.conv_w_f32_ck,
                    ssm_a: &gdn.ssm_a_neg_exp_f32,
                    dt_bias: &gdn.dt_bias_f32,
                    norm: &gdn.norm_w_f32,
                };
                // Wave 1: run every session's recurrent step (or chunked scan)
                // in parallel against its disjoint state and activation slice.
                let mut off = 0usize;
                let mut any_short = false;
                for run in runs {
                    let st = gdn_slot(run.state, kv_count, gdn_index)?;
                    let state = qwen36::GdnState { conv: st.conv, s: st.state };
                    let snap = snap_row
                        .filter(|&row| run.len > 1 && row < run.len)
                        .and_then(|row| {
                            st.alt.map(|alt| qwen36::GdnSnapshot {
                                row,
                                conv: &alt.conv,
                                s: &alt.state,
                            })
                        });
                    let qkv_r = qkv_f.view(off * qkv_dim, &[run.len * qkv_dim])?;
                    let alpha_r =
                        alpha_f.view(off * gdn.v_heads, &[run.len * gdn.v_heads])?;
                    let beta_r =
                        beta_f.view(off * gdn.v_heads, &[run.len * gdn.v_heads])?;
                    let gate_r = gate_f.view(off * v_dim, &[run.len * v_dim])?;
                    let y_r = y_target.view(off * v_dim, &[run.len * v_dim])?;
                    if run.len <= 4 {
                        any_short = true;
                        qwen36::gdn_step(
                            ctx,
                            p,
                            &params,
                            &state,
                            snap.as_ref(),
                            &qkv_r,
                            &alpha_r,
                            &beta_r,
                            &gate_r,
                            &y_r,
                            run.len,
                            gdn.k_heads,
                            gdn.eps,
                        )?;
                    } else {
                        let c_r = gs.c_f32.view(off * qkv_dim, &[run.len * qkv_dim])?;
                        let o_r = gs.o_f32.view(off * v_dim, &[run.len * v_dim])?;
                        let gchunk_views = if runs.len() == 1
                            && snap.is_none()
                            && run.len >= qwen36::GDN_CHUNK_MIN_ROWS
                            && run.len <= gs.gchunk_max_m
                            && gdn.v_heads / gdn.k_heads <= 3
                            && let Some(gc) = &gs.gchunk
                        {
                            let shapes = qwen36::gdn_chunk_shapes(
                                run.len,
                                gdn.k_heads,
                                gdn.v_heads,
                            );
                            Some([
                                gc[0].view(0, &[shapes[0].0])?,
                                gc[1].view(0, &[shapes[1].0])?,
                                gc[2].view(0, &[shapes[2].0])?,
                                gc[3].view(0, &[shapes[3].0])?,
                                gc[4].view(0, &[shapes[4].0])?,
                            ])
                        } else {
                            None
                        };
                        let chunk_ref =
                            gchunk_views.as_ref().map(|[qkv, w, u, p, g]| {
                                qwen36::GdnChunk { qkv, w, u, p, g }
                            });
                        let m8_views = if runs.len() == 1
                            && snap.is_none()
                            && run.len >= qwen36::GDN_M8_CHUNK_MIN_ROWS
                            && run.len <= gs.m8_max_m
                            && let Some(mc) = &gs.m8_chunk
                        {
                            let shapes = qwen36::gdn_m8_chunk_shapes(
                                run.len,
                                gdn.k_heads,
                                gdn.v_heads,
                            );
                            Some([
                                mc[0].view(0, &[shapes[0].0])?,
                                mc[1].view(0, &[shapes[1].0])?,
                                mc[2].view(0, &[shapes[2].0])?,
                                mc[3].view(0, &[shapes[3].0])?,
                                mc[4].view(0, &[shapes[4].0])?,
                            ])
                        } else {
                            None
                        };
                        let gates_rows = if m8_views.is_some() {
                            run.len.next_multiple_of(qwen36::GDN_M8_CHUNK)
                        } else {
                            run.len
                        };
                        let gates_r = gs.gates_f32.view(
                            off * gdn.v_heads * 2,
                            &[gates_rows * gdn.v_heads * 2],
                        )?;
                        let m8_ref = m8_views.as_ref().map(
                            |[qkv_f16, tw_f16, u_f16, p_f16, g_cum]| {
                                qwen36::GdnM8Chunk {
                                    qkv_f16,
                                    tw_f16,
                                    u_f16,
                                    p_f16,
                                    g_cum,
                                }
                            },
                        );
                        let prep =
                            qwen36::GdnPrep { gates: &gates_r, m8: m8_ref.as_ref() };
                        qwen36::gdn_with_prep(
                            ctx,
                            p,
                            &params,
                            &state,
                            snap.as_ref(),
                            chunk_ref.as_ref(),
                            Some(&prep),
                            &qkv_r,
                            &alpha_r,
                            &beta_r,
                            &gate_r,
                            &c_r,
                            &o_r,
                            &y_r,
                            run.len,
                            gdn.k_heads,
                            gdn.eps,
                        )?;
                    }
                    off += run.len;
                }
                // Make `y` visible to `gdn.out` and finish reading `st.conv`
                // before `gdn_conv_window` updates it. `gdn_conv_window` only
                // reads `qkv_f` and writes `st.conv`, so it overlaps in parallel
                // with `gdn.out` (which reads `y_bf` and ends with its own
                // memory barrier, matching `qwen36/model.rs`).
                p.memory_barrier()?;
                // Wave 2: advance conv windows in parallel for all `len <= 4` runs.
                if any_short {
                    let mut off = 0usize;
                    for run in runs {
                        if run.len <= 4 {
                            let st = gdn_slot(run.state, kv_count, gdn_index)?;
                            let state = qwen36::GdnState { conv: st.conv, s: st.state };
                            let snap = snap_row
                                .filter(|&row| run.len > 1 && row < run.len)
                                .and_then(|row| {
                                    st.alt.map(|alt| qwen36::GdnSnapshot {
                                        row,
                                        conv: &alt.conv,
                                        s: &alt.state,
                                    })
                                });
                            let qkv_r =
                                qkv_f.view(off * qkv_dim, &[run.len * qkv_dim])?;
                            qwen36::gdn_conv_window(
                                ctx,
                                p,
                                &params,
                                &state,
                                snap.as_ref(),
                                &qkv_r,
                                run.len,
                            )?;
                        }
                        off += run.len;
                    }
                }
            }
            #[cfg(target_os = "linux")]
            if use_ane_out
                && let Some(ac) = ane_ctx.as_mut()
                && let Some(y_in) = y_f32.as_ref()
            {
                let sout_f32 = ac.scratch.sout_f32.view(0, &[m, h])?;
                let owned_pass = pass.take().context("ANE GDN out missing pass")?;
                let next_pass = ac.ane.run_mixer_out(
                    ctx,
                    owned_pass,
                    ac.ring,
                    |c| c.begin_concurrent(),
                    ac.layer_idx,
                    y_in,
                    &sout_f32,
                    m,
                )?;
                elementwise::cast_f32_to_bf16(ctx, &next_pass, &sout_f32, out)?;
                next_pass.memory_barrier()?;
                *pass = Some(next_pass);
                return Ok(());
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            );
        }

        ensure!(
            snap_row.is_none(),
            "GDN rollback snapshot requires tiled GPU GDN path"
        );

        if !gdn.tiled_key_heads
            && let Some(gs) = &gdn_sc.grouped
            && runs.iter().all(|r| {
                gdn_slot(r.state, kv_count, gdn_index)
                    .is_ok_and(|s| s.conv_bf16.is_some())
            })
            && (runs.len() == 1 || gdn.v_heads.is_multiple_of(2))
            && linear_uses_gpu_for(
                ctx,
                &gdn.qkv,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.gate,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.alpha,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
            && linear_uses_gpu_for(
                ctx,
                &gdn.beta,
                inp,
                m,
                DType::BF16,
                scratch_bytes,
                f32_scratch_elems,
            )
        {
            let qkv_bf = gs.qkv_bf16.view(0, &[m, qkv_dim])?;
            let conv_out_bf = gs.conv_out_bf16.view(0, &[m, qkv_dim])?;
            let gate_bf = gs.gate_bf16.view(0, &[m, v_dim])?;
            let alpha_bf = gs.alpha_bf16.view(0, &[m, gdn.v_heads])?;
            let beta_bf = gs.beta_bf16.view(0, &[m, gdn.v_heads])?;
            let y_bf = gs.y_bf16.view(0, &[m, v_dim])?;
            let scale = (gdn::GDN_HEAD_DIM as f32).sqrt().recip();
            {
                let p = open_pass(ctx, pass)?;
                if let (Some(qq), Some(qg), Some(qa), Some(qb)) = (
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                    gguf_part_if_gemv(
                        ctx,
                        &gdn.beta,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ),
                ) {
                    dispatch_gguf_gemv_grouped(
                        ctx,
                        p,
                        inp,
                        &[
                            (qq, &qkv_bf),
                            (qg, &gate_bf),
                            (qa, &alpha_bf),
                            (qb, &beta_bf),
                        ],
                        m,
                    )?;
                } else {
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.qkv,
                        inp,
                        &qkv_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.qkv,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&qkv_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.gate,
                        inp,
                        &gate_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.gate,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&gate_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.alpha,
                        inp,
                        &alpha_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                    if linear_uses_dequant_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) || linear_uses_f32_scratch(
                        ctx,
                        &gdn.alpha,
                        inp,
                        m,
                        DType::BF16,
                        scratch_bytes,
                        f32_scratch_elems,
                    ) {
                        p.level_barrier(&[&alpha_bf, f32_gemm_scratch])?;
                    }
                    dispatch_linear(
                        ctx,
                        p,
                        &gdn.beta,
                        inp,
                        &beta_bf,
                        m,
                        dequant_scratch,
                        f32_gemm_scratch,
                    )?;
                }
                p.memory_barrier()?;
                let all_single = runs.iter().all(|r| r.len == 1);
                if all_single {
                    let mut fallback_runs: Vec<(usize, GdnSlotRef<'_>)> = Vec::new();
                    for (off, run) in runs.iter().enumerate() {
                        let st = gdn_slot(run.state, kv_count, gdn_index)?;
                        let conv_win =
                            st.conv_bf16.context("grouped GDN conv_bf16 missing")?;
                        let qkv1 = qkv_bf.view(off * qkv_dim, &[qkv_dim])?;
                        let conv_out1 = conv_out_bf.view(off * qkv_dim, &[qkv_dim])?;
                        let gate1 = gate_bf.view(off * v_dim, &[v_dim])?;
                        let alpha1 =
                            alpha_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                        let beta1 = beta_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                        let y1 = y_bf.view(off * v_dim, &[v_dim])?;
                        #[cfg(target_os = "linux")]
                        let fused = gdn::gdn_step_conv_gated_fused(
                            ctx,
                            p,
                            &qkv1,
                            conv_win,
                            &gdn.conv_w_bf16_kc,
                            &alpha1,
                            &beta1,
                            &gdn.a_log_f32,
                            &gdn.dt_bias_bf16,
                            st.state,
                            &gate1,
                            &gdn.norm_w_f32,
                            &y1,
                            scale,
                            gdn.k_heads,
                            gdn.eps,
                            gdn::GdnGate::Silu,
                        )?;
                        #[cfg(not(target_os = "linux"))]
                        let fused = false;
                        if !fused {
                            gdn::conv1d_step(
                                ctx,
                                p,
                                conv_win,
                                &qkv1,
                                &gdn.conv_w_bf16_kc,
                                &conv_out1,
                            )?;
                            fallback_runs.push((off, st));
                        }
                    }
                    if !fallback_runs.is_empty() {
                        p.memory_barrier()?;
                        for (r_off, st) in fallback_runs {
                            let conv_out1 =
                                conv_out_bf.view(r_off * qkv_dim, &[qkv_dim])?;
                            let gate1 = gate_bf.view(r_off * v_dim, &[v_dim])?;
                            let alpha1 =
                                alpha_bf.view(r_off * gdn.v_heads, &[gdn.v_heads])?;
                            let beta1 =
                                beta_bf.view(r_off * gdn.v_heads, &[gdn.v_heads])?;
                            let y1 = y_bf.view(r_off * v_dim, &[v_dim])?;
                            gdn::gdn_step_gated_fused(
                                ctx,
                                p,
                                &conv_out1,
                                &alpha1,
                                &beta1,
                                &gdn.a_log_f32,
                                &gdn.dt_bias_bf16,
                                st.state,
                                &gate1,
                                &gdn.norm_w_f32,
                                &y1,
                                scale,
                                gdn.k_heads,
                                gdn.eps,
                                gdn::GdnGate::Silu,
                            )?;
                        }
                    }
                } else {
                    let qk_stride = 2 * gdn.k_heads * gdn::GDN_HEAD_DIM;
                    let win_out = gs.conv_win_out_bf16.view(0, &[qkv_dim, 3])?;
                    let mut off = 0usize;
                    for run in runs {
                        let st = gdn_slot(run.state, kv_count, gdn_index)?;
                        let conv_win =
                            st.conv_bf16.context("grouped GDN conv_bf16 missing")?;
                        if run.len == 1 {
                            let qkv1 = qkv_bf.view(off * qkv_dim, &[qkv_dim])?;
                            let conv_out1 =
                                conv_out_bf.view(off * qkv_dim, &[qkv_dim])?;
                            let gate1 = gate_bf.view(off * v_dim, &[v_dim])?;
                            let alpha1 =
                                alpha_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                            let beta1 =
                                beta_bf.view(off * gdn.v_heads, &[gdn.v_heads])?;
                            let y1 = y_bf.view(off * v_dim, &[v_dim])?;
                            #[cfg(target_os = "linux")]
                            let fused = gdn::gdn_step_conv_gated_fused(
                                ctx,
                                p,
                                &qkv1,
                                conv_win,
                                &gdn.conv_w_bf16_kc,
                                &alpha1,
                                &beta1,
                                &gdn.a_log_f32,
                                &gdn.dt_bias_bf16,
                                st.state,
                                &gate1,
                                &gdn.norm_w_f32,
                                &y1,
                                scale,
                                gdn.k_heads,
                                gdn.eps,
                                gdn::GdnGate::Silu,
                            )?;
                            #[cfg(not(target_os = "linux"))]
                            let fused = false;
                            if !fused {
                                gdn::conv1d_step(
                                    ctx,
                                    p,
                                    conv_win,
                                    &qkv1,
                                    &gdn.conv_w_bf16_kc,
                                    &conv_out1,
                                )?;
                                p.memory_barrier()?;
                                gdn::gdn_step_gated_fused(
                                    ctx,
                                    p,
                                    &conv_out1,
                                    &alpha1,
                                    &beta1,
                                    &gdn.a_log_f32,
                                    &gdn.dt_bias_bf16,
                                    st.state,
                                    &gate1,
                                    &gdn.norm_w_f32,
                                    &y1,
                                    scale,
                                    gdn.k_heads,
                                    gdn.eps,
                                    gdn::GdnGate::Silu,
                                )?;
                            }
                        } else {
                            let qkv_r =
                                qkv_bf.view(off * qkv_dim, &[run.len, qkv_dim])?;
                            let conv_out_r =
                                conv_out_bf.view(off * qkv_dim, &[run.len, qkv_dim])?;
                            let gate_r =
                                gate_bf.view(off * v_dim, &[run.len, v_dim])?;
                            let alpha_r = alpha_bf
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let beta_r = beta_bf
                                .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                            let y_r = y_bf.view(off * v_dim, &[run.len, v_dim])?;
                            let conv_win_v = conv_win.view(0, &[qkv_dim, 3])?;
                            #[cfg(target_os = "linux")]
                            let fused_verify = if run.len <= gdn::GDN_VERIFY_MAX_ROWS {
                                gdn::gdn_verify_conv_gated_fused(
                                    ctx,
                                    p,
                                    &qkv_r,
                                    &conv_win_v,
                                    &win_out,
                                    &gdn.conv_w_bf16_kc,
                                    &alpha_r,
                                    &beta_r,
                                    &gdn.a_log_f32,
                                    &gdn.dt_bias_bf16,
                                    st.state,
                                    &gate_r,
                                    &gdn.norm_w_f32,
                                    &y_r,
                                    scale,
                                    gdn.k_heads,
                                    gdn::GdnVerifyRollback::None,
                                    None,
                                    true,
                                    gdn.eps,
                                    gdn::GdnGate::Silu,
                                )?
                            } else {
                                false
                            };
                            #[cfg(not(target_os = "linux"))]
                            let fused_verify = false;
                            if fused_verify {
                                p.memory_barrier()?;
                                elementwise::copy_words(ctx, p, &win_out, &conv_win_v)?;
                                if off + run.len < m {
                                    p.memory_barrier()?;
                                }
                            } else {
                                let qk_norm = gs
                                    .qk_norm_bf16
                                    .view(off * qk_stride, &[run.len, qk_stride])?;
                                let decay = gs
                                    .decay_f32
                                    .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                                let beta_f = gs
                                    .beta_f32
                                    .view(off * gdn.v_heads, &[run.len, gdn.v_heads])?;
                                let staging = gdn::GdnRegscanStaging {
                                    qk_norm: &qk_norm,
                                    decay: &decay,
                                    beta: &beta_f,
                                    chunk: None,
                                };
                                gdn::conv1d_prefill(
                                    ctx,
                                    p,
                                    &conv_win_v,
                                    &win_out,
                                    &qkv_r,
                                    &gdn.conv_w_bf16_kc,
                                    &conv_out_r,
                                )?;
                                p.memory_barrier()?;
                                elementwise::copy_words(ctx, p, &win_out, &conv_win_v)?;
                                gdn::gdn_prefill(
                                    ctx,
                                    p,
                                    &conv_out_r,
                                    &alpha_r,
                                    &beta_r,
                                    &gdn.a_log_f32,
                                    &gdn.dt_bias_bf16,
                                    &staging,
                                    st.state,
                                    &y_r,
                                    scale,
                                    gdn.k_heads,
                                )?;
                                p.memory_barrier()?;
                                gdn::gated_rmsnorm(
                                    ctx,
                                    p,
                                    &y_r,
                                    &gate_r,
                                    &gdn.norm_w_f32,
                                    &y_r,
                                    gdn.eps,
                                    gdn::GdnGate::Silu,
                                )?;
                                if off + run.len < m {
                                    p.memory_barrier()?;
                                }
                            }
                        }
                        off += run.len;
                    }
                }
                p.memory_barrier()?;
            }
            return dispatch_linear_pass(
                ctx,
                pass,
                &gdn.out,
                &y_bf,
                out,
                m,
                dequant_scratch,
                f32_gemm_scratch,
            );
        }
    }

    flush_pass(pass)?;
    let mut off = 0usize;
    for run in runs {
        let inp_r = inp.view(off * h, &[run.len, h])?;
        let out_r = out.view(off * h, &[run.len, h])?;
        let st = gdn_slot(run.state, kv_count, gdn_index)?;
        run_gdn_block_host(
            ctx,
            gdn,
            &st,
            &inp_r,
            &out_r,
            run.len,
            dequant_scratch,
            f32_gemm_scratch,
        )?;
        off += run.len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_block_host(
    ctx: &MetalContext,
    gdn: &LoadedGdn,
    st: &GdnSlotRef<'_>,
    inp: &Tensor,
    out: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    let qkv_dim = (2 * gdn.k_heads + gdn.v_heads) * gdn.head_dim;
    let v_dim = gdn.v_heads * gdn.head_dim;
    let k_dim = gdn.k_heads * gdn.head_dim;
    let qkv_t = Tensor::zeros(ctx, &[m, qkv_dim], DType::BF16)?;
    let gate_t = Tensor::zeros(ctx, &[m, v_dim], DType::BF16)?;
    let alpha_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;
    let beta_t = Tensor::zeros(ctx, &[m, gdn.v_heads], DType::BF16)?;

    let mut pass = None;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.qkv,
        inp,
        &qkv_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.gate,
        inp,
        &gate_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.alpha,
        inp,
        &alpha_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.beta,
        inp,
        &beta_t,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    flush_pass(&mut pass)?;

    let qkv_f = qkv_t.to_f32()?;
    let gate_f = gate_t.to_f32()?;
    let alpha_f = alpha_t.to_f32()?;
    let beta_f = beta_t.to_f32()?;
    let mut state = st.state.to_f32()?;
    let mut conv_win = st.conv.to_f32()?;
    let conv_len = st.conv_len;
    let conv_row_major =
        gdn.tiled_key_heads && gdn.head_dim == qwen36::GDN_DIM && gdn.conv_kernel == 4;
    let hd = gdn.head_dim;
    let vpk = gdn.v_heads / gdn.k_heads;
    let scale = (hd as f32).sqrt().recip();
    let mut y_bf = vec![bf16::from_f32(0.0); m * v_dim];

    for t in 0..m {
        // Depthwise causal conv1d + SiLU on qkv[t].
        let mut conv_out = vec![0.0f32; qkv_dim];
        for c in 0..qkv_dim {
            let x_c = qkv_f[t * qkv_dim + c];
            let mut acc = 0.0f32;
            for k in 0..conv_len {
                let w_prev = if conv_row_major {
                    conv_win[k * qkv_dim + c]
                } else {
                    conv_win[c * conv_len.max(1) + k]
                };
                acc += w_prev * gdn.conv_w[k * qkv_dim + c];
            }
            acc += x_c * gdn.conv_w[conv_len * qkv_dim + c];
            if conv_len > 0 {
                if conv_row_major {
                    for k in 0..conv_len - 1 {
                        conv_win[k * qkv_dim + c] = conv_win[(k + 1) * qkv_dim + c];
                    }
                    conv_win[(conv_len - 1) * qkv_dim + c] = x_c;
                } else {
                    let row = &mut conv_win[c * conv_len..(c + 1) * conv_len];
                    row.copy_within(1..conv_len, 0);
                    row[conv_len - 1] = x_c;
                }
            }
            conv_out[c] = acc / (1.0 + (-acc).exp());
        }

        let q = &conv_out[..k_dim];
        let k_vec = &conv_out[k_dim..2 * k_dim];
        let v_vec = &conv_out[2 * k_dim..];

        for vh in 0..gdn.v_heads {
            let kh = if gdn.tiled_key_heads { vh % gdn.k_heads } else { vh / vpk };
            let mut qn = q[kh * hd..(kh + 1) * hd].to_vec();
            let mut kn = k_vec[kh * hd..(kh + 1) * hd].to_vec();
            let q_norm = qn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            let k_norm = kn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut qn {
                *x = (*x / q_norm) * scale;
            }
            for x in &mut kn {
                *x /= k_norm;
            }

            let ax = alpha_f[t * gdn.v_heads + vh] + gdn.dt_bias[vh];
            let sp = if ax > 20.0 { ax } else { (1.0 + ax.exp()).ln() };
            let neg_exp_a =
                if gdn.ssm_a_is_neg_exp { gdn.ssm_a[vh] } else { -gdn.ssm_a[vh].exp() };
            let decay = (neg_exp_a * sp).exp();
            let beta = 1.0 / (1.0 + (-beta_f[t * gdn.v_heads + vh]).exp());

            let mat = &mut state[vh * hd * hd..(vh + 1) * hd * hd];
            for x in mat.iter_mut() {
                *x *= decay;
            }
            let mut head_out = vec![0.0f32; hd];
            for vi in 0..hd {
                let mut kv = 0.0f32;
                for ki in 0..hd {
                    kv += kn[ki] * mat[ki * hd + vi];
                }
                let delta = (v_vec[vh * hd + vi] - kv) * beta;
                let mut o = 0.0f32;
                for ki in 0..hd {
                    mat[ki * hd + vi] += kn[ki] * delta;
                    o += qn[ki] * mat[ki * hd + vi];
                }
                head_out[vi] = o;
            }

            // Gated RMSNorm with SiLU(gate).
            let rms = (head_out.iter().map(|x| x * x).sum::<f32>() / (hd as f32)
                + gdn.eps)
                .sqrt();
            let g_base = t * v_dim + vh * hd;
            for vi in 0..hd {
                let gv = gate_f[g_base + vi];
                let z = gv / (1.0 + (-gv).exp());
                let norm = (head_out[vi] / rms) * gdn.norm_w[vi];
                y_bf[g_base + vi] = bf16::from_f32(norm * z);
            }
        }
    }

    st.state.write_bytes(bytemuck::cast_slice(&state))?;
    st.conv.write_bytes(bytemuck::cast_slice(&conv_win))?;

    let y_t =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&y_bf), &[m, v_dim], DType::BF16)?;
    let mut pass = None;
    dispatch_linear_pass(
        ctx,
        &mut pass,
        &gdn.out,
        &y_t,
        out,
        m,
        dequant_scratch,
        f32_gemm_scratch,
    )?;
    flush_pass(&mut pass)
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../../../tests/unit/graph_ir/runner_ane_token_split.rs"]
mod ane_token_split_tests;
