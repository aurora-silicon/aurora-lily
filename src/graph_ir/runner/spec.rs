//! DFlash2 and speculative decoding helpers: drafting, verification,
//! replay-based GDN rollback, batch verify, and commit bookkeeping.

use super::*;

// Argmax can return its initial index if no finite candidate wins.
// Inspect only the selected entries after synchronization, before streaming.
pub(super) fn check_transcribe_draws(
    logits: &[f32],
    mask: &[f32],
    draws: &[u32],
) -> Result<()> {
    for (row, &draw) in draws.iter().enumerate() {
        let id = draw as usize;
        ensure!(
            mask.get(id) == Some(&0.0)
                && logits.get(row * mask.len() + id).is_some_and(|x| x.is_finite()),
            "no valid masked SALM winner"
        );
    }
    Ok(())
}

impl crate::graph_ir::engine::DraftPolicy for LoadedGraph {
    fn max_copy_drafts(&self) -> usize {
        self.verify_max_drafts
    }

    fn supports_sampled_copy(&self) -> bool {
        true
    }

    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2_weights_mut()
    }

    fn supports_speculation_turns(&self) -> bool {
        self.has_drafter()
    }
}

impl LoadedGraph {
    pub(crate) fn max_drafts(&self) -> usize {
        if self.has_drafter() { self.draft_depth } else { 0 }
    }

    pub(crate) fn self_gating_drafts(
        &self,
        spec_state: &GraphSpecState,
        _drafts: usize,
    ) -> bool {
        spec_state.use_dflash2() && crate::spec::control::draft_gate_env()
    }

    pub(crate) fn set_copy_draft_dists(
        &self,
        spec_sc: &mut GraphSpecScratch,
        drafts: &[u32],
    ) -> Result<()> {
        crate::spec::accept::validate_copy_drafts(
            drafts,
            self.verify_max_drafts,
            self.spec.dims.vocab_size,
        )?;
        spec_sc.draft_dists.write_point_mass(drafts)?;
        spec_sc.copy_drafts.clear();
        spec_sc.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    /// Materializes `len` prefilled prompt rows from `spec_sc.dflash2.aux_prefill`
    /// into the session's DFlash2 KV rings starting at `pos0`.
    pub(crate) fn materialize_dflash2_prefill(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        spec_state: &GraphSpecState,
        spec_sc: &GraphSpecScratch,
        pos0: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &spec_state.dflash2, &spec_sc.dflash2)
        else {
            return Ok(());
        };
        df.materialize_ctx(
            ctx,
            pass,
            dst,
            dsc,
            &dsc.aux_prefill,
            len,
            crate::kernels::Arg::Const(len),
            pos0,
            0,
            &spec_sc.dflash2_dequant,
        )
    }

    /// Materializes `len` decoded rows from `spec_sc.dflash2.aux_verify` into
    /// the session's DFlash2 KV rings starting at `pos0`.
    pub(crate) fn materialize_dflash2_verify(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        spec_state: &GraphSpecState,
        spec_sc: &GraphSpecScratch,
        pos0: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &spec_state.dflash2, &spec_sc.dflash2)
        else {
            return Ok(());
        };
        df.materialize_ctx(
            ctx,
            pass,
            dst,
            dsc,
            &dsc.aux_verify,
            len,
            crate::kernels::Arg::Const(len),
            pos0,
            0,
            &spec_sc.dflash2_dequant,
        )
    }

    /// Materializes `rows` packed auxiliary tap rows (from `aux_prefill` when
    /// `use_prefill` is true, else `aux_verify`) into per-row DFlash2 KV rings.
    pub(crate) fn materialize_dflash2_rows<'s>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        spec_sc: &GraphSpecScratch,
        use_prefill: bool,
        rows: usize,
        at: impl Fn(usize) -> Result<(&'s crate::dflash2::DFlash2State, usize, i64)>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (Some(df), Some(dsc)) = (&self.dflash2, &spec_sc.dflash2) else {
            return Ok(());
        };
        let aux = if use_prefill { &dsc.aux_prefill } else { &dsc.aux_verify };
        df.materialize_ctx_rows(ctx, pass, dsc, aux, rows, at, &spec_sc.dflash2_dequant)
    }

    /// Returns `true` iff speculative verification rollback is supported up to
    /// `max_rows`: recurrent layers must run on-device and support either
    /// tiled GDN replay or a single-draft Mamba-2 snapshot.
    pub(crate) fn supports_spec_rollback(
        &self,
        ctx: &MetalContext,
        max_rows: usize,
    ) -> bool {
        self.gdn_shapes.is_empty()
            || (self.recurrent_rollback_supported(max_rows)
                && self.is_fully_gpu_for_rows(ctx, max_rows))
    }

    pub(super) fn max_spec_verify_rows(&self, ctx: &MetalContext) -> usize {
        (2..=MAX_BATCH_ROWS)
            .rev()
            .find(|&r| self.supports_spec_rollback(ctx, r))
            .unwrap_or(0)
    }

    pub(crate) fn has_nemotron_mtp(&self) -> bool {
        self.mtp.as_ref().is_some_and(|w| matches!(w.norm, MtpNorm::Nemotron { .. }))
    }

    fn recurrent_rollback_supported(&self, rows: usize) -> bool {
        for layer in &self.layers {
            for op in &layer.ops {
                // A post-row-0 snapshot suffices for one draft; wider
                // windows would require replay of a partially kept prefix.
                if matches!(op, LoadedOp::Mamba2Block { .. })
                    && (rows > 2 || !self.has_nemotron_mtp())
                {
                    return false;
                }
                if let LoadedOp::GdnBlock { gdn, .. } = op
                    && (!gdn.tiled_key_heads
                        || gdn.head_dim != qwen36::GDN_DIM
                        || gdn.conv_kernel != 4)
                {
                    return false;
                }
            }
        }
        true
    }

    fn tied_lm_head(&self) -> Result<Option<LinearWeights>> {
        if self.lm_head.is_some() {
            return Ok(None);
        }
        let h = self.spec.dims.hidden_size;
        let vocab = self.spec.dims.vocab_size;
        match &self.embed {
            EmbedTable::Affine(qw) => Ok(Some(LinearWeights::Affine(qw.clone()))),
            EmbedTable::Bf16(table) => {
                let q = QWeight::new(table.clone(), GgmlType::Bf16, h, vocab)?;
                Ok(Some(LinearWeights::Gguf(GgufLinear { parts: vec![q] })))
            }
            EmbedTable::Gguf(q) => {
                Ok(Some(LinearWeights::Gguf(GgufLinear { parts: vec![q.clone()] })))
            }
        }
    }

    fn dflash2_gate(&self) -> Option<crate::dflash2::VerifyCost> {
        let cost = if self.moe_scratch_cfg.is_some() {
            crate::dflash2::VerifyCost::DEFAULT
        } else {
            crate::dflash2::VerifyCost::DENSE
        };
        cost.gate(crate::spec::control::draft_gate_env(), self.dflash2.as_deref())
    }

    fn embed_tokens_host_if_needed(
        &self,
        tokens: &[u32],
        dst: &Tensor,
    ) -> Result<bool> {
        let h = self.spec.dims.hidden_size;
        match &self.embed {
            EmbedTable::Bf16(_) => Ok(false),
            EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => Ok(false),
            EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => Ok(false),
            EmbedTable::Affine(qw) => {
                embed_affine_host(qw, tokens, h, dst)?;
                Ok(true)
            }
            EmbedTable::Gguf(q) => {
                embed_gguf_host(q, tokens, h, dst)?;
                Ok(true)
            }
        }
    }

    fn encode_dflash2_embed_if_gpu(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        blk_ids: &Tensor,
        x_bf16: &Tensor,
        attn_len: usize,
    ) -> Result<()> {
        match &self.embed {
            EmbedTable::Bf16(table) => {
                elementwise::gather_rows_bf16(ctx, pass, table, blk_ids, x_bf16)?;
                pass.memory_barrier()?;
            }
            EmbedTable::Affine(qw) if gpu_embed_affine_ok(qw) => {
                quant::gather_rows_quant(ctx, pass, qw, blk_ids, x_bf16)?;
                pass.memory_barrier()?;
            }
            EmbedTable::Gguf(q) if gpu_embed_gguf_ok(q) => {
                qwen_gguf::embed_bf16(ctx, pass, q, blk_ids, x_bf16, attn_len)?;
                pass.memory_barrier()?;
            }
            EmbedTable::Affine(_) | EmbedTable::Gguf(_) => {}
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &crate::dflash2::DFlash2State,
        dsc: &crate::dflash2::DFlash2Scratch,
        spec_sc: &GraphSpecScratch,
        base_pos: usize,
        limit: usize,
        params: &crate::kernels::sample::SamplingParams,
        rng_step: usize,
        host_embedded: bool,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .context("encode_dflash2_draft without DFlash2 weights")?;
        let h = self.spec.dims.hidden_size;
        let attn_len = df.config.attn_block_len(limit);
        let blk_ids = dsc.block_ids.view(0, &[attn_len])?;
        let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
        if !host_embedded {
            self.encode_dflash2_embed_if_gpu(ctx, pass, &blk_ids, &x_bf16, attn_len)?;
        }
        let owned_head = self.tied_lm_head()?;
        let head = self
            .lm_head
            .as_ref()
            .or(owned_head.as_ref())
            .context("missing lm_head for DFlash2 drafting")?;
        let out_tokens = spec_sc.draft_tokens.view(0, &[limit])?;
        let out_probs = spec_sc.draft_probs.view(0, &[limit])?;
        df.encode_draft_block(
            ctx,
            pass,
            dst,
            dsc,
            head,
            true,
            &blk_ids,
            crate::kernels::Pos::host(base_pos),
            0,
            limit,
            params,
            rng_step,
            &out_tokens,
            &out_probs,
            &spec_sc.draft_dists,
            &spec_sc.dflash2_dequant,
        )
    }

    fn collect_dflash2_proposals(
        &self,
        spec_state: &mut GraphSpecState,
        spec_sc: &GraphSpecScratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        crate::dflash2::Proposals::new(&spec_sc.draft_tokens, &spec_sc.draft_probs)
            .stage(limit, self.dflash2_gate(), &mut spec_state.last_drafts)
    }

    /// Runs an initial draft block from anchor token `first` at `pos`,
    /// supporting DFlash2, companion MTP, and hybrid DFlash2+MTP switching.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial_with_exec(
        &self,
        ctx: &MetalContext,
        exec: &ExecScratch,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        pos: usize,
        max_capacity: usize,
        first: u32,
        drafts: usize,
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        self.draft_initial_inner(
            ctx,
            Some(exec),
            Some(sampler),
            spec_state,
            spec_sc,
            pos,
            max_capacity,
            first,
            drafts,
            params,
            step0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_initial_inner(
        &self,
        ctx: &MetalContext,
        exec: Option<&ExecScratch>,
        sampler: Option<&crate::kernels::sample::SamplerScratch>,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        pos: usize,
        max_capacity: usize,
        first: u32,
        drafts: usize,
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        let vocab = self.spec.dims.vocab_size;
        ensure!((first as usize) < vocab, "token id {first} out of vocab {vocab}");
        spec_sc.copy_drafts.clear();
        if !self.has_drafter() {
            spec_state.last_drafts.clear();
            return Ok(Vec::new());
        }
        let use_df2 = spec_state.use_dflash2();
        spec_state.last_draft_dflash2 = use_df2;
        let room = max_capacity.saturating_sub(pos + 2);
        let cap = if use_df2 {
            self.max_drafts()
        } else {
            self.max_drafts().min(MTP_MAX_DRAFTS)
        };
        let limit = drafts.min(cap).min(room);
        if limit == 0 {
            spec_state.last_drafts.clear();
            return Ok(Vec::new());
        }
        let need_cap = (pos + 1 + limit).max(pos + 3).min(max_capacity);
        spec_state.ensure_capacity(ctx, self, need_cap, pos)?;
        spec_state.draft_vocab.note(pos, &[first]);
        let wide = spec_state.draft_vocab.wide(pos + 1);
        if use_df2 {
            let df = self.dflash2.as_ref().context("missing DFlash2 weights")?;
            let dst = spec_state.dflash2.as_ref().context("missing DFlash2 state")?;
            let dsc = spec_sc.dflash2.as_ref().context("missing DFlash2 scratch")?;
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let h = self.spec.dims.hidden_size;
            let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
            let host_embedded =
                self.embed_tokens_host_if_needed(&block_ids, &x_bf16)?;
            let rng_step = dst.next_rng_step(limit);
            let pass = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            pass.set_short();
            self.encode_dflash2_draft(
                ctx,
                &pass,
                dst,
                dsc,
                spec_sc,
                pos,
                limit,
                params,
                rng_step,
                host_embedded,
            )?;
            pass.commit_wait()?;
            return self.collect_dflash2_proposals(spec_state, spec_sc, limit);
        }
        let exec = exec.context(
            "companion MTP drafting requires ExecScratch; use draft_initial_with_exec",
        )?;
        let sampler = sampler.context(
            "companion MTP drafting requires SamplerScratch; use draft_initial_with_exec",
        )?;
        let h = self.spec.dims.hidden_size;
        let m = spec_state.mtp.as_mut().context("missing MTP state")?;
        // The pair (hidden at pos - 1, first) at head row pos; a head that fell
        // behind (rows fed without it) resumes here.
        m.pos = pos;
        spec_sc.mtp_io.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
        spec_sc.mtp_hbuf.view(0, &[h])?.write_bytes(m.pending_h.contents())?;
        let ms = spec_state.mtp.as_ref().context("missing MTP state")?;
        let mtp_step0 =
            spec_state.hybrid.as_ref().map_or(step0, |h| h.next_mtp_rng_step(limit));
        let token = spec_sc.mtp_io.view(0, &[1])?;
        let hin = spec_sc.mtp_hbuf.view(0, &[h])?;
        let mut pass = Some(ctx.begin_concurrent()?);
        #[cfg(target_os = "linux")]
        if let Some(p) = pass.as_ref() {
            p.set_short();
        }
        self.encode_mtp_hidden_into(
            ctx,
            &mut pass,
            ms,
            exec,
            spec_sc,
            &token,
            &hin,
            pos,
            1,
            1,
            &spec_sc.mtp_hn,
        )?;
        self.encode_mtp_chain(
            ctx,
            &mut pass,
            ms,
            exec,
            spec_sc,
            sampler,
            0,
            pos + 1,
            limit,
            wide,
            params,
            mtp_step0,
        )?;
        if let Some(p) = pass.take() {
            p.commit_wait()?;
        }
        if let Some(m) = &mut spec_state.mtp {
            m.pos = pos + 1;
        }
        self.collect_mtp_proposals(spec_state, spec_sc, limit, params)
    }

    /// Runs speculative verification over `[pending, drafts...]` using
    /// [`LogitsMode::All`] and [`crate::kernels::sample::VerifySampling`].
    /// Captures post-row-0 GDN rollback snapshots when `rows > 1` and the model
    /// has recurrent layers, and folds companion MTP hidden catch-up when
    /// drafting with MTP.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut UnifiedState,
        max_capacity: usize,
        exec: &ExecScratch,
        logits_buf: &Tensor,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        pending: u32,
        drafts: &[u32],
        params: &crate::kernels::sample::SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, crate::metal::PendingPass<'a>)> {
        ensure!(
            drafts.len() <= self.verify_max_drafts,
            "too many drafts: {} (max {})",
            drafts.len(),
            self.verify_max_drafts
        );
        ensure!(spec_state.pending.is_none(), "a verify pass is already pending");
        let pos = state.pos();
        ensure!(
            pos < max_capacity,
            "a session of {} tokens exceeds capacity {max_capacity}",
            pos + 1
        );
        let fit_drafts = drafts.len().min(max_capacity - pos - 1);
        let drafts = &drafts[..fit_drafts];
        let rows = 1 + drafts.len();
        ensure!(
            rows <= spec_sc.verify_rows && rows <= MAX_BATCH_ROWS,
            "verify of {rows} rows exceeds scratch capacity {}",
            spec_sc.verify_rows
        );
        let vocab = self.spec.dims.vocab_size;
        ensure!((pending as usize) < vocab, "token id {pending} out of vocab {vocab}");
        for &tok in drafts {
            ensure!((tok as usize) < vocab, "token id {tok} out of vocab {vocab}");
        }
        let had_gdn_snapshot = if rows > 1 && !self.gdn_shapes.is_empty() {
            ensure!(
                self.recurrent_rollback_supported(rows),
                "unsupported recurrent verify width {rows}"
            );
            let kv_count = self.kv_shapes.len();
            for g in 0..self.gdn_shapes.len() {
                state.ensure_gdn_rollback_alt(ctx, kv_count + g)?;
            }
            true
        } else {
            false
        };
        let after = (pos + rows + 1).min(max_capacity);
        spec_state.ensure_capacity(ctx, self, after, pos)?;
        let toks: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        spec_sc
            .spec_tokens
            .view(0, &[rows])?
            .write_bytes(bytemuck::cast_slice(&toks))?;
        spec_sc.tokens.view(0, &[rows])?.write_bytes(bytemuck::cast_slice(&toks))?;
        let use_spec = crate::spec::accept::use_spec_sampling(
            crate::kernels::sample::samples(params),
            drafts,
            &spec_state.last_drafts,
            &spec_sc.copy_drafts,
        );
        spec_sc.copy_drafts.clear();
        let snap_row = had_gdn_snapshot.then_some(0);
        let df_aux =
            spec_sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        let has_mtp = self.mtp.is_some() && spec_state.mtp.is_some();
        let mtp_cap = spec_state.mtp.as_ref().map_or(0, GenericMtpState::capacity);
        // With the head caught up (its row at the pending token written) and
        // room for a row per pair, fold the MTP block over every verified pair
        // (hidden row r, draw r) right after sampling without waiting on the GPU.
        let fold = !spec_state.use_dflash2()
            && has_mtp
            && spec_state.mtp.as_ref().is_some_and(|m| m.pos == pos + 1)
            && pos + 1 + rows <= mtp_cap.min(max_capacity);
        let mtp_hidden_out = has_mtp.then_some(&spec_sc.mtp_hidden_norm_bf16);
        let mut pass: Option<ComputePass<'a>> = None;
        let run = SessionRun { state: &*state, pos, len: rows };
        self.forward_layout_pass_inner(
            ctx,
            &mut pass,
            None,
            &[run],
            exec,
            None,
            Some(&toks),
            logits_buf,
            LogitsMode::All,
            snap_row,
            df_aux,
            spec_sc.gdn_replay.as_ref(),
            mtp_hidden_out,
        )?;
        let p = open_pass(ctx, &mut pass)?;
        #[cfg(target_os = "linux")]
        p.set_short();
        // Apply SALM's script guard before either row can confirm a draft.
        // Draft logits can remain unmasked: a banned proposal never wins.
        if let Some(mask) = &spec_sc.transcribe_mask {
            ensure!(
                self.has_nemotron_mtp() && mask.numel() == vocab,
                "invalid Transcribe verifier mask"
            );
            for i in 0..rows {
                let row = logits_buf.view(i * vocab, &[vocab])?;
                glm53::add(ctx, p, &row, mask, &row, vocab)?;
            }
            p.memory_barrier()?;
        }
        crate::kernels::sample::VerifySampling {
            logits: logits_buf,
            tokens: &spec_sc.spec_tokens,
            draws: &spec_sc.draws,
            sampler,
            params,
            step0,
            rows,
            use_spec,
            barriers: crate::kernels::sample::VerifyBarriers::AfterEachRow,
        }
        .encode(ctx, p, |r| spec_sc.draft_dists.slot(r))?;
        if fold && let Some(ms) = spec_state.mtp.as_ref() {
            let h = self.spec.dims.hidden_size;
            let norm_bf = spec_sc.mtp_hidden_norm_bf16.view(0, &[rows * h])?;
            let hin = spec_sc.mtp_hbuf.view(0, &[rows * h])?;
            let p = open_pass(ctx, &mut pass)?;
            #[cfg(target_os = "linux")]
            p.set_short();
            crate::kernels::dflash2::cast_bf16_to_f32(
                ctx,
                p,
                &norm_bf,
                &hin,
                rows * h,
            )?;
            // No barrier here: `mtp_input`'s embedding gather does not read
            // `hin`, and the barrier after `embed` orders both before `mtp_cat`.
            let draw_toks = spec_sc.draws.view(0, &[rows])?;
            self.encode_mtp_hidden_into(
                ctx,
                &mut pass,
                ms,
                exec,
                spec_sc,
                &draw_toks,
                &hin,
                pos + 1,
                rows,
                rows,
                &spec_sc.mtp_hn,
            )?;
        }
        flush_pass(&mut pass)?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &spec_sc.draws, rows)?;
        if let Some(mask) = &spec_sc.transcribe_mask {
            ensure!(logits_buf.dtype() == DType::F32, "invalid SALM logits type");
            check_transcribe_draws(
                bytemuck::cast_slice(logits_buf.contents()),
                bytemuck::cast_slice(mask.contents()),
                &draws,
            )?;
        }
        spec_state.pending = Some(VerifiedGraphRows {
            pos,
            pending,
            rows,
            draws: draws.clone(),
            folded: fold,
            next_drafts,
            params: *params,
            step0,
            had_gdn_snapshot,
            verified_dflash2: spec_state.last_draft_dflash2,
        });
        state.advance(rows);
        Ok((draws, done))
    }

    /// Commits `accepted` verified drafts with full companion MTP catch-up,
    /// MTP chain drafting, DFlash2 ring materialization, and hybrid switching.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_speculation_with_exec(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        max_capacity: usize,
        exec: &ExecScratch,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        accepted: usize,
        propose: bool,
        draft: crate::metal::PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        self.finish_speculation_inner(
            ctx,
            state,
            max_capacity,
            Some(exec),
            sampler,
            spec_state,
            spec_sc,
            accepted,
            propose,
            draft,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_speculation_inner(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        max_capacity: usize,
        exec: Option<&ExecScratch>,
        sampler: &crate::kernels::sample::SamplerScratch,
        spec_state: &mut GraphSpecState,
        spec_sc: &mut GraphSpecScratch,
        accepted: usize,
        propose: bool,
        draft: crate::metal::PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let VerifiedGraphRows {
            pos: pos0,
            pending,
            rows,
            draws,
            folded,
            next_drafts,
            params,
            step0,
            had_gdn_snapshot,
            verified_dflash2,
        } = spec_state.pending.take().context("no graph_ir verify pass pending")?;
        let rb = crate::spec::accept::RollbackState::from_step(
            pos0, rows, step0, &draws, accepted,
        )?;
        let kept = rb.kept;
        state.rollback(rb.new_pos)?;
        spec_state.last_verified_dflash2 = verified_dflash2;
        spec_state.draft_vocab.note(pos0 + 1, &draws[..=accepted]);
        spec_state.last_drafts.clear();
        spec_sc.copy_drafts.clear();
        let need_replay = rb.need_replay && had_gdn_snapshot;
        if rb.rollback && had_gdn_snapshot {
            let kv_count = self.kv_shapes.len();
            for g in 0..self.gdn_shapes.len() {
                state.take_gdn_rollback_snapshot(kv_count + g)?;
            }
        }
        rb.uncount_if_penalized(&params, &draws, sampler);

        let use_df2 = spec_state.use_dflash2();
        spec_state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && spec_state.dflash2.is_some()
            && spec_sc.dflash2.is_some();
        let has_mtp = self.mtp.is_some() && spec_state.mtp.is_some();

        let propose =
            propose && next_drafts > 0 && draft_fits(pos0 + kept, max_capacity);
        let mtp_cap =
            spec_state.mtp.as_ref().map_or(max_capacity, GenericMtpState::capacity);
        let (pairs, draft_ok) = mtp_pairs(pos0, accepted, propose, mtp_cap);
        let limit = if (has_mtp && draft_ok) || (has_df2 && use_df2 && propose) {
            let room = max_capacity.saturating_sub(state.pos() + 2);
            let cap = if use_df2 {
                self.max_drafts()
            } else {
                self.max_drafts().min(MTP_MAX_DRAFTS)
            };
            next_drafts.min(cap).min(room)
        } else {
            0
        };
        let next_mtp_pos = pos0 + 1 + pairs;
        if has_mtp
            && folded
            && let Some(m) = &mut spec_state.mtp
        {
            m.pos = next_mtp_pos;
        }
        if limit > 0 {
            let grow_to = (next_mtp_pos + limit - 1).min(max_capacity);
            spec_state.ensure_capacity(ctx, self, grow_to, state.pos())?;
        }
        let need_pending_mtp = has_mtp
            && !folded
            && spec_state.mtp.as_ref().is_some_and(|m| m.pos == pos0)
            && pos0 < spec_state.mtp.as_ref().map_or(0, GenericMtpState::capacity);
        let need_mtp_hidden = has_mtp && pairs > 0 && !folded;
        let need_mtp_chain = has_mtp && !use_df2 && limit > 0;
        let need_df2_draft = has_df2 && use_df2 && limit > 0;
        let h = self.spec.dims.hidden_size;

        if need_pending_mtp || need_mtp_hidden || need_mtp_chain {
            ensure!(
                exec.is_some(),
                "companion MTP catch-up/drafting requires ExecScratch; use finish_speculation_with_exec"
            );
        }
        if need_pending_mtp {
            spec_sc
                .mtp_tokens_buf
                .view(0, &[1])?
                .write_bytes(bytemuck::cast_slice(&[pending]))?;
            if let Some(m) = &spec_state.mtp {
                spec_sc.mtp_hbuf.view(0, &[h])?.write_bytes(m.pending_h.contents())?;
            }
        }
        let host_embedded = if need_df2_draft {
            let df = self.dflash2.as_ref().expect("checked");
            let dsc = spec_sc.dflash2.as_ref().expect("checked");
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = draws[accepted];
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
            self.embed_tokens_host_if_needed(&block_ids, &x_bf16)?
        } else {
            false
        };

        if need_replay
            || has_df2
            || need_pending_mtp
            || need_mtp_hidden
            || need_mtp_chain
            || need_df2_draft
        {
            let mut pass = Some(ctx.begin_concurrent()?);
            #[cfg(target_os = "linux")]
            if let Some(p) = pass.as_ref() {
                p.set_short();
            }
            if need_replay {
                let p = open_pass(ctx, &mut pass)?;
                self.encode_replay_gdn(ctx, p, state, spec_sc, 0, accepted)?;
                if has_df2
                    || need_pending_mtp
                    || need_mtp_hidden
                    || need_mtp_chain
                    || need_df2_draft
                {
                    p.memory_barrier()?;
                }
            }
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &spec_state.dflash2, &spec_sc.dflash2)
            {
                let p = open_pass(ctx, &mut pass)?;
                df.materialize_ctx(
                    ctx,
                    p,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    crate::kernels::Arg::Const(kept),
                    pos0,
                    0,
                    &spec_sc.dflash2_dequant,
                )?;
            }
            if need_pending_mtp
                && let (Some(ex), Some(ms)) = (exec, spec_state.mtp.as_ref())
            {
                let tok = spec_sc.mtp_tokens_buf.view(0, &[1])?;
                let hin = spec_sc.mtp_hbuf.view(0, &[h])?;
                self.encode_mtp_hidden_into(
                    ctx,
                    &mut pass,
                    ms,
                    ex,
                    spec_sc,
                    &tok,
                    &hin,
                    pos0,
                    1,
                    0,
                    &spec_sc.mtp_hn,
                )?;
                if need_mtp_hidden || need_mtp_chain {
                    open_pass(ctx, &mut pass)?.memory_barrier()?;
                }
            }
            if need_mtp_hidden
                && let (Some(ex), Some(ms)) = (exec, spec_state.mtp.as_ref())
            {
                let norm_bf = spec_sc.mtp_hidden_norm_bf16.view(0, &[pairs * h])?;
                let hin = spec_sc.mtp_hbuf.view(0, &[pairs * h])?;
                let p = open_pass(ctx, &mut pass)?;
                crate::kernels::dflash2::cast_bf16_to_f32(
                    ctx,
                    p,
                    &norm_bf,
                    &hin,
                    pairs * h,
                )?;
                // No barrier here: `mtp_input`'s embedding gather does not read
                // `hin`, and the barrier after `embed` orders both before `mtp_cat`.
                let tok_v = spec_sc.draws.view(0, &[pairs])?;
                self.encode_mtp_hidden_into(
                    ctx,
                    &mut pass,
                    ms,
                    ex,
                    spec_sc,
                    &tok_v,
                    &hin,
                    pos0 + 1,
                    pairs,
                    usize::from(need_mtp_chain),
                    &spec_sc.mtp_hn,
                )?;
                if need_df2_draft {
                    open_pass(ctx, &mut pass)?.memory_barrier()?;
                }
            }
            if need_df2_draft {
                let dst = spec_state.dflash2.as_ref().expect("checked");
                let dsc = spec_sc.dflash2.as_ref().expect("checked");
                let rng_step = dst.next_rng_step(limit);
                let p = open_pass(ctx, &mut pass)?;
                self.encode_dflash2_draft(
                    ctx,
                    p,
                    dst,
                    dsc,
                    spec_sc,
                    pos0 + kept,
                    limit,
                    &params,
                    rng_step,
                    host_embedded,
                )?;
            } else if need_mtp_chain
                && let (Some(ex), Some(ms)) = (exec, spec_state.mtp.as_ref())
            {
                let row0 = if folded { accepted } else { 0 };
                let wide = spec_state.draft_vocab.wide(state.pos());
                let chain_step0 = spec_state
                    .hybrid
                    .as_ref()
                    .map_or(step0 + kept, |h| h.next_mtp_rng_step(limit));
                self.encode_mtp_chain(
                    ctx,
                    &mut pass,
                    ms,
                    ex,
                    spec_sc,
                    sampler,
                    row0,
                    next_mtp_pos,
                    limit,
                    wide,
                    &params,
                    chain_step0,
                )?;
            }
            if let Some(p) = pass.take() {
                p.commit_wait()?;
            }
        }
        if let Some(ms) = &mut spec_state.mtp {
            let last_bf = spec_sc.mtp_hidden_norm_bf16.view(accepted * h, &[h])?;
            let last_f32: Vec<f32> =
                bytemuck::cast_slice::<u8, bf16>(last_bf.contents())
                    .iter()
                    .map(|v| v.to_f32())
                    .collect();
            ms.pending_h.write_bytes(bytemuck::cast_slice(&last_f32))?;
            ms.pos = next_mtp_pos;
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        if use_df2 {
            self.collect_dflash2_proposals(spec_state, spec_sc, limit)
        } else {
            self.collect_mtp_proposals(spec_state, spec_sc, limit, &params)
        }
    }

    /// Replays `rows` accepted tiled-GDN draft rows starting at `offset + 1`
    /// from `spec_sc.gdn_replay` onto `state` (which must already hold the
    /// post-row-0 snapshot via [`UnifiedState::take_gdn_rollback_snapshot`]).
    pub(crate) fn encode_replay_gdn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &UnifiedState,
        spec_sc: &GraphSpecScratch,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let replay = spec_sc
            .gdn_replay
            .as_ref()
            .context("missing GDN replay scratch for encode_replay_gdn")?;
        let row_offset = offset + 1;
        let need_rows = row_offset + rows;
        let kv_count = self.kv_shapes.len();
        let mut gdn_list: Vec<(usize, &LoadedGdn)> = Vec::new();
        for layer in &self.layers {
            for op in &layer.ops {
                if let LoadedOp::GdnBlock { gdn_index, gdn, .. } = op {
                    ensure!(
                        gdn.tiled_key_heads
                            && gdn.head_dim == qwen36::GDN_DIM
                            && gdn.conv_kernel == 4,
                        "encode_replay_gdn requires tiled GDN layers"
                    );
                    gdn_list.push((*gdn_index, gdn));
                }
            }
        }
        if gdn_list.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            let first = gdn_list[0].1;
            let same_shape = gdn_list.iter().all(|(_, g)| {
                g.k_heads == first.k_heads
                    && g.v_heads == first.v_heads
                    && g.eps == first.eps
            });
            if same_shape && rows <= qwen36::gdn_replay_batched_max_rows(ctx) {
                let qkv_w = (2 * first.k_heads + first.v_heads) * qwen36::GDN_DIM;
                let s_len = first.v_heads * qwen36::GDN_DIM * qwen36::GDN_DIM;
                let mut addrs = Vec::with_capacity(
                    gdn_list.len() * qwen36::GDN_REPLAY_PTRS_PER_LAYER,
                );
                for &(gdn_index, gdn) in &gdn_list {
                    let st = gdn_slot(state, kv_count, gdn_index)?;
                    let buf = replay.layers[gdn_index]
                        .as_ref()
                        .context("missing GDN layer replay buffer")?;
                    ensure!(
                        buf.qkv_f32.numel() >= need_rows * qkv_w
                            && buf.alpha_f32.numel() >= need_rows * first.v_heads
                            && buf.beta_f32.numel() >= need_rows * first.v_heads,
                        "GDN replay inputs too small for offset {offset} + {rows} rows"
                    );
                    ensure!(
                        st.conv.numel() == 3 * qkv_w
                            && st.state.numel() == s_len
                            && gdn.conv_w_f32_ck.numel() == 4 * qkv_w,
                        "GDN replay state/weight shape mismatch"
                    );
                    let addr = |t: &Tensor| {
                        let (b, o) = t.binding();
                        b.address() + o as u64
                    };
                    addrs.extend_from_slice(&[
                        addr(&buf.qkv_f32),
                        addr(&gdn.conv_w_f32_ck),
                        addr(st.conv),
                        addr(&buf.alpha_f32),
                        addr(&buf.beta_f32),
                        addr(&gdn.ssm_a_neg_exp_f32),
                        addr(&gdn.dt_bias_f32),
                        addr(st.state),
                    ]);
                }
                let ptr_words = gdn_list.len() * qwen36::GDN_REPLAY_PTRS_PER_LAYER * 2;
                if replay.replay_ptrs.numel() >= ptr_words {
                    let ptrs_view = replay.replay_ptrs.view(0, &[ptr_words])?;
                    {
                        let mut cache = replay
                            .replay_ptrs_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if *cache != addrs {
                            ptrs_view.write_bytes(bytemuck::cast_slice(&addrs))?;
                            cache.clear();
                            cache.extend_from_slice(&addrs);
                        }
                    }
                    qwen36::gdn_replay_batched(
                        ctx,
                        pass,
                        &ptrs_view,
                        gdn_list.len(),
                        first.k_heads,
                        first.v_heads,
                        rows,
                        row_offset,
                        first.eps,
                    )?;
                    pass.memory_barrier()?;
                    qwen36::gdn_conv_window_batched(
                        ctx,
                        pass,
                        &ptrs_view,
                        gdn_list.len(),
                        first.k_heads,
                        first.v_heads,
                        rows,
                        row_offset,
                    )?;
                    return Ok(());
                }
            }
        }
        // Fallback: replay layer-by-layer in chunks of <= 4 rows using
        // `qwen36::gdn_step` + `gdn_conv_window`.
        let max_v_dim = gdn_list
            .iter()
            .map(|(_, g)| g.v_heads * qwen36::GDN_DIM)
            .max()
            .unwrap_or(1);
        let max_chunk = rows.min(4);
        let y_dummy = Tensor::zeros(ctx, &[max_chunk * max_v_dim], DType::BF16)?;
        for &(gdn_index, gdn) in &gdn_list {
            let st = gdn_slot(state, kv_count, gdn_index)?;
            let buf = replay.layers[gdn_index]
                .as_ref()
                .context("missing GDN layer replay buffer")?;
            let qkv_w = (2 * gdn.k_heads + gdn.v_heads) * qwen36::GDN_DIM;
            let v_dim = gdn.v_heads * qwen36::GDN_DIM;
            let params = qwen36::GdnParams {
                conv_w: &gdn.conv_w_f32_ck,
                ssm_a: &gdn.ssm_a_neg_exp_f32,
                dt_bias: &gdn.dt_bias_f32,
                norm: &gdn.norm_w_f32,
            };
            let gdn_st = qwen36::GdnState { conv: st.conv, s: st.state };
            for start in (0..rows).step_by(4) {
                let chunk = (rows - start).min(4);
                let r0 = row_offset + start;
                let qkv_r = buf.qkv_f32.view(r0 * qkv_w, &[chunk * qkv_w])?;
                let ga_r =
                    buf.alpha_f32.view(r0 * gdn.v_heads, &[chunk * gdn.v_heads])?;
                let gb_r =
                    buf.beta_f32.view(r0 * gdn.v_heads, &[chunk * gdn.v_heads])?;
                let z_r = buf.gate_f32.view(r0 * v_dim, &[chunk * v_dim])?;
                let y_r = y_dummy.view(0, &[chunk * v_dim])?;
                qwen36::gdn_step(
                    ctx,
                    pass,
                    &params,
                    &gdn_st,
                    None,
                    &qkv_r,
                    &ga_r,
                    &gb_r,
                    &z_r,
                    &y_r,
                    chunk,
                    gdn.k_heads,
                    gdn.eps,
                )?;
                pass.memory_barrier()?;
                qwen36::gdn_conv_window(
                    ctx, pass, &params, &gdn_st, None, &qkv_r, chunk,
                )?;
                pass.memory_barrier()?;
            }
        }
        Ok(())
    }

    /// Encodes a packed multi-session verification pass (`Layout::Blocks`) with
    /// [`LogitsMode::All`], saving post-row-0 GDN snapshots when any run has
    /// `len > 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_batch_runs<'a>(
        &self,
        ctx: &'a MetalContext,
        runs: &[SessionRun<'_>],
        exec: &ExecScratch,
        spec_sc: &GraphSpecScratch,
        tokens_gpu: &Tensor,
        logits_buf: &Tensor,
    ) -> Result<ComputePass<'a>> {
        let total: usize = runs.iter().map(|r| r.len).sum();
        ensure!(
            (1..=MAX_BATCH_ROWS).contains(&total),
            "verify_batch_runs total rows {total} out of 1..={MAX_BATCH_ROWS}"
        );
        let any_multi = runs.iter().any(|r| r.len > 1);
        if any_multi && !self.gdn_shapes.is_empty() {
            ensure!(
                self.recurrent_rollback_supported(
                    runs.iter().map(|r| r.len).max().unwrap_or(0)
                ),
                "unsupported packed recurrent verify width"
            );
            let kv_count = self.kv_shapes.len();
            for run in runs {
                if run.len > 1 {
                    for g in 0..self.gdn_shapes.len() {
                        let st = gdn_slot(run.state, kv_count, g)?;
                        ensure!(
                            st.alt.is_some(),
                            "call UnifiedState::ensure_gdn_rollback_alt before verify_batch_runs"
                        );
                    }
                }
            }
        }
        let snap_row = (any_multi && !self.gdn_shapes.is_empty()).then_some(0);
        let df_aux =
            spec_sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, total));
        let mut pass = Some(ctx.begin_concurrent()?);
        #[cfg(target_os = "linux")]
        if let Some(p) = pass.as_ref() {
            p.set_short();
        }
        let mtp_hidden_out =
            self.mtp.is_some().then_some(&spec_sc.mtp_hidden_norm_bf16);
        self.forward_layout_pass_inner(
            ctx,
            &mut pass,
            None,
            runs,
            exec,
            Some(tokens_gpu),
            None,
            logits_buf,
            LogitsMode::All,
            snap_row,
            df_aux,
            spec_sc.gdn_replay.as_ref(),
            mtp_hidden_out,
        )?;
        pass.context("GPU verify_batch pass unexpectedly flushed")
    }

    /// Rolls back a single session block after [`Self::verify_batch_runs`]:
    /// restores post-row-0 GDN snapshot when `kept < total_rows` and replays
    /// the remaining `kept - 1` accepted rows when `kept > 1`.
    pub(crate) fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        state: &mut UnifiedState,
        spec_sc: &GraphSpecScratch,
        offset: usize,
        total_rows: usize,
        kept: usize,
    ) -> Result<()> {
        if self.gdn_shapes.is_empty() || kept >= total_rows {
            return Ok(());
        }
        let kv_count = self.kv_shapes.len();
        for g in 0..self.gdn_shapes.len() {
            state.take_gdn_rollback_snapshot(kv_count + g)?;
        }
        if kept > 1 {
            let pass = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            pass.set_short();
            self.encode_replay_gdn(ctx, &pass, state, spec_sc, offset, kept - 1)?;
            pass.commit_wait()?;
        }
        Ok(())
    }
}
