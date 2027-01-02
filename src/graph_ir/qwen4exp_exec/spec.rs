//! MTP draft head, DFlash2 drafting, speculative verification, rollback, and
//! loop sidecar hooks for [`Qwen4ExpGraphExec`].

use super::state::{PrefillScratch, SpecPending};
use super::*;
use crate::graph_ir::engine::DraftPolicy;

impl crate::graph_ir::engine::DraftPolicy for Qwen4ExpGraphExec {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut DFlash2Weights> {
        if !self.draft_gated_for(2, true) {
            return None;
        }
        self.dflash2.as_deref_mut()
    }

    #[cfg(target_os = "linux")]
    fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        self.default_drafts
    }

    fn serial_draft_ramp(&self) -> bool {
        self.mtp_wide_row_invariant && self.cfg.gguf_down_cols.is_none()
    }

    fn max_copy_drafts(&self) -> usize {
        if self.has_drafter() { self.copy_verify_max } else { 0 }
    }

    fn can_trim_drafts(&self, drafts: usize) -> bool {
        self.mtp_wide_row_invariant && drafts < GEMV_MAX_ROWS_WIDE
    }

    fn supports_sampled_copy(&self) -> bool {
        self.has_drafter()
    }

    fn has_neural_batch_drafter(&self) -> bool {
        self.has_dflash2()
    }
}

impl Qwen4ExpGraphExec {
    // --- MTP draft head ----------------------------------------------------

    pub(super) fn mtp_theta(&self) -> f32 {
        let cfg = &self.cfg;
        cfg.mtp.map_or(cfg.rope_parameters.rope_theta, |m| m.rope_theta)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_input<'p>(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        hidden: &Tensor,
        ids: &Tensor,
        s: &Qwen4ExpGraphScratch,
        ps: &'p PrefillScratch,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<&'p Tensor> {
        let cfg = &self.cfg;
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

    #[allow(clippy::too_many_arguments)]
    fn mtp_block(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: AttnPos<'_>,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let theta = self.mtp_theta();

        let MixerW::Attn(w) = &mtp.layer.mixer else {
            bail!("draft head block is not attention")
        };
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = &mst.layer
        else {
            bail!("draft head state is not attention")
        };
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &mtp.layer.attn_hc,
            hyper,
            &ps.hc,
            ps.m,
            &s.dequant,
            None,
            ps.verify,
        )?;
        let mtp_fuse = ps.m <= GEMV_MAX_ROWS_WIDE;
        let mtp_hc = mtp_fuse.then_some(HcInjectTarget { hyper, inj: &ps.hc.inj, g });
        let attn_injected = self.attn_batched_theta(
            ctx, pass, w, &s.dequant, ps, k_cache, v_cache, idx_keys, blk_keys, pos0,
            theta, rope, mtp_hc,
        )?;
        if attn_injected {
            pass.level_barrier(&[hyper])?;
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                &ps.hc,
                ps.m,
                &s.dequant,
                None,
                ps.verify,
            )?;
        } else {
            pass.level_barrier(&[&ps.branch_out])?;
            self.hc_read_rows_with_inject(
                ctx,
                pass,
                &mtp.layer.mlp_hc,
                hyper,
                &ps.hc,
                ps.m,
                &s.dequant,
                Some(&ps.branch_out),
                ps.verify,
            )?;
        }
        let moe_injected = prefill_moe(
            ctx,
            pass,
            &moe_dims(cfg),
            &mtp.layer.ffn.get(),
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

    #[allow(clippy::too_many_arguments)]
    fn attn_cache_writes(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &AttnW,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        layer: &LayerState,
        pos: usize,
        rope: Rope<'_>,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let eps = cfg.rms_norm_eps;
        let rot = cfg.rotary_dim();
        let m = ps.m;
        let idx = &cfg.indexer;
        let theta = self.mtp_theta();
        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = layer else {
            bail!("draft head state is not attention")
        };

        let grouped = gguf_project_sets(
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mtp_block_caches(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        mst: &MtpState,
        hidden: &Tensor,
        ids: &Tensor,
        pos0: usize,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        overrides: &[RowOverride],
        x_staged: bool,
    ) -> Result<()> {
        let hyper =
            self.mtp_input(ctx, pass, mtp, hidden, ids, s, ps, overrides, x_staged)?;
        let MixerW::Attn(w) = &mtp.layer.mixer else {
            bail!("draft head block is not attention")
        };
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            &mtp.layer.attn_hc,
            hyper,
            &ps.hc,
            ps.m,
            &s.dequant,
            None,
            ps.verify,
        )?;
        self.attn_cache_writes(ctx, pass, w, s, ps, &mst.layer, pos0, rope)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mtp_catch_up(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        mst: &MtpState,
        pos: usize,
        s: &Qwen4ExpGraphScratch,
        ps: &PrefillScratch,
        rope: Rope<'_>,
        images: &[ImageEmbeds<'_>],
    ) -> Result<()> {
        let wide = self.cfg.hc_width();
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
                row_overrides(images, first_token, rows, self.cfg.hidden_size)?;
            pass.level_barrier(&[hidden_in])?;
            let ps_rows = ps.rows(rows)?;
            let hidden = hidden_in.view(0, &[rows, wide])?;
            let x_staged = self.embed_paged.is_some();
            if x_staged && pos == 0 {
                let h = self.cfg.hidden_size;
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
        copy_words(ctx, pass, &ps.hyper.view((m - 1) * wide, &[wide])?, &mst.hidden)?;
        pass.level_barrier(&[&mst.hidden])
    }

    // --- speculation (MTP blk.{n_layer}, DFlash2, HybridDrafter, ContextCopy) ---

    fn draft_gated_for(&self, drafts: usize, use_dflash2: bool) -> bool {
        if self.draft_gate_force {
            return cfg!(target_os = "linux");
        }
        let wide = if use_dflash2 {
            self.wide_row_invariant || self.cfg.gguf_down_cols.is_none()
        } else {
            self.mtp_wide_row_invariant
        };
        if wide {
            return self.draft_gate && drafts < GEMV_MAX_ROWS_WIDE;
        }
        self.draft_gate
            && drafts < CONCURRENT_ROWS_MAX
            && (self.cfg.gguf_down_cols.is_none()
                || self.g16_row_invariant
                || self.hybrid_reduction)
    }

    fn has_drafter(&self) -> bool {
        self.mtp.is_some() || self.dflash2.is_some()
    }

    fn draft_wide(&self, state: &Qwen4ExpGraphState) -> bool {
        !self.draft_narrow || state.draft_vocab.wide(state.pos)
    }

    fn ensure_room(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphScratch,
        m: usize,
    ) -> Result<()> {
        let prev_cap = state.capacity;
        state.ensure_capacity(ctx, state.pos + m + self.verify_max_drafts())?;
        let cap_grew = state.capacity > prev_cap;
        if let Some(dst) = &mut state.dflash2 {
            dst.ensure_full_capacity_for_pos(
                ctx,
                state.pos + m + self.verify_max_drafts(),
                state.pos,
            )?;
        }
        let prefill_grew =
            s.prefill.as_ref().map_or(0, |p| p.m) < m.min(self.prefill_chunk);
        s.ensure_prefill(ctx, self, m)?;
        #[cfg(target_os = "linux")]
        if cap_grew || prefill_grew {
            state.ahead.verify.clear();
        }
        let _ = (cap_grew, prefill_grew);
        s.ensure_spec_rows(ctx, self, state, m)
    }

    #[allow(dead_code)]
    pub(crate) fn set_draft_policy(&mut self, narrow: bool, gate: bool) {
        self.draft_narrow = narrow;
        self.draft_gate = gate && cfg!(target_os = "linux");
    }

    pub(crate) fn max_drafts(&self) -> usize {
        if self.has_drafter() { self.spec_max_drafts } else { 0 }
    }

    pub(crate) fn verify_max_drafts(&self) -> usize {
        if self.has_drafter() { self.verify_max_drafts } else { 0 }
    }

    pub(super) fn max_verify_drafts(&self) -> usize {
        self.verify_max_drafts().max(self.max_copy_drafts())
    }

    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Qwen4ExpGraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        let sp = scratch.spec.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without spec scratch")
        })?;
        sp.dists.write_point_mass(drafts)
    }

    pub(crate) fn self_gating_drafts(
        &self,
        state: &Qwen4ExpGraphState,
        drafts: usize,
    ) -> bool {
        state.use_dflash2() && self.draft_gated_for(drafts, true)
    }

    pub(crate) fn observe_spec_step(
        &self,
        state: &mut Qwen4ExpGraphState,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let verified = if state.last_verified_dflash2 {
            DrafterKind::DFlash2
        } else {
            DrafterKind::Mtp
        };
        let pos = state.pos;
        if let Some(hybrid) = &mut state.hybrid {
            hybrid.observe(
                pos, verified, max_drafts, proposed, accepted, step_ms, from_copy,
            );
        }
    }

    pub(crate) fn reset_draft_rng(&self, state: &mut Qwen4ExpGraphState) {
        if let Some(dst) = &state.dflash2 {
            dst.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.dflash2.is_some();
        state.last_verified_dflash2 = state.dflash2.is_some();
    }

    #[cfg(target_os = "linux")]
    fn take_verify_ahead<'a>(
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        m: usize,
        params: &SamplingParams,
        step0: usize,
        has_tree_commit: bool,
    ) -> Result<Option<EncodedPass<'a>>> {
        state.ahead.drawn = Some((*params, step0));
        let cached = std::mem::take(&mut state.ahead.verify);
        let begun_now = ctx.passes_begun();
        for ahead in cached {
            let same = ahead.pos == state.pos
                && ahead.conv_slot == state.conv_slot
                && ahead.m == m
                && ahead.params == *params
                && ahead.step0 == step0
                && ahead.begun == begun_now
                && ahead.has_tree_commit == has_tree_commit;
            if same {
                return ahead.pass.attach(ctx).map(Some);
            }
        }
        Ok(None)
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_verify_ahead_after_tree(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        chain: usize,
        tree_commit: (usize, usize),
        params: &SamplingParams,
        step0: usize,
        draft: &PendingPass<'_>,
    ) -> Result<()> {
        state.ahead.verify.clear();
        if ctx.profiling() {
            return Ok(());
        }
        let Some(capacity) = s.prefill.as_ref() else { return Ok(()) };
        let max_m = (1 + chain).min(capacity.m);
        if max_m < 2 || state.pos + max_m + self.verify_max_drafts() > state.capacity()
        {
            return Ok(());
        }
        // Most linear steps following a tree fork pick k=2, 3, 1, 4 (m=3, 4, 2, 5).
        let mut order = [0usize; MAX_DRAFTS];
        let mut n_order = 0usize;
        for preferred in [3usize, 4, 2, 5] {
            if preferred <= max_m {
                order[n_order] = preferred;
                n_order += 1;
            }
        }
        for m in (6..=max_m).rev() {
            order[n_order] = m;
            n_order += 1;
        }
        let mut encoded_list = Vec::with_capacity(n_order);
        for (idx, &m) in order[..n_order].iter().enumerate() {
            if idx > 0 && draft.is_done() {
                break;
            }
            let ps = capacity.rows(m)?.for_verify(s)?;
            let pass = self
                .encode_batch_with_tree_commit(
                    ctx,
                    state,
                    s,
                    core,
                    &ps,
                    BatchMode::Verify { params, step0 },
                    Some(tree_commit),
                )?
                .detach();
            encoded_list.push((m, pass));
        }
        let begun = ctx.passes_begun();
        for (m, pass) in encoded_list {
            state.ahead.verify.push(VerifyAhead {
                pass,
                pos: state.pos,
                conv_slot: state.conv_slot,
                m,
                params: *params,
                step0,
                begun,
                has_tree_commit: true,
            });
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_verify_ahead(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        chain: usize,
        fed: usize,
        prev_m: usize,
        drafted_dflash2: bool,
        draft: &PendingPass<'_>,
    ) -> Result<()> {
        state.ahead.verify.clear();
        let Some((params, step0)) = state.ahead.drawn.take() else { return Ok(()) };
        if ctx.profiling() {
            return Ok(());
        }
        let max_m = 1 + chain;
        let Some(capacity) = s.prefill.as_ref() else { return Ok(()) };
        if capacity.m < max_m
            || state.pos + max_m + self.verify_max_drafts() > state.capacity()
        {
            return Ok(());
        }
        let step0 = step0 + fed;
        let gated = self.draft_gated_for(chain, drafted_dflash2);
        let mut order = [0usize; MAX_DRAFTS];
        let mut n_order = 0usize;
        if gated {
            let preferred = prev_m.clamp(2, max_m);
            order[n_order] = preferred;
            n_order += 1;
            if max_m != preferred {
                order[n_order] = max_m;
                n_order += 1;
            }
            for m in (2..max_m).rev() {
                if m != preferred {
                    order[n_order] = m;
                    n_order += 1;
                }
            }
        } else {
            order[n_order] = max_m;
            n_order += 1;
        }
        let mut encoded_list = Vec::with_capacity(n_order);
        for (idx, &m) in order[..n_order].iter().enumerate() {
            if idx > 0 && draft.is_done() {
                break;
            }
            let ps = capacity.rows(m)?.for_verify(s)?;
            let pass = self
                .encode_batch(
                    ctx,
                    state,
                    s,
                    core,
                    &ps,
                    BatchMode::Verify { params: &params, step0 },
                )?
                .detach();
            encoded_list.push((m, pass));
        }
        let begun = ctx.passes_begun();
        for (m, pass) in encoded_list {
            state.ahead.verify.push(VerifyAhead {
                pass,
                pos: state.pos,
                conv_slot: state.conv_slot,
                m,
                params,
                step0,
                begun,
                has_tree_commit: false,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_head_logits(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mtp: &MtpW,
        x: &Tensor,
        sp: &SpecScratch,
        s: &Qwen4ExpGraphScratch,
        wide: bool,
        gate_step: Option<usize>,
    ) -> Result<Tensor> {
        let vocab = self.cfg.vocab_size;
        let head = mtp.head(self.draft_lm_head());
        let narrow = sp.draft_logits.as_ref().filter(|_| !wide && !head.has_lora());
        let Some(out) = narrow else {
            let logits = sp.logits.view(0, &[1, vocab])?;
            #[cfg(target_os = "linux")]
            if let Some(step) = gate_step
                && !head.has_lora()
            {
                let ind = sp.draft_indirect.view(step * 3, &[3])?;
                let x1 = x.view(0, &[x.numel()])?;
                let out1 = logits.view(0, &[vocab])?;
                match head {
                    LinearWeights::Affine(q) => {
                        let fast_q4 = q.bits == 4
                            && q.group_size == 64
                            && q.in_features().is_multiple_of(64)
                            && x1.binding().1.is_multiple_of(16);
                        let gx = if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_groups_x(
                                &[(q, &out1)],
                            )
                        } else {
                            crate::kernels::quant::gemv_quant_groups_x(q)?
                        };
                        crate::kernels::spec::spec_draft_gate_indirect(
                            ctx,
                            pass,
                            &sp.draft_probs,
                            step,
                            gx,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                            &ind,
                        )?;
                        pass.level_barrier(&[&sp.draft_indirect])?;
                        if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_indirect(
                                ctx,
                                pass,
                                &x1,
                                &[(q, &out1)],
                                &ind,
                            )?;
                        } else {
                            crate::kernels::quant::gemv_quant_indirect(
                                ctx, pass, q, &x1, &out1, &ind,
                            )?;
                        }
                        pass.level_barrier(&[&logits])?;
                        return logits.view(0, &[vocab]);
                    }
                    LinearWeights::Gguf(g) if g.parts.len() == 1 => {
                        let p = &g.parts[0];
                        let gx = crate::kernels::qwen_gguf::gemv_sets_groups_x(
                            ctx,
                            x,
                            &[(p, &logits)],
                            1,
                            p.cols,
                        )?;
                        crate::kernels::spec::spec_draft_gate_indirect(
                            ctx,
                            pass,
                            &sp.draft_probs,
                            step,
                            gx,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                            &ind,
                        )?;
                        pass.level_barrier(&[&sp.draft_indirect])?;
                        crate::kernels::qwen_gguf::gemv_sets_indirect(
                            ctx,
                            pass,
                            x,
                            &[(p, &logits)],
                            1,
                            p.cols,
                            None,
                            &ind,
                        )?;
                        pass.level_barrier(&[&logits])?;
                        return logits.view(0, &[vocab]);
                    }
                    _ => {}
                }
            }
            let _ = gate_step;
            if let LinearWeights::Affine(q) = head
                && q.lora.is_none()
            {
                let x1 = x.view(0, &[x.numel()])?;
                let out1 = logits.view(0, &[vocab])?;
                #[cfg(target_os = "linux")]
                if q.bits == 4
                    && q.group_size == 64
                    && q.in_features().is_multiple_of(64)
                    && x1.binding().1.is_multiple_of(16)
                {
                    crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets(
                        ctx,
                        pass,
                        &x1,
                        &[(q, &out1)],
                    )?;
                } else {
                    crate::kernels::quant::gemv_quant(ctx, pass, q, &x1, &out1)?;
                }
                #[cfg(not(target_os = "linux"))]
                crate::kernels::quant::gemv_quant(ctx, pass, q, &x1, &out1)?;
            } else {
                project_mat(ctx, pass, x, head, &logits, &s.dequant)?;
            }
            pass.level_barrier(&[&logits])?;
            return logits.view(0, &[vocab]);
        };
        let views;
        let [low, special] = match &mtp.shortlist {
            Some(packed) => packed,
            None => {
                views = [
                    head_rows(head, 0, DRAFT_LOW_ROWS)?,
                    head_rows(head, DRAFT_SPECIAL_FROM, vocab - DRAFT_SPECIAL_FROM)?,
                ];
                &views
            }
        };
        let low_out = out.view(0, &[1, DRAFT_LOW_ROWS])?;
        let special_out =
            out.view(DRAFT_SPECIAL_FROM, &[1, vocab - DRAFT_SPECIAL_FROM])?;
        match (low, special) {
            (LinearWeights::Affine(l), LinearWeights::Affine(h)) => {
                let x1 = x.view(0, &[x.numel()])?;
                let low1 = out.view(0, &[DRAFT_LOW_ROWS])?;
                let spec1 =
                    out.view(DRAFT_SPECIAL_FROM, &[vocab - DRAFT_SPECIAL_FROM])?;
                let pairs = [(l, &low1), (h, &spec1)];
                #[cfg(target_os = "linux")]
                {
                    let fast_q4 = l.bits == 4
                        && l.group_size == 64
                        && h.bits == 4
                        && h.group_size == 64
                        && l.in_features().is_multiple_of(64)
                        && x1.binding().1.is_multiple_of(16);
                    if let Some(step) = gate_step {
                        let ind = sp.draft_indirect.view(step * 3, &[3])?;
                        let gx = if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_groups_x(
                                &pairs,
                            )
                        } else {
                            crate::kernels::quant::gemv_quant_sets_groups_x(
                                &x1, &pairs,
                            )?
                        };
                        crate::kernels::spec::spec_draft_gate_indirect(
                            ctx,
                            pass,
                            &sp.draft_probs,
                            step,
                            gx,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                            &ind,
                        )?;
                        pass.level_barrier(&[&sp.draft_indirect])?;
                        if fast_q4 {
                            crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets_indirect(
                                ctx, pass, &x1, &pairs, &ind,
                            )?;
                        } else {
                            crate::kernels::quant::gemv_quant_sets_indirect(
                                ctx, pass, &x1, &pairs, &ind,
                            )?;
                        }
                    } else if fast_q4 {
                        crate::kernels::qwen_gguf::gemv_affine_q4_g64_sets(
                            ctx, pass, &x1, &pairs,
                        )?;
                    } else {
                        crate::kernels::quant::gemv_quant_sets(ctx, pass, &x1, &pairs)?;
                    }
                }
                #[cfg(not(target_os = "linux"))]
                crate::kernels::quant::gemv_quant_sets(ctx, pass, &x1, &pairs)?;
            }
            (LinearWeights::Gguf(l), LinearWeights::Gguf(h)) => {
                #[cfg(target_os = "linux")]
                if let Some(step) = gate_step
                    && l.parts.len() == 1
                    && h.parts.len() == 1
                {
                    let ind = sp.draft_indirect.view(step * 3, &[3])?;
                    let pairs = [(&l.parts[0], &low_out), (&h.parts[0], &special_out)];
                    let gx = crate::kernels::qwen_gguf::gemv_sets_groups_x(
                        ctx,
                        x,
                        &pairs,
                        1,
                        l.parts[0].cols,
                    )?;
                    crate::kernels::spec::spec_draft_gate_indirect(
                        ctx,
                        pass,
                        &sp.draft_probs,
                        step,
                        gx,
                        DRAFT_MIN_PROB[1],
                        DRAFT_MIN_PROB[2],
                        &ind,
                    )?;
                    pass.level_barrier(&[&sp.draft_indirect])?;
                    crate::kernels::qwen_gguf::gemv_sets_indirect(
                        ctx,
                        pass,
                        x,
                        &pairs,
                        1,
                        l.parts[0].cols,
                        None,
                        &ind,
                    )?;
                } else {
                    gguf_gemv_sets(
                        ctx,
                        pass,
                        x,
                        &[(l, &low_out), (h, &special_out)],
                        1,
                    )?;
                }
                #[cfg(not(target_os = "linux"))]
                gguf_gemv_sets(ctx, pass, x, &[(l, &low_out), (h, &special_out)], 1)?;
            }
            _ => {
                project_mat(ctx, pass, x, special, &special_out, &s.dequant)?;
                project_mat(ctx, pass, x, low, &low_out, &s.dequant)?;
            }
        }
        pass.level_barrier(&[out])?;
        Ok(out.clone())
    }

    pub(super) fn dflash2_verify_cost(&self) -> crate::dflash2::VerifyCost {
        use crate::dflash2::VerifyCost;
        let fallback = if self.cfg.num_experts >= 512 {
            VerifyCost::LARGE_MOE
        } else {
            VerifyCost::DEFAULT
        };
        fallback.gate(true, self.dflash2.as_deref()).unwrap_or(fallback)
    }

    fn collect_dflash2_proposals(
        &self,
        sp: &SpecScratch,
        drafts: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::{Proposals, VerifyCost};

        let cost = if self.cfg.num_experts >= 512 {
            VerifyCost::LARGE_MOE
        } else {
            VerifyCost::DEFAULT
        };
        let gate =
            cost.gate(self.draft_gated_for(drafts, true), self.dflash2.as_deref());
        Proposals::new(&sp.draft_tokens, &sp.draft_probs).read(drafts, gate)
    }

    fn collect_drafts(
        &self,
        state: &mut Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        committed: PendingPass<'_>,
        drafts: usize,
        pending: &SpecPending,
    ) -> Result<Vec<u32>> {
        let done = committed.wait_retain_polled()?;
        if self.profile {
            let t = done.timing()?;
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
            let gap = pending
                .verify_gpu_end
                .map_or(f64::NAN, |end| (t.gpu_start_secs - end) * 1e3);
            eprintln!(
                "profile draft m={} chain={}: gpu {:.2} ms, started {gap:.3} ms after verify ended",
                pending.tokens.len(),
                pending.chain,
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
        }
        if drafts == 0 {
            #[cfg(target_os = "linux")]
            if let Some(sess) = state.tree.as_mut() {
                sess.staged_tree = None;
            }
            return Ok(Vec::new());
        }
        #[cfg(target_os = "linux")]
        if pending.drafted_tree_selector {
            let tds = s.tree_draft_scratch.as_ref().ok_or_else(|| {
                anyhow::anyhow!("tree draft scratch missing after tree selector pass")
            })?;
            return self.collect_tree_decision(state, tds);
        }
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        if pending.drafted_dflash2 {
            return self.collect_dflash2_proposals(sp, drafts);
        }
        let tokens = sp.draft_tokens.to_u32()?[..drafts].to_vec();
        if !self.draft_gated_for(drafts, false) {
            return Ok(tokens);
        }
        let probs = sp.draft_probs.to_f32()?;
        Ok(gate_proposals(tokens, &probs[..drafts]))
    }

    #[cfg(target_os = "linux")]
    fn populate_replay_rollback_ptrs(
        &self,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
    ) -> Result<(usize, bool)> {
        let cfg = &self.cfg;
        let gdn_count = sp.state_before.len();
        if gdn_count == 0 {
            return Ok((0, false));
        }
        let conv_c = cfg.gdn_conv_channels();
        let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
        let (sb0_buf, sb0_off) = sp.state_before[0].binding();
        let raw_tag = state.id ^ (sb0_buf.address() + sb0_off as u64).rotate_left(17);
        let tag = if raw_tag == 0 { 1 } else { raw_tag };
        let mut conv_ok = conv_c.is_multiple_of(4);
        if conv_ok {
            for (idx, lstate) in state
                .layers
                .iter()
                .filter(|l| matches!(l, LayerState::Gdn { .. }))
                .enumerate()
            {
                if let LayerState::Gdn { conv_windows, .. } = lstate {
                    let (_, xo) = sp.conv_in[idx].binding();
                    let (_, w0o) = conv_windows[0].binding();
                    let (_, w1o) = conv_windows[1].binding();
                    if !xo.is_multiple_of(4)
                        || !w0o.is_multiple_of(4)
                        || !w1o.is_multiple_of(4)
                        || conv_windows[0].shape() != [conv_c, conv_s]
                    {
                        conv_ok = false;
                        break;
                    }
                }
            }
        }
        if sp.rollback_ptrs_tag.load(Ordering::Relaxed) != tag {
            let mut replay_addrs =
                [Vec::with_capacity(gdn_count * 6), Vec::with_capacity(gdn_count * 6)];
            let mut conv_addrs =
                [Vec::with_capacity(gdn_count * 3), Vec::with_capacity(gdn_count * 3)];
            let mut gi = 0usize;
            for (layer, lstate) in self.layers.iter().zip(&state.layers) {
                if let (MixerW::Gdn(w), LayerState::Gdn { state: st, conv_windows }) =
                    (&layer.mixer, lstate)
                {
                    let (sbb, sbo) = sp.state_before[gi].binding();
                    let (stb, sto) = st.binding();
                    let (xb, xo) = sp.conv_in[gi].binding();
                    let (cwb, cwo) = w.conv_w.binding();
                    let (gb, go) = sp.gdn_gates[gi].binding();
                    let (w0b, w0o) = conv_windows[0].binding();
                    let (w1b, w1o) = conv_windows[1].binding();
                    let sb_addr = sbb.address() + sbo as u64;
                    let st_addr = stb.address() + sto as u64;
                    let x_addr = xb.address() + xo as u64;
                    let cw_addr = cwb.address() + cwo as u64;
                    let g_addr = gb.address() + go as u64;
                    let w0_addr = w0b.address() + w0o as u64;
                    let w1_addr = w1b.address() + w1o as u64;
                    replay_addrs[0].extend_from_slice(&[
                        sb_addr, st_addr, w1_addr, x_addr, cw_addr, g_addr,
                    ]);
                    conv_addrs[0].extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                    replay_addrs[1].extend_from_slice(&[
                        sb_addr, st_addr, w0_addr, x_addr, cw_addr, g_addr,
                    ]);
                    conv_addrs[1].extend_from_slice(&[w0_addr, x_addr, w1_addr]);
                    gi += 1;
                }
            }
            ensure!(gi == gdn_count, "GDN layer count mismatch in rollback table");
            sp.rollback_replay_ptrs[0]
                .write_bytes(bytemuck::cast_slice(&replay_addrs[0]))?;
            sp.rollback_replay_ptrs[1]
                .write_bytes(bytemuck::cast_slice(&replay_addrs[1]))?;
            sp.rollback_conv_ptrs[0]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
            sp.rollback_conv_ptrs[1]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
            sp.rollback_ptrs_tag.store(tag, Ordering::Relaxed);
        }
        Ok((gdn_count, conv_ok))
    }

    #[cfg(target_os = "linux")]
    pub(super) fn has_deferred_gdn(&self, s: &Qwen4ExpGraphScratch) -> bool {
        s.spec.as_ref().is_some_and(|sp| !sp.deferred_kv.is_empty())
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn has_deferred_gdn(&self, _s: &Qwen4ExpGraphScratch) -> bool {
        false
    }

    #[cfg(target_os = "linux")]
    fn populate_deferred_commit_ptrs(
        &self,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
    ) -> Result<(usize, bool)> {
        let cfg = &self.cfg;
        let gdn_count = sp.deferred_kv.len();
        if gdn_count == 0 {
            return Ok((0, false));
        }
        let conv_c = cfg.gdn_conv_channels();
        let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
        let (kv0_buf, kv0_off) = sp.deferred_kv[0].binding();
        let raw_tag = state.id ^ (kv0_buf.address() + kv0_off as u64).rotate_left(19);
        let tag = if raw_tag == 0 { 1 } else { raw_tag };
        let mut conv_ok = conv_c.is_multiple_of(4);
        if conv_ok {
            for (idx, lstate) in state
                .layers
                .iter()
                .filter(|l| matches!(l, LayerState::Gdn { .. }))
                .enumerate()
            {
                if let LayerState::Gdn { conv_windows, .. } = lstate {
                    let (_, xo) = sp.conv_in[idx].binding();
                    let (_, w0o) = conv_windows[0].binding();
                    let (_, w1o) = conv_windows[1].binding();
                    if !xo.is_multiple_of(4)
                        || !w0o.is_multiple_of(4)
                        || !w1o.is_multiple_of(4)
                        || conv_windows[0].shape() != [conv_c, conv_s]
                    {
                        conv_ok = false;
                        break;
                    }
                }
            }
        }
        if sp.deferred_ptrs_tag.load(Ordering::Relaxed) != tag {
            let mut commit_addrs = Vec::with_capacity(gdn_count * 3);
            let mut conv_addrs =
                [Vec::with_capacity(gdn_count * 3), Vec::with_capacity(gdn_count * 3)];
            let mut gi = 0usize;
            for lstate in &state.layers {
                if let LayerState::Gdn { state: st, conv_windows } = lstate {
                    let (stb, sto) = st.binding();
                    let (kvb, kvo) = sp.deferred_kv[gi].binding();
                    let (gb, go) = sp.deferred_gates[gi].binding();
                    let (xb, xo) = sp.conv_in[gi].binding();
                    let (w0b, w0o) = conv_windows[0].binding();
                    let (w1b, w1o) = conv_windows[1].binding();
                    let x_addr = xb.address() + xo as u64;
                    let w0_addr = w0b.address() + w0o as u64;
                    let w1_addr = w1b.address() + w1o as u64;
                    commit_addrs.extend_from_slice(&[
                        stb.address() + sto as u64,
                        kvb.address() + kvo as u64,
                        gb.address() + go as u64,
                    ]);
                    conv_addrs[0].extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                    conv_addrs[1].extend_from_slice(&[w0_addr, x_addr, w1_addr]);
                    gi += 1;
                }
            }
            ensure!(gi == gdn_count, "GDN layer count mismatch in deferred table");
            sp.deferred_commit_ptrs.write_bytes(bytemuck::cast_slice(&commit_addrs))?;
            sp.rollback_conv_ptrs[0]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
            sp.rollback_conv_ptrs[1]
                .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
            sp.deferred_ptrs_tag.store(tag, Ordering::Relaxed);
        }
        Ok((gdn_count, conv_ok))
    }

    #[cfg(target_os = "linux")]
    pub(super) fn encode_deferred_gdn_commit(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
        m: usize,
        keep: usize,
    ) -> Result<()> {
        let (gdn_count, _) = self.populate_deferred_commit_ptrs(state, sp)?;
        crate::kernels::gdn::gdn_deferred_commit_batched(
            ctx,
            pass,
            &sp.deferred_commit_ptrs,
            gdn_count,
            m,
            self.cfg.linear_num_value_heads,
            Pos::host(keep),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_rollback_selected(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
        m: usize,
        accepted: &Tensor,
        keep_rows: &Tensor,
    ) -> Result<()> {
        if m <= 1 {
            return Ok(());
        }
        let cfg = &self.cfg;
        let heads = cfg.linear_num_value_heads;
        let per_state = heads * GDN_HEAD_DIM * GDN_HEAD_DIM;
        #[cfg(target_os = "linux")]
        let replay_done = if !sp.deferred_kv.is_empty() {
            // In deferred mode, the live GDN state stays untouched until the
            // exact accepted count is committed in `encode_batch` or
            // `encode_trunk_rollback_host`. Roll back only the conv windows here.
            let (gdn_count, conv_ok) = self.populate_deferred_commit_ptrs(state, sp)?;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            if conv_ok {
                crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                    ctx,
                    pass,
                    &sp.rollback_conv_ptrs[state.conv_slot],
                    gdn_count,
                    conv_c,
                    conv_s,
                    Pos::gpu(keep_rows, 1, m),
                    m,
                )?;
            } else {
                let mut gdn_index = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { conv_windows, .. } = lstate {
                        let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                        conv_window_rollback_if_lt(
                            ctx,
                            pass,
                            &conv_windows[1 - state.conv_slot],
                            &x,
                            &conv_windows[state.conv_slot],
                            Pos::gpu(keep_rows, 1, m),
                            m,
                        )?;
                        gdn_index += 1;
                    }
                }
            }
            true
        } else if !sp.state_before.is_empty() {
            let (gdn_count, conv_ok) = self.populate_replay_rollback_ptrs(state, sp)?;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            crate::kernels::gdn::gdn_rollback_replay_batched(
                ctx,
                pass,
                &sp.rollback_replay_ptrs[state.conv_slot],
                gdn_count,
                m,
                heads,
                cfg.linear_num_key_heads,
                Pos::gpu(keep_rows, 1, m),
                true,
            )?;
            if conv_ok {
                crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                    ctx,
                    pass,
                    &sp.rollback_conv_ptrs[state.conv_slot],
                    gdn_count,
                    conv_c,
                    conv_s,
                    Pos::gpu(keep_rows, 1, m),
                    m,
                )?;
            } else {
                let mut gdn_index = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { conv_windows, .. } = lstate {
                        let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                        conv_window_rollback_if_lt(
                            ctx,
                            pass,
                            &conv_windows[1 - state.conv_slot],
                            &x,
                            &conv_windows[state.conv_slot],
                            Pos::gpu(keep_rows, 1, m),
                            m,
                        )?;
                        gdn_index += 1;
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(target_os = "linux")]
        let batched_done = if replay_done {
            true
        } else {
            let gdn_count = sp.mid.len();
            let words = state
                .layers
                .iter()
                .find_map(|l| match l {
                    LayerState::Gdn { state: st, .. } => Some(st.byte_len() / 4),
                    _ => None,
                })
                .unwrap_or(0);
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            if gdn_count > 0 && words.is_multiple_of(4) && conv_c.is_multiple_of(4) {
                let mut tag = 0u64;
                let mut align_ok = true;
                for (idx, lstate) in state
                    .layers
                    .iter()
                    .filter(|l| matches!(l, LayerState::Gdn { .. }))
                    .enumerate()
                {
                    if let LayerState::Gdn { state: st, conv_windows } = lstate {
                        let (mb, mo) = sp.mid[idx].binding();
                        let (_, so) = st.binding();
                        let (_, xo) = sp.conv_in[idx].binding();
                        let (_, w0o) = conv_windows[0].binding();
                        let (_, w1o) = conv_windows[1].binding();
                        if idx == 0 {
                            let raw =
                                state.id ^ (mb.address() + mo as u64).rotate_left(17);
                            tag = if raw == 0 { 1 } else { raw };
                        }
                        if !mo.is_multiple_of(16)
                            || !so.is_multiple_of(16)
                            || !xo.is_multiple_of(4)
                            || !w0o.is_multiple_of(4)
                            || !w1o.is_multiple_of(4)
                            || conv_windows[0].shape() != [conv_c, conv_s]
                        {
                            align_ok = false;
                            break;
                        }
                    }
                }
                if align_ok {
                    if sp.rollback_ptrs_tag.load(Ordering::Relaxed) != tag {
                        let mut copy_addrs = Vec::with_capacity(gdn_count * 2);
                        let mut conv_addrs = [
                            Vec::with_capacity(gdn_count * 3),
                            Vec::with_capacity(gdn_count * 3),
                        ];
                        let mut gi = 0usize;
                        for lstate in &state.layers {
                            if let LayerState::Gdn { state: st, conv_windows } = lstate
                            {
                                let (mb, mo) = sp.mid[gi].binding();
                                let (sb, so) = st.binding();
                                copy_addrs.push(mb.address() + mo as u64);
                                copy_addrs.push(sb.address() + so as u64);
                                let (xb, xo) = sp.conv_in[gi].binding();
                                let x_addr = xb.address() + xo as u64;
                                let (w0b, w0o) = conv_windows[0].binding();
                                let (w1b, w1o) = conv_windows[1].binding();
                                let w0_addr = w0b.address() + w0o as u64;
                                let w1_addr = w1b.address() + w1o as u64;
                                conv_addrs[0]
                                    .extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                                conv_addrs[1]
                                    .extend_from_slice(&[w0_addr, x_addr, w1_addr]);
                                gi += 1;
                            }
                        }
                        sp.rollback_copy_ptrs
                            .write_bytes(bytemuck::cast_slice(&copy_addrs))?;
                        sp.rollback_conv_ptrs[0]
                            .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
                        sp.rollback_conv_ptrs[1]
                            .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
                        sp.rollback_ptrs_tag.store(tag, Ordering::Relaxed);
                    }
                    crate::kernels::spec::copy_row_batched(
                        ctx,
                        pass,
                        &sp.rollback_copy_ptrs,
                        gdn_count,
                        words,
                        m - 1,
                        Arg::Gpu(accepted),
                    )?;
                    crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                        ctx,
                        pass,
                        &sp.rollback_conv_ptrs[state.conv_slot],
                        gdn_count,
                        conv_c,
                        conv_s,
                        Pos::gpu(keep_rows, 1, m),
                        m,
                    )?;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        #[cfg(not(target_os = "linux"))]
        let batched_done = false;
        if !batched_done {
            let mut gdn_index = 0usize;
            for lstate in &state.layers {
                if let LayerState::Gdn { state: st, conv_windows } = lstate {
                    let mid = sp.mid[gdn_index].view(0, &[m - 1, per_state])?;
                    copy_row(ctx, pass, &mid, Arg::Gpu(accepted), st)?;
                    let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                    conv_window_rollback_if_lt(
                        ctx,
                        pass,
                        &conv_windows[1 - state.conv_slot],
                        &x,
                        &conv_windows[state.conv_slot],
                        Pos::gpu(keep_rows, 1, m),
                        m,
                    )?;
                    gdn_index += 1;
                }
            }
        }
        if let (Some(pst), Some(x)) = (&state.ple, &sp.ple_conv_in) {
            let x = prefix_rows(x, m)?;
            conv_window_rollback_if_lt(
                ctx,
                pass,
                &pst.conv_windows[1 - state.conv_slot],
                &x,
                &pst.conv_windows[state.conv_slot],
                Pos::gpu(keep_rows, 1, m),
                m,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_rollback_host(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        state: &Qwen4ExpGraphState,
        sp: &SpecScratch,
        accepted: usize,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let heads = cfg.linear_num_value_heads;
        let per_state = heads * GDN_HEAD_DIM * GDN_HEAD_DIM;
        #[cfg(target_os = "linux")]
        let replay_done = if !sp.deferred_kv.is_empty() {
            let (gdn_count, conv_ok) = self.populate_deferred_commit_ptrs(state, sp)?;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            crate::kernels::gdn::gdn_deferred_commit_batched(
                ctx,
                pass,
                &sp.deferred_commit_ptrs,
                gdn_count,
                m,
                heads,
                Pos::host(accepted + 1),
            )?;
            if conv_ok {
                crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                    ctx,
                    pass,
                    &sp.rollback_conv_ptrs[state.conv_slot],
                    gdn_count,
                    conv_c,
                    conv_s,
                    Pos::host(accepted + 1),
                    m,
                )?;
            } else {
                let mut gdn_index = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { conv_windows, .. } = lstate {
                        let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                        conv_window_rollback(
                            ctx,
                            pass,
                            &conv_windows[1 - state.conv_slot],
                            &x,
                            &conv_windows[state.conv_slot],
                            accepted + 1,
                        )?;
                        gdn_index += 1;
                    }
                }
            }
            true
        } else if !sp.state_before.is_empty() {
            let (gdn_count, conv_ok) = self.populate_replay_rollback_ptrs(state, sp)?;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            crate::kernels::gdn::gdn_rollback_replay_batched(
                ctx,
                pass,
                &sp.rollback_replay_ptrs[state.conv_slot],
                gdn_count,
                m,
                heads,
                cfg.linear_num_key_heads,
                Pos::host(accepted + 1),
                true,
            )?;
            if conv_ok {
                crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                    ctx,
                    pass,
                    &sp.rollback_conv_ptrs[state.conv_slot],
                    gdn_count,
                    conv_c,
                    conv_s,
                    Pos::host(accepted + 1),
                    m,
                )?;
            } else {
                let mut gdn_index = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { conv_windows, .. } = lstate {
                        let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                        conv_window_rollback(
                            ctx,
                            pass,
                            &conv_windows[1 - state.conv_slot],
                            &x,
                            &conv_windows[state.conv_slot],
                            accepted + 1,
                        )?;
                        gdn_index += 1;
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let replay_done = false;
        if !replay_done {
            let mut gdn_index = 0usize;
            for lstate in &state.layers {
                if let LayerState::Gdn { state: st, conv_windows } = lstate {
                    let mid = sp.mid[gdn_index].view(
                        accepted * per_state,
                        &[heads, GDN_HEAD_DIM, GDN_HEAD_DIM],
                    )?;
                    copy_words(ctx, pass, &mid, st)?;
                    let x = prefix_rows(&sp.conv_in[gdn_index], m)?;
                    conv_window_rollback(
                        ctx,
                        pass,
                        &conv_windows[1 - state.conv_slot],
                        &x,
                        &conv_windows[state.conv_slot],
                        accepted + 1,
                    )?;
                    gdn_index += 1;
                }
            }
        }
        if let (Some(pst), Some(x)) = (&state.ple, &sp.ple_conv_in) {
            let x = prefix_rows(x, m)?;
            conv_window_rollback(
                ctx,
                pass,
                &pst.conv_windows[1 - state.conv_slot],
                &x,
                &pst.conv_windows[state.conv_slot],
                accepted + 1,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft_selected<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        pos0: usize,
        pending: u32,
        m: usize,
        chain: usize,
        params: &SamplingParams,
        draw0: usize,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.cfg;
        let wide = cfg.hc_width();
        let ratio = cfg.indexer.compress_ratio;
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head"))?;
        let mst =
            state.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head state"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let verify_limit = self.max_verify_drafts();
        let chain_limit = self.max_drafts();
        ensure!(
            (1..=verify_limit + 1).contains(&m) && chain <= chain_limit,
            "draft pass for {m} rows and {chain} proposals"
        );
        ensure!(
            pos0 + m + chain <= state.capacity(),
            "no room for the draft head's chain"
        );
        let ctrl = &sp.ctrl;
        let accepted = ctrl_word(ctrl, SLOT_ACCEPTED)?;
        let keep_rows = ctrl_word(ctrl, SLOT_KEEP)?;
        let chain_words: Vec<(Tensor, Tensor, Tensor)> = (0..chain)
            .map(|i| {
                Ok((
                    ctrl_word(ctrl, slot_pos(i))?,
                    ctrl_word(ctrl, slot_block(i))?,
                    ctrl_word(ctrl, slot_count(i))?,
                ))
            })
            .collect::<Result<_>>()?;

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph draft");
        #[cfg(target_os = "linux")]
        pass.set_short();
        let draws = sp.verify_tokens.view(0, &[m])?;
        spec_accept(
            ctx,
            &pass,
            &draws,
            &capacity.ids.view(0, &[m])?,
            ctrl,
            pos0,
            ratio,
            chain,
        )?;
        pass.level_barrier(&[ctrl])?;

        if m > 1 {
            self.encode_trunk_rollback_selected(
                ctx, &pass, state, sp, m, &accepted, &keep_rows,
            )?;
        }
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.dflash2, &state.dflash2, &s.dflash2)
        {
            let aux_buf = if m <= dsc.max_verify_rows {
                &dsc.aux_verify
            } else {
                &dsc.aux_prefill
            };
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                aux_buf,
                m,
                Arg::Gpu(&keep_rows),
                pos0,
                0,
                &s.dequant,
            )?;
            pass.level_barrier(&[&s.dequant])?;
        }

        let rope = Rope::Delta(state.rope_delta);
        let x_staged = self.embed_paged.is_some();
        if x_staged && !in_narrow_head(pending) {
            ensure!(pos0 > 0, "a verify pass at position 0");
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &mst.hidden.view(0, &[1, wide])?,
                &capacity.ids.view(0, &[1])?,
                pos0 - 1,
                s,
                &capacity.rows(1)?,
                rope,
                &[],
                true,
            )?;
            pass.level_barrier(&[])?;
        }
        let hidden = capacity.hyper.view(0, &[m, wide])?;
        copy_row(ctx, &pass, &hidden, Arg::Gpu(&accepted), &mst.hidden)?;
        let ps = capacity.rows(m)?;
        if x_staged {
            self.embed_draws_staged(
                ctx,
                &pass,
                &draws,
                &capacity.ids.view(0, &[m])?,
                &ps,
            )?;
        }
        if chain == 0 {
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &hidden,
                &draws,
                pos0,
                s,
                &ps,
                rope,
                &[],
                x_staged,
            )?;
        } else {
            self.mtp_block(
                ctx,
                &pass,
                mtp,
                mst,
                &hidden,
                &draws,
                AttnPos::host(pos0),
                s,
                &ps,
                rope,
                &[],
                x_staged,
            )?;
        }
        if chain > 0 {
            let hyper = ps
                .mtp_hyper
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("draft head without scratch"))?;
            copy_row(
                ctx,
                &pass,
                &hyper.view(0, &[m, wide])?,
                Arg::Gpu(&accepted),
                &sp.chain_in,
            )?;
            pass.level_barrier(&[&sp.chain_in])?;
            let ps1 = capacity.rows(1)?;
            let head_params = draft_params(params);
            let gated = self.draft_gated_for(chain, false);
            let mut last = sp.chain_in.view(0, &[1, wide])?;
            #[cfg(target_os = "linux")]
            let full_step_gate = gated && chain >= 3;
            #[cfg(not(target_os = "linux"))]
            let full_step_gate = false;
            if full_step_gate {
                #[cfg(target_os = "linux")]
                {
                    const GATE_SLOTS: usize = 96;
                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits0 = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        None,
                    )?;
                    let out0 = sp.draft_tokens.view(0, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits0,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0),
                        0,
                        true,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    let (pos0_w, blk0_w, cnt0_w) = &chain_words[0];
                    let at0 = AttnPos::gpu(pos0_w, pos0 + 1, pos0 + m, blk0_w, cnt0_w);
                    self.mtp_block(
                        ctx,
                        &pass,
                        mtp,
                        mst,
                        &last,
                        &out0,
                        at0,
                        s,
                        &ps1,
                        rope,
                        &[],
                        false,
                    )?;
                    last = hyper.view(0, &[1, wide])?;

                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits1 = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        None,
                    )?;
                    let out1 = sp.draft_tokens.view(1, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits1,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0 + 1),
                        1,
                        true,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens, &sp.draft_probs])?;

                    let mut prev_out = out1;
                    for i in 2..chain {
                        let spec_slice = sp
                            .draft_gate_specs
                            .view(i * GATE_SLOTS * 3, &[GATE_SLOTS * 3])?;
                        let ind_slice = sp
                            .draft_gate_ind
                            .view(i * GATE_SLOTS * 3, &[GATE_SLOTS * 3])?;
                        crate::kernels::spec::spec_draft_gate_many(
                            ctx,
                            &pass,
                            &sp.draft_probs,
                            &spec_slice,
                            &ind_slice,
                            i,
                            GATE_SLOTS,
                            DRAFT_MIN_PROB[1],
                            DRAFT_MIN_PROB[2],
                        )?;
                        pass.memory_barrier_indirect()?;
                        pass.begin_indirect_gate(ind_slice.binding(), GATE_SLOTS)?;

                        let (p_pos, p_blk, p_cnt) = &chain_words[i - 1];
                        let at = AttnPos::gpu(
                            p_pos,
                            pos0 + i,
                            pos0 + m + (i - 1),
                            p_blk,
                            p_cnt,
                        );
                        self.mtp_block(
                            ctx,
                            &pass,
                            mtp,
                            mst,
                            &last,
                            &prev_out,
                            at,
                            s,
                            &ps1,
                            rope,
                            &[],
                            false,
                        )?;
                        last = hyper.view(0, &[1, wide])?;
                        self.hc_read_rows_with_inject(
                            ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant,
                            None, false,
                        )?;
                        let logits = self.draft_head_logits(
                            ctx,
                            &pass,
                            mtp,
                            &ps1.hc.mixed,
                            sp,
                            s,
                            self.draft_wide(state),
                            None,
                        )?;
                        let out = sp.draft_tokens.view(i, &[1])?;
                        draft_draw(
                            ctx,
                            &pass,
                            &logits,
                            core,
                            sp,
                            &head_params,
                            draft_step(draw0 + i),
                            i,
                            true,
                        )?;
                        pass.level_barrier(&[&sp.draft_tokens, &sp.draft_probs])?;

                        let recorded = pass.end_indirect_gate();
                        ensure!(
                            recorded.len() <= GATE_SLOTS,
                            "draft chain step {i} used {} dispatches (max {GATE_SLOTS})",
                            recorded.len()
                        );
                        let mut padded = [[0u32, 1u32, 1u32]; GATE_SLOTS];
                        padded[..recorded.len()].copy_from_slice(&recorded);
                        spec_slice.write_bytes(bytemuck::cast_slice(&padded))?;
                        prev_out = out;
                    }
                }
            } else {
                for (i, (pos, block, count)) in chain_words.iter().enumerate() {
                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        (gated && i >= 2).then_some(i),
                    )?;
                    let out = sp.draft_tokens.view(i, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0 + i),
                        i,
                        gated,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    if i + 1 < chain {
                        let at =
                            AttnPos::gpu(pos, pos0 + 1 + i, pos0 + m + i, block, count);
                        self.mtp_block(
                            ctx,
                            &pass,
                            mtp,
                            mst,
                            &last,
                            &out,
                            at,
                            s,
                            &ps1,
                            rope,
                            &[],
                            false,
                        )?;
                        last = hyper.view(0, &[1, wide])?;
                    }
                }
            }
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_draft<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        core: &UnifiedScratch,
        hidden: &Tensor,
        rows: usize,
        chain_row: usize,
        pos0: usize,
        keep: Option<&Tensor>,
        rollback: Option<(usize, usize)>,
        drafts: usize,
        params: &SamplingParams,
        draw0: usize,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.cfg;
        let wide = cfg.hc_width();
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head"))?;
        let mst =
            state.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head state"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let head_params = draft_params(params);
        ensure!(rows <= self.max_verify_drafts() + 1, "too many catch-up rows");
        ensure!(
            drafts == 0 || chain_row < rows,
            "drafts need a catch-up row to follow"
        );

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph draft");
        #[cfg(target_os = "linux")]
        pass.set_short();
        if let Some((accepted, m)) = rollback {
            self.encode_trunk_rollback_host(ctx, &pass, state, sp, accepted, m)?;
            pass.level_barrier(&[])?;
        }
        if let Some(keep) = keep {
            copy_words(ctx, &pass, keep, &mst.hidden)?;
        }
        if rows > 0 {
            let rope = Rope::Delta(state.rope_delta);
            let ps = capacity.rows(rows)?;
            let ids = sp.mtp_ids.view(0, &[rows])?;
            self.mtp_block(
                ctx,
                &pass,
                mtp,
                mst,
                hidden,
                &ids,
                AttnPos::host(pos0),
                s,
                &ps,
                rope,
                &[],
                self.embed_paged.is_some(),
            )?;
            if drafts > 0 {
                let hyper = ps.mtp_hyper.as_ref().expect("draft head scratch");
                let ps1 = capacity.rows(1)?;
                let mut last = hyper.view(chain_row * wide, &[1, wide])?;
                let gated = self.draft_gated_for(drafts, false);
                for i in 0..drafts {
                    self.hc_read_rows_with_inject(
                        ctx, &pass, &mtp.mixer, &last, &ps1.hc, 1, &s.dequant, None,
                        false,
                    )?;
                    let logits = self.draft_head_logits(
                        ctx,
                        &pass,
                        mtp,
                        &ps1.hc.mixed,
                        sp,
                        s,
                        self.draft_wide(state),
                        (gated && i >= 2).then_some(i),
                    )?;
                    let out = sp.draft_tokens.view(i, &[1])?;
                    draft_draw(
                        ctx,
                        &pass,
                        &logits,
                        core,
                        sp,
                        &head_params,
                        draft_step(draw0 + i),
                        i,
                        gated,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    if i + 1 < drafts {
                        self.mtp_block(
                            ctx,
                            &pass,
                            mtp,
                            mst,
                            &last,
                            &out,
                            AttnPos::host(pos0 + chain_row + 1 + i),
                            s,
                            &ps1,
                            rope,
                            &[],
                            false,
                        )?;
                        last = hyper.view(0, &[1, wide])?;
                    }
                }
            }
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_initial_dflash2(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        let drafts = drafts.min(self.max_drafts());
        let hybrid = self.mtp.is_some() && state.mtp.is_some();
        if drafts == 0 && !hybrid {
            return Ok(Vec::new());
        }
        self.ensure_room(ctx, state, s, 1 + drafts)?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        if hybrid {
            sp.mtp_ids.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
            self.stage_draft_rows(s, &[first])?;
        }

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph dflash2_initial");
        #[cfg(target_os = "linux")]
        pass.set_short();
        if drafts > 0 {
            let df =
                self.dflash2.as_ref().ok_or_else(|| anyhow::anyhow!("no DFlash2"))?;
            let dst = state
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
            let dsc = s
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
            let h = self.cfg.hidden_size;
            let block_len = df.config.attn_block_len(drafts);
            let mut block_ids_host = vec![df.config.mask_token_id; block_len];
            block_ids_host[0] = first;
            dsc.block_ids
                .view(0, &[block_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids_host))?;
            if let Some(paged) = &self.embed_paged {
                paged.fill(&block_ids_host, &dsc.x.view(0, &[block_len, h])?)?;
            } else {
                self.embed_draft_rows(
                    ctx,
                    &pass,
                    &dsc.block_ids.view(0, &[block_len])?,
                    &dsc.x.view(0, &[block_len, h])?,
                )?;
                pass.level_barrier(&[&dsc.x])?;
            }
            let rng_step = dst.next_rng_step(drafts);
            df.encode_draft_block(
                ctx,
                &pass,
                dst,
                dsc,
                self.draft_lm_head(),
                self.draft_wide(state),
                &dsc.block_ids,
                Pos::host(state.pos),
                0,
                drafts,
                params,
                rng_step,
                &sp.draft_tokens,
                &sp.draft_probs,
                &sp.dists,
                &s.dequant,
            )?;
            if hybrid {
                pass.level_barrier(&[&s.dequant])?;
            }
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp) {
            let capacity = s
                .prefill
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
            let wide = self.cfg.hc_width();
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &mst.hidden.view(0, &[1, wide])?,
                &sp.mtp_ids.view(0, &[1])?,
                state.pos - 1,
                s,
                &capacity.rows(1)?,
                Rope::Delta(state.rope_delta),
                &[],
                self.embed_paged.is_some(),
            )?;
        }
        s.sync.signal_done(&pass)?;
        let done = pass.end()?.commit()?.wait_retain_polled()?;
        if self.profile {
            let t = done.timing()?;
            eprintln!(
                "profile dflash2 initial drafts={drafts}: gpu {:.2} ms",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
        }
        self.collect_dflash2_proposals(sp, drafts)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_selected<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        pos0: usize,
        pending: u32,
        m: usize,
        chain: usize,
        params: &SamplingParams,
        x_pre_staged: bool,
        #[cfg(target_os = "linux")] tree_params: Option<crate::spec::tree::TreeParams>,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let ratio = cfg.indexer.compress_ratio;
        let df = self.dflash2.as_ref().ok_or_else(|| anyhow::anyhow!("no DFlash2"))?;
        let dst = state
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
        let dsc =
            s.dflash2.as_ref().ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let verify_limit = self.max_verify_drafts();
        let chain_limit = self.max_drafts();
        ensure!(
            (1..=verify_limit + 1).contains(&m) && chain <= chain_limit,
            "dflash2 pass for {m} rows and {chain} proposals"
        );
        ensure!(
            pos0 + m + chain <= state.capacity(),
            "no room for the DFlash2 draft block"
        );
        let ctrl = &sp.ctrl;
        let accepted = ctrl_word(ctrl, SLOT_ACCEPTED)?;
        let keep_rows = ctrl_word(ctrl, SLOT_KEEP)?;
        let slot0_pos =
            if chain > 0 { Some(ctrl_word(ctrl, slot_pos(0))?) } else { None };

        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph dflash2_draft");
        #[cfg(target_os = "linux")]
        pass.set_short();
        let draws = sp.verify_tokens.view(0, &[m])?;
        spec_accept(
            ctx,
            &pass,
            &draws,
            &capacity.ids.view(0, &[m])?,
            ctrl,
            pos0,
            ratio,
            chain,
        )?;
        pass.level_barrier(&[ctrl])?;

        self.encode_trunk_rollback_selected(
            ctx, &pass, state, sp, m, &accepted, &keep_rows,
        )?;
        let aux_buf =
            if m <= dsc.max_verify_rows { &dsc.aux_verify } else { &dsc.aux_prefill };
        df.materialize_ctx(
            ctx,
            &pass,
            dst,
            dsc,
            aux_buf,
            m,
            Arg::Gpu(&keep_rows),
            pos0,
            0,
            &s.dequant,
        )?;

        if let Some(pos_word) = slot0_pos {
            #[cfg(target_os = "linux")]
            let effective_depth = tree_params.map_or(chain, |tp| tp.max_depth);
            #[cfg(not(target_os = "linux"))]
            let effective_depth = chain;
            let block_len = df.config.attn_block_len(effective_depth);
            if !x_pre_staged {
                fill_block_ids_u32(
                    ctx,
                    &pass,
                    Some(&draws),
                    &dsc.block_ids,
                    Arg::Gpu(&accepted),
                    df.config.mask_token_id,
                    block_len,
                )?;
                pass.level_barrier(&[&dsc.block_ids])?;
                self.embed_draft_rows(
                    ctx,
                    &pass,
                    &dsc.block_ids.view(0, &[block_len])?,
                    &dsc.x.view(0, &[block_len, h])?,
                )?;
                pass.level_barrier(&[&dsc.x])?;
            }
            let base_pos = Pos::gpu(&pos_word, pos0 + 1, pos0 + m);
            #[cfg(target_os = "linux")]
            if let Some(tp) = tree_params {
                let tds = s.tree_draft_scratch.as_ref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "tree draft scratch missing for encode_dflash2_selected"
                    )
                })?;
                df.encode_draft_tree_block(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    self.draft_lm_head(),
                    self.draft_wide(state),
                    &dsc.block_ids,
                    base_pos,
                    0,
                    tp.max_depth,
                    tp.budget,
                    tp.min_logp,
                    &tds.tree_tokens,
                    &tds.tree_parents,
                    &tds.tree_depths,
                    &tds.tree_masks,
                    &tds.tree_meta,
                    Some(&tds.tree_logps),
                    &s.dequant,
                )?;
            } else {
                let rng_step = dst.next_rng_step(chain);
                df.encode_draft_block(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    self.draft_lm_head(),
                    self.draft_wide(state),
                    &dsc.block_ids,
                    base_pos,
                    0,
                    chain,
                    params,
                    rng_step,
                    &sp.draft_tokens,
                    &sp.draft_probs,
                    &sp.dists,
                    &s.dequant,
                )?;
            }
            #[cfg(not(target_os = "linux"))]
            {
                let rng_step = dst.next_rng_step(chain);
                df.encode_draft_block(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    self.draft_lm_head(),
                    self.draft_wide(state),
                    &dsc.block_ids,
                    base_pos,
                    0,
                    chain,
                    params,
                    rng_step,
                    &sp.draft_tokens,
                    &sp.draft_probs,
                    &sp.dists,
                    &s.dequant,
                )?;
            }
        }
        if let (Some(mtp), Some(mst)) = (&self.mtp, &state.mtp)
            && state.hybrid.as_ref().is_none_or(|h| h.mtp_valid())
        {
            let wide = cfg.hc_width();
            let rope = Rope::Delta(state.rope_delta);
            let x_staged = self.embed_paged.is_some();
            pass.level_barrier(&[&s.dequant])?;
            if x_staged && !in_narrow_head(pending) {
                ensure!(pos0 > 0, "a verify pass at position 0");
                self.mtp_block_caches(
                    ctx,
                    &pass,
                    mtp,
                    mst,
                    &mst.hidden.view(0, &[1, wide])?,
                    &capacity.ids.view(0, &[1])?,
                    pos0 - 1,
                    s,
                    &capacity.rows(1)?,
                    rope,
                    &[],
                    true,
                )?;
                pass.level_barrier(&[])?;
            }
            let hidden = capacity.hyper.view(0, &[m, wide])?;
            copy_row(ctx, &pass, &hidden, Arg::Gpu(&accepted), &mst.hidden)?;
            let ps = capacity.rows(m)?;
            if x_staged {
                self.embed_draws_staged(
                    ctx,
                    &pass,
                    &draws,
                    &capacity.ids.view(0, &[m])?,
                    &ps,
                )?;
            }
            self.mtp_block_caches(
                ctx,
                &pass,
                mtp,
                mst,
                &hidden,
                &draws,
                pos0,
                s,
                &ps,
                rope,
                &[],
                x_staged,
            )?;
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    fn encode_trunk_rollback_only<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Qwen4ExpGraphState,
        s: &Qwen4ExpGraphScratch,
        accepted: usize,
        m: usize,
    ) -> Result<EncodedPass<'a>> {
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let pass = ctx.begin_concurrent()?;
        pass.set_label("qwen4exp graph dflash2_rollback");
        #[cfg(target_os = "linux")]
        pass.set_short();
        self.encode_trunk_rollback_host(ctx, &pass, state, sp, accepted, m)?;
        if let Some(mst) = &state.mtp {
            let capacity = s
                .prefill
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
            let wide = self.cfg.hc_width();
            let keep = capacity.hyper.view(accepted * wide, &[wide])?;
            copy_words(ctx, &pass, &keep, &mst.hidden)?;
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        let core = &s.core;
        let s = &mut s.scratch;
        ensure!(
            state.spec.is_none(),
            "draft_initial during a pending speculative step"
        );
        ensure!(state.pos > 0, "draft_initial before any token was fed");
        state.draft_vocab.note(state.pos, &[first]);
        let use_dflash2 = state.use_dflash2();
        state.last_draft_dflash2 = use_dflash2;
        if use_dflash2 {
            return self.draft_initial_dflash2(ctx, state, s, first, drafts, params);
        }
        let wide = self.cfg.hc_width();
        let drafts = drafts.min(self.max_drafts());
        self.ensure_room(ctx, state, s, 1 + drafts)?;
        let hidden = state
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no draft head state"))?
            .hidden
            .view(0, &[1, wide])?;
        let mtp_draw0 = match &state.hybrid {
            Some(h) => h.next_mtp_rng_step(drafts),
            None => step0,
        };
        let encoded = self.encode_draft(
            ctx,
            state,
            s,
            core,
            &hidden,
            1,
            0,
            state.pos - 1,
            None,
            None,
            drafts,
            params,
            mtp_draw0,
        )?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        sp.mtp_ids.view(0, &[1])?.write_bytes(bytemuck::cast_slice(&[first]))?;
        self.stage_draft_rows(s, &[first])?;
        let done = encoded.commit()?.wait_retain_polled()?;
        if self.profile {
            let t = done.timing()?;
            eprintln!(
                "profile draft initial drafts={drafts}: gpu {:.2} ms",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
        }
        if drafts == 0 {
            return Ok(Vec::new());
        }
        let tokens = sp.draft_tokens.to_u32()?[..drafts].to_vec();
        if !self.draft_gated_for(drafts, false) {
            return Ok(tokens);
        }
        Ok(gate_proposals(tokens, &sp.draft_probs.to_f32()?[..drafts]))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let core = &s.core;
        let s = &mut s.scratch;
        ensure!(state.spec.is_none(), "verify while a speculative step is pending");
        let verify_limit = if crate::kernels::sample::samples(params) {
            self.verify_max_drafts()
        } else {
            self.max_verify_drafts()
        };
        ensure!(
            drafts.len() <= verify_limit,
            "{} drafts exceed {verify_limit}",
            drafts.len()
        );
        ensure!(s.spec.is_some() && self.has_drafter(), "verify without a draft head");
        // Clamp wide copy bursts when nearing `state.max_capacity` so the
        // caller's `verified_prefix` / clamped streak handling keeps running
        // smoothly instead of hitting a capacity error.
        let drafts = if drafts.len() > self.verify_max_drafts() {
            let max_room = state
                .max_capacity
                .saturating_sub(state.pos)
                .saturating_sub(1 + self.verify_max_drafts());
            if drafts.len() > max_room { &drafts[..max_room] } else { drafts }
        } else {
            drafts
        };
        let mut tokens = Vec::with_capacity(drafts.len() + 1);
        tokens.push(pending);
        tokens.extend_from_slice(drafts);
        let m = tokens.len();
        let chain = next_drafts.min(self.max_drafts());
        self.ensure_room(ctx, state, s, m)?;
        let pos_before = state.pos;
        #[cfg(target_os = "linux")]
        let has_tree_deferred = self.has_tree_deferred_at(state);
        #[cfg(target_os = "linux")]
        let ahead =
            Self::take_verify_ahead(ctx, state, m, params, step0, has_tree_deferred)?;
        #[cfg(not(target_os = "linux"))]
        let ahead: Option<EncodedPass<'a>> = None;
        #[cfg(target_os = "linux")]
        let tree_commit = if ahead.is_none() && has_tree_deferred {
            self.prepare_tree_deferred_for_linear(state, s)?
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        let tree_draft_params = if state.use_dflash2() {
            self.tree_draft_params_for(ctx, state, params, pos_before + m, chain)
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        if tree_draft_params.is_some() {
            self.ensure_tree_draft_scratch(ctx, s)?;
        }
        let s = &*s;
        let capacity = s.prefill.as_ref().expect("prefill scratch just ensured");
        let ps = capacity.chunk(&tokens)?.for_verify(s)?;
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple) {
            self.stage_ngram(w, p, &tokens, pst.hist)?;
        }
        let hist_before = state.ple.as_ref().map(|p| p.hist);
        let encoded = match ahead {
            Some(encoded) => encoded,
            None => {
                #[cfg(target_os = "linux")]
                {
                    self.encode_batch_with_tree_commit(
                        ctx,
                        state,
                        s,
                        core,
                        &ps,
                        BatchMode::Verify { params, step0 },
                        tree_commit,
                    )?
                }
                #[cfg(not(target_os = "linux"))]
                {
                    self.encode_batch(
                        ctx,
                        state,
                        s,
                        core,
                        &ps,
                        BatchMode::Verify { params, step0 },
                    )?
                }
            }
        };
        #[cfg(target_os = "linux")]
        {
            state.deferred_gdn = None;
            if let Some(sess) = state.tree.as_mut() {
                sess.clear_deferred();
            }
        }
        let committed = encoded.commit()?;
        state.pos += m;
        if let Some(pst) = &mut state.ple {
            pst.hist = NgramHasher::advance(pst.hist, &tokens);
        }
        #[cfg(target_os = "linux")]
        {
            // When `has_tree_deferred` ran inside Pass 1 it flipped conv_slot once
            // (S -> 1-S), and Pass 1's trunk layers flipped it back (1-S -> S).
            if !has_tree_deferred {
                state.conv_slot = 1 - state.conv_slot;
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            state.conv_slot = 1 - state.conv_slot;
        }

        let verified_dflash2 = state.last_draft_dflash2;
        let drafted_dflash2 = state.use_dflash2();
        let (done, sampled, draft) = if drafted_dflash2
            && let (Some(df), Some(paged)) = (&self.dflash2, &self.embed_paged)
            && state.draft_vocab.wide(pos_before)
        {
            let done = committed.wait_retain_polled()?;
            let sampled =
                s.spec.as_ref().expect("spec scratch").verify_tokens.to_u32()?[..m]
                    .to_vec();
            if chain > 0 {
                let gpu_accepted = sampled
                    .iter()
                    .zip(&tokens[1..])
                    .take_while(|(draw, draft)| draw == draft)
                    .count();
                let dsc = s
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
                #[cfg(target_os = "linux")]
                let effective_depth =
                    tree_draft_params.map_or(chain, |tp| tp.max_depth);
                #[cfg(not(target_os = "linux"))]
                let effective_depth = chain;
                let block_len = df.config.attn_block_len(effective_depth);
                let mut block_ids_host = vec![df.config.mask_token_id; block_len];
                block_ids_host[0] = sampled[gpu_accepted];
                dsc.block_ids
                    .view(0, &[block_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids_host))?;
                paged.fill(
                    &block_ids_host,
                    &dsc.x.view(0, &[block_len, self.cfg.hidden_size])?,
                )?;
            }
            let draft = self
                .encode_dflash2_selected(
                    ctx,
                    state,
                    s,
                    pos_before,
                    pending,
                    m,
                    chain,
                    params,
                    true,
                    #[cfg(target_os = "linux")]
                    tree_draft_params,
                )?
                .commit()?;
            (done, sampled, draft)
        } else {
            let draft_pass = if drafted_dflash2 {
                self.encode_dflash2_selected(
                    ctx,
                    state,
                    s,
                    pos_before,
                    pending,
                    m,
                    chain,
                    params,
                    false,
                    #[cfg(target_os = "linux")]
                    tree_draft_params,
                )?
            } else {
                let mtp_draw0 = match &state.hybrid {
                    Some(h) => h.next_mtp_rng_step(chain),
                    None => step0 + m,
                };
                self.encode_draft_selected(
                    ctx, state, s, core, pos_before, pending, m, chain, params,
                    mtp_draw0,
                )?
            };
            queue_draft(
                committed,
                draft_pass,
                &s.spec.as_ref().expect("spec scratch").verify_tokens,
                m,
                || {},
            )?
        };
        let verify_gpu_end = if self.profile {
            let t = done.timing()?;
            let gap = DRAFT_GPU_END
                .lock()
                .ok()
                .and_then(|g| *g)
                .map_or(f64::NAN, |end| (t.gpu_start_secs - end) * 1e3);
            eprintln!(
                "profile verify m={m}: gpu {:.2} ms, started {gap:.3} ms after draft ended",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            Some(t.gpu_end_secs)
        } else {
            None
        };
        state.spec = Some(SpecPending {
            pos_before,
            hist_before,
            tokens,
            sampled: sampled.clone(),
            uses_penalties: params.uses_penalties(),
            chain,
            verified_dflash2,
            drafted_dflash2,
            #[cfg(target_os = "linux")]
            drafted_tree_selector: tree_draft_params.is_some(),
            verify_gpu_end,
        });
        Ok((sampled, draft))
    }

    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        let core = &s.core;
        let s = &mut s.scratch;
        let pending = state.spec.take().ok_or_else(|| {
            anyhow::anyhow!("finish_speculation without a verify pass")
        })?;
        let m = pending.tokens.len();
        let rb = RollbackState::from_step(
            pending.pos_before,
            m,
            0,
            &pending.sampled,
            accepted,
        )?;
        let gpu_accepted = pending
            .sampled
            .iter()
            .zip(&pending.tokens[1..])
            .take_while(|(draw, draft)| draw == draft)
            .count();
        ensure!(
            accepted <= gpu_accepted,
            "accepted {accepted} rows but only {gpu_accepted} drafts were confirmed"
        );
        let chain = pending.chain;
        state.draft_vocab.note(pending.pos_before + 1, &pending.sampled[..=accepted]);
        state.pos = rb.new_pos;
        state.last_verified_dflash2 = pending.verified_dflash2;
        state.last_draft_dflash2 = pending.drafted_dflash2;
        if let (Some(pst), Some(before)) = (&mut state.ple, pending.hist_before) {
            pst.hist = NgramHasher::advance(before, &pending.tokens[..=accepted]);
        }
        if pending.uses_penalties {
            core.sampler.uncount_rejected(&pending.sampled, rb.kept);
        }

        if !propose {
            self.collect_drafts(state, s, draft, 0, &pending)?;
            let needs_deferred = m > 1 && self.has_deferred_gdn(s);
            if accepted < gpu_accepted || needs_deferred {
                let s = &*s;
                if pending.drafted_dflash2
                    || self.mtp.is_none()
                    || (accepted == gpu_accepted && needs_deferred)
                {
                    self.encode_trunk_rollback_only(ctx, state, s, accepted, m)?
                        .commit()?
                        .wait()?;
                } else {
                    let capacity = s
                        .prefill
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
                    let wide = self.cfg.hc_width();
                    let hidden = capacity.hyper.view(0, &[1, wide])?;
                    let keep = capacity.hyper.view(accepted * wide, &[wide])?;
                    self.encode_draft(
                        ctx,
                        state,
                        s,
                        core,
                        &hidden,
                        0,
                        0,
                        pending.pos_before,
                        Some(&keep),
                        Some((accepted, m)),
                        0,
                        &SamplingParams::greedy(),
                        0,
                    )?
                    .commit()?
                    .wait()?;
                }
            }
            #[cfg(target_os = "linux")]
            {
                state.deferred_gdn = None;
            }
            return Ok(Vec::new());
        }
        ensure!(
            accepted == gpu_accepted,
            "the step continues past a row the GPU did not confirm"
        );
        #[cfg(target_os = "linux")]
        {
            state.deferred_gdn = (m > 1 && self.has_deferred_gdn(s))
                .then_some(DeferredGdnPending { m, keep: accepted + 1 });
        }
        if chain == 0 {
            self.collect_drafts(state, s, draft, 0, &pending)?;
            return Ok(Vec::new());
        }
        #[cfg(target_os = "linux")]
        self.encode_verify_ahead(
            ctx,
            state,
            s,
            core,
            chain,
            accepted + 1,
            m,
            pending.drafted_dflash2,
            &draft,
        )?;
        self.collect_drafts(state, s, draft, chain, &pending)
    }

    /// Flushes any pending scratch-backed deferred GDN commit into `state`'s
    /// live recurrent buffers and drops any pre-encoded verify-ahead pass that
    /// baked in that commit. Called before yielding a session on a shared
    /// scratch (e.g. `SpeculationTurn` time-slicing).
    pub(crate) fn flush_deferred_gdn(
        &self,
        ctx: &MetalContext,
        state: &mut Qwen4ExpGraphState,
        s: &mut Qwen4ExpGraphBatchScratch,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let Some(def) = state.deferred_gdn else {
                return Ok(());
            };
            let sp = s
                .scratch
                .spec
                .as_ref()
                .filter(|sp| !sp.deferred_kv.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "deferred GDN state pending without deferred scratch"
                    )
                })?;
            state.ahead.verify.clear();
            let pass = ctx.begin()?;
            self.encode_deferred_gdn_commit(ctx, &pass, state, sp, def.m, def.keep)?;
            pass.commit()?.wait()?;
            state.deferred_gdn = None;
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (ctx, state, s);
        }
        Ok(())
    }
}
