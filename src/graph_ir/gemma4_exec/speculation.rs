//! Gemma 4 assistant weights, proposal scratch and verification. Each
//! proposal distribution must survive until target verification finishes.

use super::*;
use crate::kernels::sample::{
    DraftDist, DraftDists, VerifyBarriers, VerifySampling, draft_params, draft_step,
    sample_draft_f32, sample_draft_prob_f32,
};

struct DraftLayerW {
    attn_norm: Tensor,
    q: QWeight,
    q_norm: Tensor,
    o: QWeight,
    post_attn_norm: Tensor,
    ffn_norm: Tensor,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
    post_ffw_norm: Tensor,
    out_scale: Tensor,
    swa: bool,
    head_dim: usize,
    kv_il: usize,
}

struct DraftScratch {
    xh: Tensor,
    x: Tensor,
    hn: Tensor,
    q: Tensor,
    qo: Tensor,
    heads: Tensor,
    attn: Tensor,
    r: Tensor,
    n: Tensor,
    g: Tensor,
    u: Tensor,
    mid: Tensor,
    f: Tensor,
    h_next: Tensor,
    logits: Tensor,
    io: Tensor,
    probs: Tensor,
    draft_dists: DraftDists,
    argmax_sums: Tensor,
}

/// Standalone `gemma4-assistant` draft executor reusing
/// [`draft::DraftConfig`] and [`crate::gemma4::schema::draft`] without
/// depending on `Gemma4Model`.
pub(super) struct Gemma4GraphDraft {
    _gguf: Gguf,
    mapped: Mapped,
    hidden: usize,
    ff: usize,
    heads: usize,
    eps: f32,
    rope_base: f32,
    rope_base_swa: f32,
    layers: Vec<DraftLayerW>,
    pre_proj: QWeight,
    post_proj: QWeight,
    embed: QWeight,
    output_norm: Tensor,
    rope_freqs: Tensor,
    max_drafts: usize,
    sc: DraftScratch,
}

impl Gemma4GraphDraft {
    pub(super) fn load_with_capacity(
        ctx: &MetalContext,
        path: &Path,
        target: &Config,
        kv_source: &[usize],
        max_drafts: usize,
        verify_max_drafts: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=draft::MTP_MAX_DRAFTS).contains(&max_drafts),
            "draft scratch for {max_drafts} chained drafts (max {})",
            draft::MTP_MAX_DRAFTS
        );
        ensure!(
            verify_max_drafts >= max_drafts
                && verify_max_drafts <= draft::WIDE_MAX_DRAFTS,
            "draft distributions for {verify_max_drafts} proposals (range {max_drafts}..={})",
            draft::WIDE_MAX_DRAFTS
        );
        let gguf = Gguf::open(path)?;
        let draft::DraftConfig {
            n_layer,
            hidden,
            ff,
            heads,
            swa,
            head_dim: dh,
            head_dim_swa: dh_swa,
            eps,
            rope_base,
            rope_base_swa,
        } = draft::DraftConfig::from_metadata(&gguf.metadata, target)?;
        crate::gemma4::schema::validate_gguf(
            &crate::gemma4::schema::draft(target, hidden, ff, heads, &swa),
            &gguf,
        )?;
        let mapped = Mapped::map(ctx, &gguf)?;
        let mut layers = Vec::with_capacity(n_layer);
        for (il, &swa) in swa.iter().enumerate() {
            let n = |s: &str| format!("blk.{il}.{s}");
            let d = if swa { dh_swa } else { dh };
            let tl = target
                .last_kv_layer(swa)
                .context("the target has no layer of the kind the draft model reads")?;
            let kv_il = kv_source[tl];
            layers.push(DraftLayerW {
                attn_norm: mapped.f32(&n("attn_norm.weight"))?,
                q: mapped.q(&n("attn_q.weight"))?,
                q_norm: mapped.f32(&n("attn_q_norm.weight"))?,
                o: mapped.q(&n("attn_output.weight"))?,
                post_attn_norm: mapped.f32(&n("post_attention_norm.weight"))?,
                ffn_norm: mapped.f32(&n("ffn_norm.weight"))?,
                gate: mapped.q(&n("ffn_gate.weight"))?,
                up: mapped.q(&n("ffn_up.weight"))?,
                down: mapped.q(&n("ffn_down.weight"))?,
                post_ffw_norm: mapped.f32(&n("post_ffw_norm.weight"))?,
                out_scale: mapped.f32(&n("layer_output_scale.weight"))?,
                swa,
                head_dim: d,
                kv_il,
            });
        }
        let pre_proj = mapped.q("nextn.pre_projection.weight")?;
        let post_proj = mapped.q("nextn.post_projection.weight")?;
        let embed = mapped.q("token_embd.weight")?;
        let output_norm = mapped.f32("output_norm.weight")?;
        let rope_freqs = mapped.f32("rope_freqs.weight")?;
        let z = |n: usize| Tensor::zeros(ctx, &[n], DType::F32);
        let qw = heads * dh.max(dh_swa);
        let sc = DraftScratch {
            xh: z(2 * target.hidden)?,
            x: z(hidden)?,
            hn: z(hidden)?,
            q: z(qw)?,
            qo: z(qw)?,
            heads: z(qw)?,
            attn: z(hidden)?,
            r: z(hidden)?,
            n: z(hidden)?,
            g: z(ff)?,
            u: z(ff)?,
            mid: z(ff)?,
            f: z(hidden)?,
            h_next: z(target.hidden)?,
            logits: z(target.vocab)?,
            io: Tensor::zeros(ctx, &[max_drafts + 1], DType::U32)?,
            probs: z(max_drafts)?,
            draft_dists: DraftDists::new(ctx, verify_max_drafts)?,
            argmax_sums: z(crate::kernels::elementwise::ARGMAX_GROUPS)?,
        };
        Ok(Self {
            _gguf: gguf,
            mapped,
            hidden,
            ff,
            heads,
            eps,
            rope_base,
            rope_base_swa,
            layers,
            pre_proj,
            post_proj,
            embed,
            output_norm,
            rope_freqs,
            max_drafts,
            sc,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.mapped.buffers.iter().map(|b| b.length()).sum()
    }

    fn draft_dist(&self, slot: usize) -> Result<DraftDist> {
        self.sc.draft_dists.slot(slot)
    }

    fn write_point_mass_dists(&self, drafts: &[u32]) -> Result<()> {
        self.sc.draft_dists.write_point_mass(drafts)
    }

    fn stage_token(&self, token: u32) -> Result<()> {
        write_u32s(&self.sc.io, &[token])
    }

    fn read_kept(&self, n: usize, min_prob: Option<f32>) -> Result<Vec<u32>> {
        ensure!(n <= self.max_drafts, "{n} drafts exceed {}", self.max_drafts);
        let mut tokens = [0u32; draft::MTP_MAX_DRAFTS];
        copy_gpu_to_host_at(
            &self.sc.io,
            4,
            bytemuck::cast_slice_mut(&mut tokens[..n]),
            0,
            n * 4,
        );
        let keep = if let Some(floor) = min_prob {
            let mut probs = [0.0f32; draft::MTP_MAX_DRAFTS];
            copy_gpu_to_host_at(
                &self.sc.probs,
                0,
                bytemuck::cast_slice_mut(&mut probs[..n]),
                0,
                n * 4,
            );
            probs[..n].iter().take_while(|&&p| p >= floor).count()
        } else {
            n
        };
        Ok(tokens[..keep].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_with_params(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        target: &Gemma4GraphExec,
        st: &Gemma4GraphState,
        core: &UnifiedScratch,
        tsc: &Gemma4GraphScratch,
        h: &Tensor,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<()> {
        ensure!((1..=self.max_drafts).contains(&n), "{n} drafts");
        ensure!(st.core.pos() > 0, "drafting before any token was fed");
        let th = target.cfg.hidden;
        let sc = &self.sc;
        let p = st.core.pos();
        let e_part = sc.xh.view(0, &[th])?;
        let h_part = sc.xh.view(th, &[th])?;
        g4::copy(ctx, pass, h, &h_part, th)?;
        let head_params = draft_params(params);
        for d in 0..n {
            let token = sc.io.view(d, &[1])?;
            g4::embed(
                ctx,
                pass,
                &target.embed,
                &token,
                &e_part,
                1,
                target.embed_scale,
            )?;
            pass.memory_barrier()?;
            k::gemv(ctx, pass, &self.pre_proj, &sc.xh, &sc.x, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                pass,
                &[(&self.pre_proj, &sc.x)],
                &sc.xh,
                1,
            )?;
            pass.memory_barrier()?;
            for (il, l) in self.layers.iter().enumerate() {
                self.encode_layer(ctx, pass, target, st, tsc, l, il, p)?;
            }
            k::gemv(ctx, pass, &self.embed, &sc.hn, &sc.logits, 1)?;
            crate::lora::apply_lora_qweight_sets(
                ctx,
                pass,
                &[(&self.embed, &sc.logits)],
                &sc.hn,
                1,
            )?;
            if d + 1 < n {
                k::gemv(ctx, pass, &self.post_proj, &sc.hn, &sc.h_next, 1)?;
                crate::lora::apply_lora_qweight_sets(
                    ctx,
                    pass,
                    &[(&self.post_proj, &sc.h_next)],
                    &sc.hn,
                    1,
                )?;
            }
            pass.memory_barrier()?;
            let out = sc.io.view(d + 1, &[1])?;
            let dist = sc.draft_dists.slot(d)?;
            if samples(params) {
                sample_draft_f32(
                    ctx,
                    pass,
                    &sc.logits,
                    &core.sampler,
                    &head_params,
                    draft_step(step0 + d),
                    &out,
                    &dist,
                )?;
            } else {
                let prob = sc.probs.view(d, &[1])?;
                sample_draft_prob_f32(
                    ctx,
                    pass,
                    &sc.logits,
                    &core.sampler,
                    &head_params,
                    draft_step(step0 + d),
                    &out,
                    &dist,
                    &prob,
                    &sc.argmax_sums,
                )?;
            }
            if d + 1 < n {
                g4::copy(ctx, pass, &sc.h_next, &h_part, th)?;
                pass.memory_barrier()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        target: &Gemma4GraphExec,
        st: &Gemma4GraphState,
        tsc: &Gemma4GraphScratch,
        l: &DraftLayerW,
        il: usize,
        p: usize,
    ) -> Result<()> {
        let sc = &self.sc;
        let (hd, eps) = (self.hidden, self.eps);
        g4::rmsnorm(ctx, pass, &sc.x, &l.attn_norm, &sc.hn, 1, hd, eps)?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.q, &sc.hn, &sc.q, 1)?;
        crate::lora::apply_lora_qweight_sets(ctx, pass, &[(&l.q, &sc.q)], &sc.hn, 1)?;
        pass.memory_barrier()?;
        let kv_il = l.kv_il;
        let k_norm = target.layers[kv_il]
            .k_norm
            .as_ref()
            .with_context(|| format!("kv source layer {kv_il} missing k_norm"))?;
        let (k_cache, v_cache) = st.core.row_major_kv(kv_il)?;
        let tc = &target.cfg;
        let swa = tc.swa[kv_il];
        let slots = if swa { target.swa_ring_slots } else { st.core.capacity() };
        let qshape = AttnShape {
            head_dim: l.head_dim,
            heads: self.heads,
            kv_heads: 0,
            ring: slots,
            window: 0,
            k_cache,
            v_cache,
            k_rot: tc.k_rot[kv_il],
            k_norm,
        };
        g4::qkv_queries(
            ctx,
            pass,
            &qshape,
            &sc.q,
            &l.q_norm,
            (!l.swa).then_some(&self.rope_freqs),
            &sc.qo,
            p,
            if l.swa { self.rope_base_swa } else { self.rope_base },
            eps,
        )?;
        pass.memory_barrier()?;
        let a = AttnShape {
            head_dim: l.head_dim,
            heads: self.heads,
            kv_heads: tc.n_head_kv[kv_il],
            ring: slots,
            window: if swa { tc.window - 1 } else { 0 },
            k_cache,
            v_cache,
            k_rot: tc.k_rot[kv_il],
            k_norm,
        };
        g4::attention(
            ctx,
            pass,
            &a,
            &sc.qo,
            &tsc.partial,
            &sc.heads,
            p - 1,
            1,
            tsc.verify_rows,
        )?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.o, &sc.heads, &sc.attn, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&l.o, &sc.attn)],
            &sc.heads,
            1,
        )?;
        pass.memory_barrier()?;
        g4::post_attn(
            ctx,
            pass,
            &sc.attn,
            &l.post_attn_norm,
            &sc.x,
            &sc.r,
            [&l.ffn_norm, &l.ffn_norm, &l.ffn_norm],
            [&sc.n, &sc.n, &sc.n],
            1,
            hd,
            eps,
        )?;
        pass.memory_barrier()?;
        k::gemv_sets(ctx, pass, &[(&l.gate, &sc.g), (&l.up, &sc.u)], &sc.n, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&l.gate, &sc.g), (&l.up, &sc.u)],
            &sc.n,
            1,
        )?;
        pass.memory_barrier()?;
        g4::geglu(ctx, pass, &sc.g, &sc.u, &sc.mid, self.ff)?;
        pass.memory_barrier()?;
        k::gemv(ctx, pass, &l.down, &sc.mid, &sc.f, 1)?;
        crate::lora::apply_lora_qweight_sets(
            ctx,
            pass,
            &[(&l.down, &sc.f)],
            &sc.mid,
            1,
        )?;
        pass.memory_barrier()?;
        let next = self.layers.get(il + 1).map_or(&self.output_norm, |n| &n.attn_norm);
        g4::ffn_out1(
            ctx,
            pass,
            &sc.f,
            &l.post_ffw_norm,
            &sc.r,
            &l.out_scale,
            &sc.x,
            Some((next, &sc.hn)),
            1,
            hd,
            eps,
        )?;
        pass.memory_barrier()
    }
}

impl crate::graph_ir::engine::DraftPolicy for Gemma4GraphExec {
    /// Maximum verbatim `ContextCopy` drafts accepted in one `verify` pass.
    fn max_copy_drafts(&self) -> usize {
        if self.draft.is_some() { self.verify_max_rows.saturating_sub(1) } else { 0 }
    }

    /// Whether a greedy neural chain can be trimmed mid-step (matches `Gemma4Model`).
    fn can_trim_drafts(&self, _drafts: usize) -> bool {
        false
    }

    /// Whether [`Self::set_copy_draft_dists`] supports exact sampled `ContextCopy`.
    fn supports_sampled_copy(&self) -> bool {
        self.draft.is_some()
    }
}

impl Gemma4GraphExec {
    /// Maximum neural drafts per speculative step (`0` when no draft is loaded).
    pub(crate) fn max_drafts(&self) -> usize {
        if self.draft.is_some() { self.drafts } else { 0 }
    }

    /// Writes point-mass (`q(d) = 1.0`) distributions for external `ContextCopy`
    /// drafts prior to [`Self::verify`].
    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Gemma4GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        let draft = self.draft.as_ref().ok_or_else(|| {
            anyhow::anyhow!("set_copy_draft_dists without a draft model")
        })?;
        let limit = self.verify_max_rows.min(scratch.verify_rows()).saturating_sub(1);
        ensure!(
            drafts.len() <= limit,
            "{} copy drafts exceed verify window {limit}",
            drafts.len()
        );
        draft.write_point_mass_dists(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn propose(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        core: &UnifiedScratch,
        scratch: &Gemma4GraphScratch,
        token: u32,
        n: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        state.last_drafts.clear();
        let Some(draft) = &self.draft else { return Ok(Vec::new()) };
        check_tokens(&[token], self.cfg.vocab)?;
        let n = drafts_fit(state.core.pos(), state.core.max_seq(), n.min(self.drafts));
        if n == 0 {
            return Ok(Vec::new());
        }
        draft.stage_token(token)?;
        let pass = self.begin(ctx)?;
        pass.set_short();
        let h_last = state.core.aux_tensor(self.cfg.n_layer)?;
        draft.encode_with_params(
            ctx, &pass, self, state, core, scratch, h_last, n, params, step0,
        )?;
        pass.commit_wait()?;
        let min_prob = (!samples(params)).then_some(self.draft_min_prob);
        let out = draft.read_kept(n, min_prob)?;
        state.last_drafts.extend_from_slice(&out);
        Ok(out)
    }

    /// Generates the initial speculative proposals following `first`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        batch_scratch.scratch.copy_drafts.clear();
        self.propose(
            ctx,
            state,
            &batch_scratch.core,
            &batch_scratch.scratch,
            first,
            drafts,
            params,
            step0,
        )
    }

    /// Verifies `pending` followed by `drafts` in a single exact-GEMV target pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let copy_drafts = std::mem::take(&mut batch_scratch.scratch.copy_drafts);
        let rows = 1 + drafts.len();
        let max_rows = self.verify_max_rows.min(batch_scratch.scratch.verify_rows());
        ensure!(rows <= max_rows, "verify of {rows} rows exceeds {max_rows}");
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        let pos0 = state.core.pos();
        self.ensure_state_capacity(ctx, state, pos0 + rows)?;
        check_tokens(&[pending], self.cfg.vocab)?;
        check_tokens(drafts, self.cfg.vocab)?;
        let mut tok_buf = [0u32; WIDE_VERIFY_ROWS];
        tok_buf[0] = pending;
        tok_buf[1..rows].copy_from_slice(drafts);
        let core = &batch_scratch.core;
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(core, &tok_buf[..rows])?;
        let copy_matches = !drafts.is_empty() && drafts == copy_drafts.as_slice();
        let neural_matches = !drafts.is_empty()
            && drafts.len() <= state.last_drafts.len()
            && drafts == &state.last_drafts[..drafts.len()];
        let use_spec =
            samples(params) && self.draft.is_some() && (copy_matches || neural_matches);
        self.run_rows(ctx, state, core, sc, rows, Logits::All, None, |pass| {
            VerifySampling {
                logits: &core.batch_logits,
                tokens: &core.batch_tokens,
                draws: &core.batch_draws,
                sampler: &core.sampler,
                params,
                step0,
                rows,
                use_spec,
                barriers: VerifyBarriers::AfterEachRow,
            }
            .encode(ctx, pass, |r| {
                self.draft.as_ref().expect("draft checked above").draft_dist(r)
            })
        })?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &core.batch_draws, rows)?;
        state.spec = Some((pos0, rows, draws.clone(), next_drafts, *params, step0));
        state.core.advance(rows);
        Ok((draws, done))
    }

    /// Commits the accepted prefix of a pending verification and optionally
    /// proposes the next draft chain.
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Gemma4GraphState,
        batch_scratch: &mut Gemma4GraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let (pos0, rows, draws, next_drafts, params, step0) = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        // Roll back before `keep_verified` so `set_verified_end(pos0 + rows)`
        // is not overwritten by `rollback`'s `verified_end = pos0 + kept`.
        state.core.rollback(pos0 + kept)?;
        state.keep_verified(&mut batch_scratch.scratch, pos0, 0, rows, kept)?;
        if params.uses_penalties() {
            batch_scratch.core.sampler.uncount_rejected(&draws, kept);
        }
        if !propose {
            return Ok(Vec::new());
        }
        self.propose(
            ctx,
            state,
            &batch_scratch.core,
            &batch_scratch.scratch,
            draws[accepted],
            next_drafts,
            &params,
            step0 + kept,
        )
    }
}
