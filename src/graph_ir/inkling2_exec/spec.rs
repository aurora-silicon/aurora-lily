//! DSpark and DFlash2 speculative drafting, verification, and rollback for
//! [`Inkling2GraphExec`].

use super::*;

/// `LILY_DFLASH2_SELF_GATE`: `1` lets DFlash2's confidence gate alone set the
/// verify depth on every load, `0` hands it to `AdaptiveDepth` on every load.
const SELF_GATE_ENV: &str = "LILY_DFLASH2_SELF_GATE";

/// `LILY_VERIFY_COST=first,marginal`: verify cost curve override for DFlash2's
/// confidence gate.
const VERIFY_COST_ENV: &str = "LILY_VERIFY_COST";

fn self_gate_setting(value: Option<&str>) -> Option<bool> {
    let v = value?.trim();
    let is = |words: &[&str]| words.iter().any(|w| v.eq_ignore_ascii_case(w));
    if is(&["1", "on", "true", "yes"]) {
        Some(true)
    } else if is(&["0", "off", "false", "no"]) {
        Some(false)
    } else {
        None
    }
}

fn self_gate_env() -> Option<bool> {
    static SETTING: OnceLock<Option<bool>> = OnceLock::new();
    *SETTING.get_or_init(|| {
        let value = std::env::var(SELF_GATE_ENV).ok()?;
        let setting = self_gate_setting(Some(&value));
        if setting.is_none() {
            eprintln!(
                "inkling2: ignoring {SELF_GATE_ENV}={value:?}: \
                 expected 0/1 (or on/off, true/false, yes/no)"
            );
        }
        setting
    })
}

fn dflash2_self_gates(
    use_dflash2: bool,
    draft_gate: bool,
    memory_bound: bool,
    overridden: Option<bool>,
) -> bool {
    use_dflash2 && draft_gate && overridden.unwrap_or(!memory_bound)
}

fn parse_verify_cost(value: &str) -> Option<crate::dflash2::VerifyCost> {
    let (first, marginal) = value.split_once(',')?;
    let first: f32 = first.trim().parse().ok()?;
    let marginal: f32 = marginal.trim().parse().ok()?;
    let ok = |v: f32| v.is_finite() && v > 0.0;
    (ok(first) && ok(marginal))
        .then_some(crate::dflash2::VerifyCost { first, marginal })
}

fn verify_cost_env() -> Option<crate::dflash2::VerifyCost> {
    static COST: OnceLock<Option<crate::dflash2::VerifyCost>> = OnceLock::new();
    *COST.get_or_init(|| {
        let value = std::env::var(VERIFY_COST_ENV).ok()?;
        let cost = parse_verify_cost(&value);
        if cost.is_none() {
            eprintln!(
                "inkling2: ignoring {VERIFY_COST_ENV}={value:?}: expected two finite \
                 positive numbers, first,marginal"
            );
        }
        cost
    })
}

fn proposal_gate(
    draft_gate: bool,
    overridden: Option<crate::dflash2::VerifyCost>,
    tuned: Option<crate::dflash2::VerifyCost>,
) -> Option<crate::dflash2::VerifyCost> {
    draft_gate
        .then(|| overridden.or(tuned).unwrap_or(crate::dflash2::VerifyCost::INKLING))
}

impl crate::graph_ir::engine::DraftPolicy for Inkling2GraphExec {
    /// Calibration target for confidence-gated DFlash2 heads.
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }

    /// Whether a zero-draft verify keeps DSpark's context whole across plain steps.
    fn verifies_plain_steps(&self) -> bool {
        self.dspark.is_some() && self.dflash2.is_none()
    }

    fn max_copy_drafts(&self) -> usize {
        self.max_drafts()
    }

    fn supports_sampled_copy(&self) -> bool {
        false
    }
}

impl Inkling2GraphExec {
    // --- Speculation (matching Inkling2Model's `crate::engine::Speculation`) ---

    /// Maximum draft tokens per speculative step (`0` when no drafter is loaded).
    #[allow(dead_code)]
    pub(crate) fn max_drafts(&self) -> usize {
        if self.dspark.is_some() || self.dflash2.is_some() { self.drafts } else { 0 }
    }

    /// Resets per-generation draft RNG and hybrid drafter tracking state.
    #[allow(dead_code)]
    pub(crate) fn reset_draft_rng(&self, state: &mut Inkling2GraphState) {
        if let Some(d) = &state.dflash2 {
            d.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.use_dflash2();
        state.last_verified_dflash2 = state.last_draft_dflash2;
        state.last_dflash2_drafts.clear();
    }

    /// Whether DFlash2 confidence gating replaces `AdaptiveDepth`.
    /// Under memory pressure `AdaptiveDepth` sets the depth from live step
    /// times instead (`dflash2_self_gates`).
    #[allow(dead_code)]
    pub(crate) fn self_gating_drafts(
        &self,
        state: &Inkling2GraphState,
        _drafts: usize,
    ) -> bool {
        dflash2_self_gates(
            state.use_dflash2(),
            crate::dflash2::draft_gate_env(),
            self.expert_cache.is_some() || self.memory_limit.is_some(),
            self_gate_env(),
        )
    }

    /// Records a completed speculative step for hybrid DFlash2/DSpark switching.
    #[allow(dead_code)]
    pub(crate) fn observe_spec_step(
        &self,
        state: &mut Inkling2GraphState,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let Some(h) = &mut state.hybrid else {
            return;
        };
        let verified_kind = if state.last_verified_dflash2 {
            crate::dflash2::DrafterKind::DFlash2
        } else {
            crate::dflash2::DrafterKind::Mtp
        };
        h.observe(
            state.pos,
            verified_kind,
            max_drafts,
            proposed,
            accepted,
            step_ms,
            from_copy,
        );
    }

    /// Proposes the initial `drafts` tokens following `first`.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2GraphState,
        scratch: &mut Inkling2GraphScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        _step0: usize,
    ) -> Result<Vec<u32>> {
        if drafts == 0 {
            state.last_dflash2_drafts.clear();
            return Ok(Vec::new());
        }
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        if use_df2 {
            let (Some(df), Some(dst), Some(dsc), Some(vs)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2, &scratch.verify)
            else {
                return Ok(Vec::new());
            };
            check_tokens(&[first], self.cfg.vocab_unpadded)?;
            let limit = drafts.min(df.config.max_drafts()).min(vs.max_rows - 1);
            let attn_len = df.config.attn_block_len(limit);
            let mut block_stack = [df.config.mask_token_id; 32];
            let mut block_heap;
            let block_ids: &mut [u32] = if attn_len <= block_stack.len() {
                &mut block_stack[..attn_len]
            } else {
                block_heap = vec![df.config.mask_token_id; attn_len];
                &mut block_heap
            };
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(block_ids))?;
            if let Some(paged) = &self.tok_embd_paged {
                paged.fill_f32(block_ids, &scratch.dflash2_embed_f32)?;
            }
            let rng_step = dst.next_rng_step(limit);
            let cp = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            cp.set_short();
            self.encode_dflash2_draft(
                ctx, &cp, dst, dsc, scratch, vs, state.pos, limit, params, rng_step,
                false,
            )?;
            cp.commit_wait()?;
            return self.collect_dflash2_proposals(state, vs, limit);
        }
        let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark) else {
            return Ok(Vec::new());
        };
        check_tokens(&[first], self.cfg.vocab_unpadded)?;
        scratch.stage_tokens(&[first])?;
        ds.prepare_propose(first)?;
        let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
        if let Some(paged) = &self.tok_embd_paged {
            paged.fill_f32(&[first], &anchor_embd)?;
        }
        let cp = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        cp.set_short();
        if self.tok_embd_paged.is_none() {
            ik::embed(ctx, &cp, &scratch.ids, &self.tok_embd, &anchor_embd, 1)?;
            cp.memory_barrier()?;
        }
        ik::rms_norm(
            ctx,
            &cp,
            &anchor_embd,
            Some(&self.tok_norm),
            &anchor_embd,
            1,
            self.cfg.hidden,
            self.cfg.rms_eps,
        )?;
        cp.memory_barrier()?;
        ds.encode_propose(
            ctx,
            &cp,
            ds_state,
            &anchor_embd,
            self.draft_output_head(),
            self.cfg.vocab_unpadded,
            state.pos,
            drafts,
        )?;
        cp.commit_wait()?;
        ds.read_drafts(drafts)
    }

    /// Whether all attention layers take a `Param::Gpu`-capable split-K
    /// cooperative-matrix path at `(rows, pos)`.
    fn can_use_dyn_pos_verify(
        &self,
        ctx: &MetalContext,
        state: &Inkling2GraphState,
        rows: usize,
        pos: usize,
    ) -> bool {
        let min_swa_slots = if ctx.matrix_units() {
            128
        } else if gated::attention_m8_split_supported(ctx) {
            64
        } else {
            return false;
        };
        if !(2..=ATTN_SPLIT_MAX_ROWS).contains(&rows)
            || self.cfg.head_dim != 128
            || self.cfg.rel_len != 16
        {
            return false;
        }
        if gated::attn_mu_split_global_key(pos, true)
            != gated::attn_mu_split_global_key(pos + rows - 1, true)
            || gated::attn_mu_split_grid_ex(pos, rows, false, self.cfg.window, true).1
                == 0
        {
            return false;
        }
        for &(slot, ip, _) in &self.schedule {
            let layer = &self.layers[ip];
            if layer.attn_rel_bias.ty != GgmlType::F32 {
                return false;
            }
            if layer.is_swa
                && (state.slots[slot].slots < min_swa_slots
                    || gated::attn_mu_split_grid_ex(
                        pos,
                        rows,
                        true,
                        self.cfg.window,
                        true,
                    )
                    .1 == 0)
            {
                return false;
            }
        }
        true
    }

    /// Verifies `pending` plus `drafts`, overlapping CPU encoding of the next
    /// step's verify + DSpark pass (`VerifyAhead`) on Linux when eligible.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Inkling2GraphState,
        batch_scratch: &mut Inkling2GraphBatchScratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let core = &batch_scratch.core;
        let scratch = &mut batch_scratch.scratch;
        let rows = 1 + drafts.len();
        state.ensure_capacity(ctx, state.pos + rows)?;
        let mut tok_stack = [0u32; 32];
        let mut tok_heap;
        let tokens: &[u32] = if rows <= tok_stack.len() {
            tok_stack[0] = pending;
            tok_stack[1..rows].copy_from_slice(drafts);
            &tok_stack[..rows]
        } else {
            tok_heap = Vec::with_capacity(rows);
            tok_heap.push(pending);
            tok_heap.extend_from_slice(drafts);
            &tok_heap
        };
        check_tokens(tokens, self.cfg.vocab_unpadded)?;

        let pos_before = state.pos;
        if let Some(ds_state) = &mut state.dspark {
            ds_state.ensure_capacity(ctx, pos_before + rows)?;
        }

        let n_entries = state.slots.len() * 4;
        let max_hist_floats = self.sconv_max_hist_floats();
        {
            let vs_mut = scratch
                .verify
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
            ensure!(
                rows <= vs_mut.max_rows,
                "verify rows {rows} > {}",
                vs_mut.max_rows
            );
            let cur_key = (
                state.id,
                vs_mut.trace[0][0].buffer().address()
                    + vs_mut.trace[0][0].binding().1 as u64,
            );
            if vs_mut.rb_key != cur_key {
                let entries = rollback_table(&state.slots, &vs_mut.trace);
                vs_mut.rb_table.write_bytes(bytemuck::cast_slice(&entries))?;
                vs_mut.rb_key = cur_key;
            }
        }

        let vs = scratch
            .verify
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;

        let can_fast_spec = self.dflash2.is_none()
            && self.tok_embd_paged.is_none()
            && next_drafts > 0
            && self.dspark.as_ref().is_some_and(|ds| ds.cfg.head_dim == 128)
            && state.dspark.is_some()
            && scratch.dspark_cap.is_some();
        let no_penalties = !params.uses_penalties();
        let use_df2_spec = !params.is_greedy()
            && !params.uses_penalties()
            && state.last_draft_dflash2
            && !drafts.is_empty()
            && drafts.len() <= state.last_dflash2_drafts.len()
            && drafts == &state.last_dflash2_drafts[..drafts.len()];
        let can_dyn = can_fast_spec
            && no_penalties
            && self.can_use_dyn_pos_verify(ctx, state, rows, pos_before);

        let greedy = params.is_greedy() && no_penalties;
        scratch.stage_tokens(tokens)?;
        if can_dyn {
            vs.pos_gpu.write_bytes(bytemuck::cast_slice(&[pos_before as u32]))?;
            if !greedy {
                let mut step_stack = [0u32; 32];
                let mut step_heap;
                let steps: &mut [u32] = if rows <= step_stack.len() {
                    &mut step_stack[..rows]
                } else {
                    step_heap = vec![0u32; rows];
                    &mut step_heap
                };
                for (r, slot) in steps.iter_mut().enumerate() {
                    *slot = (step0 + r) as u32;
                }
                vs.step_gpu
                    .view(0, &[rows])?
                    .write_bytes(bytemuck::cast_slice(steps))?;
            }
        }

        #[cfg(target_os = "linux")]
        let use_bk64 = self.cfg.rel_len == 16
            && self.layers.iter().any(|l| l.attn_rel_bias.ty == GgmlType::F32);
        #[cfg(target_os = "linux")]
        let cur_sample_key = VerifySampleKey::from_params(params);
        #[cfg(target_os = "linux")]
        let (cur_rb_key, cur_kv_key, cur_global_grid, cur_swa_grid, cur_dspark_grids) = {
            let ds_kv_addr = state
                .dspark
                .as_ref()
                .and_then(|d| d.k_ctx.first())
                .map_or(0u64, |t| t.buffer().address());
            let kv_key = (
                state.slots[0].k.buffer().address() ^ (state.capacity as u64),
                ds_kv_addr,
            );
            let global_grid = gated::attn_mu_split_grid_ex(
                pos_before,
                rows,
                false,
                self.cfg.window,
                use_bk64,
            );
            let swa_grid = gated::attn_mu_split_grid_ex(
                pos_before,
                rows,
                true,
                self.cfg.window,
                use_bk64,
            );
            let dspark_grids = self
                .dspark
                .as_ref()
                .map_or(((0, 0), (0, 0)), |ds| ds.split_grids(pos_before + rows));
            (vs.rb_key, kv_key, global_grid, swa_grid, dspark_grids)
        };

        #[cfg(target_os = "linux")]
        let ahead_pass = if can_dyn && self.expert_cache.is_none() {
            let ahead = scratch.verify.as_mut().and_then(|v| v.ahead.take());
            match ahead {
                Some(a)
                    if a.rows == rows
                        && a.next_drafts == next_drafts
                        && a.sample_key == cur_sample_key
                        && a.rb_key == cur_rb_key
                        && a.kv_key == cur_kv_key
                        && a.global_grid == cur_global_grid
                        && a.swa_grid == cur_swa_grid
                        && a.dspark_grids == cur_dspark_grids
                        && a.begun == ctx.passes_begun() =>
                {
                    Some(a.pass.attach(ctx)?)
                }
                _ => None,
            }
        } else {
            if let Some(v) = scratch.verify.as_mut() {
                v.ahead = None;
            }
            None
        };

        let pending_pass = {
            #[cfg(target_os = "linux")]
            let attached = ahead_pass;
            #[cfg(not(target_os = "linux"))]
            let attached: Option<crate::metal::EncodedPass<'_>> = None;

            if let Some(ep) = attached {
                ep.commit()?
            } else {
                let vs = scratch
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
                if let Some(cache) = &self.expert_cache {
                    cache.link().set_position(Some(pos_before));
                }
                let cp = ctx.begin_concurrent()?;
                #[cfg(target_os = "linux")]
                cp.set_short();
                self.encode_verify_body(
                    ctx,
                    &cp,
                    state,
                    core,
                    scratch,
                    vs,
                    rows,
                    pos_before,
                    params,
                    step0,
                    next_drafts,
                    can_fast_spec,
                    can_dyn,
                    use_df2_spec,
                    n_entries,
                    max_hist_floats,
                )?;
                cp.commit()?
            }
        };

        #[cfg(target_os = "linux")]
        if can_dyn
            && self.expert_cache.is_none()
            && !ctx.profiling()
            && let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark)
        {
            let next_pos_est = pos_before + rows;
            let ds_cap = ds_state.k_ctx.first().map_or(0, |t| t.shape()[0]);
            if next_pos_est + rows <= state.capacity
                && next_pos_est + rows <= ds_cap
                && self.can_use_dyn_pos_verify(ctx, state, rows, next_pos_est)
            {
                let vs = scratch
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
                let cp = ctx.begin_concurrent()?;
                cp.set_short();
                self.encode_verify_body(
                    ctx,
                    &cp,
                    state,
                    core,
                    scratch,
                    vs,
                    rows,
                    next_pos_est,
                    params,
                    step0,
                    next_drafts,
                    true,
                    true,
                    false,
                    n_entries,
                    max_hist_floats,
                )?;
                let detached = cp.end()?.detach();
                let next_global_grid = gated::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    false,
                    self.cfg.window,
                    use_bk64,
                );
                let next_swa_grid = gated::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    true,
                    self.cfg.window,
                    use_bk64,
                );
                let next_dspark_grids = ds.split_grids(next_pos_est + rows);
                if let Some(vs_mut) = scratch.verify.as_mut() {
                    vs_mut.ahead = Some(VerifyAhead {
                        pass: detached,
                        rows,
                        next_drafts,
                        sample_key: cur_sample_key,
                        rb_key: cur_rb_key,
                        kv_key: cur_kv_key,
                        global_grid: next_global_grid,
                        swa_grid: next_swa_grid,
                        dspark_grids: next_dspark_grids,
                        begun: ctx.passes_begun(),
                    });
                }
            }
        }

        pending_pass.wait()?;

        let vs = scratch
            .verify
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &vs.draws_gpu, rows)?;
        let spec_fast_accepted =
            if can_fast_spec { Some(vs.spec_meta.to_u32()?[0] as usize) } else { None };

        if let Some(vs_mut) = scratch.verify.as_mut() {
            vs_mut.pending = Some(VerifyPending {
                pos_before,
                rows,
                draws: draws.clone(),
                next_drafts,
                spec_fast_accepted,
                verified_dflash2: state.last_draft_dflash2,
                params: *params,
            });
        }
        state.pos = pos_before + rows;
        Ok((draws, done))
    }

    /// Completes a speculative verify step, rolling back short-conv histories
    /// on mismatch/stop and optionally proposing the next draft block.
    #[allow(dead_code)]
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2GraphState,
        batch_scratch: &mut Inkling2GraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        let core = &batch_scratch.core;
        let scratch = &mut batch_scratch.scratch;
        draft.wait()?;
        let pending = scratch
            .verify
            .as_mut()
            .and_then(|v| v.pending.take())
            .ok_or_else(|| anyhow::anyhow!("finish_speculation without verify"))?;
        let kept = crate::spec_control::kept_rows(accepted, pending.rows)?;
        state.last_verified_dflash2 = pending.verified_dflash2;
        state.last_dflash2_drafts.clear();

        if pending.spec_fast_accepted == Some(accepted)
            && propose
            && pending.next_drafts > 0
            && let (Some(ds), Some(ds_state)) = (&self.dspark, &mut state.dspark)
        {
            state.pos = pending.pos_before + kept;
            ds_state.pos = state.pos;
            return ds.read_drafts(pending.next_drafts);
        }

        // Fallback (EOS/stop cut `accepted < gpu_accepted`, or `!propose`, or non-fast path):
        // O(1) rollback of short-conv histories from intact `vs.trace`. When a
        // drafter pass follows, the GPU does it at the start of that pass
        // instead of the CPU copying 3.8 MB (48 slots x 4 histories).
        let rollback = match pending.spec_fast_accepted {
            Some(gpu_acc) => accepted != gpu_acc,
            None => kept < pending.rows,
        };
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && state.dflash2.is_some()
            && scratch.dflash2.is_some();
        let has_ds = self.dspark.is_some()
            && state.dspark.is_some()
            && scratch.dspark_cap.is_some();
        let gpu_rollback = rollback && (has_df2 || has_ds) && scratch.verify.is_some();
        if rollback
            && !gpu_rollback
            && let Some(vs) = &scratch.verify
        {
            host_rollback(&state.slots, &vs.trace, kept, self.cfg.sconv_l_cache - 1)?;
        }
        state.pos = pending.pos_before + kept;
        if pending.params.uses_penalties() {
            core.sampler.uncount_rejected(&pending.draws, kept);
        }
        let do_propose = propose && pending.next_drafts > 0;
        if let Some(ds_state) = &mut state.dspark {
            ds_state.ensure_capacity(ctx, pending.pos_before + kept)?;
        }
        let mut df2_limit = 0usize;
        if do_propose {
            let anchor = pending.draws[accepted];
            check_tokens(&[anchor], self.cfg.vocab_unpadded)?;
            if use_df2 && has_df2 {
                let df = self.dflash2.as_ref().expect("checked");
                let dsc = scratch.dflash2.as_ref().expect("checked");
                let vs = scratch
                    .verify
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("verify scratch not allocated"))?;
                df2_limit = pending
                    .next_drafts
                    .min(df.config.max_drafts())
                    .min(vs.max_rows - 1);
                let attn_len = df.config.attn_block_len(df2_limit);
                let mut block_stack = [df.config.mask_token_id; 32];
                let mut block_heap;
                let block_ids: &mut [u32] = if attn_len <= block_stack.len() {
                    &mut block_stack[..attn_len]
                } else {
                    block_heap = vec![df.config.mask_token_id; attn_len];
                    &mut block_heap
                };
                block_ids[0] = anchor;
                dsc.block_ids
                    .view(0, &[attn_len])?
                    .write_bytes(bytemuck::cast_slice(block_ids))?;
                if let Some(paged) = &self.tok_embd_paged {
                    paged.fill_f32(block_ids, &scratch.dflash2_embed_f32)?;
                }
            } else if has_ds {
                let ds = self.dspark.as_ref().expect("checked");
                scratch.stage_tokens(&[anchor])?;
                ds.prepare_propose(anchor)?;
                if let Some(paged) = &self.tok_embd_paged {
                    let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
                    paged.fill_f32(&[anchor], &anchor_embd)?;
                }
            }
        }

        let ds_drafts = if self.dflash2.is_some() {
            pending.next_drafts.min(4)
        } else {
            pending.next_drafts
        };
        if has_df2 || has_ds {
            let cp = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            cp.set_short();
            if gpu_rollback && let Some(vs) = &scratch.verify {
                self.encode_sconv_rollback(ctx, &cp, state, vs, pending.rows, kept)?;
            }
            let pre_embed_df2 = self.tok_embd_paged.is_none()
                && do_propose
                && use_df2
                && df2_limit > 0
                && has_df2;
            if pre_embed_df2
                && let (Some(df), Some(dsc)) = (&self.dflash2, &scratch.dflash2)
            {
                // Overlap token embedding with `materialize_ctx`'s `df.fc`
                // projection: `materialize_ctx` does not touch `block_ids` or
                // `dflash2_embed_f32` and emits `level_barrier` right after
                // `df.fc`, completing this embed before `rms_norm` runs.
                let attn_len = df.config.attn_block_len(df2_limit);
                let blk_ids = dsc.block_ids.view(0, &[attn_len])?;
                let emb_f32 =
                    scratch.dflash2_embed_f32.view(0, &[attn_len * self.cfg.hidden])?;
                ik::embed(ctx, &cp, &blk_ids, &self.tok_embd, &emb_f32, attn_len)?;
            }
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2)
            {
                df.materialize_ctx(
                    ctx,
                    &cp,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    crate::kernels::Arg::Const(kept),
                    pending.pos_before,
                    0,
                    &scratch.dflash2_dequant,
                )?;
            }
            if let (Some(ds), Some(ds_state), Some(cap_buf)) =
                (&self.dspark, &mut state.dspark, &scratch.dspark_cap)
            {
                ds.encode_inject(
                    ctx,
                    &cp,
                    ds_state,
                    cap_buf,
                    scratch.max_rows,
                    kept,
                    pending.pos_before,
                )?;
            }
            if do_propose {
                if use_df2 && df2_limit > 0 {
                    let dst = state.dflash2.as_ref().expect("checked");
                    let dsc = scratch.dflash2.as_ref().expect("checked");
                    let vs = scratch.verify.as_ref().expect("checked");
                    let rng_step = dst.next_rng_step(df2_limit);
                    self.encode_dflash2_draft(
                        ctx,
                        &cp,
                        dst,
                        dsc,
                        scratch,
                        vs,
                        state.pos,
                        df2_limit,
                        &pending.params,
                        rng_step,
                        pre_embed_df2,
                    )?;
                } else if let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark)
                {
                    cp.memory_barrier()?;
                    let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
                    if self.tok_embd_paged.is_none() {
                        ik::embed(
                            ctx,
                            &cp,
                            &scratch.ids,
                            &self.tok_embd,
                            &anchor_embd,
                            1,
                        )?;
                        cp.memory_barrier()?;
                    }
                    ik::rms_norm(
                        ctx,
                        &cp,
                        &anchor_embd,
                        Some(&self.tok_norm),
                        &anchor_embd,
                        1,
                        self.cfg.hidden,
                        self.cfg.rms_eps,
                    )?;
                    cp.memory_barrier()?;
                    ds.encode_propose(
                        ctx,
                        &cp,
                        ds_state,
                        &anchor_embd,
                        self.draft_output_head(),
                        self.cfg.vocab_unpadded,
                        state.pos,
                        ds_drafts,
                    )?;
                }
            }
            cp.commit_wait()?;
            if do_propose {
                if use_df2 && df2_limit > 0 {
                    let vs = scratch.verify.as_ref().expect("checked");
                    return self.collect_dflash2_proposals(state, vs, df2_limit);
                } else if let Some(ds) = &self.dspark {
                    return ds.read_drafts(ds_drafts);
                }
            }
        }
        Ok(Vec::new())
    }

    /// Floats in the widest short-conv history (`sconv_rollback`'s grid).
    fn sconv_max_hist_floats(&self) -> usize {
        let widest = (0..self.cfg.n_phys)
            .map(|p| self.cfg.kv_width(p))
            .max()
            .unwrap_or(self.cfg.hidden);
        self.cfg.hidden.max(widest) * (self.cfg.sconv_l_cache - 1)
    }

    /// Encodes the rollback of every short-conv history of `state` to the trace
    /// window from verify row `kept - 1` (of `rows`) on, the GPU's copy of
    /// `host_rollback`. `rb_table` was written for this state by the verify
    /// this finishes. Ends with a barrier, so nothing later in `cp` can see a
    /// history half restored.
    fn encode_sconv_rollback(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        state: &Inkling2GraphState,
        vs: &VerifyScratch,
        rows: usize,
        kept: usize,
    ) -> Result<()> {
        ensure!((1..=rows).contains(&kept), "kept {kept} of {rows} verify rows");
        vs.rb_kept.write_bytes(bytemuck::cast_slice(&[0, u32::try_from(kept)?]))?;
        ik::sconv_rollback(
            ctx,
            cp,
            &vs.rb_kept,
            &vs.rb_table,
            rows,
            self.cfg.sconv_l_cache - 1,
            state.slots.len() * 4,
            self.sconv_max_hist_floats(),
        )?;
        cp.memory_barrier()
    }

    fn collect_dflash2_proposals(
        &self,
        state: &mut Inkling2GraphState,
        vs: &VerifyScratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::Proposals;

        // Looped grouped MoE with BQ=8 Split-K has a flatter marginal cost
        // (`VerifyCost::INKLING`) unless tuned or set by `LILY_VERIFY_COST`.
        let gate = proposal_gate(
            crate::dflash2::draft_gate_env(),
            verify_cost_env(),
            self.dflash2.as_deref().and_then(|d| d.verify_cost),
        );
        Proposals::new(&vs.dflash2_tokens, &vs.dflash2_probs).stage(
            limit,
            gate,
            &mut state.last_dflash2_drafts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &crate::dflash2::DFlash2State,
        dsc: &crate::dflash2::DFlash2Scratch,
        sc: &Inkling2GraphScratch,
        vs: &VerifyScratch,
        base_pos: usize,
        limit: usize,
        params: &SamplingParams,
        rng_step: usize,
        embed_done: bool,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("encode_dflash2_draft without dflash2"))?;
        let h = self.cfg.hidden;
        let valid_vocab = self.cfg.vocab_unpadded;
        let attn_len = df.config.attn_block_len(limit);
        let emb_f32 = sc.dflash2_embed_f32.view(0, &[attn_len * h])?;
        if !embed_done && self.tok_embd_paged.is_none() {
            let blk_ids = dsc.block_ids.view(0, &[attn_len])?;
            ik::embed(ctx, pass, &blk_ids, &self.tok_embd, &emb_f32, attn_len)?;
            pass.memory_barrier()?;
        }
        ik::rms_norm(
            ctx,
            pass,
            &emb_f32,
            Some(&self.tok_norm),
            &emb_f32,
            attn_len,
            h,
            self.cfg.rms_eps,
        )?;
        pass.memory_barrier()?;
        let x_bf16 = dsc.x.view(0, &[attn_len, h])?;
        crate::kernels::dflash2::extract_stream0_f32_bf16(
            ctx, pass, &emb_f32, &x_bf16, attn_len, 1, h,
        )?;
        pass.level_barrier(&[&x_bf16])?;

        let pred_hs = df.encode_draft_block_body(
            ctx,
            pass,
            dst,
            dsc,
            crate::kernels::Pos::host(base_pos),
            0,
            limit,
            &sc.dflash2_dequant,
        )?;
        let head = self.draft_output_head();
        let head_valid = QWeight {
            t: head.t.view(0, &[valid_vocab * head.row_bytes])?,
            ty: head.ty,
            cols: head.cols,
            rows: valid_vocab,
            row_bytes: head.row_bytes,
            layout: head.layout,
            mlx: None,
            lora: head
                .lora
                .as_ref()
                .map(|l| l.view_rows(0, valid_vocab))
                .transpose()?
                .flatten(),
        };
        let pred_logits = dsc.pred_logits.view(0, &[limit * valid_vocab])?;
        if head_valid.ty == GgmlType::Q8_0 && h.is_multiple_of(32) {
            let max_wide = crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
            let max_base = crate::kernels::qwen_gguf::GEMV_MAX_ROWS;
            let probe_m = limit.min(max_wide);
            let step = if probe_m > max_base
                && crate::kernels::qwen_gguf::gemv_supports_wide(
                    ctx,
                    GgmlType::Q8_0,
                    h,
                    valid_vocab,
                    probe_m,
                ) {
                max_wide
            } else {
                max_base
            };
            for off in (0..limit).step_by(step) {
                let chunk = (limit - off).min(step);
                let xv = pred_hs.view(off * h, &[chunk, h])?;
                let yv = pred_logits.view(off * valid_vocab, &[chunk * valid_vocab])?;
                crate::kernels::qwen_gguf::gemv_sets(
                    ctx,
                    pass,
                    &xv,
                    &[(&head_valid, &yv)],
                    chunk,
                    h,
                    None,
                )?;
                crate::lora::apply_lora_qweight_sets(
                    ctx,
                    pass,
                    &[(&head_valid, &yv)],
                    &xv,
                    chunk,
                )?;
            }
        } else {
            let pred_f32 = sc.dflash2_pred_f32.view(0, &[limit * h])?;
            crate::kernels::dflash2::cast_bf16_to_f32(
                ctx,
                pass,
                &pred_hs,
                &pred_f32,
                limit * h,
            )?;
            pass.memory_barrier()?;
            let max_chunk = k::gemv_max_rows(head_valid.ty).max(1);
            for off in (0..limit).step_by(max_chunk) {
                let chunk = (limit - off).min(max_chunk);
                let xv = pred_f32.view(off * h, &[chunk * h])?;
                let yv = pred_logits.view(off * valid_vocab, &[chunk * valid_vocab])?;
                k::gemv(ctx, pass, &head_valid, &xv, &yv, chunk)?;
                crate::lora::apply_lora_qweight_sets(
                    ctx,
                    pass,
                    &[(&head_valid, &yv)],
                    &xv,
                    chunk,
                )?;
            }
        }

        let out_tokens = vs.dflash2_tokens.view(0, &[limit])?;
        let out_probs = vs.dflash2_probs.view(0, &[limit])?;
        df.encode_draft_block_tail(
            ctx,
            pass,
            dsc,
            &pred_hs,
            &pred_logits,
            crate::kernels::dflash2::TopkLayout::Full,
            &dsc.block_ids,
            limit,
            params,
            rng_step,
            &out_tokens,
            &out_probs,
            &vs.draft_dists,
            &sc.dflash2_dequant,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_verify_body(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        state: &Inkling2GraphState,
        core: &UnifiedScratch,
        scratch: &Inkling2GraphScratch,
        vs: &VerifyScratch,
        rows: usize,
        pos_est: usize,
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
        can_fast_spec: bool,
        use_dyn_pos: bool,
        use_spec: bool,
        n_entries: usize,
        max_hist_floats: usize,
    ) -> Result<()> {
        let pos_gpu = use_dyn_pos.then_some((&vs.pos_gpu, pos_est));
        let df_aux =
            scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        let layout = ExecLayout::sequence(state, rows);
        let mut fp = ForwardPass::Borrowed(cp);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            scratch,
            &scratch.ids,
            Logits::All,
            None,
            self.dspark.is_some(),
            true,
            pos_gpu,
            df_aux,
        )?;
        cp.memory_barrier()?;
        let vocab = self.cfg.vocab_unpadded;
        if params.is_greedy() && !params.uses_penalties() {
            ik::argmax_rows(
                ctx,
                cp,
                &vs.logits,
                &vs.argmax_val,
                &vs.argmax_idx,
                &vs.draws_gpu,
                rows,
                vocab,
            )?;
        } else {
            for r in 0..rows {
                let row_logits = vs.logits.view(r * vocab, &[vocab])?;
                let out = vs.draws_gpu.view(r, &[1])?;
                if use_spec && r + 1 < rows {
                    let dist = vs.draft_dists.slot(r)?;
                    let draft_tok = scratch.ids.view(1 + r, &[1])?;
                    sample_spec_f32(
                        ctx,
                        cp,
                        &row_logits,
                        &core.sampler,
                        params,
                        step0 + r,
                        &dist,
                        &draft_tok,
                        &out,
                    )?;
                } else if use_dyn_pos {
                    let step_slot = vs.step_gpu.view(r, &[1])?;
                    let (sb, so) = step_slot.binding();
                    sample_f32_dyn(
                        ctx,
                        cp,
                        &row_logits,
                        &core.sampler,
                        params,
                        Param::Gpu(sb, so),
                        &out,
                    )?;
                } else {
                    sample_f32(
                        ctx,
                        cp,
                        &row_logits,
                        &core.sampler,
                        params,
                        step0 + r,
                        &out,
                    )?;
                }
                if r + 1 < rows {
                    cp.memory_barrier()?;
                }
            }
        }

        if can_fast_spec
            && let (Some(ds), Some(ds_state), Some(cap_buf)) =
                (&self.dspark, &state.dspark, &scratch.dspark_cap)
        {
            let pos_param = if use_dyn_pos {
                let (b, o) = vs.pos_gpu.binding();
                Param::Gpu(b, o)
            } else {
                Param::U32(pos_est as u32)
            };
            cp.memory_barrier()?;
            ik::spec_accept_dyn(
                ctx,
                cp,
                &scratch.ids,
                &vs.draws_gpu,
                &vs.spec_meta,
                ds.best_toks_tensor(),
                ds.rnn_state_tensor(),
                rows,
                pos_param,
                ds.cfg.markov_rank,
                ds.cfg.window,
            )?;
            cp.memory_barrier()?;
            let anchor_tok = vs.spec_meta.view(2, &[1])?;
            let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
            ik::sconv_rollback(
                ctx,
                cp,
                &vs.spec_meta,
                &vs.rb_table,
                rows,
                self.cfg.sconv_l_cache - 1,
                n_entries,
                max_hist_floats,
            )?;
            ik::embed(ctx, cp, &anchor_tok, &self.tok_embd, &anchor_embd, 1)?;
            ds.encode_inject_dynamic(
                ctx,
                cp,
                ds_state,
                cap_buf,
                scratch.max_rows,
                rows,
                pos_param,
                &vs.spec_meta,
            )?;
            cp.memory_barrier()?;
            ik::rms_norm(
                ctx,
                cp,
                &anchor_embd,
                Some(&self.tok_norm),
                &anchor_embd,
                1,
                self.cfg.hidden,
                self.cfg.rms_eps,
            )?;
            cp.memory_barrier()?;
            ds.encode_propose_dynamic(
                ctx,
                cp,
                ds_state,
                &anchor_embd,
                self.draft_output_head(),
                vocab,
                pos_est + rows,
                &vs.spec_meta,
                next_drafts,
            )?;
        }
        Ok(())
    }
}
