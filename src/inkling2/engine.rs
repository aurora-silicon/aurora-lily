//! Inkling 2 Mini behind lily's [`LanguageModel`] interface: session cache,
//! snapshots, `--memory-limit-gb` fit for 16 GB / 32 GB / 64 GB / 128 GB
//! machines, DSpark speculative decoding, and `inkling2v` vision tower.

use std::path::Path;

use anyhow::{Result, ensure};

use super::model::{
    ATTN_ROWS, Inkling2Model, Inkling2State, MAX_SEQ, Scratch, capacity_cap,
    check_tokens,
};
use crate::engine::cache::{Ring, clone_tensor, host_copy};
use crate::engine::{
    BatchRow, PrefixVisitor, RowsInFlight, RowsStepTiming, Segment, checkpoint,
    prefill, rows, scheduling,
};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi,
    SnapshotApi,
};
use crate::experts::expert_cache::plan::{self, PrefillPolicy, SlabPlan};
use crate::experts::expert_cache::{ExpertCache, ExpertCacheBuilder, ExpertCacheStats};
use crate::kernels::sample::{
    SamplingParams, sample_f32, sample_f32_dyn, sample_spec_f32,
};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// Public alias for server wiring.
pub type Inkling2Engine = Inkling2Model;

/// The live sliding windows and convolution histories in disk order.
/// The two drafters, when present, have their own in-memory state.
pub struct Inkling2Snapshot {
    pos: usize,
    recurrent: Tensor,
    dspark_f_rnn: Option<Tensor>,
    dspark_pos: usize,
    dflash2: Option<crate::dflash2::DFlash2Snapshot>,
}

enum Transfer {
    Save,
    Restore,
}

impl Inkling2State {
    /// The checkpoint, restore and spill must agree even at physical wrap.
    /// Future positions overwrite any rows outside the retained window.
    fn recurrent_ranges(
        &self,
        pos: usize,
    ) -> impl Iterator<Item = (&Tensor, usize, usize)> {
        let rings = self.slots.iter().filter(|s| s.swa).flat_map(move |s| {
            let ring = Ring { slots: s.slots, window: self.window };
            [&s.k, &s.v].into_iter().flat_map(move |t| {
                let stride = t.byte_len() / ring.slots;
                ring.transfers(pos, stride).map(move |(at, _, n)| (t, at, n))
            })
        });
        rings.chain([(&self.histories, 0, self.histories.byte_len())])
    }

    /// The CPU reads shared GPU storage slowly on M1. Copy the whole
    /// checkpoint in one pass after decode drains. Each packed range
    /// occurs once, and a wrapped ring splits into two disjoint runs,
    /// so the transfers have no dependencies in either direction.
    fn transfer_recurrent(
        &self,
        ctx: &MetalContext,
        pos: usize,
        packed: &Tensor,
        direction: Transfer,
    ) -> Result<()> {
        let pass = ctx.begin_concurrent()?;
        let (buffer, base) = packed.binding();
        let mut offset = 0;
        for (live, start, n) in self.recurrent_ranges(pos) {
            ensure!(
                start + n <= live.byte_len() && offset + n <= packed.byte_len(),
                "Inkling checkpoint range out of bounds"
            );
            let (ring, at) = live.binding();
            match direction {
                Transfer::Save => {
                    pass.copy_buffer(ring, at + start, buffer, base + offset, n)?
                }
                Transfer::Restore => {
                    pass.copy_buffer(buffer, base + offset, ring, at + start, n)?
                }
            }
            offset += n;
        }
        ensure!(offset == packed.byte_len(), "Inkling checkpoint size mismatch");
        pass.commit_wait()
    }
}

impl SnapshotApi for Inkling2Snapshot {
    fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dspark_f_rnn.is_none() && self.dflash2.is_none(),
            "Inkling assistant state cannot be persisted"
        );
        Ok(checkpoint::layout(self.pos, [&self.recurrent]))
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        let ds = self.dspark_f_rnn.as_ref().map_or(0, Tensor::byte_len);
        let df2 = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        self.recurrent.byte_len() + ds + df2
    }
}

impl DecodeStateApi for Inkling2State {
    type Snapshot = Inkling2Snapshot;

    fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dspark.is_none() && self.dflash2.is_none(),
            "Inkling assistant state cannot be persisted"
        );
        let mut out = checkpoint::layout(self.pos, []);
        out.extend(
            self.recurrent_ranges(self.pos)
                .map(|(t, start, n)| Segment::host(&t.contents()[start..start + n])),
        );
        Ok(out)
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        for s in self.slots.iter().filter(|s| !s.swa) {
            for t in [&s.k, &s.v] {
                visitor.rows(t, 0, tokens, written - tokens, t.shape()[1])?;
            }
        }
        Ok(())
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
        if let Some(h) = &self.hybrid {
            h.invalidate_mtp();
        }
    }

    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.histories.zero_fill();
        if let Some(ds) = &mut self.dspark {
            ds.reset();
        }
        if let Some(d) = &self.dflash2 {
            d.reset();
        }
        if let Some(h) = &mut self.hybrid {
            h.reset();
        }
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, tokens: usize) -> Result<()> {
        if tokens <= self.capacity {
            return Ok(());
        }
        ensure!(
            tokens <= self.max_capacity,
            "context {tokens} exceeds {}",
            self.max_capacity
        );
        let mut new_cap = self.capacity.max(64);
        while new_cap < tokens {
            new_cap = (new_cap * 2).min(self.max_capacity);
        }
        // A resident short session holds at most one chunk of old K/V.
        // Retire those buffers together. Larger or fitted sessions keep
        // only one extra pair live, as reserved by the memory plan.
        let short = self.capacity <= ATTN_ROWS
            && self.slots.iter().any(|s| s.swa && s.slots == ATTN_ROWS);
        if short && tokens <= ATTN_ROWS {
            new_cap = new_cap.min(ATTN_ROWS);
        }
        let group = if short { self.slots.len() } else { 1 };
        let mut pending = Vec::new();
        for chunk in self.slots.chunks_mut(group) {
            for s in chunk {
                let slots = if s.swa {
                    if new_cap <= ATTN_ROWS {
                        continue;
                    }
                    self.window + ATTN_ROWS
                } else {
                    new_cap
                };
                if slots <= s.slots {
                    continue;
                }
                // A local ring grows once, before its first physical
                // wrap. Only the written prefix is ever read.
                ensure!(self.pos <= s.slots, "cannot grow a wrapped cache");
                let shape = [slots, s.k.shape()[1]];
                let k = Tensor::uninit(ctx, &shape, DType::F16)?;
                let v = Tensor::uninit(ctx, &shape, DType::F16)?;
                pending.push((s, k, v));
            }
            if self.pos > 0 && !pending.is_empty() {
                let pass = ctx.begin_concurrent()?;
                for (s, k, v) in &pending {
                    let bytes = self.pos * s.k.shape()[1] * 2;
                    for (src, dst) in [(&s.k, k), (&s.v, v)] {
                        let (from, read) = src.binding();
                        let (to, write) = dst.binding();
                        pass.copy_buffer(from, read, to, write, bytes)?;
                    }
                }
                pass.commit_wait()?;
            }
            for (s, k, v) in pending.drain(..) {
                s.slots = k.shape()[0];
                s.k = k;
                s.v = v;
            }
        }
        self.capacity = new_cap;
        if let Some(ds) = &mut self.dspark {
            ds.ensure_capacity(ctx, new_cap)?;
        }
        Ok(())
    }

    fn bytes(&self) -> usize {
        let slots_bytes = self.histories.byte_len()
            + self.slots.iter().map(|s| s.k.byte_len() + s.v.byte_len()).sum::<usize>();
        let ds_bytes: usize = self.dspark.as_ref().map_or(0, |ds| {
            ds.k_ctx.iter().map(Tensor::byte_len).sum::<usize>()
                + ds.v_ctx.iter().map(Tensor::byte_len).sum::<usize>()
                + ds.f_rnn_last.byte_len()
        });
        let df2_bytes = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        slots_bytes + ds_bytes + df2_bytes
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Inkling2Snapshot> {
        // A short prompt used to copy a full ring for every local visit.
        // Allocate the exact size once and fill every byte before publishing.
        let size = self.recurrent_ranges(self.pos).map(|(_, _, n)| n).sum();
        let recurrent = Tensor::uninit(ctx, &[size], DType::I8)?;
        self.transfer_recurrent(ctx, self.pos, &recurrent, Transfer::Save)?;
        let (dspark_f_rnn, dspark_pos) = match &self.dspark {
            Some(ds) => (Some(clone_tensor(ctx, &ds.f_rnn_last)?), ds.pos),
            None => (None, 0),
        };
        let dflash2 = self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()?;
        Ok(Inkling2Snapshot {
            pos: self.pos,
            recurrent,
            dspark_f_rnn,
            dspark_pos,
            dflash2,
        })
    }

    fn restore(&mut self, ctx: &MetalContext, snap: &Inkling2Snapshot) -> Result<()> {
        self.ensure_capacity(ctx, snap.pos)?;
        self.transfer_recurrent(ctx, snap.pos, &snap.recurrent, Transfer::Restore)?;
        if let (Some(ds), Some(f_src)) = (&mut self.dspark, &snap.dspark_f_rnn) {
            host_copy(f_src, &ds.f_rnn_last, f_src.byte_len());
            ds.pos = snap.dspark_pos;
        }
        if let (Some(dst), Some(df_snap)) = (&mut self.dflash2, &snap.dflash2) {
            dst.restore(ctx, df_snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = snap.pos;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "copy_prefix {tokens} > {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.slots.iter_mut().zip(&from.slots) {
            if dst.swa {
                continue;
            }
            let kw = dst.k.shape()[1];
            let bytes = tokens * kw * 2;
            if bytes > 0 {
                host_copy(&src.k, &dst.k, bytes);
                host_copy(&src.v, &dst.v, bytes);
            }
        }
        if let (Some(dst_ds), Some(src_ds)) = (&mut self.dspark, &from.dspark) {
            let ds_tokens = tokens.min(src_ds.pos);
            dst_ds.ensure_capacity(ctx, ds_tokens)?;
            let bytes = ds_tokens * dst_ds.kv_w * 2;
            if bytes > 0 {
                for l in 0..dst_ds.k_ctx.len() {
                    host_copy(&src_ds.k_ctx[l], &dst_ds.k_ctx[l], bytes);
                    host_copy(&src_ds.v_ctx[l], &dst_ds.v_ctx[l], bytes);
                }
            }
            host_copy(
                &src_ds.f_rnn_last,
                &dst_ds.f_rnn_last,
                src_ds.f_rnn_last.byte_len(),
            );
            dst_ds.pos = ds_tokens;
        }
        if let (Some(dst_df), Some(src_df)) = (&mut self.dflash2, &from.dflash2) {
            dst_df.copy_from(ctx, src_df)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            }
        }
        self.pos = tokens;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits
    }

    fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}

impl Inkling2Model {
    /// Fits the longest context whose session (global KV + recurrent + snapshots)
    /// stays under `limit` bytes after `base_allocated`.
    pub fn fit_context(
        &self,
        limit: u64,
        base_allocated: u64,
        checkpoints: usize,
    ) -> Result<usize> {
        let per_tok =
            (self.bytes_per_token() + self.widest_global_kv_bytes_per_token()) as u64;
        let live_rec = self.recurrent_bytes() as u64;
        let snap_rec = self.snapshot_bytes(self.cfg.window) as u64;
        let fixed = base_allocated + live_rec + snap_rec * checkpoints as u64;
        ensure!(
            limit > fixed,
            "Inkling 2 Mini needs at least {:.2} GB (limit {:.2} GB)",
            fixed as f64 / 1e9,
            limit as f64 / 1e9
        );
        let room = limit - fixed;
        let max_toks = if per_tok > 0 {
            let max_cap = (room / per_tok) as usize;
            max_cap
                .saturating_sub(super::model::LOOKAHEAD)
                .min(MAX_SEQ)
                .min(self.cfg.context_length)
        } else {
            MAX_SEQ.min(self.cfg.context_length)
        };
        ensure!(
            max_toks >= 512,
            "Inkling 2 Mini fits only {max_toks} tokens under {:.2} GB limit (need >= 512)",
            limit as f64 / 1e9
        );
        Ok(max_toks)
    }

    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        check_tokens(tokens, self.cfg.vocab_unpadded)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let fed = prefill::chunks(tokens, scratch.max_rows, stop, |part, is_last| {
            let chunk = part.len();
            scratch.stage_tokens(part)?;
            let has_ds = self.dspark.is_some();
            let df_aux =
                scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_prefill, 0usize, chunk));
            self.forward_rows_prefill_with_aux(
                ctx,
                state,
                scratch,
                chunk,
                false,
                is_last && draw.is_some(),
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
                    chunk,
                    crate::kernels::Arg::Const(chunk),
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
                    chunk,
                    state.pos,
                )?;
            }
            state.pos += chunk;
            Ok(())
        })?;
        if fed == tokens.len()
            && let Some(d) = draw
        {
            let cp = ctx.begin_concurrent()?;
            let out = scratch.next_token.view(0, &[1])?;
            sample_f32(
                ctx,
                &cp,
                &scratch.logits,
                &scratch.sampler,
                d.params,
                d.step,
                &out,
            )?;
            cp.commit_wait()?;
        }
        Ok(fed)
    }
}

impl crate::engine::ModelState for Inkling2Model {
    type State = Inkling2State;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Inkling2Model {
    fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_ref().map(|cache| cache.link().stats())
    }

    fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache.as_ref().map(ExpertCache::n_slots)
    }

    fn bytes_per_token(&self) -> usize {
        Inkling2Model::bytes_per_token(self)
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Inkling2Model::weight_buffers(self)
    }

    fn extra_resident_bytes(&self) -> usize {
        Inkling2Model::ane_non_vulkan_bytes(self)
    }

    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        // Match the minimum allocation in new_state, even for a four-token
        // warm-up. A checkpoint never contains the extra write-ahead rows.
        let rows = capacity_cap(capacity).max(64);
        let live = rows as u64 * self.bytes_per_token() as u64
            + self.live_recurrent_bytes(rows) as u64;
        Some(live + self.snapshot_bytes(capacity) as u64 * checkpoints as u64)
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_rows)
    }
}

fn read_recurrent(
    cfg: &super::Config,
    ctx: &MetalContext,
    r: &mut dyn std::io::Read,
) -> Result<Inkling2Snapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let bytes = super::model::snapshot_bytes_for_cfg(cfg, pos);
    let recurrent = checkpoint::read_tensor(ctx, r, bytes, DType::I8)?;
    crate::engine::expect_layout_end(r, "Inkling snapshot")?;
    Ok(Inkling2Snapshot {
        pos,
        recurrent,
        dspark_f_rnn: None,
        dspark_pos: 0,
        dflash2: None,
    })
}

impl crate::engine::Persistence for Inkling2Model {
    fn persistence_format(&self) -> Option<String> {
        #[cfg(target_os = "linux")]
        if self.ane.is_some() {
            return None;
        }
        let id = self.checkpoint_id.as_ref()?;
        (self.vision.is_none() && self.dspark.is_none() && self.dflash2.is_none()).then(
            || {
                checkpoint::tag(
                    "inkling2",
                    id,
                    (
                        self.prefill_rows,
                        self.expert_cache.is_some(),
                        super::model::ATTN_ROWS,
                    ),
                )
            },
        )
    }
    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn std::io::Read,
    ) -> Result<Inkling2Snapshot> {
        read_recurrent(&self.cfg, ctx, r)
    }
}

impl crate::engine::Prefill for Inkling2Model {
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, scratch, tokens, draw, &|| false)?;
        Ok(())
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Qwen4 vision input is not valid for Inkling 2");
        self.prefill_chunks(ctx, state, scratch, tokens, None, stop)
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.ids,
            logits: &self.batch_logits,
            draws: &self.batch_draws,
        }
    }

    fn sampler_at(
        &self,
        slot: usize,
    ) -> Option<&crate::kernels::sample::SamplerScratch> {
        self.session_samplers.get(slot)
    }
}

impl rows::DeviceGraph for Inkling2Model {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        sc: &Scratch,
        layout: rows::Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<crate::metal::ComputePass<'c>> {
        let pass = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        pass.set_label("decode rows");
        self.encode_sessions(ctx, &pass, &layout, sc, ids)?;
        Ok(pass)
    }
}

impl crate::engine::Scheduling for Inkling2Model {
    fn max_batch_rows(&self) -> usize {
        // The expert cache and fitted loads reserve one live session.
        // Speculative paths also keep per-step data in shared scratch.
        if self.memory_limit.is_some()
            || self.expert_cache.is_some()
            || self.fitted_context.is_some()
            || self.dspark.is_some()
            || self.dflash2.is_some()
        {
            0
        } else {
            self.prefill_rows.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    rows::device_batch!();

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.max_batch_rows() == 0 {
            return None;
        }
        let capacity = capacity_cap(max_seq).saturating_mul(2).clamp(64, MAX_SEQ);
        usize::try_from(self.session_peak(capacity, checkpoints)).ok()
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        slots: usize,
    ) -> Result<()> {
        crate::engine::scheduling::resize_slots(
            &mut scratch.session_samplers,
            slots,
            || {
                crate::kernels::sample::SamplerScratch::new(
                    ctx,
                    self.cfg.vocab_unpadded,
                )
            },
        )
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        crate::engine::scheduling::swap_session_sampler(
            &mut scratch.sampler,
            &mut scratch.session_samplers,
            from,
            to,
        )
    }
}

impl crate::engine::Speculation for Inkling2Model {
    #[cfg(target_os = "linux")]
    fn calibration_head(&mut self) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }

    fn max_drafts(&self) -> usize {
        if self.dspark.is_some() || self.dflash2.is_some() { self.drafts } else { 0 }
    }

    /// A verify with no drafts is a one-row pass whose hidden state
    /// `finish_speculation` injects into DSpark like any kept row, so DSpark's
    /// context stays whole across plain steps. DFlash2 gates its own width and
    /// is left out.
    fn verifies_plain_steps(&self) -> bool {
        self.dspark.is_some() && self.dflash2.is_none()
    }

    fn reset_draft_rng(&self, state: &mut Inkling2State) {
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

    /// Under memory pressure `AdaptiveDepth` sets the depth from live step
    /// times instead ([`super::policy::dflash2_self_gates`]).
    fn self_gating_drafts(&self, state: &Inkling2State, _drafts: usize) -> bool {
        super::policy::dflash2_self_gates(
            state.use_dflash2(),
            crate::dflash2::draft_gate_env(),
            self.expert_cache.is_some() || self.memory_limit.is_some(),
            super::policy::self_gate_env(),
        )
    }

    fn observe_spec_step(
        &self,
        state: &mut Inkling2State,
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

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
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
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            if let Some(paged) = &self.tok_embd_paged {
                paged.fill_f32(&block_ids, &scratch.dflash2_embed_f32)?;
            }
            let rng_step = dst.next_rng_step(limit);
            let cp = ctx.begin_concurrent()?;
            #[cfg(target_os = "linux")]
            cp.set_short();
            self.encode_dflash2_draft(
                ctx, &cp, dst, dsc, scratch, vs, state.pos, limit, params, rng_step,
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
            crate::kernels::inkling2::embed(
                ctx,
                &cp,
                &scratch.ids,
                &self.tok_embd,
                &anchor_embd,
                1,
            )?;
            cp.memory_barrier()?;
        }
        crate::kernels::inkling2::rms_norm(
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

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let rows = 1 + drafts.len();
        state.ensure_capacity(ctx, state.pos + rows)?;
        let tokens: Vec<u32> =
            std::iter::once(pending).chain(drafts.iter().copied()).collect();
        check_tokens(&tokens, self.cfg.vocab_unpadded)?;

        let pos_before = state.pos;
        if let Some(ds_state) = &mut state.dspark {
            ds_state.ensure_capacity(ctx, pos_before + rows)?;
        }

        // Update cached GPU short-conv rollback pointer table if session buffers changed.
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
                let entries = super::model::rollback_table(&state.slots, &vs_mut.trace);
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
        scratch.stage_tokens(&tokens)?;
        if can_dyn {
            vs.pos_gpu.write_bytes(bytemuck::cast_slice(&[pos_before as u32]))?;
            if !greedy {
                let steps: Vec<u32> = (0..rows).map(|r| (step0 + r) as u32).collect();
                vs.step_gpu
                    .view(0, &[rows])?
                    .write_bytes(bytemuck::cast_slice(&steps))?;
            }
        }

        #[cfg(target_os = "linux")]
        let use_bk64 = self.cfg.rel_len == 16
            && self
                .layers
                .iter()
                .any(|l| l.attn_rel_bias.ty == crate::gguf::GgmlType::F32);

        #[cfg(target_os = "linux")]
        let cur_sample_key = super::model::VerifySampleKey::from_params(params);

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
            let global_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                pos_before,
                rows,
                false,
                self.cfg.window,
                use_bk64,
            );
            let swa_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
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

        // Overlap CPU command-buffer encoding of the next step's verify + DSpark pass
        // with this step's ~32 ms GPU execution so the next submission starts immediately!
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
                #[cfg(target_os = "linux")]
                cp.set_short();
                self.encode_verify_body(
                    ctx,
                    &cp,
                    state,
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
                let next_global_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    false,
                    self.cfg.window,
                    use_bk64,
                );
                let next_swa_grid = crate::kernels::inkling2::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    true,
                    self.cfg.window,
                    use_bk64,
                );
                let next_dspark_grids = ds.split_grids(next_pos_est + rows);
                if let Some(vs_mut) = scratch.verify.as_mut() {
                    vs_mut.ahead = Some(super::model::VerifyAhead {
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
            vs_mut.pending = Some(super::model::VerifyPending {
                pos_before,
                rows,
                draws: draws.clone(),
                next_drafts,
                spec_fast_accepted,
                verified_dflash2: state.last_draft_dflash2,
                params: *params,
                step0,
            });
        }
        state.pos = pos_before + rows;
        Ok((draws, done))
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let pending = scratch
            .verify
            .as_mut()
            .and_then(|v| v.pending.take())
            .ok_or_else(|| anyhow::anyhow!("finish_speculation without verify"))?;
        let kept = crate::spec_control::kept_rows(accepted, pending.rows)?;
        state.last_verified_dflash2 = pending.verified_dflash2;
        state.last_dflash2_drafts.clear();

        // Fast path: `verify()` already ran GPU rollback, DSpark inject, and DSpark propose
        // inside its single command buffer for this exact `accepted` count!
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
            super::model::host_rollback(
                &state.slots,
                &vs.trace,
                kept,
                self.cfg.sconv_l_cache - 1,
            )?;
        }
        state.pos = pending.pos_before + kept;
        if pending.params.uses_penalties() {
            scratch.sampler.uncount_rejected(&pending.draws, kept);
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
                let mut block_ids = vec![df.config.mask_token_id; attn_len];
                block_ids[0] = anchor;
                dsc.block_ids
                    .view(0, &[attn_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids))?;
                if let Some(paged) = &self.tok_embd_paged {
                    paged.fill_f32(&block_ids, &scratch.dflash2_embed_f32)?;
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
                    )?;
                } else if let (Some(ds), Some(ds_state)) = (&self.dspark, &state.dspark)
                {
                    cp.memory_barrier()?;
                    let anchor_embd = scratch.logits_raw.view(0, &[self.cfg.hidden])?;
                    if self.tok_embd_paged.is_none() {
                        crate::kernels::inkling2::embed(
                            ctx,
                            &cp,
                            &scratch.ids,
                            &self.tok_embd,
                            &anchor_embd,
                            1,
                        )?;
                        cp.memory_barrier()?;
                    }
                    crate::kernels::inkling2::rms_norm(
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
}

impl LanguageModel for Inkling2Model {
    const MODEL_ID: &'static str = "inkling-2-mini";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        super::tokenizer::stop_ids(g).map(Some)
    }

    fn load(ctx: &MetalContext, path: &Path, options: &LoadOptions) -> Result<Self> {
        let explicit_slots = plan::explicit_slots(options);
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        );

        let effective_limit = if path.is_dir() {
            options.memory_limit
        } else {
            plan::memory_limit(ctx, path, options.memory_limit, None)
        };
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "inkling2: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        // Resolve optional external DFlash2 drafter before sizing resident vs
        // streaming so `want_stream` accounts for slim DFlash2 weights & rings.
        let dflash2_dir = if options.mtp_drafts > 0 {
            options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        if dflash2_dir.is_some() {
            anyhow::bail!(
                "--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only"
            );
        }

        // Decide before mapping the GGUF whether routed experts should stream
        // from SSD via `ExpertCache` (2-tensor fused gate+up + down layout),
        // skipping the 7.9+ GB routed-expert tensors from the GPU mmap so
        // 9-10 GB checkpoints fit on 16 GB laptops alongside a live desktop.
        let mut stream_store: Option<crate::experts::expert_store::GgufExpertStore> =
            None;
        if !path.is_dir() && (explicit_slots.is_some() || effective_limit.is_some()) {
            let g = crate::gguf::Gguf::open(path)?;
            let cfg = super::config::Config::from_gguf(&g)?;
            if cfg.n_expert > 0 {
                let store =
                    crate::experts::expert_store::GgufExpertStore::open_fused_gate_up(
                        &g,
                        cfg.n_phys,
                        cfg.n_expert,
                        cfg.ff_expert,
                        cfg.hidden,
                    )?;
                let want_stream = if explicit_slots.is_some() {
                    true
                } else if let Some(limit) = effective_limit {
                    let all_bytes: u64 = g.tensors.iter().map(|t| t.bytes).sum();
                    let repack_savings =
                        if super::repack::env_enabled() && !ctx.matrix_units() {
                            super::repack::estimate_saved_bytes(&g, &cfg)
                        } else {
                            0
                        };
                    let paged_embed = super::model::paged_embed_enabled(true);
                    let paged_embed_savings = if paged_embed {
                        g.tensor("token_embd.weight").map_or(0, |t| t.bytes)
                    } else {
                        0
                    };
                    let df_cfg = dflash2_dir.as_deref().and_then(|dir| {
                        crate::dflash2::DFlash2Config::from_dir(dir, &cfg).ok()
                    });
                    let df_q8_cb = !ctx.matrix_units();
                    let df_pack = crate::dflash2::resolve_dflash2_pack(df_q8_cb);
                    let dflash2_weight_bytes = df_cfg.as_ref().map_or(0, |df| {
                        df.approx_weight_bytes_with_codebooks(df_pack, df_q8_cb)
                    });
                    let df_ring_bytes = df_cfg
                        .as_ref()
                        .and_then(|df| df.ring_bytes().ok())
                        .unwrap_or(0);
                    let dspark_path = if df_cfg.is_none() && options.mtp_drafts > 0 {
                        super::dspark::find_beside(path, &cfg)?
                    } else {
                        None
                    };
                    let dspark_weight_bytes = dspark_path
                        .as_deref()
                        .and_then(|p| std::fs::metadata(p).ok())
                        .map_or(0, |m| m.len());
                    let has_drafter = df_cfg.is_some() || dspark_path.is_some();
                    let draft_output_bytes = if options.mtp_drafts > 0
                        && has_drafter
                        && g.tensor("output.weight")
                            .is_some_and(|t| t.ty == crate::gguf::GgmlType::Bf16)
                    {
                        (cfg.vocab_padded as u64) * ((cfg.hidden as u64) / 32 * 18)
                    } else {
                        0
                    };
                    let all_rel_bias_f32 = (0..cfg.n_phys).all(|i| {
                        g.tensor(&format!("blk.{i}.attn_rel_bias.weight"))
                            .is_some_and(|t| t.ty == crate::gguf::GgmlType::F32)
                    });
                    let has_rel_table = super::model::needs_rel_table_for_ctx(
                        ctx,
                        &cfg,
                        all_rel_bias_f32,
                    );
                    let verify_drafts = if options.mtp_drafts > 0 && has_drafter {
                        options.mtp_drafts.min(super::dspark::MAX_DRAFTS)
                    } else {
                        0
                    };
                    // Check resident feasibility at the narrowest practical
                    // prefill width (64 rows, matching `select_prefill_rows_for_limit`
                    // stepping down 256 -> 128 -> 64 -> 32) so models that fit
                    // resident never stream experts unnecessarily.
                    let min_prefill_rows =
                        plan::prefill_rows_for_limit(64, Some(limit));
                    let scratch_bytes = super::model::estimate_scratch_bytes(
                        &cfg,
                        min_prefill_rows,
                        has_rel_table,
                        paged_embed,
                        ctx.matrix_units(),
                        verify_drafts,
                        df_cfg.as_ref(),
                    );
                    let min_ctx = options
                        .session_context
                        .map_or(2048, |s| s.max_seq.clamp(512, 2048));
                    let session_bytes = super::model::session_peak_for_cfg(
                        &cfg,
                        capacity_cap(min_ctx),
                        checkpoints,
                    )
                    .saturating_add(
                        df_ring_bytes.saturating_mul(1 + checkpoints as u64),
                    );
                    let est = ResidentEstimate {
                        total_gguf_bytes: all_bytes,
                        repack_savings,
                        paged_embed_savings,
                        drafter_weight_bytes: dflash2_weight_bytes
                            .saturating_add(dspark_weight_bytes),
                        draft_output_bytes,
                        scratch_bytes,
                        session_bytes,
                        safety_margin_bytes: RESIDENT_SAFETY_MARGIN,
                    };
                    est.should_stream(limit)
                } else {
                    false
                };
                if want_stream {
                    stream_store = Some(store);
                }
            }
        }

        let mut model = Inkling2Model::load_locked_with_opts(
            ctx,
            path,
            stream_store.is_some(),
            effective_limit,
            crate::instance::acquire,
        )?;
        model.memory_limit = effective_limit;
        model.prefill_rows =
            plan::prefill_rows_for_limit(model.prefill_rows, effective_limit);

        // Optional external DFlash2 parallel block-diffusion drafter (`--dflash2`
        // / `LILY_DFLASH2`, e.g. `incoai/Inkling-2-Mini-DFlash2`), plus optional
        // bundled DSpark (`mtp.safetensors`) for hybrid fallback past 2K.
        if let Some(df_dir) = &dflash2_dir {
            let q8_codebooks = model.memory_limit.is_some() && !ctx.matrix_units();
            let pack = crate::dflash2::resolve_dflash2_pack(q8_codebooks);
            let mut df = crate::dflash2::DFlash2Weights::load_with_codebooks(
                ctx,
                df_dir,
                &model.cfg,
                pack,
                q8_codebooks,
            )?;
            // Inkling 2 Mini's target attention is mostly SWA-2048, so DFlash2's
            // 2048-token window outperforms DSpark across 1K (+17%), 4K (+28%
            // greedy / +35% sampled), and 8K (+100% greedy / +22% sampled) while
            // avoiding DSpark's 0.61 GB weights and per-step `inject_gpu` pass.
            // Keep hybrid DSpark fallback opt-in (`LILY_DFLASH2_HYBRID=1`).
            let load_hybrid_dspark = model.memory_limit.is_none()
                && std::env::var("LILY_DFLASH2_HYBRID").is_ok_and(|v| v == "1");
            if load_hybrid_dspark
                && let Some(dp) = super::dspark::find_beside(path, &model.cfg)?
            {
                let d = super::dspark::Inkling2Dspark::load(ctx, &dp, &model.cfg)?;
                eprintln!(
                    "inkling2 dspark: {} ({:.2} GB, hybrid fallback)",
                    dp.display(),
                    d.bytes as f64 / 1e9
                );
                df.hybrid_path = Some(dp);
                model.dspark = Some(d);
            }
            let hybrid_note = if model.dspark.is_some() {
                ", hybrid DSpark fallback enabled"
            } else {
                ""
            };
            eprintln!(
                "inkling2 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            model.drafts = options
                .mtp_drafts
                .clamp(1, df.config.max_drafts().min(super::dspark::MAX_DRAFTS));
            model.dflash2 = Some(Box::new(df));
            if model.output.ty == crate::gguf::GgmlType::Bf16
                && model.output.mlx.is_none()
            {
                // Full-resident DFlash2 prefers Q8_0 over Q4_0 for the draft LM
                // head: `qwen_gguf::gemv_sets` runs all `m=1..=7` draft rows in
                // one single-read INT8 G16 pass directly from BF16 `pred_hs`
                // (~4× faster than splitting Q4_0 into two m<=4 passes) with
                // higher logit precision. Under `--memory-limit-gb`, stay with
                // the smaller Q4_0 copy.
                model.draft_output = Some(if model.memory_limit.is_none() {
                    super::native::quantize_bf16_to_q8_0(ctx, &model.output)?
                } else {
                    super::native::quantize_bf16_to_q4_0(ctx, &model.output)?
                });
            }
        } else if options.mtp_drafts > 0
            && let Some(dp) = super::dspark::find_beside(path, &model.cfg)?
        {
            let d = super::dspark::Inkling2Dspark::load(ctx, &dp, &model.cfg)?;
            eprintln!(
                "inkling2 dspark: {} ({:.2} GB)",
                dp.display(),
                d.bytes as f64 / 1e9
            );
            model.drafts = options.mtp_drafts.min(super::dspark::MAX_DRAFTS);
            model.dspark = Some(d);
            // When the main LM head is BF16 (~926 MB), build a Q8_0 copy (Q4_0
            // under a memory limit) for DSpark drafting only; verification still
            // uses exact BF16.
            if model.output.ty == crate::gguf::GgmlType::Bf16
                && model.output.mlx.is_none()
            {
                // Full-resident DFlash2 prefers Q8_0 over Q4_0 for the draft LM
                // head: `qwen_gguf::gemv_sets` runs all `m=1..=7` draft rows in
                // one single-read INT8 G16 pass directly from BF16 `pred_hs`
                // (~4× faster than splitting Q4_0 into two m<=4 passes) with
                // higher logit precision. Under `--memory-limit-gb`, stay with
                // the smaller Q4_0 copy.
                model.draft_output = Some(if model.memory_limit.is_none() {
                    super::native::quantize_bf16_to_q8_0(ctx, &model.output)?
                } else {
                    super::native::quantize_bf16_to_q4_0(ctx, &model.output)?
                });
            }
        }

        // With the draft head chosen (a BF16 head's copy above), a mainline-layout
        // DSpark drafter measures whether one GEMV of it may unembed all draft slots.
        if let Some(d) = model.dspark.as_mut() {
            let head = model.draft_output.as_ref().map_or(&model.output, |(q, _)| q);
            match d.measure_batched_unembed(ctx, head)? {
                Some(0) => eprintln!(
                    "inkling2 dspark: unembedding the draft slots one at a time: a GEMV of \
                     several rows of the {} draft head rounds differently on this GPU, or \
                     the measurement could not run",
                    head.ty.name()
                ),
                Some(n) => eprintln!(
                    "inkling2 dspark: unembedding the draft slots in GEMVs of up to {n} rows \
                     of the {} draft head",
                    head.ty.name()
                ),
                None => {}
            }
        }

        // Load optional ANE prefill projections for the 24 physical layers
        // (reused across all 48 visits), respecting `--memory-limit-gb` across
        // total ANE resident memory (Vulkan surfaces + non-Vulkan kernel HWX
        // segments and replay snapshots) so tight-memory loads preserve scratch
        // and KV-cache headroom.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        {
            use super::policy::{AneBudget, LoadMemory};
            let budget = model.memory_limit.map_or(AneBudget::Load(None), |limit| {
                LoadMemory {
                    limit,
                    used: (ctx.current_allocated() + model.ane_non_vulkan_bytes())
                        as u64,
                    recurrent: model.recurrent_bytes() as u64,
                    checkpoints: checkpoints as u64,
                    bytes_per_token: model.bytes_per_token() as u64,
                    streaming: stream_store
                        .as_ref()
                        .map(|s| (s.total_expert_bytes(), s.min_slab_bytes())),
                }
                .ane_budget(ane_auto)
            });
            match budget {
                AneBudget::Skip => eprintln!(
                    "inkling2 ane: skipped: under SSD expert streaming it would leave \
                     fewer than 75% of the routed experts resident; set \
                     LILY_ANE_PREFILL to force"
                ),
                AneBudget::Load(max_ane_bytes) => {
                    model.ane = match super::ane_prefill::Inkling2AnePrefill::maybe_load(
                        ctx,
                        &model.cfg,
                        &model.layers,
                        max_ane_bytes,
                    ) {
                        Ok(a) => a,
                        Err(e) => {
                            eprintln!(
                                "inkling2 ane: initialization failed ({e:#}); falling back to GPU prefill"
                            );
                            None
                        }
                    };
                }
            }
        }

        if let Some(store) = stream_store {
            let resident =
                (ctx.current_allocated() + model.ane_non_vulkan_bytes()) as u64;
            let slab = SlabPlan {
                explicit_slots,
                limit: model.memory_limit,
                resident,
                full_rows: model.prefill_rows,
                max_seq: options.session_context.map(|s| s.max_seq),
            };
            let slots = slab.slots(
                &store,
                &mut model,
                |m, rows| {
                    plan::scratch_bytes(ctx, ctx.current_allocated(), || {
                        m.new_scratch(ctx, rows)
                    })
                },
                |m, tokens| m.session_peak(capacity_cap(tokens), checkpoints),
            )?;
            let cache = ExpertCacheBuilder::from_options(path, options).build_fused(
                ctx,
                store,
                model.memory_limit,
                model.cfg.n_expert_used,
                &slots,
                "inkling2",
            )?;
            model.attach_expert_cache(cache)?;
        }

        // Fit prompt chunk size and max context under `--memory-limit-gb`,
        // accounting for both Vulkan allocations and non-Vulkan ANE kernel RAM.
        if let Some(limit) = model.memory_limit {
            let start_rows = model.prefill_rows;
            let fit_for_model = |m: &Inkling2Model| -> Result<(usize, u64, usize)> {
                let before = ctx.current_allocated();
                let resident = (before + m.ane_non_vulkan_bytes()) as u64;
                select_prefill_rows_for_limit(
                    start_rows,
                    limit,
                    |rows| {
                        let scratch = plan::scratch_bytes(ctx, before, || {
                            m.new_scratch(ctx, rows)
                        })?;
                        Ok(resident + scratch)
                    },
                    |allocated| m.fit_context(limit, allocated, checkpoints),
                )
            };
            let (rows, allocated, ctx_len) = match fit_for_model(&model) {
                Ok(fit) => fit,
                #[cfg(target_os = "linux")]
                Err(e) if ane_auto && model.ane.is_some() => {
                    eprintln!(
                        "inkling2 ane: dropping auto-enabled ANE programs ({e:#}) and retrying fit on GPU"
                    );
                    model.ane = None;
                    fit_for_model(&model)?
                }
                Err(e) => return Err(e),
            };
            model.prefill_rows = rows;
            model.fitted_context = Some(ctx_len);
            model.acquire_reserve =
                Some(model.session_peak(capacity_cap(ctx_len), checkpoints));
            let ane = model.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "inkling2: --memory-limit-gb {:.1} ({:.2} GB) leaves {:.2} GB after {:.2} GB weights+scratch{ane_note}: \
                 up to {ctx_len} tokens ({checkpoints} snapshots), prompt runs of {rows} rows",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated) as f64 / 1e9,
                allocated as f64 / 1e9,
            );
        }

        Ok(model)
    }

    fn max_position_embeddings(&self) -> usize {
        self.fitted_context.unwrap_or(self.cfg.context_length.min(MAX_SEQ))
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        vec![self.cfg.eos, self.cfg.pad]
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_unpadded
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Inkling2State> {
        Inkling2Model::new_state(self, ctx, capacity)
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _capacity_tokens: usize,
    ) -> Result<Scratch> {
        self.new_scratch(ctx, self.prefill_rows)
    }

    fn prepare_step_inputs(
        &self,
        _state: &mut Inkling2State,
        scratch: &Scratch,
        token: u32,
    ) -> Result<()> {
        check_tokens(&[token], self.cfg.vocab_unpadded)?;
        scratch.stage_tokens(&[token])
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Inkling2State,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        let cp = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        cp.set_short();
        let tok_in = scratch.next_token.view(slot_in, &[1])?;
        let ids_override = self.tok_embd_paged.is_none().then_some(&tok_in);
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let res = (|| -> Result<EncodedPass<'a>> {
            self.encode_forward_rows_dyn_with_aux(
                ctx,
                &cp,
                state,
                scratch,
                1,
                ids_override,
                false,
                true,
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
            cp.memory_barrier()?;
            let out = scratch.next_token.view(slot_out, &[1])?;
            sample_f32(
                ctx,
                &cp,
                &scratch.logits,
                &scratch.sampler,
                draw.params,
                draw.step,
                &out,
            )?;
            cp.end()
        })();
        res
    }
}

impl Inkling2Model {
    /// Floats in the widest short-conv history (`sconv_rollback`'s grid).
    fn sconv_max_hist_floats(&self) -> usize {
        let widest = (0..self.cfg.n_phys)
            .map(|p| self.cfg.kv_width(p))
            .max()
            .unwrap_or(self.cfg.hidden);
        self.cfg.hidden.max(widest) * (self.cfg.sconv_l_cache - 1)
    }

    /// Encodes the rollback of every short-conv history of `state` to the
    /// trace window from verify row `kept - 1` (of `rows`) on, the GPU's
    /// copy of [`super::model::host_rollback`]. `rb_table`
    /// was written for this state by the verify this finishes. Ends with a
    /// barrier, so nothing later in `cp` can see a history half restored.
    fn encode_sconv_rollback(
        &self,
        ctx: &MetalContext,
        cp: &crate::metal::ComputePass<'_>,
        state: &Inkling2State,
        vs: &super::model::VerifyScratch,
        rows: usize,
        kept: usize,
    ) -> Result<()> {
        ensure!((1..=rows).contains(&kept), "kept {kept} of {rows} verify rows");
        vs.rb_kept.write_bytes(bytemuck::cast_slice(&[0, u32::try_from(kept)?]))?;
        crate::kernels::inkling2::sconv_rollback(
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
        state: &mut Inkling2State,
        vs: &super::model::VerifyScratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::Proposals;

        // Looped grouped MoE with BQ=8 Split-K has a flatter marginal cost
        // (`VerifyCost::INKLING`) unless tuned or set by `LILY_VERIFY_COST`.
        let gate = super::policy::proposal_gate(
            crate::dflash2::draft_gate_env(),
            super::policy::verify_cost_env(),
            self.dflash2.as_deref().and_then(|d| d.verify_cost),
        );
        Proposals::new(&vs.dflash2_tokens, &vs.dflash2_probs).stage(
            limit,
            gate,
            &mut state.last_dflash2_drafts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_verify_body(
        &self,
        ctx: &MetalContext,
        cp: &crate::metal::ComputePass<'_>,
        state: &Inkling2State,
        scratch: &Scratch,
        vs: &super::model::VerifyScratch,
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
        self.encode_forward_rows_dyn_with_aux(
            ctx,
            cp,
            state,
            scratch,
            rows,
            None,
            false,
            true,
            self.dspark.is_some(),
            true,
            pos_gpu,
            df_aux,
        )?;
        cp.memory_barrier()?;
        let vocab = self.cfg.vocab_unpadded;
        if params.is_greedy() && !params.uses_penalties() {
            crate::kernels::inkling2::argmax_rows(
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
                        &scratch.sampler,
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
                        &scratch.sampler,
                        params,
                        crate::metal::Param::Gpu(sb, so),
                        &out,
                    )?;
                } else {
                    sample_f32(
                        ctx,
                        cp,
                        &row_logits,
                        &scratch.sampler,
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
                crate::metal::Param::Gpu(b, o)
            } else {
                crate::metal::Param::U32(pos_est as u32)
            };
            cp.memory_barrier()?;
            crate::kernels::inkling2::spec_accept_dyn(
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
            crate::kernels::inkling2::sconv_rollback(
                ctx,
                cp,
                &vs.spec_meta,
                &vs.rb_table,
                rows,
                self.cfg.sconv_l_cache - 1,
                n_entries,
                max_hist_floats,
            )?;
            crate::kernels::inkling2::embed(
                ctx,
                cp,
                &anchor_tok,
                &self.tok_embd,
                &anchor_embd,
                1,
            )?;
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
            crate::kernels::inkling2::rms_norm(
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

/// Driver/allocator safety margin reserved when deciding whether a checkpoint
/// fits resident without SSD expert streaming.
const RESIDENT_SAFETY_MARGIN: u64 = 128 << 20;

/// Post-diet resident memory breakdown evaluated before mapping GGUF weights
/// so `want_stream` credits BF16 controller repack, paged `token_embd`, dropped
/// `rel_table`, capped prefill scratch, and slim drafter weights/rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResidentEstimate {
    pub total_gguf_bytes: u64,
    pub repack_savings: u64,
    pub paged_embed_savings: u64,
    pub drafter_weight_bytes: u64,
    pub draft_output_bytes: u64,
    pub scratch_bytes: u64,
    pub session_bytes: u64,
    pub safety_margin_bytes: u64,
}

impl ResidentEstimate {
    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_gguf_bytes
            .saturating_sub(self.repack_savings)
            .saturating_sub(self.paged_embed_savings)
            .saturating_add(self.drafter_weight_bytes)
            .saturating_add(self.draft_output_bytes)
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.session_bytes)
            .saturating_add(self.safety_margin_bytes)
    }

    pub(crate) fn should_stream(&self, limit: u64) -> bool {
        self.total_bytes() > limit
    }
}

fn is_out_of_device_memory(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        let msg = cause.to_string();
        msg.contains("ERROR_OUT_OF_DEVICE_MEMORY")
            || msg.contains("ERROR_OUT_OF_HOST_MEMORY")
            || msg.contains("failed to allocate")
    })
}

fn select_prefill_rows_for_limit<FProbe, FFit>(
    start_rows: usize,
    limit: u64,
    mut probe_allocated: FProbe,
    mut fit_context: FFit,
) -> Result<(usize, u64, usize)>
where
    FProbe: FnMut(usize) -> Result<u64>,
    FFit: FnMut(u64) -> Result<usize>,
{
    let mut last_oom = None;
    let widths = [1024, 512, 256, 128, 64, 32].into_iter().filter(|&r| r <= start_rows);
    let chosen = PrefillPolicy::FirstFit(8192).select(widths, |rows| {
        let allocated = match probe_allocated(rows) {
            Ok(bytes) => bytes,
            Err(err) if is_out_of_device_memory(&err) => {
                last_oom = Some(err);
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        Ok(fit_context(allocated).ok().map(|context| (allocated, context)))
    })?;
    if let Some(fit) = chosen {
        return Ok((fit.rows, fit.allocated, fit.context));
    }
    if let Some(err) = last_oom {
        return Err(err.context(format!(
            "inkling2: weights and scratch exceed --memory-limit-gb {:.1}",
            limit as f64 / (1u64 << 30) as f64
        )));
    }
    anyhow::bail!(
        "inkling2: weights and scratch exceed --memory-limit-gb {:.1}",
        limit as f64 / (1u64 << 30) as f64
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_prefill_rows_steps_down_on_out_of_device_memory() {
        let mut tried = Vec::new();
        let (rows, alloc, ctx_len) = select_prefill_rows_for_limit(
            1024,
            24u64 << 30,
            |r| {
                tried.push(r);
                if r > 256 {
                    anyhow::bail!(
                        "failed to allocate {r}-row scratch buffer: ERROR_OUT_OF_DEVICE_MEMORY"
                    );
                }
                Ok(20u64 << 30)
            },
            |_alloc| Ok(32768),
        )
        .expect("should step down past OOM probes to 256");
        assert_eq!(tried, vec![1024, 512, 256]);
        assert_eq!((rows, alloc, ctx_len), (256, 20u64 << 30, 32768));
    }

    #[test]
    fn select_prefill_rows_propagates_non_oom_probe_errors() {
        let err = select_prefill_rows_for_limit(
            1024,
            24u64 << 30,
            |_r| anyhow::bail!("unexpected pipeline init failure"),
            |_alloc| Ok(32768),
        )
        .expect_err("non-OOM probe error should not be swallowed");
        assert!(err.to_string().contains("unexpected pipeline init failure"));
    }

    #[test]
    fn select_prefill_rows_reports_error_when_all_candidates_oom() {
        let mut tried = Vec::new();
        let err = select_prefill_rows_for_limit(
            1024,
            20u64 << 30,
            |r| {
                tried.push(r);
                anyhow::bail!("failed to allocate buffer: ERROR_OUT_OF_DEVICE_MEMORY");
            },
            |_alloc| Ok(8192),
        )
        .expect_err("all candidates OOM should fail");
        assert_eq!(tried, vec![1024, 512, 256, 128, 64, 32]);
        assert!(format!("{err:#}").contains("ERROR_OUT_OF_DEVICE_MEMORY"));
    }

    fn inkling2_test_cfg() -> super::super::config::Config {
        use super::super::config::{ARCH_LOOP, Config, tests::base_meta};
        use crate::gguf::Value;
        let mut m = base_meta(ARCH_LOOP, 24);
        m.insert(format!("{ARCH_LOOP}.loop.start"), Value::U32(6));
        m.insert(format!("{ARCH_LOOP}.loop.end"), Value::U32(18));
        m.insert(format!("{ARCH_LOOP}.loop.count"), Value::U32(3));
        m.insert(format!("{ARCH_LOOP}.loop.gate_rank"), Value::U32(64));
        m.insert(format!("{ARCH_LOOP}.loop.varying"), Value::Bool(false));
        Config::from_metadata(&m).expect("valid Inkling2 config")
    }

    fn inkling2_dflash2_test_cfg(
        cfg: &super::super::config::Config,
    ) -> crate::dflash2::DFlash2Config {
        let json = br#"{
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "final_logit_softcapping": 30.0,
                "mask_token_id": 200056,
                "selector_rank": 256,
                "selector_softcap_mode": "after_correction",
                "selector_top_k": 16,
                "target_layer_ids": [5, 23, 41, 48]
            },
            "head_dim": 128,
            "hidden_size": 2304,
            "intermediate_size": 6912,
            "is_causal": false,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
            "num_attention_heads": 32,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000.0 },
            "sliding_window": 2048,
            "vocab_size": 201024
        }"#;
        crate::dflash2::DFlash2Config::from_json(json, cfg)
            .expect("valid Inkling2 DFlash2 config")
    }

    #[test]
    fn want_stream_exact_accounting_fits_iq2_xxs_resident_under_budget() {
        const MIB: u64 = 1 << 20;
        let limit_8_6_gib = (8.6 * (1u64 << 30) as f64) as u64;
        let limit_8_8_gib = (8.8 * (1u64 << 30) as f64) as u64;
        let cfg = inkling2_test_cfg();
        let df_cfg = inkling2_dflash2_test_cfg(&cfg);
        let df_weights = df_cfg
            .approx_weight_bytes_with_codebooks(crate::dflash2::DFlash2Pack::Q4K, true);
        let df_ring = df_cfg.ring_bytes().unwrap();

        // Real UD-IQ2_XXS GGUF (~7.96 GiB = 8151 MiB), 54 MiB BF16 controller repack,
        // 234.65 MiB paged IQ4_XS token_embd, slim DFlash2 (Q4_K + Q8_0 codebooks,
        // 2080-slot ring), and no rel_table on M4 matrix8_f16.
        let iq2_xxs_bytes = (7.96 * (1u64 << 30) as f64) as u64;
        let repack_savings = 54 * MIB;
        let paged_embed_savings = 201_024u64 * 1224;

        // Benchmark / single-session mode (checkpoints = 0) fits resident at 128 rows
        // with the 128 MiB safety margin under 8.6 GiB.
        let scratch_256 = super::super::model::estimate_scratch_bytes(
            &cfg,
            256,
            false,
            true,
            false,
            7,
            Some(&df_cfg),
        );
        let scratch_1024_with_rel = super::super::model::estimate_scratch_bytes(
            &cfg,
            1024,
            true,
            false,
            false,
            7,
            Some(&df_cfg),
        );
        assert!(
            scratch_1024_with_rel.saturating_sub(scratch_256) > 400 * MIB,
            "256-row + no rel_table should save > 400 MiB vs 1024-row + rel_table"
        );
        let scratch_128 = super::super::model::estimate_scratch_bytes(
            &cfg,
            128,
            false,
            true,
            false,
            7,
            Some(&df_cfg),
        );
        let session_0 = super::super::model::session_peak_for_cfg(
            &cfg,
            capacity_cap(2048),
            0,
        ) + df_ring;
        let est_bench = ResidentEstimate {
            total_gguf_bytes: iq2_xxs_bytes,
            repack_savings,
            paged_embed_savings,
            drafter_weight_bytes: df_weights,
            draft_output_bytes: 0,
            scratch_bytes: scratch_128,
            session_bytes: session_0,
            safety_margin_bytes: RESIDENT_SAFETY_MARGIN,
        };
        assert!(
            !est_bench.should_stream(limit_8_6_gib),
            "UD-IQ2_XXS + slim DFlash2 ({:.2} GiB) must fit resident under 8.6 GiB",
            est_bench.total_bytes() as f64 / (1u64 << 30) as f64
        );

        // Server mode with 1 checkpoint (`--checkpoints-per-session 1`
        // `--decode-checkpoint-tokens 0`) fits resident at 64-row prefill
        // under 8.8 GiB with 128 MiB margin.
        let scratch_64 = super::super::model::estimate_scratch_bytes(
            &cfg,
            64,
            false,
            true,
            false,
            7,
            Some(&df_cfg),
        );
        let session_1 = super::super::model::session_peak_for_cfg(
            &cfg,
            capacity_cap(2048),
            1,
        ) + df_ring * 2;
        let est_serve_1 = ResidentEstimate {
            scratch_bytes: scratch_64,
            session_bytes: session_1,
            ..est_bench
        };
        assert!(
            !est_serve_1.should_stream(limit_8_8_gib),
            "UD-IQ2_XXS + slim DFlash2 + 1 ckpt ({:.2} GiB) must fit resident under 8.8 GiB",
            est_serve_1.total_bytes() as f64 / (1u64 << 30) as f64
        );

        // Larger checkpoint (`UD-Q2_K_XL` ~9.14 GB = 8.51 GiB) + DFlash2 must still stream.
        let q2_k_xl_bytes = (9.14 * 1e9) as u64;
        let est_large =
            ResidentEstimate { total_gguf_bytes: q2_k_xl_bytes, ..est_serve_1 };
        assert!(
            est_large.should_stream(limit_8_8_gib),
            "UD-Q2_K_XL + DFlash2 ({:.2} GiB) should stream under 8.8 GiB",
            est_large.total_bytes() as f64 / (1u64 << 30) as f64
        );

        // Standalone DSpark (500 MiB) is accounted for and triggers streaming under 8.8 GiB.
        let est_dspark =
            ResidentEstimate { drafter_weight_bytes: 500 * MIB, ..est_serve_1 };
        assert!(
            est_dspark.should_stream(limit_8_8_gib),
            "UD-IQ2_XXS + 500 MiB DSpark ({:.2} GiB) should stream under 8.8 GiB",
            est_dspark.total_bytes() as f64 / (1u64 << 30) as f64
        );
    }
}

#[cfg(test)]
#[path = "../../tests/unit/inkling2/checkpoint.rs"]
mod checkpoint_tests;
