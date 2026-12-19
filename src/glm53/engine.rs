//! GLM 5.3 Flash supports chained MTP and DFlash2.
//! Resident base loads batch decode rows with one sampler per session.

use std::path::Path;

use anyhow::{Result, ensure};

use super::model::{
    Glm53Model, Glm53State, LayerState, Logits, MAX_DRAFTS, MAX_VERIFY_ROWS,
    PREFILL_ROWS, Scratch, VerifiedRows,
};
use crate::engine::cache::{blit_tensors, host_copy};
use crate::engine::{
    BatchRow, PrefixVisitor, RowsInFlight, RowsStepTiming, Segment, checkpoint,
    prefill, rows, scheduling,
};
use crate::engine::{
    CountsSlot, DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi,
    SnapshotApi,
};
use crate::kernels::sample::{
    SamplingParams, VerifyBarriers, VerifySampling, sample_f32,
};
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::tensor::{DType, Tensor};

/// The recurrent part of a state: KDA conv windows and states, the
/// indexer's incomplete-pool rows, and any DFlash2 sliding KV ring.
pub struct Glm53Snapshot {
    pos: usize,
    tensors: Vec<Tensor>,
    dflash2: Option<crate::dflash2::DFlash2Snapshot>,
}

fn recurrent_shapes(cfg: &super::Config) -> impl Iterator<Item = usize> + '_ {
    cfg.kinds.iter().flat_map(|kind| match kind {
        super::LayerKind::Kda => [
            3 * (cfg.kda_conv - 1) * cfg.kda_projection(),
            cfg.kda_heads * cfg.kda_dim * cfg.kda_dim,
        ],
        super::LayerKind::Dsa => [4 * cfg.indexer_dim; 2],
    })
}

fn session_size(
    cfg: &super::Config,
    capacity: usize,
    checkpoints: usize,
    draft: u64,
) -> Option<u64> {
    let c = (capacity.max(4) as u128).next_multiple_of(4);
    let recurrent = 4 * recurrent_shapes(cfg).sum::<usize>() as u128 + draft as u128;
    let dsa = cfg.kinds.iter().filter(|&&k| k == super::LayerKind::Dsa).count() as u128;
    let prefix = 2 * dsa * (c * cfg.kv_lora as u128 + c / 4 * cfg.indexer_dim as u128);
    let scores = 4 * PREFILL_ROWS as u128 * (c / 4 + 1);
    u64::try_from(
        recurrent.checked_mul(checkpoints as u128 + 1)?.checked_add(prefix + scores)?,
    )
    .ok()
}

fn read_recurrent(
    cfg: &super::Config,
    ctx: &MetalContext,
    r: &mut dyn std::io::Read,
) -> Result<Glm53Snapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let tensors = recurrent_shapes(cfg)
        .map(|n| checkpoint::read_tensor(ctx, r, n, DType::F32))
        .collect::<Result<_>>()?;
    crate::engine::expect_layout_end(r, "GLM snapshot")?;
    Ok(Glm53Snapshot { pos, tensors, dflash2: None })
}

impl SnapshotApi for Glm53Snapshot {
    fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "GLM assistant state cannot be persisted");
        Ok(checkpoint::layout(self.pos, &self.tensors))
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn bytes(&self) -> usize {
        self.tensors.iter().map(Tensor::byte_len).sum::<usize>()
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }
}

/// The tensors a snapshot holds, in a fixed order.
fn recurrent(st: &Glm53State) -> Vec<&Tensor> {
    st.layers
        .iter()
        .flat_map(|l| match l {
            LayerState::Kda { conv, s, .. } => vec![conv, s],
            LayerState::Dsa { tail_k, tail_g, .. } => vec![tail_k, tail_g],
        })
        .collect()
}

impl DecodeStateApi for Glm53State {
    type Snapshot = Glm53Snapshot;

    fn live_layout(&self) -> Result<Vec<Segment>> {
        ensure!(self.dflash2.is_none(), "GLM assistant state cannot be persisted");
        Ok(checkpoint::layout(self.pos, recurrent(self)))
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        // The final layer is the MTP head. Restore resets its cursor and
        // starts a fresh draft history, so none of its prefix is live.
        for layer in &self.layers[..self.layers.len() - 1] {
            if let LayerState::Dsa { latent, pooled, .. } = layer {
                visitor.rows(
                    latent,
                    0,
                    tokens,
                    written - tokens,
                    latent.numel() / self.capacity,
                )?;
                visitor.rows(
                    pooled,
                    0,
                    tokens / 4,
                    written / 4 - tokens / 4,
                    pooled.numel() / (self.capacity / 4),
                )?;
            }
        }
        Ok(())
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn advance(&mut self, n: usize) {
        self.pos += n;
        // A plain decode step leaves the built-in MTP head behind `self.pos`;
        // drop the cursor so a later hybrid handoff restarts MTP cleanly from
        // a fresh `mtp_min` without disabling fallback on this state.
        self.mtp_next = None;
        self.mtp_min = None;
    }

    fn reset(&mut self) -> Result<()> {
        Glm53State::reset(self);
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
            "session exceeds fitted capacity {}",
            self.max_capacity
        );
        let capacity = tokens
            .max(self.capacity.saturating_mul(2))
            .min(self.max_capacity)
            .next_multiple_of(4);
        for l in &mut self.layers {
            if let LayerState::Dsa { latent, pooled, .. } = l {
                let per_tok = latent.numel() / self.capacity;
                let per_pool = pooled.numel() / (self.capacity / 4);
                let nl = Tensor::zeros(ctx, &[capacity * per_tok], DType::F16)?;
                let np = Tensor::zeros(ctx, &[capacity / 4 * per_pool], DType::F16)?;
                host_copy(latent, &nl, self.pos * per_tok * 2);
                host_copy(pooled, &np, self.pos / 4 * per_pool * 2);
                *latent = nl;
                *pooled = np;
            }
        }
        self.pool_cap = capacity / 4 + 1;
        self.pool_scores =
            Tensor::zeros(ctx, &[PREFILL_ROWS * self.pool_cap], DType::F32)?;
        self.capacity = capacity;
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Kda { conv, s } => conv.byte_len() + s.byte_len(),
                LayerState::Dsa { latent, pooled, tail_k, tail_g } => {
                    latent.byte_len()
                        + pooled.byte_len()
                        + tail_k.byte_len()
                        + tail_g.byte_len()
                }
            })
            .sum::<usize>()
            + self.pool_scores.byte_len()
            + self.dflash2.as_ref().map_or(0, |d| d.bytes())
    }

    fn snapshot(&self, ctx: &MetalContext) -> Result<Glm53Snapshot> {
        let live = recurrent(self);
        // One allocation, a view a tensor (all f32, whole 16-byte units):
        // 68 allocations of their own cost about 5 ms (2026-11-15).
        ensure!(
            live.iter().all(|t| t.dtype() == DType::F32 && t.byte_len() % 16 == 0),
            "recurrent state of unexpected tensors"
        );
        let total: usize = live.iter().map(|t| t.numel()).sum();
        let all = Tensor::uninit(ctx, &[total], DType::F32)?;
        let mut at = 0;
        let tensors = live
            .iter()
            .map(|t| {
                let v = all.view(at, t.shape());
                at += t.numel();
                v
            })
            .collect::<Result<Vec<_>>>()?;
        // One submission for the full 143 MB recurrent state (~1 ms on
        // 2026-11-15, compared with ~10 ms for a host copy).
        blit_tensors(ctx, live.into_iter().zip(&tensors))?;
        let dflash2 = self.dflash2.as_ref().map(|d| d.snapshot(ctx)).transpose()?;
        Ok(Glm53Snapshot { pos: self.pos, tensors, dflash2 })
    }

    fn restore(&mut self, ctx: &MetalContext, snapshot: &Glm53Snapshot) -> Result<()> {
        ensure!(snapshot.pos <= self.capacity, "snapshot past the state's capacity");
        let live = recurrent(self);
        ensure!(live.len() == snapshot.tensors.len(), "snapshot of another layout");
        for (dst, src) in live.iter().zip(&snapshot.tensors) {
            ensure!(dst.byte_len() == src.byte_len(), "snapshot tensor sizes differ");
        }
        blit_tensors(ctx, snapshot.tensors.iter().zip(live))?;
        if let (Some(dst), Some(snap)) = (&mut self.dflash2, &snapshot.dflash2) {
            dst.restore(ctx, snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = snapshot.pos;
        self.spec = None;
        self.mtp_next = None;
        self.mtp_min = None;
        self.last_mtp_drafts.clear();
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        Ok(())
    }

    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        from: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= from.pos, "prefix of {tokens} from a state at {}", from.pos);
        self.ensure_capacity(ctx, tokens)?;
        for (dst, src) in self.layers.iter().zip(&from.layers) {
            if let (
                LayerState::Dsa { latent: dl, pooled: dp, .. },
                LayerState::Dsa { latent: sl, pooled: sp, .. },
            ) = (dst, src)
            {
                let per_tok = sl.numel() / from.capacity;
                let per_pool = sp.numel() / (from.capacity / 4);
                host_copy(sl, dl, tokens * per_tok * 2);
                host_copy(sp, dp, tokens / 4 * per_pool * 2);
            }
        }
        // A fork always restores the checkpoint next. Its DFlash2 rings
        // replace every row, including any the live source has since evicted.
        ensure!(
            self.dflash2.is_some() == from.dflash2.is_some(),
            "DFlash2 state mismatch between sessions"
        );
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
            if let Some(src_h) = &from.hybrid {
                h.set_mtp_valid(src_h.mtp_valid());
            }
        }
        self.spec = None;
        self.mtp_next = None;
        self.mtp_min = None;
        self.last_mtp_drafts.clear();
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        Ok(())
    }
}

impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next_token
    }

    fn logits(&self) -> &Tensor {
        &self.logits_last
    }

    fn begin_request(&self) {
        self.sampler().reset_counts();
    }
}

/// Feeds `tokens` in runs of [`PREFILL_ROWS`], drawing after the last
/// when `draw`; before committing each run, stops if `stop` says so
/// (the state then sits at a run boundary). Returns the tokens fed.
impl Glm53Model {
    fn prefill_chunks(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(!tokens.is_empty(), "empty prefill");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, PREFILL_ROWS, stop, |chunk, last| {
            scratch.stage_tokens(chunk)?;
            let logits =
                if last && draw.is_some() { Logits::Last } else { Logits::None };
            // Materialize every interruptible chunk's trailing window into the
            // DFlash2 KV ring (~1.5 ms vs ~1.3 s trunk chunk) so a cancelled
            // prefill whose committed prefix is later reused never leaves
            // unwritten holes in the ring.
            let df_tail = self
                .dflash2
                .as_ref()
                .map_or(0, |df| chunk.len().min(df.config.sliding_window));
            let df_aux = (df_tail > 0)
                .then(|| {
                    scratch
                        .dflash2
                        .as_ref()
                        .map(|dsc| (&dsc.aux_prefill, chunk.len() - df_tail, df_tail))
                })
                .flatten();
            let sampler = scratch.sampler();
            let pos_before = state.pos;
            self.run_rows_with_aux(
                ctx,
                state,
                scratch,
                chunk.len(),
                logits,
                df_aux,
                |pass| {
                    if df_tail > 0
                        && let (Some(df), Some(dst), Some(dsc)) =
                            (&self.dflash2, &state.dflash2, &scratch.dflash2)
                    {
                        df.materialize_ctx(
                            ctx,
                            pass,
                            dst,
                            dsc,
                            &dsc.aux_prefill,
                            df_tail,
                            crate::kernels::Arg::Const(df_tail),
                            pos_before + chunk.len() - df_tail,
                            0,
                            &scratch.dflash2_dequant,
                        )?;
                    }
                    if let (true, Some(d)) = (last, draw) {
                        let out = scratch.next_token.view(0, &[1])?;
                        sample_f32(
                            ctx,
                            pass,
                            &scratch.logits_last,
                            sampler,
                            d.params,
                            d.step,
                            &out,
                        )?;
                    }
                    Ok(())
                },
            )?;
            state.pos += chunk.len();
            Ok(())
        })
    }
}

/// A draft whose probability under the MTP head is below this is not
/// proposed. An empirical scheduling heuristic on the raw MTP confidence
/// (the head's softmax at temperature 1 over the whole vocabulary, before
/// the request's penalties or truncation), not a calibrated acceptance
/// probability under every sampler. A verify pass of two rows costs about
/// 37 ms against 28 for one row (M5 Max, 2026-11-14), so a draft pays when
/// it is accepted more than about 30% of the time; greedy drafts of
/// probability 0.2-0.3 were accepted 34% of the time, below 0.2 20%, from
/// 0.5 up more than half. Skipping the drafts below 0.3 (two interleaved
/// greedy runs): raw Italian 36.7 -> 38.7 tok/s, raw English 37.2 -> 37.9,
/// raw C 45.2 -> 45.8, chat prose 43.1 -> 44.0, chat code unchanged (48.1).
const DRAFT_MIN_PROB: f32 = 0.3;

/// Marginal probability floors for chained greedy drafts (`j >= 1`).
///
/// Stepping from `m = 1` to `m = 2` verify rows (`j == 0`) carries a ~24%
/// step-time jump (M5 Max: ~28 -> ~37 ms), so the first draft keeps
/// [`DRAFT_MIN_PROB`] (`0.30`). Once the verify pass already runs `m >= 2`,
/// each additional chained draft (`j >= 1`, e.g. `m = 2 -> m = 3..4`) only
/// adds ~4–7% marginal verify cost now that `Q2_K`/`IQ2_XXS` weights read
/// once for up to 8 rows, and `encode_mtp_chain` has already paid the draft
/// cost. Chained slots therefore gate on `cum_prob >= 0.12` together with a
/// per-slot floor `p >= 0.20` so low-confidence tail guesses still drop.
const CHAIN_MIN_CUM_PROB: f32 = 0.12;
const CHAIN_MIN_SLOT_PROB: f32 = 0.20;

/// Selects the kept prefix of chained MTP proposals: under stochastic
/// sampling (`T > 0`) keeps the full chain so Leviathan-Chen speculative
/// sampling retains full acceptance; under greedy decoding (when
/// `min_prob > 0.0`) gates slot `0` on `p_0 >= min_prob` and chained slots
/// `j >= 1` on `prod(p_0..=p_j) >= min_prob.min(CHAIN_MIN_CUM_PROB)` and
/// `p_j >= min_prob.min(CHAIN_MIN_SLOT_PROB)`.
pub(crate) fn filter_proposals(
    ids: &[u32],
    probs: &[f32],
    min_prob: f32,
    stochastic: bool,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut cum_prob = 1.0f32;
    let chain_cum_floor = min_prob.min(CHAIN_MIN_CUM_PROB);
    let chain_slot_floor = min_prob.min(CHAIN_MIN_SLOT_PROB);
    for (j, (&id, &p)) in ids.iter().zip(probs).enumerate() {
        if !stochastic && min_prob > 0.0 {
            cum_prob *= p;
            let keep = if j == 0 {
                cum_prob >= min_prob
            } else {
                cum_prob >= chain_cum_floor && p >= chain_slot_floor
            };
            if !keep {
                break;
            }
        }
        out.push(id);
    }
    out
}

impl Glm53Model {
    /// Collects the `limit` chained proposals written by
    /// [`Self::encode_mtp_chain`] into `scratch.mtp_io[1..=limit]` and
    /// `scratch.mtp_prob[0..limit]`, applying cumulative probability gating
    /// under greedy decoding and keeping the full chain under stochastic
    /// sampling so Leviathan-Chen retains full acceptance.
    fn collect_proposals(
        &self,
        state: &mut Glm53State,
        scratch: &Scratch,
        limit: usize,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        crate::engine::proposals::Proposals::after_anchor(
            &scratch.mtp_io,
            &scratch.mtp_prob,
        )
        .stage_chain(limit, &mut state.last_mtp_drafts, |ids, probs| {
            filter_proposals(ids, probs, self.draft_min_prob, !params.is_greedy())
        })
    }
    fn collect_dflash2_proposals(
        &self,
        state: &mut Glm53State,
        scratch: &Scratch,
        limit: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::{Proposals, VerifyCost};

        let gate = self.draft_gate.then_some(VerifyCost::DEFAULT);
        Proposals::after_anchor(&scratch.mtp_io, &scratch.mtp_prob).stage(
            limit,
            gate,
            &mut state.last_mtp_drafts,
        )
    }
}

impl crate::engine::ModelState for Glm53Model {
    type State = Glm53State;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Glm53Model {
    fn memory_limit(&self) -> Option<u64> {
        self.fit.map(|fit| fit.limit)
    }
    fn acquire_reserve(&self) -> Option<u64> {
        self.fit.map(|fit| fit.reserve)
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        let draft =
            self.dflash2.as_ref().map_or(Ok(0), |df| df.config.ring_bytes()).ok()?;
        session_size(&self.cfg, capacity, checkpoints, draft)
    }

    fn bytes_per_token(&self) -> usize {
        let dsa =
            self.cfg.kinds.iter().filter(|k| **k == super::LayerKind::Dsa).count();
        // f16 latent rows, and the trunk's f16 pooled keys per four tokens.
        dsa * self.cfg.kv_lora * 2 + (dsa - 1) * self.cfg.indexer_dim * 2 / 4
    }

    fn weight_buffers(&self) -> Vec<crate::metal::Buffer> {
        Glm53Model::weight_buffers(self)
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(PREFILL_ROWS)
    }
}

impl crate::engine::Persistence for Glm53Model {
    fn persistence_format(&self) -> Option<String> {
        self.dflash2.is_none().then(|| {
            checkpoint::tag("glm53", &self.checkpoint_id, (PREFILL_ROWS, self.mtp))
        })
    }
    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn std::io::Read,
    ) -> Result<Glm53Snapshot> {
        read_recurrent(&self.cfg, ctx, r)
    }
}

impl crate::engine::Prefill for Glm53Model {
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53State,
        scratch: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        self.prefill_chunks(ctx, state, scratch, tokens, draw, &|| false).map(drop)
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53State,
        scratch: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "GLM 5.3 Flash has no vision path");
        self.prefill_chunks(ctx, state, scratch, tokens, None, stop)
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers { tokens: &self.tokens, logits: &self.logits, draws: &self.draws }
    }

    fn sampler_at(
        &self,
        slot: usize,
    ) -> Option<&crate::kernels::sample::SamplerScratch> {
        self.session_samplers.get(slot)
    }
}

impl crate::engine::Scheduling for Glm53Model {
    fn max_batch_rows(&self) -> usize {
        // Fitted loads reserve one live session. Drafts own shared scratch.
        if self.fit.is_some() || self.mtp || self.dflash2.is_some() {
            0
        } else {
            MAX_VERIFY_ROWS.min(scheduling::DEFAULT_MAX_BATCH)
        }
    }

    fn commit_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        scratch: &mut Scratch,
        rows: &mut [BatchRow<'_, Glm53State>],
        timed: bool,
    ) -> Result<RowsInFlight<'a>> {
        rows::commit(self, ctx, scratch, rows, timed, |sc, layout| {
            let pass = self.begin(ctx)?;
            pass.set_label("decode rows");
            self.encode_rows(
                ctx,
                &pass,
                &layout,
                sc,
                &sc.tokens,
                Logits::All,
                None,
                0..self.cfg.n_trunk,
                None,
            )?;
            Ok(pass)
        })
    }

    fn finish_rows(
        &self,
        scratch: &Scratch,
        step: RowsInFlight<'_>,
    ) -> Result<(Vec<u32>, Option<RowsStepTiming>)> {
        rows::finish(scratch, step)
    }

    fn rotation_reserve(&self, max_seq: usize, checkpoints: usize) -> Option<usize> {
        if self.max_batch_rows() == 0 {
            return None;
        }
        let capacity = max_seq.max(64).checked_next_multiple_of(4)?.checked_mul(2)?;
        usize::try_from(crate::engine::memory::compressed_peak(
            self,
            capacity,
            checkpoints,
            PREFILL_ROWS,
        )?)
        .ok()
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
            || crate::kernels::sample::SamplerScratch::new(ctx, self.cfg.vocab),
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

impl crate::engine::Speculation for Glm53Model {
    /// Maximum neural drafts per step (up to [`MAX_DRAFTS`]), or `0` when
    /// disabled.
    fn max_drafts(&self) -> usize {
        if self.mtp || self.dflash2.is_some() { self.draft_depth } else { 0 }
    }

    /// Maximum verbatim `ContextCopy` drafts a single `verify` pass accepts
    /// (up to [`MAX_DRAFTS`] whenever speculation is enabled).
    fn max_copy_drafts(&self) -> usize {
        if self.mtp || self.dflash2.is_some() { MAX_DRAFTS } else { 0 }
    }

    fn supports_sampled_copy(&self) -> bool {
        self.mtp || self.dflash2.is_some()
    }

    fn self_gating_drafts(&self, state: &Glm53State, _drafts: usize) -> bool {
        state.use_dflash2() && self.draft_gate
    }

    fn observe_spec_step(
        &self,
        state: &mut Glm53State,
        max_drafts: usize,
        proposed: usize,
        accepted: usize,
        step_ms: f64,
        from_copy: bool,
    ) {
        let verified = if state.last_verified_dflash2 {
            crate::dflash2::DrafterKind::DFlash2
        } else {
            crate::dflash2::DrafterKind::Mtp
        };
        let pos = state.pos;
        if let Some(hybrid) = &mut state.hybrid {
            hybrid.observe(
                pos, verified, max_drafts, proposed, accepted, step_ms, from_copy,
            );
        }
    }

    fn reset_draft_rng(&self, state: &mut Glm53State) {
        if let Some(dst) = &state.dflash2 {
            dst.reset_rng();
        }
        if let Some(h) = &mut state.hybrid {
            h.reset_for_generation();
        }
        state.last_draft_dflash2 = state.dflash2.is_some();
        state.last_verified_dflash2 = state.dflash2.is_some();
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut Scratch,
        drafts: &[u32],
    ) -> Result<()> {
        ensure!(
            drafts.len() <= MAX_DRAFTS,
            "{} copy drafts exceed {MAX_DRAFTS}",
            drafts.len()
        );
        scratch.draft_dists.write_point_mass(drafts)?;
        scratch.copy_drafts.clear();
        scratch.copy_drafts.extend_from_slice(drafts);
        Ok(())
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53State,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        ensure!(state.pos > 0, "drafting before any token was fed");
        let limit = drafts.min(self.max_drafts());
        if limit == 0 {
            state.last_mtp_drafts.clear();
            scratch.copy_drafts.clear();
            return Ok(Vec::new());
        }
        scratch.copy_drafts.clear();
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        if use_df2 {
            let df = self
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 weights"))?;
            let dsc = scratch
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
            let dst = state
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
            let attn_len = df.config.attn_block_len(limit);
            let mut block_ids = vec![df.config.mask_token_id; attn_len];
            block_ids[0] = first;
            dsc.block_ids
                .view(0, &[attn_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids))?;
            let rng_step = dst.next_rng_step(limit);
            let pass = self.begin(ctx)?;
            self.encode_dflash2_draft(
                ctx, &pass, dst, dsc, scratch, state.pos, limit, params, rng_step,
            )?;
            pass.commit_wait()?;
            state.mtp_next = None;
            return self.collect_dflash2_proposals(state, scratch, limit);
        }
        // The last fed token's position; its stream mean is the scratch's
        // hidden row 0.
        let p = state.pos - 1;
        state.ensure_capacity(ctx, p + limit)?;
        if state.mtp_next != Some(p) {
            state.mtp_min = Some(p);
        }
        scratch.stage_mtp_token(first)?;
        self.prepare_mtp_sel(state, scratch, p, limit)?;
        let hidden = scratch.hidden.view(0, &[self.cfg.hidden])?;
        let token = scratch.mtp_io.view(0, &[1])?;
        let mtp_step0 = match &state.hybrid {
            Some(h) => h.next_mtp_rng_step(limit),
            None => step0,
        };
        let pass = self.begin(ctx)?;
        self.encode_mtp_chain(
            ctx, &pass, state, scratch, &token, &hidden, p, limit, params, mtp_step0,
        )?;
        pass.commit_wait()?;
        // Only position `p` holds an exact trunk latent; `p + 1 .. p + limit`
        // are speculative and will be overwritten by the next catch-up.
        state.mtp_next = Some(p + 1);
        self.collect_proposals(state, scratch, limit, params)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Glm53State,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        let rows = 1 + drafts.len();
        ensure!(
            rows <= MAX_VERIFY_ROWS,
            "GLM verifies at most {MAX_DRAFTS} drafts a step, got {}",
            drafts.len()
        );
        ensure!(state.spec.is_none(), "a verify pass is already pending");
        state.ensure_capacity(ctx, state.pos + rows)?;
        scratch.stage_spec_tokens(pending, drafts)?;
        if rows > 2 {
            state.save_dsa_tails(scratch);
        }
        // KDA keeps the state after row 0 aside: the rollback point if any
        // draft is rejected (partial acceptances replay rows 1..=accepted).
        let snap = (rows > 1).then_some(0);
        let mtp_match = !drafts.is_empty()
            && drafts.len() <= state.last_mtp_drafts.len()
            && drafts == &state.last_mtp_drafts[..drafts.len()];
        let copy_match = !drafts.is_empty() && drafts == scratch.copy_drafts.as_slice();
        let use_spec = !params.is_greedy() && (mtp_match || copy_match);
        scratch.copy_drafts.clear();
        let sc: &Scratch = scratch;
        let df_aux = sc.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, rows));
        self.run_step_with_aux(
            ctx,
            state,
            sc,
            &sc.spec_tokens,
            rows,
            Logits::All,
            snap,
            df_aux,
            |pass| {
                VerifySampling {
                    logits: &sc.logits,
                    tokens: &sc.spec_tokens,
                    draws: &sc.draws,
                    sampler: sc.sampler(),
                    params,
                    step0,
                    rows,
                    use_spec,
                    barriers: VerifyBarriers::AfterEachRow,
                }
                .encode(ctx, pass, |r| sc.draft_dists.slot(r))
            },
        )?;
        let (draws, done) =
            crate::generate::completed_verification(ctx, &scratch.draws, rows)?;
        state.spec = Some(VerifiedRows {
            pos: state.pos,
            rows,
            draws: draws.clone(),
            next_drafts,
            params: *params,
            step0,
            verified_dflash2: state.last_draft_dflash2,
        });
        state.pos += rows;
        // Nothing runs behind the verify pass: rollback replay and the next
        // draft chain run in finish_speculation, once `accepted` is known.
        Ok((draws, done))
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Glm53State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        let VerifiedRows {
            pos: pos0,
            rows,
            draws,
            next_drafts,
            params,
            step0,
            verified_dflash2,
        } = state
            .spec
            .take()
            .ok_or_else(|| anyhow::anyhow!("no verify pass pending"))?;
        let kept = crate::spec_control::kept_rows(accepted, rows)?;
        state.pos = pos0 + kept;
        state.last_verified_dflash2 = verified_dflash2;
        state.last_mtp_drafts.clear();
        scratch.copy_drafts.clear();
        let rollback = kept < rows;
        let need_kda_replay = rollback && accepted > 0;
        if rollback {
            // Back to the KDA state after row 0; any accepted drafts past row
            // 0 are replayed in the single pass below.
            state.take_kda_snapshots(scratch);
            if rows > 2 {
                state.restore_dsa_tails(scratch, pos0, state.pos);
            }
        }
        if params.uses_penalties() {
            scratch.sampler().uncount_rejected(&draws, kept);
        }
        let limit = if propose { next_drafts.min(self.max_drafts()) } else { 0 };
        let use_df2 = state.use_dflash2();
        state.last_draft_dflash2 = use_df2;
        let has_df2 = self.dflash2.is_some()
            && state.dflash2.is_some()
            && scratch.dflash2.is_some();
        if limit > 0 {
            if !use_df2 {
                state.ensure_capacity(ctx, pos0 + accepted + limit)?;
                if state.mtp_next != Some(pos0) {
                    state.mtp_min = Some(pos0);
                }
                self.prepare_mtp_sel(state, scratch, pos0 + accepted, limit)?;
            } else {
                let df = self.dflash2.as_ref().expect("checked");
                let dsc = scratch.dflash2.as_ref().expect("checked");
                let attn_len = df.config.attn_block_len(limit);
                let mut block_ids = vec![df.config.mask_token_id; attn_len];
                block_ids[0] = draws[accepted];
                dsc.block_ids
                    .view(0, &[attn_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids))?;
            }
        }
        if need_kda_replay || has_df2 || limit > 0 {
            let hidden = self.cfg.hidden;
            let pass = self.begin(ctx)?;
            if need_kda_replay {
                self.encode_replay_kda(ctx, &pass, state, scratch, accepted)?;
                if has_df2 || limit > 0 {
                    pass.memory_barrier()?;
                }
            }
            // Always materialize the `accepted + 1` accepted verified rows into
            // DFlash2's sliding KV ring so switching back from MTP or resuming
            // via prefix cache sees an exact ring.
            if let (Some(df), Some(dst), Some(dsc)) =
                (&self.dflash2, &state.dflash2, &scratch.dflash2)
            {
                df.materialize_ctx(
                    ctx,
                    &pass,
                    dst,
                    dsc,
                    &dsc.aux_verify,
                    kept,
                    crate::kernels::Arg::Const(kept),
                    pos0,
                    0,
                    &scratch.dflash2_dequant,
                )?;
            }
            if limit > 0 {
                if use_df2 {
                    let dst = state.dflash2.as_ref().expect("checked");
                    let dsc = scratch.dflash2.as_ref().expect("checked");
                    let rng_step = dst.next_rng_step(limit);
                    self.encode_dflash2_draft(
                        ctx,
                        &pass,
                        dst,
                        dsc,
                        scratch,
                        pos0 + kept,
                        limit,
                        &params,
                        rng_step,
                    )?;
                } else {
                    // Catch the MTP latent cache up on exact trunk rows 0..accepted
                    // (overwriting speculative latents from the previous chain),
                    // then chain `limit` proposals from row `accepted` in one pass.
                    for r in 0..accepted {
                        let token = scratch.draws.view(r, &[1])?;
                        let h = scratch.hidden.view(r * hidden, &[hidden])?;
                        self.encode_mtp_catchup(
                            ctx,
                            &pass,
                            state,
                            scratch,
                            &token,
                            &h,
                            pos0 + r,
                        )?;
                    }
                    let token0 = scratch.draws.view(accepted, &[1])?;
                    let h0 = scratch.hidden.view(accepted * hidden, &[hidden])?;
                    let mtp_step0 = match &state.hybrid {
                        Some(h) => h.next_mtp_rng_step(limit),
                        None => step0 + kept,
                    };
                    self.encode_mtp_chain(
                        ctx,
                        &pass,
                        state,
                        scratch,
                        &token0,
                        &h0,
                        pos0 + accepted,
                        limit,
                        &params,
                        mtp_step0,
                    )?;
                }
            }
            pass.commit_wait()?;
        }
        let proposals = if limit > 0 {
            if use_df2 {
                // `blk.45` MTP starts cleanly from `mtp_min = Some(pos0)` on
                // hybrid handoff, so DFlash2 skips per-step MTP catchup.
                state.mtp_next = None;
                self.collect_dflash2_proposals(state, scratch, limit)?
            } else {
                state.mtp_next = Some(pos0 + kept);
                self.collect_proposals(state, scratch, limit, &params)?
            }
        } else {
            state.mtp_next = None;
            Vec::new()
        };
        // The last fed row's stream mean becomes hidden row 0 (what the next
        // draft_initial reads).
        let hidden = self.cfg.hidden;
        if accepted > 0 {
            let row = scratch.hidden.view(accepted * hidden, &[hidden])?;
            let first = scratch.hidden.view(0, &[hidden])?;
            first.write_bytes(row.contents())?;
        }
        Ok(proposals)
    }
}

impl LanguageModel for Glm53Model {
    const MODEL_ID: &'static str = "glm-5.3-flash";

    fn gguf_stop_ids(g: &crate::gguf::Gguf) -> Result<Option<Vec<u32>>> {
        super::tokenizer::stop_ids(g).map(Some)
    }

    fn load(ctx: &MetalContext, path: &Path, options: &LoadOptions) -> Result<Self> {
        let mut model = Glm53Model::load(ctx, path)?;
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
        if let Some(df_dir) = dflash2_dir {
            let pack = crate::dflash2::resolve_dflash2_pack(
                options.memory_limit.is_some() && !ctx.matrix_units(),
            );
            let df = crate::dflash2::DFlash2Weights::load_with_pack(
                ctx, &df_dir, &model.cfg, pack,
            )?;
            ensure!(
                df.config.uses_hc_mean_capture(),
                "glm53 --dflash2 supports only bidirectional (is_causal=false) HC-mean checkpoints"
            );
            let hybrid = crate::dflash2::dflash2_hybrid_env();
            let hybrid_note = if hybrid { ", hybrid MTP fallback enabled" } else { "" };
            eprintln!(
                "glm53 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            model.draft_depth =
                options.mtp_drafts.clamp(1, df.config.max_drafts().min(MAX_DRAFTS));
            model.dflash2 = Some(Box::new(df));
            model.mtp = hybrid;
            model.build_draft_head(ctx)?;
        } else {
            model.mtp = options.mtp_drafts > 0;
            model.draft_depth = options.mtp_drafts.min(MAX_DRAFTS);
            if model.mtp {
                model.build_draft_head(ctx)?;
            }
        }
        model.draft_min_prob = DRAFT_MIN_PROB;
        model.fit = crate::engine::memory::SessionFit::for_compressed(
            ctx,
            &model,
            options,
            PREFILL_ROWS,
            MAX_VERIFY_ROWS,
        )?;
        Ok(model)
    }

    fn max_position_embeddings(&self) -> usize {
        self.fit.map_or(self.cfg.context_length, |fit| fit.context)
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        vec![self.cfg.eos, self.cfg.eot, self.cfg.eom]
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<Glm53State> {
        Glm53Model::new_state(self, ctx, capacity.max(4))
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _capacity_tokens: usize,
    ) -> Result<Scratch> {
        self.new_scratch(ctx)
    }

    fn prepare_step_inputs(
        &self,
        _state: &mut Glm53State,
        _scratch: &Scratch,
        _token: u32,
    ) -> Result<()> {
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Glm53State,
        scratch: &Scratch,
        slot_in: usize,
        slot_out: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(state.pos < state.capacity, "decode step past the state's capacity");
        let pass = self.begin(ctx)?;
        let token = scratch.next_token.view(slot_in, &[1])?;
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        self.encode_with_aux(
            ctx,
            &pass,
            state,
            scratch,
            &token,
            1,
            Logits::Last,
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
        let out = scratch.next_token.view(slot_out, &[1])?;
        sample_f32(
            ctx,
            &pass,
            &scratch.logits_last,
            scratch.sampler(),
            draw.params,
            draw.step,
            &out,
        )?;
        pass.end()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/glm53/engine.rs"]
mod tests;
