//! Shared batched DFlash2 drafting, packed multi-session verification, and
//! DFlash2-aware continuous batching for [`Qwen4ExpGraphExec`].
//!
//! Keeps all multi-request DFlash2 state, scratch, and GPU passes cleanly
//! separated from the single-session paths in `forward.rs`, `spec.rs`, and
//! `state.rs`:
//! - [`Qwen4ExpGraphExec::draft_initial_batch`] runs DFlash2's 5 layers and
//!   `lm_head` once across `2..=DEFAULT_MAX_BATCH` sessions via
//!   [`crate::dflash2_batch::run_dflash2_draft_batch`], then allocates verify
//!   rows across the batch with [`crate::dflash2_batch::apply_batched_dflash2_budget`].
//! - [`Qwen4ExpGraphExec::verify_batch`] verifies `2..=DEFAULT_MAX_BATCH`
//!   variable-length blocks in a single packed GPU pass (up to 16 rows), using
//!   deferred GDN commit capture per block and one shared
//!   [`DFlash2Weights::materialize_ctx_rows`] call across all packed rows.
//! - [`Qwen4ExpGraphExec::finish_verify_block`] commits each block's exact
//!   accepted GDN/conv prefix, advances `state.pos`, and rolls back rejected
//!   sampler penalty counts.
//! - [`Qwen4ExpGraphExec::encode_batch_runs_dflash2`] keeps every session's
//!   DFlash2 sliding KV ring synchronized during plain batched decode steps so
//!   transitions between plain batching, packed verify, and solo speculation
//!   never see stale context.

use super::state::{HcScratch, PleScratch, PrefillScratch, QsaScratch};
use super::*;
use crate::dflash2::VerifyCost;
use crate::dflash2_batch::{
    DFlash2BatchProposal, DFlash2BatchRequest, DFlash2BatchScratch,
    apply_batched_dflash2_budget, batch_verify_cost, run_dflash2_draft_batch,
};
use crate::engine::{DraftRequest, VerifyBlock};
use crate::kernels::sample::samples;

/// Per-block metadata captured during [`Qwen4ExpGraphExec::verify_batch`] and
/// consumed by [`Qwen4ExpGraphExec::finish_verify_block`].
pub(crate) struct PendingVerifyBlock {
    offset: usize,
    len: usize,
    pos0: usize,
    hist_before: Option<[u32; 2]>,
    tokens: Vec<u32>,
}

/// Maximum total packed rows supported by Qwen4 multi-request verification
/// (`B = 4..8` sessions with wide DFlash2/copy draft blocks).
pub(crate) const BATCH_VERIFY_MAX_ROWS: usize =
    crate::env_tuning::BATCH_VERIFY_MAX_ROWS_DEFAULT;

#[inline]
fn batch_verify_max_rows_env() -> usize {
    crate::env_tuning::knobs().batch_verify_max_rows
}

/// Reusable GPU scratch for Qwen4 batched DFlash2 drafting and packed
/// multi-session verification (`2..=DEFAULT_MAX_BATCH` sessions, up to
/// [`BATCH_VERIFY_MAX_ROWS`] total packed rows).
///
/// `verify_prefill` starts sized for `verify_max_drafts + 1` (`<= 16`) rows
/// and grows lazily on the first wide (`> 16` rows) batch verify so single-
/// stream `m = 1..=16` uses zero extra scratch. `verify_logits` stays bounded
/// to `<= 16` rows and wide passes chunk the F32 LM-head projection.
pub(super) struct Qwen4BatchDraftScratch {
    max_verify_rows: usize,
    df_batch: DFlash2BatchScratch,
    slot_dists: Vec<DraftDists>,
    verify_prefill: Option<PrefillScratch>,
    verify_ids: Tensor,
    verify_logits: Tensor,
    verify_draws: Tensor,
    #[cfg(target_os = "linux")]
    commit_ptrs: Tensor,
    #[cfg(target_os = "linux")]
    conv_ptrs: Tensor,
    pending_blocks: Vec<PendingVerifyBlock>,
}

impl Qwen4BatchDraftScratch {
    pub(crate) fn new(ctx: &MetalContext, exec: &Qwen4ExpGraphExec) -> Result<Self> {
        let df = exec
            .dflash2
            .as_ref()
            .context("Qwen4BatchDraftScratch requires DFlash2 weights")?;
        let max_batch = exec.max_batch_rows().min(scheduling::DEFAULT_MAX_BATCH);
        ensure!(max_batch >= 2, "Qwen4BatchDraftScratch requires max_batch >= 2");
        let base_verify_rows = (exec.verify_max_drafts + 1).max(max_batch);
        let max_verify_rows = if cfg!(target_os = "linux") {
            let wide_cap = max_batch.saturating_mul(exec.max_verify_block_drafts() + 1);
            wide_cap.min(batch_verify_max_rows_env()).max(base_verify_rows)
        } else {
            base_verify_rows
        };
        let logits_rows = max_verify_rows.clamp(1, skinny::DENSE_SMALLM_THRESHOLD);
        let narrow = (df.config.vocab_size == QWEN38_VOCAB)
            .then_some((DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM));
        let use_strided_narrow = exec.lm_head.gguf().is_some();
        let df_batch = DFlash2BatchScratch::new_with_max_pred(
            ctx,
            &df.config,
            max_batch,
            max_batch_pred_rows(
                exec.single_pass_batch_draft(),
                max_batch,
                exec.max_drafts().min(df.config.max_drafts()),
            ),
            narrow,
            use_strided_narrow,
        )?;
        let slot_dists = (0..max_batch)
            .map(|_| DraftDists::new(ctx, df.config.max_drafts()))
            .collect::<Result<Vec<_>>>()?;
        let verify_prefill = PrefillScratch::new(
            ctx,
            &exec.cfg,
            base_verify_rows,
            MAX_SEQ,
            exec.ple_table(),
            false,
            exec.kv_format,
            false,
            None,
            None,
        )?;
        let verify_ids = Tensor::zeros(ctx, &[max_verify_rows], DType::U32)?;
        let verify_logits =
            Tensor::zeros(ctx, &[logits_rows, exec.cfg.vocab_size], DType::F32)?;
        let verify_draws = Tensor::zeros(ctx, &[max_verify_rows], DType::U32)?;
        #[cfg(target_os = "linux")]
        let gdn_layers =
            exec.layers.iter().filter(|l| matches!(l.mixer, MixerW::Gdn(_))).count();
        #[cfg(target_os = "linux")]
        let commit_ptrs = Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?;
        #[cfg(target_os = "linux")]
        let conv_ptrs = Tensor::zeros(ctx, &[(gdn_layers * 6).max(6)], DType::U32)?;
        Ok(Self {
            max_verify_rows,
            df_batch,
            slot_dists,
            verify_prefill: Some(verify_prefill),
            verify_ids,
            verify_logits,
            verify_draws,
            #[cfg(target_os = "linux")]
            commit_ptrs,
            #[cfg(target_os = "linux")]
            conv_ptrs,
            pending_blocks: Vec::with_capacity(max_batch),
        })
    }

    fn ensure_verify_prefill(
        &mut self,
        ctx: &MetalContext,
        exec: &Qwen4ExpGraphExec,
        needed: usize,
    ) -> Result<&PrefillScratch> {
        let have = self.verify_prefill.as_ref().map_or(0, |p| p.m);
        if have < needed {
            let target =
                needed.next_power_of_two().min(self.max_verify_rows).max(needed);
            // Drop the smaller scratch first so peak VRAM never doubles.
            self.verify_prefill = None;
            self.verify_prefill = Some(PrefillScratch::new(
                ctx,
                &exec.cfg,
                target,
                MAX_SEQ,
                exec.ple_table(),
                false,
                exec.kv_format,
                false,
                None,
                None,
            )?);
        }
        self.verify_prefill
            .as_ref()
            .context("Qwen4BatchDraftScratch missing verify_prefill")
    }
}

/// Measured relative step-cost cliff when crossing from `n <= 16`
/// (`skinny_cmat`, `moe_smallm`, 1x `lm_head`) to `n = 17..=64` (2x `lm_head`,
/// dense NAX 32-row tile, sorted MoE) on M5 Ultra, plus the sublinear
/// wide-regime marginal slope ratio reflecting expert-overlap saturation
/// (`m = 20..=64`).
#[cfg_attr(not(test), allow(dead_code))]
const DEFAULT_WIDE_VERIFY_CLIFF: f32 = crate::env_tuning::WIDE_VERIFY_CLIFF_DEFAULT;
const WIDE_VERIFY_MARGINAL_RATIO: f32 = 0.45;

/// Measured single-pass (`n <= 16`) marginal verify cost for resident GGUF
/// NAX batches (`qg_cmat_q8_0` + `hc_read_fast_q8_0` + `lm_head` stay flat
/// across `m = 9..=16`, while chunked `down2` MoE adds ~3-4% per row over a
/// `c=4` plain batch). Using solo `VerifyCost::DEFAULT` (`0.16`) over-pruned
/// `c=4` batches down to ~2.1 drafts/req even at 95%+ acceptance.
pub(crate) const GGUF_BATCH_VERIFY_COST: VerifyCost =
    VerifyCost { first: 1.04, marginal: 0.04 };

/// Computes `(effective_spare, per_req_draft_cap)` for GGUF batched DFlash2
/// drafting (`2..=DEFAULT_MAX_BATCH` sessions).
///
/// On GGUF NAX, `n = 16` (`GEMV_MAX_ROWS_CMAT`) is the exact single-pass
/// ceiling of `qg_cmat_q8_0`, `hc_read_fast_q8_0`, and `lm_head`; crossing
/// `16 -> 17..32` doubles all dense/HC/`lm_head` passes (+14 ms/step) and
/// regresses `c=4` throughput. Bounding neural batched verify to `n <= 16`
/// and capping each request's DFlash2 `lm_head` draft pass to `effective_spare`
/// (with `ceil(effective_spare / active_count)` per request) eliminates wasted
/// `lm_head` reads in `run_dflash2_draft_batch` while keeping full 7-draft
/// depth at `c <= 2` (`16` rows) and optimal 3-draft depth at `c = 4` (`16`
/// rows).
/// `committed_rows` includes both `batch_width` base rows and any copy/preserved
/// draft rows already reserved by `packed_step` before neural drafting runs, so
/// mixed copy + neural batches stay strictly inside `n <= 16`.
pub(crate) fn gguf_batch_draft_plan(
    total_spare: usize,
    committed_rows: usize,
    active_count: usize,
) -> (usize, usize) {
    let narrow_spare =
        crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT.saturating_sub(committed_rows);
    let effective_spare = total_spare.min(narrow_spare);
    if effective_spare == 0 || active_count == 0 {
        return (0, 0);
    }
    let per_req_cap = effective_spare.div_ceil(active_count);
    (effective_spare, per_req_cap)
}

/// The most `lm_head` rows one [`Qwen4ExpGraphExec::draft_initial_batch`] pass
/// asks for. Under [`gguf_batch_draft_plan`] (`single_pass`), `a` active
/// requests share at most `16 - a` spare rows and rounding the share up adds
/// at most `a - 1`, so the pass stays below `GEMV_MAX_ROWS_CMAT`. Otherwise
/// every request may draft `max_drafts`.
pub(crate) fn max_batch_pred_rows(
    single_pass: bool,
    max_batch: usize,
    max_drafts: usize,
) -> usize {
    let all = max_batch.saturating_mul(max_drafts).max(1);
    if single_pass {
        all.min(crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT)
    } else {
        all
    }
}

#[inline]
fn wide_verify_cliff_env() -> f32 {
    crate::env_tuning::knobs().wide_verify_cliff
}

/// Two-regime batched verify budget selector comparing the best narrow
/// allocation (`total_rows <= 16`) against the best wide allocation
/// (`total_rows = 17..=64`) under the measured `n = 16 -> 17` step-cost cliff
/// and flattened sublinear wide marginal slope. Low-acceptance batches stay
/// cleanly at `n <= 16` without paying the cliff for weak tail drafts, while
/// high-acceptance batches cross into `n = 17..=64` whenever expected
/// tokens/cost strictly improves.
pub(crate) fn select_wide_verify_budget(
    proposals: &[DFlash2BatchProposal],
    caps: &[usize],
    total_spare: usize,
    batch_width: usize,
    gate: Option<VerifyCost>,
    wide_cliff: f32,
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let narrow_spare = skinny::DENSE_SMALLM_THRESHOLD.saturating_sub(batch_width);
    let Some(cost) = gate else {
        return apply_batched_dflash2_budget(
            proposals,
            caps,
            total_spare,
            batch_width,
            None,
        );
    };
    if total_spare <= narrow_spare || wide_cliff <= 0.0 {
        return apply_batched_dflash2_budget(
            proposals,
            caps,
            total_spare,
            batch_width,
            Some(cost),
        );
    }

    let (narrow_tokens, narrow_alloc) = apply_batched_dflash2_budget(
        proposals,
        caps,
        narrow_spare,
        batch_width,
        Some(cost),
    );
    let n_reqs = proposals.len().min(caps.len());
    let cost_width = batch_width.max(proposals.len()).max(1);
    let scaled = batch_verify_cost(cost, cost_width);
    const CAL: f32 = 0.85;

    let narrow_cost = |extra: usize| -> f32 {
        if extra == 0 {
            1.0
        } else {
            scaled.first + scaled.marginal * ((extra - 1) as f32)
        }
    };
    let mut narrow_exp = cost_width as f32;
    let mut narrow_used = 0usize;
    for r in 0..n_reqs {
        let mut cum = 1.0f32;
        let k = narrow_alloc[r].min(caps[r]).min(proposals[r].probs.len());
        narrow_used += k;
        for &raw in &proposals[r].probs[..k] {
            let p = if raw.is_finite() { raw.clamp(0.0, 1.0) } else { 0.0 };
            cum *= p * CAL;
            narrow_exp += cum;
        }
    }
    let narrow_rate = narrow_exp / narrow_cost(narrow_used);

    // Greedily explore the wide regime (`used > narrow_spare`), charging the
    // `n = 16 -> 17` step cliff once upon crossing `narrow_spare` and using the
    // sublinear wide marginal slope for additional rows.
    let base_at_16 = narrow_cost(narrow_spare);
    let wide_marginal = scaled.marginal * WIDE_VERIFY_MARGINAL_RATIO;
    let mut alloc = vec![0usize; n_reqs];
    let mut cum_p = vec![1.0f32; n_reqs];
    let mut total_exp = cost_width as f32;
    let mut used = 0usize;
    let mut best_wide_rate = narrow_rate;
    let mut best_wide_alloc: Option<Vec<usize>> = None;

    while used < total_spare {
        let mut best: Option<(usize, f32)> = None;
        for r in 0..n_reqs {
            let k = alloc[r];
            if k >= caps[r] || k >= proposals[r].probs.len() {
                continue;
            }
            let raw = proposals[r].probs[k];
            let p = if raw.is_finite() { raw.clamp(0.0, 1.0) } else { 0.0 };
            let next_p = cum_p[r] * p * CAL;
            if next_p <= 0.0 {
                continue;
            }
            if best.is_none_or(|(_, bp)| next_p > bp) {
                best = Some((r, next_p));
            }
        }
        let Some((r, gain)) = best else { break };
        alloc[r] += 1;
        cum_p[r] = gain;
        total_exp += gain;
        used += 1;
        if used > narrow_spare {
            let c_wide = base_at_16
                + wide_cliff
                + wide_marginal * ((used - narrow_spare) as f32);
            let rate = total_exp / c_wide;
            if rate > best_wide_rate {
                best_wide_rate = rate;
                best_wide_alloc = Some(alloc.clone());
            }
        }
    }

    if let Some(mut wide_alloc) = best_wide_alloc {
        wide_alloc.resize(proposals.len(), 0);
        let tokens = proposals
            .iter()
            .zip(wide_alloc.iter())
            .map(|(p, &k)| p.tokens[..k.min(p.tokens.len())].to_vec())
            .collect();
        (tokens, wide_alloc)
    } else {
        (narrow_tokens, narrow_alloc)
    }
}

#[inline]
fn batch_dflash2_enabled() -> bool {
    crate::env_tuning::knobs().batch_dflash2
}

fn slice_rows(t: &Tensor, offset: usize, len: usize) -> Result<Tensor> {
    let shape = t.shape();
    ensure!(
        !shape.is_empty() && offset + len <= shape[0],
        "row slice {offset}..{} out of bounds for shape {shape:?}",
        offset + len
    );
    let row_elems: usize = shape[1..].iter().product();
    let mut new_shape = shape.to_vec();
    new_shape[0] = len;
    t.view(offset * row_elems, &new_shape)
}

fn slice_prefill_for_attn(
    ps: &PrefillScratch,
    offset: usize,
    len: usize,
    verify: bool,
) -> Result<PrefillScratch> {
    Ok(PrefillScratch {
        verify,
        m: len,
        ids: slice_rows(&ps.ids, offset, len)?,
        x: slice_rows(&ps.x, offset, len)?,
        hyper: slice_rows(&ps.hyper, offset, len)?,
        hc: HcScratch {
            hn: slice_rows(&ps.hc.hn, offset, len)?,
            down: slice_rows(&ps.hc.down, offset, len)?,
            act: slice_rows(&ps.hc.act, offset, len)?,
            up: slice_rows(&ps.hc.up, offset, len)?,
            mixed: slice_rows(&ps.hc.mixed, offset, len)?,
            inj: slice_rows(&ps.hc.inj, offset, len)?,
            inv_rms: slice_rows(&ps.hc.inv_rms, offset, len)?,
        },
        branch_out: slice_rows(&ps.branch_out, offset, len)?,
        mlp_gate: slice_rows(&ps.mlp_gate, offset, len)?,
        mlp_up: slice_rows(&ps.mlp_up, offset, len)?,
        mlp_act: slice_rows(&ps.mlp_act, offset, len)?,
        qkv: slice_rows(&ps.qkv, offset, len)?,
        qkv_conv: slice_rows(&ps.qkv_conv, offset, len)?,
        z: slice_rows(&ps.z, offset, len)?,
        a: slice_rows(&ps.a, offset, len)?,
        b: slice_rows(&ps.b, offset, len)?,
        gdn_out: slice_rows(&ps.gdn_out, offset, len)?,
        gdn_gated: slice_rows(&ps.gdn_gated, offset, len)?,
        gdn_stage: super::state::GdnStageScratch {
            qk_norm: slice_rows(&ps.gdn_stage.qk_norm, offset, len)?,
            decay: slice_rows(&ps.gdn_stage.decay, offset, len)?,
            beta: slice_rows(&ps.gdn_stage.beta, offset, len)?,
            chunk: match &ps.gdn_stage.chunk {
                Some([w, u, p, g]) => Some([
                    prefix_rows(w, len)?,
                    prefix_rows(u, len)?,
                    prefix_rows(p, len)?,
                    prefix_rows(g, len)?,
                ]),
                None => None,
            },
        },
        qg: slice_rows(&ps.qg, offset, len)?,
        q: slice_rows(&ps.q, offset, len)?,
        gate: slice_rows(&ps.gate, offset, len)?,
        k_new: slice_rows(&ps.k_new, offset, len)?,
        v_new: slice_rows(&ps.v_new, offset, len)?,
        attn_o: slice_rows(&ps.attn_o, offset, len)?,
        attn_gated: slice_rows(&ps.attn_gated, offset, len)?,
        idx_qk: slice_rows(&ps.idx_qk, offset, len)?,
        idx_q: slice_rows(&ps.idx_q, offset, len)?,
        stack: ps.stack.view(0, ps.stack.shape())?,
        moe: ps.moe.chunk(len)?,
        qsa: QsaScratch {
            scores: ps.qsa.scores.view(0, ps.qsa.scores.shape())?,
            sel: ps.qsa.sel.view(0, ps.qsa.sel.shape())?,
            n_sel: ps.qsa.n_sel.view(0, ps.qsa.n_sel.shape())?,
            partials: ps.qsa.partials.view(0, ps.qsa.partials.shape())?,
            stats: ps.qsa.stats.view(0, ps.qsa.stats.shape())?,
            route: ps.qsa.route,
        },
        ple: None,
        mtp_hyper: None,
        mtp_hidden_in: None,
        kv_staging: ps
            .kv_staging
            .as_ref()
            .map(|[k, v]| {
                Ok::<_, anyhow::Error>([k.view(0, k.shape())?, v.view(0, v.shape())?])
            })
            .transpose()?,
        #[cfg(target_os = "linux")]
        attn_rows_split: ps.attn_rows_split.view(0, ps.attn_rows_split.shape())?,
        embed: None,
        loop_prefill: None,
    })
}

impl Qwen4ExpGraphExec {
    /// Allocates [`Qwen4BatchDraftScratch`] when DFlash2 and GPU batching are
    /// both active on this executor.
    pub(super) fn new_batch_draft_scratch(
        &self,
        ctx: &MetalContext,
    ) -> Result<Option<Box<Qwen4BatchDraftScratch>>> {
        if self.dflash2.is_some() && self.max_batch_rows() >= 2 {
            Ok(Some(Box::new(Qwen4BatchDraftScratch::new(ctx, self)?)))
        } else {
            Ok(None)
        }
    }

    /// Whether batched drafting is bounded by [`gguf_batch_draft_plan`].
    fn single_pass_batch_draft(&self) -> bool {
        self.cfg.gguf_down_cols.is_some() && self.wide_verify
    }

    fn has_gdn_layers(&self) -> bool {
        self.layers.iter().any(|l| matches!(l.mixer, MixerW::Gdn(_)))
    }

    fn verify_batch_rollback_ready(&self, bs: &Qwen4ExpGraphBatchScratch) -> bool {
        if !self.has_gdn_layers() {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            bs.scratch.spec.as_ref().is_some_and(|sp| !sp.deferred_kv.is_empty())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = bs;
            false
        }
    }

    /// Total activation rows available for packed multi-session verification.
    pub(crate) fn max_verify_batch_rows(
        &self,
        bs: &Qwen4ExpGraphBatchScratch,
    ) -> usize {
        let Some(bsc) = bs.draft.as_deref() else {
            return 0;
        };
        if self.dflash2.is_none()
            || self.max_batch_rows() < 2
            || !self.verify_batch_rollback_ready(bs)
        {
            return 0;
        }
        let aux_cap = bs.scratch.dflash2.as_ref().map_or(0, |d| {
            d.aux_prefill.shape()[0].max(d.aux_verify.shape()[0]).min(d.mat_cap)
        });
        let spec_cap = bs.scratch.spec.as_ref().map_or(0, |sp| {
            #[cfg(target_os = "linux")]
            let can_grow = sp.mid.is_empty() && sp.state_before.is_empty();
            #[cfg(not(target_os = "linux"))]
            let can_grow = sp.mid.is_empty();
            if can_grow { bsc.max_verify_rows } else { sp.verify_rows }
        });
        bsc.max_verify_rows.min(aux_cap).min(spec_cap)
    }

    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        self.dflash2.as_ref().map_or(self.verify_max_drafts, |df| {
            df.config.max_drafts().min(self.verify_max_drafts)
        })
    }

    fn batch_verify_cost_gate(&self, max_n: usize) -> Option<VerifyCost> {
        let df = self.dflash2.as_deref()?;
        let enabled = if self.draft_gate_force {
            cfg!(target_os = "linux")
        } else if self.cfg.gguf_down_cols.is_none() {
            // Affine Q4/Q8 models support wide packed verify up to 64 rows
            // without losing VerifyCost pruning when per-request draft caps
            // exceed GEMV_MAX_ROWS_WIDE.
            self.draft_gate && max_n <= self.max_verify_block_drafts()
        } else if self.wide_row_invariant {
            self.draft_gate && max_n < GEMV_MAX_ROWS_WIDE
        } else {
            self.draft_gate
                && max_n < CONCURRENT_ROWS_MAX
                && (self.g16_row_invariant || self.hybrid_reduction)
        };
        let base = if self.cfg.num_experts >= 512 {
            VerifyCost::LARGE_MOE
        } else if self.single_pass_batch_draft() {
            GGUF_BATCH_VERIFY_COST
        } else {
            VerifyCost::DEFAULT
        };
        base.gate(enabled, Some(df))
    }

    /// Runs DFlash2 for `2..=DEFAULT_MAX_BATCH` concurrent Qwen4 sessions in
    /// one shared GPU pass (5 assistant layers + 1 `lm_head` read) and
    /// allocates verify rows across the batch via
    /// [`crate::spec::control::allocate_batched_dflash2_budget`].
    /// The optional (spare rows, batch width) budget includes copy-only peers.
    pub(crate) fn draft_initial_batch(
        &self,
        ctx: &MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        requests: &mut [DraftRequest<'_, Qwen4ExpGraphState>],
        budget: Option<(usize, usize)>,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if !batch_dflash2_enabled() || requests.len() < 2 {
            return Ok(None);
        }
        let Some(df) = self.dflash2.as_deref() else {
            return Ok(None);
        };
        let Some(bsc) = bs.draft.as_deref() else {
            return Ok(None);
        };
        let max_slots = self.max_batch_rows().min(scheduling::DEFAULT_MAX_BATCH);
        if requests.len() > bsc.df_batch.max_batch
            || requests.iter().any(|r| r.slot >= max_slots)
        {
            return Ok(None);
        }

        let max_drafts = self.max_drafts().min(df.config.max_drafts());
        let mut caps = Vec::with_capacity(requests.len());
        let mut active_count = 0usize;
        let mut max_n = 0usize;
        for req in requests.iter_mut() {
            ensure!(
                req.state.spec.is_none(),
                "draft_initial_batch during a pending speculative step"
            );
            #[cfg(target_os = "linux")]
            ensure!(
                req.state.deferred_gdn.is_none(),
                "draft_initial_batch while deferred GDN state is pending"
            );
            ensure!(req.state.pos > 0, "draft_initial_batch before any token was fed");
            if !req.state.use_dflash2() || req.state.dflash2.is_none() {
                return Ok(None);
            }
            req.state.draft_vocab.note(req.state.pos, &[req.first]);
            req.state.last_draft_dflash2 = true;
            let n = req
                .drafts
                .min(max_drafts)
                .min(self.context_cap.saturating_sub(req.state.pos + 1));
            caps.push(n);
            if n > 0 {
                active_count += 1;
                max_n = max_n.max(n);
            }
        }
        if active_count < 2 {
            return Ok(None);
        }

        let total_rows = self.max_verify_batch_rows(bs);
        let (raw_spare, batch_width) = match budget {
            Some((spare, width)) => {
                let bw = width.max(requests.len());
                (spare.min(total_rows.saturating_sub(bw)), bw)
            }
            None => (total_rows.saturating_sub(requests.len()), requests.len()),
        };
        let total_spare = if self.single_pass_batch_draft() {
            if raw_spare == 0 {
                return Ok(None);
            }
            let committed_rows = batch_width.max(total_rows.saturating_sub(raw_spare));
            let (eff_spare, per_req_cap) =
                gguf_batch_draft_plan(raw_spare, committed_rows, active_count);
            if eff_spare == 0 || per_req_cap == 0 {
                // Base + copy/preserved rows already fill the 16-row single-pass
                // CMAT ceiling; return empty neural proposals rather than `None`
                // so `packed_step` does not fall back to sequential solo drafting.
                return Ok(Some(vec![Vec::new(); requests.len()]));
            }
            max_n = 0;
            for c in &mut caps {
                *c = (*c).min(per_req_cap);
                max_n = max_n.max(*c);
            }
            eff_spare
        } else {
            raw_spare
        };

        let mut df_reqs = Vec::with_capacity(requests.len());
        for (req, &cap) in requests.iter().zip(&caps) {
            let dst = req
                .state
                .dflash2
                .as_ref()
                .context("missing DFlash2 state in draft_initial_batch")?;
            let wide_head =
                !self.draft_narrow || req.state.draft_vocab.wide(req.state.pos);
            df_reqs.push(DFlash2BatchRequest {
                state: dst,
                pos: req.state.pos,
                rope_delta: 0,
                first: req.first,
                drafts: cap,
                params: req.params,
                wide_head,
                dists: &bsc.slot_dists[req.slot],
            });
        }

        let proposals = run_dflash2_draft_batch(
            df,
            ctx,
            self.draft_lm_head(),
            &bsc.df_batch,
            &bsc.df_batch.dequant,
            &df_reqs,
            |pass, ids, x| self.embed_draft_rows(ctx, pass, ids, x),
        )?;

        let gate = self.batch_verify_cost_gate(max_n);
        let (tokens, _alloc) = select_wide_verify_budget(
            &proposals,
            &caps,
            total_spare,
            batch_width,
            gate,
            wide_verify_cliff_env(),
        );
        Ok(Some(tokens))
    }

    fn stage_ple_rows_batch(
        &self,
        w: &PleW,
        p: &PleScratch,
        tokens: &[u32],
        hists: &[[u32; 2]],
    ) -> Result<()> {
        let hasher = self.hasher.as_ref().context("PLE weights without hasher")?;
        let mut ids = Vec::with_capacity(tokens.len() * hasher.heads());
        for (&token, &hist) in tokens.iter().zip(hists) {
            hasher.ids(&[token], hist, &mut ids);
        }
        match &w.table {
            NgramTable::Resident(_) => p.ids.write_bytes(bytemuck::cast_slice(&ids)),
            NgramTable::Paged(table) => {
                let stage = p.stage.as_ref().context("paged table without staging")?;
                stage.fill(table, &ids)
            }
        }
    }

    fn gather_ple_batch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        w: &PleW,
        p: &PleScratch,
        rows: usize,
    ) -> Result<()> {
        let heads = self.cfg.ple.as_ref().context("PLE config missing")?.ngram_heads();
        match &w.table {
            NgramTable::Resident(table) => {
                ple::ple_gather_quant(ctx, pass, table, &p.ids, heads, &p.emb)
            }
            NgramTable::Paged(_) => {
                let stage = p.stage.as_ref().context("paged table without staging")?;
                if stage.is_gguf() {
                    let q = stage.as_qweight(rows * heads)?;
                    dequant_bf16(ctx, pass, &q, &p.emb)
                } else {
                    let staged = stage.as_table(rows * heads)?;
                    ple::ple_gather_quant(ctx, pass, &staged, &p.ids, heads, &p.emb)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_verify_batch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        hc: &HcW,
        hyper: &Tensor,
        out: &HcScratch,
        m: usize,
        dequant: &Tensor,
        prev_branch: Option<&Tensor>,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let (h, g) = (self.cfg.hidden_size, self.cfg.hc_count);
            if m > crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT
                && !self.hc_unfused
                && let Some((down, up, inject)) = hc.gguf_parts()
                && crate::kernels::qwen_gguf::hc_read_fast_supports(
                    ctx, down, up, inject, h, g,
                )
                && crate::kernels::qwen_gguf::hc_read_fast_max_rows(
                    ctx, down, up, inject, &out.hn, &out.act, h, g,
                ) == crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT
                && hyper.binding().1.is_multiple_of(16)
                && hc.norm.binding().1.is_multiple_of(16)
                && out.hn.binding().1.is_multiple_of(16)
                && prev_branch.is_none_or(|b| b.binding().1.is_multiple_of(16))
            {
                let chunk = crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT;
                for r0 in (0..m).step_by(chunk) {
                    let rc = chunk.min(m - r0);
                    let hyper_r = slice_rows(hyper, r0, rc)?;
                    let hn_r = slice_rows(&out.hn, r0, rc)?;
                    let act_r = slice_rows(&out.act, r0, rc)?;
                    let inj_r = slice_rows(&out.inj, r0, rc)?;
                    let mixed_r = slice_rows(&out.mixed, r0, rc)?;
                    let prev_r =
                        prev_branch.map(|b| slice_rows(b, r0, rc)).transpose()?;
                    crate::kernels::qwen_gguf::hc_read_fast_q8_0(
                        ctx,
                        pass,
                        &hyper_r,
                        prev_r.as_ref(),
                        &hc.norm,
                        down,
                        inject,
                        up,
                        &hn_r,
                        &act_r,
                        &inj_r,
                        &mixed_r,
                        h,
                        g,
                        self.cfg.rms_norm_eps,
                        NORM_WEIGHT_BIAS,
                        rc,
                    )?;
                }
                return pass.level_barrier(&[&out.mixed]);
            }
        }
        self.hc_read_rows_with_inject(
            ctx,
            pass,
            hc,
            hyper,
            out,
            m,
            dequant,
            prev_branch,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_branch_out_batch(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        w: &LinearWeights,
        branch_out: &Tensor,
        dequant: &Tensor,
        m: usize,
        hc_inject: Option<HcInjectTarget<'_>>,
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(hc) = hc_inject
            && !w.has_lora()
            && let Some(g) = w.gguf()
            && g.parts.len() == 1
            && crate::kernels::qwen_gguf::gemv_q8_0_hc_inject_supported(
                ctx,
                &g.parts[0],
                x,
                m,
                hc.g,
            )
        {
            crate::kernels::qwen_gguf::gemv_q8_0_hc_inject(
                ctx,
                pass,
                x,
                &g.parts[0],
                hc,
                m,
            )?;
            return Ok(true);
        }
        let _ = (m, hc_inject);
        project_mat(ctx, pass, x, w, branch_out, dequant)?;
        Ok(false)
    }

    /// Encodes a plain continuous-batching pass (`decode_rows` / `commit_rows`
    /// / `park_rows`) while also tapping and materializing every session's
    /// DFlash2 context rows so sliding KV rings never fall behind.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_batch_runs_dflash2<'c>(
        &self,
        ctx: &'c MetalContext,
        bs: &Qwen4ExpGraphBatchScratch,
        runs: Vec<(&Qwen4ExpGraphState, usize, usize)>,
        total_len: usize,
        ids: &Tensor,
        mut park: Option<u64>,
    ) -> Result<ComputePass<'c>> {
        let df = self
            .dflash2
            .as_deref()
            .context("encode_batch_runs_dflash2 without DFlash2 weights")?;
        let dsc = bs
            .scratch
            .dflash2
            .as_ref()
            .context("encode_batch_runs_dflash2 without DFlash2 scratch")?;
        #[cfg(target_os = "linux")]
        for &(state, _, _) in &runs {
            ensure!(
                state.deferred_gdn.is_none(),
                "deferred GDN state is still pending"
            );
        }
        let m = total_len;
        let prefill = bs.batch_prefill()?;
        ensure!(m > 0 && m <= prefill.m, "invalid DFlash2 batch rows {m}");
        ensure!(
            m <= dsc.aux_verify.shape()[0] && m <= dsc.mat_cap,
            "DFlash2 batch rows {m} exceed aux_verify/mat_cap"
        );
        ensure!(
            ids.dtype() == DType::U32 && ids.shape() == [m],
            "batch ids {:?} {:?} do not match {m} rows",
            ids.dtype(),
            ids.shape()
        );
        for &(state, _, len) in &runs {
            ensure!(
                state.pos + len <= state.capacity,
                "batch run {}..{} exceeds session capacity {}",
                state.pos,
                state.pos + len,
                state.capacity
            );
            ensure!(
                state.pos as i64 + state.rope_delta >= 0,
                "batch rotary position {} + {} is negative",
                state.pos,
                state.rope_delta
            );
            let dst =
                state.dflash2.as_ref().context("missing DFlash2 state in batch run")?;
            for (l, win) in df.config.layer_sliding_window.iter().enumerate() {
                if win.is_none() {
                    ensure!(
                        state.pos + len <= dst.layer_ring_slots[l],
                        "batch run {}..{} exceeds DFlash2 full-attention layer {l} capacity {}",
                        state.pos,
                        state.pos + len,
                        dst.layer_ring_slots[l]
                    );
                }
            }
            if let Some(h) = &state.hybrid {
                h.invalidate_mtp();
            }
        }

        let ps = prefill.rows(m)?;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let k_taps = df.config.target_layer_ids.len();
        let pass = begin_batched(ctx, m)?;
        pass.set_label("qwen4exp graph batch dflash2");
        #[cfg(target_os = "linux")]
        pass.set_short();

        ensure!(
            self.embed_paged.is_none(),
            "batched decode over a paged token embedding"
        );
        embed_rows(ctx, &pass, &self.embed_tokens, ids, &ps.x)?;
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let dequant = &bs.scratch.dequant;
        let fuse_epilogue = m <= GEMV_MAX_ROWS_WIDE;
        let hc_target = fuse_epilogue.then_some(HcInjectTarget {
            hyper: &ps.hyper,
            inj: &ps.hc.inj,
            g,
        });

        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(w), Some(p)) = (&layer.ple, &ps.ple) {
                if let Some(value) = park.take() {
                    bs.sync.encode_wait(&pass, value)?;
                }
                let ple_cfg = cfg.ple.as_ref().context("PLE weights without config")?;
                let wide = cfg.hc_width();
                let eps = cfg.rms_norm_eps;
                self.gather_ple_batch(ctx, &pass, w, p, m)?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &w.norm_query,
                    &p.query_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.emb, &p.query_n])?;
                project_mat(ctx, &pass, &p.emb, &w.key_proj, &p.key, dequant)?;
                project_mat(ctx, &pass, &p.emb, &w.value_proj, &p.value, dequant)?;
                pass.level_barrier(&[&p.key, &p.value])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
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
                    ctx, &pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
                )?;
                pass.level_barrier(&[&p.gated])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.gated,
                    &w.norm_conv,
                    &p.gated_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.gated_n])?;
                for &(state, offset, len) in &runs {
                    let pst =
                        state.ple.as_ref().context("PLE weights without PLE state")?;
                    for within in 0..len {
                        let r = offset + within;
                        ple::ple_conv1d_step(
                            ctx,
                            &pass,
                            &pst.conv_windows[state.conv_slot],
                            &p.gated_n.view(r * wide, &[wide])?,
                            &w.conv_w,
                            &p.gated.view(r * wide, &[wide])?,
                            &ps.hyper.view(r * wide, &[wide])?,
                            ple_cfg.ngram_size,
                        )?;
                        if within + 1 < len {
                            pass.level_barrier(&[
                                &ps.hyper,
                                &pst.conv_windows[state.conv_slot],
                            ])?;
                        }
                    }
                }
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
                false,
            )?;
            if let Some(tap) = df.config.tap_index_at_layer_entry(li) {
                pack_aux_bf16(
                    ctx,
                    &pass,
                    &ps.hc.mixed,
                    &dsc.aux_verify,
                    h,
                    k_taps,
                    tap,
                    0,
                    m,
                )?;
            }

            let mixer_injected = match &layer.mixer {
                MixerW::Gdn(w) => {
                    let c = cfg.gdn_conv_channels();
                    let heads = cfg.linear_num_value_heads;
                    let dim_v = heads * cfg.linear_value_head_dim;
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
                        dequant,
                    )?;
                    pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;
                    for &(state, offset, len) in &runs {
                        let LayerState::Gdn { state: gs, conv_windows } =
                            &state.layers[li]
                        else {
                            bail!("layer {li} state is not GDN");
                        };
                        let win = &conv_windows[state.conv_slot];
                        for within in 0..len {
                            let r = offset + within;
                            #[cfg(target_os = "linux")]
                            let fused = crate::kernels::gdn::gdn_step_conv_gated_fused(
                                ctx,
                                &pass,
                                &ps.qkv.view(r * c, &[c])?,
                                win,
                                &w.conv_w,
                                &ps.a.view(r * heads, &[heads])?,
                                &ps.b.view(r * heads, &[heads])?,
                                &w.a_log,
                                &w.dt_bias,
                                gs,
                                &ps.z.view(r * dim_v, &[dim_v])?,
                                &w.norm_w,
                                &ps.gdn_gated.view(r * dim_v, &[dim_v])?,
                                self.gdn_scale,
                                cfg.linear_num_key_heads,
                                cfg.rms_norm_eps,
                                self.gdn_gate,
                            )?;
                            #[cfg(not(target_os = "linux"))]
                            let fused = false;
                            if !fused {
                                conv1d_step(
                                    ctx,
                                    &pass,
                                    win,
                                    &ps.qkv.view(r * c, &[c])?,
                                    &w.conv_w,
                                    &ps.qkv_conv.view(r * c, &[c])?,
                                )?;
                                pass.level_barrier(&[&ps.qkv_conv, win])?;
                                gdn_step_gated_fused(
                                    ctx,
                                    &pass,
                                    &ps.qkv_conv.view(r * c, &[c])?,
                                    &ps.a.view(r * heads, &[heads])?,
                                    &ps.b.view(r * heads, &[heads])?,
                                    &w.a_log,
                                    &w.dt_bias,
                                    gs,
                                    &ps.z.view(r * dim_v, &[dim_v])?,
                                    &w.norm_w,
                                    &ps.gdn_gated.view(r * dim_v, &[dim_v])?,
                                    self.gdn_scale,
                                    cfg.linear_num_key_heads,
                                    cfg.rms_norm_eps,
                                    self.gdn_gate,
                                )?;
                            }
                            if within + 1 < len {
                                pass.level_barrier(&[&ps.gdn_gated, gs, win])?;
                            }
                        }
                    }
                    pass.level_barrier(&[&ps.gdn_gated])?;
                    self.project_branch_out_batch(
                        ctx,
                        &pass,
                        &ps.gdn_gated,
                        &w.out_proj,
                        &ps.branch_out,
                        dequant,
                        m,
                        hc_target,
                    )?
                }
                MixerW::Attn(w) => {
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
                            dequant,
                        )?;
                        project_mat(
                            ctx,
                            &pass,
                            &ps.hc.mixed,
                            &w.indexer.qk_proj,
                            &ps.idx_qk,
                            dequant,
                        )?;
                    }
                    pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;
                    for (ri, &(state, offset, len)) in runs.iter().enumerate() {
                        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                            &state.layers[li]
                        else {
                            bail!("layer {li} state is not Attn");
                        };
                        let ps_r = slice_prefill_for_attn(&ps, offset, len, false)?;
                        self.attn_batched_core(
                            ctx,
                            &pass,
                            w,
                            &ps_r,
                            k_cache,
                            v_cache,
                            idx_keys,
                            blk_keys,
                            AttnPos::host(state.pos),
                            cfg.rope_parameters.rope_theta,
                            Rope::Delta(state.rope_delta),
                        )?;
                        if ri + 1 < runs.len() {
                            pass.level_barrier(&[
                                &ps.attn_gated,
                                &ps.qsa.scores,
                                &ps.qsa.sel,
                                &ps.qsa.n_sel,
                            ])?;
                        }
                    }
                    pass.level_barrier(&[&ps.attn_gated])?;
                    self.project_branch_out_batch(
                        ctx,
                        &pass,
                        &ps.attn_gated,
                        &w.o_proj,
                        &ps.branch_out,
                        dequant,
                        m,
                        hc_target,
                    )?
                }
            };
            if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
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
            }

            self.hc_read_rows_with_inject(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                m,
                dequant,
                None,
                false,
            )?;
            let moe_injected = prefill_moe(
                ctx,
                &pass,
                &moe_dims(cfg),
                &layer.ffn.get(),
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant,
                    hc_inject: hc_target,
                },
                &ps.moe,
            )?;
            if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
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
            }
            if let Some(tap) = df.config.tap_index_at_layer_exit(li) {
                pack_aux_hc_mean_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &dsc.aux_verify,
                    h,
                    g,
                    k_taps,
                    tap,
                    0,
                    m,
                )?;
                pass.level_barrier(&[&dsc.aux_verify])?;
            }
        }

        self.hc_read_rows_with_inject(
            ctx,
            &pass,
            &self.final_mixer,
            &ps.hyper,
            &ps.hc,
            m,
            dequant,
            None,
            false,
        )?;
        let logits = bs.core.batch_logits.view(0, &[m, cfg.vocab_size])?;
        project_mat(ctx, &pass, &ps.hc.mixed, &self.lm_head, &logits, dequant)?;
        pass.level_barrier(&[&logits, &dsc.aux_verify])?;

        df.materialize_ctx_rows(
            ctx,
            &pass,
            dsc,
            &dsc.aux_verify,
            m,
            |row_idx| {
                for &(state, offset, len) in &runs {
                    if row_idx >= offset && row_idx < offset + len {
                        let dst = state
                            .dflash2
                            .as_ref()
                            .context("missing DFlash2 state for batch materialize")?;
                        return Ok((dst, state.pos + (row_idx - offset), 0));
                    }
                }
                bail!("batch materialize row index {row_idx} out of range")
            },
            dequant,
        )?;
        Ok(pass)
    }

    /// Packed multi-session verification pass over `2..=DEFAULT_MAX_BATCH`
    /// blocks (`sum(1 + drafts.len()) <= max_verify_batch_rows`).
    ///
    /// Runs every weight projection (`hc_read`, GDN/Attn projections, MoE FFN,
    /// `lm_head`, and DFlash2 context materialization) ONCE across all `n`
    /// packed rows. GDN layers with `len > 1` use deferred commit capture so
    /// [`Self::finish_verify_block`] commits each session's exact accepted
    /// prefix with zero full-state rollback copies.
    pub(crate) fn verify_batch(
        &self,
        ctx: &MetalContext,
        bs: &mut Qwen4ExpGraphBatchScratch,
        blocks: &mut [VerifyBlock<'_, Qwen4ExpGraphState>],
    ) -> Result<Vec<u32>> {
        let max_rows = self.max_verify_batch_rows(bs);
        let bsc = bs
            .draft
            .as_deref_mut()
            .context("Qwen4Exp verify_batch requires Qwen4BatchDraftScratch")?;
        let df = self
            .dflash2
            .as_deref()
            .context("Qwen4Exp verify_batch requires DFlash2 weights")?;
        let slots = self.max_batch_rows().min(scheduling::DEFAULT_MAX_BATCH);
        let n: usize = blocks.iter().map(|b| 1 + b.drafts.len()).sum();
        ensure!(
            (2..=slots).contains(&blocks.len()) && n <= max_rows,
            "cannot verify {} Qwen4 requests in {n} rows (max_rows={max_rows})",
            blocks.len()
        );

        let vocab = self.cfg.vocab_size;
        let max_block_drafts = self.max_verify_block_drafts();
        let mut last_slot = 0usize;
        let mut ids = Vec::with_capacity(n);
        let mut hists = Vec::with_capacity(n);

        bsc.pending_blocks.clear();
        let mut offset = 0usize;
        for (i, b) in blocks.iter_mut().enumerate() {
            let row = &mut b.row;
            ensure!(row.slot < slots, "invalid verification slot {}", row.slot);
            ensure!(row.state.spec.is_none(), "verify_batch while spec is pending");
            #[cfg(target_os = "linux")]
            ensure!(
                row.state.deferred_gdn.is_none(),
                "verify_batch while deferred GDN state is pending"
            );
            let len = 1 + b.drafts.len();
            ensure!(
                row.state.pos > 0
                    && row.state.capacity.saturating_sub(row.state.pos) >= len
                    && b.drafts.len() <= max_block_drafts,
                "verification block {i} (pos={}, cap={}, drafts={}) out of bounds",
                row.state.pos,
                row.state.capacity,
                b.drafts.len()
            );
            ensure!(
                row.state.pos as i64 + row.state.rope_delta >= 0,
                "verify_batch rotary position {} + {} is negative",
                row.state.pos,
                row.state.rope_delta
            );
            if let Some(dst) = &mut row.state.dflash2 {
                dst.ensure_full_capacity_for_pos(
                    ctx,
                    row.state.pos + len,
                    row.state.pos,
                )?;
            } else {
                bail!("missing DFlash2 state in verify_batch block {i}");
            }
            if let Some(h) = &row.state.hybrid {
                h.invalidate_mtp();
            }
            last_slot = last_slot.max(row.slot);

            let mut block_tokens = Vec::with_capacity(len);
            block_tokens.push(row.token);
            block_tokens.extend_from_slice(b.drafts);
            let hist_before = row.state.ple.as_ref().map(|p| p.hist);
            if let Some(mut hist) = hist_before {
                for &tok in &block_tokens {
                    hists.push(hist);
                    hist = NgramHasher::advance(hist, &[tok]);
                }
            }
            ids.extend_from_slice(&block_tokens);
            bsc.pending_blocks.push(PendingVerifyBlock {
                offset,
                len,
                pos0: row.state.pos,
                hist_before,
                tokens: block_tokens,
            });
            offset += len;
        }
        // Ensure every slot in the batch is distinct.
        for i in 0..blocks.len() {
            for j in (i + 1)..blocks.len() {
                ensure!(
                    blocks[i].row.slot != blocks[j].row.slot,
                    "duplicate verification slot {}",
                    blocks[i].row.slot
                );
            }
        }
        check_tokens(&ids, vocab)?;
        bs.core.resize_session_slots(ctx, last_slot + 1)?;

        let ids_view = bsc.verify_ids.view(0, &[n])?;
        ids_view.write_bytes(bytemuck::cast_slice(&ids))?;

        if let Some(sp) = bs.scratch.spec.as_mut()
            && n > sp.verify_rows
        {
            let target = bsc.max_verify_rows.max(n);
            sp.ensure_rows(ctx, &self.cfg, target)?;
        }
        let ps = bsc
            .ensure_verify_prefill(ctx, self, n)?
            .rows(n)?
            .for_verify(&bs.scratch)?;
        let ple_w = self.layers.iter().find_map(|l| l.ple.as_deref());
        if let (Some(w), Some(p)) = (ple_w, &ps.ple) {
            self.stage_ple_rows_batch(w, p, &ids, &hists)?;
        }

        let sp =
            bs.scratch.spec.as_ref().context("verify_batch without spec scratch")?;
        let dsc = bs
            .scratch
            .dflash2
            .as_ref()
            .context("verify_batch without DFlash2 scratch")?;
        let aux_buf = if n <= dsc.aux_verify.shape()[0] {
            &dsc.aux_verify
        } else {
            ensure!(
                n <= dsc.aux_prefill.shape()[0],
                "verify_batch rows {n} exceed aux_prefill {}",
                dsc.aux_prefill.shape()[0]
            );
            &dsc.aux_prefill
        };
        let dequant = &bs.scratch.dequant;
        let cfg = &self.cfg;
        let (h, g) = (cfg.hidden_size, cfg.hc_count);
        let k_taps = df.config.target_layer_ids.len();
        let fuse_epilogue = n <= GEMV_MAX_ROWS_WIDE;
        let hc_target = fuse_epilogue.then_some(HcInjectTarget {
            hyper: &ps.hyper,
            inj: &ps.hc.inj,
            g,
        });
        let moe_hc = (n <= BATCH_VERIFY_MAX_ROWS).then_some(HcInjectTarget {
            hyper: &ps.hyper,
            inj: &ps.hc.inj,
            g,
        });

        let forced_serial = crate::env_tuning::knobs().batched_encoder.is_serial();
        let pass = if forced_serial {
            ctx.begin()?
        } else if cfg!(target_os = "linux")
            && (self.cfg.gguf_down_cols.is_none() || self.wide_row_invariant)
            && ctx.matrix_units()
            && n <= BATCH_VERIFY_MAX_ROWS
        {
            ctx.begin_concurrent()?
        } else {
            begin_batched(ctx, n)?
        };
        pass.set_label("qwen4exp graph verify_batch");
        #[cfg(target_os = "linux")]
        pass.set_short();

        ensure!(
            self.embed_paged.is_none(),
            "packed verify_batch over a paged token embedding"
        );
        embed_rows(ctx, &pass, &self.embed_tokens, &ids_view, &ps.x)?;
        pass.level_barrier(&[&ps.x])?;
        hc_broadcast_bf16(ctx, &pass, &ps.x, &ps.hyper, h, g)?;
        pass.level_barrier(&[&ps.hyper])?;

        let mut gdn_index = 0usize;
        let mut pending_branch_inject = false;
        for (li, layer) in self.layers.iter().enumerate() {
            if let (Some(w), Some(p)) = (&layer.ple, &ps.ple) {
                if pending_branch_inject {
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
                    pending_branch_inject = false;
                }
                let ple_cfg = cfg.ple.as_ref().context("PLE weights without config")?;
                let wide = cfg.hc_width();
                let eps = cfg.rms_norm_eps;
                self.gather_ple_batch(ctx, &pass, w, p, n)?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &ps.hyper,
                    &w.norm_query,
                    &p.query_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.emb, &p.query_n])?;
                project_mat(ctx, &pass, &p.emb, &w.key_proj, &p.key, dequant)?;
                project_mat(ctx, &pass, &p.emb, &w.value_proj, &p.value, dequant)?;
                pass.level_barrier(&[&p.key, &p.value])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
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
                    ctx, &pass, &p.key_n, &p.query_n, &p.value, &p.gated, h, g,
                )?;
                pass.level_barrier(&[&p.gated])?;
                rmsnorm_grouped_bf16(
                    ctx,
                    &pass,
                    &p.gated,
                    &w.norm_conv,
                    &p.gated_n,
                    h,
                    g,
                    eps,
                    NORM_WEIGHT_BIAS,
                )?;
                pass.level_barrier(&[&p.gated_n])?;
                if let Some(cap_ple) = &sp.ple_conv_in {
                    copy_words(ctx, &pass, &p.gated_n, &prefix_rows(cap_ple, n)?)?;
                }
                for (b, meta) in blocks.iter().zip(&bsc.pending_blocks) {
                    let pst = b
                        .row
                        .state
                        .ple
                        .as_ref()
                        .context("PLE weights without PLE state")?;
                    let slot = b.row.state.conv_slot;
                    if meta.len == 1 {
                        let r = meta.offset;
                        ple::ple_conv1d_step(
                            ctx,
                            &pass,
                            &pst.conv_windows[slot],
                            &p.gated_n.view(r * wide, &[wide])?,
                            &w.conv_w,
                            &p.gated.view(r * wide, &[wide])?,
                            &ps.hyper.view(r * wide, &[wide])?,
                            ple_cfg.ngram_size,
                        )?;
                    } else {
                        ple::ple_conv1d_prefill(
                            ctx,
                            &pass,
                            &pst.conv_windows[slot],
                            &pst.conv_windows[1 - slot],
                            &p.gated_n.view(meta.offset * wide, &[meta.len, wide])?,
                            &w.conv_w,
                            &p.gated.view(meta.offset * wide, &[meta.len, wide])?,
                            &ps.hyper.view(meta.offset * wide, &[meta.len, wide])?,
                            ple_cfg.ngram_size,
                        )?;
                    }
                }
                pass.level_barrier(&[&ps.hyper])?;
            }

            self.hc_read_verify_batch(
                ctx,
                &pass,
                &layer.attn_hc,
                &ps.hyper,
                &ps.hc,
                n,
                dequant,
                pending_branch_inject.then_some(&ps.branch_out),
            )?;
            pending_branch_inject = false;
            if let Some(tap) = df.config.tap_index_at_layer_entry(li) {
                pack_aux_bf16(ctx, &pass, &ps.hc.mixed, aux_buf, h, k_taps, tap, 0, n)?;
            }

            let mixer_injected = match &layer.mixer {
                MixerW::Gdn(w) => {
                    let gi = gdn_index;
                    gdn_index += 1;
                    let c = cfg.gdn_conv_channels();
                    let heads = cfg.linear_num_value_heads;
                    let dim_v = heads * cfg.linear_value_head_dim;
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
                        dequant,
                    )?;
                    pass.level_barrier(&[&ps.qkv, &ps.z, &ps.a, &ps.b])?;

                    for (b, meta) in blocks.iter().zip(&bsc.pending_blocks) {
                        let LayerState::Gdn { state: gs, conv_windows } =
                            &b.row.state.layers[li]
                        else {
                            bail!("layer {li} state is not GDN");
                        };
                        let slot = b.row.state.conv_slot;
                        let off = meta.offset;
                        let len = meta.len;
                        if len == 1 {
                            #[cfg(target_os = "linux")]
                            let fused = crate::kernels::gdn::gdn_step_conv_gated_fused(
                                ctx,
                                &pass,
                                &ps.qkv.view(off * c, &[c])?,
                                &conv_windows[slot],
                                &w.conv_w,
                                &ps.a.view(off * heads, &[heads])?,
                                &ps.b.view(off * heads, &[heads])?,
                                &w.a_log,
                                &w.dt_bias,
                                gs,
                                &ps.z.view(off * dim_v, &[dim_v])?,
                                &w.norm_w,
                                &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                                self.gdn_scale,
                                cfg.linear_num_key_heads,
                                cfg.rms_norm_eps,
                                self.gdn_gate,
                            )?;
                            #[cfg(not(target_os = "linux"))]
                            let fused = false;
                            if !fused {
                                conv1d_step(
                                    ctx,
                                    &pass,
                                    &conv_windows[slot],
                                    &ps.qkv.view(off * c, &[c])?,
                                    &w.conv_w,
                                    &ps.qkv_conv.view(off * c, &[c])?,
                                )?;
                                pass.level_barrier(&[
                                    &ps.qkv_conv,
                                    &conv_windows[slot],
                                ])?;
                                gdn_step_gated_fused(
                                    ctx,
                                    &pass,
                                    &ps.qkv_conv.view(off * c, &[c])?,
                                    &ps.a.view(off * heads, &[heads])?,
                                    &ps.b.view(off * heads, &[heads])?,
                                    &w.a_log,
                                    &w.dt_bias,
                                    gs,
                                    &ps.z.view(off * dim_v, &[dim_v])?,
                                    &w.norm_w,
                                    &ps.gdn_gated.view(off * dim_v, &[dim_v])?,
                                    self.gdn_scale,
                                    cfg.linear_num_key_heads,
                                    cfg.rms_norm_eps,
                                    self.gdn_gate,
                                )?;
                            }
                        } else {
                            #[cfg(target_os = "linux")]
                            {
                                let kv_out = slice_rows(&sp.deferred_kv[gi], off, len)?;
                                let gates_out =
                                    slice_rows(&sp.deferred_gates[gi], off, len)?;
                                let conv_cap = slice_rows(&sp.conv_in[gi], off, len)?;
                                let ok =
                                    crate::kernels::gdn::gdn_verify_conv_gated_fused(
                                        ctx,
                                        &pass,
                                        &slice_rows(&ps.qkv, off, len)?,
                                        &conv_windows[slot],
                                        &conv_windows[1 - slot],
                                        &w.conv_w,
                                        &slice_rows(&ps.a, off, len)?,
                                        &slice_rows(&ps.b, off, len)?,
                                        &w.a_log,
                                        &w.dt_bias,
                                        gs,
                                        &slice_rows(&ps.z, off, len)?,
                                        &w.norm_w,
                                        &slice_rows(&ps.gdn_gated, off, len)?,
                                        self.gdn_scale,
                                        cfg.linear_num_key_heads,
                                        crate::kernels::gdn::GdnVerifyRollback::Deferred {
                                            kv_out: &kv_out,
                                            gates_out: &gates_out,
                                        },
                                        Some(&conv_cap),
                                        true,
                                        cfg.rms_norm_eps,
                                        self.gdn_gate,
                                    )?;
                                ensure!(
                                    ok,
                                    "verify_batch requires fused deferred GDN kernel"
                                );
                            }
                            #[cfg(not(target_os = "linux"))]
                            bail!("verify_batch GDN rollback requires Linux Vulkan");
                        }
                    }
                    pass.level_barrier(&[&ps.gdn_gated])?;
                    self.project_branch_out_batch(
                        ctx,
                        &pass,
                        &ps.gdn_gated,
                        &w.out_proj,
                        &ps.branch_out,
                        dequant,
                        n,
                        hc_target,
                    )?
                }
                MixerW::Attn(w) => {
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
                            dequant,
                        )?;
                        project_mat(
                            ctx,
                            &pass,
                            &ps.hc.mixed,
                            &w.indexer.qk_proj,
                            &ps.idx_qk,
                            dequant,
                        )?;
                    }
                    pass.level_barrier(&[&ps.qg, &ps.k_new, &ps.v_new, &ps.idx_qk])?;
                    for (bi, (b, meta)) in
                        blocks.iter().zip(&bsc.pending_blocks).enumerate()
                    {
                        let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } =
                            &b.row.state.layers[li]
                        else {
                            bail!("layer {li} state is not Attn");
                        };
                        let ps_b =
                            slice_prefill_for_attn(&ps, meta.offset, meta.len, true)?;
                        self.attn_batched_core(
                            ctx,
                            &pass,
                            w,
                            &ps_b,
                            k_cache,
                            v_cache,
                            idx_keys,
                            blk_keys,
                            AttnPos::host(meta.pos0),
                            cfg.rope_parameters.rope_theta,
                            Rope::Delta(b.row.state.rope_delta),
                        )?;
                        if bi + 1 < blocks.len() {
                            #[cfg(target_os = "linux")]
                            match &ps.kv_staging {
                                Some([ks, vs]) => pass.level_barrier(&[
                                    &ps.attn_gated,
                                    &ps.attn_rows_split,
                                    &ps.qsa.scores,
                                    &ps.qsa.sel,
                                    &ps.qsa.n_sel,
                                    ks,
                                    vs,
                                ])?,
                                None => pass.level_barrier(&[
                                    &ps.attn_gated,
                                    &ps.attn_rows_split,
                                    &ps.qsa.scores,
                                    &ps.qsa.sel,
                                    &ps.qsa.n_sel,
                                ])?,
                            }
                            #[cfg(not(target_os = "linux"))]
                            match &ps.kv_staging {
                                Some([ks, vs]) => pass.level_barrier(&[
                                    &ps.attn_gated,
                                    &ps.qsa.scores,
                                    &ps.qsa.sel,
                                    &ps.qsa.n_sel,
                                    ks,
                                    vs,
                                ])?,
                                None => pass.level_barrier(&[
                                    &ps.attn_gated,
                                    &ps.qsa.scores,
                                    &ps.qsa.sel,
                                    &ps.qsa.n_sel,
                                ])?,
                            }
                        }
                    }
                    pass.level_barrier(&[&ps.attn_gated])?;
                    self.project_branch_out_batch(
                        ctx,
                        &pass,
                        &ps.attn_gated,
                        &w.o_proj,
                        &ps.branch_out,
                        dequant,
                        n,
                        hc_target,
                    )?
                }
            };
            let mlp_prev_branch = if mixer_injected {
                pass.level_barrier(&[&ps.hyper])?;
                None
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                Some(&ps.branch_out)
            };

            self.hc_read_verify_batch(
                ctx,
                &pass,
                &layer.mlp_hc,
                &ps.hyper,
                &ps.hc,
                n,
                dequant,
                mlp_prev_branch,
            )?;
            let moe_injected = prefill_moe(
                ctx,
                &pass,
                &moe_dims(cfg),
                &layer.ffn.get(),
                &PrefillMoeIo {
                    x: &ps.hc.mixed,
                    out: &ps.branch_out,
                    stack: &ps.stack,
                    mlp_gate: &ps.mlp_gate,
                    mlp_up: &ps.mlp_up,
                    mlp_act: &ps.mlp_act,
                    dequant,
                    hc_inject: moe_hc,
                },
                &ps.moe,
            )?;
            if let Some(tap) = df.config.tap_index_at_layer_exit(li) {
                if moe_injected {
                    pass.level_barrier(&[&ps.hyper])?;
                } else {
                    pass.level_barrier(&[&ps.branch_out])?;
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
                }
                pack_aux_hc_mean_bf16(
                    ctx, &pass, &ps.hyper, aux_buf, h, g, k_taps, tap, 0, n,
                )?;
                pass.level_barrier(&[aux_buf])?;
            } else if moe_injected {
                pass.level_barrier(&[&ps.hyper])?;
            } else {
                pass.level_barrier(&[&ps.branch_out])?;
                pending_branch_inject = true;
            }
        }

        self.hc_read_verify_batch(
            ctx,
            &pass,
            &self.final_mixer,
            &ps.hyper,
            &ps.hc,
            n,
            dequant,
            pending_branch_inject.then_some(&ps.branch_out),
        )?;
        let logits_cap = bsc.verify_logits.shape()[0];
        let head_chunk = match &self.lm_head {
            LinearWeights::Affine(_) => skinny::DENSE_SMALLM_THRESHOLD.min(logits_cap),
            LinearWeights::Gguf(g) => {
                let mut chunk = GEMV_MAX_ROWS.min(logits_cap);
                for cand in
                    [crate::kernels::qwen_gguf::GEMV_MAX_ROWS_CMAT, GEMV_MAX_ROWS_WIDE]
                {
                    let c = cand.min(logits_cap);
                    if c > chunk
                        && g.parts.iter().all(|p| {
                            crate::kernels::qwen_gguf::gemv_supports_part(
                                ctx,
                                p,
                                &ps.hc.mixed,
                                c,
                            )
                        })
                    {
                        chunk = c;
                        break;
                    }
                }
                chunk
            }
        }
        .max(1);

        #[cfg(target_os = "linux")]
        let greedy_sampler = {
            let mut first_sampler: Option<&SamplerScratch> = None;
            let mut ok = true;
            for b in blocks.iter() {
                if samples(b.row.draw.params) {
                    ok = false;
                    break;
                }
                let Some(s) = rows::BatchScratch::sampler_at(&bs.core, b.row.slot)
                else {
                    ok = false;
                    break;
                };
                if first_sampler.get_or_insert(s).vocab() != s.vocab() {
                    ok = false;
                    break;
                }
            }
            if ok { first_sampler } else { None }
        };

        for r0 in (0..n).step_by(head_chunk) {
            let rc = head_chunk.min(n - r0);
            let x_sl = ps.hc.mixed.view(r0 * h, &[rc, h])?;
            let logits = prefix_rows(&bsc.verify_logits, rc)?;
            let draws_sl = bsc.verify_draws.view(r0, &[rc])?;
            project_mat(ctx, &pass, &x_sl, &self.lm_head, &logits, dequant)?;
            pass.level_barrier(&[&logits])?;

            #[cfg(target_os = "linux")]
            let chunk_greedy = if let Some(s) = greedy_sampler
                && rc >= 2
            {
                s.try_argmax_rows(ctx, &pass, &logits, &draws_sl, rc)?
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let chunk_greedy = {
                let _ = &draws_sl;
                false
            };

            if !chunk_greedy {
                let mut min_local = usize::MAX;
                let mut max_local = 0usize;
                for meta in &bsc.pending_blocks {
                    let b_start = meta.offset.max(r0);
                    let b_end = (meta.offset + meta.len).min(r0 + rc);
                    if b_start < b_end {
                        min_local = min_local.min(b_start - meta.offset);
                        max_local = max_local.max(b_end - 1 - meta.offset);
                    }
                }
                if min_local <= max_local {
                    for local in min_local..=max_local {
                        for (b, meta) in blocks.iter().zip(&bsc.pending_blocks) {
                            let idx = meta.offset + local;
                            if local < meta.len && idx >= r0 && idx < r0 + rc {
                                let sampler = rows::BatchScratch::sampler_at(
                                    &bs.core, b.row.slot,
                                )
                                .ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "missing batch sampler {}",
                                        b.row.slot
                                    )
                                })?;
                                let local_row = idx - r0;
                                sample_f32(
                                    ctx,
                                    &pass,
                                    &bsc.verify_logits
                                        .view(local_row * vocab, &[vocab])?,
                                    sampler,
                                    b.row.draw.params,
                                    b.row.draw.step + local,
                                    &bsc.verify_draws.view(idx, &[1])?,
                                )?;
                            }
                        }
                        if local < max_local {
                            pass.level_barrier(&[&bsc.verify_draws])?;
                        }
                    }
                }
            }
            if r0 + rc < n {
                pass.level_barrier(&[&bsc.verify_logits, &bsc.verify_draws])?;
            }
        }

        // One shared DFlash2 context materialization across all `n` packed
        // rows: speculative tail rows beyond `kept` sit inside the 32-slot
        // ring slack and are overwritten on the next step without aliasing
        // any live window key. Run after LM-head chunking so `dequant` is
        // never shared concurrently.
        pass.level_barrier(&[aux_buf, dequant])?;
        df.materialize_ctx_rows(
            ctx,
            &pass,
            dsc,
            aux_buf,
            n,
            |row_idx| {
                for (b, meta) in blocks.iter().zip(&bsc.pending_blocks) {
                    if row_idx >= meta.offset && row_idx < meta.offset + meta.len {
                        let dst = b
                            .row
                            .state
                            .dflash2
                            .as_ref()
                            .context("missing DFlash2 state during verify_batch")?;
                        return Ok((dst, meta.pos0 + (row_idx - meta.offset), 0));
                    }
                }
                bail!("verify_batch materialize row index {row_idx} out of range")
            },
            dequant,
        )?;

        pass.end()?.commit()?.wait_polled()?;
        bsc.verify_draws.view(0, &[n])?.to_u32()
    }

    /// Finalizes one block from [`Self::verify_batch`]: commits its exact
    /// accepted GDN/conv prefix, rolls back rejected sampler counts, updates
    /// `draft_vocab` / PLE history, and advances `state.pos` by `kept`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        bs: &mut Qwen4ExpGraphBatchScratch,
        block: &mut VerifyBlock<'_, Qwen4ExpGraphState>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        let len = 1 + block.drafts.len();
        ensure!(
            draws.len() == len && (1..=len).contains(&kept),
            "invalid packed verification prefix: kept={kept} draws={} drafts={}",
            draws.len(),
            block.drafts.len()
        );
        let bsc = bs
            .draft
            .as_deref_mut()
            .context("finish_verify_block requires Qwen4BatchDraftScratch")?;
        let meta_pos = bsc
            .pending_blocks
            .iter()
            .position(|m| m.offset == offset && m.len == len)
            .with_context(|| {
                format!("missing pending verify block at offset={offset} len={len}")
            })?;
        let meta = bsc.pending_blocks.swap_remove(meta_pos);

        let state = &mut *block.row.state;
        ensure!(
            state.pos == meta.pos0,
            "verify block state pos {} != expected {}",
            state.pos,
            meta.pos0
        );

        if len > 1 {
            let sp = bs
                .scratch
                .spec
                .as_ref()
                .context("finish_verify_block without spec scratch")?;
            let cfg = &self.cfg;
            let heads = cfg.linear_num_value_heads;
            let conv_c = cfg.gdn_conv_channels();
            let conv_s = cfg.linear_conv_kernel_dim.saturating_sub(1);
            let slot = state.conv_slot;

            #[cfg(target_os = "linux")]
            {
                let gdn_count = sp.deferred_kv.len();
                let mut commit_addrs = Vec::with_capacity(gdn_count * 3);
                let mut conv_addrs = Vec::with_capacity(gdn_count * 3);
                let mut conv_ok = conv_c.is_multiple_of(4);
                let mut gi = 0usize;
                for lstate in &state.layers {
                    if let LayerState::Gdn { state: st, conv_windows } = lstate {
                        let kv_slice = slice_rows(&sp.deferred_kv[gi], offset, len)?;
                        let g_slice = slice_rows(&sp.deferred_gates[gi], offset, len)?;
                        let x_slice = slice_rows(&sp.conv_in[gi], offset, len)?;
                        let (stb, sto) = st.binding();
                        let (kvb, kvo) = kv_slice.binding();
                        let (gb, go) = g_slice.binding();
                        let (xb, xo) = x_slice.binding();
                        let (oldb, oldo) = conv_windows[slot].binding();
                        let (dstb, dsto) = conv_windows[1 - slot].binding();
                        if !xo.is_multiple_of(4)
                            || !oldo.is_multiple_of(4)
                            || !dsto.is_multiple_of(4)
                            || conv_windows[0].shape() != [conv_c, conv_s]
                        {
                            conv_ok = false;
                        }
                        commit_addrs.extend_from_slice(&[
                            stb.address() + sto as u64,
                            kvb.address() + kvo as u64,
                            gb.address() + go as u64,
                        ]);
                        conv_addrs.extend_from_slice(&[
                            oldb.address() + oldo as u64,
                            xb.address() + xo as u64,
                            dstb.address() + dsto as u64,
                        ]);
                        gi += 1;
                    }
                }
                ensure!(
                    gi == gdn_count,
                    "GDN layer count mismatch in finish_verify_block"
                );

                let pass = ctx.begin_concurrent()?;
                pass.set_label("qwen4exp graph finish_verify_block");
                pass.set_short();
                if gdn_count > 0 {
                    bsc.commit_ptrs
                        .view(0, &[gdn_count * 6])?
                        .write_bytes(bytemuck::cast_slice(&commit_addrs))?;
                    crate::kernels::gdn::gdn_deferred_commit_batched(
                        ctx,
                        &pass,
                        &bsc.commit_ptrs,
                        gdn_count,
                        len,
                        heads,
                        Pos::host(kept),
                    )?;
                    if kept < len {
                        if conv_ok {
                            bsc.conv_ptrs
                                .view(0, &[gdn_count * 6])?
                                .write_bytes(bytemuck::cast_slice(&conv_addrs))?;
                            crate::kernels::gdn::conv_window_rollback_batched_if_lt(
                                ctx,
                                &pass,
                                &bsc.conv_ptrs,
                                gdn_count,
                                conv_c,
                                conv_s,
                                Pos::host(kept),
                                len,
                            )?;
                        } else {
                            let mut gi = 0usize;
                            for lstate in &state.layers {
                                if let LayerState::Gdn { conv_windows, .. } = lstate {
                                    let x = slice_rows(&sp.conv_in[gi], offset, len)?;
                                    conv_window_rollback(
                                        ctx,
                                        &pass,
                                        &conv_windows[slot],
                                        &x,
                                        &conv_windows[1 - slot],
                                        kept,
                                    )?;
                                    gi += 1;
                                }
                            }
                        }
                    }
                }
                if kept < len
                    && let (Some(pst), Some(ple_x)) = (&state.ple, &sp.ple_conv_in)
                {
                    let x = slice_rows(ple_x, offset, len)?;
                    conv_window_rollback(
                        ctx,
                        &pass,
                        &pst.conv_windows[slot],
                        &x,
                        &pst.conv_windows[1 - slot],
                        kept,
                    )?;
                }
                pass.end()?.commit()?.wait_polled()?;
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (heads, conv_c, conv_s);
                if kept < len
                    && let (Some(pst), Some(ple_x)) = (&state.ple, &sp.ple_conv_in)
                {
                    let pass = ctx.begin_concurrent()?;
                    pass.set_label("qwen4exp graph finish_verify_block ple");
                    let x = slice_rows(ple_x, offset, len)?;
                    conv_window_rollback(
                        ctx,
                        &pass,
                        &pst.conv_windows[slot],
                        &x,
                        &pst.conv_windows[1 - slot],
                        kept,
                    )?;
                    pass.end()?.commit()?.wait_polled()?;
                }
            }
            state.conv_slot = 1 - slot;
        }

        if let (Some(pst), Some(before)) = (&mut state.ple, meta.hist_before) {
            pst.hist = NgramHasher::advance(before, &meta.tokens[..kept]);
        }
        if block.row.draw.params.uses_penalties() && kept < draws.len() {
            rows::BatchScratch::sampler_at(&bs.core, block.row.slot)
                .ok_or_else(|| {
                    anyhow::anyhow!("missing batch sampler {}", block.row.slot)
                })?
                .uncount_rejected(draws, kept);
        }
        state.draft_vocab.note(meta.pos0 + 1, &draws[..kept]);
        state.pos = meta.pos0 + kept;
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/qwen4exp_batch_draft.rs"]
mod tests;
