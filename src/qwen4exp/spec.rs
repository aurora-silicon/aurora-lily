//! Speculative decoding with the checkpoint's multi-token-prediction head.
//!
//! A step verifies the pending token plus `k` drafts in one batched trunk
//! pass (`BatchMode::Verify`), which draws one token per row and records the
//! GDN state after every row. The draft pass follows it on the queue without
//! the host in between: a first dispatch compares the draws with the drafts
//! and writes the accepted count and everything derived from it (positions,
//! indexer blocks) into a control block, which the pass's later dispatches
//! read as inline arguments (`kernels::spec`, `kernels::Arg::Gpu`). The pass
//! rolls the recurrent state back to the accepted prefix (state copy plus
//! conv-window rewind, no recomputation), catches the draft head up on every
//! verified row with real trunk hiddens (rows past the accepted one are
//! position-indexed garbage the chain overwrites before anything reads them),
//! chains `k` new proposals from the head's own residual at GPU-supplied
//! positions. Attention caches are position indexed, so rejected rows are
//! simply overwritten later.
//!
//! The host meanwhile reads the draws and emits tokens, then reads the
//! proposals, stages the next verify pass's inputs and encodes and commits
//! it whole. Until 2026-10-19 the next verify pass was encoded ahead for
//! every possible accepted count and committed parked behind the draft pass,
//! waiting on the GPU for its n-gram rows; under window-server activity on
//! macOS 27 a parked pass resumed about 2 ms after its release, and every
//! dozen or so steps only after about 360 ms, which halved speculative
//! decode while the screen was in use. Committing the pass whole costs 2.5%
//! with the screen idle (`docs/performance.md`, "Waiting for the GPU").
//! When a generation ends at a row before the one the GPU accepted (a stop
//! token among accepted drafts), a small host-encoded pass rolls the state
//! back further.
//!
//! Outputs are exact: every emitted token is a draw from the trunk's own
//! distribution for its prefix; the drafts only decide how many rows a pass
//! can confirm.

use std::time::Instant;

use anyhow::{Result, ensure};

use crate::engine::DecodeStateApi;
use crate::kernels::elementwise::copy_words;
use crate::kernels::gdn::{
    GDN_HEAD_DIM, conv_window_rollback, conv_window_rollback_if_lt,
};
use crate::kernels::sample::{
    SamplingParams, draft_params, draft_step, sample_draft_f32, sample_draft_prob_f32,
};
use crate::kernels::spec::{
    SLOT_ACCEPTED, SLOT_KEEP, copy_row, ctrl_word, slot_block, slot_count, slot_pos,
    spec_accept,
};
use crate::kernels::{Arg, Pos, Rope};
#[cfg(target_os = "linux")]
use crate::metal::DetachedPass;
use crate::metal::{EncodedPass, MetalContext, PendingPass};
use crate::moe_ffn::{prefix_rows, project_mat};
use crate::tensor::Tensor;
use crate::weights::{GgufLinear, LinearWeights};

use super::model::{
    AttnPos, BatchMode, DecodeState, LayerState, MAX_DRAFTS, Qwen4ExpModel, Scratch,
    SpecPending,
};
use super::ngram::NgramHasher;
#[cfg(target_os = "linux")]
use super::weights::Mixer;

fn profiling() -> bool {
    std::env::var_os("LILY_PROFILE").is_some()
}

/// GPU end time of the last draft pass (`LILY_PROFILE` only), for the gap
/// to the verify pass after it.
static DRAFT_GPU_END: std::sync::Mutex<Option<f64>> = std::sync::Mutex::new(None);

pub(crate) use crate::engine::draft_vocab::{
    DRAFT_LOW_ROWS, DRAFT_SPECIAL_FROM, DraftVocab, QWEN38_VOCAB, in_narrow_head,
    narrow_head_env,
};

/// Whether the checkpoint's vocabulary has the narrow draft head (Qwen3.8's).
pub(super) fn has_narrow_head(cfg: &super::config::Qwen4ExpConfig) -> bool {
    cfg.vocab_size == QWEN38_VOCAB
}

/// The draft gate: a step verifies the first proposal and the ones after
/// it while the head's confidence in them is at least this (per position);
/// the rest are dropped. The confidence is a heuristic: the largest softmax
/// probability of the head's raw logits (before a sampler's temperature or
/// truncation), not the probability the proposal was drawn with. A
/// verified row costs about a fifth of a plain step (q4-xl: 2.9 ms of 14.6,
/// the Q2 file 4.5 of 18.7), so a proposal below a third or so costs more
/// than it returns. The first is always verified: a verify pass of one row
/// takes other kernels, whose rounding would make the output differ from
/// the ungated run's. Greedy output is unchanged; under a sampler,
/// speculative sampling still draws from the trunk's distribution, but a
/// step verifying fewer rows may draw other tokens for a given seed. Chosen
/// on logged (confidence, accepted) steps of both checkpoints over prose,
/// code and Italian, 2026-11-15 (`lily-wt/night/q38.md`).
const DRAFT_MIN_PROB: [f32; MAX_DRAFTS] =
    [0.0, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3];

/// `LILY_DRAFT_GATE=0` verifies every proposal. Linux only: the confidence
/// kernels exist only in GLSL.
pub(super) fn draft_gate_env() -> bool {
    cfg!(target_os = "linux")
        && std::env::var("LILY_DRAFT_GATE").map_or(true, |v| v != "0")
}

/// The proposals the gate keeps of `tokens` drawn with `probs` (MTP head).
fn gate_proposals(mut tokens: Vec<u32>, probs: &[f32]) -> Vec<u32> {
    let keep =
        probs.iter().zip(DRAFT_MIN_PROB).take_while(|(p, min)| **p >= *min).count();
    tokens.truncate(keep);
    tokens
}

/// Optimal per-step verify truncation for DFlash2 using cumulative selector
/// confidence `cum_p[j] = prod_{i<=j} (0.85 * probs[i])` against the measured
/// linear verify cost `1 + 0.16 * k` (`m = 2..=6` on M5 Max Qwen4: 15.3, 17.4,
/// 19.5, 21.9, 24.0 ms). Unlike MTP's full-vocab softmax, DFlash2's selector
/// normalizes over the top-K candidates (`K = 16`), so the `0.85` calibration
/// factor maps top-K peakedness to expected target acceptance while cumulative
/// probability accounts for chain rejection before slot `j`.
#[cfg(test)]
use super::dflash2::gate_dflash2_proposals;

/// Proposal `i`'s draw from the head's `logits` into the spec scratch, with
/// its probability when the step is `gated`.
#[allow(clippy::too_many_arguments)]
fn draft_draw(
    ctx: &MetalContext,
    pass: &crate::metal::ComputePass<'_>,
    logits: &Tensor,
    s: &Scratch,
    sp: &super::model::SpecScratch,
    params: &SamplingParams,
    step: usize,
    i: usize,
    gated: bool,
) -> Result<()> {
    let out = sp.draft_tokens.view(i, &[1])?;
    if !gated {
        let dist = sp.dists.slot(i)?;
        return sample_draft_f32(
            ctx, pass, logits, &s.sampler, params, step, &out, &dist,
        );
    }
    sample_draft_prob_f32(
        ctx,
        pass,
        logits,
        &s.sampler,
        params,
        step,
        &out,
        &sp.dists.slot(i)?,
        &sp.draft_probs.view(i, &[1])?,
        &sp.prob_sums,
    )
}

/// `w`'s rows `[start, start + rows)`.
fn head_rows(w: &LinearWeights, start: usize, rows: usize) -> Result<LinearWeights> {
    Ok(match w {
        LinearWeights::Affine(q) => LinearWeights::Affine(q.view_rows(start, rows)?),
        LinearWeights::Gguf(g) => {
            ensure!(g.parts.len() == 1, "an LM head of {} parts", g.parts.len());
            let p = &g.parts[0];
            ensure!(start + rows <= p.rows, "rows past the LM head");
            let mut v = p.clone();
            v.t = p.t.view(start * p.row_bytes, &[rows * p.row_bytes])?;
            v.rows = rows;
            LinearWeights::Gguf(GgufLinear { parts: vec![v] })
        }
    })
}

/// A point of the step's host work in the backend's trace (`LILY_VK_TRACE`).
#[cfg(target_os = "linux")]
fn mark(name: &'static str) {
    crate::metal::trace::mark(name);
}

#[cfg(not(target_os = "linux"))]
fn mark(_name: &'static str) {}

/// The next verify pass, encoded while the draft pass runs (Linux): a
/// verify pass's encoding is 0.7 ms of host time at the top clock, and
/// encoded after the proposals are read it is time the GPU idles. Nothing
/// of the pass depends on the proposals themselves: it reads them, and the
/// n-gram rows staged from them, from buffers written before it is
/// committed. What it does depend on is here, and [`Qwen4ExpModel::verify`]
/// uses the pass only when all of it still holds.
#[cfg(target_os = "linux")]
pub(super) struct VerifyAhead {
    pass: DetachedPass,
    pos: usize,
    conv_slot: usize,
    m: usize,
    params: SamplingParams,
    step0: usize,
    /// [`MetalContext::passes_begun`] after the encoding: unchanged, no
    /// other pass was encoded since (none that could have regrown the state
    /// or the scratch the pass addresses).
    begun: u64,
}

/// What the Linux speculative loop keeps in the state between its calls.
#[cfg(target_os = "linux")]
#[derive(Default)]
pub(super) struct SpecAhead {
    /// The sampling and the draw index of the verify pass in flight.
    drawn: Option<(SamplingParams, usize)>,
    verify: Vec<VerifyAhead>,
}

impl Qwen4ExpModel {
    /// Whether the draft gate drops proposals for the selected drafter
    /// (`use_dflash2 = true` for DFlash2 cumulative gating, `false` for `blk.40`
    /// MTP `DRAFT_MIN_PROB` gating).
    /// `LILY_DRAFT_GATE=force` overrides this check on Linux for benchmarking.
    pub(super) fn draft_gated_for(&self, drafts: usize, use_dflash2: bool) -> bool {
        if std::env::var("LILY_DRAFT_GATE").is_ok_and(|v| v == "force") {
            return cfg!(target_os = "linux");
        }
        // Gating changes the number of verified rows. Only trim where the
        // trunk computes the same result at every possible shorter width.
        let wide = if use_dflash2 {
            self.wide_row_invariant || self.config.gguf_down_cols.is_none()
        } else {
            self.mtp_wide_row_invariant
        };
        if wide {
            return self.draft_gate
                && drafts < crate::kernels::qwen_gguf::GEMV_MAX_ROWS_WIDE;
        }
        self.draft_gate
            && drafts < super::model::GATED_PREFILL_ROWS
            && (self.config.gguf_down_cols.is_none() || self.g16_row_invariant)
    }

    fn has_drafter(&self) -> bool {
        self.weights.mtp.is_some() || self.weights.dflash2.is_some()
    }

    /// Whether drafts from `state` take the draft head's whole LM head.
    fn draft_wide(&self, state: &DecodeState) -> bool {
        !self.draft_narrow || state.draft_vocab.wide(state.pos)
    }

    /// Turns the narrow draft head and the draft gate on or off (both on by
    /// default unless the environment says otherwise); greedy output does
    /// not depend on either.
    pub fn set_draft_policy(&mut self, narrow: bool, gate: bool) {
        self.draft_narrow = narrow;
        self.draft_gate = gate && cfg!(target_os = "linux");
    }

    /// Neural draft tokens per step (MTP or DFlash2), or 0 without a drafter.
    pub fn max_drafts(&self) -> usize {
        if self.has_drafter() { self.spec_max_drafts } else { 0 }
    }

    /// Maximum draft tokens a single `verify` pass accepts (widens to 15 on
    /// full-resident machines for 16-row `ContextCopy` windows).
    pub fn verify_max_drafts(&self) -> usize {
        if self.has_drafter() { self.verify_max_drafts } else { 0 }
    }

    /// Makes room for a verify pass of `m` rows plus the draft pass after it.
    fn ensure_room(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        m: usize,
    ) -> Result<()> {
        state.ensure_capacity(ctx, state.pos + m + self.verify_max_drafts())?;
        self.ensure_prefill_scratch(ctx, s, m)
    }

    /// See [`crate::engine::Speculation::verify`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        ensure!(state.spec.is_none(), "verify while a speculative step is pending");
        let verify_limit = self.verify_max_drafts();
        ensure!(
            drafts.len() <= verify_limit,
            "{} drafts exceed {verify_limit}",
            drafts.len()
        );
        ensure!(s.spec.is_some() && self.has_drafter(), "verify without a draft head");
        mark("verify");
        let mut tokens = Vec::with_capacity(drafts.len() + 1);
        tokens.push(pending);
        tokens.extend_from_slice(drafts);
        let m = tokens.len();
        let chain = next_drafts.min(self.max_drafts());
        // Room for this pass and the draft pass behind it (its chain rows);
        // nothing runs, so the caches can grow.
        self.ensure_room(ctx, state, s, m)?;
        let s = &*s;
        let capacity = s.prefill.as_ref().expect("prefill scratch just ensured");
        // The token-dependent inputs, ids and n-gram rows, are written before
        // the pass is encoded and committed whole.
        let ps = capacity.chunk(&tokens)?.for_verify(s)?;
        let ple_w = self.weights.layers.iter().find_map(|l| l.ple.as_deref());
        mark("stage");
        if let (Some(w), Some(p), Some(pst)) = (ple_w, &ps.ple, &state.ple) {
            self.stage_ngram(w, p, &tokens, pst.hist)?;
        }
        mark("staged");
        let pos_before = state.pos;
        let hist_before = state.ple.as_ref().map(|p| p.hist);
        #[cfg(target_os = "linux")]
        let ahead = Self::take_verify_ahead(ctx, state, m, params, step0)?;
        #[cfg(not(target_os = "linux"))]
        let ahead: Option<EncodedPass<'a>> = None;
        let encoded = match ahead {
            Some(encoded) => encoded,
            None => self.encode_batch(
                ctx,
                state,
                s,
                &ps,
                BatchMode::Verify { params, step0 },
            )?,
        };
        let committed = encoded.commit()?;
        // Same bookkeeping as a prefill chunk; the draft pass rolls it back.
        // Done before the draft pass is encoded: it sees the state as the
        // verify pass leaves it.
        state.pos += m;
        if let Some(pst) = &mut state.ple {
            pst.hist = NgramHasher::advance(pst.hist, &tokens);
        }
        state.conv_slot = 1 - state.conv_slot;
        // The draft pass follows on the queue; the GPU reads the accepted
        // count itself. Under paged embeddings, only break pipelining to page
        // the exact anchor row when `draft_vocab` is already wide (active
        // CJK/non-ASCII text outside `[0, DRAFT_LOW_ROWS) ∪ [DRAFT_SPECIAL_FROM, ..)`),
        // keeping zero-bubble verify→draft overlap for narrow-vocab text.
        let verified_dflash2 = state.last_draft_dflash2;
        let drafted_dflash2 = state.use_dflash2();
        let (done, sampled, draft) = if drafted_dflash2
            && let (Some(df), Some(paged)) =
                (&self.weights.dflash2, &self.weights.embed_paged)
            && state.draft_vocab.wide(pos_before)
        {
            mark("committed");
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
                let block_len = df.config.attn_block_len(chain);
                let mut block_ids_host = vec![df.config.mask_token_id; block_len];
                block_ids_host[0] = sampled[gpu_accepted];
                dsc.block_ids
                    .view(0, &[block_len])?
                    .write_bytes(bytemuck::cast_slice(&block_ids_host))?;
                paged.fill(
                    &block_ids_host,
                    &dsc.x.view(0, &[block_len, self.config.hidden_size])?,
                )?;
            }
            let draft = self
                .encode_dflash2_selected(
                    ctx, state, s, pos_before, pending, m, chain, params, true,
                )?
                .commit()?;
            (done, sampled, draft)
        } else {
            let draft_pass = if drafted_dflash2 {
                self.encode_dflash2_selected(
                    ctx, state, s, pos_before, pending, m, chain, params, false,
                )?
            } else {
                let mtp_draw0 = match &state.hybrid {
                    Some(h) => h.next_mtp_rng_step(chain),
                    None => step0 + m,
                };
                self.encode_draft_selected(
                    ctx, state, s, pos_before, pending, m, chain, params, mtp_draw0,
                )?
            };
            crate::engine::proposals::queue_draft(
                committed,
                draft_pass,
                &s.spec.as_ref().expect("spec scratch").verify_tokens,
                m,
                || mark("committed"),
            )?
        };
        let verify_gpu_end = if profiling() {
            let t = done.timing()?;
            let gap = DRAFT_GPU_END
                .lock()
                .ok()
                .and_then(|g| *g)
                .map_or(f64::NAN, |end| (t.gpu_start_secs - end) * 1e3);
            eprintln!(
                "profile verify m={m}: gpu {:.2} ms, started {gap:.3} ms after the draft pass ended",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            Some(t.gpu_end_secs)
        } else {
            None
        };
        mark("verified");
        state.spec = Some(SpecPending {
            pos_before,
            hist_before,
            tokens,
            sampled: sampled.clone(),
            uses_penalties: params.uses_penalties(),
            chain,
            verified_dflash2,
            drafted_dflash2,
            verify_gpu_end,
        });
        Ok((sampled, draft))
    }

    /// See [`crate::engine::Speculation::finish_speculation`].
    pub fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        let entered = Instant::now();
        mark("finish");
        let pending = state.spec.take().ok_or_else(|| {
            anyhow::anyhow!("finish_speculation without a verify pass")
        })?;
        let m = pending.tokens.len();
        ensure!(accepted < m, "accepted {accepted} of {} drafts", m - 1);
        // What the GPU accepted: the leading rows whose draw equals the draft
        // after them. The engine may stop earlier (a stop token among them),
        // never later.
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
        // The emitted draws: draw j is fed at pos_before + 1 + j. The draft
        // pass already running chose its head before they were known, so a
        // token outside the narrow head moves the step after it to the whole
        // head (one pass late).
        state.draft_vocab.note(pending.pos_before + 1, &pending.sampled[..=accepted]);

        // Host-side rollback: position, hash history, penalty counts of the
        // rejected rows' draws. (The running draft pass never touches the
        // counts: its draws are greedy.)
        state.pos = pending.pos_before + accepted + 1;
        state.last_verified_dflash2 = pending.verified_dflash2;
        state.last_draft_dflash2 = pending.drafted_dflash2;
        if let (Some(pst), Some(before)) = (&mut state.ple, pending.hist_before) {
            pst.hist = NgramHasher::advance(before, &pending.tokens[..=accepted]);
        }
        if pending.uses_penalties {
            for &token in &pending.sampled[accepted + 1..] {
                s.sampler.uncount(token);
            }
        }

        let proposals = if !propose {
            // The generation ends here: the draft pass's proposals are not
            // needed, but its state changes must be complete before the state
            // is used again.
            self.collect_drafts(s, draft, 0, &pending)?;
            if accepted < gpu_accepted {
                // The draft pass rolled back to the GPU's count; roll back
                // further to the engine's.
                let s = &*s;
                if pending.drafted_dflash2 || self.weights.mtp.is_none() {
                    self.encode_trunk_rollback_only(ctx, state, s, accepted, m)?
                        .commit()?
                        .wait()?;
                } else {
                    let capacity = s
                        .prefill
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
                    let wide = self.config.hc_width();
                    let hidden = capacity.hyper.view(0, &[1, wide])?;
                    let keep = capacity.hyper.view(accepted * wide, &[wide])?;
                    self.encode_draft(
                        ctx,
                        state,
                        s,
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
            Vec::new()
        } else {
            ensure!(
                accepted == gpu_accepted,
                "the step continues past a row the GPU did not confirm"
            );
            if chain == 0 {
                // Verbatim ContextCopy streak skipped neural MTP chaining while
                // still running rollback and MTP catch-up on the GPU.
                self.collect_drafts(s, draft, 0, &pending)?;
                Vec::new()
            } else {
                #[cfg(target_os = "linux")]
                self.encode_verify_ahead(
                    ctx,
                    state,
                    s,
                    chain,
                    accepted + 1,
                    m,
                    pending.drafted_dflash2,
                    &draft,
                )?;
                self.collect_drafts(s, draft, chain, &pending)?
            }
        };
        mark("finished");
        if profiling() {
            eprintln!(
                "profile host finish: done {:.2} ms after entry",
                entered.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(proposals)
    }

    /// The verify pass [`Self::encode_verify_ahead`] left in the state, if
    /// it is the pass [`Self::verify`] is about to encode: same position,
    /// rows, sampling and draw index, and no pass encoded since. Notes the
    /// sampling and the draw index for the step's own encoding ahead.
    #[cfg(target_os = "linux")]
    fn take_verify_ahead<'a>(
        ctx: &'a MetalContext,
        state: &mut DecodeState,
        m: usize,
        params: &SamplingParams,
        step0: usize,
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
                && ahead.begun == begun_now;
            if same {
                return ahead.pass.attach(ctx).map(Some);
            }
        }
        Ok(None)
    }

    /// Encodes the verify pass(es) of the next step while the draft pass runs
    /// on the GPU. For ungated runs this encodes `m = 1 + chain`; when draft
    /// confidence gating can shorten the next verify pass (`m = 2..=1+chain`),
    /// it also pre-encodes the shorter row counts while `draft` is still
    /// running so gated steps avoid a synchronous host-encoding stall.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn encode_verify_ahead(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &Scratch,
        chain: usize,
        fed: usize,
        prev_m: usize,
        drafted_dflash2: bool,
        draft: &PendingPass<'_>,
    ) -> Result<()> {
        mark("ahead");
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
        let has_cache = self.weights.expert_cache.is_some();
        let mut encoded_list =
            Vec::with_capacity(if gated && !has_cache { chain } else { 1 });
        // With an expert cache, pre-encode at most one pass so FIFO cache
        // requests stay ordered (dropped passes cancel cleanly on abandon);
        // gated runs most often verify m=2 when chain > 1. Without a cache,
        // pre-encode the previous step's `m` first (when gated) followed by
        // `max_m` and the remaining shorter `m` values while the GPU draft pass
        // is still busy.
        let mut order = Vec::with_capacity(if has_cache { 1 } else { chain });
        if has_cache {
            order.push(if gated && chain > 1 { 2 } else { max_m });
        } else if gated {
            let preferred = prev_m.clamp(2, max_m);
            order.push(preferred);
            if max_m != preferred {
                order.push(max_m);
            }
            for m in (2..max_m).rev() {
                if m != preferred {
                    order.push(m);
                }
            }
        } else {
            order.push(max_m);
        }
        for (idx, m) in order.into_iter().enumerate() {
            if idx > 0 && draft.is_done() {
                break;
            }
            let ps = capacity.rows(m)?.for_verify(s)?;
            let pass = self
                .encode_batch(
                    ctx,
                    state,
                    s,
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
            });
        }
        mark("aheaded");
        Ok(())
    }

    /// The draft head's logits `[vocab]` of its mixed row `x`, ordered after
    /// on return: the whole LM head into the spec scratch's first logits
    /// row, or (`wide` false, the narrow head in use) the narrow head's rows
    /// into `draft_logits`, whose other ids hold -inf.
    #[allow(clippy::too_many_arguments)]
    fn draft_head_logits(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        mtp: &super::weights::MtpWeights,
        x: &Tensor,
        sp: &super::model::SpecScratch,
        s: &Scratch,
        wide: bool,
        gate_step: Option<usize>,
    ) -> Result<Tensor> {
        let vocab = self.config.vocab_size;
        let head = mtp.head(&self.weights.lm_head);
        let narrow = sp.draft_logits.as_ref().filter(|_| !wide);
        let Some(out) = narrow else {
            let logits = sp.logits.view(0, &[1, vocab])?;
            #[cfg(target_os = "linux")]
            if let Some(step) = gate_step {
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
            if let LinearWeights::Affine(q) = head {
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
        let low = head_rows(head, 0, DRAFT_LOW_ROWS)?;
        let special = head_rows(head, DRAFT_SPECIAL_FROM, vocab - DRAFT_SPECIAL_FROM)?;
        let low_out = out.view(0, &[1, DRAFT_LOW_ROWS])?;
        let special_out =
            out.view(DRAFT_SPECIAL_FROM, &[1, vocab - DRAFT_SPECIAL_FROM])?;
        match (&low, &special) {
            // One dispatch: the GEMV takes both row ranges as sets.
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
                    crate::moe_ffn::gguf_gemv_sets(
                        ctx,
                        pass,
                        x,
                        &[(l, &low_out), (h, &special_out)],
                        1,
                    )?;
                }
                #[cfg(not(target_os = "linux"))]
                crate::moe_ffn::gguf_gemv_sets(
                    ctx,
                    pass,
                    x,
                    &[(l, &low_out), (h, &special_out)],
                    1,
                )?;
            }
            _ => {
                project_mat(ctx, pass, x, &special, &special_out, &s.dequant)?;
                project_mat(ctx, pass, x, &low, &low_out, &s.dequant)?;
            }
        }
        pass.level_barrier(&[out])?;
        Ok(out.clone())
    }

    /// See [`crate::engine::Speculation::draft_initial`].
    #[allow(clippy::too_many_arguments)]
    pub fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        ensure!(
            state.spec.is_none(),
            "draft_initial during a pending speculative step"
        );
        ensure!(state.pos > 0, "draft_initial before any token was fed");
        state.draft_vocab.note(state.pos, &[first]);
        let use_dflash2 = state.use_dflash2();
        state.last_draft_dflash2 = use_dflash2;
        if use_dflash2 {
            return self
                .draft_initial_dflash2(ctx, state, s, first, drafts, params, step0);
        }
        let wide = self.config.hc_width();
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
        if profiling() {
            let t = done.timing()?;
            eprintln!(
                "profile draft initial drafts={drafts}: gpu {:.2} ms",
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
            // The first verify pass's gap is to this pass, not to another
            // generation's last draft pass.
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

    /// Waits for the committed draft pass of `pending`'s step and reads its
    /// first `drafts` proposals.
    fn collect_drafts(
        &self,
        s: &Scratch,
        committed: PendingPass<'_>,
        drafts: usize,
        pending: &SpecPending,
    ) -> Result<Vec<u32>> {
        let done = committed.wait_retain_polled()?;
        if profiling() {
            let t = done.timing()?;
            if let Ok(mut g) = DRAFT_GPU_END.lock() {
                *g = Some(t.gpu_end_secs);
            }
            let gap = pending
                .verify_gpu_end
                .map_or(f64::NAN, |end| (t.gpu_start_secs - end) * 1e3);
            eprintln!(
                "profile draft m={} chain={}: gpu {:.2} ms, started {gap:.3} ms after the verify pass ended",
                pending.tokens.len(),
                pending.chain,
                (t.gpu_end_secs - t.gpu_start_secs) * 1e3
            );
        }
        if drafts == 0 {
            return Ok(Vec::new());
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

    fn collect_dflash2_proposals(
        &self,
        sp: &super::model::SpecScratch,
        drafts: usize,
    ) -> Result<Vec<u32>> {
        use crate::dflash2::{Proposals, VerifyCost};

        let cost = if self.config.num_experts >= 512 {
            VerifyCost::LARGE_MOE
        } else {
            VerifyCost::DEFAULT
        };
        let gate = cost
            .gate(self.draft_gated_for(drafts, true), self.weights.dflash2.as_deref());
        Proposals::new(&sp.draft_tokens, &sp.draft_probs).read(drafts, gate)
    }

    /// Populates the per-`conv_slot` batched GDN replay and conv-window
    /// rollback pointer tables lazily for `state`, returning `(gdn_count,
    /// conv_batched_ok)`.
    #[cfg(target_os = "linux")]
    fn populate_replay_rollback_ptrs(
        &self,
        state: &DecodeState,
        sp: &super::model::SpecScratch,
    ) -> Result<(usize, bool)> {
        let cfg = &self.config;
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
        if sp.rollback_ptrs_tag.load(std::sync::atomic::Ordering::Relaxed) != tag {
            let mut replay_addrs = [
                Vec::with_capacity(gdn_count * 6),
                Vec::with_capacity(gdn_count * 6),
            ];
            let mut conv_addrs = [
                Vec::with_capacity(gdn_count * 3),
                Vec::with_capacity(gdn_count * 3),
            ];
            let mut gi = 0usize;
            for (layer, lstate) in self.weights.layers.iter().zip(&state.layers) {
                if let (Mixer::Gdn(w), LayerState::Gdn { state: st, conv_windows }) =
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
                    // slot = 0 reads win[1], writes win[0]
                    replay_addrs[0].extend_from_slice(&[
                        sb_addr, st_addr, w1_addr, x_addr, cw_addr, g_addr,
                    ]);
                    conv_addrs[0].extend_from_slice(&[w1_addr, x_addr, w0_addr]);
                    // slot = 1 reads win[0], writes win[1]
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
            sp.rollback_ptrs_tag.store(tag, std::sync::atomic::Ordering::Relaxed);
        }
        Ok((gdn_count, conv_ok))
    }

    /// Rolls back trunk GDN and PLE recurrent states to the GPU-selected
    /// `accepted` / `keep_rows` prefix of `m` verified rows. Uses the batched
    /// pointer-table kernels on Linux Vulkan (`gdn_rollback_replay_batched` or
    /// `copy_row_batched` + `conv_window_rollback_batched_if_lt`), falling back
    /// to per-layer dispatches otherwise. Does not insert a trailing barrier so
    /// callers with disjoint downstream work (MTP or DFlash2) can overlap it
    /// with the rollback.
    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_rollback_selected(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &DecodeState,
        sp: &super::model::SpecScratch,
        m: usize,
        accepted: &Tensor,
        keep_rows: &Tensor,
    ) -> Result<()> {
        if m <= 1 {
            return Ok(());
        }
        let cfg = &self.config;
        let heads = cfg.linear_num_value_heads;
        let per_state = heads * GDN_HEAD_DIM * GDN_HEAD_DIM;
        #[cfg(target_os = "linux")]
        let replay_done = if !sp.state_before.is_empty() {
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
                        let (xb, xo) = sp.conv_in[idx].binding();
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
                        let _ = xb;
                    }
                }
                if align_ok {
                    if sp.rollback_ptrs_tag.load(std::sync::atomic::Ordering::Relaxed)
                        != tag
                    {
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
                                // slot = 0 reads win[1], writes win[0]
                                conv_addrs[0].push(w1_addr);
                                conv_addrs[0].push(x_addr);
                                conv_addrs[0].push(w0_addr);
                                // slot = 1 reads win[0], writes win[1]
                                conv_addrs[1].push(w0_addr);
                                conv_addrs[1].push(x_addr);
                                conv_addrs[1].push(w1_addr);
                                gi += 1;
                            }
                        }
                        sp.rollback_copy_ptrs
                            .write_bytes(bytemuck::cast_slice(&copy_addrs))?;
                        sp.rollback_conv_ptrs[0]
                            .write_bytes(bytemuck::cast_slice(&conv_addrs[0]))?;
                        sp.rollback_conv_ptrs[1]
                            .write_bytes(bytemuck::cast_slice(&conv_addrs[1]))?;
                        sp.rollback_ptrs_tag
                            .store(tag, std::sync::atomic::Ordering::Relaxed);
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

    /// Host-driven rollback of trunk GDN and PLE recurrent states to `accepted`
    /// of `m` verified rows (used when a stop token truncates generation before
    /// the GPU-accepted prefix).
    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_rollback_host(
        &self,
        ctx: &MetalContext,
        pass: &crate::metal::ComputePass<'_>,
        state: &DecodeState,
        sp: &super::model::SpecScratch,
        accepted: usize,
        m: usize,
    ) -> Result<()> {
        let cfg = &self.config;
        let heads = cfg.linear_num_value_heads;
        let per_state = heads * GDN_HEAD_DIM * GDN_HEAD_DIM;
        #[cfg(target_os = "linux")]
        let replay_done = if !sp.state_before.is_empty() {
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

    /// Encodes the draft pass that follows a verify pass of `m` rows at
    /// `pos0` (its first input `pending`), without committing. Nothing about the accepted count is known
    /// on the host: the pass decides it (`spec_accept`) and its dispatches
    /// read the control words. It rolls the recurrent state back to the
    /// accepted prefix, sets the head's hidden to the accepted row's trunk
    /// hidden, catches the head up on every verified row (ids are the trunk's
    /// draws: the accepted rows' successors, garbage past them) and chains
    /// `chain` proposals into the spec scratch.
    #[allow(clippy::too_many_arguments)]
    fn encode_draft_selected<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        pos0: usize,
        pending: u32,
        m: usize,
        chain: usize,
        params: &SamplingParams,
        draw0: usize,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.config;
        let wide = cfg.hc_width();
        let ratio = cfg.indexer.compress_ratio;
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no draft head"))?;
        let mst =
            state.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head state"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let verify_limit = self.verify_max_drafts();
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
        pass.set_label("draft");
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

        // Rollback to the accepted prefix. With every draft accepted the
        // state is already right: replay / mid-state copy skips and conv
        // rollback skips. No trailing barrier is needed because trunk GDN
        // and PLE buffers are disjoint from MTP and DFlash2 buffers; the
        // pass's later barriers and trailing `signal_done` order everything
        // before the next verify pass.
        if m > 1 {
            self.encode_trunk_rollback_selected(
                ctx, &pass, state, sp, m, &accepted, &keep_rows,
            )?;
        }
        // In hybrid mode (both DFlash2 and `blk.40` MTP loaded), keep
        // DFlash2's sliding KV ring synchronized on accepted verify rows while
        // MTP drafts so switching back to DFlash2 is seamless.
        if let (Some(df), Some(dst), Some(dsc)) =
            (&self.weights.dflash2, &state.dflash2, &s.dflash2)
        {
            df.materialize_ctx(
                ctx,
                &pass,
                dst,
                dsc,
                &dsc.aux_verify,
                m,
                Arg::Gpu(&keep_rows),
                pos0,
                0,
                &s.dequant,
            )?;
            pass.level_barrier(&[&s.dequant])?;
        }

        // With a paged embedding the head's row before this pass pairs its
        // input hidden with the pending token, the previous step's new draw,
        // which it embedded from its narrow rows: a token outside them took
        // zeros, so that row is rewritten from the pending token's staged row
        // before the hidden moves on. (One row rounds a little differently
        // from the catch-up's rows: inside them the row stays as written.)
        let rope = Rope::Delta(state.rope_delta);
        let x_staged = self.weights.embed_paged.is_some();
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

        // The head's next input: the trunk hidden of the accepted row.
        let hidden = capacity.hyper.view(0, &[m, wide])?;
        copy_row(ctx, &pass, &hidden, Arg::Gpu(&accepted), &mst.hidden)?;
        // Catch-up over every verified row; the head's caches are position
        // indexed, so the rows past the accepted one are overwritten by the
        // chain (and by the next step) before anything valid reads them.
        // Every row here is a generated token: its rotary position is the
        // sequence index plus the prompt's delta, and no image row applies.
        let ps = capacity.rows(m)?;
        // With a paged embedding an accepted draw is the next verify input,
        // whose exact row the pass staged; only the others take the head's
        // narrow rows (the new draw's row is rewritten by the next pass).
        if x_staged {
            self.embed_draws_staged(
                ctx,
                &pass,
                &draws,
                &capacity.ids.view(0, &[m])?,
                &ps,
            )?;
        }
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
                    // Step 0: always runs ungated (proposal 0 is always verified).
                    self.hc_read_batched(ctx, &pass, &mtp.mixer, &last, s, &ps1)?;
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
                        s,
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

                    // Step 1: always runs ungated; writes draft_probs[1] which
                    // decides whether steps 2..chain survive.
                    self.hc_read_batched(ctx, &pass, &mtp.mixer, &last, s, &ps1)?;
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
                        s,
                        sp,
                        &head_params,
                        draft_step(draw0 + 1),
                        1,
                        true,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens, &sp.draft_probs])?;

                    // Steps i = 2..chain: each gated step bundles mtp_block(i-1)
                    // + hc_read(i) + draft_head_logits(i) + draft_draw(i) behind
                    // one spec_draft_gate_many dispatch so dead chain steps
                    // execute zero GPU work.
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
                        self.hc_read_batched(ctx, &pass, &mtp.mixer, &last, s, &ps1)?;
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
                            s,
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
                        let mut padded = vec![[0u32, 1u32, 1u32]; GATE_SLOTS];
                        padded[..recorded.len()].copy_from_slice(&recorded);
                        spec_slice.write_bytes(bytemuck::cast_slice(&padded))?;
                        prev_out = out;
                    }
                }
            } else {
                for (i, (pos, block, count)) in chain_words.iter().enumerate() {
                    // Head: mixer over the last residual row, the head's LM head
                    // (the trunk's, or its 4-bit copy), argmax.
                    self.hc_read_batched(ctx, &pass, &mtp.mixer, &last, s, &ps1)?;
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
                        s,
                        sp,
                        &head_params,
                        draft_step(draw0 + i),
                        i,
                        gated,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    if i + 1 < chain {
                        // Chain: the head's own residual stands in for the trunk
                        // hidden of the token it just proposed, at position
                        // pos0 + accepted + 1 + i (the GPU knows which).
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

    /// Encodes a host-driven draft pass without committing: optional rollback
    /// of the recurrent state to `accepted` of `m` verified rows, the head's
    /// catch-up over `rows` rows (`hidden` rows paired with the ids in the
    /// spec scratch's `mtp_ids`, head positions from `pos0`; with a paged
    /// embedding the caller also stages their rows, see
    /// [`Self::stage_draft_rows`]), `keep` copied
    /// into the state's hidden, and `drafts` chained proposals from the
    /// residual of catch-up row `chain_row` (chain positions follow it) into
    /// the spec scratch. Used for the
    /// first proposals of a request, for rolling back past the GPU's count,
    /// and as the reference the GPU-selected pass is tested against.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_draft<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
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
        let cfg = &self.config;
        let wide = cfg.hc_width();
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no draft head"))?;
        let mst =
            state.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no draft head state"))?;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let capacity = s
            .prefill
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
        let head_params = draft_params(params);
        ensure!(rows <= self.verify_max_drafts() + 1, "too many catch-up rows");
        ensure!(
            drafts == 0 || chain_row < rows,
            "drafts need a catch-up row to follow"
        );

        let pass = ctx.begin_concurrent()?;
        pass.set_label("draft");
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
            // Generated tokens only (see `encode_draft_selected`).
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
                self.weights.embed_paged.is_some(),
            )?;
            if drafts > 0 {
                let hyper = ps.mtp_hyper.as_ref().expect("draft head scratch");
                let ps1 = capacity.rows(1)?;
                let mut last = hyper.view(chain_row * wide, &[1, wide])?;
                for i in 0..drafts {
                    // Head: mixer over the last residual row, the head's LM
                    // head (the trunk's, or its 4-bit copy), argmax.
                    let gated = self.draft_gated_for(drafts, false);
                    self.hc_read_batched(ctx, &pass, &mtp.mixer, &last, s, &ps1)?;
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
                        s,
                        sp,
                        &head_params,
                        draft_step(draw0 + i),
                        i,
                        gated,
                    )?;
                    pass.level_barrier(&[&sp.draft_tokens])?;
                    if i + 1 < drafts {
                        // Chain: the head's own residual stands in for the trunk
                        // hidden of the token it just proposed.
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

    /// Initial DFlash2 draft block right after prefill: context KV for
    /// `0..state.pos` is already materialized, so feed `[first, MASK, ...]`
    /// starting at `state.pos` to propose `drafts` tokens at
    /// `state.pos + 1 ..= state.pos + drafts`.
    #[allow(clippy::too_many_arguments)]
    fn draft_initial_dflash2(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        s: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        _step0: usize,
    ) -> Result<Vec<u32>> {
        let drafts = drafts.min(self.max_drafts());
        // Prefill leaves the final hidden row unpaired. Even a turn with
        // just one more draw must fill that row before a later MTP resume.
        let hybrid = self.weights.mtp.is_some() && state.mtp.is_some();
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
        pass.set_label("dflash2_initial");
        #[cfg(target_os = "linux")]
        pass.set_short();
        if drafts > 0 {
            let df = self
                .weights
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 weights"))?;
            let dst = state
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 state"))?;
            let dsc = s
                .dflash2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no DFlash2 scratch"))?;
            let h = self.config.hidden_size;
            let block_len = df.config.attn_block_len(drafts);
            let mut block_ids_host = vec![df.config.mask_token_id; block_len];
            block_ids_host[0] = first;
            dsc.block_ids
                .view(0, &[block_len])?
                .write_bytes(bytemuck::cast_slice(&block_ids_host))?;
            if let Some(paged) = &self.weights.embed_paged {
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
                &self.weights.lm_head,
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
        // In hybrid mode, also write `blk.40`'s cache row at `state.pos - 1`
        // pairing `mst.hidden` with `first` so `MtpState` stays bit-identical
        // to standalone MTP if the session switches to MTP later.
        if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
            let capacity = s
                .prefill
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
            let wide = self.config.hc_width();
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
                self.weights.embed_paged.is_some(),
            )?;
        }
        s.sync.signal_done(&pass)?;
        let done = pass.end()?.commit()?.wait_retain_polled()?;
        if profiling() {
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

    /// GPU-selected DFlash2 draft pass queued directly behind a verify pass:
    /// decides `accepted` on GPU (`spec_accept`), rolls back trunk GDN/PLE
    /// recurrent state, materializes the accepted verified rows' auxiliary
    /// hidden states into the 5-layer sliding KV ring, and (when `chain > 0`)
    /// runs one parallel causal DFlash2 block for `chain` new proposals.
    #[allow(clippy::too_many_arguments)]
    fn encode_dflash2_selected<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        pos0: usize,
        pending: u32,
        m: usize,
        chain: usize,
        params: &SamplingParams,
        x_pre_staged: bool,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let ratio = cfg.indexer.compress_ratio;
        let df = self
            .weights
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no DFlash2 weights"))?;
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
        let verify_limit = self.verify_max_drafts();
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
        pass.set_label("dflash2_draft");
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

        // Roll back trunk GDN and PLE recurrent states to the accepted prefix
        // using the batched 2-dispatch kernels. No trailing barrier is needed
        // before `materialize_ctx` because trunk recurrent buffers are
        // disjoint from DFlash2's scratch and sliding KV ring; `signal_done`
        // at the end of the pass orders everything before the next verify pass.
        self.encode_trunk_rollback_selected(
            ctx, &pass, state, sp, m, &accepted, &keep_rows,
        )?;

        // Materialize accepted verify rows into the 5-layer DFlash2 KV ring.
        df.materialize_ctx(
            ctx,
            &pass,
            dst,
            dsc,
            &dsc.aux_verify,
            m,
            Arg::Gpu(&keep_rows),
            pos0,
            0,
            &s.dequant,
        )?;

        if let Some(pos_word) = slot0_pos {
            let block_len = df.config.attn_block_len(chain);
            if !x_pre_staged {
                crate::kernels::dflash2::fill_block_ids_u32(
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
            let rng_step = dst.next_rng_step(chain);
            df.encode_draft_block(
                ctx,
                &pass,
                dst,
                dsc,
                &self.weights.lm_head,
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
        // In hybrid mode, keep `blk.40` MTP's KV + indexer caches and `hidden`
        // synchronized with `mtp_block_caches` (no query, attention, o_proj,
        // MoE, or LM head) so switching to MTP incurs zero catch-up stall.
        if let (Some(mtp), Some(mst)) = (&self.weights.mtp, &state.mtp) {
            let wide = cfg.hc_width();
            let rope = Rope::Delta(state.rope_delta);
            let x_staged = self.weights.embed_paged.is_some();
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

    /// Host-driven rollback of trunk GDN and PLE recurrent states to `accepted`
    /// of `m` verified rows when a DFlash2 generation stops on a token before
    /// the GPU-accepted prefix.
    fn encode_trunk_rollback_only<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &DecodeState,
        s: &Scratch,
        accepted: usize,
        m: usize,
    ) -> Result<EncodedPass<'a>> {
        let cfg = &self.config;
        let sp = s.spec.as_ref().ok_or_else(|| anyhow::anyhow!("no spec scratch"))?;
        let pass = ctx.begin_concurrent()?;
        pass.set_label("dflash2_rollback");
        #[cfg(target_os = "linux")]
        pass.set_short();
        self.encode_trunk_rollback_host(ctx, &pass, state, sp, accepted, m)?;
        if let Some(mst) = &state.mtp {
            let capacity = s
                .prefill
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("prefill scratch missing"))?;
            let wide = cfg.hc_width();
            let keep = capacity.hyper.view(accepted * wide, &[wide])?;
            copy_words(ctx, &pass, &keep, &mst.hidden)?;
        }
        s.sync.signal_done(&pass)?;
        pass.end()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/qwen4exp/spec.rs"]
mod tests;
