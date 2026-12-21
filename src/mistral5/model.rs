//! Resident Nano requests share projections and on-device expert routing.
//! In the small-memory path a router fence makes just the ten selected
//! expert IDs visible before reusing the previous layer's staging buffers.

use super::{CONTEXT, ROWS, VOCAB, weights::*};
mod ane;
mod spec;
use crate::ane_ffn::{DEFAULT_PENDING_RING, PendingRing};
use crate::engine::{
    BatchRow, CountsSlot, RowsInFlight, RowsStepTiming, VerifyBlock, prefill,
    rows::{self, Layout},
    scheduling,
};
use crate::{
    engine::{
        DecodeStateApi, Draw, LanguageModel, LoadOptions, PrefixVisitor, ScratchApi,
        Segment, SnapshotApi,
    },
    kernels::sample::{SamplerScratch, SamplingParams, sample_f32},
    metal::{
        Buffer, ComputePass, EncodedPass, Grid, MetalContext, MslVersion, Param,
        PendingPass,
    },
    tensor::{DType, Tensor},
};
use anyhow::{Result, ensure};
use spec::{DraftHead, MAX_DRAFTS, MtpScratch, Verified};
use std::{io::Read as IoRead, path::Path};

const GDP_WORDS: usize = 24 * 64 * 128 + 3 * (3072 + 9216 + 4608);
// Split-K MQA for short runs: up to MQA_SPLIT_MAX_RUN_LEN rows per run
// (scratch sized for MQA_PARTIAL_ROWS = ROWS so full verify batches fit),
// eight position splits, and 258 partial floats (peak, denominator, 256
// values) per (row, head, split). Only used when the longest key count in
// the run reaches MQA_SPLIT_MIN_LEN.
const MQA_SPLITS: usize = 8;
const MQA_SPLIT_MIN_LEN: usize = 256;
const MQA_SPLIT_MAX_RUN_LEN: usize = 4;
const MQA_PARTIAL_ROWS: usize = ROWS;
const MQA_PARTIAL_ROW_WORDS: usize = 16 * MQA_SPLITS * 258;
const MQA_PARTIAL_WORDS: usize = MQA_PARTIAL_ROWS * MQA_PARTIAL_ROW_WORDS;
const RECURRENT: usize = 32 * GDP_WORDS;
const EXPERT_WIDTH: usize = 10 * 4096;
const KV_WIDTHS: [usize; 3] = [256, 256, 128];
const LAYER_BYTES: usize = (256 + 256 + 128) * 4;
const TOKEN_BYTES: usize = 8 * LAYER_BYTES;

fn parse_row_factor_override(var: &str) -> Option<usize> {
    match std::env::var(var).ok().as_deref() {
        None | Some("") => None,
        Some("1") => Some(1),
        Some("2") => Some(2),
        Some("4") => Some(4),
        Some(other) => {
            eprintln!(
                "{var}={other}: unknown value (expected 1, 2, or 4), using default"
            );
            None
        }
    }
}

/// Output rows per subgroup for decode `nano_linear` (`LILY_NANO_LINEAR_R`:
/// `1`, `2`, or `4`; default `2` on matrix-unit GPUs, `1` elsewhere).
fn nano_linear_r(ctx: &MetalContext) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_row_factor_override("LILY_NANO_LINEAR_R"))
        .unwrap_or(if ctx.matrix_units() { 2 } else { 1 })
}

/// Output rows per subgroup for decode `nano_gdp_proj1` (`LILY_NANO_GDP_R`:
/// `1`, `2`, or `4`; default `2` on matrix-unit GPUs, `1` elsewhere).
fn nano_gdp_r(ctx: &MetalContext) -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_row_factor_override("LILY_NANO_GDP_R"))
        .unwrap_or(if ctx.matrix_units() { 2 } else { 1 })
}

/// Output rows per subgroup for decode `nano_expert` (`LILY_NANO_EXPERT_R`:
/// `1`, `2`, or `4`; default `4`).
fn nano_expert_r() -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_row_factor_override("LILY_NANO_EXPERT_R"))
        .unwrap_or(4)
}

/// 16-row tile for prefill `nano_matrix` (`LILY_NANO_MATRIX_R16`:
/// `0` always uses the 32-row `nano_matrix`, `1` always uses the
/// spill-free `nano_matrix_r16`; default: r16 when `rows <= 128`,
/// where its extra workgroups win, else the 32-row tile).
fn nano_matrix_r16(rows: usize) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| {
        match std::env::var("LILY_NANO_MATRIX_R16").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        }
    }) {
        Some(v) => v,
        None => rows <= 128,
    }
}

/// Toggle multi-subgroup shared-LUT `nano_mx_fast` (`LILY_NANO_MX_FAST`:
/// `0` or `1`; default `1`).
fn nano_mx_fast() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| match std::env::var("LILY_NANO_MX_FAST").ok().as_deref() {
        None | Some("") | Some("1") => true,
        Some("0") => false,
        Some(other) => {
            eprintln!(
                "LILY_NANO_MX_FAST={other}: unknown value (expected 0 or 1), using default 1"
            );
            true
        }
    })
}

/// Toggle split-K sparse attention (`LILY_NANO_MQA_SPLIT`: `0` or `1`;
/// default `1`). The single-workgroup `nano_mqa` stays the fallback.
fn nano_mqa_split() -> bool {
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| match std::env::var("LILY_NANO_MQA_SPLIT").ok().as_deref() {
        None | Some("") | Some("1") => true,
        Some("0") => false,
        Some(other) => {
            eprintln!(
                "LILY_NANO_MQA_SPLIT={other}: unknown value (expected 0 or 1), using default 1"
            );
            true
        }
    })
}

// Each pending token plus one draft needs two activation rows and one
// checkpoint. Borrow only the unused tail of a prefill buffer. Short
// verification never uses matrix scratch, even when it backs the scores.
fn replay_slots(words: usize, width: usize) -> usize {
    (words / (RECURRENT + 2 * width)).min(scheduling::DEFAULT_MAX_BATCH).min(ROWS / 2)
}

// Only two-token runs write checkpoints. Their starts are at least two
// rows apart even when interleaved with singletons. A serial MTP run
// starts at zero and keeps its existing per-token stride.
fn replay_offset(packed: usize) -> usize {
    packed / 2 * RECURRENT
}

// MTP key j consumes token j+1. A prefix of length n contains n-1
// such pairs. Never persist a speculative entry just past that prefix.
fn kv_len(j: usize, tokens: usize) -> usize {
    tokens.saturating_sub(usize::from(j >= 24)) * KV_WIDTHS[j % 3]
}

pub struct Nano {
    w: Weights,
    ane: Option<ane::Prefill>,
    prefill_rows: usize,
    matrix: bool,
    draft_head: Option<DraftHead>,
    draft_gate: bool,
    adaptive_gate: bool,
    copy_limit: usize,
    placement: Placement,
    buffers: Vec<Buffer>,
    limit: Option<u64>,
    context: usize,
    format: String,
}
pub struct State {
    pos: usize,
    cap: usize,
    max_cap: usize,
    recurrent: Tensor,
    kv: Vec<Tensor>,
    verified: Option<Verified>,
}
pub struct Snapshot {
    pos: usize,
    recurrent: Tensor,
}
impl SnapshotApi for Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.recurrent.byte_len()
    }
    fn layout(&self) -> Result<Vec<Segment>> {
        Ok(layout(self.pos, &self.recurrent))
    }
}
fn layout(pos: usize, recurrent: &Tensor) -> Vec<Segment> {
    vec![
        Segment::Bytes((pos as u64).to_le_bytes().to_vec()),
        Segment::tensor(recurrent),
    ]
}

fn f32s(ctx: &MetalContext, n: usize) -> Result<Tensor> {
    Tensor::uninit(ctx, &[n], DType::F32)
}
impl DecodeStateApi for State {
    type Snapshot = Snapshot;
    fn pos(&self) -> usize {
        self.pos
    }
    fn capacity(&self) -> usize {
        self.cap
    }
    fn advance(&mut self, n: usize) {
        self.pos += n;
    }
    fn reset(&mut self) -> Result<()> {
        self.recurrent.zero_fill();
        self.verified = None;
        self.pos = 0;
        Ok(())
    }
    fn bytes(&self) -> usize {
        self.recurrent.byte_len() + self.kv.len() / 3 * LAYER_BYTES * self.cap
    }
    fn ensure_capacity(&mut self, ctx: &MetalContext, n: usize) -> Result<()> {
        if n <= self.cap {
            return Ok(());
        }
        ensure!(
            n <= self.max_cap,
            "Mistral 5 Nano context exceeds {} tokens",
            self.max_cap
        );
        let cap = n.max(2 * self.cap).min(self.max_cap);
        let mut kv = Vec::new();
        let count = if self.recurrent.numel() > RECURRENT { 27 } else { 24 };
        for j in 0..count {
            let width = KV_WIDTHS[j % 3];
            let buf = f32s(ctx, width * cap)?;
            if self.pos > 0 {
                crate::engine::cache::copy_prefix(
                    &self.kv[j],
                    &buf,
                    kv_len(j, self.pos),
                )?;
            }
            kv.push(buf);
        }
        self.kv = kv;
        self.cap = cap;
        Ok(())
    }
    fn snapshot(&self, ctx: &MetalContext) -> Result<Snapshot> {
        Ok(Snapshot {
            pos: self.pos,
            recurrent: Tensor::from_bytes(
                ctx,
                self.recurrent.contents(),
                &[self.recurrent.numel()],
                DType::F32,
            )?,
        })
    }
    fn restore(&mut self, _: &MetalContext, s: &Snapshot) -> Result<()> {
        ensure!(s.pos <= self.cap, "snapshot exceeds cache");
        self.recurrent.write_bytes(s.recurrent.contents())?;
        self.verified = None;
        self.pos = s.pos;
        Ok(())
    }
    fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(layout(self.pos, &self.recurrent))
    }

    fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(written <= CONTEXT, "invalid Nano prefix length");
        for (i, t) in self.kv.iter().enumerate() {
            let len = kv_len(i, tokens);
            visitor.rows(t, 0, len, kv_len(i, written) - len, 1)?;
        }
        Ok(())
    }
    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        src: &Self,
        n: usize,
    ) -> Result<()> {
        ensure!(n <= src.pos, "prefix exceeds source");
        self.ensure_capacity(ctx, n)?;
        if n > 0 {
            for (j, (to, from)) in self.kv.iter().zip(&src.kv).enumerate() {
                crate::engine::cache::copy_prefix(from, to, kv_len(j, n))?;
            }
        }
        Ok(())
    }
}

pub struct Scratch {
    spec: Option<MtpScratch>,
    batch_replay: Option<Tensor>,
    next: Tensor,
    inputs: Tensor,
    logits: Tensor,
    batch_logits: Tensor,
    draws: Tensor,
    session_samplers: Vec<SamplerScratch>,
    sampler: SamplerScratch,
    wide: Tensor,
    x: Tensor,
    update: Tensor,
    shortcut: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    beta: Tensor,
    decay: Tensor,
    mixed: Tensor,
    iq: Tensor,
    ik: Tensor,
    iw: Tensor,
    scores: Tensor,
    selected: Tensor,
    router: Tensor,
    ids: Tensor,
    weights: Tensor,
    latent: Tensor,
    mid: Tensor,
    expert: Tensor,
    groups: Tensor,
    split: Option<Tensor>,
    mqa_partial: Tensor,
    routed: Tensor,
}
impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next
    }
    fn logits(&self) -> &Tensor {
        &self.logits
    }
    fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}
impl crate::engine::ModelState for Nano {
    type State = State;
    type Scratch = Scratch;
}

impl crate::engine::MemoryPolicy for Nano {
    fn weight_buffers(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }

    fn extra_resident_bytes(&self) -> usize {
        self.ane.as_ref().map_or(0, |a| a.non_vulkan)
    }

    fn memory_limit(&self) -> Option<u64> {
        self.limit
    }

    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some(
            (capacity * self.bytes_per_token()
                + (1 + checkpoints) * self.state_words() * 4) as u64,
        )
    }

    fn cache_budget_floor(&self) -> Option<usize> {
        Some(2 * self.state_words() * 4 + 4096 * self.bytes_per_token())
    }

    fn kv_format_name(&self) -> &'static str {
        "f32"
    }

    fn bytes_per_token(&self) -> usize {
        TOKEN_BYTES + usize::from(self.w.mtp.is_some()) * LAYER_BYTES
    }

    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.prefill_rows)
    }
}

impl crate::engine::Persistence for Nano {
    fn persistence_format(&self) -> Option<String> {
        Some(self.format.clone())
    }

    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn IoRead,
    ) -> Result<Snapshot> {
        let mut bytes = [0; 8];
        r.read_exact(&mut bytes)?;
        let pos = usize::try_from(u64::from_le_bytes(bytes))?;
        ensure!(pos <= CONTEXT, "invalid Nano snapshot position");
        let recurrent = f32s(ctx, self.state_words())?;
        recurrent.fill_from(r)?;
        crate::engine::expect_layout_end(r, "snapshot")?;
        Ok(Snapshot { pos, recurrent })
    }
}

impl crate::engine::Prefill for Nano {
    fn ane_window(&self) -> Option<(usize, usize, &str)> {
        self.ane
            .as_ref()
            .map(|a| (a.min_rows, self.prefill_rows, a.driver_key.as_str()))
    }
    fn set_ane_min_rows(&mut self, rows: usize) {
        if let Some(a) = &mut self.ane {
            a.min_rows = rows;
        }
    }

    fn finish_ane_calibration(&mut self, rows: usize) {
        // Probe overrides are restored before this call. Changing the final
        // cutoff can change rounding and therefore expert routing.
        if let Some(a) = &mut self.ane
            && a.min_rows != rows
        {
            self.format.push_str(&format!("-min-{rows}"));
            if rows > self.prefill_rows {
                self.ane = None;
            } else {
                a.min_rows = rows;
            }
        }
    }

    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "token outside Nano vocabulary"
        );
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, self.prefill_rows, &|| false, |chunk, last| {
            let input = s.inputs.view(0, &[chunk.len()])?;
            input.write_bytes(bytemuck::cast_slice(chunk))?;
            let sample = if last { draw.map(|d| (0, d)) } else { None };
            if let Some(ane) = self.ane.as_ref().filter(|a| chunk.len() >= a.min_rows) {
                let run = || -> Result<()> {
                    let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
                    let pass =
                        self.encode(ctx, state, s, &input, sample, Some(&mut ring))?;
                    ring.push(pass.commit()?)?;
                    ring.wait_all()
                };
                // With more programs than ring slots, a fence error can
                // surface mid-encode, after importing a later semaphore
                // whose GPU wait will never be submitted. Retire the batch.
                run().inspect_err(|_| ane.quarantine())?;
            } else {
                self.encode(ctx, state, s, &input, sample, None)?.commit()?.wait()?;
            }
            state.advance(chunk.len());
            Ok(())
        })?;
        Ok(())
    }

    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        s: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::engine::media::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Mistral 5 Nano supports text only");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        prefill::chunks(tokens, self.prefill_rows, stop, |chunk, _| {
            self.prefill(ctx, state, s, chunk, None)
        })
    }
}

impl rows::BatchScratch for Scratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::Buffers {
            tokens: &self.inputs,
            logits: &self.batch_logits,
            draws: &self.draws,
        }
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        self.session_samplers.get(slot)
    }
}

impl rows::DeviceGraph for Nano {
    fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        s: &Scratch,
        layout: rows::Layout<'_, Self::State>,
        ids: &Tensor,
    ) -> Result<crate::metal::ComputePass<'c>> {
        let ids = ids.view(0, &[layout.len()])?;
        let replay = match layout {
            Layout::Blocks(_) => s.batch_replay.as_ref(),
            _ => None,
        };
        let g = self.target_rows(ctx, &layout, s, &ids, replay, None)?;
        g.read(s, &self.w.readout, &s.x)?;
        g.linear(&self.w.output, &s.x, &s.batch_logits, false)?;
        Ok(g.pass)
    }
}

impl crate::engine::Scheduling for Nano {
    fn max_batch_rows(&self) -> usize {
        // Streaming can wait for the router mid-pass. MTP needs shifted KV
        // pairs and a previous hidden vector that only serial passes update.
        if self.placement == Placement::Resident
            && self.limit.is_none()
            && self.w.mtp.is_none()
        {
            scheduling::DEFAULT_MAX_BATCH
        } else {
            0
        }
    }

    rows::device_batch!();

    fn max_verify_batch_rows(&self, sc: &Scratch) -> usize {
        sc.batch_replay.as_ref().map_or(0, |t| 2 * (t.numel() / RECURRENT))
    }

    fn max_verify_block_drafts(&self) -> usize {
        1
    }

    fn verify_batch(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        blocks: &mut [VerifyBlock<'_, State>],
    ) -> Result<Vec<u32>> {
        rows::verify(self, ctx, sc, blocks)
    }

    fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        sc: &mut Scratch,
        block: &mut VerifyBlock<'_, State>,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        rows::finish_block(sc, block, draws, kept)?;
        // Sparse keys and values append by position. Only the GDP histories
        // and matrices need restoring if the draft was discarded.
        if kept < draws.len() {
            let Some(replay) = &sc.batch_replay else {
                anyhow::bail!("missing Nano batch replay scratch");
            };
            let saved = replay.view(replay_offset(offset), &[RECURRENT])?;
            crate::engine::cache::blit_tensors(
                ctx,
                std::iter::once((&saved, &block.row.state.recurrent)),
            )?;
        }
        Ok(())
    }

    fn resize_session_slots(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        slots: usize,
    ) -> Result<()> {
        scheduling::resize_slots(&mut scratch.session_samplers, slots, || {
            SamplerScratch::new(ctx, VOCAB)
        })
    }

    fn move_sampler_counts(
        &self,
        ctx: &MetalContext,
        scratch: &mut Scratch,
        from: CountsSlot,
        to: CountsSlot,
    ) -> Result<()> {
        rows::ensure_slot(self, ctx, scratch, to)?;
        scheduling::swap_session_sampler(
            &mut scratch.sampler,
            &mut scratch.session_samplers,
            from,
            to,
        )
    }

    // A streaming step submits intermediate passes. Never encode it ahead
    // of the previous draw or across a checkpoint boundary.
    fn uses_adaptive_decode(&self) -> bool {
        self.placement != Placement::Resident
    }
}

impl crate::engine::Speculation for Nano {
    fn default_mtp_drafts(&self, _: &MetalContext) -> usize {
        if crate::spec_control::adaptive_depth_env() {
            self.max_drafts()
        } else {
            self.max_drafts().min(2)
        }
    }

    fn max_drafts(&self) -> usize {
        if self.w.mtp.is_some() { MAX_DRAFTS } else { 0 }
    }

    fn max_copy_drafts(&self) -> usize {
        self.copy_limit
    }

    fn supports_sampled_copy(&self) -> bool {
        self.w.mtp.is_some()
    }

    fn set_copy_draft_dists(
        &self,
        scratch: &mut Scratch,
        drafts: &[u32],
    ) -> Result<()> {
        let Some(spec) = &scratch.spec else {
            anyhow::bail!("Nano MTP is not loaded");
        };
        spec.dists.write_point_mass(drafts)
    }
    // The GPU decides how far to draft from the current chain. A
    // second controller would cap it using the previous step's result.
    fn self_gating_drafts(&self, _: &State, drafts: usize) -> bool {
        self.adaptive_gate && self.draft_gate && drafts > 1
    }

    fn serial_draft_ramp(&self) -> bool {
        true
    }

    fn verifies_plain_steps(&self) -> bool {
        true
    }

    fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        scratch: &mut Scratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        self.propose(ctx, state, scratch, first, drafts, params, step0)
    }

    fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut State,
        scratch: &mut Scratch,
        pending: u32,
        drafts: &[u32],
        params: &SamplingParams,
        step0: usize,
        next_drafts: usize,
    ) -> Result<(Vec<u32>, PendingPass<'a>)> {
        self.verify_rows(
            ctx,
            state,
            scratch,
            pending,
            drafts,
            params,
            step0,
            next_drafts,
        )
    }

    fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        scratch: &mut Scratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        self.finish_rows(ctx, state, scratch, accepted, propose)
    }
}

impl LanguageModel for Nano {
    const MODEL_ID: &'static str = "mistral-5-nano";

    fn load(ctx: &MetalContext, dir: &Path, o: &LoadOptions) -> Result<Self> {
        crate::instance::acquire()?;
        ensure!(
            o.mmproj.is_none() && o.dflash2.is_none() && o.loop_sidecar.is_none(),
            "Mistral 5 Nano does not support sidecars"
        );
        let budget = o
            .memory_limit
            .unwrap_or(u64::MAX)
            .min(ctx.heap_budget().unwrap_or(ctx.recommended_working_set() as u64));
        // Reserve the requested session including recurrent checkpoints.
        // 58 GB covers the 57.91 GB resident weights and device scratch.
        let checkpoints = o.session_checkpoints.unwrap_or(0);
        let fixed = (RECURRENT * 4 * (1 + checkpoints)) as u64;
        let requested =
            o.session_context.as_ref().map_or(0, |s| s.max_seq.min(CONTEXT));
        ensure!(
            budget >= 11_000_000_000,
            "Mistral 5 Nano needs at least 11 GB even with streamed experts"
        );
        let session = fixed + (requested * TOKEN_BYTES) as u64;
        let fit = if budget >= 60_000_000_000u64.max(58_000_000_000 + session) {
            MOE_LAYERS * 512
        } else {
            // Keep headroom for the page cache on a machine with no
            // explicit process limit. Dense weights alone take 9.98 GB.
            let target = budget
                .min(ctx.recommended_working_set().saturating_sub(6 << 30) as u64);
            ((target.saturating_sub(10_500_000_000 + session) / EXPERT_BYTES) as usize)
                .clamp(ROWS * 10, MOE_LAYERS * 512 - 1)
        };
        let slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .or(o.expert_slots)
            .unwrap_or(fit);
        let placement = Placement::plan(slots.min(fit))?;
        eprintln!("Mistral 5 Nano: BF16 and MXFP4, experts {placement:?}");
        // The extra resident bank, projections, three rollback rows and
        // logits occupy under 2.1 GB. Never evict the target for a drafter.
        let mtp_fixed = (3072 * 4 * (1 + checkpoints)) as u64;
        let mtp_state = mtp_fixed + (requested * LAYER_BYTES) as u64;
        let mtp_budget = 60_300_000_000 + session + mtp_state;
        let mtp = o.mtp_drafts > 0
            && placement == Placement::Resident
            && budget >= mtp_budget;
        super::check_config(dir, mtp)?;
        if o.mtp_drafts > 0 {
            eprintln!(
                "Mistral 5 Nano MTP: {}",
                if mtp { "resident" } else { "off (memory budget)" }
            );
        }
        let mut hash = crate::sha256::Sha256::new();
        for name in
            ["params.json", "consolidated.safetensors.index.json", "tekken.json"]
        {
            hash.update(&std::fs::read(dir.join(name))?);
        }
        let format =
            format!("mistral5-nano-f32-v1-{}", crate::sha256::hex(&hash.finish()));
        let mut format = if mtp { format!("{format}-mtp-v1") } else { format };
        let recording = ctx.record_buffers()?;
        let w = Weights::load(ctx, dir, placement, mtp)?;
        let draft_head = if mtp
            && budget >= mtp_budget + DraftHead::BYTES
            && std::env::var_os("LILY_NANO_BF16_DRAFT").is_none()
        {
            eprintln!("Mistral 5 Nano MTP: Q4 draft projection");
            Some(DraftHead::pack(ctx, &w.output)?)
        } else {
            None
        };
        // Keep the compact draft head and the requested context ahead of
        // optional wider copies. No extra scratch on a streamed model.
        let draft_gate =
            mtp && std::env::var("LILY_DRAFT_GATE").map_or(true, |v| v != "0");
        let copy_limit = if !mtp {
            0
        } else if crate::spec_control::context_copy_env() {
            let packed = if draft_head.is_some() { DraftHead::BYTES } else { 0 };
            spec::copy_window(budget.saturating_sub(mtp_budget + packed))
        } else {
            MAX_DRAFTS
        };
        if mtp {
            eprintln!(
                "Mistral 5 Nano MTP: confidence gate {draft_gate}, verification up to {} rows",
                copy_limit + 1
            );
        }
        let buffers = recording.finish();
        // Do not trade away the requested session, MTP or the copy window
        // for optional prefill buffers. The score array alone is 4 MiB/row.
        let reserve = fixed
            + spec::extra_scratch(copy_limit)
            + if mtp { (192 << 20) + mtp_fixed } else { 64 << 20 };
        let free = budget.saturating_sub(ctx.current_allocated() as u64 + reserve);
        let session_bytes =
            (requested.max(4) * (TOKEN_BYTES + usize::from(mtp) * LAYER_BYTES)) as u64;
        let spare = free.saturating_sub(session_bytes);
        // Imported surfaces consume GPU heap. Kernel-side program weights
        // count against physical RAM and any explicit process limit only.
        let host_spare = o
            .memory_limit
            .unwrap_or(u64::MAX)
            .saturating_sub(ctx.current_allocated() as u64 + reserve + session_bytes);
        let wide = ane::matrix_enabled(
            ctx.matrix_units(),
            std::env::var("LILY_NANO_MATRIX").ok().as_deref(),
        );
        let (prefill_rows, ane) = ane::plan(
            ctx,
            &w,
            placement,
            spare,
            host_spare,
            reserve + session_bytes,
            wide,
        );
        let scratch = ane::extra_scratch(prefill_rows);
        let extra = ane.as_ref().map_or(0, |a| a.non_vulkan);
        if let Some(a) = &ane {
            format.push_str(&a.cache_tag);
        }
        let matrix = prefill_rows >= 32 && wide;
        if matrix {
            // Rounding and the reduction order can affect routing. Keep
            // prefix caches separate even when the ANE is unavailable.
            format.push_str(&format!("-split-after-first-v1-{prefill_rows}"));
        }
        eprintln!("Mistral 5 Nano: prefill {prefill_rows} rows, split BF16 {matrix}");
        let available = budget
            .min(o.memory_limit.unwrap_or(u64::MAX).saturating_sub(extra as u64))
            .saturating_sub(ctx.current_allocated() as u64 + reserve + scratch);
        let context = CONTEXT.min(
            (available / (TOKEN_BYTES + usize::from(mtp) * LAYER_BYTES) as u64)
                as usize,
        );
        ensure!(context >= 4, "no room for a Nano session");
        Ok(Self {
            w,
            ane,
            prefill_rows,
            matrix,
            draft_head,
            draft_gate,
            adaptive_gate: crate::spec_control::adaptive_depth_env(),
            copy_limit,
            placement,
            buffers,
            limit: o.memory_limit,
            context,
            format,
        })
    }

    fn max_position_embeddings(&self) -> usize {
        self.context
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        vec![2]
    }

    fn vocab_size(&self) -> usize {
        VOCAB
    }

    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<State> {
        let mut state = State {
            pos: 0,
            cap: 0,
            max_cap: self.context,
            recurrent: Tensor::zeros(ctx, &[self.state_words()], DType::F32)?,
            verified: None,
            kv: Vec::new(),
        };
        state.ensure_capacity(ctx, capacity.max(1))?;
        Ok(state)
    }

    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _: usize,
    ) -> Result<Scratch> {
        let rows = ROWS.max(self.copy_limit + 1).max(self.prefill_rows);
        let f = |n| f32s(ctx, rows * n);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        // Only matrix projections and grouped experts use split. The
        // indexer finishes its projections before scoring and completes
        // selection before the next projection. Concurrent decode never
        // uses split, including when experts overlap attention.
        let split = self.matrix.then(|| f(ane::SPLIT_WORDS)).transpose()?;
        let score_words = rows.min(ane::SCORE_ROWS) * CONTEXT;
        let scores = match &split {
            Some(buf) if buf.numel() >= score_words => buf.view(0, &[score_words])?,
            _ => f32s(ctx, score_words)?,
        };
        let mid = f(EXPERT_WIDTH)?;
        let slots = crate::engine::Scheduling::max_batch_rows(self);
        let mut outputs = slots.max(1);
        let mut batch_replay = None;
        if slots > 1 {
            // Prefer the buffer with room for more concurrent proposals.
            // Narrow loads keep plain batching without a new allocation.
            for (buf, width) in [(&mid, EXPERT_WIDTH), (&scores, CONTEXT)] {
                let n = replay_slots(buf.numel(), width);
                if n >= 2 && 2 * n >= outputs {
                    outputs = 2 * n;
                    batch_replay = Some(buf.view(outputs * width, &[n * RECURRENT])?);
                }
            }
        }
        let batch_logits = f32s(ctx, outputs * VOCAB)?;
        Ok(Scratch {
            batch_replay,
            spec: self
                .w
                .mtp
                .as_ref()
                .map(|_| MtpScratch::new(ctx, self.copy_limit, self.prefill_rows))
                .transpose()?,
            next: u(2)?,
            inputs: u(rows)?,
            logits: batch_logits.view(0, &[VOCAB])?,
            batch_logits,
            draws: u(outputs)?,
            session_samplers: Vec::new(),
            sampler: SamplerScratch::new(ctx, VOCAB)?,
            wide: f(9216)?,
            x: f(3072)?,
            update: f(3072)?,
            shortcut: f(3072)?,
            q: f(4096)?,
            k: f(9216)?,
            v: f(4608)?,
            gate: f(1536)?,
            beta: f(72)?,
            decay: f(24)?,
            mixed: f(4096)?,
            iq: f(512)?,
            ik: f(128)?,
            iw: f(4)?,
            scores,
            selected: u(rows * 2048)?,
            router: f(512)?,
            ids: u(rows * 10)?,
            weights: f(10)?,
            latent: f(768)?,
            mid,
            expert: f(7680)?,
            // At most one descriptor per slot for either tile width.
            groups: u(rows * 10 * 20 + 4)?,
            split,
            mqa_partial: f32s(ctx, MQA_PARTIAL_WORDS)?,
            routed: f(3072)?,
        })
    }

    fn prepare_step_inputs(&self, _: &mut State, _: &Scratch, t: u32) -> Result<()> {
        ensure!((t as usize) < VOCAB, "token outside Nano vocabulary");
        Ok(())
    }

    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        s: &Scratch,
        input: usize,
        output: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        self.encode(
            ctx,
            state,
            s,
            &s.next.view(input, &[1])?,
            Some((output, draw)),
            None,
        )
    }
}

/// The draft head pairs a hidden state with the following token and
/// advances independently of the target while proposing.
#[derive(Clone, Copy)]
enum Kv {
    Trunk(usize),
    Draft(usize),
}
impl Kv {
    fn get(self, state: &State) -> (&[Tensor], usize) {
        match self {
            Self::Trunk(slot) => (&state.kv[slot * 3..], state.pos),
            Self::Draft(pos) => (&state.kv[24..], pos),
        }
    }
}

struct Graph<'a> {
    split: Option<Tensor>,
    ctx: &'a MetalContext,
    pass: ComputePass<'a>,
    rows: usize,
}
impl Graph<'_> {
    fn run(
        &self,
        name: &'static str,
        t: &[&Tensor],
        params: &[usize],
        groups: (usize, usize),
        threads: usize,
    ) -> Result<()> {
        self.dispatch(name, t, params, (groups.0, groups.1, self.rows), threads)
    }
    fn dispatch(
        &self,
        name: &'static str,
        t: &[&Tensor],
        params: &[usize],
        groups: (usize, usize, usize),
        threads: usize,
    ) -> Result<()> {
        let pipeline = self.ctx.pipeline(name, "", MslVersion::V3_1)?;
        let buffers: Vec<_> = t.iter().map(|v| v.binding()).collect();
        let args: Vec<_> = params.iter().map(|&v| Param::U32(v as u32)).collect();
        self.pass.dispatch_with(
            &pipeline,
            &buffers,
            &args,
            Grid::Threadgroups { groups, threadgroup: (threads, 1, 1) },
        )
    }
    fn split_input(&self, x: &Tensor, split: &Tensor, elements: usize) -> Result<()> {
        ensure!(
            split.numel() >= elements && x.numel() >= elements,
            "Nano split scratch too small"
        );
        let size = elements / 4;
        self.dispatch(
            "nano_split",
            &[x, split],
            &[size],
            (size.div_ceil(256), 1, 1),
            256,
        )
    }

    fn mx_experts(
        &self,
        b: &[Tensor; 4],
        ids: &Tensor,
        groups: &Tensor,
        split: &Tensor,
        buffers: [&Tensor; 3],
    ) -> Result<()> {
        let [latent, mid, expert] = buffers;
        let slots = self.rows * 10;
        // Each expert needs at most one partial tile. Every further tile
        // consumes sixteen more slots. This bounds both the scratch and
        // the dispatch without a CPU readback of the actual tile count.
        let tiles = slots.min(512 + slots.saturating_sub(512) / 16);
        ensure!(groups.numel() >= 4 + 20 * tiles, "Nano route scratch too small");
        self.dispatch("nano_group16", &[ids, groups], &[slots], (1, 1, 1), 256)?;
        self.split_input(latent, split, self.rows * 768)?;
        if nano_mx_fast() {
            self.dispatch(
                "nano_mx_fast",
                &[&b[0], &b[1], groups, split, mid],
                &[768, self.rows],
                (16, tiles, 1),
                128,
            )?;
            self.split_input(mid, split, slots * 4096)?;
            self.dispatch(
                "nano_mx_fast",
                &[&b[2], &b[3], groups, split, expert],
                &[4096, slots],
                (3, tiles, 1),
                128,
            )
        } else {
            self.dispatch(
                "nano_mx",
                &[&b[0], &b[1], groups, split, mid],
                &[768, self.rows],
                (64, tiles, 1),
                32,
            )?;
            self.split_input(mid, split, slots * 4096)?;
            self.dispatch(
                "nano_mx",
                &[&b[2], &b[3], groups, split, expert],
                &[4096, slots],
                (12, tiles, 1),
                32,
            )
        }
    }

    fn linear(&self, w: &Tensor, x: &Tensor, y: &Tensor, activate: bool) -> Result<()> {
        self.linear_rows(w, x, y, activate, self.rows)
    }

    fn linear_rows(
        &self,
        w: &Tensor,
        x: &Tensor,
        y: &Tensor,
        activate: bool,
        rows: usize,
    ) -> Result<()> {
        let (n, k) = (w.shape()[0], w.shape()[1]);
        ensure!(
            (1..=ane::MAX_ROWS).contains(&rows)
                && x.numel() >= k * rows
                && y.numel() >= n * rows
                && n.is_multiple_of(4)
                && k.is_multiple_of(4),
            "invalid Nano projection"
        );
        if rows >= 32
            && n.is_multiple_of(64)
            && k.is_multiple_of(64)
            && let Some(split) = &self.split
        {
            self.split_input(x, split, k * rows)?;
            let r16 = nano_matrix_r16(rows);
            return self.dispatch(
                if r16 { "nano_matrix_r16" } else { "nano_matrix" },
                &[w, split, y],
                &[k, activate as usize, rows],
                (rows.div_ceil(if r16 { 16 } else { 32 }), n / 64, 1),
                32,
            );
        }
        if rows == 1 {
            let r = nano_linear_r(self.ctx);
            let (name, param5, gx) = match r {
                2 => ("nano_linear_r2", n, n.min(131072).div_ceil(8)),
                4 => ("nano_linear_r4", n, n.min(131072).div_ceil(16)),
                _ => ("nano_linear", rows, n.min(131072) / 4),
            };
            return self.dispatch(
                name,
                &[w, x, y],
                &[k, activate as usize, param5],
                (gx, n.div_ceil(131072), 1),
                128,
            );
        }
        self.dispatch(
            match rows {
                2 => "nano_linear2",
                3 => "nano_linear3",
                4 => "nano_linear4",
                5..=8 => "nano_linear8",
                9..=16 => "nano_linear16",
                _ => "nano_linear_wide",
            },
            &[w, x, y],
            &[k, activate as usize, rows],
            (
                n.min(131072) / 4,
                n.div_ceil(131072),
                if rows > 16 { rows.div_ceil(8) } else { 1 },
            ),
            128,
        )
    }
    fn read(&self, s: &Scratch, r: &Read, dst: &Tensor) -> Result<()> {
        self.run("nano_read", &[&s.wide, &r.mix, &r.norm, dst], &[], (1, 1), 256)
    }
    fn write(&self, s: &Scratch, c: &Connection, routed: bool) -> Result<()> {
        self.run(
            "nano_write",
            &[&s.wide, &s.update, &s.routed, &c.write, &c.keep],
            &[routed as usize],
            (12, 1),
            256,
        )
    }
    // Every GPU projection reads the same normalized residual. Group short
    // passes without repacking the original tensors or changing the ANE path.
    fn gdp_inputs(&self, s: &Scratch, a: &Projections, m: &Gdp) -> Result<()> {
        if self.rows <= 4 {
            let (name, gx) = if self.rows == 1 {
                match nano_gdp_r(self.ctx) {
                    2 => ("nano_gdp_proj1_r2", 18528 / 8),
                    4 => ("nano_gdp_proj1_r4", 18528 / 16),
                    _ => ("nano_gdp_proj1", 18528 / 4),
                }
            } else {
                let names = ["nano_gdp_proj2", "nano_gdp_proj3", "nano_gdp_proj4"];
                (names[self.rows - 2], 18528 / 4)
            };
            return self.dispatch(
                name,
                &[
                    &s.x, &a.q, &a.k, &a.v, &m.gate, &m.beta, &m.decay, &s.q, &s.k,
                    &s.v, &s.gate, &s.beta, &s.decay,
                ],
                &[],
                (gx, 1, 1),
                128,
            );
        }
        self.linear(&a.q, &s.x, &s.q, false)?;
        self.linear(&a.k, &s.x, &s.k, false)?;
        self.linear(&a.v, &s.x, &s.v, false)?;
        self.linear(&m.gate, &s.x, &s.gate, false)?;
        self.gdp_controls(s, m)
    }
    fn gdp_controls(&self, s: &Scratch, m: &Gdp) -> Result<()> {
        self.linear(&m.beta, &s.x, &s.beta, false)?;
        self.linear(&m.decay, &s.x, &s.decay, false)
    }
    fn gdp(
        &self,
        s: &Scratch,
        g: &Gdp,
        layout: &Layout<'_, State>,
        slot: usize,
        replay: Option<&Tensor>,
        route: Option<&Routed>,
    ) -> Result<()> {
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.pick_experts(s, r)?;
        }
        // Q, K and V write disjoint histories and rollback slots.
        let offset = slot * GDP_WORDS;
        for run in layout.runs() {
            let state = &run.state.recurrent;
            let mut history = offset + 24 * 64 * 128;
            for (x, w) in [&s.q, &s.k, &s.v].into_iter().zip(&g.conv) {
                let n = w.shape()[0];
                let x = run.packed(x, n)?;
                let hist = state.view(history, &[n * 3])?;
                let grid = (n / 256, 1, 1);
                if let Some(buf) = replay.filter(|_| run.len > 1) {
                    let checkpoints = buf.view(
                        replay_offset(run.offset) + history,
                        &[(run.len - 2) * RECURRENT + n * 3],
                    )?;
                    self.dispatch(
                        "nano_conv_verify",
                        &[&x, w, &hist, &checkpoints],
                        &[run.len, RECURRENT],
                        grid,
                        256,
                    )?;
                } else {
                    self.dispatch("nano_conv", &[&x, w, &hist], &[run.len], grid, 256)?;
                }
                history += n * 3;
            }
        }
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.expert_first(s, r)?;
        }
        for run in layout.runs() {
            let matrix = run.state.recurrent.view(offset, &[24 * 64 * 128])?;
            let mut tensors: [&Tensor; 11] = [
                &*run.packed(&s.q, 3072)?,
                &*run.packed(&s.k, 9216)?,
                &*run.packed(&s.v, 4608)?,
                &*run.packed(&s.beta, 72)?,
                &*run.packed(&s.decay, 24)?,
                &g.a,
                &g.dt,
                &*run.packed(&s.gate, 1536)?,
                &matrix,
                &*run.packed(&s.mixed, 1536)?,
                &matrix,
            ];
            if let Some(buf) = replay.filter(|_| run.len > 1) {
                let checkpoints = buf.view(
                    replay_offset(run.offset) + offset,
                    &[(run.len - 2) * RECURRENT + matrix.numel()],
                )?;
                tensors[10] = &checkpoints;
                self.dispatch(
                    "nano_gdp_verify",
                    &tensors,
                    &[run.len, RECURRENT],
                    (384, 1, 1),
                    128,
                )?;
            } else {
                self.dispatch(
                    "nano_gdp",
                    &tensors[..10],
                    &[run.len],
                    (384, 1, 1),
                    128,
                )?;
            }
        }
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.expert_second(s, r)?;
        }
        self.run("nano_gate_norm", &[&s.mixed, &g.norm], &[], (24, 1), 32)
    }
    fn append_kv(
        &self,
        s: &Scratch,
        idx: &Indexer,
        layout: &Layout<'_, State>,
        cache: Kv,
        a: &Projections,
    ) -> Result<()> {
        // Write the small K and V projections directly to their final
        // locations. The index projection and query stay packed.
        for run in layout.runs() {
            let (kv, pos) = cache.get(run.state);
            let x = run.packed(&s.x, 3072)?;
            for (w, dst) in [(&a.k, &kv[0]), (&a.v, &kv[1])] {
                self.linear_rows(
                    w,
                    &x,
                    &dst.view(pos * 256, &[run.len * 256])?,
                    false,
                    run.len,
                )?;
            }
        }
        self.linear(&idx.k, &s.x, &s.ik, false)?;
        self.pass.memory_barrier()?;
        for run in layout.runs() {
            let (kv, pos) = cache.get(run.state);
            self.dispatch(
                "nano_norm",
                &[
                    &*run.packed(&s.ik, 128)?,
                    &idx.k_norm[0],
                    &idx.k_norm[1],
                    &kv[2].view(pos * 128, &[run.len * 128])?,
                ],
                &[128, 1],
                (1, 1, run.len),
                256,
            )?;
        }
        Ok(())
    }
    fn sparse(
        &self,
        s: &Scratch,
        idx: &Indexer,
        layout: &Layout<'_, State>,
        cache: Kv,
        a: &Projections,
        route: Option<&Routed>,
    ) -> Result<()> {
        // Q, K, V and the index projections share only read-only inputs.
        self.append_kv(s, idx, layout, cache, a)?;
        if let Some(r) = route {
            self.pick_experts(s, r)?;
        }
        let indexed = layout.runs().any(|run| cache.get(run.state).1 + run.len > 2048);
        if indexed {
            self.run(
                "nano_norm",
                &[&s.x, &idx.q_norm[0], &idx.q_norm[1], &s.update],
                &[3072, 1],
                (1, 1),
                256,
            )?;
        }
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.expert_first(s, r)?;
        }
        if indexed {
            self.linear(&idx.q, &s.update, &s.iq, false)?;
            self.linear(&idx.weights, &s.x, &s.iw, false)?;
            self.pass.memory_barrier()?;
            if let Some(r) = route {
                self.expert_second(s, r)?;
            }
            // A long prompt reuses score scratch in chunks. Independent
            // queries each have their own score row, so all scores can
            // finish before one barrier, then all selections before MQA.
            for first in (0..self.rows).step_by(ane::SCORE_ROWS) {
                let active = || {
                    layout.runs().filter_map(|run| {
                        let (kv, pos) = cache.get(run.state);
                        let rows = (run.len - first).min(ane::SCORE_ROWS);
                        let end = pos + first + rows;
                        (end > 2048).then_some((run, kv, pos + first + 1, rows, end))
                    })
                };
                let mut any = false;
                for (run, kv, n, rows, end) in active() {
                    any = true;
                    let off = run.offset + first;
                    let iq = s.iq.view(off * 512, &[rows * 512])?;
                    let iw = s.iw.view(off * 4, &[rows * 4])?;
                    self.dispatch(
                        "nano_scores",
                        &[&kv[2], &iq, &iw, &*run.packed(&s.scores, CONTEXT)?],
                        &[n],
                        (end.div_ceil(8).min(32768), end.div_ceil(262144), rows),
                        256,
                    )?;
                }
                if !any {
                    continue;
                }
                self.pass.memory_barrier()?;
                for (run, _, n, rows, _) in active() {
                    let selected =
                        s.selected.view((first + run.offset) * 2048, &[rows * 2048])?;
                    self.dispatch(
                        "nano_select",
                        &[&*run.packed(&s.scores, CONTEXT)?, &selected],
                        &[n],
                        (1, 1, rows),
                        256,
                    )?;
                }
                self.pass.memory_barrier()?;
            }
        }
        // Short runs get only 16 attention workgroups per row from the
        // single-head-per-workgroup kernel. Gate split-K per run rather
        // than on self.rows so a session's attention numerics do not
        // depend on how many batch neighbors share its pass (including
        // 6- and 8-row verify_batch passes). Partials are indexed by
        // run offset inside a ROWS-sized buffer, so every split run can
        // land alongside any unsplit run before one barrier, then every
        // combine writes its own slice of mixed.
        let use_split = nano_mqa_split();
        let run_split = |len: usize, pos: usize| {
            use_split && len <= MQA_SPLIT_MAX_RUN_LEN && pos + len >= MQA_SPLIT_MIN_LEN
        };
        let mut split_dispatched = false;
        for run in layout.runs() {
            let (kv, pos) = cache.get(run.state);
            let q = run.packed(&s.q, 4096)?;
            let selected = run.packed(&s.selected, 2048)?;
            let mixed = run.packed(&s.mixed, 4096)?;
            if run_split(run.len, pos) {
                ensure!(
                    self.rows <= MQA_PARTIAL_ROWS
                        && run.offset + run.len <= MQA_PARTIAL_ROWS
                        && s.mqa_partial.numel() >= self.rows * MQA_PARTIAL_ROW_WORDS,
                    "Nano split-K MQA scratch too small for {} rows",
                    self.rows,
                );
                self.dispatch(
                    "nano_mqa_split",
                    &[&*q, &kv[0], &kv[1], &*selected, &s.mqa_partial],
                    &[pos + 1, run.offset, MQA_SPLITS],
                    (16, MQA_SPLITS, run.len),
                    256,
                )?;
                split_dispatched = true;
            } else {
                self.dispatch(
                    "nano_mqa",
                    &[&*q, &kv[0], &kv[1], &*selected, &*mixed],
                    &[pos + 1],
                    (16, 1, run.len),
                    256,
                )?;
            }
        }
        if split_dispatched {
            self.pass.memory_barrier()?;
            for run in layout.runs() {
                let (_, pos) = cache.get(run.state);
                if run_split(run.len, pos) {
                    let mixed = run.packed(&s.mixed, 4096)?;
                    self.dispatch(
                        "nano_mqa_combine",
                        &[&s.mqa_partial, &*mixed],
                        &[MQA_SPLITS, run.offset],
                        (16, 1, run.len),
                        256,
                    )?;
                }
            }
        }
        if !indexed && let Some(r) = route {
            if !split_dispatched {
                self.pass.memory_barrier()?;
            }
            self.expert_second(s, r)?;
        }
        Ok(())
    }
    fn pick_experts(&self, s: &Scratch, r: &Routed) -> Result<()> {
        self.run(
            "nano_route",
            &[&s.router, &r.bias, &s.ids, &s.weights],
            &[],
            (1, 1),
            32,
        )
    }
    fn expert_first(&self, s: &Scratch, r: &Routed) -> Result<()> {
        let b = &r.bank.data;
        let (name, row_r) = match nano_expert_r() {
            2 => ("nano_expert_r2", 2),
            4 => ("nano_expert_r4", 4),
            _ => ("nano_expert", 1),
        };
        self.run(
            name,
            &[&b[0], &b[1], &s.ids, &s.latent, &s.mid],
            &[768],
            (1024 / row_r, 10),
            128,
        )
    }
    fn expert_second(&self, s: &Scratch, r: &Routed) -> Result<()> {
        let b = &r.bank.data;
        let (name, row_r) = match nano_expert_r() {
            2 => ("nano_expert_r2", 2),
            4 => ("nano_expert_r4", 4),
            _ => ("nano_expert", 1),
        };
        self.run(
            name,
            &[&b[2], &b[3], &s.ids, &s.mid, &s.expert],
            &[4096],
            (192 / row_r, 10),
            128,
        )
    }
    fn combine(&self, s: &Scratch) -> Result<()> {
        self.run("nano_combine", &[&s.expert, &s.weights, &s.latent], &[], (3, 1), 256)
    }
    fn routed_norm(&self, s: &Scratch, r: &Routed) -> Result<()> {
        self.run(
            "nano_norm",
            &[&s.latent, &r.norm, &r.norm, &s.latent],
            &[768, 0],
            (1, 1),
            256,
        )
    }
    fn route(&mut self, s: &Scratch, r: &Routed, stream: bool) -> Result<()> {
        self.linear(&r.gate, &s.shortcut, &s.router, false)?;
        self.pick_experts(s, r)?;
        if stream {
            let completed = std::mem::replace(&mut self.pass, self.ctx.begin()?);
            completed.commit_wait()?;
            let ids = s.ids.view(0, &[self.rows * 10])?;
            let slots = r.bank.stage(&ids.to_u32()?)?;
            ids.write_bytes(bytemuck::cast_slice(&slots))?;
        }
        self.linear(&r.down, &s.shortcut, &s.latent, false)?;
        let b = &r.bank.data;
        let grouped =
            self.rows >= 32 && self.ctx.max_workgroup_shared_memory() >= 24 * 1024;
        if grouped
            && self.rows >= 128
            && let Some(split) = &self.split
        {
            self.mx_experts(
                b,
                &s.ids,
                &s.groups,
                split,
                [&s.latent, &s.mid, &s.expert],
            )?;
        } else if grouped {
            self.dispatch(
                "nano_group",
                &[&s.ids, &s.groups],
                &[self.rows * 10],
                (1, 1, 1),
                256,
            )?;
            self.dispatch(
                "nano_grouped",
                &[&b[0], &b[1], &s.groups, &s.latent, &s.mid],
                &[768],
                (1024, 256, 1),
                128,
            )?;
            self.dispatch(
                "nano_grouped",
                &[&b[2], &b[3], &s.groups, &s.mid, &s.expert],
                &[4096],
                (192, 256, 1),
                128,
            )?;
        } else {
            self.expert_first(s, r)?;
            self.expert_second(s, r)?;
        }
        self.combine(s)?;
        self.routed_norm(s, r)?;
        self.linear(&r.up, &s.latent, &s.routed, false)
    }
}
impl Nano {
    fn state_words(&self) -> usize {
        RECURRENT + usize::from(self.w.mtp.is_some()) * 3072
    }

    fn encode<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        s: &Scratch,
        token: &Tensor,
        draw: Option<(usize, Draw<'_>)>,
        ring: Option<&mut PendingRing<'a>>,
    ) -> Result<EncodedPass<'a>> {
        let mut g = self.target(ctx, state, s, token, None, ring)?;
        if draw.is_some() || self.w.mtp.is_some() {
            g.read(s, &self.w.readout, &s.x)?;
        }
        if let Some((slot, d)) = draw {
            let last = s.x.view((g.rows - 1) * 3072, &[3072])?;
            let rows = g.rows;
            g.rows = 1;
            g.linear(&self.w.output, &last, &s.logits, false)?;
            sample_f32(
                ctx,
                &g.pass,
                &s.logits,
                &s.sampler,
                d.params,
                d.step,
                &s.next.view(slot, &[1])?,
            )?;
            g.rows = rows;
        }
        if let Some(m) = &self.w.mtp {
            g.catch_up(m, &self.w.embedding, state, s, token, &s.x)?;
        }
        g.pass.end()
    }
    fn target<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        s: &Scratch,
        token: &Tensor,
        replay: Option<&Tensor>,
        ring: Option<&mut PendingRing<'a>>,
    ) -> Result<Graph<'a>> {
        ensure!(
            (1..=s.inputs.numel()).contains(&token.numel())
                && state.pos + token.numel() <= state.cap,
            "Nano cache exhausted"
        );
        self.target_rows(
            ctx,
            &Layout::Sequence { state, len: token.numel() },
            s,
            token,
            replay,
            ring,
        )
    }

    fn target_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        layout: &Layout<'_, State>,
        s: &Scratch,
        token: &Tensor,
        replay: Option<&Tensor>,
        mut ring: Option<&mut PendingRing<'a>>,
    ) -> Result<Graph<'a>> {
        let overlap = token.numel() <= 4
            && self.placement == Placement::Resident
            && ring.is_none();
        let pass = if overlap { ctx.begin_concurrent()? } else { ctx.begin()? };
        if matches!(layout, Layout::Sessions(_)) {
            pass.set_label("decode rows");
        }
        let mut g = Graph { split: None, ctx, pass, rows: token.numel() };
        // A decode or short verification pass fits in one GPU job. Keep
        // prefill and long-context indexer sweeps on bounded submissions.
        if overlap && layout.runs().all(|run| run.state.pos + run.len <= 2048) {
            g.pass.set_short();
        }
        g.run("nano_embed", &[&self.w.embedding, token, &s.wide], &[], (12, 1), 256)?;
        let (mut recurrent, mut sparse) = (0, 0);
        for (block, b) in self.w.blocks.iter().enumerate() {
            g.pass.memory_barrier()?;
            // The first recurrent state feeds every downstream router.
            // Keep its entire block on the original float reduction. See
            // docs/mistral5.md for the sparse-boundary sensitivity check.
            if block == 1 && g.rows >= 32 {
                g.split = s.split.clone();
            }
            let mut routed = b.ffn.as_ref().and_then(|f| f.routed.as_ref());
            if let Some((read, _)) = routed {
                g.read(s, read, &s.shortcut)?;
            }
            // Both reads see the incoming residual. The shortcut has its
            // own projections and can run alongside the mixer up to the
            // point where the shared expert needs to reuse s.mid.
            let mut parallel = None;
            if let Some(a) = &b.attention {
                g.read(s, &a.conn.read, &s.x)?;
                g.pass.memory_barrier()?;
                if overlap && let Some((_, r)) = routed.take() {
                    g.linear(&r.gate, &s.shortcut, &s.router, false)?;
                    g.linear(&r.down, &s.shortcut, &s.latent, false)?;
                    parallel = Some(r);
                }
                match &a.mixer {
                    Mixer::Gdp(m) => {
                        if let Some(ring) = ring.as_deref_mut()
                            && let Some(proj) = self
                                .ane
                                .as_ref()
                                .and_then(|p| p.layers[block].as_ref())
                                .filter(|p| p.borrow().is_healthy())
                        {
                            // Shortcut routing reads the pre-mixer residual.
                            // Run it during the four fused GDP projections.
                            let mut proj = proj.borrow_mut();
                            let (pass, handle) =
                                proj.kick_f32(ctx, g.pass, ring, &[&s.x], g.rows)?;
                            g.pass = pass;
                            if let Some((_, r)) = routed.take() {
                                g.route(s, r, false)?;
                            }
                            let [q, k, v, gate] = ane::GDP_WIDTHS;
                            proj.finish_f32(
                                ctx,
                                &g.pass,
                                &[(&s.q, q), (&s.k, k), (&s.v, v), (&s.gate, gate)],
                                handle,
                            )?;
                            // ANE produces only Q/K/V/gate, even when the user
                            // lowers its minimum chunk size to four or fewer.
                            g.gdp_controls(s, m)?;
                        } else {
                            g.gdp_inputs(s, &a.proj, m)?;
                        }
                        g.gdp(s, m, layout, recurrent, replay, parallel)?;
                        recurrent += 1;
                    }
                    Mixer::Sparse(m) => {
                        g.linear(&a.proj.q, &s.x, &s.q, false)?;
                        g.sparse(s, m, layout, Kv::Trunk(sparse), &a.proj, parallel)?;
                        sparse += 1;
                    }
                }
                g.pass.memory_barrier()?;
                if parallel.is_some() {
                    g.combine(s)?;
                }
                g.linear(&a.proj.out, &s.mixed, &s.update, false)?;
                g.pass.memory_barrier()?;
                if let Some(r) = parallel {
                    g.routed_norm(s, r)?;
                }
                g.write(s, &a.conn, false)?;
            }
            if let Some(f) = &b.ffn {
                if b.attention.is_some() {
                    g.pass.memory_barrier()?;
                }
                if let Some((_, r)) = routed {
                    g.route(s, r, self.placement != Placement::Resident)?;
                }
                if let Some(r) = parallel {
                    g.linear(&r.up, &s.latent, &s.routed, false)?;
                }
                g.read(s, &f.conn.read, &s.x)?;
                g.pass.memory_barrier()?;
                g.linear(&f.w1, &s.x, &s.mid, true)?;
                g.pass.memory_barrier()?;
                g.linear(&f.w2, &s.mid, &s.update, false)?;
                g.pass.memory_barrier()?;
                g.write(s, &f.conn, f.routed.is_some())?;
            }
        }
        g.pass.resume_serial()?;
        Ok(g)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mistral5_gpu.rs"]
mod tests;
