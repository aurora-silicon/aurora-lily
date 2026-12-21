//! Inkling 2 Mini on the GPU: zero-copy read-only weights from GGUF, 48-slot
//! KV + short-convolution state, looped forward pass, DSpark feature capture,
//! and vision embedding injection.

use std::path::Path;

use anyhow::{Context as _, Result, ensure};

use super::config::{Config, LoopLayout};
use super::dspark::{DsparkState, Inkling2Dspark};
use super::repack::{self, CtrlRepack};
use super::vision::Inkling2Vision;
use crate::engine::rows::{Layout, Run};
use crate::gguf::Mapped;
use crate::gguf::{GgmlType, Gguf};
use crate::kernels::glm53::{self as k, QWeight};
use crate::kernels::inkling2 as ik;
use crate::kernels::projection::{ProjectionRows, compatible_groups, gemv_chunks};
use crate::kernels::sample::SamplerScratch;
use crate::metal::{Buffer, ComputePass, MetalContext};
use crate::tensor::{DType, Tensor};

/// Rows per chunk during prompt prefill on GPUs without cooperative-matrix
/// grouped MoE support (reduced under `--memory-limit-gb`).
pub const PREFILL_ROWS: usize = 256;

/// Rows per chunk during prompt prefill on GPUs with 16x16 matrix units or
/// 8x8x8 FP16 cooperative matrices (amortizes expert weight loads).
pub const PREFILL_ROWS_MU: usize = 1024;

/// Split prompts here to bound the write-ahead space and relative-bias
/// table even when the rest of prefill runs a larger chunk.
pub const ATTN_ROWS: usize = 256;

/// Longest context supported by the server.
pub const MAX_SEQ: usize = crate::kernels::attention::MAX_SEQ;

/// Extra rows reserved past context for speculative verification.
pub const LOOKAHEAD: usize = 8;

/// Maximum rows that take the split-K decode/verify attention path.
const ATTN_SPLIT_MAX_ROWS: usize = 8;

pub fn capacity_cap(context: usize) -> usize {
    (context + LOOKAHEAD).min(MAX_SEQ)
}

pub fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        anyhow::bail!("token id {t} is outside vocabulary of {vocab}");
    }
    Ok(())
}

/// Rank-64 cross-pass controller weights for one of `(q, k, v, ffn)`.
#[derive(Clone)]
pub(super) struct LoopCtrlW {
    pub(super) down: QWeight,   // [2*H, rank]
    pub(super) gain: QWeight,   // [rank, H]
    pub(super) forget: QWeight, // [rank, H]
}

/// Loop core weights for physical layers in `loop_start..loop_end`.
pub(super) struct LoopCoreW {
    /// Normalized `[4, H]` F32 queries in `(q, k, v, ffn)` order.
    pub(super) msg_query: Tensor,
    pub(super) ctrl: [LoopCtrlW; 4],
    /// The controllers are BF16 repacked losslessly from F32 ([`repack`]):
    /// the BF16 kernels sum in the F32 kernels' order, and runs those kernels
    /// do not take widen the weights back to F32 first.
    pub(super) bf16_from_f32: bool,
}

impl LoopCoreW {
    /// The summation order the BF16 controller kernels take for this layer.
    fn order(&self) -> ik::CtrlOrder {
        if self.bf16_from_f32 { ik::CtrlOrder::F32 } else { ik::CtrlOrder::Native }
    }

    /// Controller `j`'s weights for the unfused route (runs of more than 8
    /// rows). Repacked weights are widened back to F32 into `widen`, which is
    /// exact, so these runs take the F32 checkpoint's GEMMs and rounding
    /// rather than BF16 GEMMs that round the activations too. Ends with a
    /// barrier; the caller's barriers order the next widening after the reads.
    pub(super) fn unfused(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        j: usize,
        widen: Option<&Tensor>,
    ) -> Result<LoopCtrlW> {
        let c = &self.ctrl[j];
        if !self.bf16_from_f32 {
            return Ok(c.clone());
        }
        let widen =
            widen.context("repacked loop controllers without widening scratch")?;
        let mut at = 0;
        let mut to_f32 = |w: &QWeight| -> Result<QWeight> {
            let n = w.rows * w.cols;
            let dst = widen.view(at, &[w.rows, w.cols])?;
            crate::kernels::dflash2::cast_bf16_to_f32(ctx, cp, &w.t, &dst, n)?;
            at += n;
            QWeight::new(dst, GgmlType::F32, w.cols, w.rows)
        };
        let out = LoopCtrlW {
            down: to_f32(&c.down)?,
            gain: to_f32(&c.gain)?,
            forget: to_f32(&c.forget)?,
        };
        cp.memory_barrier()?;
        Ok(out)
    }
}

pub(super) struct LayerW {
    pub(super) is_swa: bool,
    pub(super) attn_norm: Option<Tensor>,
    pub(super) attn_q_inp_norm: Option<Tensor>,
    pub(super) attn_k_inp_norm: Option<Tensor>,
    pub(super) attn_v_inp_norm: Option<Tensor>,
    pub(super) wq: QWeight,
    pub(super) wk: QWeight,
    pub(super) wv: QWeight,
    pub(super) wo: QWeight,
    pub(super) attn_gate: QWeight,
    pub(super) attn_q_clip: Tensor,
    pub(super) attn_sink_proj: QWeight,
    pub(super) attn_rel: QWeight,
    pub(super) attn_rel_bias: QWeight, // F32 [rel_len, extent]
    pub(super) attn_rel_clip: Tensor,
    pub(super) attn_k_conv: Tensor,
    pub(super) attn_v_conv: Tensor,
    pub(super) attn_k_conv_proj: Option<QWeight>,
    pub(super) attn_v_conv_proj: Option<QWeight>,
    pub(super) attn_post_conv: Tensor,
    pub(super) ffn_post_conv: Tensor,
    pub(super) attn_res_query: Option<Tensor>, // [1, H] or [3, H]
    pub(super) ffn_res_query: Tensor,
    pub(super) ffn_norm: Tensor,
    pub(super) router: QWeight,
    pub(super) exp_probs_b: Option<Tensor>,
    pub(super) gate_up_exps: QWeight,
    pub(super) gate_up_scale: Option<Tensor>,
    pub(super) down_exps: QWeight,
    pub(super) down_scale: Option<Tensor>,
    /// Optional per-expert -> slab-slot lookup table (`U32 [n_expert]`) when
    /// routed experts stream from SSD via [`Inkling2Model::expert_cache`].
    pub(super) slot_of: Option<Tensor>,
    /// Number of expert slots present in `gate_up_exps` / `down_exps`
    /// (`cfg.n_expert` when resident; the bucket slab size when streaming).
    pub(super) n_slots: usize,
    pub(super) loop_core: Option<LoopCoreW>,
}

/// Loaded Inkling 2 Mini model on GPU.
pub struct Inkling2Model {
    pub cfg: Config,
    pub(super) checkpoint_id: Option<String>,
    pub(crate) mapped: Mapped,
    pub tok_embd: QWeight,
    /// Optional file-backed token embedding table (`token_embd.weight`) used
    /// under `--memory-limit-gb` so the 235+ MiB table stays out of GPU RAM.
    pub tok_embd_paged: Option<std::sync::Arc<crate::gguf::embed::PagedEmbed>>,
    pub tok_norm: Tensor,
    pub output: QWeight,
    /// Optional quantized copy of `output` used only by DSpark speculative drafting
    /// (verification always runs against exact `output`).
    pub draft_output: Option<(QWeight, Buffer)>,
    pub output_norm: Tensor,
    pub output_res_query: Tensor,
    pub(super) layers: Vec<LayerW>,
    pub(super) schedule: Vec<(usize, usize, usize)>,
    pub prefill_rows: usize,
    pub memory_limit: Option<u64>,
    pub fitted_context: Option<usize>,
    /// What the session store keeps free for the request's session under a
    /// fitted `--memory-limit-gb`: the session's peak at the fitted context.
    pub acquire_reserve: Option<u64>,
    pub dspark: Option<Inkling2Dspark>,
    /// Optional external DFlash2 parallel block-diffusion drafter
    /// (`--dflash2` / `LILY_DFLASH2`, e.g. `incoai/Inkling-2-Mini-DFlash2`).
    pub dflash2: Option<Box<crate::dflash2::DFlash2Weights>>,
    pub drafts: usize,
    pub vision: Option<Inkling2Vision>,
    /// Optional SSD-backed routed-expert cache (2-tensor GGUF mode) when the
    /// full MoE weights do not fit in `--memory-limit-gb` or `--expert-slots`
    /// is set.
    pub(crate) expert_cache: Option<crate::experts::expert_cache::ExpertCache>,
    #[cfg(target_os = "linux")]
    pub ane: Option<super::ane_prefill::Inkling2AnePrefill>,
}

/// Per-slot (48 slots total) KV cache and causal short-convolution states.
pub struct SlotCache {
    pub swa: bool,
    pub slots: usize,
    pub k: Tensor,         // F16 [slots, kv_w]
    pub v: Tensor,         // F16 [slots, kv_w]
    pub k_hist: Tensor,    // F32 [n_conv - 1, kv_w]
    pub v_hist: Tensor,    // F32 [n_conv - 1, kv_w]
    pub attn_hist: Tensor, // F32 [n_conv - 1, H]
    pub ffn_hist: Tensor,  // F32 [n_conv - 1, H]
}

/// Per-session decode state.
pub struct Inkling2State {
    pub id: u64,
    pub pos: usize,
    pub capacity: usize,
    pub max_capacity: usize,
    pub slots: Vec<SlotCache>,
    pub(super) window: usize,
    pub(super) histories: Tensor,
    pub dspark: Option<DsparkState>,
    pub dflash2: Option<crate::dflash2::DFlash2State>,
    pub hybrid: Option<crate::dflash2::HybridDrafter>,
    pub last_draft_dflash2: bool,
    pub last_verified_dflash2: bool,
    pub last_dflash2_drafts: Vec<u32>,
}

impl Inkling2State {
    pub(super) fn base(
        ctx: &MetalContext,
        cfg: &Config,
        cap: usize,
        max_cap: usize,
        swa_slots: usize,
    ) -> Result<Self> {
        let hist_len = cfg.sconv_l_cache - 1;
        // Each visit has four independent histories. Lay their views out
        // in disk order so a checkpoint can move them in one transfer.
        let size = recurrent_bytes_for_rows(cfg, 0) / DType::F32.size();
        let histories = Tensor::zeros(ctx, &[size], DType::F32)?;
        let mut cursor = 0;
        let mut history = |width: usize| -> Result<Tensor> {
            let view = histories.view(cursor, &[hist_len, width])?;
            cursor += hist_len * width;
            Ok(view)
        };
        // These short rings all grow together. Avoid a device allocation
        // per key and per value when admitting a new request.
        let mut short = None;
        if swa_slots == ATTN_ROWS {
            let width: usize = (0..cfg.n_visits)
                .map(|slot| cfg.phys_of_slot(slot))
                .filter(|&p| cfg.swa[p])
                .map(|p| cfg.kv_width(p))
                .sum();
            if width > 0 {
                short = Some(Tensor::zeros(ctx, &[2 * swa_slots * width], DType::F16)?);
            }
        }
        let mut offset = 0;
        let mut slots = Vec::with_capacity(cfg.n_visits);
        for slot in 0..cfg.n_visits {
            let p = cfg.phys_of_slot(slot);
            let swa = cfg.swa[p];
            let n_slots = if swa { swa_slots } else { cap };
            let kw = cfg.kv_width(p);
            let h = cfg.hidden;
            let mut kv = || {
                let shape = [n_slots, kw];
                if let Some(slab) = short.as_ref().filter(|_| swa) {
                    let view = slab.view(offset, &shape)?;
                    offset += n_slots * kw;
                    Ok(view)
                } else {
                    Tensor::zeros(ctx, &shape, DType::F16)
                }
            };
            slots.push(SlotCache {
                swa,
                slots: n_slots,
                k: kv()?,
                v: kv()?,
                k_hist: history(kw)?,
                v_hist: history(kw)?,
                attn_hist: history(h)?,
                ffn_hist: history(h)?,
            });
        }
        debug_assert_eq!(cursor, size);
        static NEXT_STATE_ID: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        Ok(Inkling2State {
            id: NEXT_STATE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            pos: 0,
            capacity: cap,
            max_capacity: max_cap,
            window: cfg.window,
            histories,
            slots,
            dspark: None,
            dflash2: None,
            hybrid: None,
            last_draft_dflash2: false,
            last_verified_dflash2: false,
            last_dflash2_drafts: Vec::new(),
        })
    }

    pub(super) fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        match &self.hybrid {
            Some(h) => h.active() == crate::dflash2::DrafterKind::DFlash2,
            None => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopAction {
    None,
    SavePrelude,
    RestorePrelude,
}

#[derive(Clone, Copy, Debug)]
struct VisitPlan {
    loop_action: LoopAction,
    msg_ptrs: Option<(usize, usize)>, // (u32 offset in ptrs_table, n_states)
    attn_ptrs: Option<(usize, usize)>, // (u32 offset in ptrs_table, n_states)
    block_save_idx: Option<usize>, // Some(b_idx) at block boundary, None -> residual add
    ffn_ptrs: (usize, usize),      // (u32 offset in ptrs_table, n_states)
}

/// Pending state between [`crate::engine::Speculation::verify`] and [`crate::engine::Speculation::finish_speculation`].
pub struct VerifyPending {
    pub pos_before: usize,
    pub rows: usize,
    pub draws: Vec<u32>,
    pub next_drafts: usize,
    /// When `Some(gpu_accepted)`, `verify()` already ran GPU rollback, DSpark inject,
    /// and DSpark propose in the same command buffer assuming `accepted == gpu_accepted`.
    pub spec_fast_accepted: Option<usize>,
    pub verified_dflash2: bool,
    pub params: crate::kernels::sample::SamplingParams,
    pub step0: usize,
}

/// Bit-exact sampling configuration key guarding [`VerifyAhead`] reuse across
/// greedy and sampled (penalty-free) verification steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifySampleKey {
    pub greedy: bool,
    pub temperature_bits: u32,
    pub top_k: usize,
    pub top_p_bits: u32,
    pub min_p_bits: u32,
    pub seed: u64,
}

impl VerifySampleKey {
    pub fn from_params(params: &crate::kernels::sample::SamplingParams) -> Self {
        if params.is_greedy() {
            Self {
                greedy: true,
                temperature_bits: 0,
                top_k: 1,
                top_p_bits: 0,
                min_p_bits: 0,
                seed: 0,
            }
        } else {
            Self {
                greedy: false,
                temperature_bits: params.temperature.to_bits(),
                top_k: params.top_k,
                top_p_bits: params.top_p.to_bits(),
                min_p_bits: params.min_p.to_bits(),
                seed: params.seed,
            }
        }
    }
}

/// Pre-encoded verify + DSpark pass awaiting the next step's `pos_gpu`, `step_gpu`, and `ids`.
#[cfg(target_os = "linux")]
pub struct VerifyAhead {
    pub pass: crate::metal::DetachedPass,
    pub rows: usize,
    pub next_drafts: usize,
    pub sample_key: VerifySampleKey,
    pub rb_key: (u64, u64),
    pub kv_key: (u64, u64),
    pub global_grid: (usize, usize),
    pub swa_grid: (usize, usize),
    pub dspark_grids: ((usize, usize), (usize, usize)),
    pub begun: u64,
}

/// GPU scratch for batched speculative verification (`rows = 1 + drafts`).
pub struct VerifyScratch {
    pub max_rows: usize,
    pub logits_raw: Tensor, // F32 [max_rows, vocab_padded]
    pub logits: Tensor,     // F32 [max_rows, vocab_unpadded]
    pub draws_gpu: Tensor,  // U32 [max_rows]
    pub argmax_val: Tensor, // F32 [max_rows, 64]
    pub argmax_idx: Tensor, // U32 [max_rows, 64]
    pub spec_meta: Tensor, // U32 [6]: [accepted, kept, anchor, new_pos, kept-1, swa_start]
    pub pos_gpu: Tensor, // U32 [1]: runtime `pos_before` for pre-encoded verify passes
    pub step_gpu: Tensor, // U32 [max_rows]: runtime `step0 + r` RNG indices for sampled VerifyAhead
    pub rb_table: Tensor, // U32 [n_visits * 4 * 6] (3 u64s per sconv history tensor)
    pub rb_key: (u64, u64), // cached (state.id, trace[0][0] addr)
    /// U32 `[2]`: `[_, kept]`, `spec_meta`'s layout for a CPU-chosen kept count.
    pub rb_kept: Tensor,
    pub trace: Vec<[Tensor; 4]>, // per slot: [k, v, attn, ffn] each [max_rows, C, hist_len]
    pub draft_dists: crate::kernels::sample::DraftDists,
    pub dflash2_tokens: Tensor, // U32 [max_rows]
    pub dflash2_probs: Tensor,  // F32 [max_rows]
    pub pending: Option<VerifyPending>,
    #[cfg(target_os = "linux")]
    pub ahead: Option<VerifyAhead>,
}

/// Per-engine scratch buffers.
pub struct Scratch {
    pub max_rows: usize,
    pub ids: Tensor,        // U32 [max_rows]
    pub next_token: Tensor, // U32 [2]
    pub logits: Tensor,     // F32 [vocab_unpadded]
    pub logits_raw: Tensor, // F32 [vocab_padded]
    // Base models expose independent rows without allocating a speculative
    // rollback trace. The serial logits above alias row zero.
    pub(super) batch_logits: Tensor,
    pub(super) batch_draws: Tensor,
    pub sampler: SamplerScratch,
    pub(super) session_samplers: Vec<SamplerScratch>,
    /// Optional GPU capture buffer for DSpark target layers `[n_targets, max_rows, H]`.
    pub dspark_cap: Option<Tensor>,
    /// Optional scratch for batched speculative verification (allocated only when DSpark is enabled).
    pub verify: Option<VerifyScratch>,
    // Working activations [max_rows, ...]
    cur: Tensor,
    inp_sa: Tensor,
    ffn_inp: Tensor,
    prelude_cur: Tensor,
    bank_out: Tensor,
    /// Block snapshots for attention-residual mix (up to 16).
    block_bufs: Vec<Tensor>,
    /// Precomputed pointer table U32 [n_mixes * 32] (16 u64s per mix) for `inkling2_mix`.
    ptrs_table: Tensor,
    /// Precomputed per-visit mix/copy plan for zero-sync command buffer encoding.
    visit_plans: Vec<VisitPlan>,
    output_ptrs: (usize, usize),
    mix_out: Tensor,                   // [4, max_rows, H]
    msg_out: Tensor,                   // [4, max_rows, H]
    attn_in: [Tensor; 3],              // [max_rows, H]
    attn_in_bf16: Option<[Tensor; 3]>, // [ATTN_SPLIT_MAX_ROWS, H] BF16 for zero-conversion QKV cmat_bf16_bx
    ctrl_cat: Tensor,                  // [max_rows, 2*H]
    ctrl_mid: Tensor,                  // [max_rows, rank]
    ctrl_gain: Tensor,                 // [max_rows, H]
    ctrl_forget: Tensor,               // [max_rows, H]
    ctrl_widen: Option<Tensor>,        // [4 * H * rank] F32, repacked controllers only
    q: Tensor,                         // [max_rows, q_w]
    k_raw: Tensor,                     // [max_rows, kv_w]
    v_raw: Tensor,                     // [max_rows, kv_w]
    k_dyn: Tensor,                     // [max_rows, n_head_kv * n_conv]
    v_dyn: Tensor,                     // [max_rows, n_head_kv * n_conv]
    r_proj: Tensor,                    // [max_rows, n_head * rel_len]
    rel_table: Option<Tensor>, // [rel_rows, n_head * extent] (omitted when m8 fuses)
    sinks: Tensor,                     // [max_rows, n_head]
    attn_partial: Tensor, // [ATTN_SPLIT_MAX_ROWS, n_head, ATTN_SPLIT_MAX_CHUNKS, 130]
    attn_out: Tensor,     // [max_rows, q_w]
    attn_gate: Tensor,    // [max_rows, q_w]
    wo_out: Tensor,       // [max_rows, H]
    ffn_normed: Tensor,   // [max_rows, H]
    router_logits: Tensor, // [max_rows, E]
    exp_ids: Tensor,      // U32 [max_rows * K]
    /// Remapped slab-slot indices (`U32 [max_rows * K]`) and gathered
    /// per-assignment expert scales (`F32 [max_rows * K]`) for scalar/verify
    /// MoE when routed experts stream from SSD.
    moe_slots: Option<Tensor>,
    moe_gu_scale_rk: Option<Tensor>,
    moe_dn_scale_rk: Option<Tensor>,
    exp_w: Tensor,       // F32 [max_rows * K]
    sorted_rk: Tensor,   // U32 [max_rows * K]
    moe_tiles: Tensor,   // U32 [max_rows * K * 4]
    moe_n_tiles: Tensor, // U32 [12] ([0]=tot_t, [4..7]=gu indirect, [8..11]=down indirect)
    situ_out: Tensor,    // [max_rows_scalar * K, ff] F32
    down_out: Tensor,    // [max_rows * K, H] F32
    moe_out: Tensor,     // [max_rows, H] F32
    /// Matrix-unit prefill scratch (allocated only when `ctx.matrix_units()`).
    xb: Option<Tensor>, // BF16 [max_rows, max(2 * H, max_qw)]
    moe_mid_bf16: Option<Tensor>, // BF16 [max_rows * K, ff]
    moe_group_tiles: Option<Tensor>, // U32 [3 * (max_rows * K / 64 + E + 1)]
    pub dflash2: Option<crate::dflash2::DFlash2Scratch>,
    pub dflash2_dequant: Tensor,
    pub dflash2_embed_f32: Tensor,
    pub dflash2_pred_f32: Tensor,
    /// Reusable F32 `[max_rows, H]` host-to-GPU staging buffer when
    /// `token_embd.weight` is file-backed (`tok_embd_paged`).
    embed_staging: Option<Tensor>,
    tok_embd_paged: Option<std::sync::Arc<crate::gguf::embed::PagedEmbed>>,
}

/// The `sconv_rollback` table for `slots` and their verify `trace`: per
/// short-conv history, the GPU addresses of its trace and of the history, and
/// its width.
pub(super) fn rollback_table(slots: &[SlotCache], trace: &[[Tensor; 4]]) -> Vec<u64> {
    let addr = |t: &Tensor| t.buffer().address() + t.binding().1 as u64;
    let mut entries = Vec::with_capacity(slots.len() * 4 * 3);
    for (sc_slot, tr) in slots.iter().zip(trace) {
        let kw = sc_slot.k_hist.shape()[1] as u64;
        let h = sc_slot.attn_hist.shape()[1] as u64;
        for (t_src, h_dst, width) in [
            (&tr[0], &sc_slot.k_hist, kw),
            (&tr[1], &sc_slot.v_hist, kw),
            (&tr[2], &sc_slot.attn_hist, h),
            (&tr[3], &sc_slot.ffn_hist, h),
        ] {
            entries.extend([addr(t_src), addr(h_dst), width]);
        }
    }
    entries
}

/// Restore every short-conv history of `slots` to the `hist_len` rows of
/// their verify `trace` from row `kept - 1` on, on the CPU. The GPU does the
/// same with `sconv_rollback` over [`rollback_table`]. GPU, trace and
/// histories must be idle.
pub(super) fn host_rollback(
    slots: &[SlotCache],
    trace: &[[Tensor; 4]],
    kept: usize,
    hist_len: usize,
) -> Result<()> {
    ensure!(kept >= 1, "a verify keeps at least its first row");
    let row = kept - 1;
    for (sc_slot, tr) in slots.iter().zip(trace) {
        for (src, dst) in [
            (&tr[0], &sc_slot.k_hist),
            (&tr[1], &sc_slot.v_hist),
            (&tr[2], &sc_slot.attn_hist),
            (&tr[3], &sc_slot.ffn_hist),
        ] {
            let width = dst.shape()[1];
            let window = src.view(row * width, &[hist_len, width])?;
            crate::engine::cache::host_copy(&window, dst, width * hist_len * 4);
        }
    }
    Ok(())
}

impl Scratch {
    pub fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        ensure!(
            tokens.len() <= self.max_rows,
            "staged {} > {}",
            tokens.len(),
            self.max_rows
        );
        self.ids.view(0, &[tokens.len()])?.write_bytes(bytemuck::cast_slice(tokens))?;
        if let (Some(paged), Some(staging)) = (&self.tok_embd_paged, &self.embed_staging)
        {
            paged.fill_f32(tokens, staging)?;
        }
        Ok(())
    }
}

fn view_qweight(mapped: &Mapped, _g: &Gguf, name: &str) -> Result<QWeight> {
    mapped.q(name)
}

fn view_f32(mapped: &Mapped, _g: &Gguf, name: &str) -> Result<Tensor> {
    let (buf, at, info) = mapped.get(name)?;
    ensure!(info.ty == GgmlType::F32, "tensor {name} expected F32, got {:?}", info.ty);
    ensure!(at.is_multiple_of(4), "tensor {name} offset {at} not 4-byte aligned");
    let shape: Vec<usize> = info.dims.iter().rev().map(|&d| d as usize).collect();
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 4], DType::F32)?;
    whole.view(*at / 4, &shape)
}

fn copy_f32(ctx: &MetalContext, g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let mut file = std::fs::File::open(&g.path)?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(info.offset))?;
    let mut raw = vec![0u8; info.bytes as usize];
    file.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; info.row_len() * info.rows()];
    crate::gguf::dequantize(info.ty, &raw, &mut out)?;
    let _ = ctx;
    Ok(out)
}

fn linear(
    ctx: &MetalContext,
    pass: &ComputePass,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    rows: usize,
) -> Result<()> {
    if w.mlx.is_some() {
        return k::gemv(ctx, pass, w, x, y, rows);
    }
    if ctx.matrix_units()
        && w.ty == GgmlType::Bf16
        && w.cols.is_multiple_of(64)
        && rows <= 16
    {
        return k::gemv_cmat_bf16_sets(ctx, pass, &[(w, y)], x, rows);
    }
    if rows <= k::GemvMode::Standard.max_rows_for(ctx, w) {
        k::GemvMode::Standard.sets_chunked(ctx, pass, &[(w, y)], x, rows)
    } else if rows > 12 && w.cols.is_multiple_of(64) {
        if !ctx.matrix_units() && ctx.matrix8_bf16() && w.ty == GgmlType::Bf16 {
            k::gemm_bf16_m8(ctx, pass, w, x, y, rows)
        } else {
            k::gemm(ctx, pass, w, x, y, rows)
        }
    } else {
        // For small batches (e.g. speculative verify rows=5..8) or narrow widths,
        // chunked GEMV avoids 64x64 sgemm padding overhead.
        gemv_chunks(&[(w, y)], x, rows, k::gemv_max_rows(w.ty), |group, xv, _, m| {
            k::gemv(ctx, pass, w, xv, group[0].1, m)
        })
    }
}

fn linear_bx(
    ctx: &MetalContext,
    pass: &ComputePass,
    w: &QWeight,
    x: &Tensor,
    xb: Option<&Tensor>,
    y: &Tensor,
    rows: usize,
) -> Result<()> {
    // 256-row `gemm_bx` needs enough N-tiles to saturate the GPU; narrow
    // projections (ctrl.down N=64, router N=128, sinks N=24) get 4x more
    // workgroups and skip the BF16 copy on 64-row `gemm`.
    if rows > 16
        && w.rows >= 256
        && ctx.matrix_units()
        && k::gemm_bx_takes(w)
        && let Some(xb) = xb
    {
        k::to_bf16(ctx, pass, x, xb, rows * w.cols)?;
        pass.memory_barrier()?;
        return k::gemm_bx(ctx, pass, w, xb, y, rows);
    }
    linear(ctx, pass, w, x, y, rows)
}

/// One wide projection can amortize a BF16 conversion over all the
/// weights reading the same input, even the narrow ones.
fn linear_multi_bx(
    ctx: &MetalContext,
    pass: &ComputePass,
    x: &Tensor,
    xb: Option<&Tensor>,
    sets: &[(&QWeight, &Tensor)],
    rows: usize,
) -> Result<()> {
    let policy = ProjectionRows { len: rows, gemv_limit: 16 };
    if rows > policy.gemv_limit
        && let Some(xb) = xb
        && let Some((first_w, _)) =
            sets.iter().find(|(w, _)| w.rows >= 256 && k::gemm_bx_takes(w))
        && let Some(xb) = policy.prepare(ctx, pass, x, first_w.cols, xb)?
    {
        for &(w, y) in sets {
            if k::gemm_bx_takes(w) && w.cols == first_w.cols {
                k::gemm_bx(ctx, pass, w, xb, y, rows)?;
            } else {
                linear(ctx, pass, w, x, y, rows)?;
            }
        }
        return Ok(());
    }
    linear_multi(ctx, pass, x, sets, rows)
}
fn linear_multi(
    ctx: &MetalContext,
    pass: &ComputePass,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    rows: usize,
) -> Result<()> {
    compatible_groups(sets, |group| {
        let w = group[0].0;
        if w.mlx.is_some() {
            for &(gw, gy) in group {
                k::gemv(ctx, pass, gw, x, gy, rows)?;
            }
            return Ok(());
        }
        // The BF16 kernels bind all eight outputs. Keep their reduction
        // even if a mixed checkpoint leaves just one BF16 weight.
        let cmat = ctx.matrix_units() && w.cols.is_multiple_of(64) && rows <= 16;
        let x3 = !ctx.matrix_units() && w.cols.is_multiple_of(8) && rows <= 8;
        if w.ty == GgmlType::Bf16 && (cmat || x3) {
            let mut triples = [(w, group[0].1, 0); 8];
            for (binding, &(w, y)) in triples.iter_mut().zip(group) {
                *binding = (w, y, 0);
            }
            let batch = &triples[..group.len()];
            if cmat {
                k::gemv_cmat_bf16_sets_x3(ctx, pass, [x, x, x], batch, rows)
            } else {
                k::gemv_bf16_sets_x3(ctx, pass, [x, x, x], batch, rows)
            }
        } else if rows <= k::gemv_max_rows(w.ty) {
            for batch in group.chunks(4) {
                if let &[(w, y)] = batch {
                    k::gemv(ctx, pass, w, x, y, rows)?;
                } else {
                    k::gemv_sets(ctx, pass, batch, x, rows)?;
                }
            }
            Ok(())
        } else if rows <= k::GEMV_MAX_ROWS_VERIFY {
            let mut eligible: Vec<(&QWeight, &Tensor)> = Vec::new();
            let mut rest: Vec<(&QWeight, &Tensor)> = Vec::new();
            for &(gw, gy) in group {
                if rows <= k::GemvMode::Standard.max_rows_for(ctx, gw) {
                    eligible.push((gw, gy));
                } else {
                    rest.push((gw, gy));
                }
            }
            for batch in eligible.chunks(4) {
                k::GemvMode::Standard.sets_chunked(ctx, pass, batch, x, rows)?;
            }
            for &(gw, gy) in &rest {
                linear(ctx, pass, gw, x, gy, rows)?;
            }
            Ok(())
        } else {
            for &(w, y) in group {
                linear(ctx, pass, w, x, y, rows)?;
            }
            Ok(())
        }
    })
}

#[allow(clippy::large_enum_variant)]
enum ForwardPass<'a, 'b> {
    Borrowed(&'b ComputePass<'a>),
    #[cfg(target_os = "linux")]
    Owned {
        pass: Option<ComputePass<'a>>,
        ring: &'b mut crate::ane_ffn::PendingRing<'a>,
    },
    #[cfg(not(target_os = "linux"))]
    Owned {
        pass: Option<ComputePass<'a>>,
        pending: &'b mut std::collections::VecDeque<crate::metal::PendingPass<'a>>,
    },
}

impl<'a> ForwardPass<'a, '_> {
    fn as_pass(&self) -> &ComputePass<'a> {
        match self {
            Self::Borrowed(p) => p,
            Self::Owned { pass, .. } => {
                pass.as_ref().expect("ForwardPass::Owned missing active pass")
            }
        }
    }

    fn is_owned(&self) -> bool {
        matches!(self, Self::Owned { .. })
    }

    /// Commits the current pass into the in-flight pipeline, invokes
    /// `on_committed` immediately after commit (e.g. to keep queued expert
    /// cache waits), and opens a fresh pass for the next visit.
    fn commit_and_begin(
        &mut self,
        ctx: &'a MetalContext,
        gate_host_waits: bool,
        on_committed: impl FnOnce(),
    ) -> Result<()> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Owned { pass, ring } => {
                let p = pass.take().expect("ForwardPass::Owned missing active pass");
                let pending = p.commit()?;
                on_committed();
                ring.push(pending)?;
                let next = ctx.begin_concurrent()?;
                if gate_host_waits {
                    next.gate_host_waits();
                }
                *pass = Some(next);
                Ok(())
            }
            #[cfg(not(target_os = "linux"))]
            Self::Owned { pass, pending } => {
                let p = pass.take().expect("ForwardPass::Owned missing active pass");
                while pending.len() >= 2 {
                    pending.pop_front().expect("in flight").wait()?;
                }
                let p_done = p.commit()?;
                on_committed();
                pending.push_back(p_done);
                let next = ctx.begin_concurrent()?;
                if gate_host_waits {
                    next.gate_host_waits();
                }
                *pass = Some(next);
                Ok(())
            }
            Self::Borrowed(_) => Ok(()),
        }
    }

    #[cfg(target_os = "linux")]
    fn run_ane(
        &mut self,
        f: impl FnOnce(
            ComputePass<'a>,
            &mut crate::ane_ffn::PendingRing<'a>,
        ) -> Result<ComputePass<'a>>,
    ) -> Result<()> {
        match self {
            Self::Owned { pass, ring } => {
                let p = pass.take().expect("ForwardPass::Owned missing active pass");
                let next = f(p, ring)?;
                *pass = Some(next);
                Ok(())
            }
            Self::Borrowed(_) => unreachable!("run_ane called on borrowed pass"),
        }
    }

    fn into_owned(self) -> ComputePass<'a> {
        match self {
            Self::Owned { pass, .. } => {
                pass.expect("ForwardPass::Owned missing active pass")
            }
            Self::Borrowed(_) => unreachable!("into_owned called on borrowed pass"),
        }
    }
}

pub(crate) fn is_routed_expert_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

/// Whether `token_embd.weight` should stay file-backed via [`PagedEmbed`]
/// under a memory limit (`LILY_EMBED_PAGED=0` maps it whole for A/B).
pub(crate) fn paged_embed_enabled(memory_limited: bool) -> bool {
    memory_limited && std::env::var("LILY_EMBED_PAGED").map_or(true, |v| v != "0")
}

/// Whether `Scratch::rel_table` (`[min(r, ATTN_ROWS), max_nh * max_ext]` F32,
/// 24 MiB on Inkling 2 Mini) is needed on `ctx`.
///
/// On GPUs with 8x8x8 FP16 cooperative matrices (without 16x16 matrix units),
/// both decode/verify (`attention_m8_split_rel_f32`) and prefill
/// (`attention_m8_rel`) fuse the F32 relative-position bias inline whenever
/// `head_dim == 128`, `rel_len == 16`, and every layer's `attn_rel_bias` is
/// F32, so `rel_table` is never read or written.
pub(crate) fn needs_rel_table_for_ctx(
    ctx: &MetalContext,
    cfg: &Config,
    all_rel_bias_f32: bool,
) -> bool {
    let always_fused = !ctx.matrix_units()
        && ik::attention_m8_split_supported(ctx)
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 256
        && cfg.head_dim == 128
        && cfg.rel_len == 16
        && all_rel_bias_f32;
    !always_fused
}

impl Inkling2Model {
    pub fn load(ctx: &MetalContext, path: &Path) -> Result<Self> {
        Self::load_locked(ctx, path, false, crate::instance::acquire)
    }

    /// The server already holds the instance lock, but probes and benchmarks
    /// load the same weights directly. Take it before either format maps any
    /// tensors. Tests supply a private lock so they can run alongside a server.
    pub(super) fn load_locked(
        ctx: &MetalContext,
        path: &Path,
        skip_routed_experts: bool,
        lock: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        Self::load_locked_with_opts(ctx, path, skip_routed_experts, None, lock)
    }

    /// Like [`Self::load_locked`], carrying `memory_limit` into GGUF loading so
    /// `token_embd.weight` can stay file-backed and `prefill_rows` caps to 256.
    pub(super) fn load_locked_with_opts(
        ctx: &MetalContext,
        path: &Path,
        skip_routed_experts: bool,
        memory_limit: Option<u64>,
        lock: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        lock()?;
        if path.is_dir() {
            return super::native::load_model(ctx, path);
        }
        Self::load_gguf(
            ctx,
            path,
            skip_routed_experts,
            repack::env_enabled(),
            memory_limit,
        )
    }

    /// [`Self::load_locked`] of a GGUF, with the [`repack`] of lossless F32
    /// loop controllers to BF16 chosen by the caller (on GPUs without matrix
    /// units only). The caller holds the instance lock.
    pub(super) fn load_gguf(
        ctx: &MetalContext,
        path: &Path,
        skip_routed_experts: bool,
        repack_bf16: bool,
        memory_limit: Option<u64>,
    ) -> Result<Self> {
        let generation = crate::engine::checkpoint::file_generation(path)?;
        let g = Gguf::open(path)?;
        let cfg = Config::from_gguf(&g)?;
        super::schema::validate(&g, &cfg)?;
        let paged_embed = paged_embed_enabled(memory_limit.is_some());
        // Repacked controllers stay out of the mapping: their F32 ranges are
        // whole 9 MiB runs per layer, past the mapping's 1 MiB gap merge.
        let mut repacked = if repack_bf16 && !ctx.matrix_units() {
            CtrlRepack::build(ctx, &g, &cfg)?
        } else {
            CtrlRepack::default()
        };
        let mut mapped = Mapped::map_only(ctx, &g, |t| {
            !(skip_routed_experts && is_routed_expert_tensor(&t.name))
                && !(paged_embed && t.name == "token_embd.weight")
                && !repacked.contains(&t.name)
        })?;
        // Pinned and counted with the weights they replace.
        mapped.buffers.extend(repacked.take_buffers());
        if let Some(line) = repacked.summary() {
            eprintln!("{line}");
        }

        let (tok_embd, tok_embd_paged) = if paged_embed {
            let info = g.require("token_embd.weight")?;
            let paged = crate::gguf::embed::PagedEmbed::open_typed(
                path,
                info.offset,
                info.rows(),
                info.row_len(),
                info.ty,
            )?;
            eprintln!(
                "inkling2: paged token_embd.weight ({}, -{:.1} MiB GPU RAM)",
                info.ty.name(),
                info.bytes as f64 / (1u64 << 20) as f64,
            );
            let dummy = Tensor::zeros(ctx, &[1], DType::I8)?;
            let placeholder = QWeight {
                t: dummy,
                ty: info.ty,
                rows: info.rows(),
                cols: info.row_len(),
                row_bytes: info.row_bytes(),
                layout: crate::kernels::glm53::QWeightLayout::RowMajor,
                mlx: None,
            };
            (placeholder, Some(std::sync::Arc::new(paged)))
        } else {
            (view_qweight(&mapped, &g, "token_embd.weight")?, None)
        };
        let tok_norm = view_f32(&mapped, &g, "token_embd_norm.weight")?;
        let output = view_qweight(&mapped, &g, "output.weight")?;
        let output_norm = view_f32(&mapped, &g, "output_norm.weight")?;
        let output_res_query = view_f32(&mapped, &g, "output_res_query.weight")?;

        // For Unsloth root layout, unpack global loop_res_query & loop_kv_res_query into per-layer [4, H].
        let unsloth_loop_q = if cfg.loop_layout == LoopLayout::Unsloth {
            Some((
                copy_f32(ctx, &g, "loop_res_query.weight")?,
                copy_f32(ctx, &g, "loop_kv_res_query.weight")?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let n = |s: &str| format!("blk.{i}.{s}");
            let is_swa = cfg.swa[i];
            let loop_core = if cfg.loop_count > 1
                && i >= cfg.loop_start
                && i < cfg.loop_end
            {
                let names = repack::ctrl_names(cfg.loop_layout)
                    .context("looped layer without a loop layout")?;
                let msg_query = match cfg.loop_layout {
                    LoopLayout::Mainline => {
                        view_f32(&mapped, &g, &n("loop_msg_query.weight"))?
                    }
                    LoopLayout::Unsloth => {
                        let (res_q, kv_q) = unsloth_loop_q
                            .as_ref()
                            .context("missing Unsloth loop query tensors")?;
                        let h = cfg.hidden;
                        let c = i - cfg.loop_start;
                        let mut packed = Vec::with_capacity(4 * h);
                        // Order: q (attn), k, v, ffn (mlp)
                        packed.extend_from_slice(&res_q[(2 * c) * h..(2 * c + 1) * h]);
                        packed.extend_from_slice(&kv_q[(2 * c) * h..(2 * c + 1) * h]);
                        packed
                            .extend_from_slice(&kv_q[(2 * c + 1) * h..(2 * c + 2) * h]);
                        packed.extend_from_slice(
                            &res_q[(2 * c + 1) * h..(2 * c + 2) * h],
                        );
                        Tensor::from_f32(ctx, &packed, &[4, h])?
                    }
                    LoopLayout::None => {
                        anyhow::bail!("looped layer without a loop layout")
                    }
                };
                let mut weight = |s: &str| match repacked.take(&n(s)) {
                    Some(w) => Ok(w),
                    None => view_qweight(&mapped, &g, &n(s)),
                };
                let ctrl = names.map(|(d, gn, fg)| {
                    Ok::<_, anyhow::Error>(LoopCtrlW {
                        down: weight(d)?,
                        gain: weight(gn)?,
                        forget: weight(fg)?,
                    })
                });
                let [c0, c1, c2, c3] = ctrl;
                Some(LoopCoreW {
                    msg_query,
                    ctrl: [c0?, c1?, c2?, c3?],
                    bf16_from_f32: repacked.layer(i),
                })
            } else {
                None
            };

            let (gate_up_exps, down_exps) = if skip_routed_experts {
                let gu_info = g.require(&n("ffn_gate_up_exps.weight"))?;
                let dn_info = g.require(&n("ffn_down_exps.weight"))?;
                let make_placeholder = |info: &crate::gguf::TensorInfo| QWeight {
                    t: tok_embd.t.clone(),
                    ty: info.ty,
                    rows: info.rows(),
                    cols: info.row_len(),
                    row_bytes: info.row_bytes(),
                    layout: crate::kernels::glm53::QWeightLayout::RowMajor,
                    mlx: None,
                };
                (make_placeholder(gu_info), make_placeholder(dn_info))
            } else {
                (
                    view_qweight(&mapped, &g, &n("ffn_gate_up_exps.weight"))?,
                    view_qweight(&mapped, &g, &n("ffn_down_exps.weight"))?,
                )
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: if is_swa {
                    Some(view_f32(&mapped, &g, &n("attn_norm.weight"))?)
                } else {
                    None
                },
                attn_q_inp_norm: if !is_swa {
                    Some(view_f32(&mapped, &g, &n("attn_q_inp_norm.weight"))?)
                } else {
                    None
                },
                attn_k_inp_norm: if !is_swa {
                    Some(view_f32(&mapped, &g, &n("attn_k_inp_norm.weight"))?)
                } else {
                    None
                },
                attn_v_inp_norm: if !is_swa {
                    Some(view_f32(&mapped, &g, &n("attn_v_inp_norm.weight"))?)
                } else {
                    None
                },
                wq: view_qweight(&mapped, &g, &n("attn_q.weight"))?,
                wk: view_qweight(&mapped, &g, &n("attn_k.weight"))?,
                wv: view_qweight(&mapped, &g, &n("attn_v.weight"))?,
                wo: view_qweight(&mapped, &g, &n("attn_output.weight"))?,
                attn_gate: view_qweight(&mapped, &g, &n("attn_gate.weight"))?,
                attn_q_clip: view_f32(&mapped, &g, &n("attn_q_clip.weight"))?,
                attn_sink_proj: view_qweight(&mapped, &g, &n("attn_sink_proj.weight"))?,
                attn_rel: view_qweight(&mapped, &g, &n("attn_rel.weight"))?,
                attn_rel_bias: view_qweight(&mapped, &g, &n("attn_rel_bias.weight"))?,
                attn_rel_clip: view_f32(&mapped, &g, &n("attn_rel_clip.weight"))?,
                attn_k_conv: view_f32(&mapped, &g, &n("attn_k_conv.weight"))?,
                attn_v_conv: view_f32(&mapped, &g, &n("attn_v_conv.weight"))?,
                attn_k_conv_proj: if !is_swa {
                    Some(view_qweight(&mapped, &g, &n("attn_k_conv_proj.weight"))?)
                } else {
                    None
                },
                attn_v_conv_proj: if !is_swa {
                    Some(view_qweight(&mapped, &g, &n("attn_v_conv_proj.weight"))?)
                } else {
                    None
                },
                attn_post_conv: view_f32(&mapped, &g, &n("attn_post_conv.weight"))?,
                ffn_post_conv: view_f32(&mapped, &g, &n("ffn_post_conv.weight"))?,
                attn_res_query: if i > 0 {
                    Some(view_f32(&mapped, &g, &n("attn_res_query.weight"))?)
                } else {
                    None
                },
                ffn_res_query: view_f32(&mapped, &g, &n("ffn_res_query.weight"))?,
                ffn_norm: view_f32(&mapped, &g, &n("ffn_norm.weight"))?,
                router: view_qweight(&mapped, &g, &n("ffn_gate_inp.weight"))?,
                exp_probs_b: if g.tensor(&n("exp_probs_b.bias")).is_some() {
                    Some(view_f32(&mapped, &g, &n("exp_probs_b.bias"))?)
                } else {
                    None
                },
                gate_up_exps,
                gate_up_scale: if g.tensor(&n("ffn_gate_up_exps.scale")).is_some() {
                    Some(view_f32(&mapped, &g, &n("ffn_gate_up_exps.scale"))?)
                } else {
                    None
                },
                down_exps,
                down_scale: if g.tensor(&n("ffn_down_exps.scale")).is_some() {
                    Some(view_f32(&mapped, &g, &n("ffn_down_exps.scale"))?)
                } else {
                    None
                },
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        let schedule = cfg.schedule();
        let checkpoint_id =
            crate::engine::checkpoint::checkpoint_identity(&g, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let default_prefill = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_ROWS_MU
        } else {
            PREFILL_ROWS
        };
        let prefill_rows = crate::experts::expert_cache::plan::prefill_rows_for_limit(
            default_prefill,
            memory_limit,
        );
        Ok(Self {
            checkpoint_id: Some(checkpoint_id),
            cfg,
            mapped,
            tok_embd,
            tok_embd_paged,
            tok_norm,
            output,
            draft_output: None,
            output_norm,
            output_res_query,
            layers,
            schedule,
            prefill_rows,
            memory_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: None,
            expert_cache: None,
            #[cfg(target_os = "linux")]
            ane: None,
        })
    }

    /// Attaches a 2-tensor GGUF [`crate::experts::expert_cache::ExpertCache`]
    /// and binds every physical layer's `gate_up_exps` / `down_exps` views and
    /// `slot_of` lookup table to the cache's GPU bucket slabs.
    pub(crate) fn attach_expert_cache(
        &mut self,
        cache: crate::experts::expert_cache::ExpertCache,
    ) -> Result<()> {
        for (il, layer) in self.layers.iter_mut().enumerate() {
            let (gu, dn, slot_of, n_slots) = cache.gguf_fused_layer_weights(il)?;
            layer.gate_up_exps = gu;
            layer.down_exps = dn;
            layer.slot_of = Some(slot_of);
            layer.n_slots = n_slots;
        }
        self.expert_cache = Some(cache);
        Ok(())
    }

    pub fn weight_buffers(&self) -> Vec<Buffer> {
        let mut bufs = self.mapped.buffers();
        if let Some((_, buf)) = &self.draft_output {
            bufs.push(buf.clone());
        }
        if let Some(df) = &self.dflash2 {
            bufs.extend(df.buffers.iter().cloned());
        }
        bufs
    }

    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()` across
    /// text prefill and vision ANE programs.
    pub fn ane_non_vulkan_bytes(&self) -> usize {
        let vision = self.vision.as_ref().map_or(0, |v| v.ane_non_vulkan_bytes());
        #[cfg(target_os = "linux")]
        let text = self.ane.as_ref().map_or(0, |a| a.non_vulkan_resident_bytes());
        #[cfg(not(target_os = "linux"))]
        let text = 0;
        text.saturating_add(vision)
    }

    /// Output projection for DSpark speculative drafting (fast Q4_0 copy when
    /// available; verification always uses exact `self.output`).
    pub fn draft_output_head(&self) -> &QWeight {
        self.draft_output.as_ref().map_or(&self.output, |(q, _)| q)
    }

    /// Global-layer KV bytes per token (F16 K + F16 V across all global visit slots + DSpark KV).
    pub fn bytes_per_token(&self) -> usize {
        let target: usize = (0..self.cfg.n_visits)
            .map(|slot| {
                let p = self.cfg.phys_of_slot(slot);
                if self.cfg.swa[p] { 0 } else { 2 * 2 * self.cfg.kv_width(p) }
            })
            .sum();
        let dspark = self.dspark.as_ref().map_or(0, |ds| {
            ds.cfg.n_layer * 2 * 2 * ds.cfg.n_head_kv * ds.cfg.head_dim
        });
        target + dspark
    }

    /// Bytes per row of the widest global K+V pair (target or DSpark), which
    /// `ensure_capacity` transiently holds twice while resizing layer by layer.
    pub fn widest_global_kv_bytes_per_token(&self) -> usize {
        let target = (0..self.cfg.n_visits)
            .filter_map(|slot| {
                let p = self.cfg.phys_of_slot(slot);
                (!self.cfg.swa[p]).then(|| 2 * 2 * self.cfg.kv_width(p))
            })
            .max()
            .unwrap_or(0);
        let dspark = self
            .dspark
            .as_ref()
            .map_or(0, |ds| 2 * 2 * ds.cfg.n_head_kv * ds.cfg.head_dim);
        target.max(dspark)
    }

    /// Maximum draft tokens a single `verify` pass can accept (`<= 7`, keeping
    /// verify within `1 + 7 = 8` rows for split-K attention and MoE).
    pub(crate) fn verify_max_drafts(&self) -> usize {
        if (self.dspark.is_some() || self.dflash2.is_some()) && self.drafts > 0 {
            self.drafts.min(super::dspark::MAX_DRAFTS)
        } else {
            0
        }
    }

    fn needs_rel_table(&self, ctx: &MetalContext) -> bool {
        let all_f32 =
            self.layers.iter().all(|l| l.attn_rel_bias.ty == GgmlType::F32);
        needs_rel_table_for_ctx(ctx, &self.cfg, all_f32)
    }

    /// Peak GPU bytes one session holds on its way to `capacity` rows with
    /// `checkpoints` snapshots, including the single global K+V layer pair
    /// transiently held twice during `ensure_capacity`. Snapshots only save
    /// up to `window` SWA rows (never the `ATTN_ROWS` write-ahead slack).
    pub fn session_peak(&self, capacity: usize, checkpoints: usize) -> u64 {
        let per_tok = self.bytes_per_token() as u64;
        let live_rec = self.recurrent_bytes() as u64;
        let snap_rec = self.snapshot_bytes(self.cfg.window) as u64;
        let resize = self.widest_global_kv_bytes_per_token() as u64;
        live_rec
            + snap_rec * checkpoints as u64
            + capacity as u64 * (per_tok + resize)
    }

    /// Size the first allocation for one chunk on resident base loads.
    /// Fitted sessions keep their full rings because the fit reserves
    /// space to resize only one global K/V pair at a time.
    fn local_slots(&self, rows: usize) -> usize {
        use crate::engine::Scheduling;
        if rows <= ATTN_ROWS && self.max_batch_rows() > 0 {
            ATTN_ROWS
        } else {
            self.cfg.window + ATTN_ROWS
        }
    }

    pub(super) fn live_recurrent_bytes(&self, rows: usize) -> usize {
        recurrent_bytes_for_rows(&self.cfg, self.local_slots(rows))
            + self.draft_recurrent_bytes()
    }

    /// Reserve full-size rings, all histories and assistant state when fitting.
    pub fn recurrent_bytes(&self) -> usize {
        recurrent_bytes_for_cfg(&self.cfg) + self.draft_recurrent_bytes()
    }

    /// The drafter keeps its existing checkpoint size. Only target rings
    /// can discard unused capacity when saving a short prefix.
    pub(super) fn snapshot_bytes(&self, pos: usize) -> usize {
        snapshot_bytes_for_cfg(&self.cfg, pos) + self.draft_recurrent_bytes()
    }

    fn draft_recurrent_bytes(&self) -> usize {
        let dspark = self.dspark.as_ref().map_or(0, |ds| ds.cfg.hidden * 4);
        let dflash2 = self
            .dflash2
            .as_ref()
            .and_then(|df| df.config.ring_bytes().ok())
            .unwrap_or(0) as usize;
        dspark + dflash2
    }

    pub fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Inkling2State> {
        let max_cap = self.fitted_context.map(capacity_cap).unwrap_or(MAX_SEQ).max(64);
        let cap = capacity.clamp(64, max_cap);
        let mut state =
            Inkling2State::base(ctx, &self.cfg, cap, max_cap, self.local_slots(cap))?;
        let dflash2 = self
            .dflash2
            .as_ref()
            .map(|df| crate::dflash2::DFlash2State::new(ctx, &df.config))
            .transpose()?;
        let hybrid = match (&self.dflash2, &self.dspark) {
            (Some(df), Some(_)) if crate::dflash2::dflash2_hybrid_env() => {
                Some(crate::dflash2::HybridDrafter::new(df.config.sliding_window))
            }
            _ => None,
        };
        let has_df2 = dflash2.is_some();
        if let Some(d) = &self.dspark {
            state.dspark = Some(DsparkState::new(ctx, &d.cfg, cap, max_cap)?);
        }
        state.dflash2 = dflash2;
        state.hybrid = hybrid;
        state.last_draft_dflash2 = has_df2;
        state.last_verified_dflash2 = has_df2;
        Ok(state)
    }

    pub fn new_scratch(&self, ctx: &MetalContext, max_rows: usize) -> Result<Scratch> {
        let r = max_rows.max(1);
        let h = self.cfg.hidden;
        let max_qw =
            (0..self.cfg.n_phys).map(|p| self.cfg.q_width(p)).max().unwrap_or(h);
        let max_kw =
            (0..self.cfg.n_phys).map(|p| self.cfg.kv_width(p)).max().unwrap_or(h);
        let max_nh = self.cfg.n_head.iter().copied().max().unwrap_or(1);
        let max_nkv = self.cfg.n_head_kv.iter().copied().max().unwrap_or(1);
        let max_ext = self.cfg.window.max(self.cfg.rel_extent);
        let rank = self.cfg.loop_gate_rank.max(1);
        let k_exp = self.cfg.n_expert_used;
        let ff = self.cfg.ff_expert;

        let mut block_bufs = Vec::with_capacity(16);
        for _ in 0..16 {
            block_bufs.push(Tensor::zeros(ctx, &[r, h], DType::F32)?);
        }

        let cur = Tensor::zeros(ctx, &[r, h], DType::F32)?;
        let bank_out = Tensor::zeros(ctx, &[r, h], DType::F32)?;

        // Precompute every static pointer table for `inkling2_mix` across all visits + output.
        let mut ptrs_u64: Vec<u64> = Vec::new();
        let mut push_ptrs = |refs: &[&Tensor]| -> (usize, usize) {
            let entry_off = ptrs_u64.len() * 2; // u32 element offset (each u64 = 2 u32s)
            let mut raw = [0u64; 16];
            for (i, t) in refs.iter().enumerate() {
                raw[i] = t.buffer().address() + t.binding().1 as u64;
            }
            ptrs_u64.extend_from_slice(&raw);
            (entry_off, refs.len())
        };

        let mut visit_plans = Vec::with_capacity(self.schedule.len());
        let mut blocks: Vec<usize> = Vec::with_capacity(16);
        let mut prelude_blocks: Vec<usize> = Vec::new();
        let mut bank_indices: Vec<usize> = Vec::new();
        let mut next_buf = 0usize;

        for &(_slot, ip, pass_idx) in &self.schedule {
            let loop_action = if self.cfg.loop_count > 1 && ip == self.cfg.loop_start {
                if pass_idx == 0 {
                    prelude_blocks = blocks.clone();
                    LoopAction::SavePrelude
                } else {
                    bank_indices = blocks[prelude_blocks.len() + 1..].to_vec();
                    blocks = prelude_blocks.clone();
                    LoopAction::RestorePrelude
                }
            } else {
                LoopAction::None
            };

            let layer = &self.layers[ip];
            let has_msg = pass_idx > 0 && layer.loop_core.is_some();

            let msg_ptrs = if has_msg {
                let mut refs: Vec<&Tensor> =
                    bank_indices.iter().map(|&bi| &block_bufs[bi]).collect();
                refs.push(&bank_out);
                Some(push_ptrs(&refs))
            } else {
                None
            };

            let attn_ptrs = if layer.attn_res_query.is_some() {
                let mut refs: Vec<&Tensor> =
                    blocks.iter().map(|&bi| &block_bufs[bi]).collect();
                refs.push(&cur);
                Some(push_ptrs(&refs))
            } else {
                None
            };

            let block_save_idx = if ip.is_multiple_of(self.cfg.attn_res_block_size) {
                let b_idx = next_buf % block_bufs.len();
                next_buf += 1;
                blocks.push(b_idx);
                Some(b_idx)
            } else {
                None
            };

            let ffn_ptrs = {
                let mut refs: Vec<&Tensor> =
                    blocks.iter().map(|&bi| &block_bufs[bi]).collect();
                refs.push(&cur);
                push_ptrs(&refs)
            };

            visit_plans.push(VisitPlan {
                loop_action,
                msg_ptrs,
                attn_ptrs,
                block_save_idx,
                ffn_ptrs,
            });
        }

        let output_ptrs = {
            let mut refs: Vec<&Tensor> =
                blocks.iter().map(|&bi| &block_bufs[bi]).collect();
            refs.push(&cur);
            push_ptrs(&refs)
        };

        let ptrs_table = Tensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&ptrs_u64),
            &[ptrs_u64.len() * 2],
            DType::U32,
        )?;

        let dspark_cap = if let Some(ds) = &self.dspark {
            Some(Tensor::zeros(ctx, &[ds.cfg.target_layers.len(), r, h], DType::F32)?)
        } else {
            None
        };

        let verify_drafts = self.verify_max_drafts();
        let verify = if verify_drafts > 0 {
            let mv = (1 + verify_drafts).min(r);
            let hist_len = self.cfg.sconv_l_cache - 1;
            let mut trace = Vec::with_capacity(self.cfg.n_visits);
            for slot in 0..self.cfg.n_visits {
                let p = self.cfg.phys_of_slot(slot);
                let kw = self.cfg.kv_width(p);
                let tr_rows = mv + hist_len - 1;
                trace.push([
                    Tensor::zeros(ctx, &[tr_rows, kw], DType::F32)?,
                    Tensor::zeros(ctx, &[tr_rows, kw], DType::F32)?,
                    Tensor::zeros(ctx, &[tr_rows, h], DType::F32)?,
                    Tensor::zeros(ctx, &[tr_rows, h], DType::F32)?,
                ]);
            }
            Some(VerifyScratch {
                max_rows: mv,
                logits_raw: Tensor::zeros(
                    ctx,
                    &[mv, self.cfg.vocab_padded],
                    DType::F32,
                )?,
                logits: Tensor::zeros(ctx, &[mv, self.cfg.vocab_unpadded], DType::F32)?,
                draws_gpu: Tensor::zeros(ctx, &[mv], DType::U32)?,
                argmax_val: Tensor::zeros(ctx, &[mv, 64], DType::F32)?,
                argmax_idx: Tensor::zeros(ctx, &[mv, 64], DType::U32)?,
                spec_meta: Tensor::zeros(ctx, &[6], DType::U32)?,
                pos_gpu: Tensor::zeros(ctx, &[1], DType::U32)?,
                step_gpu: Tensor::zeros(ctx, &[mv], DType::U32)?,
                rb_table: Tensor::zeros(ctx, &[self.cfg.n_visits * 4 * 6], DType::U32)?,
                rb_key: (0, 0),
                rb_kept: Tensor::zeros(ctx, &[2], DType::U32)?,
                trace,
                draft_dists: crate::kernels::sample::DraftDists::new(
                    ctx,
                    mv.saturating_sub(1).max(1),
                )?,
                dflash2_tokens: Tensor::zeros(ctx, &[mv], DType::U32)?,
                dflash2_probs: Tensor::zeros(ctx, &[mv], DType::F32)?,
                pending: None,
                #[cfg(target_os = "linux")]
                ahead: None,
            })
        } else {
            None
        };

        let rel_rows = r.min(ATTN_ROWS);
        let scalar_moe_rows =
            if ctx.matrix_units() && h.is_multiple_of(64) && ff.is_multiple_of(64) {
                r.min(ATTN_SPLIT_MAX_ROWS)
            } else {
                r
            };
        let max_group_tiles = (r * k_exp).div_ceil(32) + self.cfg.n_expert + 1;
        let moe_group_tiles =
            Some(Tensor::zeros(ctx, &[3 * max_group_tiles], DType::U32)?);
        let (xb, moe_mid_bf16) = if ctx.matrix_units() {
            (
                Some(Tensor::zeros(ctx, &[r, (2 * h).max(max_qw)], DType::BF16)?),
                Some(Tensor::zeros(ctx, &[r * k_exp, ff], DType::BF16)?),
            )
        } else {
            (None, None)
        };

        let out_rows = crate::engine::Scheduling::max_batch_rows(self).clamp(1, r);
        let batch_logits =
            Tensor::zeros(ctx, &[out_rows, self.cfg.vocab_unpadded], DType::F32)?;
        Ok(Scratch {
            max_rows: r,
            ids: Tensor::zeros(ctx, &[r], DType::U32)?,
            next_token: Tensor::zeros(ctx, &[2], DType::U32)?,
            logits: batch_logits.view(0, &[self.cfg.vocab_unpadded])?,
            logits_raw: Tensor::zeros(
                ctx,
                &[out_rows, self.cfg.vocab_padded],
                DType::F32,
            )?,
            batch_logits,
            batch_draws: Tensor::zeros(ctx, &[out_rows], DType::U32)?,
            session_samplers: Vec::new(),
            sampler: SamplerScratch::new(ctx, self.cfg.vocab_unpadded)?,
            dspark_cap,
            verify,
            cur,
            inp_sa: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ffn_inp: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            prelude_cur: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            bank_out,
            block_bufs,
            ptrs_table,
            visit_plans,
            output_ptrs,
            mix_out: Tensor::zeros(ctx, &[4, r, h], DType::F32)?,
            msg_out: Tensor::zeros(ctx, &[4, r, h], DType::F32)?,
            attn_in: [
                Tensor::zeros(ctx, &[r, h], DType::F32)?,
                Tensor::zeros(ctx, &[r, h], DType::F32)?,
                Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ],
            attn_in_bf16: if ctx.matrix_units() {
                Some([
                    Tensor::zeros(ctx, &[r.min(ATTN_SPLIT_MAX_ROWS), h], DType::BF16)?,
                    Tensor::zeros(ctx, &[r.min(ATTN_SPLIT_MAX_ROWS), h], DType::BF16)?,
                    Tensor::zeros(ctx, &[r.min(ATTN_SPLIT_MAX_ROWS), h], DType::BF16)?,
                ])
            } else {
                None
            },
            ctrl_cat: Tensor::zeros(ctx, &[r, 2 * h], DType::F32)?,
            ctrl_mid: Tensor::zeros(ctx, &[3, r, rank], DType::F32)?,
            ctrl_gain: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ctrl_forget: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ctrl_widen: if self
                .layers
                .iter()
                .any(|l| l.loop_core.as_ref().is_some_and(|lc| lc.bf16_from_f32))
            {
                Some(Tensor::zeros(ctx, &[4 * h * rank], DType::F32)?)
            } else {
                None
            },
            q: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            k_raw: Tensor::zeros(ctx, &[r, max_kw], DType::F32)?,
            v_raw: Tensor::zeros(ctx, &[r, max_kw], DType::F32)?,
            k_dyn: Tensor::zeros(
                ctx,
                &[r, max_nkv * self.cfg.sconv_l_cache],
                DType::F32,
            )?,
            v_dyn: Tensor::zeros(
                ctx,
                &[r, max_nkv * self.cfg.sconv_l_cache],
                DType::F32,
            )?,
            r_proj: Tensor::zeros(ctx, &[r, max_nh * self.cfg.rel_len], DType::F32)?,
            rel_table: if self.needs_rel_table(ctx) {
                Some(Tensor::zeros(ctx, &[rel_rows, max_nh * max_ext], DType::F32)?)
            } else {
                None
            },
            sinks: Tensor::zeros(ctx, &[r, max_nh], DType::F32)?,
            attn_partial: Tensor::zeros(
                ctx,
                &[
                    ATTN_SPLIT_MAX_ROWS,
                    max_nh,
                    ik::ATTN_SPLIT_MAX_CHUNKS,
                    ik::PARTIAL_WIDTH,
                ],
                DType::F32,
            )?,
            attn_out: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            attn_gate: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            wo_out: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ffn_normed: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            router_logits: Tensor::zeros(ctx, &[r, self.cfg.n_expert], DType::F32)?,
            exp_ids: Tensor::zeros(ctx, &[r * k_exp], DType::U32)?,
            moe_slots: self
                .expert_cache
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r * k_exp], DType::U32))
                .transpose()?,
            moe_gu_scale_rk: self
                .expert_cache
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r * k_exp], DType::F32))
                .transpose()?,
            moe_dn_scale_rk: self
                .expert_cache
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r * k_exp], DType::F32))
                .transpose()?,
            exp_w: Tensor::zeros(ctx, &[r * k_exp], DType::F32)?,
            sorted_rk: Tensor::zeros(ctx, &[r * k_exp], DType::U32)?,
            moe_tiles: Tensor::zeros(ctx, &[r * k_exp * 4], DType::U32)?,
            moe_n_tiles: Tensor::zeros(ctx, &[12], DType::U32)?,
            situ_out: Tensor::zeros(ctx, &[scalar_moe_rows * k_exp, ff], DType::F32)?,
            down_out: Tensor::zeros(ctx, &[r * k_exp, h], DType::F32)?,
            moe_out: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            xb,
            moe_mid_bf16,
            moe_group_tiles,
            dflash2: self
                .dflash2
                .as_ref()
                .map(|df| {
                    let mv = (1 + verify_drafts).clamp(1, r);
                    crate::dflash2::DFlash2Scratch::new_with_prefill_cap(
                        ctx, &df.config, r, mv, None,
                    )
                })
                .transpose()?,
            dflash2_dequant: Tensor::zeros(
                ctx,
                &[self
                    .dflash2
                    .as_ref()
                    .map_or(2, |df| df.config.dequant_scratch_elems(r))],
                DType::BF16,
            )?,
            dflash2_embed_f32: Tensor::zeros(
                ctx,
                &[self.dflash2.as_ref().map_or(1, |df| df.config.block_size * h)],
                DType::F32,
            )?,
            dflash2_pred_f32: Tensor::zeros(
                ctx,
                &[self.dflash2.as_ref().map_or(1, |df| df.config.block_size * h)],
                DType::F32,
            )?,
            embed_staging: self
                .tok_embd_paged
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r, h], DType::F32))
                .transpose()?,
            tok_embd_paged: self.tok_embd_paged.clone(),
        })
    }

    /// Encodes `rows` tokens into a single `ComputePass` with zero host-GPU syncs.
    /// When `verify_mode` is true, records per-row short-conv history traces and
    /// computes logits for all `rows` tokens into `sc.verify.logits`.
    /// Whether all attention layers take a `Param::Gpu`-capable split-K
    /// cooperative-matrix path (`kv_prep_dyn` + `attention_mu_split_rel_dyn` or
    /// `attention_m8_split_rel_dyn`) at `(rows, pos)`.
    pub fn can_use_dyn_pos_verify(
        &self,
        ctx: &MetalContext,
        state: &Inkling2State,
        rows: usize,
        pos: usize,
    ) -> bool {
        let min_swa_slots = if ctx.matrix_units() {
            128
        } else if ik::attention_m8_split_supported(ctx) {
            64
        } else {
            return false;
        };
        if !(rows >= 2
            && rows <= ATTN_SPLIT_MAX_ROWS
            && self.cfg.head_dim == 128
            && self.cfg.rel_len == 16)
        {
            return false;
        }
        if ik::attn_mu_split_global_key(pos, true)
            != ik::attn_mu_split_global_key(pos + rows - 1, true)
            || ik::attn_mu_split_grid_ex(pos, rows, false, self.cfg.window, true).1 == 0
        {
            return false;
        }
        for &(slot, ip, _) in &self.schedule {
            let layer = &self.layers[ip];
            if layer.attn_rel_bias.ty != crate::gguf::GgmlType::F32 {
                return false;
            }
            if layer.is_swa
                && (state.slots[slot].slots < min_swa_slots
                    || ik::attn_mu_split_grid_ex(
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_rows(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        state: &Inkling2State,
        sc: &Scratch,
        rows: usize,
        ids_override: Option<&Tensor>,
        raw_embd: bool,
        compute_logits: bool,
        capture_dspark: bool,
        verify_mode: bool,
    ) -> Result<()> {
        self.encode_forward_rows_dyn(
            ctx,
            cp,
            state,
            sc,
            rows,
            ids_override,
            raw_embd,
            compute_logits,
            capture_dspark,
            verify_mode,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward_rows_dyn(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        state: &Inkling2State,
        sc: &Scratch,
        rows: usize,
        ids_override: Option<&Tensor>,
        raw_embd: bool,
        compute_logits: bool,
        capture_dspark: bool,
        verify_mode: bool,
        pos_gpu: Option<(&Tensor, usize)>,
    ) -> Result<()> {
        self.encode_forward_rows_dyn_with_aux(
            ctx,
            cp,
            state,
            sc,
            rows,
            ids_override,
            raw_embd,
            compute_logits,
            capture_dspark,
            verify_mode,
            pos_gpu,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_forward_rows_dyn_with_aux(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        state: &Inkling2State,
        sc: &Scratch,
        rows: usize,
        ids_override: Option<&Tensor>,
        raw_embd: bool,
        compute_logits: bool,
        capture_dspark: bool,
        verify_mode: bool,
        pos_gpu: Option<(&Tensor, usize)>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let mut fp = ForwardPass::Borrowed(cp);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &Layout::Sequence { state, len: rows },
            sc,
            ids_override,
            raw_embd,
            compute_logits,
            capture_dspark,
            verify_mode,
            pos_gpu,
            dflash2_aux,
        )
    }

    pub(super) fn encode_sessions(
        &self,
        ctx: &MetalContext,
        cp: &ComputePass<'_>,
        layout: &Layout<'_, Inkling2State>,
        sc: &Scratch,
        ids: &Tensor,
    ) -> Result<()> {
        ensure!(
            self.tok_embd_paged.is_none(),
            "batched decode over paged token_embd is unsupported"
        );
        self.encode_forward_rows_pass(
            ctx,
            &mut ForwardPass::Borrowed(cp),
            layout,
            sc,
            Some(ids),
            false,
            true,
            false,
            false,
            None,
            None,
        )?;
        cp.memory_barrier()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_forward_rows_pass<'a, 'b>(
        &self,
        ctx: &'a MetalContext,
        fp: &mut ForwardPass<'a, 'b>,
        layout: &Layout<'_, Inkling2State>,
        sc: &Scratch,
        ids_override: Option<&Tensor>,
        raw_embd: bool,
        compute_logits: bool,
        capture_dspark: bool,
        verify_mode: bool,
        pos_gpu: Option<(&Tensor, usize)>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let rows = layout.len();
        let sessions = matches!(layout, Layout::Sessions(_));
        const { assert!(crate::engine::scheduling::DEFAULT_MAX_BATCH <= 4) };
        ensure!(
            rows >= 1 && rows <= sc.max_rows,
            "forward_rows {rows} > {}",
            sc.max_rows
        );
        if let Layout::Sequence { state, .. } = layout {
            let pos0 = pos_gpu.map_or(state.pos, |(_, p)| p);
            ensure!(
                pos0 + rows <= state.capacity,
                "forward_rows pos {pos0} + {rows} > capacity {}",
                state.capacity
            );
        }
        let pos_param = pos_gpu.map(|(t, _)| {
            let (b, o) = t.binding();
            crate::metal::Param::Gpu(b, o)
        });
        let h = self.cfg.hidden;
        let row_elems = rows * h;

        // 1. Embedding + optional token_embd_norm (skipped for image embeddings!).
        if !raw_embd {
            let cp = fp.as_pass();
            let emb_src = if let Some(staged) = &sc.embed_staging {
                ensure!(
                    ids_override.is_none(),
                    "ids_override is unsupported with paged token_embd"
                );
                staged
            } else {
                let ids = ids_override.unwrap_or(&sc.ids);
                ik::embed(ctx, cp, ids, &self.tok_embd, &sc.cur, rows)?;
                cp.memory_barrier()?;
                &sc.cur
            };
            ik::rms_norm(
                ctx,
                cp,
                emb_src,
                Some(&self.tok_norm),
                &sc.cur,
                rows,
                h,
                self.cfg.rms_eps,
            )?;
            cp.memory_barrier()?;
        }

        let target_layers: &[usize] =
            self.dspark.as_ref().map_or(&[], |d| d.cfg.target_layers.as_slice());

        let gated = self.expert_cache.is_some();
        for (visit_idx, &(slot, ip, pass_idx)) in self.schedule.iter().enumerate() {
            let cp = fp.as_pass();
            let plan = &sc.visit_plans[visit_idx];

            // Loop core state management (all on GPU).
            match plan.loop_action {
                LoopAction::None => {}
                LoopAction::SavePrelude => {
                    ik::copy_f32(ctx, cp, &sc.cur, &sc.prelude_cur, row_elems)?;
                    cp.memory_barrier()?;
                }
                LoopAction::RestorePrelude => {
                    ik::copy_f32(ctx, cp, &sc.cur, &sc.bank_out, row_elems)?;
                    cp.memory_barrier()?;
                    ik::copy_f32(ctx, cp, &sc.prelude_cur, &sc.cur, row_elems)?;
                    cp.memory_barrier()?;
                }
            }

            // Capture target hidden state for DSpark / DFlash2 into GPU scratch.
            if capture_dspark
                && let Some(cap_buf) = &sc.dspark_cap
                && let Some(ti) = target_layers.iter().position(|&l| l == visit_idx)
            {
                let dst = cap_buf.view(ti * sc.max_rows * h, &[rows, h])?;
                ik::copy_f32(ctx, cp, &sc.cur, &dst, row_elems)?;
            }
            if let (Some(df), Some((dst_aux, skip, count))) =
                (&self.dflash2, dflash2_aux)
                && let Some(tap) =
                    df.config.target_layer_ids.iter().position(|&l| l == visit_idx)
            {
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    cp,
                    &sc.cur,
                    dst_aux,
                    h,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                cp.level_barrier(&[dst_aux])?;
            }

            let layer = &self.layers[ip];

            let nh = self.cfg.n_head[ip];
            let nkv = self.cfg.n_head_kv[ip];
            let ext = self.cfg.rel_extent_of(ip);
            let has_msg = pass_idx > 0 && layer.loop_core.is_some();

            // Cross-pass messages + save inpSA = cur + attention-residual mix (+ fused SWA norm when !has_msg!).
            if let Some((off, n_states)) = plan.msg_ptrs {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("msg_ptrs present without loop_core")?;
                let ptrs = sc.ptrs_table.view(off, &[32])?;
                ik::attn_res_mix(
                    ctx,
                    cp,
                    &ptrs,
                    &lc.msg_query,
                    &sc.msg_out,
                    rows,
                    h,
                    n_states,
                    4,
                    1e-6,
                )?;
            }

            let bf16_attn_all =
                layer.wq.ty == GgmlType::Bf16
                    && layer.wk.ty == GgmlType::Bf16
                    && layer.wv.ty == GgmlType::Bf16
                    && layer.attn_rel.ty == GgmlType::Bf16
                    && layer.attn_sink_proj.ty == GgmlType::Bf16
                    && layer.attn_gate.ty == GgmlType::Bf16
                    && layer.wk.cols == layer.wq.cols
                    && layer.wv.cols == layer.wq.cols
                    && layer.attn_rel.cols == layer.wq.cols
                    && layer.attn_sink_proj.cols == layer.wq.cols
                    && layer.attn_gate.cols == layer.wq.cols
                    && layer.attn_k_conv_proj.as_ref().is_none_or(|w| {
                        w.ty == GgmlType::Bf16 && w.cols == layer.wq.cols
                    })
                    && layer.attn_v_conv_proj.as_ref().is_none_or(|w| {
                        w.ty == GgmlType::Bf16 && w.cols == layer.wq.cols
                    });
            let can_cmat_x3 = ctx.matrix_units()
                && rows <= 16
                && bf16_attn_all
                && layer.wq.cols.is_multiple_of(64);
            let can_bf16_x3 = !ctx.matrix_units()
                && rows <= 8
                && bf16_attn_all
                && layer.wq.cols.is_multiple_of(8);
            let can_mix_q1_bf16 = h.is_multiple_of(4)
                && h <= 4096
                && (h / 4).div_ceil(32) * 32 <= ctx.max_workgroup_invocations()
                && (h / 4).div_ceil(32) <= 20
                && plan.attn_ptrs.is_none_or(|(_, ns)| ns <= 8);
            let use_qkv_bf16 = can_cmat_x3
                && sc.attn_in_bf16.is_some()
                && rows <= ATTN_SPLIT_MAX_ROWS
                && h.is_multiple_of(4)
                && (!layer.is_swa || has_msg || can_mix_q1_bf16);
            let qkv_out_0 = if use_qkv_bf16 {
                &sc.attn_in_bf16.as_ref().unwrap()[0]
            } else {
                &sc.attn_in[0]
            };
            let qkv_out_1 = if use_qkv_bf16 {
                &sc.attn_in_bf16.as_ref().unwrap()[1]
            } else {
                &sc.attn_in[1]
            };
            let qkv_out_2 = if use_qkv_bf16 {
                &sc.attn_in_bf16.as_ref().unwrap()[2]
            } else {
                &sc.attn_in[2]
            };
            let mix_direct_global =
                !layer.is_swa && !has_msg && layer.attn_res_query.is_some();
            let mix_direct_msg = has_msg && layer.attn_res_query.is_some();
            let mut swa_norm_fused = false;
            if let (Some(q_res), Some((off, n_states))) =
                (&layer.attn_res_query, plan.attn_ptrs)
            {
                let n_q = if layer.is_swa { 1 } else { 3 };
                let ptrs = sc.ptrs_table.view(off, &[32])?;
                if layer.is_swa && !has_msg {
                    // Fuse inp_sa copy + SWA attn_norm (+ BF16 conversion) right into attn_res_mix!
                    ik::attn_res_mix_fused(
                        ctx,
                        cp,
                        &ptrs,
                        q_res,
                        qkv_out_0,
                        Some(&sc.inp_sa),
                        layer.attn_norm.as_ref(),
                        rows,
                        h,
                        n_states,
                        1,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    swa_norm_fused = true;
                } else if mix_direct_global
                    && can_mix_q1_bf16
                    && let (Some(qn), Some(kn), Some(vn)) = (
                        layer.attn_q_inp_norm.as_ref(),
                        layer.attn_k_inp_norm.as_ref(),
                        layer.attn_v_inp_norm.as_ref(),
                    )
                {
                    // Fuse inp_sa copy + 3-way RMSNorm (+ BF16 conversion) right into attn_res_mix!
                    ik::attn_res_mix_q3_norm(
                        ctx,
                        cp,
                        &ptrs,
                        q_res,
                        Some(&sc.inp_sa),
                        [qn, kn, vn],
                        [qkv_out_0, qkv_out_1, qkv_out_2],
                        rows,
                        h,
                        n_states,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    swa_norm_fused = true;
                } else {
                    ik::attn_res_mix_fused(
                        ctx,
                        cp,
                        &ptrs,
                        q_res,
                        &sc.mix_out,
                        Some(&sc.inp_sa),
                        None,
                        rows,
                        h,
                        n_states,
                        n_q,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    if !mix_direct_global && !mix_direct_msg {
                        cp.memory_barrier()?;
                        for j in 0..3 {
                            let src_j = if layer.is_swa { 0 } else { j };
                            let src_v =
                                sc.mix_out.view(src_j * row_elems, &[rows, h])?;
                            ik::copy_f32(ctx, cp, &src_v, &sc.attn_in[j], row_elems)?;
                        }
                    }
                }
            } else if layer.is_swa && !has_msg {
                // Visit 0: overlap inp_sa copy and attention RMSNorm directly from `cur`.
                let norm =
                    layer.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                ik::copy_f32(ctx, cp, &sc.cur, &sc.inp_sa, row_elems)?;
                ik::rms_norm(
                    ctx,
                    cp,
                    &sc.cur,
                    Some(norm),
                    qkv_out_0,
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                swa_norm_fused = true;
            } else {
                ik::copy_f32(ctx, cp, &sc.cur, &sc.inp_sa, row_elems)?;
                let n_copies = if layer.is_swa && !has_msg { 1 } else { 3 };
                for j in 0..n_copies {
                    ik::copy_f32(ctx, cp, &sc.cur, &sc.attn_in[j], row_elems)?;
                }
            }
            cp.memory_barrier()?;

            let mut attn_norm_fused = swa_norm_fused;
            if has_msg {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("has_msg set without loop_core")?;
                let ctrl_ty = lc.ctrl[0].down.ty;
                let all_fused = matches!(ctrl_ty, GgmlType::F32 | GgmlType::Bf16)
                    && (0..3).all(|j| {
                        lc.ctrl[j].down.ty == ctrl_ty
                            && lc.ctrl[j].gain.ty == ctrl_ty
                            && lc.ctrl[j].forget.ty == ctrl_ty
                    });
                let rank = self.cfg.loop_gate_rank;
                if rows <= 8
                    && all_fused
                    && ctx.matrix_units()
                    && ik::ctrl_full3_norm_supported(ctx, h, rank).is_some()
                {
                    let c0 = if mix_direct_msg {
                        sc.mix_out.view(0, &[rows, h])?
                    } else {
                        sc.attn_in[0].view(0, &[rows, h])?
                    };
                    let c1 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[1].view(0, &[rows, h])?
                    };
                    let c2 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { 2 * row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[2].view(0, &[rows, h])?
                    };
                    let norms: [&Tensor; 3] = if layer.is_swa {
                        let norm = layer
                            .attn_norm
                            .as_ref()
                            .context("SWA layer missing attn_norm")?;
                        [norm, norm, norm]
                    } else {
                        [
                            layer
                                .attn_q_inp_norm
                                .as_ref()
                                .context("global layer missing attn_q_inp_norm")?,
                            layer
                                .attn_k_inp_norm
                                .as_ref()
                                .context("global layer missing attn_k_inp_norm")?,
                            layer
                                .attn_v_inp_norm
                                .as_ref()
                                .context("global layer missing attn_v_inp_norm")?,
                        ]
                    };
                    ik::ctrl_full3_norm(
                        ctx,
                        cp,
                        [&c0, &c1, &c2],
                        &sc.msg_out,
                        [&lc.ctrl[0].down, &lc.ctrl[1].down, &lc.ctrl[2].down],
                        [&lc.ctrl[0].gain, &lc.ctrl[1].gain, &lc.ctrl[2].gain],
                        [&lc.ctrl[0].forget, &lc.ctrl[1].forget, &lc.ctrl[2].forget],
                        Some(norms),
                        [qkv_out_0, qkv_out_1, qkv_out_2],
                        rows,
                        h,
                        rank,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    cp.memory_barrier()?;
                    attn_norm_fused = true;
                } else if rows <= 8
                    && all_fused
                    && rank <= 128
                    && rank.is_multiple_of(4)
                    && h.is_multiple_of(4)
                {
                    let c0 = if mix_direct_msg {
                        sc.mix_out.view(0, &[rows, h])?
                    } else {
                        sc.attn_in[0].view(0, &[rows, h])?
                    };
                    let c1 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[1].view(0, &[rows, h])?
                    };
                    let c2 = if mix_direct_msg {
                        sc.mix_out.view(
                            if layer.is_swa { 0 } else { 2 * row_elems },
                            &[rows, h],
                        )?
                    } else {
                        sc.attn_in[2].view(0, &[rows, h])?
                    };
                    ik::ctrl_down3_f32(
                        ctx,
                        cp,
                        [&c0, &c1, &c2],
                        &sc.msg_out,
                        [&lc.ctrl[0].down, &lc.ctrl[1].down, &lc.ctrl[2].down],
                        &sc.ctrl_mid,
                        rows,
                        h,
                        rank,
                        1e-6,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                    ik::ctrl_blend3_f32(
                        ctx,
                        cp,
                        [&c0, &c1, &c2],
                        &sc.msg_out,
                        &sc.ctrl_mid,
                        [&lc.ctrl[0].gain, &lc.ctrl[1].gain, &lc.ctrl[2].gain],
                        [&lc.ctrl[0].forget, &lc.ctrl[1].forget, &lc.ctrl[2].forget],
                        [&sc.attn_in[0], &sc.attn_in[1], &sc.attn_in[2]],
                        rows,
                        h,
                        rank,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                } else {
                    for j in 0..3 {
                        let cw = lc.unfused(ctx, cp, j, sc.ctrl_widen.as_ref())?;
                        let cur_j = if mix_direct_msg {
                            let src_j = if layer.is_swa { 0 } else { j };
                            sc.mix_out.view(src_j * row_elems, &[rows, h])?
                        } else {
                            sc.attn_in[j].view(0, &[rows, h])?
                        };
                        let msg_j = sc.msg_out.view(j * row_elems, &[rows, h])?;
                        let mut fused_down = false;
                        #[cfg(target_os = "linux")]
                        if ik::ctrl_down_prefill_bf16_m8_supported(
                            ctx,
                            &cw.down,
                            &cur_j,
                            &msg_j,
                            &sc.ctrl_mid,
                            rows,
                            h,
                            rank,
                        ) {
                            ik::ctrl_down_prefill_bf16_m8(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &cw.down,
                                &sc.ctrl_mid,
                                rows,
                                h,
                                rank,
                                1e-6,
                            )?;
                            cp.memory_barrier()?;
                            fused_down = true;
                        }
                        if !fused_down {
                            ik::ctrl_concat_norm(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &sc.ctrl_cat,
                                rows,
                                h,
                                1e-6,
                            )?;
                            cp.memory_barrier()?;
                            linear_bx(
                                ctx,
                                cp,
                                &cw.down,
                                &sc.ctrl_cat,
                                sc.xb.as_ref(),
                                &sc.ctrl_mid,
                                rows,
                            )?;
                            cp.memory_barrier()?;
                        }
                        let mut fused_blend = false;
                        #[cfg(target_os = "linux")]
                        if ik::ctrl_blend_prefill_bf16_m8_supported(
                            ctx,
                            &cw.gain,
                            &cw.forget,
                            &cur_j,
                            &msg_j,
                            &sc.ctrl_mid,
                            &sc.attn_in[j],
                            rows,
                            h,
                            rank,
                        ) {
                            ik::ctrl_blend_prefill_bf16_m8(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &sc.ctrl_mid,
                                &cw.gain,
                                &cw.forget,
                                &sc.attn_in[j],
                                rows,
                                h,
                                rank,
                            )?;
                            cp.memory_barrier()?;
                            fused_blend = true;
                        }
                        if !fused_blend {
                            linear_multi_bx(
                                ctx,
                                cp,
                                &sc.ctrl_mid,
                                sc.xb.as_ref(),
                                &[
                                    (&cw.gain, &sc.ctrl_gain),
                                    (&cw.forget, &sc.ctrl_forget),
                                ],
                                rows,
                            )?;
                            cp.memory_barrier()?;
                            ik::ctrl_blend(
                                ctx,
                                cp,
                                &cur_j,
                                &msg_j,
                                &sc.ctrl_gain,
                                &sc.ctrl_forget,
                                &sc.attn_in[j],
                                row_elems,
                            )?;
                            cp.memory_barrier()?;
                        }
                    }
                }
            }

            // Attention input norms (skip if already fused into SWA/global mix or ctrl_full3_norm!).
            if attn_norm_fused {
                // Already normalized and barrier-synchronized above.
            } else if layer.is_swa && has_msg {
                let norm =
                    layer.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                ik::rms_norm3(
                    ctx,
                    cp,
                    [&sc.attn_in[0], &sc.attn_in[1], &sc.attn_in[2]],
                    [norm, norm, norm],
                    [qkv_out_0, qkv_out_1, qkv_out_2],
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            } else if layer.is_swa {
                let norm =
                    layer.attn_norm.as_ref().context("SWA layer missing attn_norm")?;
                ik::rms_norm(
                    ctx,
                    cp,
                    &sc.attn_in[0],
                    Some(norm),
                    qkv_out_0,
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            } else if mix_direct_global {
                let m0 = sc.mix_out.view(0, &[rows, h])?;
                let m1 = sc.mix_out.view(row_elems, &[rows, h])?;
                let m2 = sc.mix_out.view(2 * row_elems, &[rows, h])?;
                let qn = layer
                    .attn_q_inp_norm
                    .as_ref()
                    .context("global layer missing attn_q_inp_norm")?;
                let kn = layer
                    .attn_k_inp_norm
                    .as_ref()
                    .context("global layer missing attn_k_inp_norm")?;
                let vn = layer
                    .attn_v_inp_norm
                    .as_ref()
                    .context("global layer missing attn_v_inp_norm")?;
                ik::rms_norm3(
                    ctx,
                    cp,
                    [&m0, &m1, &m2],
                    [qn, kn, vn],
                    [qkv_out_0, qkv_out_1, qkv_out_2],
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            } else {
                let qn = layer
                    .attn_q_inp_norm
                    .as_ref()
                    .context("global layer missing attn_q_inp_norm")?;
                let kn = layer
                    .attn_k_inp_norm
                    .as_ref()
                    .context("global layer missing attn_k_inp_norm")?;
                let vn = layer
                    .attn_v_inp_norm
                    .as_ref()
                    .context("global layer missing attn_v_inp_norm")?;
                ik::rms_norm3(
                    ctx,
                    cp,
                    [&sc.attn_in[0], &sc.attn_in[1], &sc.attn_in[2]],
                    [qn, kn, vn],
                    [qkv_out_0, qkv_out_1, qkv_out_2],
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            }

            let inp_q = qkv_out_0;
            let inp_k = if layer.is_swa && !has_msg { qkv_out_0 } else { qkv_out_1 };
            let inp_v = if layer.is_swa && !has_msg { qkv_out_0 } else { qkv_out_2 };

            // Q, K, V, R, sinks, gate, and optional dynamic conv projections (batched by type).
            let xb = sc.xb.as_ref();
            #[cfg(target_os = "linux")]
            let ane_q_gate_done = if !use_qkv_bf16
                && fp.is_owned()
                && let Some(ane) = &self.ane
                && rows >= ane.min_rows
                && ane.has_q_gate(ip)
            {
                fp.run_ane(|pass, ring| {
                    ane.run_q_gate(
                        ctx,
                        pass,
                        ring,
                        |c| {
                            let p = c.begin_concurrent()?;
                            if gated {
                                p.gate_host_waits();
                            }
                            Ok(p)
                        },
                        ip,
                        inp_q,
                        &sc.q,
                        &sc.attn_gate,
                        rows,
                        |p, sub_idx, n_subs| {
                            if n_subs == 1 {
                                if layer.is_swa && !has_msg {
                                    linear_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.wk, &sc.k_raw),
                                            (&layer.wv, &sc.v_raw),
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )
                                } else {
                                    linear_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )?;
                                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                                        p.memory_barrier()?;
                                    }
                                    if let (Some(kp), Some(vp)) = (
                                        &layer.attn_k_conv_proj,
                                        &layer.attn_v_conv_proj,
                                    ) {
                                        linear_multi_bx(
                                            ctx,
                                            p,
                                            inp_k,
                                            xb,
                                            &[(&layer.wk, &sc.k_raw), (kp, &sc.k_dyn)],
                                            rows,
                                        )?;
                                        if rows > 16
                                            && ctx.matrix_units()
                                            && xb.is_some()
                                        {
                                            p.memory_barrier()?;
                                        }
                                        linear_multi_bx(
                                            ctx,
                                            p,
                                            inp_v,
                                            xb,
                                            &[(&layer.wv, &sc.v_raw), (vp, &sc.v_dyn)],
                                            rows,
                                        )
                                    } else {
                                        linear_bx(
                                            ctx, p, &layer.wk, inp_k, xb, &sc.k_raw,
                                            rows,
                                        )?;
                                        if rows > 16
                                            && ctx.matrix_units()
                                            && xb.is_some()
                                        {
                                            p.memory_barrier()?;
                                        }
                                        linear_bx(
                                            ctx, p, &layer.wv, inp_v, xb, &sc.v_raw,
                                            rows,
                                        )
                                    }
                                }
                            } else if sub_idx == 0 {
                                if layer.is_swa && !has_msg {
                                    linear_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.wk, &sc.k_raw),
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )
                                } else {
                                    linear_multi_bx(
                                        ctx,
                                        p,
                                        inp_q,
                                        xb,
                                        &[
                                            (&layer.attn_rel, &sc.r_proj),
                                            (&layer.attn_sink_proj, &sc.sinks),
                                        ],
                                        rows,
                                    )?;
                                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                                        p.memory_barrier()?;
                                    }
                                    if let Some(kp) = &layer.attn_k_conv_proj {
                                        linear_multi_bx(
                                            ctx,
                                            p,
                                            inp_k,
                                            xb,
                                            &[(&layer.wk, &sc.k_raw), (kp, &sc.k_dyn)],
                                            rows,
                                        )
                                    } else {
                                        linear_bx(
                                            ctx, p, &layer.wk, inp_k, xb, &sc.k_raw,
                                            rows,
                                        )
                                    }
                                }
                            } else if sub_idx == 1 {
                                if let Some(vp) = &layer.attn_v_conv_proj {
                                    linear_multi_bx(
                                        ctx,
                                        p,
                                        inp_v,
                                        xb,
                                        &[(&layer.wv, &sc.v_raw), (vp, &sc.v_dyn)],
                                        rows,
                                    )
                                } else {
                                    linear_bx(
                                        ctx, p, &layer.wv, inp_v, xb, &sc.v_raw, rows,
                                    )
                                }
                            } else {
                                Ok(())
                            }
                        },
                    )
                })?;
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ane_q_gate_done = false;

            let cp = fp.as_pass();
            if ane_q_gate_done {
                // ANE q_gate + concurrent GPU wk/wv/rel/sinks/dyn already ended with a memory barrier.
            } else if can_cmat_x3 || can_bf16_x3 {
                let mut proj_sets: [(&QWeight, &Tensor, u8); 8] = [
                    (&layer.wq, &sc.q, 0),
                    (&layer.wk, &sc.k_raw, 1),
                    (&layer.wv, &sc.v_raw, 2),
                    (&layer.attn_rel, &sc.r_proj, 0),
                    (&layer.attn_sink_proj, &sc.sinks, 0),
                    (&layer.attn_gate, &sc.attn_gate, 0),
                    (&layer.wq, &sc.q, 0),
                    (&layer.wq, &sc.q, 0),
                ];
                let count = if let (Some(kp), Some(vp)) =
                    (&layer.attn_k_conv_proj, &layer.attn_v_conv_proj)
                {
                    proj_sets[6] = (kp, &sc.k_dyn, 1);
                    proj_sets[7] = (vp, &sc.v_dyn, 2);
                    8
                } else {
                    6
                };
                if can_cmat_x3 {
                    k::gemv_cmat_bf16_sets_x3(
                        ctx,
                        cp,
                        [inp_q, inp_k, inp_v],
                        &proj_sets[..count],
                        rows,
                    )?;
                } else {
                    k::gemv_bf16_sets_x3(
                        ctx,
                        cp,
                        [inp_q, inp_k, inp_v],
                        &proj_sets[..count],
                        rows,
                    )?;
                }
            } else if layer.is_swa && !has_msg {
                linear_multi_bx(
                    ctx,
                    cp,
                    inp_q,
                    xb,
                    &[
                        (&layer.wq, &sc.q),
                        (&layer.wk, &sc.k_raw),
                        (&layer.wv, &sc.v_raw),
                        (&layer.attn_rel, &sc.r_proj),
                        (&layer.attn_sink_proj, &sc.sinks),
                        (&layer.attn_gate, &sc.attn_gate),
                    ],
                    rows,
                )?;
            } else {
                linear_multi_bx(
                    ctx,
                    cp,
                    inp_q,
                    xb,
                    &[
                        (&layer.wq, &sc.q),
                        (&layer.attn_rel, &sc.r_proj),
                        (&layer.attn_sink_proj, &sc.sinks),
                        (&layer.attn_gate, &sc.attn_gate),
                    ],
                    rows,
                )?;
                // When `xb` is shared across inp_q/inp_k/inp_v, wait before rewriting `xb`.
                if rows > 16 && ctx.matrix_units() && xb.is_some() {
                    cp.memory_barrier()?;
                }
                if let (Some(kp), Some(vp)) =
                    (&layer.attn_k_conv_proj, &layer.attn_v_conv_proj)
                {
                    linear_multi_bx(
                        ctx,
                        cp,
                        inp_k,
                        xb,
                        &[(&layer.wk, &sc.k_raw), (kp, &sc.k_dyn)],
                        rows,
                    )?;
                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                        cp.memory_barrier()?;
                    }
                    linear_multi_bx(
                        ctx,
                        cp,
                        inp_v,
                        xb,
                        &[(&layer.wv, &sc.v_raw), (vp, &sc.v_dyn)],
                        rows,
                    )?;
                } else {
                    linear_bx(ctx, cp, &layer.wk, inp_k, xb, &sc.k_raw, rows)?;
                    if rows > 16 && ctx.matrix_units() && xb.is_some() {
                        cp.memory_barrier()?;
                    }
                    linear_bx(ctx, cp, &layer.wv, inp_v, xb, &sc.v_raw, rows)?;
                }
            }
            if !ane_q_gate_done {
                cp.memory_barrier()?;
            }

            // Fused K/V short_conv + L2 clip(K) / RMSNorm(V) + f16 KV store,
            // plus R L2 clip + relative-position bias + attention in ATTN_ROWS sub-chunks
            // so SWA KV rings stay at `window + ATTN_ROWS` and `rel_table` stays compact!
            let tr = if verify_mode {
                sc.verify.as_ref().map(|v| &v.trace[slot])
            } else {
                None
            };
            let (lf, la) = if layer.is_swa {
                (0, 0.0)
            } else {
                (self.cfg.log_scale_floor, self.cfg.log_scale_alpha)
            };
            let parallel_sconv = rows > 8 && tr.is_none();
            let hist_len = self.cfg.sconv_l_cache - 1;
            let q_w = nh * self.cfg.head_dim;
            let kv_w = nkv * self.cfg.head_dim;
            let dyn_w = nkv * self.cfg.sconv_l_cache;
            let rel_w = nh * self.cfg.rel_len;

            let use_wo_bf16 = ctx.matrix_units()
                && rows <= ATTN_SPLIT_MAX_ROWS
                && self.cfg.head_dim == 128
                && layer.wo.ty == GgmlType::Bf16
                && layer.wo.cols.is_multiple_of(64)
                && sc.xb.is_some();
            let attn_out = if use_wo_bf16 {
                sc.xb.as_ref().expect("BF16 attention scratch")
            } else {
                &sc.attn_out
            };
            // Even a short ring holds both 128-key and 64-key tiles.
            // Each run passes its own ring size to the kernels.
            let slots = layout.state_at(0).slots[slot].slots;
            let mu = ctx.matrix_units()
                && self.cfg.head_dim == 128
                && (!layer.is_swa || slots >= 128);
            let m8 = ik::attention_m8_split_supported(ctx)
                && self.cfg.head_dim == 128
                && (!layer.is_swa || slots >= 64);
            let m8_prefill = !ctx.matrix_units()
                && ctx.matrix8_f16()
                && ctx.max_workgroup_invocations() >= 128
                && self.cfg.head_dim == 128
                && (!layer.is_swa || slots >= 64);
            let can_fuse =
                self.cfg.rel_len == 16 && layer.attn_rel_bias.ty == GgmlType::F32;
            let fused = |sub| {
                can_fuse
                    && if sub <= ATTN_SPLIT_MAX_ROWS { mu || m8 } else { m8_prefill }
            };
            let extent = |pos: usize, sub: usize| {
                if layer.is_swa
                    || (fused(sub) && sub <= ATTN_SPLIT_MAX_ROWS && pos_param.is_some())
                {
                    ext
                } else {
                    ext.min((pos + sub).max(1))
                }
            };

            // A prompt must finish each turn before reusing its ring slots.
            // Independent decode rows can prepare all histories and relative
            // bias tables together. Wider relative projections need a
            // separate clip pass before constructing their tables.
            let grouped = sessions && rows > 1 && self.cfg.rel_len <= 16;
            debug_assert!(!grouped || rows <= ATTN_SPLIT_MAX_ROWS);
            let table_for =
                |run: &Run<'_, Inkling2State>| -> Result<std::borrow::Cow<'_, Tensor>> {
                    let rel = sc.rel_table.as_ref().context(
                        "rel_table scratch not allocated for unfused attention",
                    )?;
                    if grouped && !fused(1) {
                        run.packed(rel, nh * ext)
                    } else {
                        Ok(std::borrow::Cow::Borrowed(rel))
                    }
                };
            let prepare = |run: &Run<'_, Inkling2State>, within: usize| -> Result<()> {
                let slot_cache = &run.state.slots[slot];
                let sub_off = run.offset;
                let sub = run.len;
                let sub_pos0 = pos_gpu.map_or(run.state.pos, |(_, p)| p) + within;
                let sub_parallel = sub > 8 && tr.is_none();

                let k_sub = sc.k_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                let v_sub = sc.v_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                let k_dyn_sub = if layer.is_swa {
                    None
                } else {
                    Some(sc.k_dyn.view(sub_off * dyn_w, &[sub, dyn_w])?)
                };
                let v_dyn_sub = if layer.is_swa {
                    None
                } else {
                    Some(sc.v_dyn.view(sub_off * dyn_w, &[sub, dyn_w])?)
                };
                if sub_parallel {
                    ik::kv_prep_prefill(
                        ctx,
                        cp,
                        &k_sub,
                        &v_sub,
                        &layer.attn_k_conv,
                        &layer.attn_v_conv,
                        k_dyn_sub.as_ref(),
                        v_dyn_sub.as_ref(),
                        &slot_cache.k_hist,
                        &slot_cache.v_hist,
                        &slot_cache.k,
                        &slot_cache.v,
                        sub,
                        nkv,
                        self.cfg.sconv_l_cache,
                        layer.is_swa,
                        sub_pos0,
                        slot_cache.slots,
                        self.cfg.qk_clip,
                        self.cfg.rms_eps,
                    )?;
                } else {
                    let kv_pos = if within == 0 {
                        pos_param.unwrap_or(crate::metal::Param::U32(sub_pos0 as u32))
                    } else {
                        crate::metal::Param::U32(sub_pos0 as u32)
                    };
                    ik::kv_prep_dyn(
                        ctx,
                        cp,
                        &k_sub,
                        &v_sub,
                        &layer.attn_k_conv,
                        &layer.attn_v_conv,
                        k_dyn_sub.as_ref(),
                        v_dyn_sub.as_ref(),
                        &slot_cache.k_hist,
                        &slot_cache.v_hist,
                        &slot_cache.k,
                        &slot_cache.v,
                        tr.map(|t| &t[0]),
                        tr.map(|t| &t[1]),
                        sub,
                        nkv,
                        self.cfg.sconv_l_cache,
                        layer.is_swa,
                        kv_pos,
                        slot_cache.slots,
                        self.cfg.qk_clip,
                        self.cfg.rms_eps,
                    )?;
                }
                if fused(sub) {
                    return Ok(());
                }
                let table = table_for(run)?;
                let active_ext = extent(sub_pos0, sub);
                let r_sub = sc.r_proj.view(sub_off * rel_w, &[sub, rel_w])?;
                if self.cfg.rel_len <= 16 {
                    // Fused R L2 clip + tiled rel_bias in one dispatch, trimmed to reachable distances!
                    ik::rel_bias_clipped_ext(
                        ctx,
                        cp,
                        &r_sub,
                        &layer.attn_rel_bias,
                        &table,
                        Some(&layer.attn_rel_clip),
                        sub * nh,
                        nh,
                        active_ext,
                        self.cfg.rel_clip,
                        sub_pos0,
                        lf,
                        la,
                    )?;
                } else {
                    ik::l2_clip(
                        ctx,
                        cp,
                        &r_sub,
                        Some(&layer.attn_rel_clip),
                        &r_sub,
                        sub,
                        nh,
                        self.cfg.rel_len,
                        self.cfg.rel_clip,
                        sub_pos0,
                        lf,
                        la,
                    )?;
                    cp.memory_barrier()?;
                    ik::rel_bias_clipped_ext(
                        ctx,
                        cp,
                        &r_sub,
                        &layer.attn_rel_bias,
                        &table,
                        None,
                        sub * nh,
                        nh,
                        active_ext,
                        0.0,
                        0,
                        0,
                        0.0,
                    )?;
                }
                Ok(())
            };
            if grouped {
                for run in layout.runs() {
                    prepare(&run, 0)?;
                }
                cp.memory_barrier()?;
            }

            let mut counts = [0; ATTN_SPLIT_MAX_ROWS];
            let mut used = 0;
            for (run, within) in layout.chunks(ATTN_ROWS) {
                if !grouped {
                    prepare(&run, within)?;
                    cp.memory_barrier()?;
                }
                let slot_cache = &run.state.slots[slot];
                let sub_off = run.offset;
                let sub = run.len;
                let sub_pos0 = pos_gpu.map_or(run.state.pos, |(_, p)| p) + within;
                let sub_parallel = sub > 8 && tr.is_none();

                let q_sub = sc.q.view(sub_off * q_w, &[sub, q_w])?;
                let r_sub = sc.r_proj.view(sub_off * rel_w, &[sub, rel_w])?;
                let sinks_sub = sc.sinks.view(sub_off * nh, &[sub, nh])?;
                let ao_sub = attn_out.view(sub_off * q_w, &[sub, q_w])?;
                let gate_sub = sc.attn_gate.view(sub_off * q_w, &[sub, q_w])?;
                let table = (!fused(sub)).then(|| table_for(&run)).transpose()?;
                let active_ext = extent(sub_pos0, sub);
                if sub_parallel {
                    let k_sub = sc.k_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                    let v_sub = sc.v_raw.view(sub_off * kv_w, &[sub, kv_w])?;
                    // Update K/V short-conv histories concurrently with attention (k_sub/v_sub stay live).
                    ik::short_conv_hist_update(
                        ctx,
                        cp,
                        &k_sub,
                        &slot_cache.k_hist,
                        sub,
                        kv_w,
                        hist_len,
                    )?;
                    ik::short_conv_hist_update(
                        ctx,
                        cp,
                        &v_sub,
                        &slot_cache.v_hist,
                        sub,
                        kv_w,
                        hist_len,
                    )?;
                }

                if sub <= ATTN_SPLIT_MAX_ROWS && self.cfg.head_dim == 128 {
                    // One row per request keeps the serial kernel and key
                    // tiling. Defer only the reduction, packing live chunks
                    // at the front of the existing verification scratch.
                    let slice;
                    let (partial, deferred) = if grouped {
                        slice = sc.attn_partial.view(
                            used,
                            &[nh * ik::ATTN_SPLIT_MAX_CHUNKS * ik::PARTIAL_WIDTH],
                        )?;
                        (&slice, Some(&mut counts[sub_off]))
                    } else {
                        (&sc.attn_partial, None)
                    };
                    if mu || m8 {
                        let dispatch = if mu {
                            ik::attention_mu_split_inner
                        } else {
                            ik::attention_m8_split_inner
                        };
                        let rel = fused(sub).then_some((
                            &r_sub,
                            &layer.attn_rel_bias,
                            Some(&layer.attn_rel_clip),
                            self.cfg.rel_clip,
                        ));
                        let mut pos = crate::metal::Param::U32(sub_pos0 as u32);
                        if within == 0 && rel.is_some() {
                            pos = pos_param.unwrap_or(pos);
                        }
                        let rel_input = if rel.is_some() {
                            &r_sub
                        } else {
                            table.as_deref().context(
                                "rel_table scratch missing for unfused split attention",
                            )?
                        };
                        dispatch(
                            deferred,
                            ctx,
                            cp,
                            &q_sub,
                            &slot_cache.k,
                            &slot_cache.v,
                            rel_input,
                            &sinks_sub,
                            partial,
                            &ao_sub,
                            Some(&gate_sub),
                            Some(&layer.attn_q_clip),
                            rel,
                            sub,
                            nh,
                            nkv,
                            pos,
                            sub_pos0,
                            slot_cache.slots,
                            layer.is_swa,
                            self.cfg.window,
                            active_ext,
                            self.cfg.qk_clip,
                            lf,
                            la,
                        )?;
                    } else {
                        let table = table.as_deref().context(
                            "rel_table scratch missing for scalar split attention",
                        )?;
                        ik::attention_split_inner::<true>(
                            deferred,
                            ctx,
                            cp,
                            &q_sub,
                            &slot_cache.k,
                            &slot_cache.v,
                            table,
                            &sinks_sub,
                            partial,
                            &ao_sub,
                            Some(&gate_sub),
                            Some(&layer.attn_q_clip),
                            None,
                            sub,
                            nh,
                            nkv,
                            sub_pos0,
                            slot_cache.slots,
                            layer.is_swa,
                            self.cfg.window,
                            active_ext,
                            self.cfg.qk_clip,
                            lf,
                            la,
                        )?;
                    }
                } else if mu {
                    let table = table.as_deref().context(
                        "rel_table scratch missing for matrix-unit prefill attention",
                    )?;
                    ik::attention_mu(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        table,
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        lf,
                        la,
                    )?;
                } else if m8_prefill && can_fuse {
                    ik::attention_m8_rel(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        &r_sub,
                        &layer.attn_rel_bias,
                        Some(&layer.attn_rel_clip),
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        self.cfg.rel_clip,
                        lf,
                        la,
                    )?;
                } else if m8_prefill {
                    let table = table.as_deref().context(
                        "rel_table scratch missing for unfused m8 prefill attention",
                    )?;
                    ik::attention_m8(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        table,
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        lf,
                        la,
                    )?;
                } else {
                    let table = table.as_deref().context(
                        "rel_table scratch missing for fused scalar attention",
                    )?;
                    ik::attention_fused(
                        ctx,
                        cp,
                        &q_sub,
                        &slot_cache.k,
                        &slot_cache.v,
                        table,
                        &sinks_sub,
                        &ao_sub,
                        Some(&gate_sub),
                        Some(&layer.attn_q_clip),
                        sub,
                        nh,
                        nkv,
                        sub_pos0,
                        slot_cache.slots,
                        layer.is_swa,
                        self.cfg.window,
                        active_ext,
                        self.cfg.qk_clip,
                        lf,
                        la,
                    )?;
                }
                if grouped {
                    used += counts[sub_off] * nh * ik::PARTIAL_WIDTH;
                } else {
                    cp.memory_barrier()?;
                }
            }
            if grouped {
                ik::combine_sessions(
                    ctx,
                    cp,
                    &sc.attn_partial,
                    attn_out,
                    &sc.attn_gate,
                    nh,
                    &counts[..rows],
                )?;
                cp.memory_barrier()?;
            }

            // Output projection, post-attention short conv (+ fused residual add on non-boundary layers).
            #[cfg(target_os = "linux")]
            let ane_wo_done = if !use_wo_bf16
                && fp.is_owned()
                && let Some(ane) = &self.ane
                && rows >= ane.min_rows
                && ane.has_wo(ip)
            {
                fp.run_ane(|pass, ring| {
                    ane.run_wo(
                        ctx,
                        pass,
                        ring,
                        |c| {
                            let p = c.begin_concurrent()?;
                            if gated {
                                p.gate_host_waits();
                            }
                            Ok(p)
                        },
                        ip,
                        &sc.attn_out,
                        &sc.wo_out,
                        rows,
                        |p, start, count| {
                            let x_slice =
                                sc.attn_out.view(start * q_w, &[count, q_w])?;
                            let y_slice = sc.wo_out.view(start * h, &[count, h])?;
                            linear_bx(ctx, p, &layer.wo, &x_slice, xb, &y_slice, count)
                        },
                    )
                })?;
                true
            } else {
                false
            };
            #[cfg(not(target_os = "linux"))]
            let ane_wo_done = false;

            let cp = fp.as_pass();
            // Only consecutive tokens can use a single history. The
            // parallel prefill paths below always have just one owner.
            let slot_cache = &layout.state_at(0).slots[slot];
            // A packed batch can reorder its rows between steps. Resolve both
            // fused convolutions from the current session order on every pass.
            let owners = if sessions { rows } else { 1 };
            let histories = |select: fn(&SlotCache) -> &Tensor| {
                let mut hs = [select(slot_cache); 4];
                for (r, hist) in hs[..owners].iter_mut().enumerate().skip(1) {
                    *hist = select(&layout.state_at(r).slots[slot]);
                }
                hs
            };
            let attn_res =
                if plan.block_save_idx.is_none() { Some(&sc.inp_sa) } else { None };
            #[cfg(target_os = "linux")]
            let wo_sconv_fused = !ane_wo_done
                && !use_wo_bf16
                && !parallel_sconv
                && ik::wo_sconv4_bf16_supported(
                    &layer.wo,
                    &sc.attn_out,
                    &layer.attn_post_conv,
                    &slot_cache.attn_hist,
                    &sc.cur,
                    tr.map(|t| &t[2]),
                    attn_res,
                    rows,
                    h,
                    self.cfg.sconv_l_cache,
                );
            #[cfg(not(target_os = "linux"))]
            let wo_sconv_fused = false;

            if wo_sconv_fused {
                #[cfg(target_os = "linux")]
                {
                    ik::wo_sconv4_bf16_rows(
                        ctx,
                        cp,
                        &sc.attn_out,
                        &layer.wo,
                        &layer.attn_post_conv,
                        &histories(|c| &c.attn_hist)[..owners],
                        &sc.cur,
                        tr.map(|t| &t[2]),
                        attn_res,
                        rows,
                        h,
                    )?;
                }
            } else {
                if ane_wo_done {
                    // ANE wo + concurrent GPU tail slice already ended with a memory barrier.
                } else if use_wo_bf16 {
                    let wo_x = sc.xb.as_ref().unwrap().view(0, &[rows, q_w])?;
                    k::gemv_cmat_bf16_sets_x3(
                        ctx,
                        cp,
                        [&wo_x, &wo_x, &wo_x],
                        &[(&layer.wo, &sc.wo_out, 0)],
                        rows,
                    )?;
                    cp.memory_barrier()?;
                } else {
                    linear_bx(ctx, cp, &layer.wo, &sc.attn_out, xb, &sc.wo_out, rows)?;
                    cp.memory_barrier()?;
                }
                if parallel_sconv {
                    ik::short_conv_prefill(
                        ctx,
                        cp,
                        &sc.wo_out,
                        &layer.attn_post_conv,
                        None,
                        &slot_cache.attn_hist,
                        &sc.cur,
                        attn_res,
                        rows,
                        h,
                        self.cfg.sconv_l_cache,
                        0,
                    )?;
                } else {
                    for run in layout.runs() {
                        let residual =
                            attn_res.map(|t| run.packed(t, h)).transpose()?;
                        ik::short_conv_fused(
                            ctx,
                            cp,
                            &*run.packed(&sc.wo_out, h)?,
                            &layer.attn_post_conv,
                            None,
                            &run.state.slots[slot].attn_hist,
                            &*run.packed(&sc.cur, h)?,
                            tr.map(|t| &t[2]),
                            residual.as_deref(),
                            run.len,
                            h,
                            self.cfg.sconv_l_cache,
                            0,
                        )?;
                    }
                }
            }
            if let Some(b_idx) = plan.block_save_idx {
                ik::copy_f32(ctx, cp, &sc.inp_sa, &sc.block_bufs[b_idx], row_elems)?;
            }
            cp.memory_barrier()?;
            if parallel_sconv {
                // Runs concurrently with ffn attn_res_mix (wo_out stays live until next visit's wo).
                ik::short_conv_hist_update(
                    ctx,
                    cp,
                    &sc.wo_out,
                    &slot_cache.attn_hist,
                    rows,
                    h,
                    hist_len,
                )?;
            }

            // Fused ffn_inp = cur copy + FFN attention-residual mix (+ loop controller + ffn_norm!).
            let (ffn_off, ffn_n_states) = plan.ffn_ptrs;
            let ffn_ptrs = sc.ptrs_table.view(ffn_off, &[32])?;
            let ffn_mix_ctrl_fused = if has_msg && rows <= 8 && ctx.matrix_units() {
                layer.loop_core.as_ref().is_some_and(|lc| {
                    let ty = lc.ctrl[3].down.ty;
                    matches!(ty, GgmlType::F32 | GgmlType::Bf16)
                        && lc.ctrl[3].gain.ty == ty
                        && lc.ctrl[3].forget.ty == ty
                        && ik::ctrl_full_norm_supported(
                            ctx,
                            h,
                            self.cfg.loop_gate_rank,
                            ffn_n_states,
                        )
                        .is_some()
                })
            } else {
                false
            };

            let mut ffn_norm_fused = !has_msg;
            if ffn_mix_ctrl_fused {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("has_msg set without loop_core")?;
                let msg_ffn = sc.msg_out.view(3 * row_elems, &[rows, h])?;
                ik::ctrl_full_norm(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    &msg_ffn,
                    &lc.ctrl[3].down,
                    &lc.ctrl[3].gain,
                    &lc.ctrl[3].forget,
                    Some(&layer.ffn_norm),
                    &sc.ffn_normed,
                    Some((
                        &ffn_ptrs,
                        &layer.ffn_res_query,
                        Some(&sc.ffn_inp),
                        ffn_n_states,
                    )),
                    rows,
                    h,
                    self.cfg.loop_gate_rank,
                    1e-6,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
                ffn_norm_fused = true;
            } else {
                ik::attn_res_mix_fused(
                    ctx,
                    cp,
                    &ffn_ptrs,
                    &layer.ffn_res_query,
                    &sc.ffn_normed,
                    Some(&sc.ffn_inp),
                    if ffn_norm_fused { Some(&layer.ffn_norm) } else { None },
                    rows,
                    h,
                    ffn_n_states,
                    1,
                    1e-6,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            }

            if has_msg && !ffn_mix_ctrl_fused {
                let lc = layer
                    .loop_core
                    .as_ref()
                    .context("has_msg set without loop_core")?;
                let msg_ffn = sc.msg_out.view(3 * row_elems, &[rows, h])?;
                let rank = self.cfg.loop_gate_rank;
                let ffn_ctrl_ty = lc.ctrl[3].down.ty;
                if rows <= 8
                    && ctx.matrix_units()
                    && matches!(ffn_ctrl_ty, GgmlType::F32 | GgmlType::Bf16)
                    && lc.ctrl[3].gain.ty == ffn_ctrl_ty
                    && lc.ctrl[3].forget.ty == ffn_ctrl_ty
                    && ik::ctrl_full_norm_supported(ctx, h, rank, 0).is_some()
                {
                    ik::ctrl_full_norm(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &lc.ctrl[3].down,
                        &lc.ctrl[3].gain,
                        &lc.ctrl[3].forget,
                        Some(&layer.ffn_norm),
                        &sc.ffn_normed,
                        None,
                        rows,
                        h,
                        rank,
                        1e-6,
                        self.cfg.rms_eps,
                    )?;
                    cp.memory_barrier()?;
                    ffn_norm_fused = true;
                } else if rows <= 8
                    && matches!(ffn_ctrl_ty, GgmlType::F32 | GgmlType::Bf16)
                    && lc.ctrl[3].gain.ty == ffn_ctrl_ty
                    && lc.ctrl[3].forget.ty == ffn_ctrl_ty
                    && rank <= 128
                    && rank.is_multiple_of(4)
                    && h.is_multiple_of(4)
                {
                    let mid_0 = sc.ctrl_mid.view(0, &[rows, rank])?;
                    ik::ctrl_down_f32(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &lc.ctrl[3].down,
                        &mid_0,
                        rows,
                        h,
                        rank,
                        1e-6,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                    ik::ctrl_blend_f32(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &mid_0,
                        &lc.ctrl[3].gain,
                        &lc.ctrl[3].forget,
                        &sc.ffn_normed,
                        rows,
                        h,
                        rank,
                        lc.order(),
                    )?;
                    cp.memory_barrier()?;
                } else {
                    let cw = lc.unfused(ctx, cp, 3, sc.ctrl_widen.as_ref())?;
                    let mut fused_down = false;
                    #[cfg(target_os = "linux")]
                    if ik::ctrl_down_prefill_bf16_m8_supported(
                        ctx,
                        &cw.down,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &sc.ctrl_mid,
                        rows,
                        h,
                        rank,
                    ) {
                        ik::ctrl_down_prefill_bf16_m8(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &cw.down,
                            &sc.ctrl_mid,
                            rows,
                            h,
                            rank,
                            1e-6,
                        )?;
                        cp.memory_barrier()?;
                        fused_down = true;
                    }
                    if !fused_down {
                        ik::ctrl_concat_norm(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &sc.ctrl_cat,
                            rows,
                            h,
                            1e-6,
                        )?;
                        cp.memory_barrier()?;
                        linear_bx(
                            ctx,
                            cp,
                            &cw.down,
                            &sc.ctrl_cat,
                            sc.xb.as_ref(),
                            &sc.ctrl_mid,
                            rows,
                        )?;
                        cp.memory_barrier()?;
                    }
                    let mut fused_blend = false;
                    #[cfg(target_os = "linux")]
                    if ik::ctrl_blend_prefill_bf16_m8_supported(
                        ctx,
                        &cw.gain,
                        &cw.forget,
                        &sc.ffn_normed,
                        &msg_ffn,
                        &sc.ctrl_mid,
                        &sc.ffn_normed,
                        rows,
                        h,
                        rank,
                    ) {
                        ik::ctrl_blend_prefill_bf16_m8(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &sc.ctrl_mid,
                            &cw.gain,
                            &cw.forget,
                            &sc.ffn_normed,
                            rows,
                            h,
                            rank,
                        )?;
                        cp.memory_barrier()?;
                        fused_blend = true;
                    }
                    if !fused_blend {
                        linear_multi_bx(
                            ctx,
                            cp,
                            &sc.ctrl_mid,
                            sc.xb.as_ref(),
                            &[(&cw.gain, &sc.ctrl_gain), (&cw.forget, &sc.ctrl_forget)],
                            rows,
                        )?;
                        cp.memory_barrier()?;
                        ik::ctrl_blend(
                            ctx,
                            cp,
                            &sc.ffn_normed,
                            &msg_ffn,
                            &sc.ctrl_gain,
                            &sc.ctrl_forget,
                            &sc.ffn_normed,
                            row_elems,
                        )?;
                        cp.memory_barrier()?;
                    }
                }
            }

            if !ffn_norm_fused {
                ik::rms_norm(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    Some(&layer.ffn_norm),
                    &sc.ffn_normed,
                    rows,
                    h,
                    self.cfg.rms_eps,
                )?;
                cp.memory_barrier()?;
            }

            let rows_k = rows * self.cfg.n_expert_used;
            let slotted_with_scales = layer.slot_of.is_some()
                && (layer.gate_up_scale.is_some() || layer.down_scale.is_some());
            let has_mlx_moe =
                layer.gate_up_exps.mlx.is_some() || layer.down_exps.mlx.is_some();
            let use_moe_mu = rows > ATTN_SPLIT_MAX_ROWS
                && !has_mlx_moe
                && !slotted_with_scales
                && ctx.matrix_units()
                && h.is_multiple_of(64)
                && self.cfg.ff_expert.is_multiple_of(64)
                && sc.xb.is_some()
                && sc.moe_mid_bf16.is_some()
                && sc.moe_group_tiles.is_some();
            let use_moe_sgemm = !use_moe_mu
                && !has_mlx_moe
                && rows > ATTN_SPLIT_MAX_ROWS
                && h.is_multiple_of(64)
                && self.cfg.ff_expert.is_multiple_of(64)
                && 2 * self.cfg.ff_expert <= h
                && self.cfg.n_expert_used.is_power_of_two()
                && sc.moe_group_tiles.is_some()
                && ik::sgemm_moe_name(layer.gate_up_exps.ty).is_some()
                && ik::sgemm_moe_name(layer.down_exps.ty).is_some();
            // At most four assignments per tile. These two formats keep
            // decode's reduction order for every tile width. Down still
            // weights each lane before the cross-expert reduction.
            let share_gate = sessions
                && !has_mlx_moe
                && cfg!(target_os = "linux")
                && matches!(
                    layer.gate_up_exps.ty,
                    crate::gguf::GgmlType::Nvfp4 | crate::gguf::GgmlType::Q8_0
                );
            let gate_grid =
                ik::GateGrid::new(layer.gate_up_exps.ty, self.cfg.ff_expert, sessions);
            let fused_router_bucket = (!sessions || share_gate)
                && !has_mlx_moe
                && (2..=8).contains(&rows)
                && !use_moe_mu
                && layer.slot_of.is_none()
                && self.cfg.n_expert <= 256
                && self.cfg.n_expert_used <= 16;

            // Keep the two-dispatch `linear_bx` + `router`/`router_bucket` path
            // on M5 Max: `inkling2_router_bf16` / `inkling2_router_bucket_bf16`
            // execute the entire `[n_expert, hidden]` BF16 GEMV inside a single
            // workgroup per layer, which regressed `verify(4)` from 0.832 ms to
            // 2.036 ms (+1.20 ms/step) and `decode(1)` from 0.720 ms to 0.774 ms
            // in `--kernel-profile` (2026-12-06).
            {
                linear_bx(
                    ctx,
                    cp,
                    &layer.router,
                    &sc.ffn_normed,
                    sc.xb.as_ref(),
                    &sc.router_logits,
                    rows,
                )?;
                cp.memory_barrier()?;
                if fused_router_bucket {
                    let gx_down = if matches!(
                        layer.down_exps.ty,
                        crate::gguf::GgmlType::Nvfp4 | crate::gguf::GgmlType::Q8_0
                    ) {
                        h.div_ceil(32)
                    } else {
                        h.div_ceil(64)
                    };
                    ik::router_bucket_ex(
                        ctx,
                        cp,
                        &sc.router_logits,
                        layer.exp_probs_b.as_ref(),
                        &sc.exp_ids,
                        &sc.exp_w,
                        &sc.sorted_rk,
                        &sc.moe_tiles,
                        &sc.moe_n_tiles,
                        rows,
                        self.cfg.n_expert,
                        self.cfg.n_expert_used,
                        self.cfg.route_scale,
                        Some((gate_grid.groups, gx_down)),
                    )?;
                    cp.memory_barrier_indirect()?;
                } else {
                    ik::router(
                        ctx,
                        cp,
                        &sc.router_logits,
                        layer.exp_probs_b.as_ref(),
                        &sc.exp_ids,
                        &sc.exp_w,
                        rows,
                        self.cfg.n_expert,
                        self.cfg.n_expert_used,
                        self.cfg.route_scale,
                    )?;
                    cp.memory_barrier()?;
                    if let Some(cache) = &self.expert_cache
                        && layer.slot_of.is_some()
                    {
                        let link = cache.link();
                        let seq = link.enqueue(ip, &sc.exp_ids, rows_k);
                        cp.on_abandon(link.canceller(seq));
                        cp.signal_event(&link.routed, seq)?;
                        cp.wait_event(&link.ready, seq)?;
                    }
                }
            }

            // Use the decode reduction order for each independent row.
            // Gate/up still reads all selected experts in a single dispatch.
            let fuse_decode_sconv4 =
                (rows == 1 || sessions) && self.cfg.sconv_l_cache == 4 && tr.is_none();
            let use_scalar_moe = sessions
                || rows == 1
                || (layer.slot_of.is_some() && !use_moe_mu && !use_moe_sgemm);
            // Worst-case tile count for up to eight assignments per expert tile.
            let max_tiles = rows_k.min((rows_k + 7 * self.cfg.n_expert) / 8);
            let grouped_gate = || {
                gate_grid.encode(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    &layer.gate_up_exps,
                    &sc.sorted_rk,
                    &sc.moe_tiles,
                    &sc.moe_n_tiles,
                    fused_router_bucket.then_some(16),
                    layer.gate_up_scale.as_ref(),
                    &sc.situ_out,
                    max_tiles,
                    self.cfg.n_expert_used,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )
            };
            if use_scalar_moe {
                let (exp_for_weights, gu_scale_arg, dn_scale_arg, per_rk_scale) =
                    if let Some(slot_of) = &layer.slot_of {
                        let (Some(moe_slots), Some(gu_rk), Some(dn_rk)) =
                            (&sc.moe_slots, &sc.moe_gu_scale_rk, &sc.moe_dn_scale_rk)
                        else {
                            anyhow::bail!(
                                "inkling2: expert cache attached without slotted MoE scratch buffers"
                            );
                        };
                        ik::moe_remap_slots_scales(
                            ctx,
                            cp,
                            &sc.exp_ids,
                            slot_of,
                            layer.gate_up_scale.as_ref(),
                            layer.down_scale.as_ref(),
                            moe_slots,
                            gu_rk,
                            dn_rk,
                            rows_k,
                        )?;
                        cp.memory_barrier()?;
                        (
                            moe_slots,
                            layer.gate_up_scale.as_ref().map(|_| gu_rk),
                            layer.down_scale.as_ref().map(|_| dn_rk),
                            true,
                        )
                    } else {
                        (
                            &sc.exp_ids,
                            layer.gate_up_scale.as_ref(),
                            layer.down_scale.as_ref(),
                            false,
                        )
                    };
                if fused_router_bucket {
                    grouped_gate()?;
                } else {
                    ik::moe_gate_up_situ_ex(
                        ctx,
                        cp,
                        &sc.ffn_normed,
                        &layer.gate_up_exps,
                        exp_for_weights,
                        gu_scale_arg,
                        per_rk_scale,
                        &sc.situ_out,
                        rows_k,
                        self.cfg.ff_expert,
                        self.cfg.n_expert_used,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                    )?;
                }
                cp.memory_barrier()?;
                if fuse_decode_sconv4 {
                    ik::moe_down_rows(
                        ctx,
                        cp,
                        &sc.situ_out,
                        &layer.down_exps,
                        exp_for_weights,
                        &sc.exp_w,
                        dn_scale_arg,
                        per_rk_scale,
                        &sc.cur,
                        Some((
                            &layer.ffn_post_conv,
                            &histories(|c| &c.ffn_hist)[..owners],
                            &sc.ffn_inp,
                        )),
                        rows,
                        self.cfg.n_expert_used,
                        h,
                    )?;
                    cp.memory_barrier()?;
                } else {
                    ik::moe_down_sum_sconv4_ex(
                        ctx,
                        cp,
                        &sc.situ_out,
                        &layer.down_exps,
                        exp_for_weights,
                        &sc.exp_w,
                        dn_scale_arg,
                        per_rk_scale,
                        &sc.moe_out,
                        None,
                        rows,
                        self.cfg.n_expert_used,
                        h,
                    )?;
                }
            } else if use_moe_mu
                && let (Some(xb), Some(mid_bf16), Some(gtiles)) = (
                    sc.xb.as_ref(),
                    sc.moe_mid_bf16.as_ref(),
                    sc.moe_group_tiles.as_ref(),
                )
            {
                // Cooperative-matrix grouped MoE for prompt prefill.
                let slot_arg = layer.slot_of.as_ref().map(|t| (t, layer.n_slots));
                ik::moe_grouped_mu_slotted(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    xb,
                    &layer.gate_up_exps,
                    layer.gate_up_scale.as_ref(),
                    &layer.down_exps,
                    layer.down_scale.as_ref(),
                    &sc.exp_ids,
                    &sc.exp_w,
                    &sc.sorted_rk,
                    gtiles,
                    &sc.moe_n_tiles,
                    mid_bf16,
                    &sc.down_out,
                    &sc.moe_out,
                    slot_arg,
                    rows,
                    h,
                    self.cfg.ff_expert,
                    self.cfg.n_expert,
                    self.cfg.n_expert_used,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                    None,
                )?;
            } else if use_moe_sgemm && let Some(gtiles) = sc.moe_group_tiles.as_ref() {
                // FP16-tiled SGEMM grouped MoE for prompt prefill on GPUs without 16x16 matrix units.
                let slot_arg = layer.slot_of.as_ref().map(|t| (t, layer.n_slots));
                ik::moe_grouped_sgemm_slotted(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    &layer.gate_up_exps,
                    layer.gate_up_scale.as_ref(),
                    &layer.down_exps,
                    layer.down_scale.as_ref(),
                    &sc.exp_ids,
                    &sc.exp_w,
                    &sc.sorted_rk,
                    gtiles,
                    &sc.moe_n_tiles,
                    &sc.situ_out,
                    &sc.down_out,
                    &sc.moe_out,
                    slot_arg,
                    rows,
                    h,
                    self.cfg.ff_expert,
                    self.cfg.n_expert,
                    self.cfg.n_expert_used,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )?;
            } else {
                if !fused_router_bucket {
                    ik::moe_bucket(
                        ctx,
                        cp,
                        &sc.exp_ids,
                        &sc.sorted_rk,
                        &sc.moe_tiles,
                        &sc.moe_n_tiles,
                        rows_k,
                        self.cfg.n_expert,
                    )?;
                    cp.memory_barrier()?;
                }
                grouped_gate()?;
                cp.memory_barrier()?;
                ik::moe_down_m4_ex(
                    ctx,
                    cp,
                    &sc.situ_out,
                    &layer.down_exps,
                    &sc.sorted_rk,
                    &sc.moe_tiles,
                    &sc.moe_n_tiles,
                    fused_router_bucket.then_some(32),
                    &sc.down_out,
                    max_tiles,
                    h,
                )?;
                cp.memory_barrier()?;
                let fused_sum_sconv = !parallel_sconv;
                if fused_sum_sconv {
                    ik::moe_sum_sconv(
                        ctx,
                        cp,
                        &sc.down_out,
                        &sc.exp_ids,
                        &sc.exp_w,
                        layer.down_scale.as_ref(),
                        &layer.ffn_post_conv,
                        &slot_cache.ffn_hist,
                        &sc.cur,
                        tr.map(|t| &t[3]),
                        Some(&sc.ffn_inp),
                        rows,
                        self.cfg.n_expert_used,
                        h,
                        self.cfg.sconv_l_cache,
                    )?;
                    cp.memory_barrier()?;
                } else {
                    ik::moe_sum(
                        ctx,
                        cp,
                        &sc.down_out,
                        &sc.exp_ids,
                        &sc.exp_w,
                        layer.down_scale.as_ref(),
                        &sc.moe_out,
                        rows,
                        self.cfg.n_expert_used,
                        h,
                    )?;
                    cp.memory_barrier()?;
                }
            }
            let skip_ffn_sconv = fuse_decode_sconv4
                || (!use_scalar_moe
                    && rows >= 2
                    && !use_moe_mu
                    && !use_moe_sgemm
                    && !parallel_sconv);
            if !skip_ffn_sconv {
                if use_scalar_moe || use_moe_mu || use_moe_sgemm {
                    cp.memory_barrier()?;
                }
                if parallel_sconv {
                    ik::short_conv_prefill(
                        ctx,
                        cp,
                        &sc.moe_out,
                        &layer.ffn_post_conv,
                        None,
                        &slot_cache.ffn_hist,
                        &sc.cur,
                        Some(&sc.ffn_inp),
                        rows,
                        h,
                        self.cfg.sconv_l_cache,
                        0,
                    )?;
                    cp.memory_barrier()?;
                    // Runs concurrently with the next visit's attn_res_mix (or output mix on the last visit).
                    ik::short_conv_hist_update(
                        ctx,
                        cp,
                        &sc.moe_out,
                        &slot_cache.ffn_hist,
                        rows,
                        h,
                        hist_len,
                    )?;
                } else {
                    for run in layout.runs() {
                        let residual = run.packed(&sc.ffn_inp, h)?;
                        ik::short_conv_fused(
                            ctx,
                            cp,
                            &*run.packed(&sc.moe_out, h)?,
                            &layer.ffn_post_conv,
                            None,
                            &run.state.slots[slot].ffn_hist,
                            &*run.packed(&sc.cur, h)?,
                            tr.map(|t| &t[3]),
                            Some(&residual),
                            run.len,
                            h,
                            self.cfg.sconv_l_cache,
                            0,
                        )?;
                    }
                    cp.memory_barrier()?;
                }
            }
            if gated && fp.is_owned() {
                fp.commit_and_begin(ctx, true, || {})?;
            }
        }

        // Output mix + fused final RMSNorm (needed for logits or DSpark/DFlash2 capture of final norm).
        let cp = fp.as_pass();
        let df_final_tap = match (&self.dflash2, dflash2_aux) {
            (Some(df), Some(_)) => {
                df.config.target_layer_ids.iter().position(|&l| l == self.cfg.n_visits)
            }
            _ => None,
        };
        let need_final_norm = compute_logits
            || (capture_dspark && target_layers.contains(&self.cfg.n_visits))
            || df_final_tap.is_some();
        if need_final_norm {
            let (off, n_states) = sc.output_ptrs;
            let ptrs = sc.ptrs_table.view(off, &[32])?;
            ik::attn_res_mix_fused(
                ctx,
                cp,
                &ptrs,
                &self.output_res_query,
                &sc.ffn_normed,
                None,
                Some(&self.output_norm),
                rows,
                h,
                n_states,
                1,
                1e-6,
                self.cfg.rms_eps,
            )?;
            let cap_final = (capture_dspark
                && target_layers.contains(&self.cfg.n_visits)
                && sc.dspark_cap.is_some())
                || df_final_tap.is_some();
            if cap_final || compute_logits {
                cp.memory_barrier()?;
            }
            if capture_dspark
                && let Some(cap_buf) = &sc.dspark_cap
                && let Some(ti) =
                    target_layers.iter().position(|&l| l == self.cfg.n_visits)
            {
                let dst = cap_buf.view(ti * sc.max_rows * h, &[rows, h])?;
                ik::copy_f32(ctx, cp, &sc.ffn_normed, &dst, row_elems)?;
            }
            if let (Some(tap), Some(df), Some((dst_aux, skip, count))) =
                (df_final_tap, &self.dflash2, dflash2_aux)
            {
                crate::kernels::dflash2::pack_aux_hc_mean_f32_bf16(
                    ctx,
                    cp,
                    &sc.ffn_normed,
                    dst_aux,
                    h,
                    1,
                    df.config.target_layer_ids.len(),
                    tap,
                    skip,
                    count,
                )?;
                cp.level_barrier(&[dst_aux])?;
            }
            if compute_logits {
                let (count, raw, logits) = if sessions {
                    (rows, &sc.logits_raw, &sc.batch_logits)
                } else if verify_mode && let Some(vs) = &sc.verify {
                    (rows, &vs.logits_raw, &vs.logits)
                } else {
                    (1, &sc.logits_raw, &sc.logits)
                };
                let input = sc.ffn_normed.view((rows - count) * h, &[count, h])?;
                if ctx.matrix_units()
                    && self.output.ty == GgmlType::Bf16
                    && self.output.cols.is_multiple_of(64)
                    && count <= 16
                    && let Some(xb) = &sc.xb
                {
                    let xb_rows = xb.view(0, &[count, h])?;
                    k::to_bf16(ctx, cp, &input, &xb_rows, count * h)?;
                    cp.memory_barrier()?;
                    k::gemv_cmat_bf16_sets(
                        ctx,
                        cp,
                        &[(&self.output, raw)],
                        &xb_rows,
                        count,
                    )?;
                } else {
                    linear(ctx, cp, &self.output, &input, raw, count)?;
                }
                cp.memory_barrier()?;
                ik::softcap(
                    ctx,
                    cp,
                    raw,
                    logits,
                    count,
                    self.cfg.vocab_padded,
                    self.cfg.vocab_unpadded,
                    self.cfg.final_logit_softcapping,
                )?;
            }
        }

        Ok(())
    }

    /// Runs `rows` tokens through prefill, splitting dense attention
    /// projections onto ANE (with concurrent Borealis overlap) when available.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows_prefill(
        &self,
        ctx: &MetalContext,
        state: &Inkling2State,
        sc: &Scratch,
        rows: usize,
        raw_embd: bool,
        compute_logits: bool,
        capture_dspark: bool,
    ) -> Result<()> {
        self.forward_rows_prefill_with_aux(
            ctx,
            state,
            sc,
            rows,
            raw_embd,
            compute_logits,
            capture_dspark,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_rows_prefill_with_aux(
        &self,
        ctx: &MetalContext,
        state: &Inkling2State,
        sc: &Scratch,
        rows: usize,
        raw_embd: bool,
        compute_logits: bool,
        capture_dspark: bool,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        if let Some(cache) = &self.expert_cache {
            cache
                .link()
                .set_position((rows <= ATTN_SPLIT_MAX_ROWS).then_some(state.pos));
        }
        let cp = ctx.begin_concurrent()?;
        if self.expert_cache.is_some() {
            cp.gate_host_waits();
        }
        #[cfg(target_os = "linux")]
        let mut ring = crate::ane_ffn::PendingRing::new(
            crate::ane_ffn::SEM_RING_SLOTS.saturating_sub(3).max(1),
        );
        #[cfg(target_os = "linux")]
        let mut fp = ForwardPass::Owned { pass: Some(cp), ring: &mut ring };
        #[cfg(not(target_os = "linux"))]
        let mut pending: std::collections::VecDeque<
            crate::metal::PendingPass<'_>,
        > = std::collections::VecDeque::new();
        #[cfg(not(target_os = "linux"))]
        let mut fp = ForwardPass::Owned { pass: Some(cp), pending: &mut pending };
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &Layout::Sequence { state, len: rows },
            sc,
            None,
            raw_embd,
            compute_logits,
            capture_dspark,
            false,
            None,
            dflash2_aux,
        )?;
        let pass = fp.into_owned();
        #[cfg(target_os = "linux")]
        ring.drain()?;
        #[cfg(not(target_os = "linux"))]
        for p in pending {
            p.wait()?;
        }
        pass.commit_wait()?;
        Ok(())
    }

    /// Runs the Inkling 2 Mini DFlash2 parallel block-diffusion drafter for
    /// `limit` proposals (`1..=df.config.max_drafts()`), writing token ids into
    /// `vs.dflash2_tokens[0..limit]`, top-1 selector probabilities into
    /// `vs.dflash2_probs[0..limit]`, and sparse candidate distributions into
    /// `vs.draft_dists[0..limit]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_dflash2_draft(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &crate::dflash2::DFlash2State,
        dsc: &crate::dflash2::DFlash2Scratch,
        sc: &Scratch,
        vs: &VerifyScratch,
        base_pos: usize,
        limit: usize,
        params: &crate::kernels::sample::SamplingParams,
        rng_step: usize,
    ) -> Result<()> {
        let df = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("encode_dflash2_draft without dflash2"))?;
        let h = self.cfg.hidden;
        let valid_vocab = self.cfg.vocab_unpadded;
        let attn_len = df.config.attn_block_len(limit);
        let emb_f32 = sc.dflash2_embed_f32.view(0, &[attn_len * h])?;
        if self.tok_embd_paged.is_none() {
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

    /// Runs `rows` tokens (from `sc.ids[0..rows]`, or pre-filled embeddings in `sc.cur`
    /// when `raw_embd` is true) at position `state.pos` in a single GPU submission
    /// (or pipelined GPU+ANE submissions during prefill).
    /// If `compute_logits` is true, writes the last row's softcapped logits to `sc.logits`.
    /// Optionally captures target layer hidden states for DSpark.
    pub fn forward_rows(
        &self,
        ctx: &MetalContext,
        state: &Inkling2State,
        sc: &Scratch,
        rows: usize,
        raw_embd: bool,
        compute_logits: bool,
        mut dspark_capture: Option<&mut Vec<Vec<Vec<f32>>>>,
    ) -> Result<()> {
        let capture = dspark_capture.is_some();
        self.forward_rows_prefill(
            ctx,
            state,
            sc,
            rows,
            raw_embd,
            compute_logits,
            capture,
        )?;

        if let (Some(cap), Some(cap_buf), Some(ds)) =
            (dspark_capture.as_deref_mut(), &sc.dspark_cap, &self.dspark)
        {
            let h = self.cfg.hidden;
            let n_targets = ds.cfg.target_layers.len();
            let all = cap_buf.to_f32()?;
            cap.clear();
            cap.resize_with(rows, || vec![Vec::new(); n_targets]);
            for ti in 0..n_targets {
                let base = ti * sc.max_rows * h;
                for r in 0..rows {
                    cap[r][ti] = all[base + r * h..base + (r + 1) * h].to_vec();
                }
            }
        }

        Ok(())
    }

    /// Profiles one decode step (averaged over `iters` iterations after 2 warmup runs)
    /// broken down by major GPU component so we can optimize the exact bottleneck.
    pub fn profile_decode(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2State,
        sc: &Scratch,
        iters: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let k_exp = self.cfg.n_expert_used;
        let ff = self.cfg.ff_expert;
        let mut t_moe_gu = 0.0f64;
        let mut t_moe_down = 0.0f64;
        let mut t_lm = 0.0f64;
        let mut t_dense = 0.0f64;
        let mut t_loop = 0.0f64;
        let mut t_full = 0.0f64;

        // Warmup full pass.
        sc.stage_tokens(&[1])?;
        for _ in 0..2 {
            self.forward_rows(ctx, state, sc, 1, false, true, None)?;
        }
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            self.forward_rows(ctx, state, sc, 1, false, true, None)?;
            t_full += t0.elapsed().as_secs_f64() * 1000.0;

            // Isolate 48 visits of MoE gate_up_situ.
            let t1 = std::time::Instant::now();
            let cp = ctx.begin()?;
            for &(_, ip, _) in &self.schedule {
                let layer = &self.layers[ip];
                ik::moe_gate_up_situ(
                    ctx,
                    &cp,
                    &sc.ffn_normed,
                    &layer.gate_up_exps,
                    &sc.exp_ids,
                    layer.gate_up_scale.as_ref(),
                    &sc.situ_out,
                    k_exp,
                    ff,
                    k_exp,
                    self.cfg.situ_beta,
                    self.cfg.situ_linear_beta,
                )?;
            }
            cp.commit_wait()?;
            t_moe_gu += t1.elapsed().as_secs_f64() * 1000.0;

            // Isolate 48 visits of MoE down_sum.
            let t2 = std::time::Instant::now();
            let cp = ctx.begin()?;
            for &(_, ip, _) in &self.schedule {
                let layer = &self.layers[ip];
                ik::moe_down_sum(
                    ctx,
                    &cp,
                    &sc.situ_out,
                    &layer.down_exps,
                    &sc.exp_ids,
                    &sc.exp_w,
                    layer.down_scale.as_ref(),
                    &sc.moe_out,
                    1,
                    k_exp,
                    h,
                )?;
            }
            cp.commit_wait()?;
            t_moe_down += t2.elapsed().as_secs_f64() * 1000.0;

            // Isolate 48 visits of dense attention + router projections.
            let td = std::time::Instant::now();
            let cp = ctx.begin()?;
            for &(_, ip, _) in &self.schedule {
                let layer = &self.layers[ip];
                linear_multi(
                    ctx,
                    &cp,
                    &sc.attn_in[0],
                    &[
                        (&layer.wq, &sc.q),
                        (&layer.wk, &sc.k_raw),
                        (&layer.wv, &sc.v_raw),
                        (&layer.attn_rel, &sc.r_proj),
                        (&layer.attn_sink_proj, &sc.sinks),
                        (&layer.attn_gate, &sc.attn_gate),
                    ],
                    1,
                )?;
                linear(ctx, &cp, &layer.wo, &sc.attn_out, &sc.wo_out, 1)?;
                linear(ctx, &cp, &layer.router, &sc.ffn_normed, &sc.router_logits, 1)?;
            }
            cp.commit_wait()?;
            t_dense += td.elapsed().as_secs_f64() * 1000.0;

            // Isolate 24 loop visits of loop controllers.
            let tl = std::time::Instant::now();
            let cp = ctx.begin()?;
            let rank = self.cfg.loop_gate_rank;
            for &(_, ip, pass_idx) in &self.schedule {
                let layer = &self.layers[ip];
                if pass_idx > 0
                    && let Some(lc) = &layer.loop_core
                {
                    for j in 0..4 {
                        let msg_j = sc.msg_out.view(j * h, &[1, h])?;
                        let mid_0 = sc.ctrl_mid.view(0, &[1, rank])?;
                        ik::ctrl_down_f32(
                            ctx,
                            &cp,
                            &sc.attn_in[0],
                            &msg_j,
                            &lc.ctrl[j].down,
                            &mid_0,
                            1,
                            h,
                            rank,
                            1e-6,
                            lc.order(),
                        )?;
                        cp.memory_barrier()?;
                        ik::ctrl_blend_f32(
                            ctx,
                            &cp,
                            &sc.attn_in[0],
                            &msg_j,
                            &mid_0,
                            &lc.ctrl[j].gain,
                            &lc.ctrl[j].forget,
                            &sc.attn_in[0],
                            1,
                            h,
                            rank,
                            lc.order(),
                        )?;
                    }
                }
            }
            cp.commit_wait()?;
            t_loop += tl.elapsed().as_secs_f64() * 1000.0;

            // Isolate LM head (output.weight + softcap).
            let t3 = std::time::Instant::now();
            let cp = ctx.begin()?;
            let last_row = sc.ffn_normed.view(0, &[1, h])?;
            linear(ctx, &cp, &self.output, &last_row, &sc.logits_raw, 1)?;
            cp.memory_barrier()?;
            ik::softcap(
                ctx,
                &cp,
                &sc.logits_raw,
                &sc.logits,
                1,
                self.cfg.vocab_padded,
                self.cfg.vocab_unpadded,
                self.cfg.final_logit_softcapping,
            )?;
            cp.commit_wait()?;
            t_lm += t3.elapsed().as_secs_f64() * 1000.0;
        }
        let n = iters as f64;
        let full = t_full / n;
        let gu = t_moe_gu / n;
        let dn = t_moe_down / n;
        let dense = t_dense / n;
        let lp = t_loop / n;
        let lm = t_lm / n;
        let misc = (full - gu - dn - dense - lp - lm).max(0.0);
        println!(
            "profile (1 tok, avg of {iters}): full={full:.2}ms ({:.1} tok/s) | moe_gu={gu:.2}ms ({:.0}%) | moe_down={dn:.2}ms ({:.0}%) | dense={dense:.2}ms ({:.0}%) | loop={lp:.2}ms ({:.0}%) | lm={lm:.2}ms ({:.0}%) | misc={misc:.2}ms ({:.0}%)",
            1000.0 / full,
            100.0 * gu / full,
            100.0 * dn / full,
            100.0 * dense / full,
            100.0 * lp / full,
            100.0 * lm / full,
            100.0 * misc / full,
        );

        // Also profile 4-row speculative verify + DSpark inject/propose when enabled.
        if sc.max_rows >= 4 && sc.verify.as_ref().is_none_or(|v| v.max_rows >= 4) {
            let v_iters = iters.min(6);
            let mut tv_full = 0.0;
            let mut tv_ds = 0.0;
            sc.stage_tokens(&[1, 2, 3, 4])?;
            // Warmup 1 pass
            {
                let cp = ctx.begin_concurrent()?;
                self.encode_forward_rows(
                    ctx,
                    &cp,
                    state,
                    sc,
                    4,
                    None,
                    false,
                    true,
                    self.dspark.is_some(),
                    sc.verify.is_some(),
                )?;
                cp.commit_wait()?;
            }
            for _ in 0..v_iters {
                let t0 = std::time::Instant::now();
                let cp = ctx.begin_concurrent()?;
                self.encode_forward_rows(
                    ctx,
                    &cp,
                    state,
                    sc,
                    4,
                    None,
                    false,
                    true,
                    self.dspark.is_some(),
                    sc.verify.is_some(),
                )?;
                cp.commit_wait()?;
                tv_full += t0.elapsed().as_secs_f64() * 1000.0;

                if let (Some(ds), Some(ds_state), Some(cap_buf)) =
                    (&self.dspark, &mut state.dspark, &sc.dspark_cap)
                {
                    let anchor_embd = sc.logits_raw.view(0, &[h])?;
                    ds.prepare_propose(1)?;
                    let td = std::time::Instant::now();
                    let cp = ctx.begin_concurrent()?;
                    ds.encode_inject(ctx, &cp, ds_state, cap_buf, sc.max_rows, 4, 0)?;
                    cp.memory_barrier()?;
                    ds.encode_propose(
                        ctx,
                        &cp,
                        ds_state,
                        &anchor_embd,
                        self.draft_output_head(),
                        self.cfg.vocab_unpadded,
                        4,
                        3,
                    )?;
                    cp.commit_wait()?;
                    tv_ds += td.elapsed().as_secs_f64() * 1000.0;
                }
            }
            let vn = v_iters as f64;
            let vf = tv_full / vn;
            let ds_ms = tv_ds / vn;
            let step_ms = vf + ds_ms;
            println!(
                "profile (verify 4 tok, avg of {v_iters}): verify={vf:.2}ms | dspark(inj+prop3)={ds_ms:.2}ms | step={step_ms:.2}ms (at 3.27 tok/step -> {:.1} tok/s)",
                3270.0 / step_ms,
            );
        }
        Ok(())
    }
}

pub(crate) fn recurrent_bytes_for_cfg(cfg: &Config) -> usize {
    recurrent_bytes_for_rows(cfg, cfg.window + ATTN_ROWS)
}

pub(super) fn snapshot_bytes_for_cfg(cfg: &Config, pos: usize) -> usize {
    recurrent_bytes_for_rows(cfg, pos.min(cfg.window))
}

fn recurrent_bytes_for_rows(cfg: &Config, swa_slots: usize) -> usize {
    let hist_len = cfg.sconv_l_cache - 1;
    (0..cfg.n_visits)
        .map(|slot| {
            let p = cfg.phys_of_slot(slot);
            let kw = cfg.kv_width(p);
            let h = cfg.hidden;
            let sconv = 4 * hist_len * (2 * kw + 2 * h);
            let ring = if cfg.swa[p] { 2 * 2 * swa_slots * kw } else { 0 };
            sconv + ring
        })
        .sum()
}

/// Config-only estimate of [`Inkling2Model::session_peak`] (target layers
/// without drafters) used before mapping weights to decide SSD streaming.
/// Snapshots only keep `window` SWA slots (never the `ATTN_ROWS` write-ahead).
pub(crate) fn session_peak_for_cfg(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
) -> u64 {
    let per_tok: u64 = (0..cfg.n_visits)
        .map(|slot| {
            let p = cfg.phys_of_slot(slot);
            if cfg.swa[p] { 0u64 } else { (2 * 2 * cfg.kv_width(p)) as u64 }
        })
        .sum();
    let resize: u64 = (0..cfg.n_visits)
        .filter_map(|slot| {
            let p = cfg.phys_of_slot(slot);
            (!cfg.swa[p]).then(|| (2 * 2 * cfg.kv_width(p)) as u64)
        })
        .max()
        .unwrap_or(0);
    let live_rec = recurrent_bytes_for_cfg(cfg) as u64;
    let snap_rec = snapshot_bytes_for_cfg(cfg, cfg.window) as u64;
    live_rec + snap_rec * checkpoints as u64 + capacity as u64 * (per_tok + resize)
}

/// Config-only estimate of [`Inkling2Model::new_scratch`] GPU bytes used
/// before mapping weights to decide whether routed experts need SSD streaming.
pub(crate) fn estimate_scratch_bytes(
    cfg: &Config,
    max_rows: usize,
    has_rel_table: bool,
    paged_embed: bool,
    matrix_units: bool,
    verify_drafts: usize,
    dflash2: Option<&crate::dflash2::DFlash2Config>,
) -> u64 {
    let r = max_rows.max(1) as u64;
    let h = cfg.hidden as u64;
    let max_qw =
        (0..cfg.n_phys).map(|p| cfg.q_width(p)).max().unwrap_or(cfg.hidden) as u64;
    let max_kw =
        (0..cfg.n_phys).map(|p| cfg.kv_width(p)).max().unwrap_or(cfg.hidden) as u64;
    let max_nh = cfg.n_head.iter().copied().max().unwrap_or(1) as u64;
    let max_nkv = cfg.n_head_kv.iter().copied().max().unwrap_or(1) as u64;
    let max_ext = cfg.window.max(cfg.rel_extent) as u64;
    let rank = cfg.loop_gate_rank.max(1) as u64;
    let k_exp = cfg.n_expert_used as u64;
    let ff = cfg.ff_expert as u64;
    let n_expert = cfg.n_expert as u64;

    let mut bytes = 0u64;
    // block_bufs (16) + 10 [r, H] + mix_out (4) + msg_out (4)
    // + attn_in (3) + ctrl_cat (2) = 39 [r, H] F32.
    bytes += 39 * r * h * 4;
    bytes += 3 * r * rank * 4;
    bytes += 3 * r * max_qw * 4;
    bytes += 2 * r * max_kw * 4;
    bytes += 2 * r * max_nkv * cfg.sconv_l_cache as u64 * 4;
    bytes += r * max_nh * cfg.rel_len as u64 * 4;
    if has_rel_table {
        bytes += (max_rows.clamp(1, ATTN_ROWS) as u64) * max_nh * max_ext * 4;
    }
    bytes += r * max_nh * 4;
    bytes += (ATTN_SPLIT_MAX_ROWS as u64)
        * max_nh
        * (ik::ATTN_SPLIT_MAX_CHUNKS as u64)
        * (ik::PARTIAL_WIDTH as u64)
        * 4;
    bytes += r * n_expert * 4;
    bytes += 7 * r * k_exp * 4;
    bytes += 3 * ((r * k_exp).div_ceil(32) + n_expert + 1) * 4;
    let scalar_moe_rows = if matrix_units
        && cfg.hidden.is_multiple_of(64)
        && cfg.ff_expert.is_multiple_of(64)
    {
        max_rows.clamp(1, ATTN_SPLIT_MAX_ROWS) as u64
    } else {
        r
    };
    bytes += scalar_moe_rows * k_exp * ff * 4;
    bytes += r * k_exp * h * 4;
    if matrix_units {
        bytes += (r * (2 * h).max(max_qw)
            + r * k_exp * ff
            + 3 * (max_rows.clamp(1, ATTN_SPLIT_MAX_ROWS) as u64) * h)
            * 2;
    }
    if paged_embed {
        bytes += r * h * 4;
    }
    if !matrix_units && cfg.loop_count > 1 {
        bytes += 4 * h * rank * 4;
    }
    // logits_raw + batch_logits + sampler buffers
    bytes += (cfg.vocab_padded as u64 + 3 * cfg.vocab_unpadded as u64) * 4;
    if verify_drafts > 0 {
        let mv = (1 + verify_drafts).min(max_rows.max(1)) as u64;
        let hist_len = (cfg.sconv_l_cache - 1) as u64;
        let tr_rows = mv + hist_len - 1;
        let trace: u64 = (0..cfg.n_visits)
            .map(|slot| {
                let p = cfg.phys_of_slot(slot);
                let kw = cfg.kv_width(p) as u64;
                tr_rows * (2 * kw + 2 * h) * 4
            })
            .sum();
        bytes += mv * (cfg.vocab_padded as u64 + cfg.vocab_unpadded as u64) * 4 + trace;
    }
    if let Some(df) = dflash2 {
        bytes += df.approx_scratch_bytes(max_rows.max(1));
        bytes += 2 * (df.block_size as u64) * h * 4;
    }
    bytes
}

#[cfg(test)]
#[path = "../../tests/unit/inkling2/profile_opts.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/inkling2/rollback.rs"]
mod rollback_tests;
