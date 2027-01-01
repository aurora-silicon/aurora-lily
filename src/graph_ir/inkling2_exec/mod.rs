//! Standalone Graph IR execution engine for validated Inkling 2 Mini
//! [`ModelGraphSpec`]s (`inkling2_loop` / `inkling2` GGUF and native
//! Thinking Machines / oMLX safetensors directories).
//!
//! This module drives Lily's native Inkling 2 and GLM 5.3 Vulkan kernels
//! directly from [`crate::inkling2::config::Config`] metadata and a validated
//! [`ModelGraphSpec`], reusing native repack/validation helpers without
//! wrapping `crate::inkling2::Inkling2Model` or `crate::inkling2::engine`.
//!
//! All M5 Max and M4 fast paths from the dedicated Inkling 2 backend are
//! preserved verbatim:
//! - Zero-copy `gguf::Mapped::map` loading across `Mainline`, `Unsloth`, and
//!   `None` loop layouts, validated via `crate::inkling2::schema::validate`.
//! - Native safetensors directory loading for both official
//!   `thinkingmachines/Inkling-2-Mini` (`model.llm.*`) and oMLX / MLX
//!   (`model.*`, mixed affine / MXFP8 / NVFP4 / BF16 / F16 / F32) checkpoints,
//!   including lossless F32->BF16 loop controller repacking on non-MU GPUs.
//! - Optional `inkling2v` vision tower loading (`options.vision != Off`),
//!   2-tensor fused GGUF SSD `ExpertCache` streaming, DFlash2 / DSpark
//!   speculative decoding, and Linux ANE prefill.
//! - 24 physical layers / 48 logical visits loop schedule with rank-64
//!   cross-pass controllers (`ctrl_full3_norm` / `ctrl_full_norm` on MU GPUs,
//!   `ctrl_down_prefill_bf16_m8` / `ctrl_blend_prefill_bf16_m8` on M8 GPUs,
//!   `ctrl_down3_f32` / `ctrl_blend3_f32` / `ctrl_down_f32` / `ctrl_blend_f32`
//!   otherwise).
//! - Block attention-residual mixing (`attn_res_mix_fused` /
//!   `attn_res_mix_q3_norm`) with precomputed GPU pointer tables.
//! - 4 causal short-convolutions per visit (`wo_sconv4_bf16_rows` on Linux,
//!   `short_conv_prefill` + `short_conv_hist_update` overlap on prefill,
//!   `short_conv_fused` on decode/batch).
//! - Relative-position bias + zero sink + L2 clip + log-scale tau attention
//!   (`kv_prep_prefill` / `kv_prep_dyn` + `attention_mu*` / `attention_m8*` /
//!   `attention_split_inner` / `attention_fused` + `combine_sessions`).
//! - Fused `[gate; up]` MoE with SITU activation, optional per-expert scales,
//!   and sigmoid/bias top-k routing (`router_bucket_ex` +
//!   `moe_grouped_mu_slotted` / `moe_grouped_sgemm_slotted` / `moe_down_rows` /
//!   `moe_down_m4_ex` / `moe_sum_sconv`).
//! - `inkling2::softcap` projecting `vocab_padded -> vocab_unpadded`.
//! - `PREFILL_CHUNK = 1024` on MU / M8 GPUs (`256` fallback) and continuous
//!   batching via [`crate::engine::rows`].

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

use crate::engine::cache::{Ring, clone_tensor, host_copy};
use crate::engine::{
    LoadOptions, PrefixVisitor, Segment, VisionMode, VisionTower, checkpoint,
    expect_layout_end, rows, scheduling,
};
use crate::experts::expert_cache::plan::{self, SlabPlan};
use crate::experts::expert_cache::{ExpertCache, ExpertCacheBuilder};
use crate::experts::expert_store::GgufExpertStore;
use crate::gguf::{GgmlType, Gguf, Mapped, TensorInfo};
use crate::graph_ir::engine::ExecutorMemory;
use crate::graph_ir::fit::{fit_with_ane_fallback, select_prefill_rows_for_limit};
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::ModelGraphSpec;
use crate::graph_ir::vision::MultimodalTower;
#[cfg(target_os = "linux")]
use crate::inkling2::ane_prefill::{Inkling2AneLayerWeights, Inkling2AnePrefill};
use crate::inkling2::config::{
    ARCH_LOOP, ARCH_PLAIN, Config, LoopLayout, QuantMap, QuantSpec,
};
use crate::inkling2::dspark::{DsparkState, Inkling2Dspark};
use crate::inkling2::native::{
    NVFP4_OUTER_SCALE_DENOM, compute_nvfp4_outer_scales,
    repack_mlx_affine_to_q8_0_experts, repack_mxfp8_to_q8_0_experts,
    repack_nvfp4_experts,
};
use crate::inkling2::vision::{Inkling2Vision, find_beside as find_vision_beside};
use crate::inkling2::{schema, tokenizer};
use crate::kernels::attention::KvFormat;
use crate::kernels::gated_attention as gated;
use crate::kernels::glm53::{self as k, QWeight, QWeightLayout};
use crate::kernels::inkling2 as ik;
use crate::kernels::projection::{ProjectionRows, compatible_groups, gemv_chunks};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, sample_f32, sample_f32_dyn,
    sample_spec_f32,
};
#[cfg(target_os = "linux")]
use crate::metal::DetachedPass;
use crate::metal::{Buffer, ComputePass, GpuBuffer, MetalContext, Param, PendingPass};
use crate::safetensors::{Checkpoint, SafetensorsDType, TensorMeta};
use crate::tensor::{DType, Tensor};
use crate::weights::{QuantWeights, f16_bytes_to_bf16_in_place};

mod forward;
mod load;
mod spec;
mod state;

pub(crate) use state::{Inkling2GraphSnapshot, Inkling2GraphState};
use state::{SlotCache, host_rollback, read_recurrent, rollback_table};

/// Rows per chunk during prompt prefill on GPUs with 16x16 matrix units or
/// 8x8x8 FP16 cooperative matrices (amortizes expert weight loads).
pub(crate) const PREFILL_CHUNK: usize = 1024;

/// Rows per chunk during prompt prefill on GPUs without cooperative-matrix
/// grouped MoE support.
pub(crate) const PREFILL_CHUNK_FALLBACK: usize = 256;

/// Split prompts here to bound write-ahead space and the relative-bias table
/// even when prefill runs a larger chunk.
pub(crate) const ATTN_ROWS: usize = 256;

/// Longest context supported by Inkling 2 attention kernels.
pub(crate) const MAX_SEQ: usize = crate::kernels::attention::MAX_SEQ;

/// Extra rows reserved past context for lookahead.
pub(crate) const LOOKAHEAD: usize = 8;

/// Maximum rows taking the split-K decode/batch attention path.
const ATTN_SPLIT_MAX_ROWS: usize = 8;

fn capacity_cap(context: usize) -> usize {
    context.saturating_add(LOOKAHEAD).min(MAX_SEQ)
}

/// Parses `LILY_KV_CACHE` (`q8`, `bf16`, `nvfp4`) if set.
pub(crate) fn kv_format_from_env() -> Result<Option<KvFormat>> {
    match std::env::var("LILY_KV_CACHE") {
        Ok(v) if !v.trim().is_empty() => Ok(Some(v.trim().parse()?)),
        _ => Ok(None),
    }
}

/// Resolves the K/V cache format Inkling 2 runs with for `requested`
/// (`--kv-cache` / `LILY_KV_CACHE`) on `ctx`. `q8` (the default on GPUs
/// without matrix units) packs K/V rows to 17/32 of f16 (1.0625 instead of 2
/// bytes per value) across the scalar and 8x8x8 cooperative-matrix attention
/// kernels. The 16x16 matrix-unit kernels read f16 caches only, so
/// matrix-unit GPUs keep f16 caches. `nvfp4` and `nvfp4h` are refused.
pub(crate) fn resolve_kv_format(
    ctx: &MetalContext,
    requested: KvFormat,
) -> Result<KvFormat> {
    match requested {
        KvFormat::Bf16 => Ok(KvFormat::Bf16),
        KvFormat::Q8 if ctx.matrix_units() => Ok(KvFormat::Bf16),
        KvFormat::Q8 => Ok(KvFormat::Q8),
        KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => {
            bail!(
                "--kv-cache {}: Inkling 2 runs q8 or bf16 K/V caches",
                requested.name()
            )
        }
    }
}

fn check_tokens(tokens: &[u32], vocab: usize) -> Result<()> {
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        bail!("token id {t} is outside vocabulary of {vocab}");
    }
    Ok(())
}

fn write_u32s(t: &Tensor, words: &[u32]) -> Result<()> {
    ensure!(
        t.dtype() == DType::U32 && t.numel() >= words.len(),
        "word buffer of {} {:?} cannot hold {} u32s",
        t.numel(),
        t.dtype(),
        words.len()
    );
    t.view(0, &[words.len()])?.write_bytes(bytemuck::cast_slice(words))
}

fn recurrent_bytes_for_rows(
    cfg: &Config,
    swa_slots: usize,
    kv_format: KvFormat,
) -> usize {
    let hist_len = cfg.sconv_l_cache - 1;
    (0..cfg.n_visits)
        .map(|slot| {
            let p = cfg.phys_of_slot(slot);
            let kw = cfg.kv_width(p);
            let h = cfg.hidden;
            let sconv = 4 * hist_len * (2 * kw + 2 * h);
            let ring = if cfg.swa[p] {
                2 * swa_slots * gated::kv_row_bytes(kv_format, kw)
            } else {
                0
            };
            sconv + ring
        })
        .sum()
}

fn recurrent_bytes_for_cfg(cfg: &Config, kv_format: KvFormat) -> usize {
    recurrent_bytes_for_rows(cfg, cfg.window + ATTN_ROWS, kv_format)
}

fn snapshot_bytes_for_cfg(cfg: &Config, pos: usize, kv_format: KvFormat) -> usize {
    recurrent_bytes_for_rows(cfg, pos.min(cfg.window), kv_format)
}

/// Bytes one token of the target's global K/V takes in `kv_format` across all
/// global visits, and the widest single global K+V pair (which
/// `ensure_capacity` transiently holds twice while resizing layer by layer).
pub(crate) fn global_kv_bytes_for_cfg(cfg: &Config, kv_format: KvFormat) -> (u64, u64) {
    let pairs = (0..cfg.n_visits)
        .map(|slot| cfg.phys_of_slot(slot))
        .filter(|&p| !cfg.swa[p])
        .map(|p| (2 * gated::kv_row_bytes(kv_format, cfg.kv_width(p))) as u64);
    (pairs.clone().sum(), pairs.max().unwrap_or(0))
}

/// The longest context whose rows of `per_token` bytes fit the `room` a
/// `--memory-limit-gb` fit leaves after weights, scratch and the recurrent
/// state, less the speculative lookahead, capped at `max_context`.
pub(crate) fn fit_context_tokens(
    room: u64,
    per_token: u64,
    max_context: usize,
) -> usize {
    if per_token == 0 {
        return max_context;
    }
    usize::try_from(room / per_token)
        .unwrap_or(usize::MAX)
        .saturating_sub(LOOKAHEAD)
        .min(max_context)
}

fn linear(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    rows: usize,
) -> Result<()> {
    if w.mlx.is_some() {
        k::gemv(ctx, pass, w, x, y, rows)?;
    } else if ctx.matrix_units()
        && w.ty == GgmlType::Bf16
        && w.cols.is_multiple_of(64)
        && rows <= 16
    {
        k::gemv_cmat_bf16_sets(ctx, pass, &[(w, y)], x, rows)?;
    } else if rows <= k::GemvMode::Standard.max_rows_for(ctx, w) {
        k::GemvMode::Standard.sets_chunked(ctx, pass, &[(w, y)], x, rows)?;
    } else if rows > 12 && w.cols.is_multiple_of(64) {
        if !ctx.matrix_units() && ctx.matrix8_bf16() && w.ty == GgmlType::Bf16 {
            k::gemm_bf16_m8(ctx, pass, w, x, y, rows)?;
        } else {
            k::gemm(ctx, pass, w, x, y, rows)?;
        }
    } else {
        gemv_chunks(&[(w, y)], x, rows, k::gemv_max_rows(w.ty), |group, xv, _, m| {
            k::gemv(ctx, pass, w, xv, group[0].1, m)
        })?;
    }
    crate::lora::apply_lora_qweight_sets(ctx, pass, &[(w, y)], x, rows)
}

fn linear_bx(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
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
        && let Some(xb) = xb
    {
        #[cfg(target_os = "linux")]
        {
            let policy = ProjectionRows { len: rows, gemv_limit: 16 };
            if policy.can_use_i8_q8_0(ctx, &[(w, y)], x, xb) {
                return policy.project_with_scratch(
                    ctx,
                    pass,
                    xb,
                    x,
                    &[(w, y)],
                    k::GemvMode::Standard,
                );
            }
        }
        if ctx.matrix_units() && k::gemm_bx_takes(w) {
            k::to_bf16(ctx, pass, x, xb, rows * w.cols)?;
            pass.memory_barrier()?;
            k::gemm_bx(ctx, pass, w, xb, y, rows)?;
            return crate::lora::apply_lora_qweight_sets(ctx, pass, &[(w, y)], x, rows);
        }
    }
    linear(ctx, pass, w, x, y, rows)
}

fn linear_multi_bx(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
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
    {
        #[cfg(target_os = "linux")]
        if let Some((i8_first, _)) = sets.iter().find(|&&(w, y)| {
            w.rows >= 256 && policy.can_use_i8_q8_0(ctx, &[(w, y)], x, xb)
        }) {
            let mut i8_sets = Vec::with_capacity(sets.len());
            let mut rest = Vec::new();
            for &(w, y) in sets {
                let compatible = w.ty == GgmlType::Q8_0
                    && w.layout == i8_first.layout
                    && w.cols == i8_first.cols
                    && w.row_bytes == i8_first.row_bytes
                    && y.dtype() == DType::F32
                    && (w.layout != QWeightLayout::Q8_0NaxTile16x32
                        || k::repacked_q8_0_fits_u32(w));
                if compatible {
                    i8_sets.push((w, y));
                } else {
                    rest.push((w, y));
                }
            }
            policy.project_with_scratch(
                ctx,
                pass,
                xb,
                x,
                &i8_sets,
                k::GemvMode::Standard,
            )?;
            if !rest.is_empty() {
                if let Some((r0, _)) =
                    rest.iter().find(|(w, _)| w.rows >= 256 && k::gemm_bx_takes(w))
                {
                    pass.memory_barrier()?;
                    if let Some(rxb) = policy.prepare(ctx, pass, x, r0.cols, xb)? {
                        for &(w, y) in &rest {
                            if k::gemm_bx_takes(w) && w.cols == r0.cols {
                                k::gemm_bx(ctx, pass, w, rxb, y, rows)?;
                                crate::lora::apply_lora_qweight_sets(
                                    ctx,
                                    pass,
                                    &[(w, y)],
                                    x,
                                    rows,
                                )?;
                            } else {
                                linear(ctx, pass, w, x, y, rows)?;
                            }
                        }
                        return Ok(());
                    }
                }
                for &(w, y) in &rest {
                    linear(ctx, pass, w, x, y, rows)?;
                }
            }
            return Ok(());
        }
        if let Some(xb) = policy.prepare(ctx, pass, x, first_w.cols, xb)? {
            for &(w, y) in sets {
                if k::gemm_bx_takes(w) && w.cols == first_w.cols {
                    k::gemm_bx(ctx, pass, w, xb, y, rows)?;
                    crate::lora::apply_lora_qweight_sets(
                        ctx,
                        pass,
                        &[(w, y)],
                        x,
                        rows,
                    )?;
                } else {
                    linear(ctx, pass, w, x, y, rows)?;
                }
            }
            return Ok(());
        }
    }
    linear_multi(ctx, pass, x, sets, rows)
}

fn linear_multi(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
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
            return crate::lora::apply_lora_qweight_sets(ctx, pass, group, x, rows);
        }
        let cmat = ctx.matrix_units() && w.cols.is_multiple_of(64) && rows <= 16;
        let x3 = !ctx.matrix_units() && w.cols.is_multiple_of(8) && rows <= 8;
        if w.ty == GgmlType::Bf16 && (cmat || x3) {
            let mut triples = [(w, group[0].1, 0); 8];
            for (binding, &(w, y)) in triples.iter_mut().zip(group) {
                *binding = (w, y, 0);
            }
            let batch = &triples[..group.len()];
            if cmat {
                k::gemv_cmat_bf16_sets_x3(ctx, pass, [x, x, x], batch, rows)?;
            } else {
                k::gemv_bf16_sets_x3(ctx, pass, [x, x, x], batch, rows)?;
            }
            crate::lora::apply_lora_qweight_sets(ctx, pass, group, x, rows)
        } else if rows <= k::gemv_max_rows(w.ty) {
            for batch in group.chunks(4) {
                if let &[(w, y)] = batch {
                    k::gemv(ctx, pass, w, x, y, rows)?;
                } else {
                    k::gemv_sets(ctx, pass, batch, x, rows)?;
                }
            }
            crate::lora::apply_lora_qweight_sets(ctx, pass, group, x, rows)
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
                crate::lora::apply_lora_qweight_sets(ctx, pass, batch, x, rows)?;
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

/// Rank-64 cross-pass controller weights for one of `(q, k, v, ffn)`.
#[derive(Clone)]
struct LoopCtrlW {
    down: QWeight,
    gain: QWeight,
    forget: QWeight,
}

/// Loop core weights for physical layers in `loop_start..loop_end`.
struct LoopCoreW {
    msg_query: Tensor,
    ctrl: [LoopCtrlW; 4],
    /// The controllers are BF16 repacked losslessly from F32: the 1..=4 row
    /// BF16 kernels sum in the F32 kernels' order, 5..=8 row full-norm kernels
    /// on matrix-unit GPUs accumulate eight-wide in F32 (within rounding of
    /// F32), and runs over 8 rows widen the weights back to F32 first.
    bf16_from_f32: bool,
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
    fn unfused(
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

struct LayerW {
    is_swa: bool,
    attn_norm: Option<Tensor>,
    attn_q_inp_norm: Option<Tensor>,
    attn_k_inp_norm: Option<Tensor>,
    attn_v_inp_norm: Option<Tensor>,
    wq: QWeight,
    wk: QWeight,
    wv: QWeight,
    wo: QWeight,
    attn_gate: QWeight,
    attn_q_clip: Tensor,
    attn_sink_proj: QWeight,
    attn_rel: QWeight,
    attn_rel_bias: QWeight,
    attn_rel_clip: Tensor,
    attn_k_conv: Tensor,
    attn_v_conv: Tensor,
    attn_k_conv_proj: Option<QWeight>,
    attn_v_conv_proj: Option<QWeight>,
    attn_post_conv: Tensor,
    ffn_post_conv: Tensor,
    attn_res_query: Option<Tensor>,
    ffn_res_query: Tensor,
    ffn_norm: Tensor,
    router: QWeight,
    exp_probs_b: Option<Tensor>,
    gate_up_exps: QWeight,
    gate_up_scale: Option<Tensor>,
    down_exps: QWeight,
    down_scale: Option<Tensor>,
    /// Optional per-expert -> slab-slot lookup table (`U32 [n_expert]`) when
    /// routed experts stream from SSD via `Inkling2GraphExec::expert_cache`.
    slot_of: Option<Tensor>,
    /// Number of expert slots present in `gate_up_exps` / `down_exps`
    /// (`cfg.n_expert` when resident; the bucket slab size when streaming).
    n_slots: usize,
    loop_core: Option<LoopCoreW>,
}

impl LayerW {
    /// Whether the layer streams its experts and has per-expert `.scale`
    /// tensors.
    fn slotted_with_scales(&self) -> bool {
        self.slot_of.is_some()
            && (self.gate_up_scale.is_some() || self.down_scale.is_some())
    }
}

/// Whether a run of `rows` may take the matrix-unit expert route.
/// `ik::moe_grouped_mu_slotted` refuses a streamed layer with per-expert
/// scales, so such a layer takes the SGEMM or the scalar route.
fn moe_rows_use_mu(rows: usize, matrix_units: bool, slotted_with_scales: bool) -> bool {
    rows > ATTN_SPLIT_MAX_ROWS && matrix_units && !slotted_with_scales
}

/// Whether a run of `rows` may take the fused router and bucket pass. Only for
/// resident experts: a streamed layer has to enqueue the routed ids and wait
/// for missing experts before the gate runs, and its slab is indexed by slot,
/// while the fused pass groups by expert id.
fn moe_rows_fuse_router(rows: usize, streamed: bool) -> bool {
    (2..=ATTN_SPLIT_MAX_ROWS).contains(&rows) && !streamed
}

/// Rows the F32 activation buffer `situ_out` holds in a scratch of `max_rows`.
/// The matrix-unit route keeps its activations in `moe_mid_bf16`, so only runs
/// that cannot take it need more than `ATTN_SPLIT_MAX_ROWS`.
fn situ_out_rows(
    max_rows: usize,
    matrix_units: bool,
    any_slotted_with_scales: bool,
) -> usize {
    if moe_rows_use_mu(max_rows, matrix_units, any_slotted_with_scales) {
        ATTN_SPLIT_MAX_ROWS
    } else {
        max_rows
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
    msg_ptrs: Option<(usize, usize)>,
    attn_ptrs: Option<(usize, usize)>,
    block_save_idx: Option<usize>,
    ffn_ptrs: (usize, usize),
}

#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Inkling2GraphState,
    offset: usize,
    len: usize,
}

impl ExecRun<'_> {
    fn packed<'t>(&self, t: &'t Tensor, width: usize) -> Result<Cow<'t, Tensor>> {
        if self.offset == 0 {
            Ok(Cow::Borrowed(t))
        } else {
            Ok(Cow::Owned(t.view(self.offset * width, &[self.len * width])?))
        }
    }
}

struct ExecLayout<'a> {
    runs: Vec<ExecRun<'a>>,
    total_len: usize,
    sessions: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Inkling2GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            sessions: false,
        }
    }

    fn from_rows_layout(layout: &rows::Layout<'a, Inkling2GraphState>) -> Self {
        let sessions = matches!(layout, rows::Layout::Sessions(_));
        let runs: Vec<ExecRun<'a>> = layout
            .runs()
            .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
            .collect();
        let total_len = layout.len();
        Self { runs, total_len, sessions }
    }

    fn state_at(&self, row: usize) -> &'a Inkling2GraphState {
        let mut rem = row;
        for r in &self.runs {
            if rem < r.len {
                return r.state;
            }
            rem -= r.len;
        }
        unreachable!("packed row {row} outside ExecLayout of len {}", self.total_len)
    }

    fn chunks(&self, limit: usize) -> Vec<(ExecRun<'a>, usize)> {
        let mut out = Vec::new();
        for &run in &self.runs {
            let mut within = 0;
            while within < run.len {
                let n = (run.len - within).min(limit);
                out.push((
                    ExecRun { state: run.state, offset: run.offset + within, len: n },
                    within,
                ));
                within += n;
            }
        }
        out
    }
}

/// Which rows' logits a forward pass computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Logits {
    None,
    Last,
    All,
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
        pending: &'b mut VecDeque<PendingPass<'a>>,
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

/// Pending state between [`Inkling2GraphExec::verify`] and
/// [`Inkling2GraphExec::finish_speculation`].
struct VerifyPending {
    pos_before: usize,
    rows: usize,
    draws: Vec<u32>,
    next_drafts: usize,
    spec_fast_accepted: Option<usize>,
    verified_dflash2: bool,
    params: SamplingParams,
}

/// Bit-exact sampling configuration key guarding [`VerifyAhead`] reuse across
/// greedy and sampled (penalty-free) verification steps.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VerifySampleKey {
    greedy: bool,
    temperature_bits: u32,
    top_k: usize,
    top_p_bits: u32,
    min_p_bits: u32,
    seed: u64,
}

#[cfg(target_os = "linux")]
impl VerifySampleKey {
    fn from_params(params: &SamplingParams) -> Self {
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

/// Pre-encoded verify + DSpark pass awaiting the next step's `pos_gpu`,
/// `step_gpu`, and `ids`.
#[cfg(target_os = "linux")]
struct VerifyAhead {
    pass: DetachedPass,
    rows: usize,
    next_drafts: usize,
    sample_key: VerifySampleKey,
    rb_key: (u64, u64),
    kv_key: (u64, u64),
    global_grid: (usize, usize),
    swa_grid: (usize, usize),
    dspark_grids: ((usize, usize), (usize, usize)),
    begun: u64,
}

/// GPU scratch for batched speculative verification (`rows = 1 + drafts`).
struct VerifyScratch {
    max_rows: usize,
    logits_raw: Tensor,
    logits: Tensor,
    draws_gpu: Tensor,
    argmax_val: Tensor,
    argmax_idx: Tensor,
    spec_meta: Tensor,
    pos_gpu: Tensor,
    step_gpu: Tensor,
    rb_table: Tensor,
    rb_key: (u64, u64),
    /// U32 `[2]`: `[_, kept]`, `spec_meta`'s layout for a CPU-chosen kept count.
    rb_kept: Tensor,
    trace: Vec<[Tensor; 4]>,
    draft_dists: DraftDists,
    dflash2_tokens: Tensor,
    dflash2_probs: Tensor,
    pending: Option<VerifyPending>,
    #[cfg(target_os = "linux")]
    ahead: Option<VerifyAhead>,
}

/// Driver/allocator safety margin reserved when deciding whether a checkpoint
/// fits resident without SSD expert streaming.
const RESIDENT_SAFETY_MARGIN: u64 = 128 << 20;

/// Post-diet resident memory breakdown evaluated before mapping GGUF weights
/// so `want_stream` credits BF16 controller repack, paged `token_embd`, dropped
/// `rel_table`, capped prefill scratch, vision tower, and slim drafter
/// weights/rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentEstimate {
    total_gguf_bytes: u64,
    repack_savings: u64,
    paged_embed_savings: u64,
    vision_bytes: u64,
    drafter_weight_bytes: u64,
    draft_output_bytes: u64,
    scratch_bytes: u64,
    session_bytes: u64,
    safety_margin_bytes: u64,
}

impl ResidentEstimate {
    fn total_bytes(&self) -> u64 {
        self.total_gguf_bytes
            .saturating_sub(self.repack_savings)
            .saturating_sub(self.paged_embed_savings)
            .saturating_add(self.vision_bytes)
            .saturating_add(self.drafter_weight_bytes)
            .saturating_add(self.draft_output_bytes)
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.session_bytes)
            .saturating_add(self.safety_margin_bytes)
    }

    fn should_stream(&self, limit: u64) -> bool {
        self.total_bytes() > limit
    }
}

fn paged_embed_setting(
    env_val: Option<&str>,
    matrix_units: bool,
    effective_limit: Option<u64>,
) -> bool {
    match env_val.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("false") => {
            false
        }
        Some(v) if v.eq_ignore_ascii_case("1") || v.eq_ignore_ascii_case("true") => {
            true
        }
        _ => effective_limit.is_some() && !matrix_units,
    }
}

/// Whether `token_embd.weight` should stay file-backed via [`PagedEmbed`].
/// Defaults to on when memory-limited on GPUs without matrix units;
/// `LILY_EMBED_PAGED=1`/`true` forces it on and `0`/`false` disables it.
fn paged_embed_enabled(ctx: &MetalContext, effective_limit: Option<u64>) -> bool {
    let val = std::env::var("LILY_EMBED_PAGED").ok();
    paged_embed_setting(val.as_deref(), ctx.matrix_units(), effective_limit)
}

/// Whether `Inkling2GraphScratch::rel_table` (`[min(r, ATTN_ROWS), max_nh * max_ext]`
/// F32, 24 MiB on Inkling 2 Mini) is needed on `ctx`.
///
/// On GPUs with 8x8x8 FP16 cooperative matrices (without 16x16 matrix units),
/// both decode/verify (`attention_m8_split_rel_f32`) and prefill
/// (`attention_m8_rel`) fuse the F32 relative-position bias inline whenever
/// `head_dim == 128`, `rel_len == 16`, and every layer's `attn_rel_bias` is
/// F32, so `rel_table` is never read or written.
fn needs_rel_table_for_ctx(
    ctx: &MetalContext,
    cfg: &Config,
    all_rel_bias_f32: bool,
) -> bool {
    let always_fused = !ctx.matrix_units()
        && gated::attention_m8_split_supported(ctx)
        && ctx.matrix8_f16()
        && ctx.max_workgroup_invocations() >= 256
        && cfg.head_dim == 128
        && cfg.rel_len == 16
        && all_rel_bias_f32;
    !always_fused
}

/// Config-only estimate of [`Inkling2GraphScratch::new_with_rows`] GPU bytes
/// used before mapping weights to decide whether routed experts need SSD
/// streaming.
fn estimate_scratch_bytes(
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
        * (gated::ATTN_SPLIT_MAX_CHUNKS as u64)
        * (gated::PARTIAL_WIDTH as u64)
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

/// Estimates peak recurrent, snapshot, and KV bytes for one session from
/// config metadata before weights are mapped (used to decide SSD streaming).
/// Snapshots only keep `window` SWA slots (never the `ATTN_ROWS` write-ahead).
fn session_peak_for_cfg(
    cfg: &Config,
    capacity: usize,
    checkpoints: usize,
    kv_format: KvFormat,
) -> u64 {
    let (per_tok, resize) = global_kv_bytes_for_cfg(cfg, kv_format);
    let live_rec = recurrent_bytes_for_cfg(cfg, kv_format) as u64;
    let snap_rec = snapshot_bytes_for_cfg(cfg, cfg.window, kv_format) as u64;
    crate::engine::memory::with_snapshots(
        live_rec.saturating_add(
            (capacity as u64).saturating_mul(per_tok.saturating_add(resize)),
        ),
        snap_rec,
        checkpoints,
    )
}

/// Standalone Inkling 2 Mini execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Inkling2GraphExec {
    cfg: Config,
    checkpoint_id: Option<String>,
    mapped: Mapped,
    stop_ids: Vec<u32>,
    tok_embd: QWeight,
    /// Optional file-backed token embedding table (`token_embd.weight`) used
    /// under `--memory-limit-gb` so the 235+ MiB table stays out of GPU RAM.
    tok_embd_paged: Option<Arc<crate::gguf::embed::PagedEmbed>>,
    tok_norm: Tensor,
    output: QWeight,
    /// Optional quantized copy of `output` used only by speculative drafting
    /// (verification always runs against exact `output`).
    draft_output: Option<(QWeight, Buffer)>,
    output_norm: Tensor,
    output_res_query: Tensor,
    layers: Vec<LayerW>,
    schedule: Vec<(usize, usize, usize)>,
    prefill_rows: usize,
    context_cap: usize,
    memory_limit: Option<u64>,
    fitted_context: Option<usize>,
    acquire_reserve: Option<u64>,
    dspark: Option<Inkling2Dspark>,
    dflash2: Option<Box<crate::dflash2::DFlash2Weights>>,
    drafts: usize,
    vision: MultimodalTower,
    /// Optional SSD-backed routed-expert cache (2-tensor fused GGUF mode).
    expert_cache: Option<ExpertCache>,
    /// Residency belongs to this cache. Reusing scratch from a previous
    /// load must never suppress a wait on a bucket that can now evict.
    decode_delays: Vec<usize>,
    #[cfg(target_os = "linux")]
    ane: Option<Inkling2AnePrefill>,
    /// Format of the attention K/V caches (`--kv-cache`, [`resolve_kv_format`]):
    /// f16 rows for [`KvFormat::Bf16`], packed q8 rows for [`KvFormat::Q8`]
    /// ([`gated::kv_row_bytes`]). Every session, snapshot, disk entry and memory
    /// estimate of this model uses it.
    kv_format: KvFormat,
}

impl Inkling2GraphExec {
    pub(in crate::graph_ir) fn decode_limits(
        &self,
    ) -> crate::graph_ir::engine::DecodeLimits {
        crate::graph_ir::engine::DecodeLimits {
            max_seq: self.context_cap(),
            gpu_decode: true,
        }
    }

    // No separate per-block limit. The scheduler still checks row capacity.
    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        usize::MAX
    }
}

impl ExecutorMemory for Inkling2GraphExec {
    /// Global-layer K+V bytes per token (in [`Self::kv_format`]) across all
    /// global visit slots plus DSpark's F16 KV when loaded.
    fn bytes_per_token(&self) -> usize {
        let (target, _) = global_kv_bytes_for_cfg(&self.cfg, self.kv_format);
        let dspark = self.dspark.as_ref().map_or(0, |ds| {
            ds.cfg.n_layer * 2 * 2 * ds.cfg.n_head_kv * ds.cfg.head_dim
        });
        target as usize + dspark
    }

    /// Effective memory limit, if configured or auto-selected.
    fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    /// Owned `Rc` handles to every mapped GPU weight buffer, including any
    /// quantized draft head and DFlash2 buffers (for
    /// `MemoryPolicy::weight_buffers`).
    fn weight_buffer_handles(&self) -> Vec<Buffer> {
        let mut bufs = self.mapped.buffers();
        if let Some((_, buf)) = &self.draft_output {
            bufs.push(buf.clone());
        }
        if let Some(df) = &self.dflash2 {
            bufs.extend(df.buffers.iter().cloned());
        }
        bufs
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// snapshots.
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> u64 {
        let rows = capacity_cap(capacity).max(64);
        let live = (rows as u64)
            .saturating_mul(self.bytes_per_token() as u64)
            .saturating_add(self.live_recurrent_bytes(rows) as u64);
        crate::engine::memory::with_snapshots(
            live,
            self.snapshot_bytes(capacity) as u64,
            checkpoints,
        )
    }

    /// Resolved attention K/V cache format.
    fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Display name for the resolved attention K/V cache format (`"q8"` or
    /// `"f16"`).
    fn kv_format_name(&self) -> &'static str {
        match self.kv_format {
            KvFormat::Q8 => "q8",
            KvFormat::Bf16 | KvFormat::Q4 | KvFormat::Nvfp4 | KvFormat::Nvfp4H => "f16",
        }
    }

    /// Extra resident bytes outside Vulkan allocations (for
    /// `MemoryPolicy::extra_resident_bytes`).
    fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    /// Session reserve required under a fitted memory limit.
    fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
    }

    fn expert_cache(&self) -> Option<&ExpertCache> {
        self.expert_cache.as_ref()
    }
}

impl Inkling2GraphExec {
    /// Attaches a 2-tensor GGUF [`ExpertCache`] and binds every physical
    /// layer's `gate_up_exps` / `down_exps` views and `slot_of` lookup table
    /// to the cache's GPU bucket slabs.
    pub(crate) fn attach_expert_cache(&mut self, cache: ExpertCache) -> Result<()> {
        for (il, layer) in self.layers.iter_mut().enumerate() {
            let (gu, dn, slot_of, n_slots) = cache.gguf_fused_layer_weights(il)?;
            layer.gate_up_exps = gu;
            layer.down_exps = dn;
            layer.slot_of = Some(slot_of);
            layer.n_slots = n_slots;
        }
        self.decode_delays = if std::env::var_os("LILY_EXPERT_TRACE").is_none() {
            route_delays(&self.schedule, |ip| cache.fixed_gguf_layer(ip))
        } else {
            Vec::new()
        };
        self.expert_cache = Some(cache);
        Ok(())
    }

    /// Loaded `inkling2v` vision tower, if present.
    #[allow(dead_code)]
    pub(crate) fn vision(&self) -> Option<&Inkling2Vision> {
        match &self.vision {
            MultimodalTower::Inkling2 { vision } => Some(vision.as_ref()),
            _ => None,
        }
    }

    /// Vision tower status for startup logging and [`crate::engine::LanguageModel::vision_tower`].
    #[allow(dead_code)]
    pub(crate) fn vision_tower(&self) -> Option<VisionTower> {
        self.vision.vision_tower()
    }

    /// Model configuration parsed from the GGUF.
    #[allow(dead_code)]
    pub(crate) fn config(&self) -> &Config {
        &self.cfg
    }

    /// Unpadded vocabulary size emitted by `inkling2::softcap`.
    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.vocab_unpadded
    }

    /// Maximum sequence length served by this executor.
    #[allow(dead_code)]
    pub(crate) fn max_seq(&self) -> usize {
        self.context_cap
    }

    /// Maximum sequence length served by this executor (alias matching
    /// `Gemma4GraphExec::context_cap`).
    #[allow(dead_code)]
    pub(crate) fn context_cap(&self) -> usize {
        self.context_cap
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()` across
    /// text prefill and vision ANE programs.
    pub(crate) fn ane_non_vulkan_bytes(&self) -> usize {
        let vision = self.vision.ane_non_vulkan_bytes();
        #[cfg(target_os = "linux")]
        let text = self.ane.as_ref().map_or(0, |a| a.non_vulkan_resident_bytes());
        #[cfg(not(target_os = "linux"))]
        let text = 0;
        text.saturating_add(vision)
    }

    /// Output projection for speculative drafting (quantized copy when
    /// available; verification always uses exact `self.output`).
    fn draft_output_head(&self) -> &QWeight {
        self.draft_output.as_ref().map_or(&self.output, |(q, _)| q)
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

    /// Maximum draft tokens a single `verify` pass can accept (`<= 7`, keeping
    /// verify within `1 + 7 = 8` rows for split-K attention and MoE).
    pub(crate) fn verify_max_drafts(&self) -> usize {
        if (self.dspark.is_some() || self.dflash2.is_some()) && self.drafts > 0 {
            self.drafts.min(crate::inkling2::dspark::MAX_DRAFTS)
        } else {
            0
        }
    }

    fn needs_rel_table(&self, ctx: &MetalContext) -> bool {
        let all_f32 = self.layers.iter().all(|l| l.attn_rel_bias.ty == GgmlType::F32);
        needs_rel_table_for_ctx(ctx, &self.cfg, all_f32)
    }

    /// Host-side input staging for a pipelined single-token decode step
    /// consuming `token` (fills `embed_staging` when `token_embd.weight` is
    /// file-backed).
    pub(crate) fn prepare_step_inputs(
        &self,
        scratch: &Inkling2GraphScratch,
        token: u32,
    ) -> Result<()> {
        if let (Some(paged), Some(staging)) =
            (&self.tok_embd_paged, &scratch.embed_staging)
        {
            paged.fill_f32(&[token], staging)?;
        }
        Ok(())
    }

    /// Fits the longest context whose session (global KV + recurrent +
    /// snapshots) stays under `limit` bytes after `base_allocated`.
    /// Snapshots only save up to `window` SWA rows (never the `ATTN_ROWS`
    /// write-ahead slack).
    pub(crate) fn fit_context(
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
        let max_toks = fit_context_tokens(
            limit - fixed,
            per_tok,
            MAX_SEQ.min(self.cfg.context_length),
        );
        ensure!(
            max_toks >= 512,
            "Inkling 2 Mini fits only {max_toks} tokens under {:.2} GB limit (need >= 512)",
            limit as f64 / 1e9
        );
        Ok(max_toks)
    }

    fn local_slots(&self, rows: usize) -> usize {
        if rows <= ATTN_ROWS && self.max_batch_rows() > 0 {
            ATTN_ROWS
        } else {
            self.cfg.window + ATTN_ROWS
        }
    }

    fn live_recurrent_bytes(&self, rows: usize) -> usize {
        recurrent_bytes_for_rows(&self.cfg, self.local_slots(rows), self.kv_format)
            + self.draft_recurrent_bytes()
    }

    fn recurrent_bytes(&self) -> usize {
        recurrent_bytes_for_cfg(&self.cfg, self.kv_format)
            + self.draft_recurrent_bytes()
    }

    fn snapshot_bytes(&self, pos: usize) -> usize {
        snapshot_bytes_for_cfg(&self.cfg, pos, self.kv_format)
            + self.draft_recurrent_bytes()
    }

    fn widest_global_kv_bytes_per_token(&self) -> usize {
        let (_, target) = global_kv_bytes_for_cfg(&self.cfg, self.kv_format);
        let target = target as usize;
        let dspark = self
            .dspark
            .as_ref()
            .map_or(0, |ds| 2 * 2 * ds.cfg.n_head_kv * ds.cfg.head_dim);
        target.max(dspark)
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Inkling2GraphState> {
        let max_cap = self.fitted_context.map(capacity_cap).unwrap_or(MAX_SEQ).max(64);
        let cap = capacity.clamp(64, max_cap);
        let mut state = Inkling2GraphState::base(
            ctx,
            &self.cfg,
            cap,
            max_cap,
            self.local_slots(cap),
            self.kv_format,
        )?;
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

    /// Allocates reusable scratch buffers sized for up to `prefill_rows`.
    #[allow(dead_code)]
    pub(crate) fn new_scratch(
        &self,
        ctx: &MetalContext,
        _capacity: usize,
    ) -> Result<Inkling2GraphScratch> {
        Inkling2GraphScratch::new(ctx, self)
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Inkling2GraphBatchScratch> {
        Inkling2GraphBatchScratch::new(ctx, self, capacity)
    }

    /// Borrowed references to every mapped GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.mapped.buffers.iter().map(Rc::as_ref).collect()
    }

    /// Peak GPU bytes while a session grows to `capacity` tokens with
    /// `checkpoints` snapshots. Snapshots only save up to `window` SWA rows
    /// (never the `ATTN_ROWS` write-ahead slack).
    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        let per_tok = self.bytes_per_token() as u64;
        let live_rec = self.recurrent_bytes() as u64;
        let snap_rec = self.snapshot_bytes(self.cfg.window) as u64;
        let resize = self.widest_global_kv_bytes_per_token() as u64;
        crate::engine::memory::with_snapshots(
            live_rec.saturating_add(
                (capacity as u64).saturating_mul(per_tok.saturating_add(resize)),
            ),
            snap_rec,
            checkpoints,
        ) as usize
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`.
    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        )
    }

    /// Peak memory reserve for session rotation with an explicit checkpoint
    /// count.
    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let capacity = capacity_cap(max_seq).saturating_mul(2).clamp(64, MAX_SEQ);
        self.session_peak(capacity, checkpoints)
    }

    /// Maximum rows allowed in a continuous-batching pass.
    pub(crate) fn max_batch_rows(&self) -> usize {
        if self.memory_limit.is_some()
            || self.tok_embd_paged.is_some()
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

    /// Persistence format tag binding disk snapshots to this checkpoint and
    /// execution policy. Returns `None` for native safetensors directories or
    /// when ANE prefill, vision, or DSpark are active. A DFlash2 drafter is part
    /// of the tag through `checkpoint_id`; one with `full_attention` layers
    /// takes the id away.
    pub(crate) fn persistence_format(&self) -> Option<String> {
        #[cfg(target_os = "linux")]
        if self.ane.is_some() {
            return None;
        }
        let id = self.checkpoint_id.as_ref()?;
        // q8 rings and prefixes are another layout than f16 ones; the f16
        // tag keeps its old key so existing disk entries stay readable.
        let id = match self.kv_format {
            KvFormat::Bf16 => id.clone(),
            other => format!("{id};kv_format={}", other.name()),
        };
        (!self.vision.disables_persistence() && self.dspark.is_none()).then(|| {
            checkpoint::tag(
                "inkling2",
                &id,
                (self.prefill_rows, self.expert_cache.is_some(), ATTN_ROWS),
            )
        })
    }

    /// Reads a serialized [`Inkling2GraphSnapshot`] from `r`, validating
    /// position bounds and trailing EOF against this model's geometry.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn Read,
    ) -> Result<Inkling2GraphSnapshot> {
        let dflash2 = self.dflash2.as_ref().map(|df| &df.config);
        read_recurrent(&self.cfg, self.kv_format, dflash2, ctx, r)
    }
}

/// Reusable per-engine working activations for [`Inkling2GraphExec`].
pub(crate) struct Inkling2GraphScratch {
    max_rows: usize,
    pub(crate) ids: Tensor,
    logits_raw: Tensor,
    dspark_cap: Option<Tensor>,
    verify: Option<VerifyScratch>,
    cur: Tensor,
    inp_sa: Tensor,
    ffn_inp: Tensor,
    prelude_cur: Tensor,
    bank_out: Tensor,
    block_bufs: Vec<Tensor>,
    ptrs_table: Tensor,
    visit_plans: Vec<VisitPlan>,
    output_ptrs: (usize, usize),
    mix_out: Tensor,
    msg_out: Tensor,
    attn_in: [Tensor; 3],
    attn_in_bf16: Option<[Tensor; 3]>,
    ctrl_cat: Tensor,
    ctrl_mid: Tensor,
    ctrl_gain: Tensor,
    ctrl_forget: Tensor,
    ctrl_widen: Option<Tensor>,
    q: Tensor,
    k_raw: Tensor,
    v_raw: Tensor,
    k_dyn: Tensor,
    v_dyn: Tensor,
    r_proj: Tensor,
    rel_table: Option<Tensor>,
    sinks: Tensor,
    attn_partial: Tensor,
    attn_out: Tensor,
    attn_gate: Tensor,
    wo_out: Tensor,
    ffn_normed: Tensor,
    router_logits: Tensor,
    exp_ids: Tensor,
    /// Single-row routing can reuse the prompt allocation with one
    /// non-overlapping view per visit, including repeated physical layers.
    decode_routes: Vec<Tensor>,
    moe_slots: Option<Tensor>,
    moe_gu_scale_rk: Option<Tensor>,
    moe_dn_scale_rk: Option<Tensor>,
    exp_w: Tensor,
    sorted_rk: Tensor,
    moe_tiles: Tensor,
    moe_n_tiles: Tensor,
    situ_out: Tensor,
    down_out: Tensor,
    moe_out: Tensor,
    xb: Option<Tensor>,
    moe_mid_bf16: Option<Tensor>,
    moe_group_tiles: Option<Tensor>,
    dflash2: Option<crate::dflash2::DFlash2Scratch>,
    dflash2_dequant: Tensor,
    dflash2_embed_f32: Tensor,
    dflash2_pred_f32: Tensor,
    /// Reusable F32 `[max_rows, H]` host-to-GPU staging buffer when
    /// `token_embd.weight` is file-backed (`tok_embd_paged`).
    embed_staging: Option<Tensor>,
    tok_embd_paged: Option<Arc<crate::gguf::embed::PagedEmbed>>,
    vocab: usize,
}

/// Scratch can outlive a model load. Each visit gets a view with the same
/// stride, so a single width check covers every pair of adjacent visits.
fn route_views_match(views: &[Tensor], visits: usize, top_k: usize) -> bool {
    views.len() == visits && views.first().is_some_and(|ids| ids.numel() == top_k)
}

/// Count forward to the next visit that must resolve its experts. Always
/// wait at the final visit so the worker finishes reading before scratch
/// is reused, including when the entire slab fits.
fn route_delays(
    schedule: &[(usize, usize, usize)],
    fixed: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let mut delays = vec![0; schedule.len()];
    for i in (0..schedule.len().saturating_sub(1)).rev() {
        if fixed(schedule[i].1) {
            delays[i] = delays[i + 1] + 1;
        }
    }
    delays
}

/// Whether `visit` waits for its own experts only. A visit that also ends the
/// wait of deferred ones must raise `routed`, which the service thread needs
/// before it reads their ids, so it cannot be answered inside the pass.
fn waits_alone(delays: &[usize], visit: usize) -> bool {
    delays[visit] == 0 && (visit == 0 || delays[visit - 1] == 0)
}

impl Inkling2GraphScratch {
    /// Allocates scratch sized for `exec`'s `prefill_rows`.
    pub(crate) fn new(ctx: &MetalContext, exec: &Inkling2GraphExec) -> Result<Self> {
        Self::new_with_rows(ctx, exec, exec.prefill_rows)
    }

    /// Allocates scratch with an explicit row cap `max_rows`.
    pub(crate) fn new_with_rows(
        ctx: &MetalContext,
        exec: &Inkling2GraphExec,
        max_rows: usize,
    ) -> Result<Self> {
        let cfg = &exec.cfg;
        let r = max_rows.max(1);
        let h = cfg.hidden;
        let max_qw = (0..cfg.n_phys).map(|p| cfg.q_width(p)).max().unwrap_or(h);
        let max_kw = (0..cfg.n_phys).map(|p| cfg.kv_width(p)).max().unwrap_or(h);
        let max_nh = cfg.n_head.iter().copied().max().unwrap_or(1);
        let max_nkv = cfg.n_head_kv.iter().copied().max().unwrap_or(1);
        let max_ext = cfg.window.max(cfg.rel_extent);
        let rank = cfg.loop_gate_rank.max(1);
        let k_exp = cfg.n_expert_used;
        let ff = cfg.ff_expert;

        let mut block_bufs = Vec::with_capacity(16);
        for _ in 0..16 {
            block_bufs.push(Tensor::zeros(ctx, &[r, h], DType::F32)?);
        }

        let cur = Tensor::zeros(ctx, &[r, h], DType::F32)?;
        let bank_out = Tensor::zeros(ctx, &[r, h], DType::F32)?;

        let mut ptrs_u64: Vec<u64> = Vec::new();
        let mut push_ptrs = |refs: &[&Tensor]| -> (usize, usize) {
            let entry_off = ptrs_u64.len() * 2;
            let mut raw = [0u64; 16];
            for (i, t) in refs.iter().enumerate() {
                raw[i] = t.buffer().address() + t.binding().1 as u64;
            }
            ptrs_u64.extend_from_slice(&raw);
            (entry_off, refs.len())
        };

        let mut visit_plans = Vec::with_capacity(exec.schedule.len());
        let mut blocks: Vec<usize> = Vec::with_capacity(16);
        let mut prelude_blocks: Vec<usize> = Vec::new();
        let mut bank_indices: Vec<usize> = Vec::new();
        let mut next_buf = 0usize;

        for &(_slot, ip, pass_idx) in &exec.schedule {
            let loop_action = if cfg.loop_count > 1 && ip == cfg.loop_start {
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

            let layer = &exec.layers[ip];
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

            let block_save_idx = if ip.is_multiple_of(cfg.attn_res_block_size) {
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

        let rel_rows = r.min(ATTN_ROWS);
        let scalar_moe_rows = situ_out_rows(
            r,
            ctx.matrix_units() && h.is_multiple_of(64) && ff.is_multiple_of(64),
            exec.layers.iter().any(LayerW::slotted_with_scales),
        );
        let exp_ids = Tensor::zeros(ctx, &[r * k_exp], DType::U32)?;
        let mut decode_routes = Vec::new();
        if r >= exec.schedule.len() && exec.decode_delays.iter().any(|&d| d > 0) {
            for i in 0..exec.schedule.len() {
                decode_routes.push(exp_ids.view(i * k_exp, &[k_exp])?);
            }
        }

        let max_group_tiles = (r * k_exp).div_ceil(32) + cfg.n_expert + 1;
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

        let dspark_cap = if let Some(ds) = &exec.dspark {
            Some(Tensor::zeros(ctx, &[ds.cfg.target_layers.len(), r, h], DType::F32)?)
        } else {
            None
        };

        let verify_drafts = exec.verify_max_drafts();
        let verify = if verify_drafts > 0 {
            let mv = (1 + verify_drafts).min(r);
            let hist_len = cfg.sconv_l_cache - 1;
            let mut trace = Vec::with_capacity(cfg.n_visits);
            for slot in 0..cfg.n_visits {
                let p = cfg.phys_of_slot(slot);
                let kw = cfg.kv_width(p);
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
                logits_raw: Tensor::zeros(ctx, &[mv, cfg.vocab_padded], DType::F32)?,
                logits: Tensor::zeros(ctx, &[mv, cfg.vocab_unpadded], DType::F32)?,
                draws_gpu: Tensor::zeros(ctx, &[mv], DType::U32)?,
                argmax_val: Tensor::zeros(
                    ctx,
                    &[mv, crate::kernels::elementwise::ARGMAX_GROUPS],
                    DType::F32,
                )?,
                argmax_idx: Tensor::zeros(
                    ctx,
                    &[mv, crate::kernels::elementwise::ARGMAX_GROUPS],
                    DType::U32,
                )?,
                spec_meta: Tensor::zeros(ctx, &[6], DType::U32)?,
                pos_gpu: Tensor::zeros(ctx, &[1], DType::U32)?,
                step_gpu: Tensor::zeros(ctx, &[mv], DType::U32)?,
                rb_table: Tensor::zeros(ctx, &[cfg.n_visits * 4 * 6], DType::U32)?,
                rb_key: (0, 0),
                rb_kept: Tensor::zeros(ctx, &[2], DType::U32)?,
                trace,
                draft_dists: DraftDists::new(ctx, mv.saturating_sub(1).max(1))?,
                dflash2_tokens: Tensor::zeros(ctx, &[mv], DType::U32)?,
                dflash2_probs: Tensor::zeros(ctx, &[mv], DType::F32)?,
                pending: None,
                #[cfg(target_os = "linux")]
                ahead: None,
            })
        } else {
            None
        };

        let out_rows = exec.max_batch_rows().clamp(1, r);
        Ok(Self {
            max_rows: r,
            ids: Tensor::zeros(ctx, &[r], DType::U32)?,
            logits_raw: Tensor::zeros(ctx, &[out_rows, cfg.vocab_padded], DType::F32)?,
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
            ctrl_widen: if exec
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
            k_dyn: Tensor::zeros(ctx, &[r, max_nkv * cfg.sconv_l_cache], DType::F32)?,
            v_dyn: Tensor::zeros(ctx, &[r, max_nkv * cfg.sconv_l_cache], DType::F32)?,
            r_proj: Tensor::zeros(ctx, &[r, max_nh * cfg.rel_len], DType::F32)?,
            rel_table: if exec.needs_rel_table(ctx) {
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
                    gated::ATTN_SPLIT_MAX_CHUNKS,
                    gated::PARTIAL_WIDTH,
                ],
                DType::F32,
            )?,
            attn_out: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            attn_gate: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            wo_out: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ffn_normed: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            router_logits: Tensor::zeros(ctx, &[r, cfg.n_expert], DType::F32)?,
            exp_ids,
            decode_routes,
            moe_slots: exec
                .expert_cache
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r * k_exp], DType::U32))
                .transpose()?,
            moe_gu_scale_rk: exec
                .expert_cache
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r * k_exp], DType::F32))
                .transpose()?,
            moe_dn_scale_rk: exec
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
            dflash2: exec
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
                &[exec
                    .dflash2
                    .as_ref()
                    .map_or(2, |df| df.config.dequant_scratch_elems(r))],
                DType::BF16,
            )?,
            dflash2_embed_f32: Tensor::zeros(
                ctx,
                &[exec.dflash2.as_ref().map_or(1, |df| df.config.block_size * h)],
                DType::F32,
            )?,
            dflash2_pred_f32: Tensor::zeros(
                ctx,
                &[exec.dflash2.as_ref().map_or(1, |df| df.config.block_size * h)],
                DType::F32,
            )?,
            embed_staging: exec
                .tok_embd_paged
                .is_some()
                .then(|| Tensor::zeros(ctx, &[r, h], DType::F32))
                .transpose()?,
            tok_embd_paged: exec.tok_embd_paged.clone(),
            vocab: cfg.vocab_unpadded,
        })
    }

    /// Stages token IDs into `self.ids` (and their F32 rows into
    /// `self.embed_staging` when `token_embd.weight` is file-backed).
    pub(crate) fn stage_tokens(&self, tokens: &[u32]) -> Result<()> {
        ensure!(
            tokens.len() <= self.max_rows,
            "staged {} > {}",
            tokens.len(),
            self.max_rows
        );
        check_tokens(tokens, self.vocab)?;
        write_u32s(&self.ids, tokens)?;
        if let (Some(paged), Some(staging)) =
            (&self.tok_embd_paged, &self.embed_staging)
        {
            paged.fill_f32(tokens, staging)?;
        }
        Ok(())
    }
}

/// Scratch wrapper combining the shared [`UnifiedScratch`] substrate with
/// Inkling 2's op-specific activations and implementing [`rows::BatchScratch`]
/// for continuous batching through [`rows::DeviceGraph`].
pub(crate) struct Inkling2GraphBatchScratch {
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Inkling2GraphScratch,
}

impl Inkling2GraphBatchScratch {
    /// Allocates batching scratch sized for `exec`'s `prefill_rows`.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Inkling2GraphExec,
        _capacity: usize,
    ) -> Result<Self> {
        Self::new_with_rows(ctx, exec, exec.prefill_rows)
    }

    /// Allocates unified core scratch and Inkling 2 op scratch with an explicit
    /// row cap `max_rows`.
    ///
    /// Uses [`UnifiedScratch::from_parts`] so `core.next_token` keeps length 2
    /// for double-buffered pipelined decode, `core.batch_tokens` aliases
    /// `scratch.ids` with zero extra allocation, and `core.max_batch` preserves
    /// `exec.max_batch_rows()` (including `0` when batching is disabled).
    pub(crate) fn new_with_rows(
        ctx: &MetalContext,
        exec: &Inkling2GraphExec,
        max_rows: usize,
    ) -> Result<Self> {
        let scratch = Inkling2GraphScratch::new_with_rows(ctx, exec, max_rows)?;
        let vocab = exec.cfg.vocab_unpadded;
        let max_batch = exec.max_batch_rows();
        let out_rows = max_batch.clamp(1, scratch.max_rows);
        let next_token = Tensor::zeros(ctx, &[2], DType::U32)?;
        let batch_logits = Tensor::zeros(ctx, &[out_rows, vocab], DType::F32)?;
        let logits = batch_logits.view(0, &[vocab])?;
        let batch_draws = Tensor::zeros(ctx, &[out_rows], DType::U32)?;
        let sampler = SamplerScratch::new(ctx, vocab)?;
        let core = UnifiedScratch::from_parts(
            vocab,
            max_batch,
            next_token,
            logits,
            scratch.ids.clone(),
            batch_logits,
            batch_draws,
            sampler,
        );
        Ok(Self { core, scratch })
    }
}

impl rows::BatchScratch for Inkling2GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/inkling2_kv_q8.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/inkling2_memory_diet.rs"]
mod memory_diet_tests;

#[cfg(test)]
#[path = "../../../tests/unit/graph_ir/inkling2_exec.rs"]
mod route_tests;
