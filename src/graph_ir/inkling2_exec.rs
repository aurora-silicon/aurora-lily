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
use crate::experts::expert_cache::plan::{self, PrefillPolicy, SlabPlan};
use crate::experts::expert_cache::{ExpertCache, ExpertCacheBuilder, ExpertCacheStats};
use crate::experts::expert_store::GgufExpertStore;
use crate::gguf::{GgmlType, Gguf, Mapped, TensorInfo};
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
    (context + LOOKAHEAD).min(MAX_SEQ)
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
/// matrix-unit GPUs keep f16 caches. `nvfp4` is refused.
pub(crate) fn resolve_kv_format(
    ctx: &MetalContext,
    requested: KvFormat,
) -> Result<KvFormat> {
    match requested {
        KvFormat::Bf16 => Ok(KvFormat::Bf16),
        KvFormat::Q8 if ctx.matrix_units() => Ok(KvFormat::Bf16),
        KvFormat::Q8 => Ok(KvFormat::Q8),
        KvFormat::Nvfp4 => {
            bail!("--kv-cache nvfp4: Inkling 2 runs q8 or bf16 K/V caches")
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

fn view_f32(mapped: &Mapped, name: &str) -> Result<Tensor> {
    let (buf, at, info) = mapped.get(name)?;
    ensure!(info.ty == GgmlType::F32, "tensor {name} expected F32, got {:?}", info.ty);
    ensure!(at.is_multiple_of(4), "tensor {name} offset {at} not 4-byte aligned");
    let shape: Vec<usize> = info.dims.iter().rev().map(|&d| d as usize).collect();
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 4], DType::F32)?;
    whole.view(*at / 4, &shape)
}

fn copy_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let mut file = std::fs::File::open(&g.path)?;
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(info.offset))?;
    let mut raw = vec![0u8; info.bytes as usize];
    file.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; info.row_len() * info.rows()];
    crate::gguf::dequantize(info.ty, &raw, &mut out)?;
    Ok(out)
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
                2 * swa_slots * ik::kv_row_bytes(kv_format, kw)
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
        .map(|p| (2 * ik::kv_row_bytes(kv_format, cfg.kv_width(p))) as u64);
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
        gemv_chunks(&[(w, y)], x, rows, k::gemv_max_rows(w.ty), |group, xv, _, m| {
            k::gemv(ctx, pass, w, xv, group[0].1, m)
        })
    }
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
            return Ok(());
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

/// Environment variable that turns lossless F32 -> BF16 controller repacking
/// off (`0`, `off`, `false`, `no`).
const REPACK_BF16_ENV: &str = "LILY_INKLING2_REPACK_BF16";

/// Whether the environment leaves lossless F32 -> BF16 controller repacking on.
/// Unset means on.
fn repack_bf16_env_enabled() -> bool {
    !std::env::var(REPACK_BF16_ENV).ok().as_deref().map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"].iter().any(|off| v.eq_ignore_ascii_case(off))
    })
}

/// The tensor names of the four controllers (`q`, `k`, `v`, `ffn`) of a looped
/// layer as `(down, gain, forget)`, or `None` without a loop.
fn loop_ctrl_names(
    layout: LoopLayout,
) -> Option<[(&'static str, &'static str, &'static str); 4]> {
    match layout {
        LoopLayout::Mainline => Some([
            (
                "loop_q_ctrl_down.weight",
                "loop_q_ctrl_gain.weight",
                "loop_q_ctrl_forget.weight",
            ),
            (
                "loop_k_ctrl_down.weight",
                "loop_k_ctrl_gain.weight",
                "loop_k_ctrl_forget.weight",
            ),
            (
                "loop_v_ctrl_down.weight",
                "loop_v_ctrl_gain.weight",
                "loop_v_ctrl_forget.weight",
            ),
            (
                "loop_ffn_ctrl_down.weight",
                "loop_ffn_ctrl_gain.weight",
                "loop_ffn_ctrl_forget.weight",
            ),
        ]),
        LoopLayout::Unsloth => Some([
            (
                "loop_attn_down.weight",
                "loop_attn_gain.weight",
                "loop_attn_forget.weight",
            ),
            ("loop_k_down.weight", "loop_k_gain.weight", "loop_k_forget.weight"),
            ("loop_v_down.weight", "loop_v_gain.weight", "loop_v_forget.weight"),
            ("loop_mlp_down.weight", "loop_mlp_gain.weight", "loop_mlp_forget.weight"),
        ]),
        LoopLayout::None => None,
    }
}

/// The BF16 words of little-endian F32 words if every value survives the
/// conversion (low 16 bits of every word are zero).
fn f32_to_bf16_lossless(raw: &[u8]) -> Option<Vec<u8>> {
    if !raw.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for word in raw.chunks_exact(4) {
        if word[0] != 0 || word[1] != 0 {
            return None;
        }
        out.extend_from_slice(&word[2..]);
    }
    Some(out)
}

/// BF16 copies of the loop controllers that passed the lossless check, by
/// tensor name, uploaded before the GGUF is mapped so that their F32 ranges
/// stay out of the mapping.
#[derive(Default)]
struct CtrlRepack {
    weights: HashMap<String, QWeight>,
    buffers: Vec<Buffer>,
    names: HashSet<String>,
    layers: HashSet<usize>,
    kept_layers: usize,
    saved_bytes: u64,
}

impl CtrlRepack {
    fn build(ctx: &MetalContext, g: &Gguf, cfg: &Config) -> Result<Self> {
        let mut out = Self::default();
        let Some(names) = loop_ctrl_names(cfg.loop_layout) else {
            return Ok(out);
        };
        if cfg.loop_count <= 1 {
            return Ok(out);
        }
        for i in cfg.loop_start..cfg.loop_end {
            let infos = names
                .iter()
                .flat_map(|&(d, gn, fg)| [d, gn, fg])
                .map(|s| g.require(&format!("blk.{i}.{s}")))
                .collect::<Result<Vec<&TensorInfo>>>()?;
            if !infos
                .iter()
                .all(|t| t.ty == GgmlType::F32 && t.row_len().is_multiple_of(8))
            {
                continue;
            }
            let mut packed = Vec::new();
            let mut spans = Vec::with_capacity(infos.len());
            for t in &infos {
                let raw = g.read_bytes(t.offset, usize::try_from(t.bytes)?)?;
                let Some(words) = f32_to_bf16_lossless(&raw) else {
                    break;
                };
                spans.push((packed.len() / 2, *t));
                packed.extend_from_slice(&words);
            }
            if spans.len() < infos.len() {
                out.kept_layers += 1;
                continue;
            }
            let all =
                Tensor::from_bytes(ctx, &packed, &[packed.len() / 2], DType::BF16)?;
            for (at, t) in spans {
                let view = all.view(at, &[t.rows(), t.row_len()])?;
                let w = QWeight::new(view, GgmlType::Bf16, t.row_len(), t.rows())?;
                ensure!(
                    w.t.binding().1.is_multiple_of(16),
                    "repacked {} is not 16-byte aligned",
                    t.name
                );
                out.saved_bytes += t.bytes / 2;
                out.names.insert(t.name.clone());
                out.weights.insert(t.name.clone(), w);
            }
            out.buffers.push(all.shared_buffer());
            out.layers.insert(i);
        }
        Ok(out)
    }

    fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    fn layer(&self, i: usize) -> bool {
        self.layers.contains(&i)
    }

    fn take_buffers(&mut self) -> Vec<Buffer> {
        std::mem::take(&mut self.buffers)
    }

    fn take(&mut self, name: &str) -> Option<QWeight> {
        self.weights.remove(name)
    }

    /// Estimated GPU bytes saved when lossless F32 loop controllers are
    /// repacked to BF16 (`Self::build`). Used by the pre-load resident fit
    /// estimator without changing any runtime repack logic.
    fn estimate_saved_bytes(g: &Gguf, cfg: &Config) -> u64 {
        let Some(names) = loop_ctrl_names(cfg.loop_layout) else {
            return 0;
        };
        if cfg.loop_count <= 1 {
            return 0;
        }
        let mut saved = 0u64;
        for i in cfg.loop_start..cfg.loop_end {
            let mut layer_saved = 0u64;
            let mut all_f32 = true;
            for (down, gain, forget) in names {
                for suffix in [down, gain, forget] {
                    let name = format!("blk.{i}.{suffix}");
                    match g.tensor(&name) {
                        Some(t) if t.ty == GgmlType::F32 => layer_saved += t.bytes / 2,
                        _ => {
                            all_f32 = false;
                            break;
                        }
                    }
                }
                if !all_f32 {
                    break;
                }
            }
            if all_f32 {
                saved += layer_saved;
            }
        }
        saved
    }

    fn summary(&self) -> Option<String> {
        if self.names.is_empty() && self.kept_layers == 0 {
            return None;
        }
        let mut line = format!(
            "inkling2: repacked {} lossless F32 tensors to BF16 (-{:.1} MiB)",
            self.names.len(),
            self.saved_bytes as f64 / (1u64 << 20) as f64
        );
        if self.kept_layers > 0 {
            let noun =
                if self.kept_layers == 1 { "layer stays" } else { "layers stay" };
            line.push_str(&format!(
                "; {} looped {noun} F32 (not exactly BF16)",
                self.kept_layers
            ));
        }
        Some(line)
    }
}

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

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AneBudget {
    Load(Option<u64>),
    Skip,
}

#[cfg(target_os = "linux")]
struct LoadMemory {
    limit: u64,
    used: u64,
    recurrent: u64,
    checkpoints: u64,
    bytes_per_token: u64,
    streaming: Option<(u64, u64)>,
}

#[cfg(target_os = "linux")]
impl LoadMemory {
    const SCRATCH: u64 = 512 << 20;

    fn session(&self, tokens: u64) -> u64 {
        self.recurrent
            .saturating_mul(1 + self.checkpoints)
            .saturating_add(tokens.saturating_mul(self.bytes_per_token))
    }

    fn ane_budget(&self, auto: bool) -> AneBudget {
        let min_slab = self.streaming.map_or(0, |(_, slab)| slab);
        let spare = self.limit.saturating_sub(
            self.used
                .saturating_add(self.session(512))
                .saturating_add(Self::SCRATCH)
                .saturating_add(min_slab),
        );
        let budget = if self.streaming.is_some() {
            (spare / 3).min(1536 << 20)
        } else {
            (spare / 2).min(2048 << 20)
        };
        let Some((experts, _)) = self.streaming.filter(|_| auto) else {
            return AneBudget::Load(Some(budget));
        };
        let room = self.limit.saturating_sub(
            self.used.saturating_add(self.session(4096)).saturating_add(Self::SCRATCH),
        );
        let resident_floor = experts.saturating_mul(3).div_ceil(4);
        match room.checked_sub(resident_floor) {
            Some(above) if above > 0 => AneBudget::Load(Some(budget.min(above))),
            _ => AneBudget::Skip,
        }
    }
}

/// The `sconv_rollback` table for `slots` and their verify `trace`: per
/// short-conv history, the GPU addresses of its trace and of the history, and
/// its width.
fn rollback_table(slots: &[SlotCache], trace: &[[Tensor; 4]]) -> Vec<u64> {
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

/// Restore every short-conv history of `slots` to the `hist_len` rows of their
/// verify `trace` from row `kept - 1` on, on the CPU.
fn host_rollback(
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
            host_copy(&window, dst, width * hist_len * 4);
        }
    }
    Ok(())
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
    /// The controllers are BF16 repacked losslessly from F32: the BF16 kernels
    /// sum in the F32 kernels' order, and runs those kernels do not take widen
    /// the weights back to F32 first.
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

/// Quantizes a BF16 `[rows, cols]` row-major weight matrix into a compact
/// `GgmlType::Q4_0` GPU `QWeight` (18 bytes per 32 values) for speculative
/// drafting. Verification always runs against exact `output`.
fn quantize_bf16_to_q4_0(ctx: &MetalContext, w: &QWeight) -> Result<(QWeight, Buffer)> {
    ensure!(
        w.ty == GgmlType::Bf16,
        "quantize_bf16_to_q4_0 expects Bf16, got {:?}",
        w.ty
    );
    ensure!(w.cols.is_multiple_of(32), "Q4_0 cols {} not multiple of 32", w.cols);
    let src_len = w.rows * w.row_bytes;
    // SAFETY: `w.t` is host-visible unified/mapped memory and the GPU is idle during load.
    let src = unsafe { std::slice::from_raw_parts(w.t.contents_ptr(), src_len) };
    let src_row_bytes = w.row_bytes;
    let blocks_per_row = w.cols / 32;
    let out_row_bytes = blocks_per_row * 18;
    let mut out = vec![0u8; w.rows * out_row_bytes];
    out.par_chunks_exact_mut(out_row_bytes).enumerate().for_each(|(r, dst_row)| {
        let s_row = &src[r * src_row_bytes..(r + 1) * src_row_bytes];
        for b in 0..blocks_per_row {
            let mut vals = [0.0f32; 32];
            let mut max_abs = 0.0f32;
            let mut max_signed = 0.0f32;
            let base = b * 64;
            for j in 0..32 {
                let bits =
                    u16::from_le_bytes([s_row[base + 2 * j], s_row[base + 2 * j + 1]]);
                let v = bf16::from_bits(bits).to_f32();
                vals[j] = v;
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                    max_signed = v;
                }
            }
            // Match ggml quantize_row_q4_0_ref: d = max_signed / -8.0.
            let d = max_signed / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let dst = &mut dst_row[b * 18..(b + 1) * 18];
            let d_bytes = f16::from_f32(d).to_le_bytes();
            dst[0] = d_bytes[0];
            dst[1] = d_bytes[1];
            for j in 0..16 {
                let lo = ((vals[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                let hi = ((vals[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                dst[2 + j] = lo | (hi << 4);
            }
        }
    });
    let buf = ctx.new_buffer_with_bytes(&out)?;
    let t = Tensor::from_buffer(buf.clone(), &[out.len()], DType::I8)?;
    Ok((QWeight::new(t, GgmlType::Q4_0, w.cols, w.rows)?, buf))
}

/// Quantizes a BF16 `[rows, cols]` row-major weight matrix into
/// `GgmlType::Q8_0` (34 bytes per 32 values) for single-pass wide (`m=1..=8`)
/// DFlash2 / DSpark draft LM head projection. Verification always uses exact
/// `output`.
fn quantize_bf16_to_q8_0(ctx: &MetalContext, w: &QWeight) -> Result<(QWeight, Buffer)> {
    ensure!(
        w.ty == GgmlType::Bf16,
        "quantize_bf16_to_q8_0 expects Bf16, got {:?}",
        w.ty
    );
    ensure!(
        w.row_bytes == w.cols * 2,
        "quantize_bf16_to_q8_0 expects contiguous BF16 rows"
    );
    // SAFETY: `w.t` is host-visible unified/mapped memory and the GPU is idle during load.
    let src =
        unsafe { std::slice::from_raw_parts(w.t.contents_ptr(), w.rows * w.row_bytes) };
    let out = crate::dflash2::quantize_bf16_to_q8_0(src, w.rows, w.cols);
    let buf = ctx.new_buffer_with_bytes(&out)?;
    let t = Tensor::from_buffer(buf.clone(), &[out.len()], DType::I8)?;
    Ok((QWeight::new(t, GgmlType::Q8_0, w.cols, w.rows)?, buf))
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

/// Coalesced zero-copy read-only mmap window size for safetensors loading.
const ST_REGION_BYTES: u64 = 1 << 30;

/// Zero-copy read-only mmap view over selected tensors in a safetensors
/// [`Checkpoint`].
struct StMapped {
    tensors: HashMap<String, (Buffer, usize, usize)>,
    buffers: Vec<Buffer>,
}

impl StMapped {
    fn map_names(
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        names: &[String],
    ) -> Result<Self> {
        let mut by_shard: HashMap<PathBuf, Vec<(String, u64, usize)>> = HashMap::new();
        for name in names {
            let meta = ckpt
                .meta(name)
                .with_context(|| format!("safetensors missing tensor {name}"))?;
            by_shard.entry(meta.shard().to_path_buf()).or_default().push((
                name.clone(),
                meta.start(),
                meta.byte_len(),
            ));
        }

        let mut tensors = HashMap::with_capacity(names.len());
        let mut buffers = Vec::new();
        for (shard, mut list) in by_shard {
            list.sort_by_key(|(_, start, _)| *start);
            let mut i = 0;
            while i < list.len() {
                let start = list[i].1;
                let mut end = start + list[i].2 as u64;
                let mut j = i + 1;
                while j < list.len()
                    && list[j].1 + list[j].2 as u64 - start <= ST_REGION_BYTES
                {
                    end = end.max(list[j].1 + list[j].2 as u64);
                    j += 1;
                }
                let (buf, inner) = ctx
                    .new_buffer_mapped(&shard, start, usize::try_from(end - start)?)
                    .with_context(|| {
                        format!(
                            "mapping {} bytes at {start} from {}",
                            end - start,
                            shard.display()
                        )
                    })?;
                for (name, t_start, t_len) in &list[i..j] {
                    let at = inner + usize::try_from(*t_start - start)?;
                    tensors.insert(name.clone(), (buf.clone(), at, *t_len));
                }
                buffers.push(buf);
                i = j;
            }
        }
        Ok(Self { tensors, buffers })
    }

    fn bf16_qweight(&self, name: &str, cols: usize, rows: usize) -> Result<QWeight> {
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        let expected = rows * GgmlType::Bf16.row_bytes(cols)?;
        ensure!(
            *len == expected,
            "tensor {name} is {len} bytes, expected {expected} ({rows}x{cols} BF16)"
        );
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at, &[*len])?;
        QWeight::new(view, GgmlType::Bf16, cols, rows)
    }

    fn f32_qweight(&self, name: &str, cols: usize, rows: usize) -> Result<QWeight> {
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        let expected = rows * GgmlType::F32.row_bytes(cols)?;
        ensure!(
            *len == expected,
            "tensor {name} is {len} bytes, expected {expected} ({rows}x{cols} F32)"
        );
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at, &[*len])?;
        QWeight::new(view, GgmlType::F32, cols, rows)
    }

    fn qweight_slice(
        &self,
        name: &str,
        ty: GgmlType,
        start_row: usize,
        rows: usize,
        cols: usize,
        total_rows: usize,
    ) -> Result<QWeight> {
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        let row_bytes = ty.row_bytes(cols)?;
        let expected = total_rows * row_bytes;
        ensure!(
            *len == expected,
            "tensor {name} is {len} bytes, expected {expected} ({total_rows}x{cols} {ty:?})"
        );
        ensure!(
            start_row + rows <= total_rows,
            "tensor {name} slice {start_row}..{} exceeds {total_rows}",
            start_row + rows
        );
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at + start_row * row_bytes, &[rows * row_bytes])?;
        QWeight::new(view, ty, cols, rows)
    }

    fn typed_tensor(
        &mut self,
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        name: &str,
        dtype: DType,
        shape: &[usize],
        align: usize,
    ) -> Result<Tensor> {
        let elem = dtype.size();
        let expected_bytes = shape
            .iter()
            .product::<usize>()
            .checked_mul(elem)
            .with_context(|| format!("tensor {name} byte size overflow"))?;
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        ensure!(
            *len == expected_bytes,
            "tensor {name} is {len} bytes, expected {expected_bytes} ({shape:?} {dtype:?})"
        );
        if at.is_multiple_of(align) {
            let total_elems = buf.length() / elem;
            let base = at / elem;
            if at.is_multiple_of(elem) && base + expected_bytes / elem <= total_elems {
                let whole = Tensor::from_buffer(buf.clone(), &[total_elems], dtype)?;
                return whole.view(base, shape);
            }
        }
        // Fallback when the safetensors header places the tensor at an unaligned offset.
        let raw = ckpt.read(name)?;
        ensure!(raw.len() == expected_bytes, "tensor {name} read len mismatch");
        let aligned_buf = ctx.new_buffer_with_bytes(&raw)?;
        self.buffers.push(aligned_buf.clone());
        Tensor::from_buffer(aligned_buf, shape, dtype)
    }

    fn bf16_or_f16_tensor(
        &mut self,
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        name: &str,
        shape: &[usize],
    ) -> Result<Tensor> {
        let meta = ckpt
            .meta(name)
            .with_context(|| format!("safetensors missing tensor {name}"))?;
        ensure!(
            meta.shape == shape,
            "tensor {name} has shape {:?}, expected {shape:?}",
            meta.shape
        );
        match meta.dtype {
            SafetensorsDType::BF16 => {
                self.typed_tensor(ctx, ckpt, name, DType::BF16, shape, 2)
            }
            SafetensorsDType::F16 => {
                let mut raw = ckpt.read(name)?;
                f16_bytes_to_bf16_in_place(&mut raw);
                let buf = ctx.new_buffer_with_bytes(&raw)?;
                self.buffers.push(buf.clone());
                Tensor::from_buffer(buf, shape, DType::BF16)
            }
            ref other => {
                bail!("tensor {name} has dtype {other:?}, expected BF16 or F16")
            }
        }
    }

    fn mlx_quant_weights(
        &mut self,
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        prefix: &str,
        cols: usize,
        rows: usize,
        spec: &QuantSpec,
    ) -> Result<QuantWeights> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        match spec.mode.as_str() {
            "affine" => {
                let b_name = format!("{prefix}.biases");
                ensure!(
                    cols.is_multiple_of(32) && cols.is_multiple_of(spec.group_size),
                    "{prefix}: cols={cols} incompatible with MLX affine bits={} gs={}",
                    spec.bits,
                    spec.group_size
                );
                let words = (cols / 32) * spec.bits;
                let groups = cols / spec.group_size;
                expect_meta(ckpt, &w_name, SafetensorsDType::U32, &[rows, words])?;
                let codes = self.typed_tensor(
                    ctx,
                    ckpt,
                    &w_name,
                    DType::U32,
                    &[rows, words],
                    4,
                )?;
                let scales =
                    self.bf16_or_f16_tensor(ctx, ckpt, &s_name, &[rows, groups])?;
                let biases =
                    self.bf16_or_f16_tensor(ctx, ckpt, &b_name, &[rows, groups])?;
                Ok(QuantWeights {
                    codes,
                    scales,
                    biases,
                    group_size: spec.group_size,
                    bits: spec.bits,
                })
            }
            "mxfp8" => {
                ensure!(
                    cols.is_multiple_of(32),
                    "{prefix}: cols={cols} not multiple of 32 for MXFP8"
                );
                let w_meta = ckpt
                    .meta(&w_name)
                    .with_context(|| format!("safetensors missing tensor {w_name}"))?;
                let codes = match w_meta.dtype {
                    SafetensorsDType::U32 => {
                        let words = cols / 4;
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U32,
                            &[rows, words],
                        )?;
                        self.typed_tensor(
                            ctx,
                            ckpt,
                            &w_name,
                            DType::U32,
                            &[rows, words],
                            4,
                        )?
                    }
                    SafetensorsDType::F8E4M3 | SafetensorsDType::U8 => {
                        ensure!(
                            w_meta.shape == [rows, cols],
                            "tensor {w_name} has shape {:?}, expected [{rows}, {cols}]",
                            w_meta.shape
                        );
                        self.typed_tensor(
                            ctx,
                            ckpt,
                            &w_name,
                            DType::I8,
                            &[rows, cols],
                            4,
                        )?
                    }
                    ref other => {
                        bail!("unsupported MXFP8 weight dtype {other:?} for {w_name}")
                    }
                };
                let groups = cols / 32;
                expect_meta(ckpt, &s_name, SafetensorsDType::U8, &[rows, groups])?;
                let scales = self.typed_tensor(
                    ctx,
                    ckpt,
                    &s_name,
                    DType::I8,
                    &[rows, groups],
                    1,
                )?;
                let biases = codes.view(0, &[0])?;
                Ok(QuantWeights { codes, scales, biases, group_size: 32, bits: 8 })
            }
            other => bail!(
                "{prefix}: unsupported dense MLX quantization mode {other:?} (dense nvfp4 is not yet supported by mlx_f32)"
            ),
        }
    }

    fn push_buffer(&mut self, buf: Buffer) {
        self.buffers.push(buf);
    }

    fn into_mapped(self) -> Mapped {
        Mapped::from_buffers(self.buffers)
    }
}

/// Reads an F32, BF16, or F16 tensor from `ckpt` into a `Vec<f32>`.
fn read_f32_vec(ckpt: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    let meta = ckpt
        .meta(name)
        .with_context(|| format!("safetensors missing tensor {name}"))?;
    let raw = ckpt.read(name)?;
    match meta.dtype {
        SafetensorsDType::F32 => {
            ensure!(raw.len().is_multiple_of(4), "{name} byte len not multiple of 4");
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &c in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
            Ok(out)
        }
        SafetensorsDType::BF16 => {
            ensure!(raw.len().is_multiple_of(2), "{name} byte len not multiple of 2");
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(bf16::from_le_bytes(c).to_f32());
            }
            Ok(out)
        }
        SafetensorsDType::F16 => {
            ensure!(raw.len().is_multiple_of(2), "{name} byte len not multiple of 2");
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(f16::from_le_bytes(c).to_f32());
            }
            Ok(out)
        }
        ref other => bail!("tensor {name} has dtype {other:?}, expected F32/BF16/F16"),
    }
}

fn load_f32_gpu(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Tensor> {
    let v = read_f32_vec(ckpt, name)?;
    let expected: usize = shape.iter().product();
    ensure!(
        v.len() == expected,
        "tensor {name} has {} elements, expected {expected} ({shape:?})",
        v.len()
    );
    Tensor::from_f32(ctx, &v, shape)
}

fn expect_meta<'a>(
    ckpt: &'a Checkpoint,
    name: &str,
    dtype: SafetensorsDType,
    shape: &[usize],
) -> Result<&'a TensorMeta> {
    let meta = ckpt
        .meta(name)
        .with_context(|| format!("safetensors missing tensor {name}"))?;
    ensure!(
        meta.dtype == dtype,
        "tensor {name} has dtype {:?}, expected {dtype:?}",
        meta.dtype
    );
    ensure!(
        meta.shape == shape,
        "tensor {name} has shape {:?}, expected {shape:?}",
        meta.shape
    );
    Ok(meta)
}

fn load_tm_expert_pair(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    prefix: &str,
    n_expert: usize,
    n_rows: usize,
    cols: usize,
    deinterleave_gu: bool,
) -> Result<(QWeight, Option<Tensor>, Buffer)> {
    let w_name = format!("{prefix}_weight");
    let s_name = format!("{prefix}_weight_scale");
    let meta = ckpt
        .meta(&w_name)
        .with_context(|| format!("safetensors missing expert tensor {w_name}"))?;

    match meta.dtype {
        SafetensorsDType::U8 => {
            expect_meta(
                ckpt,
                &w_name,
                SafetensorsDType::U8,
                &[n_expert, n_rows, cols / 2],
            )?;
            expect_meta(
                ckpt,
                &s_name,
                SafetensorsDType::F8E4M3,
                &[n_expert, n_rows, cols / 16],
            )?;
            let w_u8 = ckpt.read(&w_name)?;
            let s_fp8 = ckpt.read(&s_name)?;
            let packed = repack_nvfp4_experts(
                &w_u8,
                &s_fp8,
                n_expert,
                n_rows,
                cols,
                deinterleave_gu,
            )?;
            let buf = ctx.new_buffer_with_bytes(&packed)?;
            let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
            let qw = QWeight::new(t, GgmlType::Nvfp4, cols, n_expert * n_rows)?;

            let amax_name = format!("{prefix}_weight_amax");
            let denom_name = format!("{prefix}_weight_outer_scale_denominator");
            let amax = read_f32_vec(ckpt, &amax_name)?;
            let denom = read_f32_vec(ckpt, &denom_name)?;
            let scales = compute_nvfp4_outer_scales(
                &amax,
                &denom,
                n_expert,
                &amax_name,
                &denom_name,
            )?;
            let scale_t = Tensor::from_f32(ctx, &scales, &[n_expert])?;
            Ok((qw, Some(scale_t), buf))
        }
        SafetensorsDType::F8E4M3 => {
            expect_meta(
                ckpt,
                &w_name,
                SafetensorsDType::F8E4M3,
                &[n_expert, n_rows, cols],
            )?;
            expect_meta(
                ckpt,
                &s_name,
                SafetensorsDType::U8,
                &[n_expert, n_rows, cols / 32],
            )?;
            let w_fp8 = ckpt.read(&w_name)?;
            let s_u8 = ckpt.read(&s_name)?;
            let packed = repack_mxfp8_to_q8_0_experts(
                &w_fp8,
                &s_u8,
                n_expert,
                n_rows,
                cols,
                deinterleave_gu,
            )?;
            let buf = ctx.new_buffer_with_bytes(&packed)?;
            let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
            let qw = QWeight::new(t, GgmlType::Q8_0, cols, n_expert * n_rows)?;
            Ok((qw, None, buf))
        }
        ref other => bail!("unsupported expert dtype {other:?} for {w_name}"),
    }
}

/// Resolves the quantization descriptor for a dense or expert module prefix.
/// Returns `Ok(None)` when no `.scales` tensor exists (unquantized).
fn resolve_quant_spec(
    ckpt: &Checkpoint,
    qmap: &QuantMap,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<QuantSpec>> {
    let s_name = format!("{prefix}.scales");
    let Some(s_meta) = ckpt.meta(&s_name) else {
        return Ok(None);
    };
    if let Some(spec) = qmap.for_module(prefix) {
        return Ok(Some(spec.clone()));
    }
    let w_name = format!("{prefix}.weight");
    let w_meta = ckpt.meta(&w_name).with_context(|| {
        format!("missing weight tensor {w_name} alongside {s_name}")
    })?;
    let s_last = *s_meta.shape.last().context("empty scales shape")?;
    let w_last = *w_meta.shape.last().context("empty weight shape")?;
    ensure!(
        s_last > 0 && cols.is_multiple_of(s_last),
        "{prefix}: cols={cols} not divisible by scales width {s_last}"
    );
    let gs = cols / s_last;
    match s_meta.dtype {
        SafetensorsDType::BF16 | SafetensorsDType::F16 => {
            ensure!(
                w_meta.dtype == SafetensorsDType::U32,
                "{prefix}: BF16/F16 scales expect U32 codes, got {:?}",
                w_meta.dtype
            );
            let bits = (w_last * 32) / cols;
            ensure!(
                matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
                    && matches!(gs, 32 | 64 | 128)
                    && w_last * 32 == cols * bits,
                "{prefix}: cannot infer affine quantization from shape {rows}x{cols} weight={:?} scales={:?}",
                w_meta.shape,
                s_meta.shape
            );
            Ok(Some(QuantSpec { bits, group_size: gs, mode: "affine".to_string() }))
        }
        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => match gs {
            16 => Ok(Some(QuantSpec {
                bits: 4,
                group_size: 16,
                mode: "nvfp4".to_string(),
            })),
            32 => Ok(Some(QuantSpec {
                bits: 8,
                group_size: 32,
                mode: "mxfp8".to_string(),
            })),
            _ => bail!("{prefix}: unsupported byte-scale group_size={gs}"),
        },
        ref other => bail!("{prefix}: unsupported scales dtype {other:?}"),
    }
}

fn push_dense_names(ckpt: &Checkpoint, prefix: &str, out: &mut Vec<String>) {
    out.push(format!("{prefix}.weight"));
    if ckpt.meta(&format!("{prefix}.scales")).is_some() {
        out.push(format!("{prefix}.scales"));
    }
    if ckpt.meta(&format!("{prefix}.biases")).is_some() {
        out.push(format!("{prefix}.biases"));
    }
}

fn load_omlx_dense(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    qmap: &QuantMap,
    st: &mut StMapped,
    prefix: &str,
    cols: usize,
    rows: usize,
) -> Result<QWeight> {
    if let Some(spec) = resolve_quant_spec(ckpt, qmap, prefix, rows, cols)? {
        let qw = st.mlx_quant_weights(ctx, ckpt, prefix, cols, rows, &spec)?;
        return QWeight::from_mlx(qw);
    }
    let w_name = format!("{prefix}.weight");
    let meta =
        ckpt.meta(&w_name).with_context(|| format!("missing tensor {w_name}"))?;
    match meta.dtype {
        SafetensorsDType::BF16 => st.bf16_qweight(&w_name, cols, rows),
        SafetensorsDType::F16 => {
            let t = st.bf16_or_f16_tensor(ctx, ckpt, &w_name, &[rows, cols])?;
            QWeight::new(t, GgmlType::Bf16, cols, rows)
        }
        SafetensorsDType::F32 => st.f32_qweight(&w_name, cols, rows),
        ref other => bail!("unsupported dense dtype {other:?} for {w_name}"),
    }
}

/// Zero-copy fused dense projection (`in_proj`, `q_proj`, `k_proj`, `v_proj`)
/// supporting row slicing without copying weight bytes.
enum DenseOrMlx {
    Mlx(QuantWeights),
    Plain { name: String, ty: GgmlType, total_rows: usize, cols: usize },
    OwnedBf16 { tensor: Tensor, total_rows: usize, cols: usize },
}

impl DenseOrMlx {
    fn open(
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        qmap: &QuantMap,
        st: &mut StMapped,
        prefix: &str,
        cols: usize,
        total_rows: usize,
    ) -> Result<Self> {
        if let Some(spec) = resolve_quant_spec(ckpt, qmap, prefix, total_rows, cols)? {
            let qw =
                st.mlx_quant_weights(ctx, ckpt, prefix, cols, total_rows, &spec)?;
            return Ok(Self::Mlx(qw));
        }
        let name = format!("{prefix}.weight");
        let meta =
            ckpt.meta(&name).with_context(|| format!("missing tensor {name}"))?;
        match meta.dtype {
            SafetensorsDType::BF16 => {
                Ok(Self::Plain { name, ty: GgmlType::Bf16, total_rows, cols })
            }
            SafetensorsDType::F32 => {
                Ok(Self::Plain { name, ty: GgmlType::F32, total_rows, cols })
            }
            SafetensorsDType::F16 => {
                let tensor =
                    st.bf16_or_f16_tensor(ctx, ckpt, &name, &[total_rows, cols])?;
                Ok(Self::OwnedBf16 { tensor, total_rows, cols })
            }
            ref other => bail!("unsupported fused dense dtype {other:?} for {name}"),
        }
    }

    fn slice(&self, st: &StMapped, start_row: usize, rows: usize) -> Result<QWeight> {
        match self {
            Self::Mlx(qw) => QWeight::from_mlx(qw.view_rows(start_row, rows)?),
            Self::Plain { name, ty, total_rows, cols } => {
                st.qweight_slice(name, *ty, start_row, rows, *cols, *total_rows)
            }
            Self::OwnedBf16 { tensor, total_rows, cols } => {
                ensure!(
                    start_row + rows <= *total_rows,
                    "fused BF16 slice {start_row}..{} exceeds {total_rows}",
                    start_row + rows
                );
                let view = tensor.view(start_row * cols, &[rows, *cols])?;
                QWeight::new(view, GgmlType::Bf16, *cols, rows)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_omlx_expert_pair(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    qmap: &QuantMap,
    prefix: &str,
    n_expert: usize,
    n_rows: usize,
    cols: usize,
    deinterleave_gu: bool,
) -> Result<(QWeight, Option<Tensor>, Buffer)> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");
    if let Some(spec) = resolve_quant_spec(ckpt, qmap, prefix, n_expert * n_rows, cols)?
    {
        match spec.mode.as_str() {
            "nvfp4" => {
                let w_meta = ckpt
                    .meta(&w_name)
                    .with_context(|| format!("missing expert tensor {w_name}"))?;
                match w_meta.dtype {
                    SafetensorsDType::U32 => {
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U32,
                            &[n_expert, n_rows, cols / 8],
                        )?;
                    }
                    SafetensorsDType::U8 => {
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U8,
                            &[n_expert, n_rows, cols / 2],
                        )?;
                    }
                    ref other => {
                        bail!("unsupported NVFP4 weight dtype {other:?} for {w_name}")
                    }
                }
                let s_meta = ckpt
                    .meta(&s_name)
                    .with_context(|| format!("missing expert scale {s_name}"))?;
                ensure!(
                    matches!(
                        s_meta.dtype,
                        SafetensorsDType::U8 | SafetensorsDType::F8E4M3
                    ),
                    "tensor {s_name} has dtype {:?}, expected U8/F8_E4M3",
                    s_meta.dtype
                );
                ensure!(
                    s_meta.shape == [n_expert, n_rows, cols / 16],
                    "tensor {s_name} has shape {:?}, expected [{n_expert}, {n_rows}, {}]",
                    s_meta.shape,
                    cols / 16
                );
                // oMLX sometimes emits an empty or zero-filled dummy `.biases` tensor on NVFP4.
                if ckpt.meta(&b_name).is_some() {
                    let b_raw = ckpt.read(&b_name)?;
                    ensure!(
                        b_raw.iter().all(|&b| b == 0),
                        "NVFP4 expert tensor {b_name} contains non-zero bias values"
                    );
                }
                let w_raw = ckpt.read(&w_name)?;
                let s_raw = ckpt.read(&s_name)?;
                let packed = repack_nvfp4_experts(
                    &w_raw,
                    &s_raw,
                    n_expert,
                    n_rows,
                    cols,
                    deinterleave_gu,
                )?;
                let buf = ctx.new_buffer_with_bytes(&packed)?;
                let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
                let qw = QWeight::new(t, GgmlType::Nvfp4, cols, n_expert * n_rows)?;

                let gs_name = format!("{prefix}.global_scale");
                let denom_name = format!("{prefix}_weight_outer_scale_denominator");
                let scale_t = if ckpt.meta(&gs_name).is_some() {
                    let mut gs = read_f32_vec(ckpt, &gs_name)?;
                    if gs.len() == 1 {
                        gs = vec![gs[0]; n_expert];
                    }
                    let denom = if ckpt.meta(&denom_name).is_some() {
                        read_f32_vec(ckpt, &denom_name)?
                    } else {
                        vec![NVFP4_OUTER_SCALE_DENOM]
                    };
                    let scales = compute_nvfp4_outer_scales(
                        &gs,
                        &denom,
                        n_expert,
                        &gs_name,
                        &denom_name,
                    )?;
                    Some(Tensor::from_f32(ctx, &scales, &[n_expert])?)
                } else {
                    None
                };
                Ok((qw, scale_t, buf))
            }
            "affine" => {
                let words = (cols / 32) * spec.bits;
                let groups = cols / spec.group_size;
                expect_meta(
                    ckpt,
                    &w_name,
                    SafetensorsDType::U32,
                    &[n_expert, n_rows, words],
                )?;
                let sm = ckpt
                    .meta(&s_name)
                    .with_context(|| format!("missing expert scale {s_name}"))?;
                let bm = ckpt
                    .meta(&b_name)
                    .with_context(|| format!("missing expert bias {b_name}"))?;
                ensure!(
                    matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                        && sm.shape == [n_expert, n_rows, groups],
                    "tensor {s_name} has dtype {:?} shape {:?}, expected BF16/F16 [{n_expert}, {n_rows}, {groups}]",
                    sm.dtype,
                    sm.shape
                );
                ensure!(
                    matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                        && bm.shape == [n_expert, n_rows, groups],
                    "tensor {b_name} has dtype {:?} shape {:?}, expected BF16/F16 [{n_expert}, {n_rows}, {groups}]",
                    bm.dtype,
                    bm.shape
                );
                let w_raw = ckpt.read(&w_name)?;
                let mut s_raw = ckpt.read(&s_name)?;
                if sm.dtype == SafetensorsDType::F16 {
                    f16_bytes_to_bf16_in_place(&mut s_raw);
                }
                let mut b_raw = ckpt.read(&b_name)?;
                if bm.dtype == SafetensorsDType::F16 {
                    f16_bytes_to_bf16_in_place(&mut b_raw);
                }
                let packed = repack_mlx_affine_to_q8_0_experts(
                    &w_raw,
                    &s_raw,
                    &b_raw,
                    n_expert,
                    n_rows,
                    cols,
                    spec.bits,
                    spec.group_size,
                    deinterleave_gu,
                )?;
                let buf = ctx.new_buffer_with_bytes(&packed)?;
                let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
                let qw = QWeight::new(t, GgmlType::Q8_0, cols, n_expert * n_rows)?;
                Ok((qw, None, buf))
            }
            "mxfp8" => {
                let w_meta = ckpt
                    .meta(&w_name)
                    .with_context(|| format!("missing expert tensor {w_name}"))?;
                match w_meta.dtype {
                    SafetensorsDType::U32 => {
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U32,
                            &[n_expert, n_rows, cols / 4],
                        )?;
                    }
                    SafetensorsDType::F8E4M3 | SafetensorsDType::U8 => {
                        ensure!(
                            w_meta.shape == [n_expert, n_rows, cols],
                            "tensor {w_name} has shape {:?}, expected [{n_expert}, {n_rows}, {cols}]",
                            w_meta.shape
                        );
                    }
                    ref other => {
                        bail!("unsupported MXFP8 expert dtype {other:?} for {w_name}")
                    }
                }
                expect_meta(
                    ckpt,
                    &s_name,
                    SafetensorsDType::U8,
                    &[n_expert, n_rows, cols / 32],
                )?;
                let w_raw = ckpt.read(&w_name)?;
                let s_raw = ckpt.read(&s_name)?;
                let packed = repack_mxfp8_to_q8_0_experts(
                    &w_raw,
                    &s_raw,
                    n_expert,
                    n_rows,
                    cols,
                    deinterleave_gu,
                )?;
                let buf = ctx.new_buffer_with_bytes(&packed)?;
                let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
                let qw = QWeight::new(t, GgmlType::Q8_0, cols, n_expert * n_rows)?;
                Ok((qw, None, buf))
            }
            other => {
                bail!("unsupported expert quantization mode {other:?} for {prefix}")
            }
        }
    } else {
        // Unquantized BF16/F16/F32 experts (de-interleave gate/up if needed).
        let meta = ckpt
            .meta(&w_name)
            .with_context(|| format!("missing expert tensor {w_name}"))?;
        let (ty, elem_bytes, is_f16) = match meta.dtype {
            SafetensorsDType::BF16 => (GgmlType::Bf16, 2usize, false),
            SafetensorsDType::F16 => (GgmlType::Bf16, 2usize, true),
            SafetensorsDType::F32 => (GgmlType::F32, 4usize, false),
            ref other => {
                bail!("unsupported unquantized expert dtype {other:?} for {w_name}")
            }
        };
        ensure!(
            meta.shape == [n_expert, n_rows, cols],
            "tensor {w_name} has shape {:?}, expected [{n_expert}, {n_rows}, {cols}]",
            meta.shape
        );
        let mut raw = ckpt.read(&w_name)?;
        if is_f16 {
            f16_bytes_to_bf16_in_place(&mut raw);
        }
        let row_bytes = cols * elem_bytes;
        let data = if deinterleave_gu {
            let mut out = vec![0u8; raw.len()];
            let half = n_rows / 2;
            for e in 0..n_expert {
                for out_r in 0..n_rows {
                    let src_r =
                        if out_r < half { 2 * out_r } else { 2 * (out_r - half) + 1 };
                    let s0 = (e * n_rows + src_r) * row_bytes;
                    let d0 = (e * n_rows + out_r) * row_bytes;
                    out[d0..d0 + row_bytes].copy_from_slice(&raw[s0..s0 + row_bytes]);
                }
            }
            out
        } else {
            raw
        };
        let buf = ctx.new_buffer_with_bytes(&data)?;
        let t = Tensor::from_buffer(buf.clone(), &[data.len()], DType::I8)?;
        let qw = QWeight::new(t, ty, cols, n_expert * n_rows)?;
        Ok((qw, None, buf))
    }
}

fn validate_spec_dims(spec: &ModelGraphSpec, cfg: &Config) -> Result<()> {
    ensure!(
        spec.arch_family == ARCH_LOOP || spec.arch_family == ARCH_PLAIN,
        "Inkling2GraphExec expected arch_family {ARCH_LOOP:?} or {ARCH_PLAIN:?}, got {:?}",
        spec.arch_family
    );
    ensure!(
        spec.dims.hidden_size == cfg.hidden,
        "spec hidden_size {} does not match checkpoint {}",
        spec.dims.hidden_size,
        cfg.hidden
    );
    ensure!(
        spec.dims.vocab_size == cfg.vocab_padded
            || spec.dims.vocab_size == cfg.vocab_unpadded,
        "spec vocab_size {} does not match checkpoint ({}/{})",
        spec.dims.vocab_size,
        cfg.vocab_unpadded,
        cfg.vocab_padded
    );
    ensure!(
        spec.dims.num_layers == cfg.n_phys || spec.dims.num_layers == cfg.n_visits,
        "spec num_layers {} does not match checkpoint (n_phys={}, n_visits={})",
        spec.dims.num_layers,
        cfg.n_phys,
        cfg.n_visits
    );
    Ok(())
}

/// Returns whether `name` identifies a routed MoE expert weight tensor that
/// can be excluded from the GPU mapping when SSD expert streaming is active.
fn is_routed_expert_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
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
        && ik::attention_m8_split_supported(ctx)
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

fn resolve_dflash2_dir(options: &LoadOptions) -> Result<Option<PathBuf>> {
    let dir = if options.mtp_drafts > 0 {
        options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
    } else {
        None
    };
    #[cfg(not(target_os = "linux"))]
    if dir.is_some() {
        bail!("--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only");
    }
    Ok(dir)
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
    live_rec + snap_rec * checkpoints as u64 + capacity as u64 * (per_tok + resize)
}

/// Discovers an `inkling2v` mmproj GGUF inside `model_path` (when it is a
/// checkpoint directory) or beside `model_path`.
fn find_vision_path(model_path: &Path, text_hidden: usize) -> Result<Option<PathBuf>> {
    if model_path.is_dir()
        && let Some(found) =
            find_vision_beside(&model_path.join("config.json"), text_hidden)?
    {
        return Ok(Some(found));
    }
    find_vision_beside(model_path, text_hidden)
}

/// Resolves the optional `inkling2v` vision `mmproj` path, rejecting
/// `--mmproj` paired with `--vision off` upfront.
fn resolve_mmproj_path(
    model_path: &Path,
    text_hidden: usize,
    options: &LoadOptions,
) -> Result<Option<PathBuf>> {
    ensure!(
        options.mmproj.is_none() || options.vision != VisionMode::Off,
        "--mmproj cannot be combined with --vision off"
    );
    if options.vision == VisionMode::Off {
        return Ok(None);
    }
    if let Some(mmproj) = &options.mmproj {
        Ok(Some(mmproj.clone()))
    } else {
        find_vision_path(model_path, text_hidden)
    }
}

/// Repacks unpacked oMLX F32 loop controllers (`4 x [down, gain, forget]`)
/// into a single lossless BF16 GPU buffer per layer when every word has zero
/// low 16 bits and the GPU lacks matrix units. Returns `Some(buffer)` and the
/// bytes saved when the layer was repacked.
fn pack_omlx_loop_core(
    ctx: &MetalContext,
    msg_query: Tensor,
    h: usize,
    rank: usize,
    down_raw: &[f32],
    gf_raw: &[f32],
    allow_repack: bool,
) -> Result<(LoopCoreW, Option<Buffer>, u64)> {
    let mut f32_mats: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(12);
    for m in 0..4 {
        // `loop_down[m, half, i, r]` -> `[r, half * h + i]`.
        let mut down = vec![0.0f32; rank * 2 * h];
        for r in 0..rank {
            for half in 0..2 {
                for col in 0..h {
                    down[r * (2 * h) + half * h + col] =
                        down_raw[((m * 2 + half) * h + col) * rank + r];
                }
            }
        }
        // `loop_gain_forget[m, r, 0..h]` -> `gain[i, r]`, `[m, r, h..2*h]` -> `forget[i, r]`.
        let mut gain = vec![0.0f32; h * rank];
        let mut forget = vec![0.0f32; h * rank];
        for row in 0..h {
            for r in 0..rank {
                gain[row * rank + r] = gf_raw[(m * rank + r) * (2 * h) + row];
                forget[row * rank + r] = gf_raw[(m * rank + r) * (2 * h) + h + row];
            }
        }
        f32_mats.push((down, 2 * h, rank));
        f32_mats.push((gain, rank, h));
        f32_mats.push((forget, rank, h));
    }

    if allow_repack && (2 * h).is_multiple_of(8) && rank.is_multiple_of(8) {
        let mut packed = Vec::new();
        let mut spans = Vec::with_capacity(12);
        let mut lossless = true;
        for (vals, cols, rows) in &f32_mats {
            let Some(words) = f32_to_bf16_lossless(bytemuck::cast_slice(vals)) else {
                lossless = false;
                break;
            };
            spans.push((packed.len() / 2, *cols, *rows));
            packed.extend_from_slice(&words);
        }
        if lossless {
            let all =
                Tensor::from_bytes(ctx, &packed, &[packed.len() / 2], DType::BF16)?;
            let mut weights = Vec::with_capacity(12);
            for (at, cols, rows) in spans {
                let view = all.view(at, &[rows, cols])?;
                let w = QWeight::new(view, GgmlType::Bf16, cols, rows)?;
                ensure!(
                    w.t.binding().1.is_multiple_of(16),
                    "repacked oMLX loop controller is not 16-byte aligned"
                );
                weights.push(w);
            }
            let mut it = weights.into_iter();
            let mut take_ctrl = || -> Result<LoopCtrlW> {
                Ok(LoopCtrlW {
                    down: it.next().context("missing repacked down")?,
                    gain: it.next().context("missing repacked gain")?,
                    forget: it.next().context("missing repacked forget")?,
                })
            };
            let ctrl = [take_ctrl()?, take_ctrl()?, take_ctrl()?, take_ctrl()?];
            let saved = packed.len() as u64;
            return Ok((
                LoopCoreW { msg_query, ctrl, bf16_from_f32: true },
                Some(all.shared_buffer()),
                saved,
            ));
        }
    }

    let mut weights = Vec::with_capacity(12);
    for (vals, cols, rows) in &f32_mats {
        weights.push(QWeight::from_bytes(
            ctx,
            bytemuck::cast_slice(vals),
            GgmlType::F32,
            *cols,
            *rows,
        )?);
    }
    let mut it = weights.into_iter();
    let mut take_ctrl = || -> Result<LoopCtrlW> {
        Ok(LoopCtrlW {
            down: it.next().context("missing F32 down")?,
            gain: it.next().context("missing F32 gain")?,
            forget: it.next().context("missing F32 forget")?,
        })
    };
    let ctrl = [take_ctrl()?, take_ctrl()?, take_ctrl()?, take_ctrl()?];
    Ok((LoopCoreW { msg_query, ctrl, bf16_from_f32: false }, None, 0))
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
    #[cfg(target_os = "linux")]
    ane: Option<Inkling2AnePrefill>,
    /// Format of the attention K/V caches (`--kv-cache`, [`resolve_kv_format`]):
    /// f16 rows for [`KvFormat::Bf16`], packed q8 rows for [`KvFormat::Q8`]
    /// ([`ik::kv_row_bytes`]). Every session, snapshot, disk entry and memory
    /// estimate of this model uses it.
    kv_format: KvFormat,
}

impl Inkling2GraphExec {
    /// Opens and zero-copy maps an Inkling 2 / Inkling 2 Loop GGUF with
    /// default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and loads a native Inkling 2 Mini safetensors checkpoint
    /// directory (official Thinking Machines or oMLX/MLX layout) with default
    /// [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_dir(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_dir_with_options(ctx, dir, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and loads a native Inkling 2 Mini safetensors checkpoint
    /// directory (official Thinking Machines `model.llm.*` or oMLX/MLX
    /// `model.*` layout), honoring [`LoadOptions`] (vision tower, memory
    /// limit, DFlash2/DSpark speculation, Linux ANE prefill, and lossless
    /// F32->BF16 controller repacking).
    pub(crate) fn load_dir_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(dir.is_dir(), "{} is not a directory", dir.display());
        let requested_kv = kv_format_from_env()?.unwrap_or(options.kv_format);
        let kv_format = resolve_kv_format(ctx, requested_kv)?;
        let cfg = Config::from_hf_dir(dir)?;
        validate_spec_dims(spec, &cfg)?;
        let mmproj_path = resolve_mmproj_path(dir, cfg.hidden, options)?;
        let ckpt = Checkpoint::open(dir)?;
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let effective_limit = options.memory_limit;
        let stop_ids = if spec.dims.eos_token_ids.is_empty() {
            vec![cfg.eos, cfg.pad]
        } else {
            spec.dims.eos_token_ids.clone()
        };
        let mut exec = if ckpt.meta("model.llm.embed.weight").is_some() {
            Self::load_dir_tm(
                ctx,
                cfg,
                ckpt,
                max_seq,
                stop_ids,
                effective_limit,
                kv_format,
            )?
        } else if ckpt.meta("model.embed.weight").is_some() {
            let qmap = QuantMap::from_hf_dir(dir)?;
            Self::load_dir_omlx(
                ctx,
                cfg,
                ckpt,
                &qmap,
                max_seq,
                stop_ids,
                effective_limit,
                kv_format,
            )?
        } else {
            bail!(
                "unrecognized Inkling-2 safetensors layout in {} (expected model.llm.embed.weight or model.embed.weight)",
                dir.display()
            )
        };
        let dflash2_dir = resolve_dflash2_dir(options)?;
        exec.finalize_load(
            ctx,
            dir,
            options,
            max_seq,
            checkpoints,
            None,
            None,
            dflash2_dir,
            mmproj_path,
        )?;
        Ok(exec)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_dir_omlx(
        ctx: &MetalContext,
        cfg: Config,
        ckpt: Checkpoint,
        qmap: &QuantMap,
        max_seq: usize,
        stop_ids: Vec<u32>,
        memory_limit: Option<u64>,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let mut map_names = Vec::new();
        push_dense_names(&ckpt, "model.embed", &mut map_names);
        push_dense_names(&ckpt, "lm_head", &mut map_names);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            if cfg.swa[i] {
                push_dense_names(&ckpt, &p("attn.in_proj"), &mut map_names);
            } else {
                push_dense_names(&ckpt, &p("attn.q_proj"), &mut map_names);
                push_dense_names(&ckpt, &p("attn.k_proj"), &mut map_names);
                push_dense_names(&ckpt, &p("attn.v_proj"), &mut map_names);
            }
            push_dense_names(&ckpt, &p("attn.o_proj"), &mut map_names);
            if ckpt.meta(&p("mlp.router.weight")).is_some() {
                push_dense_names(&ckpt, &p("mlp.router"), &mut map_names);
            } else {
                map_names.push(p("mlp.router_weight"));
            }
        }
        let mut st = StMapped::map_names(ctx, &ckpt, &map_names)?;

        let h = cfg.hidden;
        let tok_embd = load_omlx_dense(
            ctx,
            &ckpt,
            qmap,
            &mut st,
            "model.embed",
            h,
            cfg.vocab_padded,
        )?;
        let tok_norm = load_f32_gpu(ctx, &ckpt, "model.embed_norm.weight", &[h])?;
        let output =
            load_omlx_dense(ctx, &ckpt, qmap, &mut st, "lm_head", h, cfg.vocab_padded)?;
        let output_norm = load_f32_gpu(ctx, &ckpt, "model.norm.weight", &[h])?;
        let output_res_query =
            load_f32_gpu(ctx, &ckpt, "model.final_input.query", &[h])?;

        let allow_repack = repack_bf16_env_enabled() && !ctx.matrix_units();
        let mut repacked_tensors = 0usize;
        let mut kept_layers = 0usize;
        let mut saved_bytes = 0u64;

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            let is_swa = cfg.swa[i];
            let (qw, kw) = (cfg.q_width(i), cfg.kv_width(i));
            let (nh, nkv, hd) = (cfg.n_head[i], cfg.n_head_kv[i], cfg.head_dim);
            let n_conv = cfg.sconv_l_cache;
            let extent = cfg.rel_extent_of(i);
            let rel_rows = nh * cfg.rel_len;

            // Transpose `attn.rel_proj` [rel_len, extent] -> [extent, rel_len] F32.
            let rel_raw = read_f32_vec(&ckpt, &p("attn.rel_proj"))?;
            ensure!(
                rel_raw.len() == cfg.rel_len * extent,
                "attn.rel_proj len {} != {}*{extent}",
                rel_raw.len(),
                cfg.rel_len
            );
            let mut rel_t = vec![0.0f32; extent * cfg.rel_len];
            for r in 0..cfg.rel_len {
                for e in 0..extent {
                    rel_t[e * cfg.rel_len + r] = rel_raw[r * extent + e];
                }
            }
            let attn_rel_bias = QWeight::from_bytes(
                ctx,
                bytemuck::cast_slice(&rel_t),
                GgmlType::F32,
                cfg.rel_len,
                extent,
            )?;

            // SWA k_conv/v_conv: [kw, n_conv] (no flip).
            // Global k_static/v_static: [n_conv, kw] -> flip(0).T -> [kw, n_conv].
            let (attn_k_conv, attn_v_conv) = if is_swa {
                (
                    load_f32_gpu(ctx, &ckpt, &p("attn.k_conv"), &[kw, n_conv])?,
                    load_f32_gpu(ctx, &ckpt, &p("attn.v_conv"), &[kw, n_conv])?,
                )
            } else {
                let flip_t = |name: &str| -> Result<Tensor> {
                    let raw = read_f32_vec(&ckpt, name)?;
                    ensure!(
                        raw.len() == n_conv * kw,
                        "{name} len {} != {n_conv}*{kw}",
                        raw.len()
                    );
                    let mut dst = vec![0.0f32; kw * n_conv];
                    for c in 0..kw {
                        for tap in 0..n_conv {
                            dst[c * n_conv + tap] = raw[(n_conv - 1 - tap) * kw + c];
                        }
                    }
                    Tensor::from_f32(ctx, &dst, &[kw, n_conv])
                };
                (flip_t(&p("attn.k_static"))?, flip_t(&p("attn.v_static"))?)
            };

            let (
                wq,
                wk,
                wv,
                attn_rel,
                attn_gate,
                attn_sink_proj,
                attn_k_conv_proj,
                attn_v_conv_proj,
            ) = if is_swa {
                let total = qw + kw + kw + rel_rows + qw + nh;
                let fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.in_proj"),
                    h,
                    total,
                )?;
                let mut off = 0usize;
                let wq = fused.slice(&st, off, qw)?;
                off += qw;
                let wk = fused.slice(&st, off, kw)?;
                off += kw;
                let wv = fused.slice(&st, off, kw)?;
                off += kw;
                let attn_rel = fused.slice(&st, off, rel_rows)?;
                off += rel_rows;
                let attn_gate = fused.slice(&st, off, qw)?;
                off += qw;
                let attn_sink_proj = fused.slice(&st, off, nh)?;
                (wq, wk, wv, attn_rel, attn_gate, attn_sink_proj, None, None)
            } else {
                let q_total = qw + rel_rows + qw + nh;
                let kv_total = kw + n_conv * nkv;
                let q_fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.q_proj"),
                    h,
                    q_total,
                )?;
                let k_fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.k_proj"),
                    h,
                    kv_total,
                )?;
                let v_fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.v_proj"),
                    h,
                    kv_total,
                )?;
                let mut off = 0usize;
                let wq = q_fused.slice(&st, off, qw)?;
                off += qw;
                let attn_rel = q_fused.slice(&st, off, rel_rows)?;
                off += rel_rows;
                let attn_gate = q_fused.slice(&st, off, qw)?;
                off += qw;
                let attn_sink_proj = q_fused.slice(&st, off, nh)?;
                let wk = k_fused.slice(&st, 0, kw)?;
                let kp = k_fused.slice(&st, kw, n_conv * nkv)?;
                let wv = v_fused.slice(&st, 0, kw)?;
                let vp = v_fused.slice(&st, kw, n_conv * nkv)?;
                (wq, wk, wv, attn_rel, attn_gate, attn_sink_proj, Some(kp), Some(vp))
            };
            let wo =
                load_omlx_dense(ctx, &ckpt, qmap, &mut st, &p("attn.o_proj"), qw, h)?;

            let loop_core =
                if cfg.loop_count > 1 && i >= cfg.loop_start && i < cfg.loop_end {
                    let msg_query =
                        load_f32_gpu(ctx, &ckpt, &p("loop_message.query"), &[4, h])?;
                    let rank = cfg.loop_gate_rank;
                    let down_raw = read_f32_vec(&ckpt, &p("loop_down"))?;
                    ensure!(
                        down_raw.len() == 4 * 2 * h * rank,
                        "loop_down len {} != {}",
                        down_raw.len(),
                        4 * 2 * h * rank
                    );
                    let gf_raw = read_f32_vec(&ckpt, &p("loop_gain_forget"))?;
                    ensure!(
                        gf_raw.len() == 4 * rank * 2 * h,
                        "loop_gain_forget len {} != {}",
                        gf_raw.len(),
                        4 * rank * 2 * h
                    );
                    let (lc, repack_buf, saved) = pack_omlx_loop_core(
                        ctx,
                        msg_query,
                        h,
                        rank,
                        &down_raw,
                        &gf_raw,
                        allow_repack,
                    )?;
                    if let Some(buf) = repack_buf {
                        st.push_buffer(buf);
                        repacked_tensors += 12;
                        saved_bytes += saved;
                    } else if allow_repack {
                        kept_layers += 1;
                    }
                    Some(lc)
                } else {
                    None
                };

            let (gate_up_exps, gate_up_scale, gate_up_buf) = load_omlx_expert_pair(
                ctx,
                &ckpt,
                qmap,
                &p("mlp.experts.w13"),
                cfg.n_expert,
                2 * cfg.ff_expert,
                h,
                true,
            )?;
            let (down_exps, down_scale, down_buf) = load_omlx_expert_pair(
                ctx,
                &ckpt,
                qmap,
                &p("mlp.experts.w2"),
                cfg.n_expert,
                h,
                cfg.ff_expert,
                false,
            )?;
            st.push_buffer(gate_up_buf);
            st.push_buffer(down_buf);

            let router = if ckpt.meta(&p("mlp.router.weight")).is_some() {
                load_omlx_dense(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("mlp.router"),
                    h,
                    cfg.n_expert,
                )?
            } else {
                let rw_name = p("mlp.router_weight");
                let rw_meta = ckpt
                    .meta(&rw_name)
                    .with_context(|| format!("missing tensor {rw_name}"))?;
                match rw_meta.dtype {
                    SafetensorsDType::F32 => {
                        st.f32_qweight(&rw_name, h, cfg.n_expert)?
                    }
                    SafetensorsDType::BF16 => {
                        st.bf16_qweight(&rw_name, h, cfg.n_expert)?
                    }
                    SafetensorsDType::F16 => {
                        let t = st.bf16_or_f16_tensor(
                            ctx,
                            &ckpt,
                            &rw_name,
                            &[cfg.n_expert, h],
                        )?;
                        QWeight::new(t, GgmlType::Bf16, h, cfg.n_expert)?
                    }
                    ref other => {
                        bail!("unsupported router dtype {other:?} for {rw_name}")
                    }
                }
            };
            let exp_probs_b = if ckpt.meta(&p("mlp.router_bias")).is_some() {
                Some(load_f32_gpu(ctx, &ckpt, &p("mlp.router_bias"), &[cfg.n_expert])?)
            } else {
                None
            };

            let attn_res_query = if i > 0 {
                let shape: &[usize] = if is_swa { &[h] } else { &[3, h] };
                Some(load_f32_gpu(ctx, &ckpt, &p("attn_input.query"), shape)?)
            } else {
                None
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: is_swa
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("attn_norm.weight"), &[h]))
                    .transpose()?,
                attn_q_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("q_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_k_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("k_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_v_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("v_input_norm.weight"), &[h]))
                    .transpose()?,
                wq,
                wk,
                wv,
                wo,
                attn_gate,
                attn_q_clip: load_f32_gpu(ctx, &ckpt, &p("attn.q_scale"), &[nh, hd])?,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn.r_scale"),
                    &[nh, cfg.rel_len],
                )?,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn_conv"),
                    &[h, n_conv],
                )?,
                ffn_post_conv: load_f32_gpu(ctx, &ckpt, &p("mlp_conv"), &[h, n_conv])?,
                attn_res_query,
                ffn_res_query: load_f32_gpu(ctx, &ckpt, &p("mlp_input.query"), &[h])?,
                ffn_norm: load_f32_gpu(ctx, &ckpt, &p("mlp_norm.weight"), &[h])?,
                router,
                exp_probs_b,
                gate_up_exps,
                gate_up_scale,
                down_exps,
                down_scale,
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        if repacked_tensors > 0 || kept_layers > 0 {
            let mut line = format!(
                "inkling2: repacked {repacked_tensors} lossless F32 tensors to BF16 (-{:.1} MiB)",
                saved_bytes as f64 / (1u64 << 20) as f64
            );
            if kept_layers > 0 {
                let noun = if kept_layers == 1 { "layer stays" } else { "layers stay" };
                line.push_str(&format!(
                    "; {kept_layers} looped {noun} F32 (not exactly BF16)"
                ));
            }
            eprintln!("{line}");
        }

        let schedule = cfg.schedule();
        let prefill_rows = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_FALLBACK
        };
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        Ok(Self {
            cfg,
            checkpoint_id: None,
            mapped: st.into_mapped(),
            stop_ids,
            tok_embd,
            tok_embd_paged: None,
            tok_norm,
            output,
            draft_output: None,
            output_norm,
            output_res_query,
            layers,
            schedule,
            prefill_rows,
            context_cap,
            memory_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: MultimodalTower::None,
            expert_cache: None,
            #[cfg(target_os = "linux")]
            ane: None,
            kv_format,
        })
    }

    fn load_dir_tm(
        ctx: &MetalContext,
        cfg: Config,
        ckpt: Checkpoint,
        max_seq: usize,
        stop_ids: Vec<u32>,
        memory_limit: Option<u64>,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let mut map_names = vec![
            "model.llm.embed.weight".to_string(),
            "model.llm.unembed.weight".to_string(),
        ];
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.llm.layers.{i}.{s}");
            map_names.extend([
                p("attn.wq_du.weight"),
                p("attn.wk_dv.weight"),
                p("attn.wv_dv.weight"),
                p("attn.wo_ud.weight"),
                p("attn.gate_attn.weight"),
                p("attn.attn_sink_proj.weight"),
                p("attn.wr_du.weight"),
                p("mlp.gate.weight"),
            ]);
            if !cfg.swa[i] {
                map_names.push(p("attn.k_sconv.weight_proj"));
                map_names.push(p("attn.v_sconv.weight_proj"));
            }
            if cfg.loop_count > 1 && i >= cfg.loop_start && i < cfg.loop_end {
                for c in ["attn", "k", "v", "mlp"] {
                    map_names.push(p(&format!("controllers.{c}.down_weight")));
                    map_names.push(p(&format!("controllers.{c}.gain_weight")));
                    map_names.push(p(&format!("controllers.{c}.forget_weight")));
                }
            }
        }
        let mut st = StMapped::map_names(ctx, &ckpt, &map_names)?;

        let h = cfg.hidden;
        let tok_embd =
            st.bf16_qweight("model.llm.embed.weight", h, cfg.vocab_padded)?;
        let tok_norm = load_f32_gpu(ctx, &ckpt, "model.llm.embed_norm.weight", &[h])?;
        let output =
            st.bf16_qweight("model.llm.unembed.weight", h, cfg.vocab_padded)?;
        let output_norm = load_f32_gpu(ctx, &ckpt, "model.llm.norm.weight", &[h])?;
        let output_res_query =
            load_f32_gpu(ctx, &ckpt, "model.llm.attn_res.output_query", &[h])?;

        let loop_queries = if cfg.loop_count > 1 {
            ensure!(
                cfg.loop_layout == LoopLayout::Unsloth,
                "expected Unsloth loop layout"
            );
            Some((
                read_f32_vec(&ckpt, "model.llm.middle_cycle_cross_pass_queries")?,
                read_f32_vec(&ckpt, "model.llm.middle_cycle_cross_pass_kv_queries")?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.llm.layers.{i}.{s}");
            let is_swa = cfg.swa[i];
            let (qw, kw) = (cfg.q_width(i), cfg.kv_width(i));
            let (nh, nkv, hd) = (cfg.n_head[i], cfg.n_head_kv[i], cfg.head_dim);
            let n_conv = cfg.sconv_l_cache;
            let extent = cfg.rel_extent_of(i);

            // Transpose `rel_logits_proj.proj` [rel_len, extent] -> [extent, rel_len] F32.
            let rel_raw = read_f32_vec(&ckpt, &p("attn.rel_logits_proj.proj"))?;
            ensure!(
                rel_raw.len() == cfg.rel_len * extent,
                "rel_logits_proj.proj len {} != {}*{}",
                rel_raw.len(),
                cfg.rel_len,
                extent
            );
            let mut rel_t = vec![0.0f32; extent * cfg.rel_len];
            for r in 0..cfg.rel_len {
                for e in 0..extent {
                    rel_t[e * cfg.rel_len + r] = rel_raw[r * extent + e];
                }
            }
            let attn_rel_bias = QWeight::from_bytes(
                ctx,
                bytemuck::cast_slice(&rel_t),
                GgmlType::F32,
                cfg.rel_len,
                extent,
            )?;

            // SWA k/v sconv: [kw, 1, n_conv] -> [kw, n_conv] (no flip).
            // Global k/v sconv static_w: [n_conv, kw] -> flip(0).T -> [kw, n_conv].
            let (attn_k_conv, attn_v_conv) = if is_swa {
                (
                    load_f32_gpu(ctx, &ckpt, &p("attn.k_sconv.weight"), &[kw, n_conv])?,
                    load_f32_gpu(ctx, &ckpt, &p("attn.v_sconv.weight"), &[kw, n_conv])?,
                )
            } else {
                let flip_t = |name: &str| -> Result<Tensor> {
                    let raw = read_f32_vec(&ckpt, name)?;
                    ensure!(
                        raw.len() == n_conv * kw,
                        "{name} len {} != {n_conv}*{kw}",
                        raw.len()
                    );
                    let mut dst = vec![0.0f32; kw * n_conv];
                    for c in 0..kw {
                        for tap in 0..n_conv {
                            dst[c * n_conv + tap] = raw[(n_conv - 1 - tap) * kw + c];
                        }
                    }
                    Tensor::from_f32(ctx, &dst, &[kw, n_conv])
                };
                (
                    flip_t(&p("attn.k_sconv.static_w"))?,
                    flip_t(&p("attn.v_sconv.static_w"))?,
                )
            };

            let loop_core =
                if cfg.loop_count > 1 && i >= cfg.loop_start && i < cfg.loop_end {
                    let (res_q, kv_q) = loop_queries
                        .as_ref()
                        .context("missing cross-pass loop queries")?;
                    let c = i - cfg.loop_start;
                    let mut packed = Vec::with_capacity(4 * h);
                    packed.extend_from_slice(&res_q[(2 * c) * h..(2 * c + 1) * h]);
                    packed.extend_from_slice(&kv_q[(2 * c) * h..(2 * c + 1) * h]);
                    packed.extend_from_slice(&kv_q[(2 * c + 1) * h..(2 * c + 2) * h]);
                    packed.extend_from_slice(&res_q[(2 * c + 1) * h..(2 * c + 2) * h]);
                    let msg_query = Tensor::from_f32(ctx, &packed, &[4, h])?;

                    let rank = cfg.loop_gate_rank;
                    let ctrl_names = ["attn", "k", "v", "mlp"];
                    let [c0, c1, c2, c3] = [0, 1, 2, 3].map(|m| {
                        let cn = ctrl_names[m];
                        Ok::<_, anyhow::Error>(LoopCtrlW {
                            down: st.bf16_qweight(
                                &p(&format!("controllers.{cn}.down_weight")),
                                2 * h,
                                rank,
                            )?,
                            gain: st.bf16_qweight(
                                &p(&format!("controllers.{cn}.gain_weight")),
                                rank,
                                h,
                            )?,
                            forget: st.bf16_qweight(
                                &p(&format!("controllers.{cn}.forget_weight")),
                                rank,
                                h,
                            )?,
                        })
                    });
                    Some(LoopCoreW {
                        msg_query,
                        ctrl: [c0?, c1?, c2?, c3?],
                        bf16_from_f32: false,
                    })
                } else {
                    None
                };

            let (gate_up_exps, gate_up_scale, gate_up_buf) = load_tm_expert_pair(
                ctx,
                &ckpt,
                &p("mlp.experts.w13"),
                cfg.n_expert,
                2 * cfg.ff_expert,
                h,
                true,
            )?;
            let (down_exps, down_scale, down_buf) = load_tm_expert_pair(
                ctx,
                &ckpt,
                &p("mlp.experts.w2"),
                cfg.n_expert,
                h,
                cfg.ff_expert,
                false,
            )?;
            st.push_buffer(gate_up_buf);
            st.push_buffer(down_buf);

            // `attn_res.attn_queries.{k}` is 1-offset: `k = i - 1` for `i >= 1`.
            let attn_res_query = if i > 0 {
                let qname = format!("model.llm.attn_res.attn_queries.{}", i - 1);
                let shape: &[usize] = if is_swa { &[h] } else { &[3, h] };
                Some(load_f32_gpu(ctx, &ckpt, &qname, shape)?)
            } else {
                None
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: is_swa
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("attn_norm.weight"), &[h]))
                    .transpose()?,
                attn_q_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("q_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_k_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("k_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_v_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("v_input_norm.weight"), &[h]))
                    .transpose()?,
                wq: st.bf16_qweight(&p("attn.wq_du.weight"), h, qw)?,
                wk: st.bf16_qweight(&p("attn.wk_dv.weight"), h, kw)?,
                wv: st.bf16_qweight(&p("attn.wv_dv.weight"), h, kw)?,
                wo: st.bf16_qweight(&p("attn.wo_ud.weight"), qw, h)?,
                attn_gate: st.bf16_qweight(&p("attn.gate_attn.weight"), h, qw)?,
                attn_q_clip: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn.q_l2_clip.scale"),
                    &[nh, hd],
                )?,
                attn_sink_proj: st.bf16_qweight(
                    &p("attn.attn_sink_proj.weight"),
                    h,
                    nh,
                )?,
                attn_rel: st.bf16_qweight(
                    &p("attn.wr_du.weight"),
                    h,
                    nh * cfg.rel_len,
                )?,
                attn_rel_bias,
                attn_rel_clip: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn.rel_l2_clip.scale"),
                    &[nh, cfg.rel_len],
                )?,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj: (!is_swa)
                    .then(|| {
                        st.bf16_qweight(&p("attn.k_sconv.weight_proj"), h, n_conv * nkv)
                    })
                    .transpose()?,
                attn_v_conv_proj: (!is_swa)
                    .then(|| {
                        st.bf16_qweight(&p("attn.v_sconv.weight_proj"), h, n_conv * nkv)
                    })
                    .transpose()?,
                attn_post_conv: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn_sconv.weight"),
                    &[h, n_conv],
                )?,
                ffn_post_conv: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("mlp_sconv.weight"),
                    &[h, n_conv],
                )?,
                attn_res_query,
                ffn_res_query: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &format!("model.llm.attn_res.mlp_queries.{i}"),
                    &[h],
                )?,
                ffn_norm: load_f32_gpu(ctx, &ckpt, &p("mlp_norm.weight"), &[h])?,
                router: st.bf16_qweight(&p("mlp.gate.weight"), h, cfg.n_expert)?,
                exp_probs_b: ckpt
                    .meta(&p("mlp.gate.bias"))
                    .is_some()
                    .then(|| {
                        load_f32_gpu(ctx, &ckpt, &p("mlp.gate.bias"), &[cfg.n_expert])
                    })
                    .transpose()?,
                gate_up_exps,
                gate_up_scale,
                down_exps,
                down_scale,
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        let schedule = cfg.schedule();
        let prefill_rows = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_FALLBACK
        };
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        Ok(Self {
            cfg,
            checkpoint_id: None,
            mapped: st.into_mapped(),
            stop_ids,
            tok_embd,
            tok_embd_paged: None,
            tok_norm,
            output,
            draft_output: None,
            output_norm,
            output_res_query,
            layers,
            schedule,
            prefill_rows,
            context_cap,
            memory_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: MultimodalTower::None,
            expert_cache: None,
            #[cfg(target_os = "linux")]
            ane: None,
            kv_format,
        })
    }

    /// Opens and zero-copy maps an Inkling 2 / Inkling 2 Loop GGUF across
    /// `Mainline`, `Unsloth`, and `None` loop layouts, honoring
    /// [`LoadOptions`] (vision tower, memory limit, SSD expert streaming,
    /// DFlash2/DSpark speculation, and Linux ANE prefill).
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        let cfg = Config::from_gguf(gguf)?;
        schema::validate(gguf, &cfg)?;
        validate_spec_dims(spec, &cfg)?;

        let explicit_slots = plan::explicit_slots(options);
        let requested_kv = kv_format_from_env()?.unwrap_or(options.kv_format);
        let kv_format = resolve_kv_format(ctx, requested_kv)?;
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
        );
        // Resolve optional external DFlash2 drafter and vision mmproj before
        // memory-limit derivation and resident-vs-streaming sizing so both
        // auto limits and `want_stream` account for companion files.
        let dflash2_dir = resolve_dflash2_dir(options)?;
        let mmproj_path = resolve_mmproj_path(&gguf.path, cfg.hidden, options)?;
        let effective_limit = plan::memory_limit(
            ctx,
            &gguf.path,
            options.memory_limit,
            mmproj_path.as_deref(),
        );
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "inkling2: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        // Decide before mapping the GGUF whether routed experts should stream
        // from SSD via `ExpertCache` (2-tensor fused gate+up + down layout).
        let mut stream_store: Option<GgufExpertStore> = None;
        if (explicit_slots.is_some() || effective_limit.is_some()) && cfg.n_expert > 0 {
            let store = GgufExpertStore::open_fused_gate_up(
                gguf,
                cfg.n_phys,
                cfg.n_expert,
                cfg.ff_expert,
                cfg.hidden,
            )?;
            let want_stream = if explicit_slots.is_some() {
                true
            } else if let Some(limit) = effective_limit {
                let all_bytes: u64 = gguf.tensors.iter().map(|t| t.bytes).sum();
                let repack_savings =
                    if repack_bf16_env_enabled() && !ctx.matrix_units() {
                        CtrlRepack::estimate_saved_bytes(gguf, &cfg)
                    } else {
                        0
                    };
                let paged_embed = paged_embed_enabled(ctx, effective_limit);
                let paged_embed_savings = if paged_embed {
                    gguf.tensor("token_embd.weight").map_or(0, |t| t.bytes)
                } else {
                    0
                };
                let vision_bytes = match mmproj_path.as_deref() {
                    Some(p) => std::fs::metadata(p)
                        .with_context(|| {
                            format!("reading mmproj metadata {}", p.display())
                        })?
                        .len(),
                    None => 0,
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
                    crate::inkling2::dspark::find_beside(&gguf.path, &cfg)?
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
                    && gguf
                        .tensor("output.weight")
                        .is_some_and(|t| t.ty == GgmlType::Bf16)
                {
                    (cfg.vocab_padded as u64) * ((cfg.hidden as u64) / 32 * 18)
                } else {
                    0
                };
                let all_rel_bias_f32 = (0..cfg.n_phys).all(|i| {
                    gguf.tensor(&format!("blk.{i}.attn_rel_bias.weight"))
                        .is_some_and(|t| t.ty == GgmlType::F32)
                });
                let has_rel_table =
                    needs_rel_table_for_ctx(ctx, &cfg, all_rel_bias_f32);
                let verify_drafts = if options.mtp_drafts > 0 && has_drafter {
                    options.mtp_drafts.min(crate::inkling2::dspark::MAX_DRAFTS)
                } else {
                    0
                };
                // Check resident feasibility at the narrowest practical
                // prefill width (64 rows, matching `select_prefill_rows_for_limit`
                // stepping down 256 -> 128 -> 64 -> 32) so models that fit
                // resident never stream experts unnecessarily.
                let min_prefill_rows = 64usize;
                let scratch_bytes = estimate_scratch_bytes(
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
                let session_bytes = session_peak_for_cfg(
                    &cfg,
                    capacity_cap(min_ctx),
                    checkpoints,
                    kv_format,
                )
                .saturating_add(df_ring_bytes.saturating_mul(1 + checkpoints as u64));
                let est = ResidentEstimate {
                    total_gguf_bytes: all_bytes,
                    repack_savings,
                    paged_embed_savings,
                    vision_bytes,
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
        let skip_routed_experts = stream_store.is_some();
        let paged_embed = paged_embed_enabled(ctx, effective_limit);

        let generation = checkpoint::file_generation(&gguf.path)?;
        // Repacked controllers stay out of the mapping: their F32 ranges are
        // whole 9 MiB runs per layer, past the mapping's 1 MiB gap merge.
        let mut repacked = if repack_bf16_env_enabled() && !ctx.matrix_units() {
            CtrlRepack::build(ctx, gguf, &cfg)?
        } else {
            CtrlRepack::default()
        };
        let mut mapped = Mapped::map_only(ctx, gguf, |t| {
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
            let info = gguf.require("token_embd.weight")?;
            let paged = crate::gguf::embed::PagedEmbed::open_typed(
                &gguf.path,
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
                layout: QWeightLayout::RowMajor,
                mlx: None,
            };
            (placeholder, Some(Arc::new(paged)))
        } else {
            (mapped.q("token_embd.weight")?, None)
        };
        let tok_norm = view_f32(&mapped, "token_embd_norm.weight")?;
        let output = mapped.q("output.weight")?;
        let output_norm = view_f32(&mapped, "output_norm.weight")?;
        let output_res_query = view_f32(&mapped, "output_res_query.weight")?;

        let unsloth_loop_q = if cfg.loop_layout == LoopLayout::Unsloth {
            Some((
                copy_f32(gguf, "loop_res_query.weight")?,
                copy_f32(gguf, "loop_kv_res_query.weight")?,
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
                let names = loop_ctrl_names(cfg.loop_layout)
                    .context("looped layer without a loop layout")?;
                let msg_query = match cfg.loop_layout {
                    LoopLayout::Mainline => {
                        view_f32(&mapped, &n("loop_msg_query.weight"))?
                    }
                    LoopLayout::Unsloth => {
                        let (res_q, kv_q) = unsloth_loop_q
                            .as_ref()
                            .context("missing Unsloth loop query tensors")?;
                        let h = cfg.hidden;
                        let c = i - cfg.loop_start;
                        let mut packed = Vec::with_capacity(4 * h);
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
                        bail!("looped layer without a loop layout")
                    }
                };
                let mut weight = |s: &str| match repacked.take(&n(s)) {
                    Some(w) => Ok(w),
                    None => mapped.q(&n(s)),
                };
                let [c0, c1, c2, c3] = names.map(|(d, gn, fg)| {
                    Ok::<_, anyhow::Error>(LoopCtrlW {
                        down: weight(d)?,
                        gain: weight(gn)?,
                        forget: weight(fg)?,
                    })
                });
                Some(LoopCoreW {
                    msg_query,
                    ctrl: [c0?, c1?, c2?, c3?],
                    bf16_from_f32: repacked.layer(i),
                })
            } else {
                None
            };

            let (gate_up_exps, down_exps) = if skip_routed_experts {
                let gu_info = gguf.require(&n("ffn_gate_up_exps.weight"))?;
                let dn_info = gguf.require(&n("ffn_down_exps.weight"))?;
                let make_placeholder = |info: &TensorInfo| QWeight {
                    t: tok_embd.t.clone(),
                    ty: info.ty,
                    rows: info.rows(),
                    cols: info.row_len(),
                    row_bytes: info.row_bytes(),
                    layout: QWeightLayout::RowMajor,
                    mlx: None,
                };
                (make_placeholder(gu_info), make_placeholder(dn_info))
            } else {
                (
                    mapped.q(&n("ffn_gate_up_exps.weight"))?,
                    mapped.q(&n("ffn_down_exps.weight"))?,
                )
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: is_swa
                    .then(|| view_f32(&mapped, &n("attn_norm.weight")))
                    .transpose()?,
                attn_q_inp_norm: (!is_swa)
                    .then(|| view_f32(&mapped, &n("attn_q_inp_norm.weight")))
                    .transpose()?,
                attn_k_inp_norm: (!is_swa)
                    .then(|| view_f32(&mapped, &n("attn_k_inp_norm.weight")))
                    .transpose()?,
                attn_v_inp_norm: (!is_swa)
                    .then(|| view_f32(&mapped, &n("attn_v_inp_norm.weight")))
                    .transpose()?,
                wq: mapped.q(&n("attn_q.weight"))?,
                wk: mapped.q(&n("attn_k.weight"))?,
                wv: mapped.q(&n("attn_v.weight"))?,
                wo: mapped.q(&n("attn_output.weight"))?,
                attn_gate: mapped.q(&n("attn_gate.weight"))?,
                attn_q_clip: view_f32(&mapped, &n("attn_q_clip.weight"))?,
                attn_sink_proj: mapped.q(&n("attn_sink_proj.weight"))?,
                attn_rel: mapped.q(&n("attn_rel.weight"))?,
                attn_rel_bias: mapped.q(&n("attn_rel_bias.weight"))?,
                attn_rel_clip: view_f32(&mapped, &n("attn_rel_clip.weight"))?,
                attn_k_conv: view_f32(&mapped, &n("attn_k_conv.weight"))?,
                attn_v_conv: view_f32(&mapped, &n("attn_v_conv.weight"))?,
                attn_k_conv_proj: (!is_swa)
                    .then(|| mapped.q(&n("attn_k_conv_proj.weight")))
                    .transpose()?,
                attn_v_conv_proj: (!is_swa)
                    .then(|| mapped.q(&n("attn_v_conv_proj.weight")))
                    .transpose()?,
                attn_post_conv: view_f32(&mapped, &n("attn_post_conv.weight"))?,
                ffn_post_conv: view_f32(&mapped, &n("ffn_post_conv.weight"))?,
                attn_res_query: (i > 0)
                    .then(|| view_f32(&mapped, &n("attn_res_query.weight")))
                    .transpose()?,
                ffn_res_query: view_f32(&mapped, &n("ffn_res_query.weight"))?,
                ffn_norm: view_f32(&mapped, &n("ffn_norm.weight"))?,
                router: mapped.q(&n("ffn_gate_inp.weight"))?,
                exp_probs_b: gguf
                    .tensor(&n("exp_probs_b.bias"))
                    .is_some()
                    .then(|| view_f32(&mapped, &n("exp_probs_b.bias")))
                    .transpose()?,
                gate_up_exps,
                gate_up_scale: gguf
                    .tensor(&n("ffn_gate_up_exps.scale"))
                    .is_some()
                    .then(|| view_f32(&mapped, &n("ffn_gate_up_exps.scale")))
                    .transpose()?,
                down_exps,
                down_scale: gguf
                    .tensor(&n("ffn_down_exps.scale"))
                    .is_some()
                    .then(|| view_f32(&mapped, &n("ffn_down_exps.scale")))
                    .transpose()?,
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        let schedule = cfg.schedule();
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let default_prefill = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_FALLBACK
        };
        let prefill_rows = if ctx.matrix_units() {
            default_prefill
        } else {
            plan::prefill_rows_for_limit(default_prefill, effective_limit)
        };
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos, cfg.pad]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        let mut exec = Self {
            cfg,
            checkpoint_id: Some(checkpoint_id),
            mapped,
            stop_ids,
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
            context_cap,
            memory_limit: effective_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: MultimodalTower::None,
            expert_cache: None,
            #[cfg(target_os = "linux")]
            ane: None,
            kv_format,
        };
        exec.finalize_load(
            ctx,
            &gguf.path,
            options,
            max_seq,
            checkpoints,
            stream_store,
            explicit_slots,
            dflash2_dir,
            mmproj_path,
        )?;
        Ok(exec)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_load(
        &mut self,
        ctx: &MetalContext,
        model_path: &Path,
        options: &LoadOptions,
        max_seq: usize,
        checkpoints: usize,
        stream_store: Option<GgufExpertStore>,
        explicit_slots: Option<usize>,
        dflash2_dir: Option<PathBuf>,
        mmproj_path: Option<PathBuf>,
    ) -> Result<()> {
        if !ctx.matrix_units() {
            self.prefill_rows =
                plan::prefill_rows_for_limit(self.prefill_rows, self.memory_limit);
        }
        // Optional external DFlash2 parallel block-diffusion drafter (`--dflash2`
        // / `LILY_DFLASH2`), plus optional hybrid DSpark fallback.
        if let Some(df_dir) = &dflash2_dir {
            let q8_codebooks = self.memory_limit.is_some() && !ctx.matrix_units();
            let pack = crate::dflash2::resolve_dflash2_pack(q8_codebooks);
            let mut df = crate::dflash2::DFlash2Weights::load_with_codebooks(
                ctx,
                df_dir,
                &self.cfg,
                pack,
                q8_codebooks,
            )?;
            let load_hybrid_dspark = self.memory_limit.is_none()
                && std::env::var("LILY_DFLASH2_HYBRID").is_ok_and(|v| v == "1");
            if load_hybrid_dspark
                && let Some(dp) =
                    crate::inkling2::dspark::find_beside(model_path, &self.cfg)?
            {
                let d = Inkling2Dspark::load(ctx, &dp, &self.cfg)?;
                eprintln!(
                    "inkling2 dspark: {} ({:.2} GB, hybrid fallback)",
                    dp.display(),
                    d.bytes as f64 / 1e9
                );
                df.hybrid_path = Some(dp);
                self.dspark = Some(d);
            }
            let hybrid_note = if self.dspark.is_some() {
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
            self.drafts = options.mtp_drafts.clamp(
                1,
                df.config.max_drafts().min(crate::inkling2::dspark::MAX_DRAFTS),
            );
            self.dflash2 = Some(Box::new(df));
            if self.output.ty == GgmlType::Bf16 && self.output.mlx.is_none() {
                self.draft_output = Some(if self.memory_limit.is_none() {
                    quantize_bf16_to_q8_0(ctx, &self.output)?
                } else {
                    quantize_bf16_to_q4_0(ctx, &self.output)?
                });
            }
        } else if options.mtp_drafts > 0
            && let Some(dp) =
                crate::inkling2::dspark::find_beside(model_path, &self.cfg)?
        {
            let d = Inkling2Dspark::load(ctx, &dp, &self.cfg)?;
            eprintln!(
                "inkling2 dspark: {} ({:.2} GB)",
                dp.display(),
                d.bytes as f64 / 1e9
            );
            self.drafts = options.mtp_drafts.min(crate::inkling2::dspark::MAX_DRAFTS);
            self.dspark = Some(d);
            if self.output.ty == GgmlType::Bf16 && self.output.mlx.is_none() {
                self.draft_output = Some(if self.memory_limit.is_none() {
                    quantize_bf16_to_q8_0(ctx, &self.output)?
                } else {
                    quantize_bf16_to_q4_0(ctx, &self.output)?
                });
            }
        }

        if let Some(d) = self.dspark.as_mut() {
            let head = self.draft_output.as_ref().map_or(&self.output, |(q, _)| q);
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

        // Optional `inkling2v` vision tower resolved before `want_stream`.
        if let Some(vp) = mmproj_path {
            let v = Inkling2Vision::load(ctx, &vp, self.cfg.hidden)?;
            let ane = v.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(", {:.2} GB ANE outside Vulkan", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "inkling2 vision: {} ({} blocks, {:.2} GB{ane_note})",
                vp.display(),
                v.cfg.n_layer,
                v.bytes as f64 / 1e9
            );
            self.vision = MultimodalTower::Inkling2 { vision: Box::new(v) };
        }

        // Load optional ANE prefill projections for the 24 physical layers
        // (reused across all 48 visits), respecting `LILY_ANE_PREFILL` and
        // `memory_limit`.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        {
            let budget = self.memory_limit.map_or(AneBudget::Load(None), |limit| {
                LoadMemory {
                    limit,
                    used: (ctx.current_allocated() + self.ane_non_vulkan_bytes())
                        as u64,
                    recurrent: self.recurrent_bytes() as u64,
                    checkpoints: checkpoints as u64,
                    bytes_per_token: self.bytes_per_token() as u64,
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
                    let ane_layers: Vec<Inkling2AneLayerWeights<'_>> = self
                        .layers
                        .iter()
                        .map(|lw| Inkling2AneLayerWeights {
                            wq: &lw.wq,
                            attn_gate: &lw.attn_gate,
                            wo: &lw.wo,
                        })
                        .collect();
                    self.ane = match Inkling2AnePrefill::maybe_load_weights(
                        ctx,
                        &self.cfg,
                        &ane_layers,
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
                (ctx.current_allocated() + self.ane_non_vulkan_bytes()) as u64;
            let slab = SlabPlan {
                explicit_slots,
                limit: self.memory_limit,
                resident,
                full_rows: self.prefill_rows,
                max_seq: options.session_context.map(|s| s.max_seq),
            };
            let slots = slab.slots(
                &store,
                self,
                |m, rows| {
                    plan::scratch_bytes(ctx, ctx.current_allocated(), || {
                        Inkling2GraphBatchScratch::new_with_rows(ctx, m, rows)
                    })
                },
                |m, tokens| m.session_peak(capacity_cap(tokens), checkpoints) as u64,
            )?;
            let cache = ExpertCacheBuilder::from_options(model_path, options)
                .build_fused(
                    ctx,
                    store,
                    self.memory_limit,
                    self.cfg.n_expert_used,
                    &slots,
                    "inkling2",
                )?;
            self.attach_expert_cache(cache)?;
        }

        // Fit prompt chunk size and max context under `memory_limit`,
        // accounting for both Vulkan allocations and non-Vulkan ANE kernel RAM.
        if let Some(limit) = self.memory_limit {
            let start_rows = self.prefill_rows;
            let fit_for_exec = |m: &Inkling2GraphExec| -> Result<(usize, u64, usize)> {
                let before = ctx.current_allocated();
                let resident = (before + m.ane_non_vulkan_bytes()) as u64;
                select_prefill_rows_for_limit(
                    start_rows,
                    limit,
                    |rows| {
                        let scratch = plan::scratch_bytes(ctx, before, || {
                            Inkling2GraphBatchScratch::new_with_rows(ctx, m, rows)
                        })?;
                        Ok(resident + scratch)
                    },
                    |allocated| m.fit_context(limit, allocated, checkpoints),
                )
            };
            let (rows, allocated, ctx_len) = match fit_for_exec(self) {
                Ok(fit) => fit,
                Err(e) => {
                    let mut dropped = false;
                    #[cfg(target_os = "linux")]
                    if ane_auto && self.ane.is_some() {
                        eprintln!(
                            "inkling2 ane: dropping auto-enabled ANE text programs ({e:#}) and retrying fit on GPU"
                        );
                        self.ane = None;
                        dropped = true;
                    }
                    if self.vision.drop_auto_ane() {
                        eprintln!(
                            "inkling2 ane: dropping auto-enabled ANE vision programs ({e:#}) and retrying fit on GPU"
                        );
                        dropped = true;
                    }
                    if dropped { fit_for_exec(self)? } else { return Err(e) }
                }
            };
            self.prefill_rows = rows;
            self.fitted_context = Some(ctx_len);
            self.context_cap = max_seq.max(1).min(ctx_len).min(MAX_SEQ);
            self.acquire_reserve =
                Some(self.session_peak(capacity_cap(ctx_len), checkpoints) as u64);
            let ane = self.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            let reserve = self.acquire_reserve.unwrap_or(0);
            let kv_label = self.kv_format_name();
            eprintln!(
                "inkling2: --memory-limit-gb {:.1} ({:.2} GB) leaves {:.2} GB \
                 after {:.2} GB weights+scratch{ane_note}: up to {ctx_len} tokens \
                 ({checkpoints} snapshots, {kv_label} K/V, {:.2} GB a session at \
                 its largest), prompt runs of {rows} rows",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated) as f64 / 1e9,
                allocated as f64 / 1e9,
                reserve as f64 / 1e9,
            );
        }

        Ok(())
    }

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
        self.expert_cache = Some(cache);
        Ok(())
    }

    /// Live SSD expert cache statistics when streaming routed experts.
    #[allow(dead_code)]
    pub(crate) fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_ref().map(|cache| cache.link().stats())
    }

    /// Total GPU slab slots held by the SSD expert cache when active.
    #[allow(dead_code)]
    pub(crate) fn expert_cache_slots(&self) -> Option<usize> {
        self.expert_cache.as_ref().map(ExpertCache::n_slots)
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

    /// Extra resident bytes outside Vulkan allocations (for
    /// `MemoryPolicy::extra_resident_bytes`).
    #[allow(dead_code)]
    pub(crate) fn extra_resident_bytes(&self) -> usize {
        self.ane_non_vulkan_bytes()
    }

    /// Effective memory limit, if configured or auto-selected.
    #[allow(dead_code)]
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.memory_limit
    }

    /// Session reserve required under a fitted memory limit.
    #[allow(dead_code)]
    pub(crate) fn acquire_reserve(&self) -> Option<u64> {
        self.acquire_reserve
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
        let all_f32 =
            self.layers.iter().all(|l| l.attn_rel_bias.ty == GgmlType::F32);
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

    /// Resolved attention K/V cache format.
    pub(crate) fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Display name for the resolved attention K/V cache format (`"q8"` or
    /// `"f16"`).
    pub(crate) fn kv_format_name(&self) -> &'static str {
        match self.kv_format {
            KvFormat::Q8 => "q8",
            KvFormat::Bf16 | KvFormat::Nvfp4 => "f16",
        }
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

    /// Owned `Rc` handles to every mapped GPU weight buffer, including any
    /// quantized draft head and DFlash2 buffers (for
    /// `MemoryPolicy::weight_buffers`).
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        let mut bufs = self.mapped.buffers();
        if let Some((_, buf)) = &self.draft_output {
            bufs.push(buf.clone());
        }
        if let Some(df) = &self.dflash2 {
            bufs.extend(df.buffers.iter().cloned());
        }
        bufs
    }

    /// Global-layer K+V bytes per token (in [`Self::kv_format`]) across all
    /// global visit slots plus DSpark's F16 KV when loaded.
    pub(crate) fn bytes_per_token(&self) -> usize {
        let (target, _) = global_kv_bytes_for_cfg(&self.cfg, self.kv_format);
        let dspark = self.dspark.as_ref().map_or(0, |ds| {
            ds.cfg.n_layer * 2 * 2 * ds.cfg.n_head_kv * ds.cfg.head_dim
        });
        target as usize + dspark
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// snapshots.
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        let rows = capacity_cap(capacity).max(64);
        let live = rows as u64 * self.bytes_per_token() as u64
            + self.live_recurrent_bytes(rows) as u64;
        (live + self.snapshot_bytes(capacity) as u64 * checkpoints as u64) as usize
    }

    /// Peak GPU bytes while a session grows to `capacity` tokens with
    /// `checkpoints` snapshots. Snapshots only save up to `window` SWA rows
    /// (never the `ATTN_ROWS` write-ahead slack).
    pub(crate) fn session_peak(&self, capacity: usize, checkpoints: usize) -> usize {
        let per_tok = self.bytes_per_token() as u64;
        let live_rec = self.recurrent_bytes() as u64;
        let snap_rec = self.snapshot_bytes(self.cfg.window) as u64;
        let resize = self.widest_global_kv_bytes_per_token() as u64;
        (live_rec
            + snap_rec * checkpoints as u64
            + capacity as u64 * (per_tok + resize)) as usize
    }

    /// Peak memory reserve required when rotating sessions up to `max_seq`.
    #[allow(dead_code)]
    pub(crate) fn rotation_reserve(&self, max_seq: usize) -> usize {
        self.rotation_reserve_with_checkpoints(
            max_seq,
            crate::serve::CHECKPOINTS_PER_SESSION
                + crate::serve::DECODE_CHECKPOINTS_PER_SESSION,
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
    /// when ANE prefill, vision, or speculative drafters are active (matching
    /// `src/inkling2/engine.rs`).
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
        (!self.vision.disables_persistence()
            && self.dspark.is_none()
            && self.dflash2.is_none())
        .then(|| {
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
        read_recurrent(&self.cfg, self.kv_format, ctx, r)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_rows_prefill_with_aux(
        &self,
        ctx: &MetalContext,
        state: &Inkling2GraphState,
        core: &UnifiedScratch,
        sc: &Inkling2GraphScratch,
        rows: usize,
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
        let layout = ExecLayout::sequence(state, rows);
        let logits_mode = if compute_logits { Logits::Last } else { Logits::None };
        #[cfg(target_os = "linux")]
        let use_owned = self.expert_cache.is_some()
            || self.ane.as_ref().is_some_and(|ane| rows >= ane.min_rows);
        #[cfg(not(target_os = "linux"))]
        let use_owned = self.expert_cache.is_some();
        if use_owned {
            #[cfg(target_os = "linux")]
            let mut ring = crate::ane_ffn::PendingRing::new(
                crate::ane_ffn::SEM_RING_SLOTS.saturating_sub(3).max(1),
            );
            #[cfg(target_os = "linux")]
            let mut fp = ForwardPass::Owned { pass: Some(cp), ring: &mut ring };
            #[cfg(not(target_os = "linux"))]
            let mut pending: VecDeque<PendingPass<'_>> = VecDeque::new();
            #[cfg(not(target_os = "linux"))]
            let mut fp = ForwardPass::Owned { pass: Some(cp), pending: &mut pending };
            self.encode_forward_rows_pass(
                ctx,
                &mut fp,
                &layout,
                core,
                sc,
                &sc.ids,
                logits_mode,
                None,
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
            return pass.commit_wait();
        }
        let mut fp = ForwardPass::Borrowed(&cp);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            sc,
            &sc.ids,
            logits_mode,
            None,
            capture_dspark,
            false,
            None,
            dflash2_aux,
        )?;
        cp.commit_wait()
    }

    /// Feeds prompt `tokens` in chunks of `prefill_rows`, dispatching dense
    /// attention projections onto ANE when active and capturing DSpark/DFlash2
    /// context when drafters are loaded. Returns the last row's unpadded
    /// softcapped logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2GraphState,
        batch_scratch: &mut Inkling2GraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let core = &batch_scratch.core;
        let scratch = &mut batch_scratch.scratch;
        ensure!(!tokens.is_empty(), "empty Inkling 2 graph prefill");
        check_tokens(tokens, self.cfg.vocab_unpadded)?;
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let n_chunks = tokens.len().div_ceil(scratch.max_rows);
        for (i, chunk) in tokens.chunks(scratch.max_rows).enumerate() {
            scratch.stage_tokens(chunk)?;
            let want_logits = logits && i + 1 == n_chunks;
            let has_ds = self.dspark.is_some();
            let df_aux = scratch
                .dflash2
                .as_ref()
                .map(|dsc| (&dsc.aux_prefill, 0usize, chunk.len()));
            self.forward_rows_prefill_with_aux(
                ctx,
                state,
                core,
                scratch,
                chunk.len(),
                want_logits,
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
                    chunk.len(),
                    crate::kernels::Arg::Const(chunk.len()),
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
                    chunk.len(),
                    state.pos,
                )?;
            }
            state.pos += chunk.len();
        }
        if logits { Ok(Some(core.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting unpadded vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Inkling2GraphState,
        batch_scratch: &mut Inkling2GraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        let core = &batch_scratch.core;
        let scratch = &mut batch_scratch.scratch;
        check_tokens(&[token], self.cfg.vocab_unpadded)?;
        state.ensure_capacity(ctx, state.pos + 1)?;
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        scratch.stage_tokens(&[token])?;
        let layout = ExecLayout::sequence(state, 1);
        let cp = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        cp.set_short();
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let mut fp = ForwardPass::Borrowed(&cp);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            scratch,
            &scratch.ids,
            Logits::Last,
            None,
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
        cp.commit_wait()?;
        state.pos += 1;
        core.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from GPU
    /// buffer `token_buf` and writing unpadded vocab-sized F32 logits into
    /// `out_logits`, returning the open [`ComputePass`] so callers can append
    /// GPU sampling before committing.
    ///
    /// Callers with a file-backed `token_embd` must call
    /// [`Self::prepare_step_inputs`] after the previous pass finishes and
    /// before committing this pass.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Inkling2GraphState,
        batch_scratch: &Inkling2GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let core = &batch_scratch.core;
        let scratch = &batch_scratch.scratch;
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32
                && out_logits.numel() >= self.cfg.vocab_unpadded,
            "decode out_logits must hold at least {} F32 values",
            self.cfg.vocab_unpadded
        );
        if let Some(cache) = &self.expert_cache {
            cache.link().set_position(Some(state.pos));
        }
        let pass = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        let layout = ExecLayout::sequence(state, 1);
        let df_aux = scratch.dflash2.as_ref().map(|dsc| (&dsc.aux_verify, 0usize, 1));
        let mut fp = ForwardPass::Borrowed(&pass);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            &layout,
            core,
            scratch,
            token_buf,
            Logits::Last,
            Some(out_logits),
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
        Ok(pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Inkling2GraphState,
        batch_scratch: &Inkling2GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, batch_scratch, token_buf, out_logits)?.commit()
    }

    /// Encodes a continuous batch matching [`rows::DeviceGraph::encode_batch`]
    /// and returns the open [`ComputePass`] so [`rows`] can append sampling.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        layout: rows::Layout<'_, Inkling2GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        runs: Vec<(&Inkling2GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            sessions,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        exec_layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        ensure!(
            self.tok_embd_paged.is_none(),
            "batched decode over paged token_embd is unsupported"
        );
        for run in &exec_layout.runs {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched Inkling step exceeds session cache capacity"
            );
        }
        let pass = ctx.begin_concurrent()?;
        #[cfg(target_os = "linux")]
        pass.set_short();
        pass.set_label("decode rows");
        let mut fp = ForwardPass::Borrowed(&pass);
        self.encode_forward_rows_pass(
            ctx,
            &mut fp,
            exec_layout,
            &batch_scratch.core,
            sc,
            ids,
            Logits::All,
            None,
            false,
            false,
            None,
            None,
        )?;
        pass.memory_barrier()?;
        Ok(pass)
    }

    /// Encodes and commits a continuous batch of 1-token decode rows across
    /// `states` with host `tokens`, returning the in-flight [`PendingPass`].
    #[allow(dead_code)]
    pub(crate) fn encode_batch<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Inkling2GraphBatchScratch,
        states: &mut [&mut Inkling2GraphState],
        tokens: &[u32],
    ) -> Result<PendingPass<'c>> {
        let n = states.len();
        ensure!(n == tokens.len(), "batch states ({n}) != tokens ({})", tokens.len());
        ensure!(
            (1..=self.max_batch_rows()).contains(&n),
            "batch of {n} rows exceeds max_batch_rows {}",
            self.max_batch_rows()
        );
        check_tokens(tokens, self.cfg.vocab_unpadded)?;
        for st in states.iter_mut() {
            st.ensure_capacity(ctx, st.pos + 1)?;
        }
        let sc = &batch_scratch.scratch;
        sc.stage_tokens(tokens)?;
        let runs: Vec<ExecRun<'_>> = states
            .iter()
            .enumerate()
            .map(|(i, st)| ExecRun { state: &**st, offset: i, len: 1 })
            .collect();
        let exec_layout = ExecLayout { runs, total_len: n, sessions: true };
        let pass =
            self.encode_exec_layout(ctx, batch_scratch, &exec_layout, &sc.ids)?;
        pass.commit()
    }

    // --- Speculation (matching Inkling2Model's `crate::engine::Speculation`) ---

    /// Calibration target for confidence-gated DFlash2 heads.
    #[cfg(target_os = "linux")]
    #[allow(dead_code)]
    pub(crate) fn calibration_head(
        &mut self,
    ) -> Option<&mut crate::dflash2::DFlash2Weights> {
        self.dflash2.as_deref_mut()
    }

    /// Maximum draft tokens per speculative step (`0` when no drafter is loaded).
    #[allow(dead_code)]
    pub(crate) fn max_drafts(&self) -> usize {
        if self.dspark.is_some() || self.dflash2.is_some() { self.drafts } else { 0 }
    }

    /// Whether a zero-draft verify keeps DSpark's context whole across plain steps.
    #[allow(dead_code)]
    pub(crate) fn verifies_plain_steps(&self) -> bool {
        self.dspark.is_some() && self.dflash2.is_none()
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
            if layer.attn_rel_bias.ty != GgmlType::F32 {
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
            let global_grid = ik::attn_mu_split_grid_ex(
                pos_before,
                rows,
                false,
                self.cfg.window,
                use_bk64,
            );
            let swa_grid = ik::attn_mu_split_grid_ex(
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
                let next_global_grid = ik::attn_mu_split_grid_ex(
                    next_pos_est,
                    rows,
                    false,
                    self.cfg.window,
                    use_bk64,
                );
                let next_swa_grid = ik::attn_mu_split_grid_ex(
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

    #[allow(clippy::too_many_arguments)]
    fn encode_forward_rows_pass<'a, 'b>(
        &self,
        ctx: &'a MetalContext,
        fp: &mut ForwardPass<'a, 'b>,
        layout: &ExecLayout<'_>,
        core: &UnifiedScratch,
        sc: &Inkling2GraphScratch,
        ids: &Tensor,
        logits_mode: Logits,
        out_logits: Option<&Tensor>,
        capture_dspark: bool,
        verify_mode: bool,
        pos_gpu: Option<(&Tensor, usize)>,
        dflash2_aux: Option<(&Tensor, usize, usize)>,
    ) -> Result<()> {
        let rows = layout.total_len;
        let sessions = layout.sessions;
        const { assert!(scheduling::DEFAULT_MAX_BATCH <= 4) };
        ensure!(
            rows >= 1 && rows <= sc.max_rows,
            "forward_rows {rows} > {}",
            sc.max_rows
        );
        if !sessions {
            let st = layout.state_at(0);
            let pos0 = pos_gpu.map_or(st.pos, |(_, p)| p);
            ensure!(
                pos0 + rows <= st.capacity,
                "forward_rows pos {pos0} + {rows} > capacity {}",
                st.capacity
            );
        }
        let pos_param = pos_gpu.map(|(t, _)| {
            let (b, o) = t.binding();
            Param::Gpu(b, o)
        });
        let h = self.cfg.hidden;
        let row_elems = rows * h;

        // 1. Embedding + token_embd_norm.
        {
            let cp = fp.as_pass();
            let emb_src = if let Some(staged) = &sc.embed_staging {
                staged
            } else {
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
            }

            let layer = &self.layers[ip];
            let nh = self.cfg.n_head[ip];
            let nkv = self.cfg.n_head_kv[ip];
            let ext = self.cfg.rel_extent_of(ip);
            let has_msg = pass_idx > 0 && layer.loop_core.is_some();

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
                        |c| c.begin_concurrent(),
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
            let fused = |sub: usize| {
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

            let grouped = sessions && rows > 1 && self.cfg.rel_len <= 16;
            debug_assert!(!grouped || rows <= ATTN_SPLIT_MAX_ROWS);
            let table_for = |run: &ExecRun<'_>| -> Result<Cow<'_, Tensor>> {
                let rel = sc
                    .rel_table
                    .as_ref()
                    .context("rel_table scratch not allocated for unfused attention")?;
                if grouped && !fused(1) {
                    run.packed(rel, nh * ext)
                } else {
                    Ok(Cow::Borrowed(rel))
                }
            };
            let prepare = |run: &ExecRun<'_>, within: usize| -> Result<()> {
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
                        pos_param.unwrap_or(Param::U32(sub_pos0 as u32))
                    } else {
                        Param::U32(sub_pos0 as u32)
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
                for run in &layout.runs {
                    prepare(run, 0)?;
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
                        let mut pos = Param::U32(sub_pos0 as u32);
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
                        |c| c.begin_concurrent(),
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
            let slot_cache = &layout.state_at(0).slots[slot];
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
                    for run in &layout.runs {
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
            let has_mlx_moe =
                layer.gate_up_exps.mlx.is_some() || layer.down_exps.mlx.is_some();
            let use_moe_mu = !has_mlx_moe
                && moe_rows_use_mu(
                    rows,
                    ctx.matrix_units(),
                    layer.slotted_with_scales(),
                )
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
            let share_gate = sessions
                && !has_mlx_moe
                && cfg!(target_os = "linux")
                && matches!(layer.gate_up_exps.ty, GgmlType::Nvfp4 | GgmlType::Q8_0);
            let gate_grid =
                ik::GateGrid::new(layer.gate_up_exps.ty, self.cfg.ff_expert, sessions);
            let fused_router_bucket = (!sessions || share_gate)
                && !has_mlx_moe
                && moe_rows_fuse_router(rows, layer.slot_of.is_some())
                && !use_moe_mu
                && self.cfg.n_expert <= 256
                && self.cfg.n_expert_used <= 16;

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
                let gx_down =
                    if matches!(layer.down_exps.ty, GgmlType::Nvfp4 | GgmlType::Q8_0) {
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

            let fuse_decode_sconv4 =
                (rows == 1 || sessions) && self.cfg.sconv_l_cache == 4 && tr.is_none();
            let use_scalar_moe = sessions
                || rows == 1
                || (layer.slot_of.is_some() && !use_moe_mu && !use_moe_sgemm);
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
                            bail!(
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
                if !parallel_sconv {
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
                    for run in &layout.runs {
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

        let cp = fp.as_pass();
        let compute_logits = logits_mode != Logits::None;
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
                if !compute_logits {
                    cp.level_barrier(&[dst_aux])?;
                }
            }
            if compute_logits {
                let (count, raw, logits) = match logits_mode {
                    Logits::All if sessions => (rows, &sc.logits_raw, &core.batch_logits),
                    Logits::All if verify_mode => {
                        let vs = sc.verify.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("verify logits requested without scratch")
                        })?;
                        (rows, &vs.logits_raw, &vs.logits)
                    }
                    Logits::All => {
                        if let Some(vs) =
                            sc.verify.as_ref().filter(|v| rows <= v.max_rows)
                        {
                            (rows, &vs.logits_raw, out_logits.unwrap_or(&vs.logits))
                        } else {
                            ensure!(
                                rows <= sc.logits_raw.shape()[0],
                                "Logits::All rows {rows} exceeds logits_raw capacity {}",
                                sc.logits_raw.shape()[0]
                            );
                            (
                                rows,
                                &sc.logits_raw,
                                out_logits.unwrap_or(&core.batch_logits),
                            )
                        }
                    }
                    Logits::Last => {
                        (1, &sc.logits_raw, out_logits.unwrap_or(&core.logits))
                    }
                    Logits::None => unreachable!(),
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
}

fn read_recurrent(
    cfg: &Config,
    kv_format: KvFormat,
    ctx: &MetalContext,
    r: &mut dyn Read,
) -> Result<Inkling2GraphSnapshot> {
    let pos = checkpoint::read_position(r, cfg.context_length)?;
    let bytes = snapshot_bytes_for_cfg(cfg, pos, kv_format);
    let recurrent = checkpoint::read_tensor(ctx, r, bytes, DType::I8)?;
    expect_layout_end(r, "Inkling snapshot")?;
    Ok(Inkling2GraphSnapshot {
        pos,
        recurrent,
        dspark_f_rnn: None,
        dspark_pos: 0,
        dflash2: None,
    })
}

/// Per-slot KV cache and causal short-convolution states.
struct SlotCache {
    swa: bool,
    slots: usize,
    k: Tensor,
    v: Tensor,
    k_hist: Tensor,
    v_hist: Tensor,
    attn_hist: Tensor,
    ffn_hist: Tensor,
}

/// Snapshot of the live sliding windows and short-convolution histories in disk
/// order, stored on GPU for single-pass copy transfers. The two drafters, when
/// present, keep their own in-memory state.
#[derive(Clone)]
pub(crate) struct Inkling2GraphSnapshot {
    pos: usize,
    recurrent: Tensor,
    dspark_f_rnn: Option<Tensor>,
    dspark_pos: usize,
    dflash2: Option<Rc<crate::dflash2::DFlash2Snapshot>>,
}

impl Inkling2GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Snapshot payload size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        let ds = self.dspark_f_rnn.as_ref().map_or(0, Tensor::byte_len);
        let df2 = self.dflash2.as_ref().map_or(0, |d| d.bytes());
        self.recurrent.byte_len() + ds + df2
    }

    /// Disk serialization segment layout matching
    /// [`Inkling2GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        ensure!(
            self.dspark_f_rnn.is_none() && self.dflash2.is_none(),
            "Inkling assistant state cannot be persisted"
        );
        Ok(checkpoint::layout(self.pos, [&self.recurrent]))
    }
}

enum Transfer {
    Save,
    Restore,
}

/// Per-session KV caches, short-convolution histories, drafter state, and
/// sequence position for [`Inkling2GraphExec`].
pub(crate) struct Inkling2GraphState {
    id: u64,
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    slots: Vec<SlotCache>,
    window: usize,
    histories: Tensor,
    dspark: Option<DsparkState>,
    dflash2: Option<crate::dflash2::DFlash2State>,
    hybrid: Option<crate::dflash2::HybridDrafter>,
    last_draft_dflash2: bool,
    last_verified_dflash2: bool,
    last_dflash2_drafts: Vec<u32>,
}

impl Inkling2GraphState {
    fn base(
        ctx: &MetalContext,
        cfg: &Config,
        cap: usize,
        max_cap: usize,
        swa_slots: usize,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let hist_len = cfg.sconv_l_cache - 1;
        let size = recurrent_bytes_for_rows(cfg, 0, kv_format) / DType::F32.size();
        let histories = Tensor::zeros(ctx, &[size], DType::F32)?;
        let mut cursor = 0;
        let mut history = |width: usize| -> Result<Tensor> {
            let view = histories.view(cursor, &[hist_len, width])?;
            cursor += hist_len * width;
            Ok(view)
        };
        let mut short = None;
        if swa_slots == ATTN_ROWS {
            let mut width = 0;
            let mut dtype = DType::F16;
            for p in (0..cfg.n_visits).map(|slot| cfg.phys_of_slot(slot)) {
                if cfg.swa[p] {
                    let (ty, row) = ik::kv_cache_layout(kv_format, cfg.kv_width(p))?;
                    (dtype, width) = (ty, width + row);
                }
            }
            if width > 0 {
                short = Some(Tensor::zeros(ctx, &[2 * swa_slots * width], dtype)?);
            }
        }
        let mut offset = 0;
        let mut slots = Vec::with_capacity(cfg.n_visits);
        for slot in 0..cfg.n_visits {
            let p = cfg.phys_of_slot(slot);
            let swa = cfg.swa[p];
            let n_slots = if swa { swa_slots } else { cap };
            let kw = cfg.kv_width(p);
            let (dtype, row) = ik::kv_cache_layout(kv_format, kw)?;
            let h = cfg.hidden;
            let mut kv = || {
                let shape = [n_slots, row];
                if let Some(slab) = short.as_ref().filter(|_| swa) {
                    let view = slab.view(offset, &shape)?;
                    offset += n_slots * row;
                    Ok(view)
                } else {
                    Tensor::zeros(ctx, &shape, dtype)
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
        static NEXT_STATE_ID: AtomicU64 = AtomicU64::new(1);
        Ok(Self {
            id: NEXT_STATE_ID.fetch_add(1, Ordering::Relaxed),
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

    fn use_dflash2(&self) -> bool {
        if self.dflash2.is_none() {
            return false;
        }
        match &self.hybrid {
            Some(h) => h.active() == crate::dflash2::DrafterKind::DFlash2,
            None => true,
        }
    }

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

    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
        if let Some(h) = &self.hybrid {
            h.invalidate_mtp();
        }
    }

    /// Resets the state to position 0 and clears all short-convolution
    /// histories and drafter states.
    pub(crate) fn reset(&mut self) -> Result<()> {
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

    /// Clamps the state back to `pos`. Short-conv histories are not rewound;
    /// restore from a snapshot when rewinding recurrent state.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Rewinds the position cursor to `pos` (failing if `pos > self.pos`).
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    /// Grows global KV caches (and short local rings on their first growth) so
    /// at least `tokens` positions fit.
    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        tokens: usize,
    ) -> Result<()> {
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
                ensure!(self.pos <= s.slots, "cannot grow a wrapped cache");
                // Same element type and row as before: f16 or packed q8.
                let shape = [slots, s.k.shape()[1]];
                let k = Tensor::uninit(ctx, &shape, s.k.dtype())?;
                let v = Tensor::uninit(ctx, &shape, s.v.dtype())?;
                pending.push((s, k, v));
            }
            if self.pos > 0 && !pending.is_empty() {
                let pass = ctx.begin_concurrent()?;
                for (s, k, v) in &pending {
                    let bytes = self.pos * (s.k.byte_len() / s.slots);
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

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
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

    /// Captures a snapshot of all sliding-window rings, short-conv histories,
    /// and drafter states at `self.pos`.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Inkling2GraphSnapshot> {
        let size = self.recurrent_ranges(self.pos).map(|(_, _, n)| n).sum();
        let recurrent = Tensor::uninit(ctx, &[size], DType::I8)?;
        self.transfer_recurrent(ctx, self.pos, &recurrent, Transfer::Save)?;
        let (dspark_f_rnn, dspark_pos) = match &self.dspark {
            Some(ds) => (Some(clone_tensor(ctx, &ds.f_rnn_last)?), ds.pos),
            None => (None, 0),
        };
        let dflash2 =
            self.dflash2.as_ref().map(|d| d.snapshot(ctx).map(Rc::new)).transpose()?;
        Ok(Inkling2GraphSnapshot {
            pos: self.pos,
            recurrent,
            dspark_f_rnn,
            dspark_pos,
            dflash2,
        })
    }

    /// Short-conv histories cannot be reconstructed at arbitrary past positions.
    pub(crate) fn snapshot_at(
        &self,
        _ctx: &MetalContext,
        _pos: usize,
        _fed_from: usize,
    ) -> Result<Option<Inkling2GraphSnapshot>> {
        Ok(None)
    }

    /// Whether [`Self::snapshot_at`] can reconstruct historical windows.
    pub(crate) fn can_snapshot_at(&self) -> bool {
        false
    }

    /// Restores sliding-window rings, short-conv histories, drafter states,
    /// and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        ctx: &MetalContext,
        snapshot: &Inkling2GraphSnapshot,
    ) -> Result<()> {
        self.ensure_capacity(ctx, snapshot.pos)?;
        self.transfer_recurrent(
            ctx,
            snapshot.pos,
            &snapshot.recurrent,
            Transfer::Restore,
        )?;
        if let (Some(ds), Some(f_src)) = (&mut self.dspark, &snapshot.dspark_f_rnn) {
            host_copy(f_src, &ds.f_rnn_last, f_src.byte_len());
            ds.pos = snapshot.dspark_pos;
        }
        if let (Some(dst), Some(df_snap)) = (&mut self.dflash2, &snapshot.dflash2) {
            dst.restore(ctx, df_snap)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.reset_for_generation();
        }
        self.pos = snapshot.pos;
        self.last_draft_dflash2 = self.dflash2.is_some();
        self.last_verified_dflash2 = self.dflash2.is_some();
        self.last_dflash2_drafts.clear();
        Ok(())
    }

    /// Disk serialization layout of the live sliding-window rings and
    /// short-conv histories.
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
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

    /// Visits global-layer KV prefix rows for disk session tier persistence.
    pub(crate) fn visit_prefix(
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

    /// Copies the first `tokens` global KV rows (and drafter context) from
    /// `from` into `self` and sets `self.pos = tokens`.
    pub(crate) fn copy_prefix_from(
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
            ensure!(
                dst.k.dtype() == src.k.dtype() && dst.k.shape()[1] == src.k.shape()[1],
                "copy_prefix between K/V caches of different formats"
            );
            let bytes = tokens * (dst.k.byte_len() / dst.slots);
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
                argmax_val: Tensor::zeros(ctx, &[mv, 64], DType::F32)?,
                argmax_idx: Tensor::zeros(ctx, &[mv, 64], DType::U32)?,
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
                    ik::ATTN_SPLIT_MAX_CHUNKS,
                    ik::PARTIAL_WIDTH,
                ],
                DType::F32,
            )?,
            attn_out: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            attn_gate: Tensor::zeros(ctx, &[r, max_qw], DType::F32)?,
            wo_out: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            ffn_normed: Tensor::zeros(ctx, &[r, h], DType::F32)?,
            router_logits: Tensor::zeros(ctx, &[r, cfg.n_expert], DType::F32)?,
            exp_ids: Tensor::zeros(ctx, &[r * k_exp], DType::U32)?,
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
#[path = "../../tests/unit/graph_ir/inkling2_kv_q8.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/graph_ir/inkling2_memory_diet.rs"]
mod memory_diet_tests;

#[cfg(test)]
#[path = "../../tests/unit/graph_ir/inkling2_exec.rs"]
mod route_tests;
