//! Standalone Graph IR execution engine for Mistral 5 Nano Preview
//! (`mistral5_nano`), driven directly from a validated [`ModelGraphSpec`] and
//! consolidated NemoChonk safetensors shards.
//!
//! This module drives Lily's native `mistral5*.comp` Vulkan shaders directly
//! via `ctx.pipeline(...)`, with zero dependency on `crate::mistral5::Nano`
//! or its private submodules.
//!
//! All trunk features and fast paths from the dedicated Mistral 5 Nano backend
//! are preserved verbatim:
//! - 44-block wide-residual (`3` streams) topology with GDP linear attention
//!   (`32` recurrent blocks), DSA sparse NoPE attention (`8` KV layers, top-2048
//!   selection), latent MXFP4 shortcut-MoE (`28` MoE layers, `512` experts,
//!   top-10 routing), and SquaredReLU tanh-16 FFN (`w1`/`w2`).
//! - Concurrent mixer + shortcut-MoE scheduling (`begin_concurrent` /
//!   `set_short` / `resume_serial`) for resident short steps (`<= 4` rows).
//! - Block-0 FP32 guard: wide BF16 matrix splitting (`nano_split` /
//!   `nano_matrix` / `nano_matrix_r16` / `nano_mx_fast`) begins at block 1
//!   because block 0's recurrent state feeds every downstream router.
//! - Row-factor and kernel overrides (`LILY_NANO_LINEAR_R`, `LILY_NANO_GDP_R`,
//!   `LILY_NANO_EXPERT_R`, `LILY_NANO_MX_FAST`, `LILY_NANO_MATRIX`,
//!   `LILY_NANO_MATRIX_R16`, `LILY_NANO_MQA_SPLIT`, `LILY_PREFILL_CHUNK`,
//!   `LILY_EXPERT_SLOTS`).
//! - Resident, per-layer LRU cached (`Cached`), and shared-staging (`Shared`)
//!   MXFP4 expert bank placements matching low-RAM M4 and 128 GB M5 Max.
//! - Continuous batching via [`crate::engine::rows::BatchScratch`] and
//!   [`crate::engine::rows::Layout`], including replay-checkpoint verify paths
//!   (`nano_conv_verify`, `nano_gdp_verify`) when unused scratch permits.
//! - ANE GDP prefill offload via [`crate::ane_ffn::group::ProjectionGroup`]
//!   (`ane_window`, `set_ane_min_rows`, `finish_ane_calibration`, semaphore
//!   quarantine on mid-encode errors, and persistence format tagging).
//! - Speculative decoding (MTP layer `mtp_layers.0`, Q4 `DraftHead`,
//!   `begin_indirect_gate` confidence-gated draft chains, and `verify_rows` /
//!   `finish_rows` rollback) matching `crate::mistral5::Nano`.

#![cfg(target_os = "linux")]

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read as IoRead, Seek, SeekFrom};
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use half::f16;
use rayon::prelude::*;

use crate::ane::{DRM_ANE_ABI_V3, DRM_ANE_CHIP_H17, probe_devices};
use crate::ane_ffn::{
    AneQuant, DEFAULT_PENDING_RING, PendingRing, estimate_linear_resident_bytes,
    group::ProjectionGroup, parse_bool_env, resolve_prefill_config_with_default,
};
use crate::ane_hwx::{AneTarget, Fp16Projection, surface_alloc_bytes};
use crate::engine::{
    Draw, LoadOptions, PrefixVisitor, ScratchApi, Segment, cache, checkpoint,
    expect_layout_end, memory, prefill,
    rows::{self, Layout},
    scheduling,
};
use crate::graph_ir::scratch::UnifiedScratch;
use crate::graph_ir::spec::ModelGraphSpec;
use crate::kernels::fp4_moe::{
    Fp4ProjAct, dispatch_fp4_expert_plan, dispatch_mxfp4_split_proj,
    fp4_single_pass_enabled, is_single_pass_verify,
};
use crate::kernels::sample::{
    DraftDists, SamplerScratch, SamplingParams, VerifyBarriers, VerifySampling,
    draft_params, draft_step, sample_draft_f32, sample_draft_prob_f32, sample_f32,
};
use crate::kernels::spec::spec_draft_gate_many;
use crate::metal::{
    Buffer, ComputePass, EncodedPass, GpuBuffer, Grid, MetalContext, MslVersion, Param,
    PendingPass,
};
use crate::mistral5::{ARCH, CONTEXT, VOCAB, candidate, config};
use crate::safetensors::{Checkpoint, SafetensorsDType as Kind, TensorMeta};
use crate::sha256;
use crate::spec::accept::RollbackState;
use crate::spec::control::{MAX_COPY, NARROW_COPY, draft_gate_env, verified_prefix};
use crate::spec_control;
use crate::tensor::{DType, Tensor};

/// Hybrid layer pattern for Mistral 5 Nano Preview (72 entries: 44 blocks + 28 `E`).
const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const DIM: usize = 3072;
const DENSE_FF: usize = 12288;
const N_HEADS: usize = 16;
const N_KV_HEADS: usize = 1;
const HEAD_DIM: usize = 256;
const EOS_TOKEN_ID: u32 = 2;

const ROWS: usize = 8;

const MOE_LAYERS: usize = 28;
const EXPERT_BYTES: u64 = 2 * 4096 * (384 + 24);
const EXPERT_WIDTH: usize = 10 * 4096;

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
// Sharded exact radix top-2048 selection scratch (matching `radix_select.glsl`):
// up to SELECT_MAX_TOTAL_SHARDS active (row, shard) 2048-bin histograms,
// per-row 40-word metadata (threshold + up to 32 shard offsets), and up to
// SELECT_MAX_SURVIVORS uvec2(key, idx) ordered survivors per row.
const SELECT_HIST_BINS: usize = 2048;
const SELECT_MAX_SHARDS_PER_ROW: usize = 16;
const SELECT_MAX_TOTAL_SHARDS: usize = 128;
const SELECT_META_STRIDE: usize = 40;
const SELECT_MAX_SURVIVORS: usize = 8192;
// Crossover measured on M5/M5U: the 12-bit candidate-compacted single-WG
// kernel runs in 12–28 us up to 16K, beating the 4-dispatch sharded path's
// fixed barrier overhead until >= 16K (short runs) or >= 24K (32-row prefill).
const SELECT_SHARD_MIN_LEN_SHORT: usize = 16384;
const SELECT_SHARD_MIN_LEN_WIDE: usize = 24576;
const RECURRENT: usize = 32 * GDP_WORDS;
const KV_WIDTHS: [usize; 3] = [256, 256, 128];
const KV_LAYERS: usize = 8;
const KV_TENSORS: usize = KV_LAYERS * 3;
const LAYER_BYTES: usize = (256 + 256 + 128) * 4;
const TOKEN_BYTES: usize = KV_LAYERS * LAYER_BYTES;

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
fn nano_mqa_split_enabled() -> bool {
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

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.parse().ok()
}

/// Number of histogram/gather shards per row for exact sparse index selection.
/// Returns `1` to use the single-workgroup `nano_select` kernel when context
/// length or scratch budget does not justify the multi-dispatch sharded path.
fn nano_select_shards(end: usize, row_span: usize) -> usize {
    let min_len = if row_span <= ROWS {
        SELECT_SHARD_MIN_LEN_SHORT
    } else {
        SELECT_SHARD_MIN_LEN_WIDE
    };
    if end < min_len || row_span == 0 || row_span > ane::SCORE_ROWS {
        return 1;
    }
    let by_len = end / 2048;
    let by_budget = SELECT_MAX_TOTAL_SHARDS / row_span;
    by_len.min(by_budget).clamp(1, SELECT_MAX_SHARDS_PER_ROW)
}

/// Each pending token plus one draft needs two activation rows and one
/// checkpoint. Borrow only the unused tail of a prefill buffer.
fn replay_slots(words: usize, width: usize) -> usize {
    (words / (RECURRENT + 2 * width)).min(scheduling::DEFAULT_MAX_BATCH).min(ROWS / 2)
}

/// Only two-token runs write checkpoints; their starts are at least two rows
/// apart even when interleaved with singletons.
pub(crate) fn replay_offset(packed: usize) -> usize {
    packed / 2 * RECURRENT
}

// MTP key j consumes token j+1. A prefix of length n contains n-1
// such pairs. Never persist a speculative entry just past that prefix.
fn kv_len(j: usize, tokens: usize) -> usize {
    tokens.saturating_sub(usize::from(j >= KV_TENSORS)) * KV_WIDTHS[j % 3]
}

fn check_mtp_config(dir: &Path) -> Result<()> {
    let p: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("params.json"))?)?;
    let expected = serde_json::json!({"mtp":{
        "n_layers":1,"depth":3,"target_activation_layers":"-1","norm_strategy":"megatron",
        "is_moe":true,"nope":"nope","shortcut_moe":true,
        "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"rope_head_dim":0}
    }});
    fn check(p: &serde_json::Value, want: &serde_json::Value, key: &str) -> Result<()> {
        if let Some(fields) = want.as_object() {
            for (k, v) in fields {
                check(
                    p.get(k).with_context(|| {
                        format!("Mistral 5 Nano requires {key}.{k}")
                    })?,
                    v,
                    &format!("{key}.{k}"),
                )?;
            }
        } else {
            ensure!(
                p == want,
                "unsupported Mistral 5 Nano {key}: expected {want}, got {p}"
            );
        }
        Ok(())
    }
    check(&p, &expected, "params")
}

/// ANE GDP prefill offload mirroring `crate::mistral5::model::ane`.
///
/// `crate::mistral5::model` and `crate::mistral5::weights` are private to
/// `crate::mistral5`, so this standalone executor reuses
/// [`ProjectionGroup`] directly while keeping the exact same budget, layout,
/// cache-tag, and quarantine policy.
mod ane {
    use super::*;

    pub(super) const MAX_ROWS: usize = 1024;
    pub(super) const SCORE_ROWS: usize = 32;
    pub(super) const SPLIT_WORDS: usize = 10 * 4096;
    const INPUT: usize = DIM;
    pub(super) const GDP_WIDTHS: [usize; 4] = [3072, 9216, 4608, 1536];
    const OUTPUT: usize = GDP_WIDTHS[0] + GDP_WIDTHS[1] + GDP_WIDTHS[2] + GDP_WIDTHS[3];

    pub(super) struct Prefill {
        pub(super) layers: Vec<Option<RefCell<ProjectionGroup>>>,
        pub(super) min_rows: usize,
        pub(super) driver_key: String,
        pub(super) non_vulkan: usize,
        pub(super) cache_tag: String,
    }

    impl Prefill {
        pub(super) fn quarantine(&self) {
            for layer in self.layers.iter().flatten() {
                layer.borrow().quarantine();
            }
        }
    }

    pub(super) fn extra_scratch(rows: usize) -> u64 {
        if rows * SPLIT_WORDS >= SCORE_ROWS * CONTEXT {
            return rows as u64 * (576 << 10);
        }
        (rows.saturating_sub(ROWS) as u64 * (640 << 10))
            + (rows.min(SCORE_ROWS).saturating_sub(ROWS) * CONTEXT * 4) as u64
    }

    pub(super) fn matrix_enabled(units: bool, setting: Option<&str>) -> bool {
        units && setting.is_none_or(|v| parse_bool_env(v) == Some(true))
    }

    fn width_fits(rows: usize, spare: u64) -> bool {
        rows.is_power_of_two()
            && (ROWS..=MAX_ROWS).contains(&rows)
            && extra_scratch(rows) <= spare
    }

    pub(super) fn gpu_width(wide: bool, spare: u64, requested: Option<usize>) -> usize {
        if let Some(rows) = requested
            && width_fits(rows, spare)
        {
            return rows;
        }
        if wide {
            [1024, 512, 256, 128, 64, 32]
                .into_iter()
                .find(|&rows| extra_scratch(rows) <= spare)
                .unwrap_or(ROWS)
        } else {
            ROWS
        }
    }

    pub(super) fn defaults(wide: bool, rows: usize) -> (usize, usize) {
        if wide && rows == MAX_ROWS { (512, 12) } else { (32, 8) }
    }

    pub(super) fn plan(
        ctx: &MetalContext,
        w: &Weights,
        placement: Placement,
        spare: u64,
        host_spare: u64,
        reserved: u64,
        wide: bool,
    ) -> (usize, Option<Prefill>) {
        if placement != Placement::Resident {
            return (placement.rows(), None);
        }
        let gpu = gpu_width(wide, spare, env_usize("LILY_PREFILL_CHUNK"));
        let env = std::env::var("LILY_ANE_PREFILL").ok();
        let Some(cfg) = resolve_prefill_config_with_default(
            env.as_deref(),
            None,
            wide && gpu >= 32,
            AneQuant::Fp16,
        ) else {
            return (gpu, None);
        };
        let rows =
            env_usize("LILY_ANE_PREFILL_M").unwrap_or(if wide { gpu } else { 128 });
        let (default_min, max_layers) = defaults(wide, rows);
        let min_rows = env_usize("LILY_ANE_PREFILL_MIN_ROWS").unwrap_or(default_min);
        let cap =
            env_usize("LILY_ANE_PREFILL_LAYERS").unwrap_or(max_layers).min(max_layers);
        if !width_fits(rows, spare) || !(2..=rows).contains(&min_rows) {
            eprintln!(
                "Nano ANE: unavailable prefill width {rows} or minimum {min_rows}, using GPU"
            );
            return (gpu, None);
        }
        if cfg.quant != AneQuant::Fp16 {
            eprintln!("Nano ANE: only FP16 prefill is supported, using GPU");
            return (gpu, None);
        }
        let ram = memory::available_memory()
            .map_or(spare, |n| n.saturating_sub(reserved + (12 << 30)));
        let scratch = extra_scratch(rows);
        match load(
            ctx,
            w,
            rows,
            min_rows,
            cap,
            spare - scratch,
            host_spare.min(ram).saturating_sub(scratch),
        ) {
            Ok(ane) => (rows, Some(ane)),
            Err(e) => {
                eprintln!("Nano ANE: {e:#}, using GPU");
                (gpu, None)
            }
        }
    }

    fn load(
        ctx: &MetalContext,
        w: &Weights,
        rows: usize,
        min_rows: usize,
        cap: usize,
        mut gpu: u64,
        mut spare: u64,
    ) -> Result<Prefill> {
        let start = Instant::now();
        let caps = ctx.external_interop_caps();
        ensure!(
            caps.dma_buf
                && caps.queue_family_foreign
                && caps.sync_file_import
                && caps.sync_file_export
                && std::env::var("LILY_ANE_NO_DMABUF").as_deref() != Ok("1"),
            "requires dma-buf and sync file interop"
        );
        let dev = probe_devices()?
            .into_iter()
            .find(|d| {
                d.abi_version == DRM_ANE_ABI_V3
                    && d.supports_h16_dmabuf_sync()
                    && d.wedged != Some(true)
                    && AneTarget::from_chip_family(d.chip_family).is_ok()
            })
            .context("no healthy ANE with sync file support")?;
        let mut multi = dev.chip_family == DRM_ANE_CHIP_H17
            && dev.drm_minor >= 3
            && std::env::var("LILY_NANO_ANE_MULTI_OUTPUT").as_deref() == Ok("1");
        let quant = AneQuant::Fp16;
        let estimate = estimate_linear_resident_bytes(quant, INPUT, OUTPUT, rows);
        let mut layers: Vec<_> = (0..w.blocks.len()).map(|_| None).collect();
        let mut n = 0;
        let surfaces = (surface_alloc_bytes(INPUT, rows)
            + surface_alloc_bytes(OUTPUT, rows)) as u64;
        let mut non_vulkan = 0;
        for (slot, b) in layers.iter_mut().zip(&w.blocks).rev() {
            if b.ffn.as_ref().is_none_or(|f| f.routed.is_none()) {
                continue;
            }
            let Some(AttentionW { proj, mixer: MixerW::Gdp(gdp), .. }) = &b.attention
            else {
                continue;
            };
            if n >= cap || gpu < surfaces || spare < estimate + (768 << 20) {
                break;
            }
            let mut weights = Vec::with_capacity(INPUT * OUTPUT);
            for (t, width) in
                [&proj.q, &proj.k, &proj.v, &gdp.gate].into_iter().zip(GDP_WIDTHS)
            {
                ensure!(t.numel() == width * INPUT, "invalid GDP projection shape");
                weights.par_extend(
                    t.to_f32()?.into_par_iter().map(|w| f16::from_f32(w).to_bits()),
                );
            }
            let compile = |widths: &[usize]| {
                let mut offset = 0;
                let projections: Vec<_> = widths
                    .iter()
                    .map(|&channels| {
                        let start = offset;
                        offset += channels * INPUT;
                        Fp16Projection {
                            input: 0,
                            channels,
                            weights: &weights[start..offset],
                            bias: None,
                        }
                    })
                    .collect();
                ProjectionGroup::compile(ctx, &dev, rows, &[INPUT], &projections)
            };
            let program = if multi {
                match compile(&GDP_WIDTHS) {
                    Ok(program) => program,
                    Err(e) if n == 0 => {
                        eprintln!(
                            "Nano ANE: multi-output unavailable ({e:#}), using packed output"
                        );
                        multi = false;
                        compile(&[OUTPUT])?
                    }
                    Err(e) => {
                        eprintln!(
                            "Nano ANE: stopping at {n} multi-output layers ({e:#})"
                        );
                        break;
                    }
                }
            } else {
                compile(&[OUTPUT])?
            };
            let (imported, other) = program.resident_bytes();
            let bytes = imported + other;
            if bytes > spare || imported > gpu {
                break;
            }
            gpu -= imported;
            spare -= bytes;
            non_vulkan += other as usize;
            *slot = Some(RefCell::new(program));
            n += 1;
        }
        ensure!(n > 0, "no GDP programs fit");
        let precision = quant.name();
        let layout = if multi { "multi-output" } else { "packed" };
        let tag = if multi { "-multi" } else { "" };
        eprintln!(
            "Nano ANE: {n} GDP programs, {precision}, {layout}, {min_rows}..={rows} rows, dma-buf + sync_fd, {:.2} GB outside Vulkan, loaded in {:.2}s",
            non_vulkan as f64 / 1e9,
            start.elapsed().as_secs_f64()
        );
        Ok(Prefill {
            layers,
            min_rows,
            non_vulkan,
            driver_key: format!(
                "{}-{}-{}.{}-{}-{:x}",
                dev.driver_name,
                dev.chip_family,
                dev.drm_major,
                dev.drm_minor,
                dev.abi_version,
                dev.cap_flags,
            ),
            cache_tag: format!("-ane{tag}-late-{precision}-{n}-{rows}-{min_rows}"),
        })
    }
}

/// MTP draft head, indirect-gate confidence chain, and rollback scratch
/// mirroring `crate::mistral5::model::spec`.
mod spec {
    use super::*;

    /// The checkpoint trains three chained predictions. ContextCopy can
    /// supply more rows without running the neural head beyond its depth.
    pub(super) const MAX_DRAFTS: usize = 3;

    /// An extra row holds a GDP checkpoint, logits and, beyond eight rows,
    /// an indexer score vector and graph intermediates. Reserve a round 40 MiB.
    pub(super) fn extra_scratch(limit: usize) -> u64 {
        limit.saturating_sub(MAX_DRAFTS) as u64 * (40 << 20)
    }

    pub(super) fn copy_window(spare: u64) -> usize {
        if spare >= extra_scratch(MAX_COPY) {
            MAX_COPY
        } else if spare >= extra_scratch(NARROW_COPY) {
            NARROW_COPY
        } else {
            MAX_DRAFTS
        }
    }

    /// Use Lily's native MTP tail thresholds. Raw softmax maxima are
    /// independent of the sampled token at that position, so trimming leaves
    /// its proposal law intact. Always verify the first proposal, even when
    /// confidence is low.
    pub(super) fn gated_len(tail: &[f32]) -> usize {
        1 + tail.iter().zip([0.4, 0.3]).take_while(|(p, floor)| **p >= *floor).count()
    }

    /// A second, smaller copy of the vocabulary projection for proposals.
    /// The target always checks them with the original BF16 matrix.
    pub(super) struct DraftHead {
        codes: Tensor,
        scales: Tensor,
        rows: usize,
    }

    impl DraftHead {
        pub(super) const BYTES: u64 = (VOCAB * DIM / 32 * 20) as u64;

        pub(super) fn pack(ctx: &MetalContext, weights: &Tensor) -> Result<Self> {
            let rows = weights.shape()[0];
            ensure!(
                weights.shape() == [rows, DIM]
                    && rows.is_multiple_of(4)
                    && (rows <= 131072 || rows == VOCAB),
                "invalid Nano draft matrix"
            );
            let blocks = rows * DIM / 32;
            let head = Self {
                codes: Tensor::zeros(ctx, &[blocks * 4], DType::U32)?,
                scales: f32s(ctx, blocks)?,
                rows,
            };
            let g = Graph { split: None, ctx, pass: ctx.begin()?, rows: 1 };
            g.run(
                "nano_pack_draft",
                &[weights, &head.codes, &head.scales],
                &[],
                head.grid(),
                128,
            )?;
            g.pass.commit_wait()?;
            Ok(head)
        }

        fn grid(&self) -> (usize, usize) {
            (self.rows.min(131072) / 4, self.rows.div_ceil(131072))
        }

        pub(super) fn project(
            &self,
            g: &Graph<'_>,
            x: &Tensor,
            y: &Tensor,
        ) -> Result<()> {
            g.run(
                "nano_draft",
                &[&self.codes, &self.scales, x, y],
                &[],
                self.grid(),
                128,
            )
        }
    }

    const GATE_SLOTS: usize = 64;
    const GATE_WORDS: usize = GATE_SLOTS * 3;
    const CONTINUE: [f32; 2] = [0.5, 0.8];

    fn executed(confidence: &[f32]) -> usize {
        1 + confidence
            .iter()
            .zip(CONTINUE)
            .take_while(|(p, limit)| **p >= *limit)
            .count()
    }

    pub(super) struct MtpScratch {
        pub(super) grids: Tensor,
        pub(super) indirect: Tensor,
        pub(super) hidden: Tensor,
        pub(super) residual: Tensor,
        pub(super) replay: Tensor,
        pub(super) logits: Tensor,
        pub(super) draws: Tensor,
        pub(super) proposals: Tensor,
        pub(super) dists: DraftDists,
        pub(super) confidence: Tensor,
        pub(super) sums: Tensor,
    }

    impl MtpScratch {
        pub(super) fn new(
            ctx: &MetalContext,
            limit: usize,
            prefill: usize,
        ) -> Result<Self> {
            let rows = limit + 1;
            Ok(Self {
                hidden: f32s(ctx, rows * DIM)?,
                residual: f32s(ctx, rows.max(prefill) * DIM)?,
                replay: f32s(ctx, limit * RECURRENT)?,
                logits: f32s(ctx, rows * VOCAB)?,
                draws: Tensor::zeros(ctx, &[rows], DType::U32)?,
                proposals: Tensor::zeros(ctx, &[MAX_DRAFTS], DType::U32)?,
                dists: DraftDists::new(ctx, limit)?,
                grids: Tensor::zeros(
                    ctx,
                    &[(MAX_DRAFTS - 1) * GATE_WORDS],
                    DType::U32,
                )?,
                indirect: Tensor::zeros(
                    ctx,
                    &[(MAX_DRAFTS - 1) * GATE_WORDS],
                    DType::U32,
                )?,
                confidence: f32s(ctx, MAX_DRAFTS + 1)?,
                sums: f32s(ctx, crate::kernels::elementwise::ARGMAX_GROUPS)?,
            })
        }
    }

    pub(super) struct Verified {
        pub(super) draws: Vec<u32>,
        pub(super) step: usize,
        pub(super) params: SamplingParams,
        pub(super) next: usize,
        pub(super) confirmed: usize,
    }

    impl Mistral5GraphState {
        pub(super) fn previous(&self) -> Result<Tensor> {
            self.recurrent.view(RECURRENT, &[DIM])
        }
    }

    impl Graph<'_> {
        pub(super) fn copy(&self, from: &Tensor, to: &Tensor) -> Result<()> {
            ensure!(from.byte_len() == to.byte_len(), "Nano copy size mismatch");
            let (a, i) = from.binding();
            let (b, j) = to.binding();
            self.pass.copy_buffer(a, i, b, j, from.byte_len())
        }

        pub(super) fn rms(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<()> {
            self.run("nano_norm", &[x, w, w, y], &[DIM, 0], (1, 1), 256)
        }

        /// Append only exact pairs from this target chunk. For a chunk at
        /// position zero the first token has no predecessor. The final target
        /// row stays in the session for a later token, including after restore.
        pub(super) fn catch_up(
            &mut self,
            m: &MtpW,
            embedding: &Tensor,
            state: &Mistral5GraphState,
            s: &Mistral5GraphScratch,
            tokens: &Tensor,
            hidden: &Tensor,
        ) -> Result<()> {
            let skip = usize::from(state.pos == 0);
            let prev = state.previous()?;
            let last = hidden.view((self.rows - 1) * DIM, &[DIM])?;
            self.rows -= skip;
            if self.rows != 0 {
                let inputs = tokens.view(skip, &[self.rows])?;
                self.run(
                    "nano_mtp_input",
                    &[embedding, &inputs, &prev, hidden, &m.norm_e, &m.norm_h, &s.wide],
                    &[skip],
                    (2, 1),
                    256,
                )?;
                self.pass.memory_barrier()?;
                let residual =
                    &s.spec.as_ref().context("missing Nano MTP scratch")?.residual;
                self.linear(&m.linear, &s.wide, residual, false)?;
                self.copy(&last, &prev)?;
                self.pass.memory_barrier()?;
                self.rms(residual, &m.attention_norm, &s.x)?;
                self.pass.memory_barrier()?;
                self.append_kv(
                    s,
                    &m.indexer,
                    &ExecLayout::sequence(state, self.rows),
                    Kv::Draft(state.pos.saturating_sub(1)),
                    &m.proj,
                )?;
            } else {
                self.copy(&last, &prev)?;
            }
            self.rows += skip;
            Ok(())
        }

        fn mtp_block(
            &mut self,
            m: &MtpW,
            s: &Mistral5GraphScratch,
            residual: &Tensor,
            state: &Mistral5GraphState,
            pos: usize,
        ) -> Result<()> {
            self.linear(&m.linear, &s.wide, residual, false)?;
            self.pass.memory_barrier()?;
            self.rms(residual, &m.attention_norm, &s.x)?;
            self.rms(residual, &m.shortcut_norm, &s.shortcut)?;
            self.pass.memory_barrier()?;
            self.linear(&m.proj.q, &s.x, &s.q, false)?;
            self.linear(&m.routed.gate, &s.shortcut, &s.router, false)?;
            self.linear(&m.routed.down, &s.shortcut, &s.latent, false)?;
            self.sparse(
                s,
                &m.indexer,
                &ExecLayout::sequence(state, self.rows),
                Kv::Draft(pos),
                &m.proj,
                Some(&m.routed),
            )?;
            self.pass.memory_barrier()?;
            self.combine(s)?;
            self.linear(&m.proj.out, &s.mixed, &s.update, false)?;
            self.pass.memory_barrier()?;
            self.routed_norm(s, &m.routed)?;
            self.run(
                "nano_mtp_add",
                &[residual, &s.update, &s.routed],
                &[0],
                (12, 1),
                256,
            )?;
            self.pass.memory_barrier()?;
            self.linear(&m.routed.up, &s.latent, &s.routed, false)?;
            self.rms(residual, &m.ffn_norm, &s.x)?;
            self.pass.memory_barrier()?;
            self.linear(&m.w1, &s.x, &s.mid, true)?;
            self.pass.memory_barrier()?;
            self.linear(&m.w2, &s.mid, &s.update, false)?;
            self.pass.memory_barrier()?;
            self.run(
                "nano_mtp_add",
                &[residual, &s.update, &s.routed],
                &[1],
                (12, 1),
                256,
            )?;
            self.pass.memory_barrier()?;
            self.rms(residual, &m.norm, &s.x)
        }
    }

    impl Mistral5GraphExec {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn propose(
            &self,
            ctx: &MetalContext,
            state: &mut Mistral5GraphState,
            s: &Mistral5GraphBatchScratch,
            first: u32,
            drafts: usize,
            params: &SamplingParams,
            step: usize,
        ) -> Result<Vec<u32>> {
            if drafts == 0 || state.pos + 1 >= state.max_capacity {
                return Ok(Vec::new());
            }
            let pass = ctx.begin_concurrent()?;
            pass.set_short();
            let g = Graph { split: None, ctx, pass, rows: 1 };
            self.chain(g, state, &s.scratch, &s.core, first, drafts, params, step)
        }

        #[allow(clippy::too_many_arguments)]
        fn chain(
            &self,
            mut g: Graph<'_>,
            state: &mut Mistral5GraphState,
            s: &Mistral5GraphScratch,
            core: &UnifiedScratch,
            first: u32,
            drafts: usize,
            params: &SamplingParams,
            step: usize,
        ) -> Result<Vec<u32>> {
            let mtp = self.w.mtp.as_ref().context("Nano MTP is not loaded")?;
            let spec = s.spec.as_ref().context("missing Nano MTP scratch")?;
            let n = drafts
                .min(MAX_DRAFTS)
                .min(state.max_capacity.saturating_sub(state.pos + 1));
            ensure!(
                state.pos > 0 && (first as usize) < VOCAB,
                "invalid Nano MTP input"
            );
            state.ensure_capacity(g.ctx, state.pos + n)?;
            let input = core.batch_tokens.view(0, &[1])?;
            input.write_bytes(bytemuck::bytes_of(&first))?;
            let previous = state.previous()?;
            let draft_params = draft_params(params);
            let adaptive = self.self_gating_drafts(state, n);
            for j in 0..n {
                if j > 0 {
                    g.pass.memory_barrier()?;
                }
                let gated = adaptive && j > 0;
                if gated {
                    let offset = (j - 1) * GATE_WORDS;
                    let specs = spec.grids.view(offset, &[GATE_WORDS])?;
                    let indirect = spec.indirect.view(offset, &[GATE_WORDS])?;
                    spec_draft_gate_many(
                        g.ctx,
                        &g.pass,
                        &spec.confidence,
                        &specs,
                        &indirect,
                        j + 1,
                        GATE_SLOTS,
                        CONTINUE[0],
                        CONTINUE[1],
                    )?;
                    g.pass.memory_barrier_indirect()?;
                    g.pass.begin_indirect_gate(indirect.binding(), GATE_SLOTS)?;
                }
                let token = if j == 0 {
                    input.clone()
                } else {
                    spec.proposals.view(j - 1, &[1])?
                };
                let hidden = if j == 0 { &previous } else { &s.x };
                g.run(
                    "nano_mtp_input",
                    &[
                        &self.w.embedding,
                        &token,
                        hidden,
                        hidden,
                        &mtp.norm_e,
                        &mtp.norm_h,
                        &s.wide,
                    ],
                    &[0],
                    (2, 1),
                    256,
                )?;
                g.pass.memory_barrier()?;
                g.mtp_block(mtp, s, &spec.residual, state, state.pos - 1 + j)?;
                g.pass.memory_barrier()?;
                if let Some(head) = &self.draft_head {
                    head.project(&g, &s.x, &core.logits)?;
                } else {
                    g.linear(&self.w.output, &s.x, &core.logits, false)?;
                }
                g.pass.memory_barrier()?;
                let out = spec.proposals.view(j, &[1])?;
                let dist = spec.dists.slot(j)?;
                let index = draft_step(step + j);
                if self.draft_gate && (j > 0 || adaptive) {
                    sample_draft_prob_f32(
                        g.ctx,
                        &g.pass,
                        &core.logits,
                        &core.sampler,
                        &draft_params,
                        index,
                        &out,
                        &dist,
                        &spec.confidence.view(j + 1, &[1])?,
                        &spec.sums,
                    )?;
                } else {
                    sample_draft_f32(
                        g.ctx,
                        &g.pass,
                        &core.logits,
                        &core.sampler,
                        &draft_params,
                        index,
                        &out,
                        &dist,
                    )?;
                }
                if gated {
                    let grids = g.pass.end_indirect_gate();
                    spec.grids
                        .view((j - 1) * GATE_WORDS, &[grids.len() * 3])?
                        .write_bytes(bytemuck::cast_slice(&grids))?;
                }
            }
            g.pass.commit_wait()?;
            let keep = if adaptive {
                let probs = spec.confidence.view(1, &[n])?.to_f32()?;
                let ran = executed(&probs[..n - 1]);
                gated_len(&probs[1..ran])
            } else if self.draft_gate && n > 1 {
                gated_len(&spec.confidence.view(2, &[n - 1])?.to_f32()?)
            } else {
                n
            };
            spec.proposals.view(0, &[keep])?.to_u32()
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn verify_rows<'a>(
            &self,
            ctx: &'a MetalContext,
            state: &mut Mistral5GraphState,
            s: &Mistral5GraphBatchScratch,
            pending: u32,
            drafts: &[u32],
            params: &SamplingParams,
            step: usize,
            next: usize,
        ) -> Result<(Vec<u32>, PendingPass<'a>)> {
            let sc = &s.scratch;
            let core = &s.core;
            let mtp = self.w.mtp.as_ref().context("Nano MTP is not loaded")?;
            let spec = sc.spec.as_ref().context("missing Nano MTP scratch")?;
            ensure!(state.verified.is_none(), "unfinished Nano verify pass");
            ensure!(
                drafts.len() <= self.copy_limit
                    && (pending as usize) < VOCAB
                    && drafts.iter().all(|&t| (t as usize) < VOCAB),
                "invalid Nano drafts"
            );
            let drafts = &drafts
                [..drafts.len().min(state.max_capacity.saturating_sub(state.pos + 1))];
            let rows = drafts.len() + 1;
            state.ensure_capacity(ctx, state.pos + rows)?;
            let mut ids = [pending; MAX_COPY + 1];
            ids[1..rows].copy_from_slice(drafts);
            let token = core.batch_tokens.view(0, &[rows])?;
            token.write_bytes(bytemuck::cast_slice(&ids[..rows]))?;
            let (mut g, concurrent_tail) = self.target_ex(
                ctx,
                state,
                sc,
                &token,
                (rows > 1).then_some(&spec.replay),
                None,
                false,
            )?;
            g.read(sc, &self.w.readout, &spec.hidden)?;
            g.pass.memory_barrier()?;
            g.linear(&self.w.output, &spec.hidden, &spec.logits, false)?;
            if concurrent_tail {
                // `catch_up` does not touch `spec.logits`/`spec.draws`/`core.sampler`,
                // so `nano_mtp_input` overlaps with `output` and its barrier
                // orders `output` before `VerifySampling`; `append_kv` overlaps
                // with `VerifySampling`.
                g.catch_up(mtp, &self.w.embedding, state, sc, &token, &spec.hidden)?;
                if state.pos == 0 && rows == 1 {
                    g.pass.memory_barrier()?;
                }
                VerifySampling {
                    logits: &spec.logits,
                    tokens: &token,
                    draws: &spec.draws,
                    sampler: &core.sampler,
                    params,
                    step0: step,
                    rows,
                    use_spec: !params.is_greedy(),
                    barriers: if crate::kernels::sample::samples(params) {
                        VerifyBarriers::AfterEachRow
                    } else {
                        VerifyBarriers::None
                    },
                }
                .encode(ctx, &g.pass, |r| spec.dists.slot(r))?;
            } else {
                VerifySampling {
                    logits: &spec.logits,
                    tokens: &token,
                    draws: &spec.draws,
                    sampler: &core.sampler,
                    params,
                    step0: step,
                    rows,
                    use_spec: !params.is_greedy(),
                    barriers: VerifyBarriers::None,
                }
                .encode(ctx, &g.pass, |r| spec.dists.slot(r))?;
                g.catch_up(mtp, &self.w.embedding, state, sc, &token, &spec.hidden)?;
            }
            g.pass.commit_wait()?;
            let (draws, done) =
                crate::generate::completed_verification(ctx, &spec.draws, rows)?;
            let confirmed = verified_prefix(drafts, &draws)?.confirmed;
            state.verified = Some(Verified {
                draws: draws.clone(),
                step,
                params: *params,
                next,
                confirmed,
            });
            state.advance(rows);
            Ok((draws, done))
        }

        pub(super) fn finish_rows(
            &self,
            ctx: &MetalContext,
            state: &mut Mistral5GraphState,
            s: &Mistral5GraphBatchScratch,
            accepted: usize,
            propose: bool,
        ) -> Result<Vec<u32>> {
            let v = state.verified.take().context("no pending Nano verification")?;
            ensure!(accepted <= v.confirmed, "accepted an unverified Nano token");
            let sc = &s.scratch;
            let core = &s.core;
            let spec = sc.spec.as_ref().context("missing Nano MTP scratch")?;
            let rb = RollbackState::from_step(
                state.pos,
                v.draws.len(),
                v.step,
                &v.draws,
                accepted,
            )?;
            let kept = rb.kept;
            let rollback = rb.rollback;
            state.pos -= v.draws.len() - kept;
            let draft_next =
                propose && v.next > 0 && state.pos + 1 < state.max_capacity;
            if !rollback && !draft_next {
                return Ok(Vec::new());
            }
            let pass = ctx.begin_concurrent()?;
            pass.set_short();
            let g = Graph { split: None, ctx, pass, rows: 1 };
            if rollback {
                rb.uncount_if_penalized(&v.params, &v.draws, &core.sampler);
                g.copy(
                    &spec.replay.view(accepted * RECURRENT, &[RECURRENT])?,
                    &state.recurrent.view(0, &[RECURRENT])?,
                )?;
                g.copy(&spec.hidden.view(accepted * DIM, &[DIM])?, &state.previous()?)?;
                if draft_next {
                    g.pass.memory_barrier()?;
                }
            }
            if draft_next {
                self.chain(
                    g,
                    state,
                    sc,
                    core,
                    rb.bonus_token,
                    v.next,
                    &v.params,
                    rb.next_step,
                )
            } else {
                g.pass.commit_wait()?;
                Ok(Vec::new())
            }
        }
    }
}

use ane::Prefill as AnePrefill;
use spec::{DraftHead, MAX_DRAFTS, MtpScratch, Verified};

/// The draft head pairs a hidden state with the following token and
/// advances independently of the target while proposing.
#[derive(Clone, Copy)]
enum Kv {
    Trunk(usize),
    Draft(usize),
}

impl Kv {
    fn get(self, state: &Mistral5GraphState) -> (&[Tensor], usize) {
        match self {
            Self::Trunk(slot) => (&state.kv[slot * 3..], state.pos),
            Self::Draft(pos) => (&state.kv[KV_TENSORS..], pos),
        }
    }
}

fn f32s(ctx: &MetalContext, n: usize) -> Result<Tensor> {
    Tensor::uninit(ctx, &[n], DType::F32)
}

/// Resident or streamed MXFP4 expert placement matching `mistral5::weights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    Resident,
    Cached(usize),
    Shared(usize),
}

impl Placement {
    fn plan(total: usize) -> Result<Self> {
        ensure!(total >= 10, "Nano needs at least ten expert slots");
        Ok(match total / MOE_LAYERS {
            512.. => Self::Resident,
            n @ 10.. => Self::Cached(n),
            _ => Self::Shared(total.min(ROWS * 10)),
        })
    }

    fn slots(self) -> usize {
        match self {
            Self::Resident => 512,
            Self::Cached(n) | Self::Shared(n) => n,
        }
    }

    fn rows(self) -> usize {
        (self.slots() / 10).min(ROWS)
    }
}

/// LRU order from oldest to newest. Reserve every hit in the batch before
/// filling misses. An I/O error leaves the victim slot invalid.
#[derive(Default)]
struct Slots {
    order: VecDeque<(u32, u32)>,
}

impl Slots {
    fn stage(
        &mut self,
        ids: &[u32],
        capacity: usize,
        mut load: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<u32>> {
        ensure!(
            ids.len() <= capacity && ids.iter().all(|&i| i < 512),
            "invalid Nano selection"
        );
        let mut map = [None; 512];
        for &id in ids {
            if let Some(index) = self.order.iter().position(|&(e, _)| e == id) {
                let entry =
                    self.order.remove(index).context("missing cached expert")?;
                map[id as usize] = Some(entry.1);
                self.order.push_back(entry);
            }
        }
        ids.iter()
            .map(|&id| {
                let slot = &mut map[id as usize];
                if let Some(i) = *slot {
                    return Ok(i);
                }
                let next = if self.order.len() == capacity {
                    self.order.pop_front().context("empty expert cache")?.1
                } else {
                    self.order.len() as u32
                };
                if let Err(e) = load(next as usize, id as usize) {
                    // A partially filled slot cannot serve a later request.
                    self.order.clear();
                    return Err(e);
                }
                self.order.push_back((id, next));
                *slot = Some(next);
                Ok(next)
            })
            .collect()
    }
}

struct Bank {
    data: [Tensor; 4],
    disk: Vec<[TensorMeta; 4]>,
    cache: Option<RefCell<Slots>>,
}

impl Bank {
    fn allocate(ctx: &MetalContext, n: usize) -> Result<[Tensor; 4]> {
        let matrix = || Tensor::uninit(ctx, &[n, 4096 * 384], DType::I8);
        let scales = || Tensor::uninit(ctx, &[n, 4096 * 24], DType::I8);
        Ok([matrix()?, scales()?, matrix()?, scales()?])
    }

    fn load(
        l: &Loader<'_>,
        p: &str,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<Self> {
        let mut bank = Self {
            data: match staging {
                Some(b) => b.clone(),
                None => Self::allocate(l.ctx, slots)?,
            },
            disk: Vec::new(),
            cache: (staging.is_none() && slots < 512).then(RefCell::default),
        };
        for id in 0..512 {
            let get = |name: &str, shape: &[usize]| {
                l.tensor(&format!("{p}.experts.{id}.{name}"), shape, Kind::U8)
            };
            let m = [
                get("w1.weight", &[4096, 384])?,
                get("w1.weight_scale", &[4096, 24])?,
                get("w2.weight", &[768, 2048])?,
                get("w2.weight_scale", &[768, 128])?,
            ];
            if slots < 512 {
                bank.disk.push(m);
            } else {
                bank.copy(id, &m)?;
            }
        }
        Ok(bank)
    }

    fn copy(&self, slot: usize, meta: &[TensorMeta; 4]) -> Result<()> {
        for (m, t) in meta.iter().zip(&self.data) {
            let n = m.byte_len();
            fill(&t.view(n * slot, &[n])?, m)?;
        }
        Ok(())
    }

    fn stage(&self, ids: &[u32]) -> Result<Vec<u32>> {
        let load = |slot, id: usize| self.copy(slot, &self.disk[id]);
        let cap = self.data[0].shape()[0];
        match &self.cache {
            Some(cache) => cache.borrow_mut().stage(ids, cap, load),
            None => Slots::default().stage(ids, cap, load),
        }
    }
}

struct ReadW {
    mix: Tensor,
    norm: Tensor,
}

struct ConnectionW {
    read: ReadW,
    write: Tensor,
    keep: Tensor,
}

struct GdpW {
    conv: [Tensor; 3],
    gate: Tensor,
    beta: Tensor,
    decay: Tensor,
    a: Tensor,
    dt: Tensor,
    norm: Tensor,
}

struct IndexerW {
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    q_norm: [Tensor; 2],
    k_norm: [Tensor; 2],
}

enum MixerW {
    Gdp(GdpW),
    Sparse(IndexerW),
}

struct ProjectionsW {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
}

struct AttentionW {
    conn: ConnectionW,
    proj: ProjectionsW,
    mixer: MixerW,
}

struct RoutedW {
    gate: Tensor,
    bias: Tensor,
    down: Tensor,
    norm: Tensor,
    up: Tensor,
    bank: Bank,
}

struct FfnW {
    conn: ConnectionW,
    w1: Tensor,
    w2: Tensor,
    routed: Option<(ReadW, RoutedW)>,
}

struct BlockW {
    attention: Option<AttentionW>,
    ffn: Option<FfnW>,
}

struct MtpW {
    norm_e: Tensor,
    norm_h: Tensor,
    linear: Tensor,
    attention_norm: Tensor,
    proj: ProjectionsW,
    indexer: IndexerW,
    shortcut_norm: Tensor,
    routed: RoutedW,
    ffn_norm: Tensor,
    w1: Tensor,
    w2: Tensor,
    norm: Tensor,
}

struct Weights {
    mtp: Option<MtpW>,
    embedding: Tensor,
    blocks: Vec<BlockW>,
    readout: ReadW,
    output: Tensor,
}

struct Loader<'a> {
    ctx: &'a MetalContext,
    ck: Checkpoint,
}

fn fill(t: &Tensor, m: &TensorMeta) -> Result<()> {
    let mut f = File::open(m.shard())?;
    f.seek(SeekFrom::Start(m.start()))?;
    t.fill_from(&mut f)
}

impl Loader<'_> {
    fn tensor(&self, name: &str, dims: &[usize], kind: Kind) -> Result<TensorMeta> {
        let meta = self.ck.meta(name).with_context(|| format!("missing {name}"))?;
        ensure!(
            meta.shape == dims && meta.dtype == kind,
            "{name}: expected {kind:?} {dims:?}, found {:?} {:?}",
            meta.dtype,
            meta.shape
        );
        Ok(meta.clone())
    }

    fn bf(&self, name: &str, dims: &[usize]) -> Result<Tensor> {
        let m = self.tensor(name, dims, Kind::BF16)?;
        let t = Tensor::uninit(self.ctx, dims, DType::BF16)?;
        fill(&t, &m)?;
        Ok(t)
    }

    fn conn(&self, p: &str) -> Result<ConnectionW> {
        Ok(ConnectionW {
            read: ReadW {
                mix: self.bf(&format!("{p}_connection.reader.read_logit"), &[3])?,
                norm: self.bf(&format!("{p}_norm.weight"), &[DIM])?,
            },
            write: self.bf(&format!("{p}_connection.writer.write_logit"), &[3])?,
            keep: self
                .bf(&format!("{p}_connection.writer.discount.retention_logit"), &[3])?,
        })
    }

    fn projections(&self, p: &str, gdp: bool) -> Result<(ProjectionsW, MixerW)> {
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let linear = |n: &str, rows| get(&format!("{n}.weight"), &[rows, DIM]);
        let norm = |n: &str, d| -> Result<_> {
            Ok([
                get(&format!("indexer.{n}.weight"), &[d])?,
                get(&format!("indexer.{n}.bias"), &[d])?,
            ])
        };
        let (q, k, v, out) =
            if gdp { (3072, 9216, 4608, 1536) } else { (4096, 256, 256, 4096) };
        let mixer = if gdp {
            MixerW::Gdp(GdpW {
                conv: [
                    get("q_conv1d.weight", &[q, 4])?,
                    get("k_conv1d.weight", &[k, 4])?,
                    get("v_conv1d.weight", &[v, 4])?,
                ],
                gate: linear("wo_gate", 1536)?,
                beta: linear("w_beta", 72)?,
                decay: linear("w_decay", 24)?,
                a: get("decay.A_log", &[24])?,
                dt: get("decay.dt_bias", &[24])?,
                norm: get("o_norm.weight", &[1536])?,
            })
        } else {
            MixerW::Sparse(IndexerW {
                q: linear("indexer.wq_b", 512)?,
                k: linear("indexer.wk", 128)?,
                weights: linear("indexer.weights_proj", 4)?,
                q_norm: norm("q_input_norm", DIM)?,
                k_norm: norm("k_norm", 128)?,
            })
        };
        Ok((
            ProjectionsW {
                q: linear("wq", q)?,
                k: linear("wk", k)?,
                v: linear("wv", v)?,
                out: get("wo.weight", &[DIM, out])?,
            },
            mixer,
        ))
    }

    fn attention(&self, i: usize, gdp: bool) -> Result<AttentionW> {
        let p = format!("layers.{i}.attention");
        let (proj, mixer) = self.projections(&p, gdp)?;
        Ok(AttentionW { conn: self.conn(&p)?, proj, mixer })
    }

    fn mtp(&self) -> Result<MtpW> {
        let p = "mtp_layers.0";
        let norm = |name: &str| self.bf(&format!("{name}.weight"), &[DIM]);
        let (proj, MixerW::Sparse(indexer)) =
            self.projections("mtp_layers.0.attention", false)?
        else {
            anyhow::bail!("expected a sparse MTP mixer");
        };
        Ok(MtpW {
            norm_e: norm("mtp_norm_e")?,
            norm_h: norm("mtp_norm_h")?,
            linear: self.bf("mtp_linear.weight", &[DIM, 2 * DIM])?,
            attention_norm: norm("mtp_layers.0.attention_norm")?,
            proj,
            indexer,
            shortcut_norm: norm("mtp_layers.0.shortcut_moe_pre_norm")?,
            routed: self.routed(p, 512, None)?,
            ffn_norm: norm("mtp_layers.0.ffn_norm")?,
            w1: self.bf("mtp_layers.0.shared_experts.w1.weight", &[4096, DIM])?,
            w2: self.bf("mtp_layers.0.shared_experts.w2.weight", &[DIM, 4096])?,
            norm: norm("mtp_norm")?,
        })
    }

    fn routed(
        &self,
        p: &str,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<RoutedW> {
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let bias = format!("{p}.router_biases");
        self.tensor(&bias, &[512], Kind::F32)?;
        Ok(RoutedW {
            gate: get("gate.weight", &[512, DIM])?,
            bias: Tensor::from_bytes(
                self.ctx,
                &self.ck.read(&bias)?,
                &[512],
                DType::F32,
            )?,
            down: get("routed_expert_down_proj.weight", &[768, DIM])?,
            norm: get("routed_expert_norm.weight", &[768])?,
            up: get("routed_expert_up_proj.weight", &[DIM, 768])?,
            bank: Bank::load(self, p, slots, staging)?,
        })
    }

    fn ffn(
        &self,
        i: usize,
        moe: bool,
        slots: usize,
        staging: Option<&[Tensor; 4]>,
    ) -> Result<FfnW> {
        let p = format!("layers.{i}");
        let get = |n: &str, s: &[usize]| self.bf(&format!("{p}.{n}"), s);
        let routed = if moe {
            Some((
                ReadW {
                    mix: get("shortcut_moe_reader.read_logit", &[3])?,
                    norm: get("shortcut_moe_pre_norm.weight", &[DIM])?,
                },
                self.routed(&p, slots, staging)?,
            ))
        } else {
            None
        };
        let (prefix, width) =
            if moe { ("shared_experts", 4096) } else { ("ffn.ffn", DENSE_FF) };
        Ok(FfnW {
            conn: self.conn(&format!("{p}.ffn"))?,
            routed,
            w1: get(&format!("{prefix}.w1.weight"), &[width, DIM])?,
            w2: get(&format!("{prefix}.w2.weight"), &[DIM, width])?,
        })
    }
}

impl Weights {
    fn load(
        ctx: &MetalContext,
        dir: &Path,
        placement: Placement,
        mtp: bool,
    ) -> Result<Self> {
        let l = Loader {
            ctx,
            ck: Checkpoint::open_index(dir, "consolidated.safetensors.index.json")?,
        };
        let slots = placement.slots();
        let staging = matches!(placement, Placement::Shared(_))
            .then(|| Bank::allocate(ctx, slots))
            .transpose()?;
        let mut blocks = Vec::new();
        for (i, c) in PATTERN.bytes().enumerate() {
            if c == b'E' {
                continue;
            }
            let moe = PATTERN.as_bytes().get(i + 1) == Some(&b'E');
            blocks.push(BlockW {
                attention: (c != b'-')
                    .then(|| l.attention(i, c == b'M'))
                    .transpose()?,
                ffn: (moe || c == b'-')
                    .then(|| l.ffn(i, moe, slots, staging.as_ref()))
                    .transpose()?,
            });
        }
        Ok(Self {
            mtp: mtp.then(|| l.mtp()).transpose()?,
            blocks,
            embedding: l.bf("tok_embeddings.weight", &[VOCAB, DIM])?,
            output: l.bf("output.weight", &[VOCAB, DIM])?,
            readout: ReadW {
                mix: l.bf("wide_residual_readout.read_logit", &[3])?,
                norm: l.bf("norm.weight", &[DIM])?,
            },
        })
    }
}

/// Host-resident snapshot of the 32 GDP recurrent states and conv histories.
#[derive(Clone)]
pub(crate) struct Mistral5GraphSnapshot {
    pos: usize,
    recurrent: Tensor,
}

impl Mistral5GraphSnapshot {
    /// Sequence position recorded by this snapshot.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Snapshot payload size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        self.recurrent.byte_len()
    }

    /// Disk serialization segment layout matching
    /// [`Mistral5GraphState::live_layout`].
    pub(crate) fn layout(&self) -> Result<Vec<Segment>> {
        Ok(checkpoint::layout(self.pos, std::iter::once(&self.recurrent)))
    }
}

/// Per-session GDP recurrent state, sparse KV caches, and position cursor for
/// [`Mistral5GraphExec`].
pub(crate) struct Mistral5GraphState {
    pub(crate) pos: usize,
    pub(crate) capacity: usize,
    max_capacity: usize,
    recurrent: Tensor,
    kv: Vec<Tensor>,
    verified: Option<Verified>,
}

impl Mistral5GraphState {
    /// Current sequence position.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Current allocated KV capacity in tokens.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Advances the position cursor after a committed GPU pass.
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos += n;
    }

    /// Clamps the sequence position cursor back to `pos`.
    pub(crate) fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Rewinds the sequence position cursor back to `pos`, failing if past the
    /// current position.
    pub(crate) fn rollback(&mut self, pos: usize) -> Result<()> {
        ensure!(pos <= self.pos, "cannot rollback from {} to {pos}", self.pos);
        self.pos = pos;
        Ok(())
    }

    /// Resets the recurrent state and position cursor to 0.
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.recurrent.zero_fill();
        self.verified = None;
        self.pos = 0;
        Ok(())
    }

    /// Total live GPU bytes owned by this state.
    pub(crate) fn bytes(&self) -> usize {
        self.recurrent.byte_len() + self.kv.len() / 3 * LAYER_BYTES * self.capacity
    }

    /// Grows sparse KV caches (doubling up to `max_capacity`) so at least
    /// `tokens` positions fit.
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
            "Mistral 5 Nano context exceeds {} tokens",
            self.max_capacity
        );
        let cap = tokens.max(self.capacity.saturating_mul(2)).min(self.max_capacity);
        let count = if self.recurrent.numel() > RECURRENT { 27 } else { KV_TENSORS };
        if self.kv.is_empty() {
            let mut kv = Vec::with_capacity(count);
            for j in 0..count {
                kv.push(f32s(ctx, KV_WIDTHS[j % 3] * cap)?);
            }
            self.kv = kv;
        } else {
            for (j, slot) in self.kv.iter_mut().enumerate() {
                let width = KV_WIDTHS[j % 3];
                let buf = f32s(ctx, width * cap)?;
                if self.pos > 0 {
                    cache::copy_prefix(slot, &buf, kv_len(j, self.pos))?;
                }
                *slot = buf;
            }
        }
        self.capacity = cap;
        Ok(())
    }

    /// Captures a snapshot of all GDP recurrent states at `self.pos`.
    pub(crate) fn snapshot(&self, ctx: &MetalContext) -> Result<Mistral5GraphSnapshot> {
        Ok(Mistral5GraphSnapshot {
            pos: self.pos,
            recurrent: Tensor::from_bytes(
                ctx,
                self.recurrent.contents(),
                &[self.recurrent.numel()],
                DType::F32,
            )?,
        })
    }

    /// Restores the GDP recurrent states and position from `snapshot`.
    pub(crate) fn restore(
        &mut self,
        _ctx: &MetalContext,
        s: &Mistral5GraphSnapshot,
    ) -> Result<()> {
        ensure!(s.pos <= self.capacity, "snapshot exceeds cache");
        ensure!(
            s.recurrent.byte_len() == self.recurrent.byte_len(),
            "snapshot recurrent size {} != expected {}",
            s.recurrent.byte_len(),
            self.recurrent.byte_len()
        );
        self.recurrent.write_bytes(s.recurrent.contents())?;
        self.verified = None;
        self.pos = s.pos;
        Ok(())
    }

    /// Disk serialization layout matching [`Mistral5GraphSnapshot::layout`].
    pub(crate) fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(checkpoint::layout(self.pos, std::iter::once(&self.recurrent)))
    }

    /// Visits sparse KV prefix rows for disk session tier persistence.
    pub(crate) fn visit_prefix(
        &self,
        tokens: usize,
        written: usize,
        visitor: &mut PrefixVisitor<'_>,
    ) -> Result<()> {
        ensure!(written <= CONTEXT, "invalid Nano prefix length");
        ensure!(tokens <= written, "prefix tokens {tokens} exceeds written {written}");
        for (i, t) in self.kv.iter().enumerate() {
            let len = kv_len(i, tokens);
            visitor.rows(t, 0, len, kv_len(i, written) - len, 1)?;
        }
        Ok(())
    }

    /// Copies the first `tokens` sparse KV rows from `src` into `self`.
    pub(crate) fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        src: &Self,
        tokens: usize,
    ) -> Result<()> {
        ensure!(tokens <= src.pos, "prefix exceeds source");
        self.ensure_capacity(ctx, tokens)?;
        if tokens > 0 {
            for (j, (to, from)) in self.kv.iter().zip(&src.kv).enumerate() {
                cache::copy_prefix(from, to, kv_len(j, tokens))?;
            }
        }
        Ok(())
    }
}

/// Reusable per-step intermediates for [`Mistral5GraphExec`].
pub(crate) struct Mistral5GraphScratch {
    spec: Option<MtpScratch>,
    batch_replay: Option<Tensor>,
    input_cap: usize,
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
    select_hist: Tensor,
    select_meta: Tensor,
    select_surv: Tensor,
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

impl Mistral5GraphScratch {
    /// Optional replay checkpoint region borrowed from unused prefill scratch.
    #[allow(dead_code)]
    pub(crate) fn batch_replay(&self) -> Option<&Tensor> {
        self.batch_replay.as_ref()
    }
}

/// Scratch wrapper composing [`UnifiedScratch`] for continuous batching and
/// single-step token/logit/sampler state through [`rows::DeviceGraph`].
pub(crate) struct Mistral5GraphBatchScratch {
    pub(crate) core: UnifiedScratch,
    pub(crate) scratch: Mistral5GraphScratch,
}

impl Mistral5GraphBatchScratch {
    /// Allocates batching scratch sized for `exec` and `capacity` tokens.
    pub(crate) fn new(
        ctx: &MetalContext,
        exec: &Mistral5GraphExec,
        _capacity: usize,
    ) -> Result<Self> {
        let rows = ROWS.max(exec.copy_limit + 1).max(exec.prefill_rows);
        let f = |n| f32s(ctx, rows * n);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        let split = exec.matrix.then(|| f(ane::SPLIT_WORDS)).transpose()?;
        let score_words = rows.min(ane::SCORE_ROWS) * CONTEXT;
        let scores = match &split {
            Some(buf) if buf.numel() >= score_words => buf.view(0, &[score_words])?,
            _ => f32s(ctx, score_words)?,
        };
        let mid = f(EXPERT_WIDTH)?;
        let slots = exec.max_batch_rows();
        let mut outputs = slots.max(1);
        let mut batch_replay = None;
        if slots > 1 {
            for (buf, width) in [(&mid, EXPERT_WIDTH), (&scores, CONTEXT)] {
                let n = replay_slots(buf.numel(), width);
                if n >= 2 && 2 * n >= outputs {
                    outputs = 2 * n;
                    batch_replay = Some(buf.view(outputs * width, &[n * RECURRENT])?);
                }
            }
        }
        let batch_tokens = u(rows)?;
        let batch_logits = f32s(ctx, outputs * VOCAB)?;
        let logits = batch_logits.view(0, &[VOCAB])?;
        let batch_draws = u(outputs)?;
        let next_token = u(2)?;
        let sampler = SamplerScratch::new(ctx, VOCAB)?;
        let core = UnifiedScratch::from_parts(
            VOCAB,
            slots,
            next_token,
            logits,
            batch_tokens,
            batch_logits,
            batch_draws,
            sampler,
        );
        let select_rows = rows.min(ane::SCORE_ROWS);
        let scratch = Mistral5GraphScratch {
            spec: exec
                .w
                .mtp
                .as_ref()
                .map(|_| MtpScratch::new(ctx, exec.copy_limit, exec.prefill_rows))
                .transpose()?,
            batch_replay,
            input_cap: rows,
            wide: f(9216)?,
            x: f(DIM)?,
            update: f(DIM)?,
            shortcut: f(DIM)?,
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
            select_hist: u(SELECT_MAX_TOTAL_SHARDS * SELECT_HIST_BINS)?,
            select_meta: u(select_rows * SELECT_META_STRIDE)?,
            select_surv: u(select_rows * SELECT_MAX_SURVIVORS * 2)?,
            router: f(512)?,
            ids: u(rows * 10)?,
            weights: f(10)?,
            latent: f(768)?,
            mid,
            expert: f(7680)?,
            groups: u(rows * 10 * 20 + 4)?,
            split,
            mqa_partial: f32s(ctx, MQA_PARTIAL_WORDS)?,
            routed: f(DIM)?,
        };
        Ok(Self { core, scratch })
    }

    /// Active sampler scratch.
    #[allow(dead_code)]
    pub(crate) fn sampler(&self) -> &SamplerScratch {
        &self.core.sampler
    }

    /// Persistent sampler for batch slot `slot`, if allocated.
    pub(crate) fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }

    /// Ensures `slots` persistent session samplers exist.
    pub(crate) fn resize_session_slots(
        &mut self,
        ctx: &MetalContext,
        slots: usize,
    ) -> Result<()> {
        self.core.resize_session_slots(ctx, slots)
    }
}

impl ScratchApi for Mistral5GraphBatchScratch {
    fn next_token(&self) -> &Tensor {
        ScratchApi::next_token(&self.core)
    }

    fn logits(&self) -> &Tensor {
        ScratchApi::logits(&self.core)
    }

    fn begin_request(&self) {
        self.core.begin_request();
    }
}

impl rows::BatchScratch for Mistral5GraphBatchScratch {
    fn buffers(&self) -> rows::Buffers<'_> {
        rows::BatchScratch::buffers(&self.core)
    }

    fn sampler_at(&self, slot: usize) -> Option<&SamplerScratch> {
        rows::BatchScratch::sampler_at(&self.core, slot)
    }
}

#[derive(Clone, Copy)]
struct ExecRun<'a> {
    state: &'a Mistral5GraphState,
    offset: usize,
    len: usize,
}

impl ExecRun<'_> {
    fn packed<'a>(&self, t: &'a Tensor, width: usize) -> Result<Cow<'a, Tensor>> {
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
    blocks: bool,
}

impl<'a> ExecLayout<'a> {
    fn sequence(state: &'a Mistral5GraphState, len: usize) -> Self {
        Self {
            runs: vec![ExecRun { state, offset: 0, len }],
            total_len: len,
            sessions: false,
            blocks: false,
        }
    }

    fn from_rows_layout(layout: &Layout<'a, Mistral5GraphState>) -> Self {
        Self {
            runs: layout
                .runs()
                .map(|r| ExecRun { state: r.state, offset: r.offset, len: r.len })
                .collect(),
            total_len: layout.len(),
            sessions: matches!(layout, Layout::Sessions(_)),
            blocks: matches!(layout, Layout::Blocks(_)),
        }
    }

    fn len(&self) -> usize {
        self.total_len
    }

    fn runs(&self) -> impl Iterator<Item = ExecRun<'a>> + Clone + '_ {
        self.runs.iter().copied()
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
        ensure!(t.len() <= 16 && params.len() <= 8, "Nano dispatch arity overflow");
        let grid = Grid::Threadgroups { groups, threadgroup: (threads, 1, 1) };
        let mut args = [Param::U32(0); 8];
        for (dst, &v) in args.iter_mut().zip(params) {
            *dst = Param::U32(v as u32);
        }
        let Some(&first) = t.first() else {
            return self.pass.dispatch_with(
                &pipeline,
                &[],
                &args[..params.len()],
                grid,
            );
        };
        let mut buffers = [first.binding(); 16];
        for (dst, src) in buffers[1..].iter_mut().zip(&t[1..]) {
            *dst = src.binding();
        }
        self.pass.dispatch_with(
            &pipeline,
            &buffers[..t.len()],
            &args[..params.len()],
            grid,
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
            let (name, param5, gx) = match nano_linear_r(self.ctx) {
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

    fn read(&self, s: &Mistral5GraphScratch, r: &ReadW, dst: &Tensor) -> Result<()> {
        self.run("nano_read", &[&s.wide, &r.mix, &r.norm, dst], &[], (1, 1), 256)
    }

    fn write(
        &self,
        s: &Mistral5GraphScratch,
        c: &ConnectionW,
        routed: bool,
    ) -> Result<()> {
        self.run(
            "nano_write",
            &[&s.wide, &s.update, &s.routed, &c.write, &c.keep],
            &[routed as usize],
            (12, 1),
            256,
        )
    }

    fn gdp_inputs(
        &self,
        s: &Mistral5GraphScratch,
        a: &ProjectionsW,
        m: &GdpW,
    ) -> Result<()> {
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
        self.linear(&m.beta, &s.x, &s.beta, false)?;
        self.linear(&m.decay, &s.x, &s.decay, false)
    }

    fn gdp_controls(&self, s: &Mistral5GraphScratch, m: &GdpW) -> Result<()> {
        self.linear(&m.beta, &s.x, &s.beta, false)?;
        self.linear(&m.decay, &s.x, &s.decay, false)
    }

    fn gdp(
        &self,
        s: &Mistral5GraphScratch,
        g: &GdpW,
        layout: &ExecLayout<'_>,
        slot: usize,
        replay: Option<&Tensor>,
        route: Option<&RoutedW>,
    ) -> Result<()> {
        self.pass.memory_barrier()?;
        if let Some(r) = route {
            self.pick_experts(s, r)?;
        }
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
        s: &Mistral5GraphScratch,
        idx: &IndexerW,
        layout: &ExecLayout<'_>,
        cache: Kv,
        a: &ProjectionsW,
    ) -> Result<()> {
        for run in layout.runs() {
            let (kv, pos) = cache.get(run.state);
            let x = run.packed(&s.x, DIM)?;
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
        s: &Mistral5GraphScratch,
        idx: &IndexerW,
        layout: &ExecLayout<'_>,
        cache: Kv,
        a: &ProjectionsW,
        route: Option<&RoutedW>,
    ) -> Result<()> {
        self.append_kv(s, idx, layout, cache, a)?;
        if let Some(r) = route {
            self.pick_experts(s, r)?;
        }
        let indexed = layout.runs().any(|run| cache.get(run.state).1 + run.len > 2048);
        if indexed {
            self.run(
                "nano_norm",
                &[&s.x, &idx.q_norm[0], &idx.q_norm[1], &s.update],
                &[DIM, 1],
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
            for first in (0..self.rows).step_by(ane::SCORE_ROWS) {
                let active = || {
                    layout.runs().filter_map(|run| {
                        if first >= run.len {
                            return None;
                        }
                        let (kv, pos) = cache.get(run.state);
                        let rows = (run.len - first).min(ane::SCORE_ROWS);
                        let end = pos + first + rows;
                        (end > 2048).then_some((run, kv, pos + first + 1, rows, end))
                    })
                };
                let mut any = false;
                let mut max_end = 0usize;
                let mut row_span = 0usize;
                for (run, kv, n, rows, end) in active() {
                    any = true;
                    max_end = max_end.max(end);
                    row_span = row_span.max(run.offset + rows);
                    let off = run.offset + first;
                    let iq = s.iq.view(off * 512, &[rows * 512])?;
                    let iw = s.iw.view(off * 4, &[rows * 4])?;
                    let scores = run.packed(&s.scores, CONTEXT)?;
                    if rows >= 2 {
                        self.dispatch(
                            "nano_scores_tile",
                            &[&kv[2], &iq, &iw, &*scores],
                            &[n, rows],
                            (
                                end.div_ceil(8).min(32768),
                                end.div_ceil(262144),
                                rows.div_ceil(8),
                            ),
                            256,
                        )?;
                    } else {
                        self.dispatch(
                            "nano_scores",
                            &[&kv[2], &iq, &iw, &*scores],
                            &[n],
                            (end.div_ceil(8).min(32768), end.div_ceil(262144), rows),
                            256,
                        )?;
                    }
                }
                if !any {
                    continue;
                }
                self.pass.memory_barrier()?;
                let shards = nano_select_shards(max_end, row_span);
                if shards >= 2
                    && row_span * shards * SELECT_HIST_BINS <= s.select_hist.numel()
                    && row_span * SELECT_META_STRIDE <= s.select_meta.numel()
                    && row_span * SELECT_MAX_SURVIVORS * 2 <= s.select_surv.numel()
                {
                    for (run, _, n, rows, _) in active() {
                        let hist = s.select_hist.view(
                            run.offset * shards * SELECT_HIST_BINS,
                            &[rows * shards * SELECT_HIST_BINS],
                        )?;
                        self.dispatch(
                            "nano_select_hist",
                            &[&*run.packed(&s.scores, CONTEXT)?, &hist],
                            &[n, shards],
                            (shards, 1, rows),
                            256,
                        )?;
                    }
                    self.pass.memory_barrier()?;
                    for (run, _, n, rows, _) in active() {
                        let hist = s.select_hist.view(
                            run.offset * shards * SELECT_HIST_BINS,
                            &[rows * shards * SELECT_HIST_BINS],
                        )?;
                        let meta = s.select_meta.view(
                            run.offset * SELECT_META_STRIDE,
                            &[rows * SELECT_META_STRIDE],
                        )?;
                        self.dispatch(
                            "nano_select_thresh",
                            &[&hist, &meta],
                            &[n, shards],
                            (1, 1, rows),
                            256,
                        )?;
                    }
                    self.pass.memory_barrier()?;
                    for (run, _, n, rows, _) in active() {
                        let meta = s.select_meta.view(
                            run.offset * SELECT_META_STRIDE,
                            &[rows * SELECT_META_STRIDE],
                        )?;
                        let surv = s.select_surv.view(
                            run.offset * SELECT_MAX_SURVIVORS * 2,
                            &[rows * SELECT_MAX_SURVIVORS * 2],
                        )?;
                        self.dispatch(
                            "nano_select_gather",
                            &[&*run.packed(&s.scores, CONTEXT)?, &meta, &surv],
                            &[n, shards],
                            (shards, 1, rows),
                            256,
                        )?;
                    }
                    self.pass.memory_barrier()?;
                    for (run, _, n, rows, _) in active() {
                        let meta = s.select_meta.view(
                            run.offset * SELECT_META_STRIDE,
                            &[rows * SELECT_META_STRIDE],
                        )?;
                        let surv = s.select_surv.view(
                            run.offset * SELECT_MAX_SURVIVORS * 2,
                            &[rows * SELECT_MAX_SURVIVORS * 2],
                        )?;
                        let selected = s
                            .selected
                            .view((first + run.offset) * 2048, &[rows * 2048])?;
                        self.dispatch(
                            "nano_select_finish",
                            &[
                                &*run.packed(&s.scores, CONTEXT)?,
                                &meta,
                                &surv,
                                &selected,
                            ],
                            &[n],
                            (1, 1, rows),
                            256,
                        )?;
                    }
                } else {
                    for (run, _, n, rows, _) in active() {
                        let selected = s
                            .selected
                            .view((first + run.offset) * 2048, &[rows * 2048])?;
                        self.dispatch(
                            "nano_select",
                            &[&*run.packed(&s.scores, CONTEXT)?, &selected],
                            &[n],
                            (1, 1, rows),
                            256,
                        )?;
                    }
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
        let use_split = nano_mqa_split_enabled();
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

    fn pick_experts(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        self.run(
            "nano_route",
            &[&s.router, &r.bias, &s.ids, &s.weights],
            &[],
            (1, 1),
            32,
        )
    }

    fn expert_first(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        let b = &r.bank.data;
        if is_single_pass_verify(self.rows) && fp4_single_pass_enabled() {
            let max_tiles = dispatch_fp4_expert_plan(
                self.ctx,
                &self.pass,
                &s.ids,
                &s.groups,
                self.rows * 10,
            )?;
            self.pass.memory_barrier()?;
            return dispatch_mxfp4_split_proj(
                self.ctx,
                &self.pass,
                &b[0],
                &b[1],
                &s.groups,
                &s.latent,
                &s.mid,
                768,
                4096,
                10,
                max_tiles,
                true,
                Fp4ProjAct::Relu2Clamped16,
            );
        }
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

    fn expert_second(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        let b = &r.bank.data;
        if is_single_pass_verify(self.rows) && fp4_single_pass_enabled() {
            return dispatch_mxfp4_split_proj(
                self.ctx,
                &self.pass,
                &b[2],
                &b[3],
                &s.groups,
                &s.mid,
                &s.expert,
                4096,
                768,
                10,
                self.rows * 10,
                false,
                Fp4ProjAct::None,
            );
        }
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

    fn combine(&self, s: &Mistral5GraphScratch) -> Result<()> {
        self.run("nano_combine", &[&s.expert, &s.weights, &s.latent], &[], (3, 1), 256)
    }

    fn routed_norm(&self, s: &Mistral5GraphScratch, r: &RoutedW) -> Result<()> {
        self.run(
            "nano_norm",
            &[&s.latent, &r.norm, &r.norm, &s.latent],
            &[768, 0],
            (1, 1),
            256,
        )
    }

    fn route(
        &mut self,
        s: &Mistral5GraphScratch,
        r: &RoutedW,
        stream: bool,
    ) -> Result<()> {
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
            if is_single_pass_verify(self.rows) && fp4_single_pass_enabled() {
                self.pass.memory_barrier()?;
            }
            self.expert_second(s, r)?;
        }
        self.combine(s)?;
        self.routed_norm(s, r)?;
        self.linear(&r.up, &s.latent, &s.routed, false)
    }
}

/// Standalone Mistral 5 Nano execution engine driven by a validated
/// [`ModelGraphSpec`].
pub(crate) struct Mistral5GraphExec {
    w: Weights,
    ane: Option<AnePrefill>,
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

impl Mistral5GraphExec {
    /// Opens and loads a Mistral 5 Nano checkpoint directory using the
    /// validated [`ModelGraphSpec`] and default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_dir(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_dir_with_options(ctx, dir, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and loads a Mistral 5 Nano checkpoint directory using the
    /// validated [`ModelGraphSpec`] and caller-supplied [`LoadOptions`].
    pub(crate) fn load_dir_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            spec.arch_family == ARCH,
            "Mistral5GraphExec expected arch_family {ARCH:?}, got {:?}",
            spec.arch_family
        );
        ensure!(
            spec.dims.vocab_size == VOCAB
                && spec.dims.hidden_size == DIM
                && spec.dims.num_layers == PATTERN.len()
                && spec.dims.num_attention_heads == N_HEADS
                && spec.dims.num_key_value_heads == N_KV_HEADS
                && spec.dims.head_dim == HEAD_DIM
                && spec.dims.intermediate_size == DENSE_FF
                && !spec.dims.tie_word_embeddings
                && spec.layer_schedule.len() == PATTERN.len(),
            "Mistral5GraphExec spec dimensions do not match Mistral 5 Nano"
        );
        ensure!(
            candidate(dir),
            "{} is not a Mistral 5 Nano checkpoint directory (expected params.json without config.json)",
            dir.display()
        );
        ensure!(
            options.lora.is_none(),
            "--lora is not yet supported for Mistral 5 Nano checkpoints"
        );
        ensure!(
            options.mmproj.is_none()
                && options.dflash2.is_none()
                && options.loop_sidecar.is_none(),
            "Mistral 5 Nano does not support sidecars"
        );
        config(dir)?;

        let budget = options
            .memory_limit
            .unwrap_or(u64::MAX)
            .min(ctx.heap_budget().unwrap_or(ctx.recommended_working_set() as u64));
        let checkpoints = options.session_checkpoints.unwrap_or(0);
        let fixed = (RECURRENT * 4 * (1 + checkpoints)) as u64;
        let requested = options
            .session_context
            .as_ref()
            .map_or(0, |s| s.max_seq.min(max_seq).min(CONTEXT));
        ensure!(
            budget >= 11_000_000_000,
            "Mistral 5 Nano needs at least 11 GB even with streamed experts"
        );
        let session = fixed + (requested * TOKEN_BYTES) as u64;
        let fit = if budget >= 60_000_000_000u64.max(58_000_000_000 + session) {
            MOE_LAYERS * 512
        } else {
            let target = budget
                .min(ctx.recommended_working_set().saturating_sub(6 << 30) as u64);
            ((target.saturating_sub(10_500_000_000 + session) / EXPERT_BYTES) as usize)
                .clamp(ROWS * 10, MOE_LAYERS * 512 - 1)
        };
        let slots =
            env_usize("LILY_EXPERT_SLOTS").or(options.expert_slots).unwrap_or(fit);
        let placement = Placement::plan(slots.min(fit))?;
        eprintln!("Mistral 5 Nano (graph IR): BF16 and MXFP4, experts {placement:?}");

        // The extra resident bank, projections, three rollback rows and
        // logits occupy under 2.1 GB. Never evict the target for a drafter.
        let mtp_fixed = (DIM * 4 * (1 + checkpoints)) as u64;
        let mtp_state = mtp_fixed + (requested * LAYER_BYTES) as u64;
        let mtp_budget = 60_300_000_000 + session + mtp_state;
        let mtp = options.mtp_drafts > 0
            && placement == Placement::Resident
            && budget >= mtp_budget;
        if mtp {
            check_mtp_config(dir)?;
        }
        if options.mtp_drafts > 0 {
            eprintln!(
                "Mistral 5 Nano (graph IR) MTP: {}",
                if mtp { "resident" } else { "off (memory budget)" }
            );
        }

        let mut hash = sha256::Sha256::new();
        for name in
            ["params.json", "consolidated.safetensors.index.json", "tekken.json"]
        {
            hash.update(&std::fs::read(dir.join(name))?);
        }
        let mut format =
            format!("mistral5-nano-f32-v1-{}", sha256::hex(&hash.finish()));
        if mtp {
            format.push_str("-mtp-v1");
        }

        let recording = ctx.record_buffers()?;
        let w = Weights::load(ctx, dir, placement, mtp)?;
        let draft_head = if mtp
            && budget >= mtp_budget + DraftHead::BYTES
            && std::env::var_os("LILY_NANO_BF16_DRAFT").is_none()
        {
            eprintln!("Mistral 5 Nano (graph IR) MTP: Q4 draft projection");
            Some(DraftHead::pack(ctx, &w.output)?)
        } else {
            None
        };
        let draft_gate = mtp && draft_gate_env();
        let copy_limit = if !mtp {
            0
        } else if spec_control::context_copy_env() {
            let packed = if draft_head.is_some() { DraftHead::BYTES } else { 0 };
            spec::copy_window(budget.saturating_sub(mtp_budget + packed))
        } else {
            MAX_DRAFTS
        };
        if mtp {
            eprintln!(
                "Mistral 5 Nano (graph IR) MTP: confidence gate {draft_gate}, verification up to {} rows",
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
        let host_spare = options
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
        let scratch_bytes = ane::extra_scratch(prefill_rows);
        let extra = ane.as_ref().map_or(0, |a| a.non_vulkan);
        if let Some(a) = &ane {
            format.push_str(&a.cache_tag);
        }
        let matrix = prefill_rows >= 32 && wide;
        if matrix {
            format.push_str(&format!("-split-after-first-v1-{prefill_rows}"));
        }
        eprintln!(
            "Mistral 5 Nano (graph IR): prefill {prefill_rows} rows, split BF16 {matrix}"
        );
        let available = budget
            .min(options.memory_limit.unwrap_or(u64::MAX).saturating_sub(extra as u64))
            .saturating_sub(ctx.current_allocated() as u64 + reserve + scratch_bytes);
        let per_token = (TOKEN_BYTES + usize::from(mtp) * LAYER_BYTES) as u64;
        let context = max_seq.clamp(1, CONTEXT).min((available / per_token) as usize);
        ensure!(context >= 4, "no room for a Nano session");

        Ok(Self {
            w,
            ane,
            prefill_rows,
            matrix,
            draft_head,
            draft_gate,
            adaptive_gate: spec_control::adaptive_depth_env(),
            copy_limit,
            placement,
            buffers,
            limit: options.memory_limit,
            context,
            format,
        })
    }

    fn state_words(&self) -> usize {
        RECURRENT + usize::from(self.w.mtp.is_some()) * DIM
    }

    /// Vocabulary size (`262144`).
    pub(crate) fn vocab_size(&self) -> usize {
        VOCAB
    }

    /// Maximum sequence length served by this executor.
    pub(crate) fn max_seq(&self) -> usize {
        self.context
    }

    /// Stop / EOS token IDs.
    pub(crate) fn eos_token_ids(&self) -> Vec<u32> {
        vec![EOS_TOKEN_ID]
    }

    /// Prompt prefill chunk size.
    pub(crate) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    /// Kernel-side ANE bytes not accounted inside Vulkan allocations.
    #[allow(dead_code)]
    pub(crate) fn extra_resident_bytes(&self) -> usize {
        self.ane.as_ref().map_or(0, |a| a.non_vulkan)
    }

    /// Explicit process memory limit supplied via [`LoadOptions`], if any.
    #[allow(dead_code)]
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.limit
    }

    /// Active ANE prefill window `(min_rows, prefill_rows, driver_key)`.
    #[allow(dead_code)]
    pub(crate) fn ane_window(&self) -> Option<(usize, usize, &str)> {
        self.ane
            .as_ref()
            .map(|a| (a.min_rows, self.prefill_rows, a.driver_key.as_str()))
    }

    /// Temporarily overrides the ANE prefill cutoff during calibration probing.
    #[allow(dead_code)]
    pub(crate) fn set_ane_min_rows(&mut self, rows: usize) {
        if let Some(a) = &mut self.ane {
            a.min_rows = rows;
        }
    }

    /// Freezes the calibrated ANE cutoff, folding `-min-{rows}` into
    /// [`Self::persistence_format`] and dropping ANE programs when `rows`
    /// exceeds [`Self::prefill_rows`].
    #[allow(dead_code)]
    pub(crate) fn finish_ane_calibration(&mut self, rows: usize) {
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

    /// Name of the KV cache precision (`"f32"`).
    pub(crate) fn kv_format_name(&self) -> &'static str {
        "f32"
    }

    /// Whether all routed experts are resident in GPU memory.
    #[allow(dead_code)]
    pub(crate) fn is_resident(&self) -> bool {
        self.placement == Placement::Resident
    }

    /// Streaming steps submit intermediate passes and cannot pipeline decode.
    pub(crate) fn uses_adaptive_decode(&self) -> bool {
        self.placement != Placement::Resident
    }

    /// Borrowed references to every resident GPU weight buffer.
    #[allow(dead_code)]
    pub(crate) fn weight_buffers(&self) -> Vec<&GpuBuffer> {
        self.buffers.iter().map(Rc::as_ref).collect()
    }

    /// Owned `Rc` handles to every resident GPU weight buffer.
    pub(crate) fn weight_buffer_handles(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }

    /// Sparse F32 K/V/indexer-K bytes per token across the 8 sparse layers
    /// (plus the MTP draft layer when loaded).
    pub(crate) fn bytes_per_token(&self) -> usize {
        TOKEN_BYTES + usize::from(self.w.mtp.is_some()) * LAYER_BYTES
    }

    /// Cache budget floor for one session (two recurrent copies plus 4K KV).
    pub(crate) fn cache_budget_floor(&self) -> usize {
        2 * self.state_words() * 4 + 4096 * self.bytes_per_token()
    }

    /// Total GPU bytes for one session of `capacity` tokens with `checkpoints`
    /// recurrent snapshots.
    pub(crate) fn session_bytes(&self, capacity: usize, checkpoints: usize) -> usize {
        capacity.saturating_mul(self.bytes_per_token()).saturating_add(
            1usize.saturating_add(checkpoints).saturating_mul(self.state_words() * 4),
        )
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

    /// Peak memory reserve for session rotation with an explicit checkpoint count.
    pub(crate) fn rotation_reserve_with_checkpoints(
        &self,
        max_seq: usize,
        checkpoints: usize,
    ) -> usize {
        let cap_limit = self.context;
        let capacity =
            max_seq.saturating_add(ROWS).saturating_mul(2).max(64).min(cap_limit);
        let widest_kv = 256 * 4 * capacity;
        self.session_bytes(capacity, checkpoints).saturating_add(widest_kv)
    }

    /// Maximum rows allowed in a continuous-batching pass.
    pub(crate) fn max_batch_rows(&self) -> usize {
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

    /// Total packed activation rows that can verify independent requests in one pass.
    #[allow(dead_code)]
    pub(crate) fn max_verify_batch_rows(&self, sc: &Mistral5GraphScratch) -> usize {
        sc.batch_replay.as_ref().map_or(0, |t| 2 * (t.numel() / RECURRENT))
    }

    /// Packed verification rows available at furthest key end `end`.
    #[allow(dead_code)]
    pub(crate) fn verify_rows_at(
        &self,
        sc: &Mistral5GraphScratch,
        _end: usize,
    ) -> usize {
        self.max_verify_batch_rows(sc)
    }

    /// Maximum draft tokens per request inside a packed verification batch.
    #[allow(dead_code)]
    pub(crate) fn max_verify_block_drafts(&self) -> usize {
        1
    }

    /// Verifies multiple independent requests' `(state, slot, pending, drafts, draw)`
    /// blocks in one packed pass using replay checkpoints.
    #[allow(dead_code)]
    pub(crate) fn verify_batch_runs(
        &self,
        ctx: &MetalContext,
        batch_scratch: &mut Mistral5GraphBatchScratch,
        runs: Vec<(&Mistral5GraphState, usize, u32, &[u32], Draw<'_>)>,
    ) -> Result<Vec<u32>> {
        let slots = self.max_batch_rows().min(scheduling::DEFAULT_MAX_BATCH);
        let total: usize = runs.iter().map(|r| 1 + r.3.len()).sum();
        ensure!(
            (2..=slots).contains(&runs.len())
                && total <= self.max_verify_batch_rows(&batch_scratch.scratch),
            "cannot verify {} requests in {total} rows",
            runs.len()
        );
        let mut last_slot = 0;
        let mut depth = 0;
        let mut ids = Vec::with_capacity(total);
        let mut exec_runs = Vec::with_capacity(runs.len());
        let mut offset = 0;
        for (i, &(state, slot, token, drafts, _)) in runs.iter().enumerate() {
            ensure!(
                slot < slots && runs[..i].iter().all(|r| r.1 != slot),
                "invalid or duplicate verification slot {slot}"
            );
            ensure!(
                state.pos > 0
                    && state.capacity.saturating_sub(state.pos) > drafts.len()
                    && drafts.len() <= self.max_verify_block_drafts(),
                "verification block {i} exceeds available rows"
            );
            last_slot = last_slot.max(slot);
            depth = depth.max(drafts.len());
            ids.push(token);
            ids.extend_from_slice(drafts);
            let len = 1 + drafts.len();
            exec_runs.push(ExecRun { state, offset, len });
            offset += len;
        }
        ensure!(
            ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid verification token"
        );
        if batch_scratch.sampler_at(last_slot).is_none()
            && last_slot < self.max_batch_rows()
        {
            batch_scratch.resize_session_slots(ctx, last_slot + 1)?;
        }
        let tokens = batch_scratch.core.batch_tokens.view(0, &[total])?;
        tokens.write_bytes(bytemuck::cast_slice(&ids))?;
        let layout = ExecLayout {
            runs: exec_runs,
            total_len: total,
            sessions: false,
            blocks: true,
        };
        let pass = self.encode_exec_layout(ctx, batch_scratch, &layout, &tokens)?;
        let core = &batch_scratch.core;
        let mut greedy = None;
        let mut all_greedy = true;
        for &(_, slot, _, _, draw) in &runs {
            if crate::kernels::sample::samples(draw.params) {
                all_greedy = false;
                break;
            }
            let Some(sampler) = batch_scratch.sampler_at(slot) else {
                all_greedy = false;
                break;
            };
            if greedy.get_or_insert(sampler).vocab() != sampler.vocab() {
                all_greedy = false;
                break;
            }
        }
        if all_greedy
            && let Some(sampler) = greedy
            && sampler.try_argmax_rows(
                ctx,
                &pass,
                &core.batch_logits,
                &core.batch_draws,
                total,
            )?
        {
            pass.commit_wait()?;
            return core.batch_draws.view(0, &[total])?.to_u32();
        }
        for local in 0..=depth {
            let mut row_off = 0;
            for &(_, slot, _, drafts, draw) in &runs {
                if local <= drafts.len() {
                    let sampler = batch_scratch.sampler_at(slot).ok_or_else(|| {
                        anyhow::anyhow!("missing batch sampler {slot}")
                    })?;
                    let vocab = sampler.vocab();
                    let i = row_off + local;
                    sample_f32(
                        ctx,
                        &pass,
                        &core.batch_logits.view(i * vocab, &[vocab])?,
                        sampler,
                        draw.params,
                        draw.step + local,
                        &core.batch_draws.view(i, &[1])?,
                    )?;
                }
                row_off += 1 + drafts.len();
            }
            if local < depth {
                pass.memory_barrier()?;
            }
        }
        pass.commit_wait()?;
        core.batch_draws.view(0, &[total])?.to_u32()
    }

    /// Restores a packed verification block's GDP recurrent checkpoint when its
    /// draft token was rejected. Callers invoke [`rows::finish_block`] first to
    /// validate, uncount rejected penalties, and advance `state.pos`.
    #[allow(dead_code)]
    pub(crate) fn finish_verify_block(
        &self,
        ctx: &MetalContext,
        batch_scratch: &Mistral5GraphBatchScratch,
        state: &mut Mistral5GraphState,
        offset: usize,
        draws: &[u32],
        kept: usize,
    ) -> Result<()> {
        if kept < draws.len() {
            let Some(replay) = &batch_scratch.scratch.batch_replay else {
                anyhow::bail!("missing Nano batch replay scratch");
            };
            let saved = replay.view(replay_offset(offset), &[RECURRENT])?;
            let dst = state.recurrent.view(0, &[RECURRENT])?;
            cache::blit_tensors(ctx, std::iter::once((&saved, &dst)))?;
        }
        Ok(())
    }

    /// Default MTP draft depth (`max_drafts` under adaptive gating, else `min(2)`).
    #[allow(dead_code)]
    pub(crate) fn default_mtp_drafts(&self, _ctx: &MetalContext) -> usize {
        if spec_control::adaptive_depth_env() {
            self.max_drafts()
        } else {
            self.max_drafts().min(2)
        }
    }

    /// Maximum neural MTP draft depth.
    #[allow(dead_code)]
    pub(crate) fn max_drafts(&self) -> usize {
        if self.w.mtp.is_some() { MAX_DRAFTS } else { 0 }
    }

    /// Maximum ContextCopy draft count sized to available scratch budget.
    #[allow(dead_code)]
    pub(crate) fn max_copy_drafts(&self) -> usize {
        self.copy_limit
    }

    /// Whether sampled ContextCopy verification is supported.
    #[allow(dead_code)]
    pub(crate) fn supports_sampled_copy(&self) -> bool {
        self.w.mtp.is_some()
    }

    /// Populates point-mass (`q(d) = 1.0`) draft distributions for ContextCopy.
    #[allow(dead_code)]
    pub(crate) fn set_copy_draft_dists(
        &self,
        scratch: &mut Mistral5GraphScratch,
        drafts: &[u32],
    ) -> Result<()> {
        let Some(spec) = &scratch.spec else {
            anyhow::bail!("Nano MTP is not loaded");
        };
        spec.dists.write_point_mass(drafts)
    }

    /// Whether the GPU indirect gate adapts draft depth per step.
    #[allow(dead_code)]
    pub(crate) fn self_gating_drafts(
        &self,
        _state: &Mistral5GraphState,
        drafts: usize,
    ) -> bool {
        self.adaptive_gate && self.draft_gate && drafts > 1
    }

    /// Whether draft depth ramps serially from the initial draft chain.
    #[allow(dead_code)]
    pub(crate) fn serial_draft_ramp(&self) -> bool {
        true
    }

    /// Whether zero-draft verify steps preserve MTP catch-up context.
    #[allow(dead_code)]
    pub(crate) fn verifies_plain_steps(&self) -> bool {
        true
    }

    /// Generates the initial speculative draft chain following `first`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn draft_initial(
        &self,
        ctx: &MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphBatchScratch,
        first: u32,
        drafts: usize,
        params: &SamplingParams,
        step0: usize,
    ) -> Result<Vec<u32>> {
        self.propose(ctx, state, scratch, first, drafts, params, step0)
    }

    /// Verifies `pending` and `drafts` against the target model with replay
    /// checkpoints and MTP catch-up.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn verify<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphBatchScratch,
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

    /// Rolls back rejected speculative rows and optionally chains the next draft.
    #[allow(dead_code)]
    pub(crate) fn finish_speculation(
        &self,
        ctx: &MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphBatchScratch,
        accepted: usize,
        propose: bool,
        draft: PendingPass<'_>,
    ) -> Result<Vec<u32>> {
        draft.wait()?;
        self.finish_rows(ctx, state, scratch, accepted, propose)
    }

    /// Persistence format tag binding disk snapshots to this checkpoint, MTP,
    /// ANE offload configuration, and matrix-prefill configuration.
    pub(crate) fn persistence_format(&self) -> String {
        self.format.clone()
    }

    /// Reads a serialized [`Mistral5GraphSnapshot`] from `r`, validating
    /// position bounds and trailing EOF.
    pub(crate) fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn IoRead,
    ) -> Result<Mistral5GraphSnapshot> {
        let pos = checkpoint::read_position(r, CONTEXT)?;
        let recurrent =
            checkpoint::read_tensor(ctx, r, self.state_words(), DType::F32)?;
        expect_layout_end(r, "Mistral5 graph snapshot")?;
        Ok(Mistral5GraphSnapshot { pos, recurrent })
    }

    /// Allocates a new session state sized for `capacity` tokens.
    pub(crate) fn new_state(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Mistral5GraphState> {
        let max_capacity = self.context;
        let mut state = Mistral5GraphState {
            pos: 0,
            capacity: 0,
            max_capacity,
            recurrent: Tensor::zeros(ctx, &[self.state_words()], DType::F32)?,
            kv: Vec::new(),
            verified: None,
        };
        state.ensure_capacity(ctx, capacity.max(1).min(max_capacity))?;
        Ok(state)
    }

    /// Allocates a continuous-batching scratch wrapper for `rows::DeviceGraph`.
    pub(crate) fn new_batch_scratch(
        &self,
        ctx: &MetalContext,
        capacity: usize,
    ) -> Result<Mistral5GraphBatchScratch> {
        Mistral5GraphBatchScratch::new(ctx, self, capacity)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prefill_chunk<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Mistral5GraphState,
        scratch: &Mistral5GraphScratch,
        input: &Tensor,
        out_logits: &Tensor,
        need_logits: bool,
        ring: Option<&mut PendingRing<'a>>,
    ) -> Result<EncodedPass<'a>> {
        let mut g = self.target(ctx, state, scratch, input, None, ring)?;
        if need_logits || self.w.mtp.is_some() {
            g.read(scratch, &self.w.readout, &scratch.x)?;
        }
        if need_logits {
            let last_x = scratch.x.view((g.rows - 1) * DIM, &[DIM])?;
            let rows = g.rows;
            g.rows = 1;
            g.linear(&self.w.output, &last_x, out_logits, false)?;
            g.rows = rows;
        }
        if let Some(m) = &self.w.mtp {
            g.catch_up(m, &self.w.embedding, state, scratch, input, &scratch.x)?;
        }
        g.pass.end()
    }

    /// Feeds prompt `tokens` in chunks of [`Self::prefill_rows`], advancing
    /// `state.pos`. Returns the last row's logits when `logits` is true.
    pub(crate) fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphBatchScratch,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty Mistral 5 Nano graph prefill");
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "token outside Nano vocabulary"
        );
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let sc = &scratch.scratch;
        let core = &scratch.core;
        prefill::chunks(tokens, self.prefill_rows, &|| false, |chunk, last| {
            let input = core.batch_tokens.view(0, &[chunk.len()])?;
            input.write_bytes(bytemuck::cast_slice(chunk))?;
            let need_logits = logits && last;
            if let Some(ane) = self.ane.as_ref().filter(|a| chunk.len() >= a.min_rows) {
                let run = || -> Result<()> {
                    let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
                    let pass = self.encode_prefill_chunk(
                        ctx,
                        state,
                        sc,
                        &input,
                        &core.logits,
                        need_logits,
                        Some(&mut ring),
                    )?;
                    ring.push(pass.commit()?)?;
                    ring.wait_all()
                };
                // With more programs than ring slots, a fence error can
                // surface mid-encode, after importing a later semaphore
                // whose GPU wait will never be submitted. Retire the batch.
                run().inspect_err(|_| ane.quarantine())?;
            } else {
                self.encode_prefill_chunk(
                    ctx,
                    state,
                    sc,
                    &input,
                    &core.logits,
                    need_logits,
                    None,
                )?
                .commit()?
                .wait()?;
            }
            state.advance(chunk.len());
            Ok(())
        })?;
        if logits { Ok(Some(core.logits.to_f32()?)) } else { Ok(None) }
    }

    /// Runs a single synchronous decode step for `token`, advances `state.pos`,
    /// and returns the resulting vocab-sized F32 logits vector.
    #[allow(dead_code)]
    pub(crate) fn decode_step(
        &self,
        ctx: &MetalContext,
        state: &mut Mistral5GraphState,
        scratch: &mut Mistral5GraphBatchScratch,
        token: u32,
    ) -> Result<Vec<f32>> {
        ensure!((token as usize) < VOCAB, "token outside Nano vocabulary");
        state.ensure_capacity(ctx, state.pos + 1)?;
        let input = scratch.core.batch_tokens.view(0, &[1])?;
        input.write_bytes(bytemuck::cast_slice(&[token]))?;
        self.encode_decode_pass(ctx, state, scratch, &input, &scratch.core.logits)?
            .commit()?
            .wait()?;
        state.advance(1);
        scratch.core.logits.to_f32()
    }

    /// Encodes a single-token decode step reading the input token ID from
    /// `token_buf` and writing vocab-sized F32 logits into `out_logits`,
    /// returning the open [`ComputePass`] so callers can append GPU sampling.
    pub(crate) fn encode_decode_pass<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Mistral5GraphState,
        scratch: &Mistral5GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<ComputePass<'c>> {
        ensure!(state.pos < state.capacity, "decode step past state capacity");
        ensure!(
            token_buf.dtype() == DType::U32 && token_buf.numel() >= 1,
            "decode token_buf must hold at least 1 U32"
        );
        ensure!(
            out_logits.dtype() == DType::F32 && out_logits.numel() >= VOCAB,
            "decode out_logits must hold at least {VOCAB} F32 values"
        );
        let sc = &scratch.scratch;
        let tok = token_buf.view(0, &[1])?;
        let dst = out_logits.view(0, &[VOCAB])?;
        let mut g = self.target(ctx, state, sc, &tok, None, None)?;
        g.read(sc, &self.w.readout, &sc.x)?;
        let last_x = sc.x.view(0, &[DIM])?;
        g.linear(&self.w.output, &last_x, &dst, false)?;
        if let Some(m) = &self.w.mtp {
            g.catch_up(m, &self.w.embedding, state, sc, &tok, &sc.x)?;
        }
        Ok(g.pass)
    }

    /// Encodes and commits a pipelined single-token GPU decode step reading
    /// from `token_buf` and writing logits into `out_logits`.
    #[allow(dead_code)]
    pub(crate) fn encode_decode_step<'c>(
        &self,
        ctx: &'c MetalContext,
        state: &Mistral5GraphState,
        scratch: &Mistral5GraphBatchScratch,
        token_buf: &Tensor,
        out_logits: &Tensor,
    ) -> Result<PendingPass<'c>> {
        self.encode_decode_pass(ctx, state, scratch, token_buf, out_logits)?.commit()
    }

    /// Encodes a continuous batch matching [`rows::DeviceGraph::encode_batch`]
    /// and returns the open [`ComputePass`] so [`rows`] can append sampling.
    #[allow(dead_code)]
    pub(crate) fn encode_batch_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Mistral5GraphBatchScratch,
        layout: Layout<'_, Mistral5GraphState>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout::from_rows_layout(&layout);
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    /// Encodes a continuous batch from extracted `(state, offset, len)` runs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_batch_runs<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Mistral5GraphBatchScratch,
        runs: Vec<(&Mistral5GraphState, usize, usize)>,
        total_len: usize,
        sessions: bool,
        blocks: bool,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let exec_layout = ExecLayout {
            runs: runs
                .into_iter()
                .map(|(state, offset, len)| ExecRun { state, offset, len })
                .collect(),
            total_len,
            sessions,
            blocks,
        };
        self.encode_exec_layout(ctx, batch_scratch, &exec_layout, ids)
    }

    fn encode_exec_layout<'c>(
        &self,
        ctx: &'c MetalContext,
        batch_scratch: &Mistral5GraphBatchScratch,
        layout: &ExecLayout<'_>,
        ids: &Tensor,
    ) -> Result<ComputePass<'c>> {
        let sc = &batch_scratch.scratch;
        let ids = ids.view(0, &[layout.len()])?;
        for run in layout.runs() {
            ensure!(
                run.state.pos + run.len <= run.state.capacity,
                "batched Mistral 5 Nano step exceeds session cache capacity"
            );
        }
        let replay = if layout.blocks { sc.batch_replay.as_ref() } else { None };
        let g = self.target_rows(ctx, layout, sc, &ids, replay, None)?;
        g.read(sc, &self.w.readout, &sc.x)?;
        g.linear(&self.w.output, &sc.x, &batch_scratch.core.batch_logits, false)?;
        Ok(g.pass)
    }

    fn target<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Mistral5GraphState,
        s: &Mistral5GraphScratch,
        token: &Tensor,
        replay: Option<&Tensor>,
        ring: Option<&mut PendingRing<'a>>,
    ) -> Result<Graph<'a>> {
        Ok(self.target_ex(ctx, state, s, token, replay, ring, true)?.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn target_ex<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &Mistral5GraphState,
        s: &Mistral5GraphScratch,
        token: &Tensor,
        replay: Option<&Tensor>,
        ring: Option<&mut PendingRing<'a>>,
        resume_serial: bool,
    ) -> Result<(Graph<'a>, bool)> {
        ensure!(
            (1..=s.input_cap).contains(&token.numel())
                && state.pos + token.numel() <= state.capacity,
            "Nano cache exhausted"
        );
        self.target_rows_ex(
            ctx,
            &ExecLayout::sequence(state, token.numel()),
            s,
            token,
            replay,
            ring,
            resume_serial,
        )
    }

    fn target_rows<'a>(
        &self,
        ctx: &'a MetalContext,
        layout: &ExecLayout<'_>,
        s: &Mistral5GraphScratch,
        token: &Tensor,
        replay: Option<&Tensor>,
        ring: Option<&mut PendingRing<'a>>,
    ) -> Result<Graph<'a>> {
        Ok(self.target_rows_ex(ctx, layout, s, token, replay, ring, true)?.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn target_rows_ex<'a>(
        &self,
        ctx: &'a MetalContext,
        layout: &ExecLayout<'_>,
        s: &Mistral5GraphScratch,
        token: &Tensor,
        replay: Option<&Tensor>,
        mut ring: Option<&mut PendingRing<'a>>,
        resume_serial: bool,
    ) -> Result<(Graph<'a>, bool)> {
        let overlap = token.numel() <= 4
            && self.placement == Placement::Resident
            && ring.is_none();
        let pass = if overlap { ctx.begin_concurrent()? } else { ctx.begin()? };
        if layout.sessions {
            pass.set_label("decode rows");
        }
        let mut g = Graph { split: None, ctx, pass, rows: token.numel() };
        // Keep long-context indexer sweeps and prefill on bounded submissions.
        if overlap && layout.runs().all(|run| run.state.pos + run.len <= 2048) {
            g.pass.set_short();
        }
        g.run("nano_embed", &[&self.w.embedding, token, &s.wide], &[], (12, 1), 256)?;
        let (mut recurrent, mut sparse) = (0, 0);
        for (block, b) in self.w.blocks.iter().enumerate() {
            g.pass.memory_barrier()?;
            // Block 0's recurrent state feeds every downstream router; keep it
            // on the exact FP32 reduction.
            if block == 1 && g.rows >= 32 {
                g.split = s.split.clone();
            }
            let mut routed = b.ffn.as_ref().and_then(|f| f.routed.as_ref());
            if let Some((read, _)) = routed {
                g.read(s, read, &s.shortcut)?;
            }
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
                    MixerW::Gdp(m) => {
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
                    MixerW::Sparse(m) => {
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
        if resume_serial {
            g.pass.resume_serial()?;
            Ok((g, false))
        } else {
            g.pass.memory_barrier()?;
            Ok((g, overlap))
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/graph_ir/mistral5_mx.rs"]
mod mx_tests;
