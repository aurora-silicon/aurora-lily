//! ANE-accelerated dense prefill projections for Qwen4-35B-A3B (`qwen4exp`) on
//! non-matrix-unit Apple Silicon GPUs (M3/M4 H15/H16, or H17 where requested).
//!
//! Offloads three classes of per-layer dense prefill work from Borealis to
//! Linux `accel/ane` via zero-copy `dma-buf` + `SYNC_FD` fences (with CPU
//! `mmap` in-place fallback under `LILY_ANE_NO_DMABUF=1`):
//!
//! 1. **GDN mixer projections** (30 layers): fused `[in_proj_qkv; in_proj_z]`
//!    (`10240 x 2048`, overlapping GPU `in_proj_a`/`in_proj_b`) and `out_proj`
//!    (`2048 x 4096`), pre-regrouped to match `gguf.rs`'s tiled value-head
//!    order.
//! 2. **Full Attention mixer projections** (10 layers): fused `[q; k; v]`
//!    (`9216 x 2048`, overlapping GPU `indexer.qk_proj`) and `o_proj`
//!    (`2048 x 4096`).
//! 3. **Shared Expert SwiGLU FFN** (all 40 layers): compiled into a single
//!    fused SwiGLU `.hwx` subgraph (`2048 -> 512 -> 2048`) and launched via
//!    [`AneLinear::kick_bf16`] before MoE routing so ANE executes the shared
//!    expert concurrently with GPU routed experts (`moe_grouped_sgemm` on
//!    non-matrix-unit GPUs or `moe_grouped_routed_with_steps` on matrix-unit
//!    GPUs), then joined via [`AneLinear::finish_bf16`] right before
//!    `qg_moe_combine`.

use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use rayon::prelude::*;

use super::config::{LayerType, Qwen4ExpConfig};
use super::gguf::{dequant_attn_ane, dequant_gdn_ane, dequant_shared_ffn_ane};
use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
use crate::ane_ffn::{
    AneKickHandle, AneLinear, AneQuant, AneSharedSurfacePair, DEFAULT_MIN_ROWS,
    PendingRing, SEM_RING_SLOTS, compile_swiglu_ffn_weights, compile_weights_with_bias,
    estimate_gated_ffn_resident_bytes_for, estimate_linear_resident_bytes_for,
    h16_load_transient_hwx_bytes, parse_prefill_env_with_default,
    resolve_prefill_config_with_default,
};
use crate::ane_hwx::{AneTarget, surface_alloc_bytes};
use crate::gguf::Gguf;
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Default ANE prefill spatial width for Qwen4-35B-A3B (`512` matches the
/// 512-token prefill sweet spot on H16 with zero internal sub-chunk
/// `commit_wait` stalls while supporting larger chunks via sub-chunking).
pub const QWEN4_ANE_DEFAULT_CHUNK_M: usize = 512;

/// Default minimum prefill rows before routing dense layers to ANE on GPUs
/// with native matrix units (`ctx.matrix_units()`): short prompts suffer from
/// padding overhead on wide ANE spatial chunks and stay faster on GPU.
pub const MATRIX_UNITS_DEFAULT_MIN_ROWS: usize = 256;

/// Layers compiled in parallel per batch (bounds peak temporary F32 dequant +
/// regroup buffers to ~512 MiB on 35B GDN layers while keeping load fast).
const COMPILE_BATCH_LAYERS: usize = 2;

fn parse_bool_env(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

struct CompiledLayerHwx {
    il: usize,
    mixer_in: Option<(Vec<u8>, usize, usize)>,
    mixer_out: Option<(Vec<u8>, usize, usize)>,
    shared_ffn: Option<(Vec<u8>, usize, usize)>,
}

struct Qwen4AneLayer {
    mixer_in: Option<AneLinear>,
    mixer_out: Option<AneLinear>,
    shared_ffn: Option<AneLinear>,
}

/// Per-layer ANE programs for Qwen4-35B-A3B prefill.
pub struct Qwen4AnePrefill {
    pub chunk_m: usize,
    pub shared_chunk_m: usize,
    pub min_rows: usize,
    pub quant: AneQuant,
    pub dmabuf_sync: bool,
    pub shared_surfaces: bool,
    matrix_units: bool,
    pub surface_bytes: u64,
    pub non_vulkan_bytes: u64,
    pub total_resident_bytes: u64,
    layers: Vec<Option<RefCell<Qwen4AneLayer>>>,
}

/// Tracks an in-flight multi-subchunk ANE shared-expert SwiGLU FFN across the
/// GPU MoE stages so sub-chunks unpack and relaunch concurrently with routed
/// experts.
#[derive(Debug)]
pub struct SharedFfnState {
    row_off: usize,
    handle: Option<AneKickHandle>,
}

impl Qwen4AnePrefill {
    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub fn non_vulkan_resident_bytes(&self) -> usize {
        self.non_vulkan_bytes as usize
    }

    /// Probes `/dev/accel` + Borealis capabilities and compiles/loads Qwen4
    /// dense prefill projections onto ANE. Honors `LILY_ANE_PREFILL`
    /// (`0`/`off` disables, `int4`/`int8`/`fp16`/`all`/`all:int4`/etc.),
    /// `LILY_ANE_PREFILL_MIXER`, `LILY_ANE_PREFILL_SHARED`,
    /// `LILY_ANE_PREFILL_M`, `LILY_ANE_PREFILL_SHARED_M`,
    /// `LILY_ANE_PREFILL_MIN_ROWS`, `LILY_ANE_PREFILL_LAYERS`, and
    /// `LILY_ANE_NO_DMABUF`.
    ///
    /// When `loop_core` is `Some((core_start, core_end))`, loads looped core
    /// layers first so partial ANE layer budgets prioritize layers executed on
    /// every core pass.
    ///
    /// When `max_ane_bytes` is `Some(cap)`, stops loading further ANE programs
    /// once total physical ANE resident memory (Vulkan-imported `dma-buf`
    /// surfaces plus non-Vulkan kernel HWX/snapshot allocations) would exceed
    /// `cap` so memory-constrained systems keep headroom for the GGUF expert
    /// cache and session.
    pub fn maybe_load(
        ctx: &MetalContext,
        g: &Gguf,
        cfg: &Qwen4ExpConfig,
        max_ane_bytes: Option<u64>,
        loop_core: Option<(usize, usize)>,
    ) -> Result<Option<Self>> {
        let env_prefill = std::env::var("LILY_ANE_PREFILL").ok();
        let env_mixer = std::env::var("LILY_ANE_PREFILL_MIXER").ok();
        if let Some(raw) = env_prefill.as_deref()
            && parse_prefill_env_with_default(
                Some(raw),
                env_mixer.as_deref(),
                AneQuant::Int8,
            )
            .is_none()
        {
            return Ok(None);
        }

        let no_dmabuf = std::env::var("LILY_ANE_NO_DMABUF")
            .ok()
            .and_then(|v| parse_bool_env(&v))
            .unwrap_or(false);
        let enable_shared = std::env::var("LILY_ANE_PREFILL_SHARED")
            .ok()
            .and_then(|v| parse_bool_env(&v))
            .unwrap_or(true);
        let no_subgraph = std::env::var("LILY_ANE_NO_SUBGRAPH")
            .ok()
            .and_then(|v| parse_bool_env(&v))
            .unwrap_or(false);

        let devs = match probe_devices() {
            Ok(d) => d,
            Err(e) => {
                if env_prefill.is_some() {
                    eprintln!(
                        "qwen4 ane: probing /dev/accel failed ({e:#}); staying on GPU"
                    );
                }
                return Ok(None);
            }
        };
        let dev = devs.into_iter().find(|d| {
            d.abi_version == DRM_ANE_ABI_V3
                && d.supports_h16_in_place()
                && d.wedged != Some(true)
                && AneTarget::from_chip_family(d.chip_family).is_ok()
        });
        let Some(dev) = dev else {
            if env_prefill.is_some() {
                eprintln!(
                    "qwen4 ane: no healthy ABI v3 H16/H17 ANE node found; staying on GPU"
                );
            }
            return Ok(None);
        };

        let vk_caps = ctx.external_interop_caps();
        let dmabuf_sync = !no_dmabuf
            && dev.supports_h16_dmabuf_sync()
            && vk_caps.dma_buf
            && vk_caps.queue_family_foreign
            && vk_caps.sync_file_import
            && vk_caps.sync_file_export;

        let auto_supported = !ctx.matrix_units() && dmabuf_sync;
        // Qwen4's dense mixer and shared-expert weights are high-precision
        // (Q8_0/Q5_K/Q4_K even in IQ1_M checkpoints): ANE int8 matches GPU
        // greedy output 100% (top-10 KL ~0.008–0.012), whereas int4 degrades
        // KL ~13x. Default to int8 unless the user explicitly selects int4 or
        // fp16/f16.
        let Some(prefill_cfg) = resolve_prefill_config_with_default(
            env_prefill.as_deref(),
            env_mixer.as_deref(),
            auto_supported,
            AneQuant::Int8,
        ) else {
            return Ok(None);
        };
        let quant = prefill_cfg.quant;
        let enable_mixer = prefill_cfg.enable_mixer;
        let enable_shared = enable_shared && !no_subgraph;
        if !enable_mixer && !enable_shared {
            return Ok(None);
        }

        let explicit_chunk_m = std::env::var("LILY_ANE_PREFILL_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0);
        let chunk_m = explicit_chunk_m.unwrap_or(QWEN4_ANE_DEFAULT_CHUNK_M);
        let explicit_shared_m = std::env::var("LILY_ANE_PREFILL_SHARED_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0);
        let n_layer = cfg.num_hidden_layers;
        let explicit_layers = std::env::var("LILY_ANE_PREFILL_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let max_layers = explicit_layers.unwrap_or(n_layer).min(n_layer);
        // Honor an explicit `LILY_ANE_PREFILL_LAYERS` override over the
        // automatic ANE memory budget before resolving `shared_chunk_m` so
        // power users and benchmarks pinning a layer count also get the
        // uncapped 1024-row shared FFN chunk size.
        let max_ane_bytes = effective_max_ane_bytes(explicit_layers, max_ane_bytes);
        let shared_chunk_m = resolve_shared_chunk_m(
            explicit_shared_m,
            explicit_chunk_m,
            dmabuf_sync,
            ctx.matrix_units(),
            chunk_m,
            max_ane_bytes,
        );
        let min_rows = std::env::var("LILY_ANE_PREFILL_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| default_min_rows_for(ctx.matrix_units()));

        let t0 = Instant::now();
        let chip = dev.chip_family;
        let dev_path: &Path = &dev.path;
        let h = cfg.hidden_size;
        let fs = cfg.shared_expert_intermediate_size;
        let gdn_in_out = cfg.gdn_conv_channels()
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gdn_inner = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let attn_qg = 2 * cfg.num_attention_heads * cfg.head_dim;
        let attn_kv = cfg.num_key_value_heads * cfg.head_dim;
        let attn_qkv_out = attn_qg + 2 * attn_kv;
        let attn_hq = cfg.num_attention_heads * cfg.head_dim;

        let mut layers: Vec<Option<RefCell<Qwen4AneLayer>>> =
            (0..n_layer).map(|_| None).collect();
        let mut total_surface_bytes = 0u64;
        let mut total_non_vulkan_bytes = 0u64;
        let mut total_resident_bytes = 0u64;
        let mut total_hwx_bytes = 0u64;
        let mut mixer_loaded_layers = 0usize;
        let mut mixer_loaded_projs = 0usize;
        let mut shared_loaded_layers = 0usize;
        let mut stopped = false;

        let batch_layers =
            if max_ane_bytes.is_some() { 1 } else { COMPILE_BATCH_LAYERS };

        let layer_order = build_layer_order(n_layer, max_layers, loop_core);
        let use_shared_surfaces = dmabuf_sync && dev.supports_h16_external_surfaces();
        let pool_sizes = compute_surface_pool_sizes(
            cfg,
            &layer_order,
            enable_mixer,
            enable_shared,
            chunk_m,
            shared_chunk_m,
        );
        // Allocate each role's shared surface pool lazily on the first loaded
        // projection of that role so an unused pool (e.g. `shared_pool` under
        // a tight `max_ane_bytes`) never starves earlier layer-0 projections.
        let mut mixer_pool = LazySharedPool::new(
            use_shared_surfaces,
            pool_sizes.mixer_in_bytes,
            pool_sizes.mixer_out_bytes,
        );
        let mut shared_pool = LazySharedPool::new(
            use_shared_surfaces,
            pool_sizes.shared_in_bytes,
            pool_sizes.shared_out_bytes,
        );

        let retain_snapshot = !dev.drops_h16_replay_snapshot();
        let est_lin_bytes =
            |in_c: usize, out_c: usize, cm: usize, incl_surf: bool| -> u64 {
                estimate_linear_resident_bytes_for(
                    quant,
                    in_c,
                    out_c,
                    cm,
                    retain_snapshot,
                    incl_surf,
                )
            };
        let est_lin_peak =
            |in_c: usize, out_c: usize, cm: usize, incl_surf: bool| -> u64 {
                // `H16_LOAD` transiently holds the `.hwx` copy before freeing it on
                // `DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT` kernels.
                estimate_linear_resident_bytes_for(
                    quant, in_c, out_c, cm, true, incl_surf,
                )
            };
        let est_shared_bytes = |cm: usize, incl_surf: bool| -> u64 {
            estimate_gated_ffn_resident_bytes_for(
                quant,
                h,
                fs,
                cm,
                retain_snapshot,
                incl_surf,
            )
        };
        let est_shared_peak = |cm: usize, incl_surf: bool| -> u64 {
            estimate_gated_ffn_resident_bytes_for(quant, h, fs, cm, true, incl_surf)
        };
        let layer_min_peak_bytes = |il: usize,
                                    mixer_pending: u64,
                                    mixer_uses_shared: bool,
                                    shared_pending: u64,
                                    shared_uses_shared: bool|
         -> u64 {
            let mixer_first_peak = match cfg.layer_types[il] {
                LayerType::LinearAttention => {
                    est_lin_peak(h, gdn_in_out, chunk_m, !mixer_uses_shared)
                }
                LayerType::FullAttention => {
                    est_lin_peak(h, attn_qkv_out, chunk_m, !mixer_uses_shared)
                }
            };
            let shared_first_peak =
                est_shared_peak(shared_chunk_m, !shared_uses_shared);
            first_projection_peak_bytes(
                enable_mixer,
                enable_shared,
                mixer_first_peak,
                shared_first_peak,
                mixer_pending,
                shared_pending,
            )
        };

        for batch_start in (0..layer_order.len()).step_by(batch_layers) {
            if stopped {
                break;
            }
            let first_il = layer_order[batch_start];
            let first_layer_peak = layer_min_peak_bytes(
                first_il,
                mixer_pool.pending_bytes(),
                mixer_pool.uses_shared(),
                shared_pool.pending_bytes(),
                shared_pool.uses_shared(),
            );
            if let Some(cap) = max_ane_bytes
                && total_resident_bytes.saturating_add(first_layer_peak) > cap
            {
                if mixer_loaded_projs > 0 || shared_loaded_layers > 0 {
                    eprintln!(
                        "qwen4 ane: reached total ANE budget ({:.0} MiB) before layer {first_il}; remaining layers stay on GPU",
                        cap as f64 / (1u64 << 20) as f64
                    );
                }
                break;
            }
            // Only compile layers whose first projection can still fit within
            // the remaining total ANE budget (including transient H16_LOAD
            // snapshot headroom and any unallocated role surface pool) so we
            // never compile a batch we cannot load.
            let mut batch_end = batch_start;
            let mut planned_bytes = total_resident_bytes;
            let mut planned_mixer_pending = mixer_pool.pending_bytes();
            let mut planned_shared_pending = shared_pool.pending_bytes();
            let mixer_incl = !mixer_pool.uses_shared();
            let shared_incl = !shared_pool.uses_shared();
            while batch_end < layer_order.len()
                && batch_end - batch_start < batch_layers
            {
                let il = layer_order[batch_end];
                let first_peak = layer_min_peak_bytes(
                    il,
                    planned_mixer_pending,
                    mixer_pool.uses_shared(),
                    planned_shared_pending,
                    shared_pool.uses_shared(),
                );
                if let Some(cap) = max_ane_bytes
                    && planned_bytes.saturating_add(first_peak) > cap
                {
                    break;
                }
                let kind = cfg.layer_types[il];
                let layer_est = (if enable_mixer {
                    let pool_cost = std::mem::take(&mut planned_mixer_pending);
                    pool_cost.saturating_add(match kind {
                        LayerType::LinearAttention => {
                            est_lin_bytes(h, gdn_in_out, chunk_m, mixer_incl)
                                .saturating_add(est_lin_bytes(
                                    gdn_inner, h, chunk_m, mixer_incl,
                                ))
                        }
                        LayerType::FullAttention => {
                            est_lin_bytes(h, attn_qkv_out, chunk_m, mixer_incl)
                                .saturating_add(est_lin_bytes(
                                    attn_hq, h, chunk_m, mixer_incl,
                                ))
                        }
                    })
                } else {
                    0
                })
                .saturating_add(if enable_shared {
                    let pool_cost = std::mem::take(&mut planned_shared_pending);
                    pool_cost
                        .saturating_add(est_shared_bytes(shared_chunk_m, shared_incl))
                } else {
                    0
                });
                planned_bytes = planned_bytes.saturating_add(layer_est);
                batch_end += 1;
            }
            if batch_end == batch_start {
                break;
            }
            let compiled: Vec<CompiledLayerHwx> = layer_order[batch_start..batch_end]
                .par_iter()
                .copied()
                .map(|il| {
                    let kind = cfg.layer_types[il];
                    let (mixer_in, mixer_out) = if enable_mixer {
                        match kind {
                            LayerType::LinearAttention => match dequant_gdn_ane(g, cfg, il) {
                                Ok((qkvz, out_w)) => {
                                    let min = compile_weights_with_bias(
                                        chip, quant, chunk_m, h, gdn_in_out, &qkvz, None,
                                    )
                                    .ok()
                                    .map(|hwx| (hwx, h, gdn_in_out));
                                    let mout = compile_weights_with_bias(
                                        chip, quant, chunk_m, gdn_inner, h, &out_w, None,
                                    )
                                    .ok()
                                    .map(|hwx| (hwx, gdn_inner, h));
                                    (min, mout)
                                }
                                Err(e) => {
                                    eprintln!(
                                        "qwen4 ane: layer {il} GDN dequant skipped: {e:#}"
                                    );
                                    (None, None)
                                }
                            },
                            LayerType::FullAttention => match dequant_attn_ane(g, cfg, il) {
                                Ok((qkv, o_w)) => {
                                    let min = compile_weights_with_bias(
                                        chip,
                                        quant,
                                        chunk_m,
                                        h,
                                        attn_qkv_out,
                                        &qkv,
                                        None,
                                    )
                                    .ok()
                                    .map(|hwx| (hwx, h, attn_qkv_out));
                                    let mout = compile_weights_with_bias(
                                        chip, quant, chunk_m, attn_hq, h, &o_w, None,
                                    )
                                    .ok()
                                    .map(|hwx| (hwx, attn_hq, h));
                                    (min, mout)
                                }
                                Err(e) => {
                                    eprintln!(
                                        "qwen4 ane: layer {il} Attn dequant skipped: {e:#}"
                                    );
                                    (None, None)
                                }
                            },
                        }
                    } else {
                        (None, None)
                    };

                    let shared_ffn = if enable_shared {
                        match dequant_shared_ffn_ane(g, cfg, il) {
                            Ok((gate_w, up_w, down_w)) => compile_swiglu_ffn_weights(
                                chip,
                                quant,
                                shared_chunk_m,
                                h,
                                fs,
                                &gate_w,
                                &up_w,
                                &down_w,
                            )
                            .ok()
                            .map(|hwx| (hwx, h, h)),
                            Err(e) => {
                                eprintln!(
                                    "qwen4 ane: layer {il} shared FFN dequant skipped: {e:#}"
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };

                    CompiledLayerHwx { il, mixer_in, mixer_out, shared_ffn }
                })
                .collect();

            for item in compiled {
                if stopped {
                    break;
                }
                let il = item.il;
                let mut load_one = |spec: Option<(Vec<u8>, usize, usize)>,
                                    cm: usize,
                                    est_no_surf: u64,
                                    est_with_surf: u64,
                                    pool_slot: &mut LazySharedPool,
                                    label: &str|
                 -> Option<AneLinear> {
                    if stopped {
                        return None;
                    }
                    let (hwx, in_c, out_c) = spec?;
                    let transient =
                        h16_load_transient_hwx_bytes(hwx.len(), retain_snapshot);
                    let pending_pool = pool_slot.pending_bytes();
                    let est = if pool_slot.uses_shared() {
                        est_no_surf
                    } else {
                        est_with_surf
                    };
                    if let Some(cap) = max_ane_bytes
                        && total_resident_bytes
                            .saturating_add(pending_pool)
                            .saturating_add(est)
                            .saturating_add(transient)
                            > cap
                    {
                        eprintln!(
                            "qwen4 ane: reached total ANE budget ({:.0} MiB) at layer {il} ({label}); remaining layers stay on GPU",
                            cap as f64 / (1u64 << 20) as f64
                        );
                        stopped = true;
                        return None;
                    }
                    let mut created_pool: Option<(u64, u64)> = None;
                    if let LazySharedPool::Pending { in_bytes, out_bytes } = *pool_slot
                    {
                        match AneSharedSurfacePair::create(
                            ctx, dev_path, in_bytes, out_bytes,
                        ) {
                            Ok(pair) => {
                                let pool_surf = pair.surface_bytes() as u64;
                                let pool_total = pair.total_bytes() as u64;
                                if let Some(cap) = max_ane_bytes
                                    && total_resident_bytes
                                        .saturating_add(pool_total)
                                        .saturating_add(est_no_surf)
                                        .saturating_add(transient)
                                        > cap
                                {
                                    eprintln!(
                                        "qwen4 ane: reached total ANE budget ({:.0} MiB) at layer {il} ({label}); remaining layers stay on GPU",
                                        cap as f64 / (1u64 << 20) as f64
                                    );
                                    drop(pair);
                                    stopped = true;
                                    return None;
                                }
                                *pool_slot = LazySharedPool::Ready(pair);
                                created_pool = Some((pool_surf, pool_total));
                            }
                            Err(e) => {
                                eprintln!(
                                    "qwen4 ane: shared surface pool create failed ({label}: {e:#}); falling back to per-program surfaces"
                                );
                                *pool_slot = LazySharedPool::Disabled;
                                if let Some(cap) = max_ane_bytes
                                    && total_resident_bytes
                                        .saturating_add(est_with_surf)
                                        .saturating_add(transient)
                                        > cap
                                {
                                    eprintln!(
                                        "qwen4 ane: reached total ANE budget ({:.0} MiB) at layer {il} ({label}); remaining layers stay on GPU",
                                        cap as f64 / (1u64 << 20) as f64
                                    );
                                    stopped = true;
                                    return None;
                                }
                            }
                        }
                    }
                    match AneLinear::load_hwx_with_shared_surfaces(
                        ctx,
                        dev_path,
                        &hwx,
                        cm,
                        in_c,
                        out_c,
                        dmabuf_sync,
                        pool_slot.as_pair(),
                    ) {
                        Ok(lin) => {
                            let (pool_surf, pool_total) =
                                created_pool.unwrap_or((0, 0));
                            let actual = lin.total_resident_bytes() as u64;
                            if let Some(cap) = max_ane_bytes
                                && total_resident_bytes
                                    .saturating_add(pool_total)
                                    .saturating_add(actual)
                                    > cap
                            {
                                eprintln!(
                                    "qwen4 ane: reached total ANE budget ({:.0} MiB) at layer {il} ({label}); remaining layers stay on GPU",
                                    cap as f64 / (1u64 << 20) as f64
                                );
                                drop(lin);
                                if created_pool.is_some() {
                                    *pool_slot = LazySharedPool::Disabled;
                                }
                                stopped = true;
                                return None;
                            }
                            total_hwx_bytes =
                                total_hwx_bytes.saturating_add(hwx.len() as u64);
                            total_surface_bytes = total_surface_bytes
                                .saturating_add(pool_surf)
                                .saturating_add(lin.surface_bytes() as u64);
                            total_non_vulkan_bytes = total_non_vulkan_bytes
                                .saturating_add(lin.non_vulkan_resident_bytes() as u64);
                            total_resident_bytes = total_resident_bytes
                                .saturating_add(pool_total)
                                .saturating_add(actual);
                            Some(lin)
                        }
                        Err(e) => {
                            if created_pool.is_some() {
                                *pool_slot = LazySharedPool::Disabled;
                            }
                            eprintln!(
                                "qwen4 ane: stopped loading at layer {il}/{n_layer} ({label}): {e:#}"
                            );
                            stopped = true;
                            None
                        }
                    }
                };

                let ((min_no_surf, min_with_surf), (mout_no_surf, mout_with_surf)) =
                    match cfg.layer_types[il] {
                        LayerType::LinearAttention => (
                            (
                                est_lin_bytes(h, gdn_in_out, chunk_m, false),
                                est_lin_bytes(h, gdn_in_out, chunk_m, true),
                            ),
                            (
                                est_lin_bytes(gdn_inner, h, chunk_m, false),
                                est_lin_bytes(gdn_inner, h, chunk_m, true),
                            ),
                        ),
                        LayerType::FullAttention => (
                            (
                                est_lin_bytes(h, attn_qkv_out, chunk_m, false),
                                est_lin_bytes(h, attn_qkv_out, chunk_m, true),
                            ),
                            (
                                est_lin_bytes(attn_hq, h, chunk_m, false),
                                est_lin_bytes(attn_hq, h, chunk_m, true),
                            ),
                        ),
                    };
                let mixer_in = load_one(
                    item.mixer_in,
                    chunk_m,
                    min_no_surf,
                    min_with_surf,
                    &mut mixer_pool,
                    "mixer_in",
                );
                let mixer_out = load_one(
                    item.mixer_out,
                    chunk_m,
                    mout_no_surf,
                    mout_with_surf,
                    &mut mixer_pool,
                    "mixer_out",
                );
                let shared_ffn = load_one(
                    item.shared_ffn,
                    shared_chunk_m,
                    est_shared_bytes(shared_chunk_m, false),
                    est_shared_bytes(shared_chunk_m, true),
                    &mut shared_pool,
                    "shared_ffn",
                );

                let m_count =
                    usize::from(mixer_in.is_some()) + usize::from(mixer_out.is_some());
                if m_count > 0 {
                    mixer_loaded_layers += 1;
                    mixer_loaded_projs += m_count;
                }
                if shared_ffn.is_some() {
                    shared_loaded_layers += 1;
                }
                if m_count > 0 || shared_ffn.is_some() {
                    layers[il] = Some(RefCell::new(Qwen4AneLayer {
                        mixer_in,
                        mixer_out,
                        shared_ffn,
                    }));
                }
            }
        }

        if mixer_loaded_projs == 0 && shared_loaded_layers == 0 {
            return Ok(None);
        }

        let shared_surfaces = mixer_pool.is_ready() || shared_pool.is_ready();
        let mode_label = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        let surf_label = if shared_surfaces { " (shared pool)" } else { "" };
        eprintln!(
            "qwen4 ane: loaded {mixer_loaded_layers}/{n_layer} mixer layers ({mixer_loaded_projs} projs) + \
             {shared_loaded_layers}/{n_layer} shared-expert subgraphs on {} ({}, {}, {}, chunk_m={}/{}, min_rows={}, \
             hwx={:.0} MiB, surfaces={:.0} MiB{surf_label}, non_vk={:.0} MiB) in {:.2}s",
            dev.path.display(),
            dev.chip_name(),
            quant.name(),
            mode_label,
            chunk_m,
            shared_chunk_m,
            min_rows,
            total_hwx_bytes as f64 / (1u64 << 20) as f64,
            total_surface_bytes as f64 / (1u64 << 20) as f64,
            total_non_vulkan_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );
        Ok(Some(Self {
            chunk_m,
            shared_chunk_m,
            min_rows,
            quant,
            dmabuf_sync,
            shared_surfaces,
            matrix_units: ctx.matrix_units(),
            surface_bytes: total_surface_bytes,
            non_vulkan_bytes: total_non_vulkan_bytes,
            total_resident_bytes,
            layers,
        }))
    }

    pub fn has_mixer_in(&self, il: usize) -> bool {
        self.layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().mixer_in.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_mixer_out(&self, il: usize) -> bool {
        self.layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().mixer_out.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_shared_ffn(&self, il: usize) -> bool {
        self.layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().shared_ffn.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    /// Splits multi-subchunk dense mixer projections so ANE runs the bulk of
    /// rows while the GPU runs the remaining tail concurrently inside
    /// `while_ane_runs`.
    fn mixer_ane_rows(&self, m: usize) -> usize {
        mixer_ane_rows_for(self.dmabuf_sync, self.matrix_units, self.chunk_m, m)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_mixer_in<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        m: usize,
        outputs: &[(&Tensor, usize, usize)],
        while_ane_runs: impl FnOnce(&ComputePass<'a>) -> Result<()>,
        mut gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Qwen4 ANE mixer_in called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Qwen4 ANE layer loaded"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .mixer_in
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE mixer_in"))?;
        let in_c = proj.in_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let m_ane = self.mixer_ane_rows(m);
        let n_ane = m_ane.div_ceil(self.chunk_m);
        let m_gpu = m - m_ane;
        let mut gpu_done = 0usize;
        let mut while_ane = Some(while_ane_runs);
        let mut row_off = 0usize;
        let mut sub_idx = 0usize;
        while row_off < m_ane {
            let cm = (m_ane - row_off).min(self.chunk_m);
            let in_view = input.view(row_off * in_c, &[cm * in_c])?;
            let out_views: Vec<(Tensor, usize, usize)> = outputs
                .iter()
                .map(|&(dst, ch_off, out_c)| {
                    Ok((dst.view(row_off * out_c, &[cm * out_c])?, ch_off, out_c))
                })
                .collect::<Result<_>>()?;
            let out_refs: Vec<(&Tensor, usize, usize)> =
                out_views.iter().map(|(t, co, oc)| (t, *co, *oc)).collect();
            let cb = while_ane.take();
            let left_subs = n_ane - sub_idx;
            let gpu_rem = m_gpu - gpu_done;
            let slice_rows = if gpu_rem == 0 {
                0
            } else if left_subs == 1 {
                gpu_rem
            } else {
                // Align GPU row slices to 64 rows to match the 64x128 wide
                // cooperative-matrix tile height without half-empty tail tiles.
                let raw = gpu_rem.div_ceil(left_subs);
                raw.div_ceil(64).saturating_mul(64).min(gpu_rem)
            };
            let slice_start = m_ane + gpu_done;
            gpu_done += slice_rows;
            pass = proj.run_bf16(
                ctx,
                pass,
                ring,
                &begin_pass,
                &in_view,
                cm,
                &out_refs,
                |p| {
                    if let Some(f) = cb {
                        f(p)?;
                    }
                    if slice_rows > 0 {
                        gpu_row_slice(p, slice_start, slice_rows)?;
                    }
                    Ok(())
                },
            )?;
            row_off += cm;
            sub_idx += 1;
            if row_off < m_ane && need_retire {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
        }
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_mixer_out<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
        mut gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Qwen4 ANE mixer_out called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Qwen4 ANE layer loaded"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .mixer_out
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE mixer_out"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let m_ane = self.mixer_ane_rows(m);
        let n_ane = m_ane.div_ceil(self.chunk_m);
        let m_gpu = m - m_ane;
        let mut gpu_done = 0usize;
        let mut row_off = 0usize;
        let mut sub_idx = 0usize;
        while row_off < m_ane {
            let cm = (m_ane - row_off).min(self.chunk_m);
            let in_view = input.view(row_off * in_c, &[cm * in_c])?;
            let out_view = output.view(row_off * out_c, &[cm * out_c])?;
            let left_subs = n_ane - sub_idx;
            let gpu_rem = m_gpu - gpu_done;
            let slice_rows = if gpu_rem == 0 {
                0
            } else if left_subs == 1 {
                gpu_rem
            } else {
                let raw = gpu_rem.div_ceil(left_subs);
                raw.div_ceil(64).saturating_mul(64).min(gpu_rem)
            };
            let slice_start = m_ane + gpu_done;
            gpu_done += slice_rows;
            pass = proj.run_bf16(
                ctx,
                pass,
                ring,
                &begin_pass,
                &in_view,
                cm,
                &[(&out_view, 0, out_c)],
                |p| {
                    if slice_rows > 0 {
                        gpu_row_slice(p, slice_start, slice_rows)?;
                    }
                    Ok(())
                },
            )?;
            row_off += cm;
            sub_idx += 1;
            if row_off < m_ane && need_retire {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
        }
        Ok(pass)
    }

    /// Kicks layer `il`'s fused shared-expert SwiGLU FFN on ANE for the first
    /// `min(m, shared_chunk_m)` rows and returns a new GPU pass for overlapping
    /// MoE routing + routed experts. Remaining sub-chunks are stepped inside
    /// [`Self::advance_shared_ffn`] between GPU MoE stages and completed in
    /// [`Self::finish_shared_ffn`].
    #[allow(clippy::too_many_arguments)]
    pub fn kick_shared_ffn<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        m: usize,
    ) -> Result<(ComputePass<'a>, SharedFfnState)> {
        ensure!(m > 0, "Qwen4 ANE shared_ffn called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Qwen4 ANE layer loaded"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .shared_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE shared_ffn"))?;
        let cm0 = m.min(self.shared_chunk_m);
        let in_c = proj.in_channels();
        let in_view = input.view(0, &[cm0 * in_c])?;
        let (next_pass, handle) =
            proj.kick_bf16(ctx, pass, ring, begin_pass, &in_view, cm0)?;
        Ok((next_pass, SharedFfnState { row_off: 0, handle: Some(handle) }))
    }

    /// Steps layer `il`'s in-flight shared-expert ANE FFN at a GPU MoE stage
    /// boundary: if more sub-chunks remain (`next_off < m`), unpacks the
    /// already-completed sub-chunk into `shared_out` and immediately kicks the
    /// next sub-chunk on ANE in the same pass so ANE runs concurrently with the
    /// next GPU MoE stage. No-op when all rows are already in flight.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_shared_ffn<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        shared_out: &Tensor,
        m: usize,
        state: &mut SharedFfnState,
    ) -> Result<ComputePass<'a>> {
        let Some(prev_rows) = state.handle.as_ref().map(AneKickHandle::rows) else {
            return Ok(pass);
        };
        let next_off = state.row_off + prev_rows;
        if next_off >= m {
            return Ok(pass);
        }
        let Some(handle) = state.handle.take() else {
            return Ok(pass);
        };
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Qwen4 ANE layer loaded"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .shared_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE shared_ffn"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let out_view = shared_out.view(state.row_off * out_c, &[prev_rows * out_c])?;
        proj.finish_bf16(ctx, &pass, &out_view, handle)?;
        if ring.max_in_flight() + 2 >= SEM_RING_SLOTS {
            pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
        }
        let cm = (m - next_off).min(self.shared_chunk_m);
        let in_view = input.view(next_off * in_c, &[cm * in_c])?;
        let (next_pass, next_handle) =
            proj.kick_bf16(ctx, pass, ring, begin_pass, &in_view, cm)?;
        state.row_off = next_off;
        state.handle = Some(next_handle);
        Ok(next_pass)
    }

    /// Waits for layer `il`'s last in-flight shared-expert ANE fence, unpacks
    /// it into `shared_out`, and pipelines any remaining sub-chunks (beyond the
    /// initial kick + MoE stage advances) before returning the active GPU pass.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_shared_ffn<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        shared_out: &Tensor,
        m: usize,
        state: &mut SharedFfnState,
    ) -> Result<ComputePass<'a>> {
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Qwen4 ANE layer loaded"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .shared_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE shared_ffn"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let mut row_off = state.row_off;
        if let Some(handle) = state.handle.take() {
            let cm = handle.rows();
            ensure!(
                row_off + cm <= m,
                "ANE shared_ffn kick rows {}..{} exceed chunk rows {m}",
                row_off,
                row_off + cm
            );
            let out_view = shared_out.view(row_off * out_c, &[cm * out_c])?;
            proj.finish_bf16(ctx, &pass, &out_view, handle)?;
            row_off += cm;
        }
        while row_off < m {
            if need_retire {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
            let cm = (m - row_off).min(self.shared_chunk_m);
            let in_view = input.view(row_off * in_c, &[cm * in_c])?;
            let out_view = shared_out.view(row_off * out_c, &[cm * out_c])?;
            pass = proj.run_bf16(
                ctx,
                pass,
                ring,
                &begin_pass,
                &in_view,
                cm,
                &[(&out_view, 0, out_c)],
                |_| Ok(()),
            )?;
            row_off += cm;
        }
        Ok(pass)
    }
}

/// Confirms all in-flight ANE completion fences and prior GPU passes *before*
/// submitting `pass` at a sub-chunk reuse boundary. Checking ANE completion
/// first keeps an ANE timeout from stalling inside Borealis's GPU queue
/// watcher and faulting the Vulkan context; once confirmed signaled,
/// `pass.commit_wait()` executes the unpack and retires `proj`'s external
/// semaphores cleanly before the next sub-chunk reuses them.
fn retire_subchunk<'a>(
    ctx: &'a MetalContext,
    pass: ComputePass<'a>,
    ring: &mut PendingRing<'a>,
    begin_pass: &impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
    proj: &AneLinear,
) -> Result<ComputePass<'a>> {
    if let Err(e) = ring.drain() {
        proj.quarantine();
        return Err(e);
    }
    pass.commit_wait()?;
    begin_pass(ctx)
}

fn default_min_rows_for(matrix_units: bool) -> usize {
    if matrix_units { MATRIX_UNITS_DEFAULT_MIN_ROWS } else { DEFAULT_MIN_ROWS }
}

/// Clears the automatic ANE memory budget when `LILY_ANE_PREFILL_LAYERS` pins
/// an explicit layer count.
fn effective_max_ane_bytes(
    explicit_layers: Option<usize>,
    max_ane_bytes: Option<u64>,
) -> Option<u64> {
    if explicit_layers.is_some() { None } else { max_ane_bytes }
}

/// Resolves the spatial width for the fused shared-expert SwiGLU FFN program.
/// On non-matrix-unit GPUs, upgrades the default 512-row program to 1024 rows
/// when ANE headroom is at least 4 GiB (matching the 4 GPU MoE stages at 4K).
/// On matrix-unit GPUs (opt-in ANE), upgrades `512..1024` programs to 1024 rows
/// once ANE headroom is at least 1 GiB so 1K/2K chunks overlap in 1–2 launches.
fn resolve_shared_chunk_m(
    explicit_shared_m: Option<usize>,
    explicit_chunk_m: Option<usize>,
    dmabuf_sync: bool,
    matrix_units: bool,
    chunk_m: usize,
    max_ane_bytes: Option<u64>,
) -> usize {
    if let Some(sm) = explicit_shared_m {
        return sm;
    }
    if !dmabuf_sync {
        return chunk_m;
    }
    if matrix_units {
        if (QWEN4_ANE_DEFAULT_CHUNK_M..1024).contains(&chunk_m)
            && max_ane_bytes.is_none_or(|cap| cap >= (1024u64 << 20))
        {
            return 1024;
        }
        return chunk_m;
    }
    if explicit_chunk_m.is_none()
        && chunk_m == QWEN4_ANE_DEFAULT_CHUNK_M
        && max_ane_bytes.is_none_or(|cap| cap >= (4096u64 << 20))
    {
        chunk_m * 2
    } else {
        chunk_m
    }
}

/// Builds the layer load order up to `max_layers`. When a looped core range
/// `[core_start, core_end)` is active, core layers come first so every loaded
/// MB of ANE weights is reused across all `T` core passes per prefill chunk.
fn build_layer_order(
    n_layer: usize,
    max_layers: usize,
    loop_core: Option<(usize, usize)>,
) -> Vec<usize> {
    let limit = max_layers.min(n_layer);
    if let Some((cs, ce)) = loop_core
        && cs < ce
        && ce <= n_layer
    {
        (cs..ce).chain(0..cs).chain(ce..n_layer).take(limit).collect()
    } else {
        (0..limit).collect()
    }
}

/// Computes how many rows of an `m`-row dense mixer projection stay on ANE
/// (as a whole multiple of `chunk_m`) when `dmabuf_sync` is active, leaving
/// ~25% (`(total_chunks + 2) / 4` chunks of `chunk_m`, starting at 2 chunks)
/// to run concurrently on the GPU inside `while_ane_runs`. On matrix-unit GPUs,
/// also overlaps a single `chunk_m` ANE launch with a >=64-row GPU tail and
/// drops small (<= `chunk_m / 2`) non-multiple ANE tails onto 64-row-aligned
/// GPU slices.
fn mixer_ane_rows_for(
    dmabuf_sync: bool,
    matrix_units: bool,
    chunk_m: usize,
    m: usize,
) -> usize {
    if !dmabuf_sync || chunk_m == 0 {
        return m;
    }
    let total_chunks = m / chunk_m;
    if matrix_units && total_chunks == 1 && m > chunk_m && m - chunk_m >= 64 {
        return chunk_m;
    }
    let gpu_chunks = total_chunks.saturating_add(2) / 4;
    if gpu_chunks == 0 || gpu_chunks >= total_chunks {
        return m;
    }
    if matrix_units {
        let ane_whole = (total_chunks - gpu_chunks) * chunk_m;
        if m - ane_whole >= 64
            && (m - ane_whole).is_multiple_of(64)
            && !m.is_multiple_of(chunk_m)
            && (m % chunk_m) <= chunk_m / 2
        {
            return ane_whole;
        }
    }
    m - gpu_chunks * chunk_m
}

enum LazySharedPool {
    /// Shared surfaces unavailable or permanently disabled for this role
    /// (uses per-program surfaces).
    Disabled,
    /// Deferred until the first program of this role passes budget checks.
    Pending { in_bytes: usize, out_bytes: usize },
    /// Allocated and accounted once in `total_surface_bytes` and
    /// `total_resident_bytes`.
    Ready(AneSharedSurfacePair),
}

impl LazySharedPool {
    fn new(enabled: bool, in_bytes: usize, out_bytes: usize) -> Self {
        if enabled && in_bytes > 0 && out_bytes > 0 {
            Self::Pending { in_bytes, out_bytes }
        } else {
            Self::Disabled
        }
    }

    fn uses_shared(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    fn pending_bytes(&self) -> u64 {
        match *self {
            Self::Pending { in_bytes, out_bytes } => {
                (in_bytes as u64).saturating_add(out_bytes as u64)
            }
            Self::Disabled | Self::Ready(_) => 0,
        }
    }

    fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    fn as_pair(&self) -> Option<&AneSharedSurfacePair> {
        match self {
            Self::Ready(pair) => Some(pair),
            Self::Disabled | Self::Pending { .. } => None,
        }
    }
}

/// Minimum additional resident peak bytes needed to admit the first projection
/// of a layer (including only the pending shared surface pool for that first
/// projection's role so an unallocated `shared_pool` never starves layer-0
/// mixer loading under a tight `max_ane_bytes`).
fn first_projection_peak_bytes(
    enable_mixer: bool,
    enable_shared: bool,
    mixer_first_peak: u64,
    shared_first_peak: u64,
    mixer_pool_pending: u64,
    shared_pool_pending: u64,
) -> u64 {
    if enable_mixer {
        mixer_first_peak.saturating_add(mixer_pool_pending)
    } else if enable_shared {
        shared_first_peak.saturating_add(shared_pool_pending)
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Qwen4SurfacePoolSizes {
    mixer_in_bytes: usize,
    mixer_out_bytes: usize,
    shared_in_bytes: usize,
    shared_out_bytes: usize,
}

#[cfg(test)]
impl Qwen4SurfacePoolSizes {
    fn mixer_bytes(self) -> u64 {
        (self.mixer_in_bytes as u64).saturating_add(self.mixer_out_bytes as u64)
    }

    fn shared_bytes(self) -> u64 {
        (self.shared_in_bytes as u64).saturating_add(self.shared_out_bytes as u64)
    }

    fn total_bytes(self) -> u64 {
        self.mixer_bytes().saturating_add(self.shared_bytes())
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_surface_pool_sizes_from_dims(
    hidden: usize,
    gdn_in_out: usize,
    gdn_inner: usize,
    attn_qkv_out: usize,
    attn_hq: usize,
    has_gdn: bool,
    has_attn: bool,
    enable_mixer: bool,
    enable_shared: bool,
    has_layers: bool,
    chunk_m: usize,
    shared_chunk_m: usize,
) -> Qwen4SurfacePoolSizes {
    let (mixer_in_bytes, mixer_out_bytes) = if enable_mixer && (has_gdn || has_attn) {
        let mut max_in_c = hidden;
        let mut max_out_c = hidden;
        if has_gdn {
            max_in_c = max_in_c.max(gdn_inner);
            max_out_c = max_out_c.max(gdn_in_out);
        }
        if has_attn {
            max_in_c = max_in_c.max(attn_hq);
            max_out_c = max_out_c.max(attn_qkv_out);
        }
        (
            surface_alloc_bytes(max_in_c, chunk_m),
            surface_alloc_bytes(max_out_c, chunk_m),
        )
    } else {
        (0, 0)
    };
    let (shared_in_bytes, shared_out_bytes) = if enable_shared && has_layers {
        let b = surface_alloc_bytes(hidden, shared_chunk_m);
        (b, b)
    } else {
        (0, 0)
    };
    Qwen4SurfacePoolSizes {
        mixer_in_bytes,
        mixer_out_bytes,
        shared_in_bytes,
        shared_out_bytes,
    }
}

fn compute_surface_pool_sizes(
    cfg: &Qwen4ExpConfig,
    layer_order: &[usize],
    enable_mixer: bool,
    enable_shared: bool,
    chunk_m: usize,
    shared_chunk_m: usize,
) -> Qwen4SurfacePoolSizes {
    let h = cfg.hidden_size;
    let gdn_inner = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let gdn_in_out = cfg.gdn_conv_channels() + gdn_inner;
    let attn_qg = 2 * cfg.num_attention_heads * cfg.head_dim;
    let attn_kv = cfg.num_key_value_heads * cfg.head_dim;
    let attn_qkv_out = attn_qg + 2 * attn_kv;
    let attn_hq = cfg.num_attention_heads * cfg.head_dim;
    let has_gdn =
        layer_order.iter().any(|&il| cfg.layer_types[il] == LayerType::LinearAttention);
    let has_attn =
        layer_order.iter().any(|&il| cfg.layer_types[il] == LayerType::FullAttention);
    compute_surface_pool_sizes_from_dims(
        h,
        gdn_in_out,
        gdn_inner,
        attn_qkv_out,
        attn_hq,
        has_gdn,
        has_attn,
        enable_mixer,
        enable_shared,
        !layer_order.is_empty(),
        chunk_m,
        shared_chunk_m,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        LazySharedPool, MATRIX_UNITS_DEFAULT_MIN_ROWS, QWEN4_ANE_DEFAULT_CHUNK_M,
        build_layer_order, compute_surface_pool_sizes_from_dims, default_min_rows_for,
        effective_max_ane_bytes, first_projection_peak_bytes, mixer_ane_rows_for,
        resolve_shared_chunk_m,
    };
    use crate::ane_ffn::{
        AneQuant, DEFAULT_MIN_ROWS, estimate_gated_ffn_resident_bytes_for,
        estimate_linear_resident_bytes_for,
    };
    use crate::ane_hwx::surface_alloc_bytes;

    #[test]
    fn default_min_rows_raises_threshold_for_matrix_unit_gpus() {
        assert_eq!(default_min_rows_for(false), DEFAULT_MIN_ROWS);
        assert_eq!(default_min_rows_for(true), MATRIX_UNITS_DEFAULT_MIN_ROWS);
    }

    #[test]
    fn resolve_shared_chunk_m_respects_budget_and_matrix_units() {
        // Non-matrix-unit GPUs keep the 4 GiB headroom threshold.
        assert_eq!(
            resolve_shared_chunk_m(
                None,
                None,
                true,
                false,
                QWEN4_ANE_DEFAULT_CHUNK_M,
                Some(4096 << 20),
            ),
            1024
        );
        assert_eq!(
            resolve_shared_chunk_m(
                None,
                None,
                true,
                false,
                QWEN4_ANE_DEFAULT_CHUNK_M,
                Some(1536 << 20),
            ),
            512
        );
        // Matrix-unit GPUs upgrade 512..1024 to 1024 at >= 1 GiB headroom.
        assert_eq!(
            resolve_shared_chunk_m(
                None,
                None,
                true,
                true,
                QWEN4_ANE_DEFAULT_CHUNK_M,
                Some(1024 << 20),
            ),
            1024
        );
        assert_eq!(
            resolve_shared_chunk_m(None, Some(512), true, true, 512, Some(1024 << 20),),
            1024
        );
        assert_eq!(
            resolve_shared_chunk_m(None, Some(704), true, true, 704, Some(2048 << 20),),
            1024
        );
        assert_eq!(
            resolve_shared_chunk_m(None, Some(704), true, true, 704, Some(512 << 20),),
            704
        );
        assert_eq!(
            resolve_shared_chunk_m(
                Some(512),
                Some(704),
                true,
                true,
                704,
                Some(2048 << 20),
            ),
            512
        );
        assert_eq!(
            resolve_shared_chunk_m(None, Some(704), false, true, 704, Some(2048 << 20),),
            704
        );

        // Explicit LILY_ANE_PREFILL_LAYERS clears the automatic budget cap before
        // resolve_shared_chunk_m, so tight budgets still upgrade shared_chunk_m to 1024.
        let uncapped = effective_max_ane_bytes(Some(16), Some(512 << 20));
        assert_eq!(uncapped, None);
        assert_eq!(
            resolve_shared_chunk_m(
                None,
                None,
                true,
                false,
                QWEN4_ANE_DEFAULT_CHUNK_M,
                uncapped,
            ),
            1024
        );
        assert_eq!(
            resolve_shared_chunk_m(None, Some(704), true, true, 704, uncapped),
            1024
        );
        assert_eq!(effective_max_ane_bytes(None, Some(512 << 20)), Some(512 << 20));
    }

    #[test]
    fn build_layer_order_prioritizes_loop_core() {
        assert_eq!(build_layer_order(6, 6, None), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(build_layer_order(6, 4, Some((2, 5))), vec![2, 3, 4, 0]);
        assert_eq!(build_layer_order(6, 6, Some((2, 5))), vec![2, 3, 4, 0, 1, 5]);
        assert_eq!(build_layer_order(6, 4, Some((4, 4))), vec![0, 1, 2, 3]);
        assert_eq!(build_layer_order(6, 4, Some((2, 9))), vec![0, 1, 2, 3]);
    }

    #[test]
    fn mixer_ane_rows_splits_single_chunk_and_tail_only_on_matrix_units() {
        // Matrix-unit GPUs overlap a single chunk_m launch with a >=64-row GPU tail.
        assert_eq!(mixer_ane_rows_for(true, true, 640, 1024), 640);
        assert_eq!(mixer_ane_rows_for(true, true, 704, 1024), 704);
        assert_eq!(mixer_ane_rows_for(true, true, 768, 1024), 768);
        assert_eq!(mixer_ane_rows_for(true, true, 1024, 1024), 1024);
        assert_eq!(mixer_ane_rows_for(true, true, 992, 1024), 1024);
        // 2048 with chunk_m=640 drops the small 128-row 3rd ANE tail onto the
        // 64-row-aligned GPU slice (1280 ANE = 2x640, 768 GPU); chunk_m=704
        // keeps 2 near-full ANE sub-chunks (704+640=1344 ANE, 704 GPU).
        assert_eq!(mixer_ane_rows_for(true, true, 640, 2048), 1280);
        assert_eq!(mixer_ane_rows_for(true, true, 704, 2048), 1344);

        // Non-matrix-unit GPUs keep single-chunk remainders and small tails on ANE.
        assert_eq!(mixer_ane_rows_for(true, false, 640, 1024), 1024);
        assert_eq!(mixer_ane_rows_for(true, false, 640, 2048), 1408);
    }

    #[test]
    fn mixer_ane_rows_splits_75_25_only_for_large_dmabuf_chunks() {
        for matrix_units in [false, true] {
            // Non-dmabuf (CPU mmap fallback) never splits onto GPU.
            assert_eq!(mixer_ane_rows_for(false, matrix_units, 512, 4096), 4096);
            assert_eq!(mixer_ane_rows_for(false, matrix_units, 512, 2048), 2048);

            // Below 2 * chunk_m, all rows stay on ANE (single ANE launch).
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 1), 1);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 512), 512);

            // At >= 2 * chunk_m, offload `(total_chunks + 2) / 4` whole chunks to
            // GPU so 1K/1.5K/2K/4K prefills overlap GPU GEMM with ANE launches.
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 1024), 512);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 1536), 1024);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 2048), 1536);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 2560), 2048);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 3072), 2048);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 4096), 3072);
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 8192), 6144);

            // Non-multiple tail rows keep the remainder on ANE's last sub-chunk
            // while still assigning `(total_chunks + 2) / 4` whole chunks to GPU.
            assert_eq!(mixer_ane_rows_for(true, matrix_units, 512, 2100), 1588);
        }
    }

    #[test]
    fn qwen4_surface_pool_sizing_covers_all_projections_with_prefix_slicing() {
        // Qwen4-35B-A3B dimensions:
        //   hidden = 2048, gdn_in_out = 10240, gdn_inner = 4096,
        //   attn_qkv_out = 9216, attn_hq = 4096.
        let (h, gdn_in_out, gdn_inner, attn_qkv_out, attn_hq) =
            (2048usize, 10240usize, 4096usize, 9216usize, 4096usize);
        let chunk_m = 512;
        let shared_m = 1024;
        let pool = compute_surface_pool_sizes_from_dims(
            h,
            gdn_in_out,
            gdn_inner,
            attn_qkv_out,
            attn_hq,
            true,
            true,
            true,
            true,
            true,
            chunk_m,
            shared_m,
        );
        // Distinct pool surfaces sized to the max of each role, 16 KiB aligned.
        assert_eq!(pool.mixer_in_bytes, surface_alloc_bytes(4096, chunk_m));
        assert_eq!(pool.mixer_out_bytes, surface_alloc_bytes(10240, chunk_m));
        assert_eq!(pool.shared_in_bytes, surface_alloc_bytes(2048, shared_m));
        assert_eq!(pool.shared_out_bytes, surface_alloc_bytes(2048, shared_m));
        // Total pool is 4 + 10 + 4 + 4 = 22 MiB across all 40 layers.
        assert_eq!(pool.total_bytes(), 22 << 20);

        // Every GDN and Attn projection fits as a prefix slice of (mixer_in, mixer_out).
        for (in_c, out_c) in
            [(h, gdn_in_out), (gdn_inner, h), (h, attn_qkv_out), (attn_hq, h)]
        {
            assert!(pool.mixer_in_bytes >= surface_alloc_bytes(in_c, chunk_m));
            assert!(pool.mixer_out_bytes >= surface_alloc_bytes(out_c, chunk_m));
        }
        assert!(pool.shared_in_bytes >= surface_alloc_bytes(h, shared_m));
        assert!(pool.shared_out_bytes >= surface_alloc_bytes(h, shared_m));

        // Disabling mixer or shared zeros only that pool pair.
        let shared_only = compute_surface_pool_sizes_from_dims(
            h,
            gdn_in_out,
            gdn_inner,
            attn_qkv_out,
            attn_hq,
            true,
            true,
            false,
            true,
            true,
            chunk_m,
            shared_m,
        );
        assert_eq!(shared_only.mixer_bytes(), 0);
        assert_eq!(shared_only.shared_bytes(), 8 << 20);

        // Attention-only layer subset sizes mixer_out to attn_qkv_out (9 MiB), not gdn_in_out.
        let attn_only = compute_surface_pool_sizes_from_dims(
            h,
            gdn_in_out,
            gdn_inner,
            attn_qkv_out,
            attn_hq,
            false,
            true,
            true,
            false,
            true,
            chunk_m,
            shared_m,
        );
        assert_eq!(attn_only.mixer_in_bytes, surface_alloc_bytes(attn_hq, chunk_m));
        assert_eq!(
            attn_only.mixer_out_bytes,
            surface_alloc_bytes(attn_qkv_out, chunk_m)
        );
        assert_eq!(attn_only.shared_bytes(), 0);

        // Empty layer order allocates no surfaces.
        let empty = compute_surface_pool_sizes_from_dims(
            h,
            gdn_in_out,
            gdn_inner,
            attn_qkv_out,
            attn_hq,
            false,
            false,
            true,
            true,
            false,
            chunk_m,
            shared_m,
        );
        assert_eq!(empty.total_bytes(), 0);
    }

    #[test]
    fn lazy_shared_pool_does_not_starve_layer0_mixer_under_tight_budget() {
        let (h, fs, gdn_in_out, gdn_inner, attn_qkv_out, attn_hq) =
            (2048usize, 512usize, 10240usize, 4096usize, 9216usize, 4096usize);
        let (chunk_m, shared_m) = (512usize, 1024usize);
        let pool = compute_surface_pool_sizes_from_dims(
            h,
            gdn_in_out,
            gdn_inner,
            attn_qkv_out,
            attn_hq,
            true,
            true,
            true,
            true,
            true,
            chunk_m,
            shared_m,
        );
        let mixer_pool =
            LazySharedPool::new(true, pool.mixer_in_bytes, pool.mixer_out_bytes);
        let shared_pool =
            LazySharedPool::new(true, pool.shared_in_bytes, pool.shared_out_bytes);
        assert_eq!(mixer_pool.pending_bytes(), 14 << 20);
        assert_eq!(shared_pool.pending_bytes(), 8 << 20);
        assert!(!mixer_pool.is_ready());
        assert!(!shared_pool.is_ready());

        let mixer_first_peak = estimate_linear_resident_bytes_for(
            AneQuant::Int8,
            h,
            gdn_in_out,
            chunk_m,
            true,
            false,
        );
        let shared_first_peak = estimate_gated_ffn_resident_bytes_for(
            AneQuant::Int8,
            h,
            fs,
            shared_m,
            true,
            false,
        );
        let first_peak = first_projection_peak_bytes(
            true,
            true,
            mixer_first_peak,
            shared_first_peak,
            mixer_pool.pending_bytes(),
            shared_pool.pending_bytes(),
        );
        // Tight cap that fits mixer_pool + layer-0 mixer_in peak, but NOT an
        // eagerly allocated shared_pool on top.
        let tight_cap = mixer_first_peak + mixer_pool.pending_bytes();
        assert!(first_peak <= tight_cap);
        assert!(
            tight_cap
                < mixer_first_peak
                    + mixer_pool.pending_bytes()
                    + shared_pool.pending_bytes()
        );

        // When mixer is disabled, first projection peak accounts for shared_pool only.
        let shared_only_peak = first_projection_peak_bytes(
            false,
            true,
            mixer_first_peak,
            shared_first_peak,
            mixer_pool.pending_bytes(),
            shared_pool.pending_bytes(),
        );
        assert_eq!(shared_only_peak, shared_first_peak + shared_pool.pending_bytes());
    }
}
