//! ANE-accelerated dense attention prefill projections for Inkling 2 Mini
//! (`inkling2`) on non-matrix-unit Apple Silicon GPUs (M3/M4 H15/H16, or H17
//! where requested).
//!
//! Inkling 2 Mini is a looped transformer (24 physical layers visited 48 times
//! per forward pass). Compiling and keeping only the 24 physical layers' dense
//! attention projections on ANE amortizes program memory and load time 2x
//! across all 48 visits:
//!
//! 1. **Q + output gate (`q_gate`)**: fused `[wq; attn_gate]` (`6144 x 2304`,
//!    reading `inp_q` uniformly across all 48 visits), running on ANE while
//!    Borealis executes `wk`, `wv`, `attn_rel`, `attn_sink_proj`, and global
//!    dynamic conv projections (`~2520 x 2304`) concurrently via zero-copy
//!    `dma-buf` + `SYNC_FD` fences (~71% ANE / 29% GPU overlap).
//! 2. **Attention output (`wo`)**: `2304 x 3072`, split 75% ANE / 25% GPU by
//!    rows (`wo_chunk_m = 768`, so 1024 rows -> 768 ANE + 256 GPU in a single
//!    ANE launch, and 512 rows -> 384 ANE + 128 GPU), with the GPU tail slice
//!    running concurrently inside `while_ane_runs`.

use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use rayon::prelude::*;

use super::config::Config;
use super::model::LayerW;
use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
use crate::ane_ffn::{
    AneLinear, AneQuant, DEFAULT_MIN_ROWS, PendingRing, SEM_RING_SLOTS,
    compile_weights_with_bias, estimate_linear_resident_bytes_with_snapshot,
    h16_load_transient_hwx_bytes, parse_prefill_env_with_default,
    resolve_prefill_config_with_default,
};
use crate::ane_hwx::AneTarget;
use crate::kernels::glm53::QWeight;
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Default ANE spatial width for `q_gate` when surface headroom is >= 600 MiB
/// (`1024` matches `PREFILL_ROWS_MU` so 1K-4K prefills execute each layer's
/// `q_gate` in a single ANE launch overlapping GPU `wk`/`wv`/`rel`/`sinks`).
pub const INKLING2_ANE_DEFAULT_CHUNK_M: usize = 1024;

/// Default ANE spatial width for `wo` (`768` yields an exact 75% ANE / 25% GPU
/// row split on 1024-row chunks (`768 + 256`) in a single ANE launch while
/// saving 25% of `wo` surface memory vs `1024`).
pub const INKLING2_ANE_DEFAULT_WO_CHUNK_M: usize = 768;

/// Compact spatial widths used when `--memory-limit-gb` leaves less than 2 GiB
/// of total ANE resident headroom (halves surface footprint from ~585 MiB to
/// ~292 MiB so more physical layers fit within the total RAM cap).
const INKLING2_ANE_COMPACT_CHUNK_M: usize = 512;
const INKLING2_ANE_COMPACT_WO_CHUNK_M: usize = 384;
const INKLING2_ANE_WIDE_RESIDENT_THRESHOLD: u64 = 2048 << 20;

/// Physical layers compiled in parallel per batch.
const COMPILE_BATCH_LAYERS: usize = 4;

fn parse_bool_env(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn dequant_qweight_f32(w: &QWeight) -> Result<Vec<f32>> {
    let raw_bytes = w.rows.checked_mul(w.row_bytes).ok_or_else(|| {
        anyhow!("weight byte size overflow ({} x {})", w.rows, w.row_bytes)
    })?;
    let all = w.t.contents();
    ensure!(
        all.len() >= raw_bytes,
        "weight buffer too small: {} < {raw_bytes}",
        all.len()
    );
    let mut out = vec![0.0f32; w.rows * w.cols];
    crate::gguf::dequantize(w.ty, &all[..raw_bytes], &mut out)?;
    Ok(out)
}

struct RawLayerWeights {
    ip: usize,
    q_gate: Option<(Vec<f32>, usize)>,
    wo: Option<(Vec<f32>, usize)>,
}

struct CompiledLayerHwx {
    ip: usize,
    q_gate: Option<(Vec<u8>, usize, usize)>,
    wo: Option<(Vec<u8>, usize, usize)>,
}

struct Inkling2AneLayer {
    q_gate: Option<AneLinear>,
    wo: Option<AneLinear>,
}

/// Per-physical-layer ANE programs for Inkling 2 Mini prefill.
pub struct Inkling2AnePrefill {
    pub chunk_m: usize,
    pub wo_chunk_m: usize,
    pub min_rows: usize,
    pub quant: AneQuant,
    pub dmabuf_sync: bool,
    pub surface_bytes: u64,
    pub non_vulkan_bytes: u64,
    pub total_resident_bytes: u64,
    layers: Vec<Option<RefCell<Inkling2AneLayer>>>,
}

impl Inkling2AnePrefill {
    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub fn non_vulkan_resident_bytes(&self) -> usize {
        self.non_vulkan_bytes as usize
    }

    /// Probes `/dev/accel` + Borealis external-interop capabilities and
    /// compiles/loads Inkling 2 Mini's 24 physical layers' dense attention
    /// projections onto ANE. Honors `LILY_ANE_PREFILL` (`0`/`off`, `int8`,
    /// `int4`, `fp16`, `all`, etc.), `LILY_ANE_PREFILL_MIXER`,
    /// `LILY_ANE_PREFILL_M`, `LILY_ANE_PREFILL_MIN_ROWS`,
    /// `LILY_ANE_PREFILL_LAYERS`, and `LILY_ANE_NO_DMABUF`.
    ///
    /// When `max_ane_bytes` is `Some(cap)`, caps total physical ANE resident
    /// memory (both Vulkan-imported `dma-buf` surfaces and non-Vulkan kernel
    /// HWX/snapshot allocations) to `cap` so memory-limited machines stay
    /// inside `--memory-limit-gb`.
    pub(super) fn maybe_load(
        ctx: &MetalContext,
        cfg: &Config,
        model_layers: &[LayerW],
        max_ane_bytes: Option<u64>,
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

        let devs = match probe_devices() {
            Ok(d) => d,
            Err(e) => {
                if env_prefill.is_some() {
                    eprintln!(
                        "inkling2 ane: probing /dev/accel failed ({e:#}); staying on GPU"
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
                    "inkling2 ane: no healthy ABI v3 H16/H17 ANE node found; staying on GPU"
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
        let Some(prefill_cfg) = resolve_prefill_config_with_default(
            env_prefill.as_deref(),
            env_mixer.as_deref(),
            auto_supported,
            AneQuant::Int8,
        ) else {
            return Ok(None);
        };
        if !prefill_cfg.enable_mixer {
            return Ok(None);
        }
        let quant = prefill_cfg.quant;

        let n_phys = cfg.n_phys.min(model_layers.len());
        let explicit_layers = std::env::var("LILY_ANE_PREFILL_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let max_layers = explicit_layers.unwrap_or(n_phys).min(n_phys);
        let max_ane_bytes =
            if explicit_layers.is_some() { None } else { max_ane_bytes };

        let explicit_chunk_m = std::env::var("LILY_ANE_PREFILL_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0);
        let wide_surfaces = dmabuf_sync
            && max_ane_bytes
                .is_none_or(|cap| cap >= INKLING2_ANE_WIDE_RESIDENT_THRESHOLD);
        let chunk_m = explicit_chunk_m.unwrap_or(if wide_surfaces {
            INKLING2_ANE_DEFAULT_CHUNK_M
        } else {
            INKLING2_ANE_COMPACT_CHUNK_M
        });
        let wo_chunk_m = if explicit_chunk_m.is_some() || !dmabuf_sync {
            chunk_m
        } else if wide_surfaces {
            INKLING2_ANE_DEFAULT_WO_CHUNK_M
        } else {
            INKLING2_ANE_COMPACT_WO_CHUNK_M
        };
        let min_rows = std::env::var("LILY_ANE_PREFILL_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MIN_ROWS);

        let t0 = Instant::now();
        let chip = dev.chip_family;
        let dev_path: &Path = &dev.path;
        let h = cfg.hidden;

        let mut layers: Vec<Option<RefCell<Inkling2AneLayer>>> =
            (0..n_phys).map(|_| None).collect();
        let mut total_surface_bytes = 0u64;
        let mut total_non_vulkan_bytes = 0u64;
        let mut total_resident_bytes = 0u64;
        let mut total_hwx_bytes = 0u64;
        let mut loaded_layers = 0usize;
        let mut loaded_projs = 0usize;
        let mut stopped = false;

        // Under a memory cap, compile one physical layer at a time so peak
        // transient f32 dequant + HWX compiler buffers stay ~85 MiB instead of
        // ~400-600 MiB on 16 GB devices.
        let batch_layers = if max_ane_bytes.is_some() { 1 } else { COMPILE_BATCH_LAYERS };

        let retain_snapshot = !dev.drops_h16_replay_snapshot();
        let est_proj_bytes = |in_c: usize, out_c: usize, cm: usize| -> u64 {
            estimate_linear_resident_bytes_with_snapshot(
                quant,
                in_c,
                out_c,
                cm,
                retain_snapshot,
            )
        };
        let est_proj_peak = |in_c: usize, out_c: usize, cm: usize| -> u64 {
            estimate_linear_resident_bytes_with_snapshot(quant, in_c, out_c, cm, true)
        };

        for batch_start in (0..max_layers).step_by(batch_layers) {
            if stopped {
                break;
            }
            let first_qw = cfg.n_head[batch_start] * cfg.head_dim;
            let first_peak = est_proj_peak(h, 2 * first_qw, chunk_m);
            if let Some(cap) = max_ane_bytes
                && total_resident_bytes.saturating_add(first_peak) > cap
            {
                if total_resident_bytes > 0 {
                    eprintln!(
                        "inkling2 ane: reached total ANE budget ({:.0} MiB) before physical layer {batch_start}; remaining layers stay on GPU",
                        cap as f64 / (1u64 << 20) as f64
                    );
                }
                break;
            }

            let mut batch_end = batch_start;
            let mut planned_bytes = total_resident_bytes;
            while batch_end < max_layers && batch_end - batch_start < batch_layers {
                let qw = cfg.n_head[batch_end] * cfg.head_dim;
                let qg_peak = est_proj_peak(h, 2 * qw, chunk_m);
                if let Some(cap) = max_ane_bytes
                    && planned_bytes.saturating_add(qg_peak) > cap
                {
                    break;
                }
                let qg_est = est_proj_bytes(h, 2 * qw, chunk_m);
                let wo_est = est_proj_bytes(qw, h, wo_chunk_m);
                planned_bytes =
                    planned_bytes.saturating_add(qg_est).saturating_add(wo_est);
                batch_end += 1;
            }
            if batch_end == batch_start {
                break;
            }

            let raw_batch: Vec<RawLayerWeights> = (batch_start..batch_end)
                .map(|ip| {
                    let lw = &model_layers[ip];
                    let q_w = lw.wq.rows;
                    let q_gate = if lw.wq.cols == h
                        && lw.attn_gate.cols == h
                        && lw.attn_gate.rows == q_w
                    {
                        match (
                            dequant_qweight_f32(&lw.wq),
                            dequant_qweight_f32(&lw.attn_gate),
                        ) {
                            (Ok(wq), Ok(wg)) => {
                                let mut w_qg = Vec::with_capacity(wq.len() + wg.len());
                                w_qg.extend_from_slice(&wq);
                                w_qg.extend_from_slice(&wg);
                                Some((w_qg, 2 * q_w))
                            }
                            (Err(e), _) | (_, Err(e)) => {
                                eprintln!(
                                    "inkling2 ane: layer {ip} q_gate dequant skipped: {e:#}"
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };
                    let wo = if lw.wo.cols == q_w && lw.wo.rows == h {
                        match dequant_qweight_f32(&lw.wo) {
                            Ok(w_wo) => Some((w_wo, q_w)),
                            Err(e) => {
                                eprintln!(
                                    "inkling2 ane: layer {ip} wo dequant skipped: {e:#}"
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };
                    RawLayerWeights { ip, q_gate, wo }
                })
                .collect();

            let compiled: Vec<CompiledLayerHwx> = raw_batch
                .into_par_iter()
                .map(|raw| {
                    let q_gate = raw.q_gate.and_then(|(w_qg, out_c)| {
                        compile_weights_with_bias(
                            chip, quant, chunk_m, h, out_c, &w_qg, None,
                        )
                        .ok()
                        .map(|hwx| (hwx, h, out_c))
                    });
                    let wo = raw.wo.and_then(|(w_wo, in_c)| {
                        compile_weights_with_bias(
                            chip, quant, wo_chunk_m, in_c, h, &w_wo, None,
                        )
                        .ok()
                        .map(|hwx| (hwx, in_c, h))
                    });
                    CompiledLayerHwx { ip: raw.ip, q_gate, wo }
                })
                .collect();

            for item in compiled {
                if stopped {
                    break;
                }
                let mut l = Inkling2AneLayer { q_gate: None, wo: None };
                if let Some((hwx, in_c, out_c)) = item.q_gate {
                    let est = est_proj_bytes(in_c, out_c, chunk_m);
                    let transient =
                        h16_load_transient_hwx_bytes(hwx.len(), retain_snapshot);
                    if let Some(cap) = max_ane_bytes
                        && total_resident_bytes
                            .saturating_add(est)
                            .saturating_add(transient)
                            > cap
                    {
                        stopped = true;
                        eprintln!(
                            "inkling2 ane: reached total ANE budget ({:.0} MiB) at physical layer {} (q_gate); remaining layers stay on GPU",
                            cap as f64 / (1u64 << 20) as f64,
                            item.ip
                        );
                    } else {
                        let hwx_len = hwx.len() as u64;
                        match AneLinear::load_hwx(
                            ctx,
                            dev_path,
                            &hwx,
                            chunk_m,
                            in_c,
                            out_c,
                            dmabuf_sync,
                        ) {
                            Ok(lin) => {
                                let actual = lin.total_resident_bytes() as u64;
                                if let Some(cap) = max_ane_bytes
                                    && total_resident_bytes.saturating_add(actual) > cap
                                {
                                    eprintln!(
                                        "inkling2 ane: reached total ANE budget ({:.0} MiB) at physical layer {} (q_gate); remaining layers stay on GPU",
                                        cap as f64 / (1u64 << 20) as f64,
                                        item.ip
                                    );
                                    drop(lin);
                                    stopped = true;
                                } else {
                                    total_hwx_bytes += hwx_len;
                                    total_surface_bytes += lin.surface_bytes() as u64;
                                    total_non_vulkan_bytes +=
                                        lin.non_vulkan_resident_bytes() as u64;
                                    total_resident_bytes += actual;
                                    loaded_projs += 1;
                                    l.q_gate = Some(lin);
                                }
                            }
                            Err(e) => {
                                stopped = true;
                                eprintln!(
                                    "inkling2 ane: stopped loading at physical layer {} (q_gate): {e:#}",
                                    item.ip
                                );
                            }
                        }
                    }
                }
                if !stopped
                    && let Some((hwx, in_c, out_c)) = item.wo
                {
                    let est = est_proj_bytes(in_c, out_c, wo_chunk_m);
                    let transient =
                        h16_load_transient_hwx_bytes(hwx.len(), retain_snapshot);
                    if let Some(cap) = max_ane_bytes
                        && total_resident_bytes
                            .saturating_add(est)
                            .saturating_add(transient)
                            > cap
                    {
                        stopped = true;
                        eprintln!(
                            "inkling2 ane: reached total ANE budget ({:.0} MiB) at physical layer {} (wo); remaining layers stay on GPU",
                            cap as f64 / (1u64 << 20) as f64,
                            item.ip
                        );
                    } else {
                        let hwx_len = hwx.len() as u64;
                        match AneLinear::load_hwx(
                            ctx,
                            dev_path,
                            &hwx,
                            wo_chunk_m,
                            in_c,
                            out_c,
                            dmabuf_sync,
                        ) {
                            Ok(lin) => {
                                let actual = lin.total_resident_bytes() as u64;
                                if let Some(cap) = max_ane_bytes
                                    && total_resident_bytes.saturating_add(actual) > cap
                                {
                                    eprintln!(
                                        "inkling2 ane: reached total ANE budget ({:.0} MiB) at physical layer {} (wo); remaining layers stay on GPU",
                                        cap as f64 / (1u64 << 20) as f64,
                                        item.ip
                                    );
                                    drop(lin);
                                    stopped = true;
                                } else {
                                    total_hwx_bytes += hwx_len;
                                    total_surface_bytes += lin.surface_bytes() as u64;
                                    total_non_vulkan_bytes +=
                                        lin.non_vulkan_resident_bytes() as u64;
                                    total_resident_bytes += actual;
                                    loaded_projs += 1;
                                    l.wo = Some(lin);
                                }
                            }
                            Err(e) => {
                                stopped = true;
                                eprintln!(
                                    "inkling2 ane: stopped loading at physical layer {} (wo): {e:#}",
                                    item.ip
                                );
                            }
                        }
                    }
                }
                if l.q_gate.is_some() || l.wo.is_some() {
                    loaded_layers += 1;
                    layers[item.ip] = Some(RefCell::new(l));
                }
            }
        }

        if loaded_projs == 0 {
            return Ok(None);
        }
        let mode = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "inkling2 ane: loaded {loaded_layers}/{n_phys} physical layers ({loaded_projs} projs, reused across {} visits) on {} ({}, {}, {mode}, chunk_m={chunk_m}/{wo_chunk_m}, min_rows={min_rows}, hwx={:.0} MiB, surfaces={:.0} MiB, non_vk={:.0} MiB) in {:.2}s",
            cfg.n_visits,
            dev_path.display(),
            dev.chip_name(),
            quant.name(),
            total_hwx_bytes as f64 / (1u64 << 20) as f64,
            total_surface_bytes as f64 / (1u64 << 20) as f64,
            total_non_vulkan_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );
        Ok(Some(Self {
            chunk_m,
            wo_chunk_m,
            min_rows,
            quant,
            dmabuf_sync,
            surface_bytes: total_surface_bytes,
            non_vulkan_bytes: total_non_vulkan_bytes,
            total_resident_bytes,
            layers,
        }))
    }

    pub fn has_q_gate(&self, ip: usize) -> bool {
        self.layers.get(ip).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().q_gate.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_wo(&self, ip: usize) -> bool {
        self.layers.get(ip).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().wo.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    /// Runs fused `[wq; attn_gate]` on ANE for all `m` rows (in sub-chunks of
    /// `chunk_m`), calling `while_ane_runs(pass, sub_idx, n_subs)` concurrently
    /// on Borealis during each sub-chunk so `wk`, `wv`, `attn_rel`,
    /// `attn_sink_proj`, and dynamic conv projections execute in parallel with
    /// ANE.
    #[allow(clippy::too_many_arguments)]
    pub fn run_q_gate<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        ip: usize,
        inp_q: &Tensor,
        q_out: &Tensor,
        gate_out: &Tensor,
        m: usize,
        mut while_ane_runs: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Inkling2 ANE q_gate called with m == 0");
        let cell = self
            .layers
            .get(ip)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("physical layer {ip} has no Inkling2 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .q_gate
            .as_mut()
            .ok_or_else(|| anyhow!("physical layer {ip} has no ANE q_gate"))?;
        let in_c = proj.in_channels();
        let q_w = proj.out_channels() / 2;
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let n_subs = m.div_ceil(self.chunk_m);
        let mut row_off = 0usize;
        let mut sub_idx = 0usize;
        while row_off < m {
            let cm = (m - row_off).min(self.chunk_m);
            let in_view = inp_q.view(row_off * in_c, &[cm, in_c])?;
            let q_view = q_out.view(row_off * q_w, &[cm, q_w])?;
            let g_view = gate_out.view(row_off * q_w, &[cm, q_w])?;
            let cur_sub = sub_idx;
            pass = proj.run(
                ctx,
                pass,
                ring,
                &begin_pass,
                &in_view,
                cm,
                &[(&q_view, 0, q_w), (&g_view, q_w, q_w)],
                |p| while_ane_runs(p, cur_sub, n_subs),
            )?;
            row_off += cm;
            sub_idx += 1;
            if row_off < m && need_retire {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
        }
        Ok(pass)
    }

    /// Runs `wo` (`[m, q_w] -> [m, H]`) split ~75% ANE / ~25% GPU by rows when
    /// `dmabuf_sync` is active and `m >= 128`, running the GPU tail slice
    /// concurrently inside `while_ane_runs`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wo<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        ip: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
        mut gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Inkling2 ANE wo called with m == 0");
        let cell = self
            .layers
            .get(ip)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("physical layer {ip} has no Inkling2 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .wo
            .as_mut()
            .ok_or_else(|| anyhow!("physical layer {ip} has no ANE wo"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let m_ane = wo_ane_rows_for(self.dmabuf_sync, self.wo_chunk_m, m);
        let n_ane = m_ane.div_ceil(self.wo_chunk_m);
        let m_gpu = m - m_ane;
        let mut gpu_done = 0usize;
        let mut row_off = 0usize;
        let mut sub_idx = 0usize;
        while row_off < m_ane {
            let cm = (m_ane - row_off).min(self.wo_chunk_m);
            let in_view = input.view(row_off * in_c, &[cm, in_c])?;
            let out_view = output.view(row_off * out_c, &[cm, out_c])?;
            let left_subs = n_ane - sub_idx;
            let gpu_rem = m_gpu - gpu_done;
            let slice_rows = if gpu_rem == 0 {
                0
            } else if left_subs == 1 {
                gpu_rem
            } else {
                let raw = gpu_rem.div_ceil(left_subs);
                raw.div_ceil(32).saturating_mul(32).min(gpu_rem)
            };
            let slice_start = m_ane + gpu_done;
            gpu_done += slice_rows;
            pass = proj.run(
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
}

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

/// Computes how many rows of an `m`-row `wo` projection execute on ANE when
/// `dmabuf_sync` is active, targeting a 75% ANE / 25% GPU split aligned to 64
/// rows (or whole `wo_chunk_m` sub-chunks for multi-subchunk chunks).
///
/// With `wo_chunk_m = 768`:
/// - `m = 256` -> `192` ANE + `64` GPU (75/25, 1 ANE launch)
/// - `m = 512` -> `384` ANE + `128` GPU (75/25, 1 ANE launch)
/// - `m = 1024` -> `768` ANE + `256` GPU (75/25, 1 ANE launch)
fn wo_ane_rows_for(dmabuf_sync: bool, wo_chunk_m: usize, m: usize) -> usize {
    if !dmabuf_sync || wo_chunk_m == 0 || m < 128 {
        return m;
    }
    let target = (m * 3) / 4;
    if m >= 2 * wo_chunk_m {
        let n_ane = (target / wo_chunk_m).max(1);
        (n_ane * wo_chunk_m).min(m)
    } else {
        let aligned = (target / 64) * 64;
        aligned.clamp(64, wo_chunk_m).min(m)
    }
}

#[cfg(test)]
mod tests {
    use super::wo_ane_rows_for;

    #[test]
    fn wo_ane_rows_splits_75_25_for_dmabuf_chunks() {
        assert_eq!(wo_ane_rows_for(false, 384, 512), 512);
        assert_eq!(wo_ane_rows_for(false, 384, 1024), 1024);

        // Below 128 rows stays 100% on ANE (no split overhead).
        assert_eq!(wo_ane_rows_for(true, 384, 32), 32);
        assert_eq!(wo_ane_rows_for(true, 384, 64), 64);
        assert_eq!(wo_ane_rows_for(true, 384, 127), 127);

        // Exact 75/25 splits with wo_chunk_m = 768 (default) and 384.
        assert_eq!(wo_ane_rows_for(true, 768, 256), 192);
        assert_eq!(wo_ane_rows_for(true, 768, 512), 384);
        assert_eq!(wo_ane_rows_for(true, 768, 1024), 768);
        assert_eq!(wo_ane_rows_for(true, 768, 2048), 1536);

        assert_eq!(wo_ane_rows_for(true, 384, 256), 192);
        assert_eq!(wo_ane_rows_for(true, 384, 512), 384);
        assert_eq!(wo_ane_rows_for(true, 384, 1024), 768);
        assert_eq!(wo_ane_rows_for(true, 384, 2048), 1536);

        // Explicit chunk_m = 512 override.
        assert_eq!(wo_ane_rows_for(true, 512, 512), 384);
        assert_eq!(wo_ane_rows_for(true, 512, 1024), 512);
        assert_eq!(wo_ane_rows_for(true, 512, 2048), 1536);
    }
}
