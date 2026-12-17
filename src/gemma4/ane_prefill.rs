//! ANE-accelerated dense prefill projections for Gemma 4 (`gemma4`) on
//! non-matrix-unit Apple Silicon GPUs (M3/M4 H15/H16, or H17 where requested).
//!
//! Gemma 4 26B-A4B spends ~53.5% of its per-layer GEMM FLOPs on dense
//! projections (attention Q/K/V/O plus a dense shared GeGLU MLP that runs in
//! parallel with the 128-expert routed MoE). Offloading them to Linux
//! `accel/ane` via zero-copy `dma-buf` + `SYNC_FD` fences gives three-way
//! overlap across ANE, Borealis GPU, and SSD expert streaming:
//!
//! 1. **Dense Shared GeGLU MLP (`dense_ffn`)**: fused `gate -> GELU_tanh ->
//!    up -> mul -> down` (`.hwx` subgraph), kicked right after `post_attn_q8x`
//!    via [`AneLinear::kick_f32`] so ANE computes the entire dense FFN
//!    concurrently while Borealis executes the router, streams any missed
//!    experts from SSD, and runs `moe_grouped`, then joined via
//!    [`AneLinear::finish_f32`] right before `ffn_out_q8x`.
//! 2. **Attention Q/K (`attn_qk`)**:
//!    - Sliding-window layers (`v.is_some()`): fused `[q; k]` (`6144 x 2816`
//!      on 26B-A4B, 75% of QKV FLOPs) on ANE while Borealis computes `v`
//!      (`2048 x 2816`, 25%) concurrently.
//!    - Global layers (`k == v`, `v.is_none()`): `q` (`8192 x 2816`, 89%) on
//!      ANE while Borealis computes `k` (`1024 x 2816`, 11%) concurrently.
//!    - Shared-KV layers: `q` runs on ANE.
//! 3. **Attention Output (`attn_o`)**: split ~75% ANE / ~25% GPU by rows
//!    (`o_chunk_m = 384`, so 512 rows -> 384 ANE + 128 GPU in a single ANE
//!    launch), with the GPU tail slice running concurrently inside
//!    `while_ane_runs`.
//!
//! Under `--memory-limit-gb`, total physical ANE resident memory (both
//! Vulkan-imported `dma-buf` surfaces and non-Vulkan kernel HWX/snapshot
//! allocations) is capped to `max_ane_bytes`. Dense shared GeGLU FFNs load in
//! pass 1 (highest overlap win per byte of RAM), followed by attention `qk`/`o`
//! in pass 2 while budget remains.

use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};

use super::config::Config;
use super::model::LayerW;
use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
use crate::ane_ffn::{
    AneKickHandle, AneLinear, AneQuant, DEFAULT_MIN_ROWS, PendingRing, SEM_RING_SLOTS,
    compile_geglu_ffn_weights, compile_weights_with_bias,
    estimate_gated_ffn_resident_bytes_with_snapshot,
    estimate_linear_resident_bytes_with_snapshot, h16_load_transient_hwx_bytes,
    parse_prefill_env_with_default, resolve_prefill_config_with_default,
};
use crate::ane_hwx::AneTarget;
use crate::kernels::glm53::QWeight;
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Default ANE spatial width for Gemma 4 `dense_ffn` and `attn_qk` (`512`
/// matches the compact prefill chunk on 16 GB devices in a single ANE launch
/// and keeps surface memory bounded).
pub const GEMMA4_ANE_DEFAULT_CHUNK_M: usize = 512;

/// Default ANE spatial width for `attn_o` (`384` yields an exact 75% ANE / 25%
/// GPU row split on 512-row chunks (`384 + 128`) in a single ANE launch and
/// `768 + 256` on 1024-row chunks).
pub const GEMMA4_ANE_DEFAULT_O_CHUNK_M: usize = 384;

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

struct Gemma4AneLayer {
    /// Fused `[q; k]` for SWA (`v.is_some()`), or `q` alone for global/shared-KV.
    attn_qk: Option<AneLinear>,
    /// Whether `attn_qk` packs `[q; k]` (true) or `q` alone (false).
    qk_fused_k: bool,
    attn_o: Option<AneLinear>,
    dense_ffn: Option<AneLinear>,
}

/// In-flight state of an overlapped ANE dense GeGLU MLP across GPU MoE.
#[derive(Debug)]
pub struct DenseFfnState {
    total_m: usize,
    first_cm: usize,
    handle: AneKickHandle,
}

/// Per-layer ANE programs for Gemma 4 prefill.
pub struct Gemma4AnePrefill {
    pub chunk_m: usize,
    pub o_chunk_m: usize,
    pub min_rows: usize,
    pub quant: AneQuant,
    pub dmabuf_sync: bool,
    pub surface_bytes: u64,
    pub non_vulkan_bytes: u64,
    pub total_resident_bytes: u64,
    layers: Vec<Option<RefCell<Gemma4AneLayer>>>,
}

impl Gemma4AnePrefill {
    /// Kernel-side ANE memory held outside Vulkan's `current_allocated()`.
    pub fn non_vulkan_resident_bytes(&self) -> usize {
        self.non_vulkan_bytes as usize
    }

    /// Probes `/dev/accel` + Borealis capabilities and compiles/loads Gemma 4's
    /// dense prefill projections onto ANE. Honors `LILY_ANE_PREFILL`
    /// (`0`/`off`, `int8`, `int4`, `fp16`, `all`, etc.),
    /// `LILY_ANE_PREFILL_MIXER`, `LILY_ANE_PREFILL_SHARED`,
    /// `LILY_ANE_PREFILL_M`, `LILY_ANE_PREFILL_MIN_ROWS`,
    /// `LILY_ANE_PREFILL_LAYERS`, `LILY_ANE_NO_DMABUF`, and
    /// `LILY_ANE_NO_SUBGRAPH`.
    ///
    /// When `max_ane_bytes` is `Some(cap)`, caps total physical ANE resident
    /// memory (Vulkan-imported `dma-buf` surfaces plus non-Vulkan kernel
    /// HWX/snapshot allocations) to `cap`.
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
                        "gemma4 ane: probing /dev/accel failed ({e:#}); staying on GPU"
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
                    "gemma4 ane: no healthy ABI v3 H16/H17 ANE node found; staying on GPU"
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
        let quant = prefill_cfg.quant;
        let enable_mixer = prefill_cfg.enable_mixer;
        let enable_dense = enable_shared && !no_subgraph;
        if !enable_mixer && !enable_dense {
            return Ok(None);
        }

        let n_layer = cfg.n_layer.min(model_layers.len());
        let explicit_layers = std::env::var("LILY_ANE_PREFILL_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let max_layers = explicit_layers.unwrap_or(n_layer).min(n_layer);
        let max_ane_bytes =
            if explicit_layers.is_some() { None } else { max_ane_bytes };

        let explicit_chunk_m = std::env::var("LILY_ANE_PREFILL_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0);
        let chunk_m = explicit_chunk_m.unwrap_or(GEMMA4_ANE_DEFAULT_CHUNK_M);
        let o_chunk_m = if explicit_chunk_m.is_some() || !dmabuf_sync {
            chunk_m
        } else {
            GEMMA4_ANE_DEFAULT_O_CHUNK_M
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

        struct LoadBudget {
            max_ane_bytes: Option<u64>,
            dmabuf_sync: bool,
            retain_snapshot: bool,
            hwx_bytes: u64,
            surface_bytes: u64,
            non_vulkan_bytes: u64,
            resident_bytes: u64,
            hit: bool,
        }
        impl LoadBudget {
            fn fits_est(&self, peak_est: u64) -> bool {
                self.max_ane_bytes.is_none_or(|cap| {
                    self.resident_bytes.saturating_add(peak_est) <= cap
                })
            }

            #[allow(clippy::too_many_arguments)]
            fn try_load(
                &mut self,
                ctx: &MetalContext,
                dev_path: &Path,
                hwx: Vec<u8>,
                cm: usize,
                in_c: usize,
                out_c: usize,
                est: u64,
                il: usize,
                label: &str,
            ) -> Option<AneLinear> {
                let hwx_len = hwx.len() as u64;
                let transient =
                    h16_load_transient_hwx_bytes(hwx.len(), self.retain_snapshot);
                if let Some(cap) = self.max_ane_bytes
                    && self.resident_bytes.saturating_add(est).saturating_add(transient)
                        > cap
                {
                    eprintln!(
                        "gemma4 ane: reached total ANE budget ({:.0} MiB) at layer {il} ({label}); remaining stay on GPU",
                        cap as f64 / (1u64 << 20) as f64,
                    );
                    self.hit = true;
                    return None;
                }
                match AneLinear::load_hwx(
                    ctx,
                    dev_path,
                    &hwx,
                    cm,
                    in_c,
                    out_c,
                    self.dmabuf_sync,
                ) {
                    Ok(lin) => {
                        let actual = lin.total_resident_bytes() as u64;
                        if let Some(cap) = self.max_ane_bytes
                            && self.resident_bytes.saturating_add(actual) > cap
                        {
                            eprintln!(
                                "gemma4 ane: reached total ANE budget ({:.0} MiB) at layer {il} ({label}); remaining stay on GPU",
                                cap as f64 / (1u64 << 20) as f64,
                            );
                            drop(lin);
                            self.hit = true;
                            return None;
                        }
                        self.hwx_bytes = self.hwx_bytes.saturating_add(hwx_len);
                        self.surface_bytes = self
                            .surface_bytes
                            .saturating_add(lin.surface_bytes() as u64);
                        self.non_vulkan_bytes = self
                            .non_vulkan_bytes
                            .saturating_add(lin.non_vulkan_resident_bytes() as u64);
                        self.resident_bytes = self.resident_bytes.saturating_add(actual);
                        Some(lin)
                    }
                    Err(e) => {
                        eprintln!(
                            "gemma4 ane: stopped loading at layer {il} ({label}): {e:#}"
                        );
                        self.hit = true;
                        None
                    }
                }
            }
        }

        let retain_snapshot = !dev.drops_h16_replay_snapshot();
        let mut layers: Vec<Option<Gemma4AneLayer>> = (0..n_layer).map(|_| None).collect();
        let mut budget = LoadBudget {
            max_ane_bytes,
            dmabuf_sync,
            retain_snapshot,
            hwx_bytes: 0,
            surface_bytes: 0,
            non_vulkan_bytes: 0,
            resident_bytes: 0,
            hit: false,
        };
        let mut dense_loaded = 0usize;
        let mut mixer_layers_loaded = 0usize;
        let mut mixer_projs_loaded = 0usize;

        // Pass 1: Dense Shared GeGLU MLP (`dense_ffn`). On 26B-A4B MoE this
        // overlaps 100% concurrently with GPU router + SSD expert streaming +
        // routed MoE, giving the highest speedup per byte of ANE RAM.
        if enable_dense {
            for (il, lw) in model_layers.iter().enumerate().take(max_layers) {
                if budget.hit {
                    break;
                }
                // E2B's layers differ in width (Config::ff).
                let ff = cfg.ff_of(il);
                let dense_est = estimate_gated_ffn_resident_bytes_with_snapshot(
                    quant,
                    h,
                    ff,
                    chunk_m,
                    retain_snapshot,
                );
                let dense_peak = estimate_gated_ffn_resident_bytes_with_snapshot(
                    quant, h, ff, chunk_m, true,
                );
                if !budget.fits_est(dense_peak) {
                    if let Some(cap) = budget.max_ane_bytes
                        && budget.resident_bytes > 0
                    {
                        eprintln!(
                            "gemma4 ane: reached total ANE budget ({:.0} MiB) before layer {il} (dense_ffn); remaining stay on GPU",
                            cap as f64 / (1u64 << 20) as f64,
                        );
                    }
                    budget.hit = true;
                    break;
                }
                if lw.gate.cols != h
                    || lw.gate.rows != ff
                    || lw.up.cols != h
                    || lw.up.rows != ff
                    || lw.down.cols != ff
                    || lw.down.rows != h
                {
                    continue;
                }
                let (Ok(wg), Ok(wu), Ok(wd)) = (
                    dequant_qweight_f32(&lw.gate),
                    dequant_qweight_f32(&lw.up),
                    dequant_qweight_f32(&lw.down),
                ) else {
                    continue;
                };
                match compile_geglu_ffn_weights(
                    chip, quant, chunk_m, h, ff, &wg, &wu, &wd,
                ) {
                    Ok(hwx) => {
                        if let Some(lin) = budget.try_load(
                            ctx,
                            dev_path,
                            hwx,
                            chunk_m,
                            h,
                            h,
                            dense_est,
                            il,
                            "dense_ffn",
                        ) {
                            dense_loaded += 1;
                            layers[il] = Some(Gemma4AneLayer {
                                attn_qk: None,
                                qk_fused_k: false,
                                attn_o: None,
                                dense_ffn: Some(lin),
                            });
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "gemma4 ane: layer {il} dense GeGLU compile skipped: {e:#}"
                        );
                    }
                }
            }
        }

        // Pass 2: Attention QK and O projections across layers while budget
        // remains.
        if enable_mixer && !budget.hit {
            for (il, lw) in model_layers.iter().enumerate().take(max_layers) {
                if budget.hit {
                    break;
                }
                let qw = lw.q.rows;
                let fuse_k = lw.v.is_some() && lw.k.is_some();
                let qk_out = if fuse_k {
                    qw + lw.k.as_ref().map_or(0, |k| k.rows)
                } else {
                    qw
                };
                let qk_est = estimate_linear_resident_bytes_with_snapshot(
                    quant,
                    h,
                    qk_out,
                    chunk_m,
                    retain_snapshot,
                );
                let qk_peak = estimate_linear_resident_bytes_with_snapshot(
                    quant, h, qk_out, chunk_m, true,
                );
                let mut qk_lin = None;
                if lw.q.cols == h {
                    if !budget.fits_est(qk_peak) {
                        budget.hit = true;
                    } else if let Ok(mut w_qk) = dequant_qweight_f32(&lw.q) {
                        let ok_k = if fuse_k {
                            if let Some(kw) = &lw.k
                                && kw.cols == h
                                && let Ok(wk) = dequant_qweight_f32(kw)
                            {
                                w_qk.extend_from_slice(&wk);
                                true
                            } else {
                                false
                            }
                        } else {
                            true
                        };
                        if ok_k
                            && let Ok(hwx) = compile_weights_with_bias(
                                chip, quant, chunk_m, h, qk_out, &w_qk, None,
                            )
                        {
                            qk_lin = budget.try_load(
                                ctx, dev_path, hwx, chunk_m, h, qk_out, qk_est, il,
                                "attn_qk",
                            );
                        }
                    }
                }

                let mut o_lin = None;
                if !budget.hit && lw.o.cols == qw && lw.o.rows == h {
                    let o_est = estimate_linear_resident_bytes_with_snapshot(
                        quant,
                        qw,
                        h,
                        o_chunk_m,
                        retain_snapshot,
                    );
                    let o_peak = estimate_linear_resident_bytes_with_snapshot(
                        quant, qw, h, o_chunk_m, true,
                    );
                    if !budget.fits_est(o_peak) {
                        budget.hit = true;
                    } else if let Ok(w_o) = dequant_qweight_f32(&lw.o)
                        && let Ok(hwx) = compile_weights_with_bias(
                            chip, quant, o_chunk_m, qw, h, &w_o, None,
                        )
                    {
                        o_lin = budget.try_load(
                            ctx, dev_path, hwx, o_chunk_m, qw, h, o_est, il, "attn_o",
                        );
                    }
                }

                let m_cnt =
                    usize::from(qk_lin.is_some()) + usize::from(o_lin.is_some());
                if m_cnt > 0 {
                    mixer_layers_loaded += 1;
                    mixer_projs_loaded += m_cnt;
                    let slot = layers[il].get_or_insert_with(|| Gemma4AneLayer {
                        attn_qk: None,
                        qk_fused_k: false,
                        attn_o: None,
                        dense_ffn: None,
                    });
                    slot.attn_qk = qk_lin;
                    slot.qk_fused_k = fuse_k;
                    slot.attn_o = o_lin;
                }
            }
        }

        if dense_loaded == 0 && mixer_projs_loaded == 0 {
            return Ok(None);
        }

        let mode = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "gemma4 ane: loaded {dense_loaded}/{n_layer} dense GeGLU subgraphs + \
             {mixer_layers_loaded}/{n_layer} attn layers ({mixer_projs_loaded} projs) \
             on {} ({}, {}, {mode}, chunk_m={chunk_m}/{o_chunk_m}, min_rows={min_rows}, \
             hwx={:.0} MiB, surfaces={:.0} MiB, non_vk={:.0} MiB) in {:.2}s",
            dev_path.display(),
            dev.chip_name(),
            quant.name(),
            budget.hwx_bytes as f64 / (1u64 << 20) as f64,
            budget.surface_bytes as f64 / (1u64 << 20) as f64,
            budget.non_vulkan_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );

        let wrapped = layers.into_iter().map(|o| o.map(RefCell::new)).collect();
        Ok(Some(Self {
            chunk_m,
            o_chunk_m,
            min_rows,
            quant,
            dmabuf_sync,
            surface_bytes: budget.surface_bytes,
            non_vulkan_bytes: budget.non_vulkan_bytes,
            total_resident_bytes: budget.resident_bytes,
            layers: wrapped,
        }))
    }

    pub fn has_qk(&self, il: usize) -> bool {
        self.layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().attn_qk.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn qk_is_fused_k(&self, il: usize) -> bool {
        self.layers
            .get(il)
            .and_then(|o| o.as_ref())
            .is_some_and(|c| c.borrow().qk_fused_k)
    }

    pub fn has_o(&self, il: usize) -> bool {
        self.layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().attn_o.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_dense_ffn(&self, il: usize) -> bool {
        self.layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().dense_ffn.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    /// Runs `attn_qk` (`[q; k]` on SWA layers, or `q` alone on global/shared-KV
    /// layers) on ANE for `m` rows, invoking `while_ane_runs(pass, sub, n_subs)`
    /// concurrently on Borealis (running `v` on SWA or `k` on global layers).
    #[allow(clippy::too_many_arguments)]
    pub fn run_qk<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        q_out: &Tensor,
        k_out: Option<&Tensor>,
        qw: usize,
        kw: usize,
        m: usize,
        mut while_ane_runs: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Gemma4 ANE attn_qk called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Gemma4 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let fused_k = layer.qk_fused_k;
        let proj = layer
            .attn_qk
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE attn_qk"))?;
        let in_c = proj.in_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let n_subs = m.div_ceil(self.chunk_m);
        let mut row_off = 0usize;
        let mut sub_idx = 0usize;
        while row_off < m {
            let cm = (m - row_off).min(self.chunk_m);
            let in_view = input.view(row_off * in_c, &[cm, in_c])?;
            let q_view = q_out.view(row_off * qw, &[cm, qw])?;
            let cur_sub = sub_idx;
            if fused_k {
                let k_dst =
                    k_out.ok_or_else(|| anyhow!("fused attn_qk requires k_out"))?;
                let k_view = k_dst.view(row_off * kw, &[cm, kw])?;
                pass = proj.run(
                    ctx,
                    pass,
                    ring,
                    &begin_pass,
                    &in_view,
                    cm,
                    &[(&q_view, 0, qw), (&k_view, qw, kw)],
                    |p| while_ane_runs(p, cur_sub, n_subs),
                )?;
            } else {
                pass = proj.run(
                    ctx,
                    pass,
                    ring,
                    &begin_pass,
                    &in_view,
                    cm,
                    &[(&q_view, 0, qw)],
                    |p| while_ane_runs(p, cur_sub, n_subs),
                )?;
            }
            row_off += cm;
            sub_idx += 1;
            if row_off < m && need_retire {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
        }
        Ok(pass)
    }

    /// Runs `attn_o` (`[m, qw] -> [m, H]`) split ~75% ANE / ~25% GPU by rows
    /// when `dmabuf_sync` is active and `m >= 128`, running the GPU tail slice
    /// concurrently inside `while_ane_runs`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_o<'a>(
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
        ensure!(m > 0, "Gemma4 ANE attn_o called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Gemma4 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .attn_o
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE attn_o"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let m_ane = o_ane_rows_for(self.dmabuf_sync, self.o_chunk_m, m);
        let n_ane = m_ane.div_ceil(self.o_chunk_m);
        let m_gpu = m - m_ane;
        let mut gpu_done = 0usize;
        let mut row_off = 0usize;
        let mut sub_idx = 0usize;
        while row_off < m_ane {
            let cm = (m_ane - row_off).min(self.o_chunk_m);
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

    /// Kicks the first sub-chunk of layer `il`'s fused dense GeGLU MLP onto
    /// ANE so it executes concurrently while Borealis runs MoE routing, SSD
    /// expert fetches, and `moe_grouped`.
    #[allow(clippy::too_many_arguments)]
    pub fn kick_dense_ffn<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        m: usize,
    ) -> Result<(ComputePass<'a>, DenseFfnState)> {
        ensure!(m > 0, "Gemma4 ANE dense_ffn called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Gemma4 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .dense_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE dense_ffn"))?;
        let in_c = proj.in_channels();
        let cm = m.min(self.chunk_m);
        let in_view = input.view(0, &[cm, in_c])?;
        let (next, handle) = proj.kick_f32(ctx, pass, ring, begin_pass, &in_view, cm)?;
        Ok((next, DenseFfnState { total_m: m, first_cm: cm, handle }))
    }

    /// Unpacks the overlapped first sub-chunk of layer `il`'s dense GeGLU MLP
    /// into `output[0..first_cm]` without committing `pass`, returning
    /// `(first_cm, total_m)` so the caller can commit/keep any queued expert
    /// cache waits before running remaining sub-chunks via
    /// [`Self::run_dense_ffn_tail`].
    pub fn unpack_dense_ffn(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        il: usize,
        output: &Tensor,
        state: DenseFfnState,
    ) -> Result<(usize, usize)> {
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Gemma4 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .dense_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE dense_ffn"))?;
        let out_c = proj.out_channels();
        let out0 = output.view(0, &[state.first_cm, out_c])?;
        proj.finish_f32(ctx, pass, &out0, state.handle)?;
        Ok((state.first_cm, state.total_m))
    }

    /// Runs remaining sub-chunks `[start_row..total_m)` of layer `il`'s dense
    /// GeGLU MLP when `total_m > chunk_m`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_ffn_tail<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        start_row: usize,
        total_m: usize,
    ) -> Result<ComputePass<'a>> {
        if start_row >= total_m {
            return Ok(pass);
        }
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Gemma4 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .dense_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE dense_ffn"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let mut row_off = start_row;
        while row_off < total_m {
            let cm = (total_m - row_off).min(self.chunk_m);
            let in_view = input.view(row_off * in_c, &[cm, in_c])?;
            let out_view = output.view(row_off * out_c, &[cm, out_c])?;
            pass = proj.run(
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
            if row_off < total_m && need_retire {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
        }
        Ok(pass)
    }

    /// Runs layer `il`'s dense GeGLU MLP synchronously on ANE (used on dense
    /// Gemma 4 E2B / E4B / 31B layers that have no parallel routed MoE).
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_ffn<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Gemma4 ANE run_dense_ffn called with m == 0");
        let cell = self
            .layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no Gemma4 ANE layer"))?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .dense_ffn
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE dense_ffn"))?;
        let in_c = proj.in_channels();
        let out_c = proj.out_channels();
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let mut row_off = 0usize;
        while row_off < m {
            let cm = (m - row_off).min(self.chunk_m);
            let in_view = input.view(row_off * in_c, &[cm, in_c])?;
            let out_view = output.view(row_off * out_c, &[cm, out_c])?;
            pass = proj.run(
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
            if row_off < m && need_retire {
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

/// Computes how many rows of an `m`-row `attn_o` projection execute on ANE
/// when `dmabuf_sync` is active, targeting a 75% ANE / 25% GPU split aligned
/// to 64 rows.
fn o_ane_rows_for(dmabuf_sync: bool, o_chunk_m: usize, m: usize) -> usize {
    if !dmabuf_sync || o_chunk_m == 0 || m < 128 {
        return m;
    }
    let target = (m * 3) / 4;
    if m >= 2 * o_chunk_m {
        let n_ane = (target / o_chunk_m).max(1);
        (n_ane * o_chunk_m).min(m)
    } else {
        let aligned = (target / 64) * 64;
        aligned.clamp(64, o_chunk_m).min(m)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gemma4_ane_prefill.rs"]
mod tests;
