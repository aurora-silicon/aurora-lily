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
//!    expert concurrently with GPU `moe_grouped_sgemm` routed experts, then
//!    joined via [`AneLinear::finish_bf16`] right before `qg_moe_combine`.

use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use rayon::prelude::*;

use super::config::{LayerType, Qwen4ExpConfig};
use super::gguf::{dequant_attn_ane, dequant_gdn_ane, dequant_shared_ffn_ane};
use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
use crate::ane_ffn::{
    AneKickHandle, AneLinear, AneQuant, DEFAULT_MIN_ROWS, PendingRing,
    compile_swiglu_ffn_weights, compile_weights_with_bias,
    parse_prefill_env_with_default, resolve_prefill_config_with_default,
};
use crate::ane_hwx::AneTarget;
use crate::gguf::Gguf;
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Default ANE prefill spatial width for Qwen4-35B-A3B (`512` matches the
/// 512-token prefill sweet spot on H16 with zero internal sub-chunk
/// `commit_wait` stalls while supporting larger chunks via sub-chunking).
pub const QWEN4_ANE_DEFAULT_CHUNK_M: usize = 512;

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
    pub min_rows: usize,
    pub quant: AneQuant,
    pub dmabuf_sync: bool,
    pub surface_bytes: u64,
    layers: Vec<Option<RefCell<Qwen4AneLayer>>>,
}

impl Qwen4AnePrefill {
    /// Probes `/dev/accel` + Borealis capabilities and compiles/loads Qwen4
    /// dense prefill projections onto ANE. Honors `LILY_ANE_PREFILL`
    /// (`0`/`off` disables, `int4`/`int8`/`fp16`/`all`/`all:int4`/etc.),
    /// `LILY_ANE_PREFILL_MIXER`, `LILY_ANE_PREFILL_SHARED`,
    /// `LILY_ANE_PREFILL_M`, `LILY_ANE_PREFILL_MIN_ROWS`,
    /// `LILY_ANE_PREFILL_LAYERS`, and `LILY_ANE_NO_DMABUF`.
    ///
    /// When `max_surface_bytes` is `Some(cap)`, stops loading further ANE
    /// programs once imported `dma-buf` surfaces would exceed `cap` so memory-
    /// constrained systems keep headroom for the GGUF expert cache and session.
    pub fn maybe_load(
        ctx: &MetalContext,
        g: &Gguf,
        cfg: &Qwen4ExpConfig,
        max_surface_bytes: Option<u64>,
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

        let chunk_m = std::env::var("LILY_ANE_PREFILL_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(QWEN4_ANE_DEFAULT_CHUNK_M);
        let min_rows = std::env::var("LILY_ANE_PREFILL_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MIN_ROWS);
        let n_layer = cfg.num_hidden_layers;
        let explicit_layers = std::env::var("LILY_ANE_PREFILL_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let max_layers = explicit_layers.unwrap_or(n_layer).min(n_layer);
        // Honor an explicit `LILY_ANE_PREFILL_LAYERS` override over the
        // automatic surface budget so power users and benchmarks can pin a
        // specific layer count.
        let max_surface_bytes =
            if explicit_layers.is_some() { None } else { max_surface_bytes };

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
        let mut total_hwx_bytes = 0u64;
        let mut mixer_loaded_layers = 0usize;
        let mut mixer_loaded_projs = 0usize;
        let mut shared_loaded_layers = 0usize;
        let mut stopped = false;

        // Estimate 16 KiB-rounded imported surface bytes per surface (matching
        // `ane_hwx::surface_alloc_bytes`) to check the budget before compiling
        // or calling `load_hwx`.
        let est_surface_bytes = |in_c: usize, out_c: usize| -> u64 {
            if !dmabuf_sync {
                return 0;
            }
            (crate::ane_hwx::surface_alloc_bytes(in_c, chunk_m) as u64).saturating_add(
                crate::ane_hwx::surface_alloc_bytes(out_c, chunk_m) as u64,
            )
        };
        let layer_min_surface_bytes = |il: usize| -> u64 {
            let kind = cfg.layer_types[il];
            if enable_mixer {
                match kind {
                    LayerType::LinearAttention => est_surface_bytes(h, gdn_in_out),
                    LayerType::FullAttention => est_surface_bytes(h, attn_qkv_out),
                }
            } else if enable_shared {
                est_surface_bytes(h, h)
            } else {
                0
            }
        };

        for batch_start in (0..max_layers).step_by(COMPILE_BATCH_LAYERS) {
            if stopped {
                break;
            }
            if let Some(cap) = max_surface_bytes
                && total_surface_bytes
                    .saturating_add(layer_min_surface_bytes(batch_start))
                    > cap
            {
                if total_surface_bytes > 0 {
                    eprintln!(
                        "qwen4 ane: reached surface budget ({:.0} MiB) before layer {batch_start}; remaining layers stay on GPU",
                        cap as f64 / (1u64 << 20) as f64
                    );
                }
                break;
            }
            // Only compile layers whose first projection can still fit within
            // the remaining surface budget so we never compile a batch we cannot
            // afford to load.
            let mut batch_end = batch_start;
            let mut planned_surf = total_surface_bytes;
            while batch_end < max_layers
                && batch_end - batch_start < COMPILE_BATCH_LAYERS
            {
                let first_est = layer_min_surface_bytes(batch_end);
                if let Some(cap) = max_surface_bytes
                    && planned_surf.saturating_add(first_est) > cap
                {
                    break;
                }
                let kind = cfg.layer_types[batch_end];
                let layer_est = (if enable_mixer {
                    match kind {
                        LayerType::LinearAttention => est_surface_bytes(h, gdn_in_out)
                            .saturating_add(est_surface_bytes(gdn_inner, h)),
                        LayerType::FullAttention => est_surface_bytes(h, attn_qkv_out)
                            .saturating_add(est_surface_bytes(attn_hq, h)),
                    }
                } else {
                    0
                })
                .saturating_add(if enable_shared {
                    est_surface_bytes(h, h)
                } else {
                    0
                });
                planned_surf = planned_surf.saturating_add(layer_est);
                batch_end += 1;
            }
            if batch_end == batch_start {
                break;
            }
            let compiled: Vec<CompiledLayerHwx> = (batch_start..batch_end)
                .into_par_iter()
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
                                chip, quant, chunk_m, h, fs, &gate_w, &up_w, &down_w,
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
                                    label: &str|
                 -> Option<AneLinear> {
                    if stopped {
                        return None;
                    }
                    let (hwx, in_c, out_c) = spec?;
                    let est = est_surface_bytes(in_c, out_c);
                    if let Some(cap) = max_surface_bytes
                        && total_surface_bytes.saturating_add(est) > cap
                    {
                        eprintln!(
                            "qwen4 ane: reached surface budget ({:.0} MiB) at layer {il} ({label}); remaining layers stay on GPU",
                            cap as f64 / (1u64 << 20) as f64
                        );
                        stopped = true;
                        return None;
                    }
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
                            let actual = lin.surface_bytes() as u64;
                            if let Some(cap) = max_surface_bytes
                                && total_surface_bytes.saturating_add(actual) > cap
                            {
                                eprintln!(
                                    "qwen4 ane: reached surface budget ({:.0} MiB) at layer {il} ({label}); remaining layers stay on GPU",
                                    cap as f64 / (1u64 << 20) as f64
                                );
                                drop(lin);
                                stopped = true;
                                return None;
                            }
                            total_hwx_bytes =
                                total_hwx_bytes.saturating_add(hwx.len() as u64);
                            total_surface_bytes =
                                total_surface_bytes.saturating_add(actual);
                            Some(lin)
                        }
                        Err(e) => {
                            eprintln!(
                                "qwen4 ane: stopped loading at layer {il}/{max_layers} ({label}): {e:#}"
                            );
                            stopped = true;
                            None
                        }
                    }
                };

                let mixer_in = load_one(item.mixer_in, "mixer_in");
                let mixer_out = load_one(item.mixer_out, "mixer_out");
                let shared_ffn = load_one(item.shared_ffn, "shared_ffn");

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

        let mode_label = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "qwen4 ane: loaded {mixer_loaded_layers}/{n_layer} mixer layers ({mixer_loaded_projs} projs) + \
             {shared_loaded_layers}/{n_layer} shared-expert subgraphs on {} ({}, {}, {}, chunk_m={}, min_rows={}, \
             hwx={:.0} MiB, surfaces={:.0} MiB) in {:.2}s",
            dev.path.display(),
            dev.chip_name(),
            quant.name(),
            mode_label,
            chunk_m,
            min_rows,
            total_hwx_bytes as f64 / (1u64 << 20) as f64,
            total_surface_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );
        Ok(Some(Self {
            chunk_m,
            min_rows,
            quant,
            dmabuf_sync,
            surface_bytes: total_surface_bytes,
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
        let mut while_ane = Some(while_ane_runs);
        let mut row_off = 0usize;
        while row_off < m {
            let cm = (m - row_off).min(self.chunk_m);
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
            pass = proj.run_bf16(
                ctx,
                pass,
                ring,
                &begin_pass,
                &in_view,
                cm,
                &out_refs,
                |p| match cb {
                    Some(f) => f(p),
                    None => Ok(()),
                },
            )?;
            row_off += cm;
            if row_off < m {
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
        let mut row_off = 0usize;
        while row_off < m {
            let cm = (m - row_off).min(self.chunk_m);
            let in_view = input.view(row_off * in_c, &[cm * in_c])?;
            let out_view = output.view(row_off * out_c, &[cm * out_c])?;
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
            if row_off < m {
                pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            }
        }
        Ok(pass)
    }

    /// Kicks layer `il`'s fused shared-expert SwiGLU FFN on ANE for the first
    /// `min(m, chunk_m)` rows and returns a new GPU pass for overlapping MoE
    /// routing + routed experts. Remaining rows (when `m > chunk_m`) are run
    /// inside [`Self::finish_shared_ffn`].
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
    ) -> Result<(ComputePass<'a>, AneKickHandle)> {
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
        let cm0 = m.min(self.chunk_m);
        let in_c = proj.in_channels();
        let in_view = input.view(0, &[cm0 * in_c])?;
        proj.kick_bf16(ctx, pass, ring, begin_pass, &in_view, cm0)
    }

    /// Waits for layer `il`'s in-flight shared-expert ANE fence, unpacks the
    /// first sub-chunk into `shared_out`, and runs any remaining sub-chunks
    /// (`m > chunk_m`) before returning the active GPU pass.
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
        handle: AneKickHandle,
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
        let cm0 = handle.rows();
        ensure!(cm0 <= m, "ANE shared_ffn kick rows {cm0} exceed chunk rows {m}");
        let out_view0 = shared_out.view(0, &[cm0 * out_c])?;
        proj.finish_bf16(ctx, &pass, &out_view0, handle)?;
        let mut row_off = cm0;
        while row_off < m {
            pass = retire_subchunk(ctx, pass, ring, &begin_pass, proj)?;
            let cm = (m - row_off).min(self.chunk_m);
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
