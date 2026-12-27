//! Optional Linux `accel/ane` (H16/H17) acceleration for the Muse Glimmer 1.5
//! vision encoder (`GlimmerVision`).
//!
//! Supports two operating modes controlled by `LILY_ANE_VISION`:
//! - **Full ANE** (`on`/`fp16`/`int8`/`int4`, or auto-enabled on non-matrix-unit
//!   GPUs when zero-copy `dma-buf` + `SYNC_FD` interop is available): runs ViT
//!   QKV, output projection, and fused GELU-ERF FFN on the Neural Engine with
//!   biases folded into the `.hwx` kernels and zero CPU copies.
//! - **Hybrid GPU+ANE** (`hybrid` / `hybrid:int8` / `hybrid:fp16` / `hybrid:int4`):
//!   on matrix-unit GPUs, splits large patch counts (`n_tok >= 2 * chunk_m`) so
//!   the Neural Engine executes the trailing `n_ane` patches concurrently via
//!   `kick_f32` / `finish_f32*` while the GPU executes the leading `n_gpu`
//!   patches in parallel.

use std::cell::RefCell;
use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;

use crate::ane::{AneDeviceInfo, DRM_ANE_ABI_V3, probe_devices};
use crate::ane_ffn::{
    AneLinear, AneQuant, AneSharedSurfacePair, DEFAULT_CHUNK_M, DEFAULT_PENDING_RING,
    PendingRing, compile_gelu_mlp_weights, compile_weights_with_bias,
};
use crate::ane_hwx::{AneTarget, surface_alloc_bytes};
use crate::gguf::Gguf;
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

use super::vision::GlimmerVisionConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AneVisionMode {
    Full(AneQuant),
    Hybrid(AneQuant),
}

impl AneVisionMode {
    fn quant(self) -> AneQuant {
        match self {
            Self::Full(q) | Self::Hybrid(q) => q,
        }
    }

    pub(super) fn is_hybrid(self) -> bool {
        matches!(self, Self::Hybrid(_))
    }

    fn label(self) -> &'static str {
        match self {
            Self::Full(_) => "full",
            Self::Hybrid(_) => "hybrid",
        }
    }
}

pub(super) fn parse_vision_ane_env(
    val: Option<&str>,
    auto_enable: bool,
) -> Option<AneVisionMode> {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => None,
        Some("1" | "true" | "on" | "yes" | "fp16" | "f16") => {
            Some(AneVisionMode::Full(AneQuant::Fp16))
        }
        Some("int8") => Some(AneVisionMode::Full(AneQuant::Int8)),
        Some("int4") => Some(AneVisionMode::Full(AneQuant::Int4)),
        Some("hybrid" | "hybrid:int8") => Some(AneVisionMode::Hybrid(AneQuant::Int8)),
        Some("hybrid:fp16" | "hybrid:f16") => {
            Some(AneVisionMode::Hybrid(AneQuant::Fp16))
        }
        Some("hybrid:int4") => Some(AneVisionMode::Hybrid(AneQuant::Int4)),
        _ => auto_enable.then_some(AneVisionMode::Full(AneQuant::Fp16)),
    }
}

/// Resolves the effective ANE vision mode and whether it was auto-enabled
/// (rather than explicitly requested via `LILY_ANE_VISION`).
///
/// Hybrid GPU+ANE mode requires zero-copy `dma-buf` + `SYNC_FD` interop for
/// concurrent GPU/ANE overlap; when `dmabuf_sync` is false, hybrid mode is
/// skipped so `maybe_load` does not compile and pin unused `MmapInPlace`
/// programs.
pub(super) fn resolve_vision_ane_mode(
    val: Option<&str>,
    matrix_units: bool,
    dmabuf_sync: bool,
) -> Option<(AneVisionMode, bool)> {
    let auto_enable = !matrix_units && dmabuf_sync;
    let explicit = parse_vision_ane_env(val, false);
    let mode = explicit.or_else(|| parse_vision_ane_env(val, auto_enable))?;
    if mode.is_hybrid() && !dmabuf_sync {
        return None;
    }
    Some((mode, explicit.is_none()))
}

pub(super) fn is_supported_ane_device(d: &AneDeviceInfo) -> bool {
    d.abi_version == DRM_ANE_ABI_V3
        && d.supports_h16_in_place()
        && d.wedged != Some(true)
        && AneTarget::from_chip_family(d.chip_family).is_ok()
}

struct AneVisionBlock {
    qkv: Option<AneLinear>,
    wo: Option<AneLinear>,
    ff_mlp: Option<AneLinear>,
}

pub(super) struct AneGlimmerVision {
    pub(super) mode: AneVisionMode,
    pub(super) chunk_m: usize,
    pub(super) dmabuf_sync: bool,
    auto_enabled: bool,
    split_override: Option<usize>,
    non_vulkan_bytes: usize,
    blocks: Vec<Option<RefCell<AneVisionBlock>>>,
}

fn read_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info = g.require(name)?;
    g.read_rows_f32(info, 0..info.rows())
}

impl AneGlimmerVision {
    pub(super) fn maybe_load(
        ctx: &MetalContext,
        g: &Gguf,
        cfg: &GlimmerVisionConfig,
    ) -> Result<Option<Self>> {
        let env_val = std::env::var("LILY_ANE_VISION").ok();
        let force_no_dmabuf = std::env::var("LILY_ANE_NO_DMABUF")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"));
        let caps = ctx.external_interop_caps();
        let vk_dmabuf_sync = caps.dma_buf
            && caps.queue_family_foreign
            && caps.sync_file_import
            && caps.sync_file_export;

        let devs = match probe_devices() {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };
        let Some(dev) = devs.into_iter().find(is_supported_ane_device) else {
            return Ok(None);
        };

        let dmabuf_sync =
            !force_no_dmabuf && dev.supports_h16_dmabuf_sync() && vk_dmabuf_sync;
        let Some((mode, auto_enabled)) = resolve_vision_ane_mode(
            env_val.as_deref(),
            ctx.matrix_units(),
            dmabuf_sync,
        ) else {
            if parse_vision_ane_env(env_val.as_deref(), false)
                .is_some_and(AneVisionMode::is_hybrid)
                && !dmabuf_sync
            {
                eprintln!(
                    "glimmer_ane_vision: hybrid mode requires dma-buf + SYNC_FD interop; falling back to GPU"
                );
            }
            return Ok(None);
        };
        let quant = mode.quant();
        let default_m = if mode.is_hybrid() { 512 } else { DEFAULT_CHUNK_M };
        let chunk_m = std::env::var("LILY_ANE_VISION_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| (16..=1024).contains(&v))
            .unwrap_or(default_m);
        let split_override = std::env::var("LILY_ANE_VISION_SPLIT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0);

        let t0 = Instant::now();
        let h = cfg.hidden;
        let ff = cfg.ff;
        let chip = dev.chip_family;
        let load_wo = !mode.is_hybrid();

        // Shared dma-buf surface pairs avoid allocating per-program IOVA surfaces
        // across all 50 ViT layers.
        let shared_qkv = if dmabuf_sync {
            let in_b = surface_alloc_bytes(h, chunk_m);
            let out_b = surface_alloc_bytes(3 * h, chunk_m);
            AneSharedSurfacePair::create(ctx, &dev.path, in_b, out_b).ok()
        } else {
            None
        };
        let shared_hh = if dmabuf_sync {
            let b = surface_alloc_bytes(h, chunk_m);
            AneSharedSurfacePair::create(ctx, &dev.path, b, b).ok()
        } else {
            None
        };

        // Compile layers `0..n_ane_layers` in parallel on CPU before loading sequentially
        // into the kernel's ANE program window. Keep the final ViT block before `post_ln`
        // in FP32 on GPU because its FFN activations/biases exceed FP16 dynamic range.
        let n_ane_layers = cfg.n_layer.saturating_sub(1);
        let compiled: Vec<_> = (0..n_ane_layers)
            .into_par_iter()
            .map(|il| {
                let n = |s: &str| format!("v.blk.{il}.{s}");
                let qkv_hwx = (|| -> Result<Vec<u8>> {
                    let wq = read_f32(g, &n("attn_q.weight"))?;
                    let wk = read_f32(g, &n("attn_k.weight"))?;
                    let wv = read_f32(g, &n("attn_v.weight"))?;
                    let bq = read_f32(g, &n("attn_q.bias"))?;
                    let bk = read_f32(g, &n("attn_k.bias"))?;
                    let bv = read_f32(g, &n("attn_v.bias"))?;
                    let mut w_qkv = Vec::with_capacity(3 * h * h);
                    w_qkv.extend_from_slice(&wq);
                    w_qkv.extend_from_slice(&wk);
                    w_qkv.extend_from_slice(&wv);
                    let mut b_qkv = Vec::with_capacity(3 * h);
                    b_qkv.extend_from_slice(&bq);
                    b_qkv.extend_from_slice(&bk);
                    b_qkv.extend_from_slice(&bv);
                    compile_weights_with_bias(
                        chip,
                        quant,
                        chunk_m,
                        h,
                        3 * h,
                        &w_qkv,
                        Some(&b_qkv),
                    )
                })()
                .ok();

                let wo_hwx = if load_wo {
                    (|| -> Result<Vec<u8>> {
                        let wo = read_f32(g, &n("attn_out.weight"))?;
                        let bo = read_f32(g, &n("attn_out.bias"))?;
                        compile_weights_with_bias(
                            chip,
                            quant,
                            chunk_m,
                            h,
                            h,
                            &wo,
                            Some(&bo),
                        )
                    })()
                    .ok()
                } else {
                    None
                };

                let ff_hwx = (|| -> Result<Vec<u8>> {
                    let up_w = read_f32(g, &n("ffn_up.weight"))?;
                    let up_b = read_f32(g, &n("ffn_up.bias"))?;
                    let dn_w = read_f32(g, &n("ffn_down.weight"))?;
                    let dn_b = read_f32(g, &n("ffn_down.bias"))?;
                    compile_gelu_mlp_weights(
                        chip,
                        quant,
                        chunk_m,
                        h,
                        ff,
                        h,
                        &up_w,
                        Some(&up_b),
                        &dn_w,
                        Some(&dn_b),
                    )
                })()
                .ok();

                (qkv_hwx, wo_hwx, ff_hwx)
            })
            .collect();

        let mut blocks: Vec<Option<RefCell<AneVisionBlock>>> =
            (0..cfg.n_layer).map(|_| None).collect();
        let mut loaded_projs = 0usize;
        let mut loaded_blocks = 0usize;
        let mut stopped = false;

        for (il, (qkv_hwx, wo_hwx, ff_hwx)) in compiled.into_iter().enumerate() {
            let mut b = AneVisionBlock { qkv: None, wo: None, ff_mlp: None };
            if !stopped && let Some(hwx) = qkv_hwx {
                match AneLinear::load_hwx_with_shared_surfaces(
                    ctx,
                    &dev.path,
                    &hwx,
                    chunk_m,
                    h,
                    3 * h,
                    dmabuf_sync,
                    shared_qkv.as_ref(),
                ) {
                    Ok(lin) => {
                        b.qkv = Some(lin);
                        loaded_projs += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "glimmer_ane_vision: stopped loading at block {il} (qkv): {e:#}"
                        );
                        stopped = true;
                    }
                }
            }
            if !stopped && let Some(hwx) = wo_hwx {
                match AneLinear::load_hwx_with_shared_surfaces(
                    ctx,
                    &dev.path,
                    &hwx,
                    chunk_m,
                    h,
                    h,
                    dmabuf_sync,
                    shared_hh.as_ref(),
                ) {
                    Ok(lin) => {
                        b.wo = Some(lin);
                        loaded_projs += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "glimmer_ane_vision: stopped loading at block {il} (wo): {e:#}"
                        );
                        stopped = true;
                    }
                }
            }
            if !stopped && let Some(hwx) = ff_hwx {
                match AneLinear::load_hwx_with_shared_surfaces(
                    ctx,
                    &dev.path,
                    &hwx,
                    chunk_m,
                    h,
                    h,
                    dmabuf_sync,
                    shared_hh.as_ref(),
                ) {
                    Ok(lin) => {
                        b.ff_mlp = Some(lin);
                        loaded_projs += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "glimmer_ane_vision: stopped loading at block {il} (ff_mlp): {e:#}"
                        );
                        stopped = true;
                    }
                }
            }
            if b.qkv.is_some() || b.wo.is_some() || b.ff_mlp.is_some() {
                loaded_blocks += 1;
                blocks[il] = Some(RefCell::new(b));
            }
            if stopped {
                break;
            }
        }

        if loaded_projs == 0 {
            return Ok(None);
        }

        let non_vulkan_bytes: usize = blocks
            .iter()
            .filter_map(|b| b.as_ref())
            .map(|cell| {
                let blk = cell.borrow();
                blk.qkv.as_ref().map_or(0, AneLinear::non_vulkan_resident_bytes)
                    + blk.wo.as_ref().map_or(0, AneLinear::non_vulkan_resident_bytes)
                    + blk
                        .ff_mlp
                        .as_ref()
                        .map_or(0, AneLinear::non_vulkan_resident_bytes)
            })
            .sum();

        let interop = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "glimmer_ane_vision: loaded {loaded_blocks}/{} ViT blocks ({loaded_projs} projs) \
             on {} ({}, {}:{}, {interop}, chunk_m={chunk_m}, non_vk={:.0} MiB) in {:.2}s",
            cfg.n_layer,
            dev.path.display(),
            dev.chip_name(),
            mode.label(),
            quant.name(),
            non_vulkan_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );

        Ok(Some(Self {
            mode,
            chunk_m,
            dmabuf_sync,
            auto_enabled,
            split_override,
            non_vulkan_bytes,
            blocks,
        }))
    }

    pub(super) fn non_vulkan_resident_bytes(&self) -> usize {
        self.non_vulkan_bytes
    }

    pub(super) fn is_auto_enabled(&self) -> bool {
        self.auto_enabled
    }

    pub(super) fn has_any_healthy(&self) -> bool {
        self.blocks.iter().flatten().any(|c| {
            let blk = c.borrow();
            blk.qkv.as_ref().is_some_and(AneLinear::is_healthy)
                || blk.wo.as_ref().is_some_and(AneLinear::is_healthy)
                || blk.ff_mlp.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub(super) fn has_qkv(&self, il: usize) -> bool {
        self.blocks
            .get(il)
            .and_then(|o| o.as_ref())
            .is_some_and(|c| c.borrow().qkv.as_ref().is_some_and(AneLinear::is_healthy))
    }

    pub(super) fn has_wo(&self, il: usize) -> bool {
        self.blocks
            .get(il)
            .and_then(|o| o.as_ref())
            .is_some_and(|c| c.borrow().wo.as_ref().is_some_and(AneLinear::is_healthy))
    }

    pub(super) fn has_ff_mlp(&self, il: usize) -> bool {
        self.blocks.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().ff_mlp.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    /// Number of trailing rows to offload to ANE in hybrid GPU+ANE mode for a
    /// `n_tok` patch image (0 if too small for concurrent overlap).
    pub(super) fn hybrid_ane_rows(&self, n_tok: usize) -> usize {
        if !self.mode.is_hybrid() || !self.dmabuf_sync || n_tok < 2 * self.chunk_m {
            return 0;
        }
        let wanted = self.split_override.unwrap_or(self.chunk_m);
        wanted.min(self.chunk_m).min(n_tok - 32)
    }

    /// Runs full-image QKV on ANE in `chunk_m` slices, writing bias-included
    /// `[n_tok, h]` directly into `q`, `k`, `v` GPU tensors via `dma-buf`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qkv_full<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        il: usize,
        x: &Tensor,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        n_tok: usize,
        h: usize,
    ) -> Result<ComputePass<'a>> {
        let cell = self.blocks[il].as_ref().expect("checked has_qkv");
        let mut blk = cell.borrow_mut();
        let qkv = blk.qkv.as_mut().expect("checked has_qkv");
        for off in (0..n_tok).step_by(self.chunk_m) {
            let m = (n_tok - off).min(self.chunk_m);
            let xs = x.view(off * h, &[m * h])?;
            let qs = q.view(off * h, &[m * h])?;
            let ks = k.view(off * h, &[m * h])?;
            let vs = v.view(off * h, &[m * h])?;
            pass = match qkv.run(
                ctx,
                pass,
                ring,
                |c| c.begin_concurrent(),
                &xs,
                m,
                &[(&qs, 0, h), (&ks, h, h), (&vs, 2 * h, h)],
                |_| Ok(()),
            ) {
                Ok(p) => p,
                Err(e) => {
                    qkv.quarantine();
                    return Err(e);
                }
            };
        }
        Ok(pass)
    }

    /// Hybrid QKV: kicks trailing `n_ane` rows on ANE, runs `gpu_work` on the
    /// leading `n_tok - n_ane` rows concurrently on GPU, then joins ANE output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qkv_hybrid<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        il: usize,
        x: &Tensor,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        n_tok: usize,
        n_ane: usize,
        h: usize,
        gpu_work: impl FnOnce(&ComputePass<'a>, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        let n_gpu = n_tok - n_ane;
        let cell = self.blocks[il].as_ref().expect("checked has_qkv");
        let mut blk = cell.borrow_mut();
        let qkv = blk.qkv.as_mut().expect("checked has_qkv");
        let xs = x.view(n_gpu * h, &[n_ane * h])?;
        let qs = q.view(n_gpu * h, &[n_ane * h])?;
        let ks = k.view(n_gpu * h, &[n_ane * h])?;
        let vs = v.view(n_gpu * h, &[n_ane * h])?;
        let (pass, handle) =
            match qkv.kick_f32(ctx, pass, ring, |c| c.begin_concurrent(), &xs, n_ane) {
                Ok(res) => res,
                Err(e) => {
                    qkv.quarantine();
                    return Err(e);
                }
            };
        gpu_work(&pass, n_gpu)?;
        // Commit the GPU slice immediately so GPU and ANE execute concurrently
        // instead of buffering GPU work behind the next ANE kick.
        ring.push(pass.commit()?)?;
        let pass = ctx.begin_concurrent()?;
        if let Err(e) = qkv.finish_f32_slices(
            ctx,
            &pass,
            &[(&qs, 0, h), (&ks, h, h), (&vs, 2 * h, h)],
            handle,
        ) {
            qkv.quarantine();
            return Err(e);
        }
        Ok(pass)
    }

    /// Runs full-image `O` projection on ANE in `chunk_m` slices (bias included).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_wo_full<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        il: usize,
        x: &Tensor,
        out: &Tensor,
        n_tok: usize,
        h: usize,
    ) -> Result<ComputePass<'a>> {
        let cell = self.blocks[il].as_ref().expect("checked has_wo");
        let mut blk = cell.borrow_mut();
        let wo = blk.wo.as_mut().expect("checked has_wo");
        for off in (0..n_tok).step_by(self.chunk_m) {
            let m = (n_tok - off).min(self.chunk_m);
            let xs = x.view(off * h, &[m * h])?;
            let os = out.view(off * h, &[m * h])?;
            pass = match wo.run(
                ctx,
                pass,
                ring,
                |c| c.begin_concurrent(),
                &xs,
                m,
                &[(&os, 0, h)],
                |_| Ok(()),
            ) {
                Ok(p) => p,
                Err(e) => {
                    wo.quarantine();
                    return Err(e);
                }
            };
        }
        Ok(pass)
    }

    /// Runs full-image fused GELU-ERF FFN on ANE in `chunk_m` slices (both biases
    /// and GELU folded inside ANE).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ff_full<'a>(
        &self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        il: usize,
        x: &Tensor,
        out: &Tensor,
        n_tok: usize,
        h: usize,
    ) -> Result<ComputePass<'a>> {
        let cell = self.blocks[il].as_ref().expect("checked has_ff_mlp");
        let mut blk = cell.borrow_mut();
        let ff = blk.ff_mlp.as_mut().expect("checked has_ff_mlp");
        for off in (0..n_tok).step_by(self.chunk_m) {
            let m = (n_tok - off).min(self.chunk_m);
            let xs = x.view(off * h, &[m * h])?;
            let os = out.view(off * h, &[m * h])?;
            pass = match ff.run(
                ctx,
                pass,
                ring,
                |c| c.begin_concurrent(),
                &xs,
                m,
                &[(&os, 0, h)],
                |_| Ok(()),
            ) {
                Ok(p) => p,
                Err(e) => {
                    ff.quarantine();
                    return Err(e);
                }
            };
        }
        Ok(pass)
    }

    /// Hybrid FFN: kicks trailing `n_ane` rows on ANE fused GELU-MLP, runs
    /// `gpu_work` on the leading `n_tok - n_ane` rows concurrently on GPU, then
    /// joins ANE output into `out[n_gpu..n_tok]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ff_hybrid<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        il: usize,
        x: &Tensor,
        out: &Tensor,
        n_tok: usize,
        n_ane: usize,
        h: usize,
        gpu_work: impl FnOnce(&ComputePass<'a>, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        let n_gpu = n_tok - n_ane;
        let cell = self.blocks[il].as_ref().expect("checked has_ff_mlp");
        let mut blk = cell.borrow_mut();
        let ff = blk.ff_mlp.as_mut().expect("checked has_ff_mlp");
        let xs = x.view(n_gpu * h, &[n_ane * h])?;
        let os = out.view(n_gpu * h, &[n_ane * h])?;
        let (pass, handle) =
            match ff.kick_f32(ctx, pass, ring, |c| c.begin_concurrent(), &xs, n_ane) {
                Ok(res) => res,
                Err(e) => {
                    ff.quarantine();
                    return Err(e);
                }
            };
        gpu_work(&pass, n_gpu)?;
        ring.push(pass.commit()?)?;
        let pass = ctx.begin_concurrent()?;
        if let Err(e) = ff.finish_f32(ctx, &pass, &os, handle) {
            ff.quarantine();
            return Err(e);
        }
        Ok(pass)
    }

    pub(super) fn new_ring<'a>() -> PendingRing<'a> {
        PendingRing::new(DEFAULT_PENDING_RING)
    }
}
