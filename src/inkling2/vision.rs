//! Vision tower for Inkling 2 Mini (`mmproj-F16.gguf`, `mmproj-BF16.gguf`,
//! `mmproj-Inkling-2-Mini-Q8_0.gguf`, `clip.vision.projector_type = "inkling2v"`).
//!
//! Follows `ggml-org/llama.cpp`'s `tools/mtmd/models/inkling2v.cpp` (MIT):
//! - 23-layer ViT (`hidden = 1024`, `n_head = 16`, `head_dim = 64`, `ff = 4096`)
//! - Patch size 20x20, spatial merge 2x2 (effective patch stride 40x40),
//!   image normalization mean = 0.5, std = 0.5.
//! - Bilinearly resized 2D learned position embeddings (`posemb_grid_size = 32`),
//!   prepended CLS token (`v.class_embd + v.class_position_embd`), `v.pre_ln`,
//!   2D RoPE on Q/K, LayerNorm (`eps = 1e-5`), LayerScale (`ls1`, `ls2`),
//!   GELU MLP.
//! - Drops CLS token, 2x2 spatial patch merge (`1024 -> 4096`), 2-layer
//!   GELU-ERF MLP projector (`4096 -> 4096 -> 2304`).
//! - Note: Inkling 2 Mini does NOT apply `token_embd_norm` to encoded image
//!   embeddings (`inkling2.cpp` line 265).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

#[cfg(target_os = "linux")]
use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
#[cfg(target_os = "linux")]
use crate::ane_ffn::{
    AneLinear, AneQuant, DEFAULT_CHUNK_M, DEFAULT_PENDING_RING, PendingRing,
    compile_gelu_mlp_weights, compile_weights_with_bias,
};
use crate::gguf::Gguf;
use crate::gguf::Mapped;
use crate::kernels::glm53::QWeight;
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub n_layer: usize,
    pub hidden: usize,
    pub ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub image_size: usize,
    pub proj_dim: usize,
    pub ln_eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rope_theta: f32,
}

impl VisionConfig {
    pub fn from_gguf(g: &Gguf, text_hidden: usize) -> Result<Self> {
        ensure!(
            g.str("general.architecture")? == "clip"
                && g.str("clip.vision.projector_type")? == "inkling2v",
            "not an inkling2v mmproj GGUF"
        );
        let n_layer = g.u64("clip.vision.block_count")? as usize;
        let hidden = g.u64("clip.vision.embedding_length")? as usize;
        let ff = g.u64("clip.vision.feed_forward_length")? as usize;
        let n_head = g.u64("clip.vision.attention.head_count")? as usize;
        let patch_size = g.u64("clip.vision.patch_size")? as usize;
        let merge_size = g.u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let image_size = g.u64("clip.vision.image_size").unwrap_or(640) as usize;
        let proj_dim = g.u64("clip.vision.projection_dim")? as usize;
        let ln_eps = g.f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5);
        ensure!(
            proj_dim == text_hidden,
            "mmproj projection_dim {proj_dim} != {text_hidden}"
        );
        ensure!(
            hidden.is_multiple_of(n_head),
            "vision hidden {hidden} not divisible by {n_head}"
        );
        Ok(Self {
            n_layer,
            hidden,
            ff,
            n_head,
            head_dim: hidden / n_head,
            patch_size,
            merge_size,
            image_size,
            proj_dim,
            ln_eps,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            rope_theta: 10_000.0,
        })
    }
}

/// Finds an `inkling2v` mmproj GGUF next to `model_path`.
pub fn find_beside(model_path: &Path, text_hidden: usize) -> Result<Option<PathBuf>> {
    let Some(dir) = model_path.parent() else {
        return Ok(None);
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(None);
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p == model_path || p.extension().and_then(|e| e.to_str()) != Some("gguf") {
            continue;
        }
        let Ok(g) = Gguf::open(&p) else {
            continue;
        };
        if VisionConfig::from_gguf(&g, text_hidden).is_ok() {
            found.push((p, g.file_len));
        }
    }
    found.sort_by_key(|(_, sz)| *sz);
    Ok(found.into_iter().next().map(|(p, _)| p))
}

struct VitBlockW {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ls1: Vec<f32>,
    ls2: Vec<f32>,
    wq: QWeight,
    bq: Vec<f32>,
    wk: QWeight,
    bk: Vec<f32>,
    wv: QWeight,
    bv: Vec<f32>,
    wo: QWeight,
    bo: Vec<f32>,
    ff_up: QWeight,
    ff_up_b: Vec<f32>,
    ff_down: QWeight,
    ff_down_b: Vec<f32>,
}

#[cfg(target_os = "linux")]
enum AneGeluMlp {
    /// Single fused GELU-ERF MLP subgraph (`up -> GELU -> down`).
    Fused(AneLinear),
    /// Two-program fallback (`up` -> GPU/CPU GELU -> `down`).
    Pair(AneLinear, Box<AneLinear>),
}

#[cfg(target_os = "linux")]
struct AneVisionBlock {
    qkv: Option<AneLinear>,
    wo: Option<AneLinear>,
    ff_mlp: Option<AneGeluMlp>,
}

#[cfg(target_os = "linux")]
struct AneVisionAccel {
    chunk_m: usize,
    non_vulkan_bytes: usize,
    auto_enabled: bool,
    blocks: Vec<Option<std::cell::RefCell<AneVisionBlock>>>,
    projector: Option<std::cell::RefCell<AneGeluMlp>>,
}

#[cfg(target_os = "linux")]
fn parse_vision_ane_env(val: Option<&str>, auto_enable: bool) -> Option<AneQuant> {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => None,
        Some("1" | "true" | "on" | "yes" | "fp16" | "f16") => Some(AneQuant::Fp16),
        Some("int8") => Some(AneQuant::Int8),
        Some("int4") => Some(AneQuant::Int4),
        _ => auto_enable.then_some(AneQuant::Fp16),
    }
}

#[cfg(target_os = "linux")]
impl AneVisionAccel {
    fn maybe_load(
        ctx: &MetalContext,
        g: &Gguf,
        cfg: &VisionConfig,
        blocks_w: &[VitBlockW],
    ) -> Result<Option<Self>> {
        let env_val = std::env::var("LILY_ANE_VISION").ok();
        let force_no_dmabuf = std::env::var("LILY_ANE_NO_DMABUF")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"));
        let force_no_subgraph = std::env::var("LILY_ANE_NO_SUBGRAPH")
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
        let Some(dev) = devs
            .into_iter()
            .find(|d| d.abi_version == DRM_ANE_ABI_V3 && d.wedged != Some(true))
        else {
            return Ok(None);
        };

        // Hardware-selected default: auto-enable on non-matrix-unit GPUs when
        // both accel/ane (drm_minor >= 2: dma-buf + SYNC_FD + raised program
        // limits) and Borealis support zero-copy dma-buf + SYNC_FD interop.
        let dmabuf_sync =
            !force_no_dmabuf && dev.supports_h16_dmabuf_sync() && vk_dmabuf_sync;
        let auto_enable = !ctx.matrix_units() && dmabuf_sync;
        let Some(quant) = parse_vision_ane_env(env_val.as_deref(), auto_enable) else {
            return Ok(None);
        };

        let chunk_m = std::env::var("LILY_ANE_VISION_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| (16..=1024).contains(&v))
            .unwrap_or(DEFAULT_CHUNK_M);

        let t0 = std::time::Instant::now();
        let h = cfg.hidden;
        let ff = cfg.ff;
        let merged_dim = h * cfg.merge_size * cfg.merge_size;
        let proj_dim = cfg.proj_dim;
        let chip = dev.chip_family;

        let mut ane_blocks: Vec<Option<std::cell::RefCell<AneVisionBlock>>> =
            (0..cfg.n_layer).map(|_| None).collect();
        let mut loaded_projs = 0usize;
        let mut loaded_blocks = 0usize;
        let mut stopped = false;

        for (i, blk) in blocks_w.iter().enumerate() {
            let n = |s: &str| format!("v.blk.{i}.{s}");
            let mut b = AneVisionBlock { qkv: None, wo: None, ff_mlp: None };

            // Fused QKV [3*h, h] with bias [bq; bk; bv]
            let wq = read_f32(g, &n("attn_q.weight"))?;
            let wk = read_f32(g, &n("attn_k.weight"))?;
            let wv = read_f32(g, &n("attn_v.weight"))?;
            let mut w_qkv = Vec::with_capacity(3 * h * h);
            w_qkv.extend_from_slice(&wq);
            w_qkv.extend_from_slice(&wk);
            w_qkv.extend_from_slice(&wv);
            let mut b_qkv = Vec::with_capacity(3 * h);
            b_qkv.extend_from_slice(&blk.bq);
            b_qkv.extend_from_slice(&blk.bk);
            b_qkv.extend_from_slice(&blk.bv);
            if let Ok(hwx) = compile_weights_with_bias(
                chip,
                quant,
                chunk_m,
                h,
                3 * h,
                &w_qkv,
                Some(&b_qkv),
            ) {
                match AneLinear::load_hwx(
                    ctx,
                    &dev.path,
                    &hwx,
                    chunk_m,
                    h,
                    3 * h,
                    dmabuf_sync,
                ) {
                    Ok(lin) => {
                        b.qkv = Some(lin);
                        loaded_projs += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "ane_vision: stopped loading at block {i} (qkv): {e:#}"
                        );
                        stopped = true;
                    }
                }
            }

            if !stopped {
                let wo = read_f32(g, &n("attn_out.weight"))?;
                if let Ok(hwx) = compile_weights_with_bias(
                    chip,
                    quant,
                    chunk_m,
                    h,
                    h,
                    &wo,
                    Some(&blk.bo),
                ) {
                    match AneLinear::load_hwx(
                        ctx,
                        &dev.path,
                        &hwx,
                        chunk_m,
                        h,
                        h,
                        dmabuf_sync,
                    ) {
                        Ok(lin) => {
                            b.wo = Some(lin);
                            loaded_projs += 1;
                        }
                        Err(e) => {
                            eprintln!(
                                "ane_vision: stopped loading at block {i} (wo): {e:#}"
                            );
                            stopped = true;
                        }
                    }
                }
            }

            if !stopped {
                let up_w = read_f32(g, &n("ffn_up.weight"))?;
                let down_w = read_f32(g, &n("ffn_down.weight"))?;
                let fused = if !force_no_subgraph {
                    compile_gelu_mlp_weights(
                        chip,
                        quant,
                        chunk_m,
                        h,
                        ff,
                        h,
                        &up_w,
                        Some(&blk.ff_up_b),
                        &down_w,
                        Some(&blk.ff_down_b),
                    )
                    .ok()
                } else {
                    None
                };
                if let Some(mlp_hwx) = fused {
                    match AneLinear::load_hwx(
                        ctx,
                        &dev.path,
                        &mlp_hwx,
                        chunk_m,
                        h,
                        h,
                        dmabuf_sync,
                    ) {
                        Ok(mlp_lin) => {
                            b.ff_mlp = Some(AneGeluMlp::Fused(mlp_lin));
                            loaded_projs += 1;
                        }
                        Err(e) => {
                            eprintln!(
                                "ane_vision: block {i} fused ffn subgraph load failed ({e:#}); trying split fallback"
                            );
                        }
                    }
                }
                if b.ff_mlp.is_none()
                    && let (Ok(up_hwx), Ok(down_hwx)) = (
                        compile_weights_with_bias(
                            chip,
                            quant,
                            chunk_m,
                            h,
                            ff,
                            &up_w,
                            Some(&blk.ff_up_b),
                        ),
                        compile_weights_with_bias(
                            chip,
                            quant,
                            chunk_m,
                            ff,
                            h,
                            &down_w,
                            Some(&blk.ff_down_b),
                        ),
                    )
                {
                    match (
                        AneLinear::load_hwx(
                            ctx,
                            &dev.path,
                            &up_hwx,
                            chunk_m,
                            h,
                            ff,
                            dmabuf_sync,
                        ),
                        AneLinear::load_hwx(
                            ctx,
                            &dev.path,
                            &down_hwx,
                            chunk_m,
                            ff,
                            h,
                            dmabuf_sync,
                        ),
                    ) {
                        (Ok(up_lin), Ok(down_lin)) => {
                            b.ff_mlp =
                                Some(AneGeluMlp::Pair(up_lin, Box::new(down_lin)));
                            loaded_projs += 2;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            eprintln!(
                                "ane_vision: stopped loading at block {i} (ffn): {e:#}"
                            );
                            stopped = true;
                        }
                    }
                }
            }

            if b.qkv.is_some() || b.wo.is_some() || b.ff_mlp.is_some() {
                loaded_blocks += 1;
                ane_blocks[i] = Some(std::cell::RefCell::new(b));
            }
            if stopped {
                break;
            }
        }

        let mut projector = None;
        if !stopped {
            let mm1_w = read_f32(g, "mm.1.weight")
                .or_else(|_| read_f32(g, "mm.0.weight"))?;
            let mm2_w = read_f32(g, "mm.2.weight")?;
            let fused_proj = if !force_no_subgraph {
                compile_gelu_mlp_weights(
                    chip,
                    quant,
                    chunk_m,
                    merged_dim,
                    merged_dim,
                    proj_dim,
                    &mm1_w,
                    None,
                    &mm2_w,
                    None,
                )
                .ok()
            } else {
                None
            };
            if let Some(proj_hwx) = fused_proj {
                match AneLinear::load_hwx(
                    ctx,
                    &dev.path,
                    &proj_hwx,
                    chunk_m,
                    merged_dim,
                    proj_dim,
                    dmabuf_sync,
                ) {
                    Ok(proj_lin) => {
                        projector =
                            Some(std::cell::RefCell::new(AneGeluMlp::Fused(proj_lin)));
                        loaded_projs += 1;
                    }
                    Err(e) => {
                        eprintln!(
                            "ane_vision: fused projector subgraph load failed ({e:#}); trying split fallback"
                        );
                    }
                }
            }
            if projector.is_none()
                && let (Ok(mm1_hwx), Ok(mm2_hwx)) = (
                compile_weights_with_bias(
                    chip,
                    quant,
                    chunk_m,
                    merged_dim,
                    merged_dim,
                    &mm1_w,
                    None,
                ),
                compile_weights_with_bias(
                    chip,
                    quant,
                    chunk_m,
                    merged_dim,
                    proj_dim,
                    &mm2_w,
                    None,
                ),
            ) && let (Ok(mm1_lin), Ok(mm2_lin)) = (
                AneLinear::load_hwx(
                    ctx,
                    &dev.path,
                    &mm1_hwx,
                    chunk_m,
                    merged_dim,
                    merged_dim,
                    dmabuf_sync,
                ),
                AneLinear::load_hwx(
                    ctx,
                    &dev.path,
                    &mm2_hwx,
                    chunk_m,
                    merged_dim,
                    proj_dim,
                    dmabuf_sync,
                ),
            ) {
                let pair = AneGeluMlp::Pair(mm1_lin, Box::new(mm2_lin));
                projector = Some(std::cell::RefCell::new(pair));
                loaded_projs += 2;
            }
        }

        if loaded_projs == 0 {
            return Ok(None);
        }

        let mlp_non_vk = |m: &AneGeluMlp| match m {
            AneGeluMlp::Fused(lin) => lin.non_vulkan_resident_bytes(),
            AneGeluMlp::Pair(a, b) => {
                a.non_vulkan_resident_bytes() + b.non_vulkan_resident_bytes()
            }
        };
        let non_vulkan_bytes: usize = ane_blocks
            .iter()
            .filter_map(|b| b.as_ref())
            .map(|cell| {
                let blk = cell.borrow();
                blk.qkv.as_ref().map_or(0, AneLinear::non_vulkan_resident_bytes)
                    + blk.wo.as_ref().map_or(0, AneLinear::non_vulkan_resident_bytes)
                    + blk.ff_mlp.as_ref().map_or(0, mlp_non_vk)
            })
            .sum::<usize>()
            + projector.as_ref().map_or(0, |p| mlp_non_vk(&p.borrow()));

        let mode = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "ane_vision: loaded {loaded_blocks}/{} ViT blocks + projector={} ({loaded_projs} projs) \
             on {} ({}, {}, {mode}, chunk_m={chunk_m}, non_vk={:.0} MiB) in {:.2}s",
            cfg.n_layer,
            projector.is_some(),
            dev.path.display(),
            dev.chip_name(),
            quant.name(),
            non_vulkan_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );
        let auto_enabled = env_val.is_none() && auto_enable;
        Ok(Some(Self {
            chunk_m,
            non_vulkan_bytes,
            auto_enabled,
            blocks: ane_blocks,
            projector,
        }))
    }

    fn run_qkv(
        &self,
        ctx: &MetalContext,
        block_idx: usize,
        x: &[f32],
        rows: usize,
        h: usize,
    ) -> Result<Option<[Vec<f32>; 3]>> {
        let Some(cell) = self.blocks.get(block_idx).and_then(|o| o.as_ref()) else {
            return Ok(None);
        };
        let mut blk = cell.borrow_mut();
        let Some(qkv) = blk.qkv.as_mut() else {
            return Ok(None);
        };
        let mut q = vec![0.0f32; rows * h];
        let mut k = vec![0.0f32; rows * h];
        let mut v = vec![0.0f32; rows * h];
        let tx = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let tq = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let tk = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let tv = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let mut start = 0usize;
        while start < rows {
            let m = (rows - start).min(self.chunk_m);
            let tx_view = tx.view(0, &[m, h])?;
            tx_view.write_bytes(bytemuck::cast_slice(&x[start * h..(start + m) * h]))?;
            let pass = ctx.begin()?;
            pass.set_short();
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let next = qkv.run(
                ctx,
                pass,
                &mut ring,
                |c| {
                    let p = c.begin()?;
                    p.set_short();
                    Ok(p)
                },
                &tx_view,
                m,
                &[(&tq, 0, h), (&tk, h, h), (&tv, 2 * h, h)],
                |_| Ok(()),
            )?;
            ring.push(next.commit()?)?;
            ring.wait_all()?;
            let q_chunk = tq.to_f32()?;
            let k_chunk = tk.to_f32()?;
            let v_chunk = tv.to_f32()?;
            q[start * h..(start + m) * h].copy_from_slice(&q_chunk[..m * h]);
            k[start * h..(start + m) * h].copy_from_slice(&k_chunk[..m * h]);
            v[start * h..(start + m) * h].copy_from_slice(&v_chunk[..m * h]);
            start += m;
        }
        Ok(Some([q, k, v]))
    }

    fn run_wo(
        &self,
        ctx: &MetalContext,
        block_idx: usize,
        x: &[f32],
        rows: usize,
        h: usize,
    ) -> Result<Option<Vec<f32>>> {
        let Some(cell) = self.blocks.get(block_idx).and_then(|o| o.as_ref()) else {
            return Ok(None);
        };
        let mut blk = cell.borrow_mut();
        let Some(wo) = blk.wo.as_mut() else {
            return Ok(None);
        };
        let mut out = vec![0.0f32; rows * h];
        let tx = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let ty = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let mut start = 0usize;
        while start < rows {
            let m = (rows - start).min(self.chunk_m);
            let tx_view = tx.view(0, &[m, h])?;
            tx_view.write_bytes(bytemuck::cast_slice(&x[start * h..(start + m) * h]))?;
            let pass = ctx.begin()?;
            pass.set_short();
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let next = wo.run(
                ctx,
                pass,
                &mut ring,
                |c| {
                    let p = c.begin()?;
                    p.set_short();
                    Ok(p)
                },
                &tx_view,
                m,
                &[(&ty, 0, h)],
                |_| Ok(()),
            )?;
            ring.push(next.commit()?)?;
            ring.wait_all()?;
            let y_chunk = ty.to_f32()?;
            out[start * h..(start + m) * h].copy_from_slice(&y_chunk[..m * h]);
            start += m;
        }
        Ok(Some(out))
    }

    fn run_ff_mlp(
        &self,
        ctx: &MetalContext,
        block_idx: usize,
        x: &[f32],
        rows: usize,
        h: usize,
    ) -> Result<Option<Vec<f32>>> {
        let Some(cell) = self.blocks.get(block_idx).and_then(|o| o.as_ref()) else {
            return Ok(None);
        };
        let mut blk = cell.borrow_mut();
        let Some(mlp) = blk.ff_mlp.as_mut() else {
            return Ok(None);
        };
        let mut out = vec![0.0f32; rows * h];
        let tx = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let ty = Tensor::zeros(ctx, &[self.chunk_m, h], DType::F32)?;
        let mut start = 0usize;
        while start < rows {
            let m = (rows - start).min(self.chunk_m);
            let tx_view = tx.view(0, &[m, h])?;
            tx_view.write_bytes(bytemuck::cast_slice(&x[start * h..(start + m) * h]))?;
            let pass = ctx.begin()?;
            pass.set_short();
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let next = match mlp {
                AneGeluMlp::Fused(prog) => prog.run(
                    ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx_view,
                    m,
                    &[(&ty, 0, h)],
                    |_| Ok(()),
                )?,
                AneGeluMlp::Pair(ff_up, ff_down) => AneLinear::run_gelu_erf_pair(
                    ff_up,
                    ff_down,
                    ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx_view,
                    &ty,
                    m,
                )?,
            };
            ring.push(next.commit()?)?;
            ring.wait_all()?;
            let y_chunk = ty.to_f32()?;
            out[start * h..(start + m) * h].copy_from_slice(&y_chunk[..m * h]);
            start += m;
        }
        Ok(Some(out))
    }

    fn run_projector(
        &self,
        ctx: &MetalContext,
        merged: &[f32],
        n_merged: usize,
        merged_dim: usize,
        proj_dim: usize,
    ) -> Result<Option<Tensor>> {
        let Some(cell) = self.projector.as_ref() else {
            return Ok(None);
        };
        let mut mlp = cell.borrow_mut();
        if n_merged <= self.chunk_m {
            let tx = Tensor::from_f32(ctx, merged, &[n_merged, merged_dim])?;
            let ty = Tensor::zeros(ctx, &[n_merged, proj_dim], DType::F32)?;
            let pass = ctx.begin()?;
            pass.set_short();
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let next = match &mut *mlp {
                AneGeluMlp::Fused(prog) => prog.run(
                    ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx,
                    n_merged,
                    &[(&ty, 0, proj_dim)],
                    |_| Ok(()),
                )?,
                AneGeluMlp::Pair(mm1, mm2) => AneLinear::run_gelu_erf_pair(
                    mm1,
                    mm2,
                    ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx,
                    &ty,
                    n_merged,
                )?,
            };
            ring.push(next.commit()?)?;
            ring.wait_all()?;
            return Ok(Some(ty));
        }

        let mut out = vec![0.0f32; n_merged * proj_dim];
        let tx = Tensor::zeros(ctx, &[self.chunk_m, merged_dim], DType::F32)?;
        let ty = Tensor::zeros(ctx, &[self.chunk_m, proj_dim], DType::F32)?;
        let mut start = 0usize;
        while start < n_merged {
            let m = (n_merged - start).min(self.chunk_m);
            let tx_view = tx.view(0, &[m, merged_dim])?;
            tx_view.write_bytes(bytemuck::cast_slice(
                &merged[start * merged_dim..(start + m) * merged_dim],
            ))?;
            let pass = ctx.begin()?;
            pass.set_short();
            let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
            let next = match &mut *mlp {
                AneGeluMlp::Fused(prog) => prog.run(
                    ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx_view,
                    m,
                    &[(&ty, 0, proj_dim)],
                    |_| Ok(()),
                )?,
                AneGeluMlp::Pair(mm1, mm2) => AneLinear::run_gelu_erf_pair(
                    mm1,
                    mm2,
                    ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx_view,
                    &ty,
                    m,
                )?,
            };
            ring.push(next.commit()?)?;
            ring.wait_all()?;
            let y_chunk = ty.to_f32()?;
            out[start * proj_dim..(start + m) * proj_dim]
                .copy_from_slice(&y_chunk[..m * proj_dim]);
            start += m;
        }
        Ok(Some(Tensor::from_f32(ctx, &out, &[n_merged, proj_dim])?))
    }
}

pub struct Inkling2Vision {
    pub cfg: VisionConfig,
    pub bytes: usize,
    _mapped: Mapped,
    patch_embd: QWeight,
    pos_embd: Vec<f32>,       // [grid * grid, hidden]
    class_embd: Vec<f32>,     // [hidden]
    class_pos_embd: Vec<f32>, // [hidden]
    pre_ln_w: Vec<f32>,
    pre_ln_b: Vec<f32>,
    blocks: Vec<VitBlockW>,
    mm1: QWeight, // [4096, 4096]
    mm2: QWeight, // [4096, 2304]
    #[cfg(target_os = "linux")]
    ane: Option<AneVisionAccel>,
}

fn read_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info = g.tensor(name).with_context(|| format!("mmproj missing {name}"))?;
    let mut file = std::fs::File::open(&g.path)?;
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(info.offset))?;
    let mut raw = vec![0u8; info.bytes as usize];
    file.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; info.row_len() * info.rows()];
    crate::gguf::dequantize(info.ty, &raw, &mut out)?;
    Ok(out)
}

fn view_qw(mapped: &Mapped, name: &str) -> Result<QWeight> {
    let (buf, at, info) = mapped.get(name)?;
    // patch_embd is 4D [20, 20, 3, 1024] -> flatten to [1200, 1024]
    let total = info.dims.iter().product::<u64>() as usize;
    let rows = *info.dims.last().unwrap_or(&1) as usize;
    let cols = total / rows;
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
    let t = whole.view(*at, &[info.bytes as usize])?;
    QWeight::new(t, info.ty, cols, rows)
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().enumerate().map(|(i, &v)| (v - mean) * inv * w[i] + b[i]).collect()
}

fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun erf approximation (max error < 1.5e-7).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72
                + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let erf = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf)
}

impl Inkling2Vision {
    /// Kernel-side ANE memory held by this vision tower outside Vulkan's
    /// `current_allocated()`.
    pub fn ane_non_vulkan_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        {
            self.ane.as_ref().map_or(0, |a| a.non_vulkan_bytes)
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Returns whether ANE vision acceleration was auto-enabled (not forced via
    /// `LILY_ANE_VISION`) and is currently loaded.
    pub fn has_auto_ane(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.ane.as_ref().is_some_and(|a| a.auto_enabled)
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Drops loaded ANE vision programs so the tower runs on GPU instead.
    pub fn drop_ane(&mut self) {
        #[cfg(target_os = "linux")]
        {
            self.ane = None;
        }
    }

    pub fn load(ctx: &MetalContext, path: &Path, text_hidden: usize) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = VisionConfig::from_gguf(&g, text_hidden)?;
        let mapped = Mapped::map(ctx, &g)?;
        let patch_embd = view_qw(&mapped, "v.patch_embd.weight")?;
        let pos_embd = read_f32(&g, "v.position_embd.weight")?;
        let class_embd = read_f32(&g, "v.class_embd")?;
        let class_pos_embd = read_f32(&g, "v.class_position_embd.weight")?;
        let pre_ln_w = read_f32(&g, "v.pre_ln.weight")?;
        let pre_ln_b = read_f32(&g, "v.pre_ln.bias")?;
        let mm1 = view_qw(&mapped, "mm.1.weight")
            .or_else(|_| view_qw(&mapped, "mm.0.weight"))?;
        let mm2 = view_qw(&mapped, "mm.2.weight")?;

        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let n = |s: &str| format!("v.blk.{i}.{s}");
            blocks.push(VitBlockW {
                ln1_w: read_f32(&g, &n("ln1.weight"))?,
                ln1_b: read_f32(&g, &n("ln1.bias"))?,
                ln2_w: read_f32(&g, &n("ln2.weight"))?,
                ln2_b: read_f32(&g, &n("ln2.bias"))?,
                ls1: read_f32(&g, &n("ls1.weight"))?,
                ls2: read_f32(&g, &n("ls2.weight"))?,
                wq: view_qw(&mapped, &n("attn_q.weight"))?,
                bq: read_f32(&g, &n("attn_q.bias"))?,
                wk: view_qw(&mapped, &n("attn_k.weight"))?,
                bk: read_f32(&g, &n("attn_k.bias"))?,
                wv: view_qw(&mapped, &n("attn_v.weight"))?,
                bv: read_f32(&g, &n("attn_v.bias"))?,
                wo: view_qw(&mapped, &n("attn_out.weight"))?,
                bo: read_f32(&g, &n("attn_out.bias"))?,
                ff_up: view_qw(&mapped, &n("ffn_up.weight"))?,
                ff_up_b: read_f32(&g, &n("ffn_up.bias"))?,
                ff_down: view_qw(&mapped, &n("ffn_down.weight"))?,
                ff_down_b: read_f32(&g, &n("ffn_down.bias"))?,
            });
        }

        #[cfg(target_os = "linux")]
        let ane = match AneVisionAccel::maybe_load(ctx, &g, &cfg, &blocks) {
            Ok(ane) => ane,
            Err(e) => {
                eprintln!(
                    "ane_vision: initialization failed ({e:#}); falling back to GPU vision"
                );
                None
            }
        };

        Ok(Self {
            cfg,
            bytes: g.file_len as usize,
            _mapped: mapped,
            patch_embd,
            pos_embd,
            class_embd,
            class_pos_embd,
            pre_ln_w,
            pre_ln_b,
            blocks,
            mm1,
            mm2,
            #[cfg(target_os = "linux")]
            ane,
        })
    }

    fn gpu_linear(
        ctx: &MetalContext,
        w: &QWeight,
        x: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let tx = Tensor::from_f32(ctx, x, &[rows, w.cols])?;
        let ty = Tensor::zeros(ctx, &[rows, w.rows], DType::F32)?;
        let pass = ctx.begin()?;
        if rows <= crate::kernels::glm53::gemv_max_rows(w.ty) {
            crate::kernels::glm53::gemv(ctx, &pass, w, &tx, &ty, rows)?;
        } else {
            crate::kernels::glm53::gemm(ctx, &pass, w, &tx, &ty, rows)?;
        }
        pass.commit_wait()?;
        let mut out = ty.to_f32()?;
        if let Some(b) = bias {
            for r in 0..rows {
                for c in 0..w.rows {
                    out[r * w.rows + c] += b[c];
                }
            }
        }
        Ok(out)
    }

    /// Bilinearly resizes `[src_g, src_g, hidden]` position embeddings to `[grid_h, grid_w, hidden]`.
    fn resize_pos_embd(&self, grid_h: usize, grid_w: usize) -> Vec<f32> {
        let h = self.cfg.hidden;
        let src_g = self.cfg.image_size / self.cfg.patch_size;
        let mut out = vec![0.0f32; grid_h * grid_w * h];
        for y in 0..grid_h {
            let fy = ((y as f32 + 0.5) * (src_g as f32) / (grid_h as f32) - 0.5)
                .clamp(0.0, (src_g - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_g - 1);
            let wy = fy - y0 as f32;
            for x in 0..grid_w {
                let fx = ((x as f32 + 0.5) * (src_g as f32) / (grid_w as f32) - 0.5)
                    .clamp(0.0, (src_g - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_g - 1);
                let wx = fx - x0 as f32;
                let dst = (y * grid_w + x) * h;
                let p00 = (y0 * src_g + x0) * h;
                let p01 = (y0 * src_g + x1) * h;
                let p10 = (y1 * src_g + x0) * h;
                let p11 = (y1 * src_g + x1) * h;
                for c in 0..h {
                    let top = self.pos_embd[p00 + c] * (1.0 - wx)
                        + self.pos_embd[p01 + c] * wx;
                    let bot = self.pos_embd[p10 + c] * (1.0 - wx)
                        + self.pos_embd[p11 + c] * wx;
                    out[dst + c] = top * (1.0 - wy) + bot * wy;
                }
            }
        }
        out
    }

    /// Encodes preprocessed patches `[grid_h * grid_w, patch_dim]` (row-major) into
    /// `[grid_h * grid_w / 4, text_hidden]` f32 image embeddings.
    pub fn encode(
        &self,
        ctx: &MetalContext,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Tensor> {
        let m = self.cfg.merge_size;
        ensure!(
            grid_h.is_multiple_of(m) && grid_w.is_multiple_of(m),
            "vision grid {grid_h}x{grid_w} must be multiples of merge_size={m}"
        );
        let n_patches = grid_h * grid_w;
        let h = self.cfg.hidden;
        let patch_out =
            Self::gpu_linear(ctx, &self.patch_embd, patches, None, n_patches)?;
        let pos_emb = self.resize_pos_embd(grid_h, grid_w);

        let n_pos = n_patches + 1;
        let mut cur = vec![0.0f32; n_pos * h];
        // Prepend CLS token.
        for (c, value) in cur[..h].iter_mut().enumerate() {
            *value = self.class_embd[c] + self.class_pos_embd[c];
        }
        for i in 0..n_patches * h {
            cur[h + i] = patch_out[i] + pos_emb[i];
        }
        // Pre-LN.
        for p in 0..n_pos {
            let nr = layer_norm(
                &cur[p * h..(p + 1) * h],
                &self.pre_ln_w,
                &self.pre_ln_b,
                self.cfg.ln_eps,
            );
            cur[p * h..(p + 1) * h].copy_from_slice(&nr);
        }

        // 2D RoPE coordinates (CLS at (0, 0), patch (y, x) at (y + 1, x + 1)).
        let mut pos_h = Vec::with_capacity(n_pos);
        let mut pos_w = Vec::with_capacity(n_pos);
        pos_h.push(0usize);
        pos_w.push(0usize);
        for y in 0..grid_h {
            for x in 0..grid_w {
                pos_h.push(y + 1);
                pos_w.push(x + 1);
            }
        }

        let nh = self.cfg.n_head;
        let hd = self.cfg.head_dim;
        let quarter = hd / 4;
        let scale = 1.0 / (hd as f32).sqrt();
        let apply_rope_2d = |x: &mut [f32]| {
            for p in 0..n_pos {
                let ph = pos_h[p] as f32;
                let pw = pos_w[p] as f32;
                for head in 0..nh {
                    let base = (p * nh + head) * hd;
                    for i in 0..quarter {
                        let freq =
                            1.0 / self.cfg.rope_theta.powf((4 * i) as f32 / hd as f32);
                        let (sh, ch) = (ph * freq).sin_cos();
                        let (sw, cw) = (pw * freq).sin_cos();
                        let x0 = x[base + i];
                        let x1 = x[base + quarter + i];
                        x[base + i] = x0 * ch - x1 * sh;
                        x[base + quarter + i] = x0 * sh + x1 * ch;
                        let y0 = x[base + 2 * quarter + i];
                        let y1 = x[base + 3 * quarter + i];
                        x[base + 2 * quarter + i] = y0 * cw - y1 * sw;
                        x[base + 3 * quarter + i] = y0 * sw + y1 * cw;
                    }
                }
            }
        };

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let _ = blk_idx;
            let mut n1 = vec![0.0f32; n_pos * h];
            for p in 0..n_pos {
                let nr = layer_norm(
                    &cur[p * h..(p + 1) * h],
                    &blk.ln1_w,
                    &blk.ln1_b,
                    self.cfg.ln_eps,
                );
                n1[p * h..(p + 1) * h].copy_from_slice(&nr);
            }
            #[cfg(target_os = "linux")]
            let ane_qkv = match &self.ane {
                Some(ane) => ane.run_qkv(ctx, blk_idx, &n1, n_pos, h)?,
                None => None,
            };
            #[cfg(not(target_os = "linux"))]
            let ane_qkv: Option<[Vec<f32>; 3]> = None;

            let [mut q, mut k, v] = match ane_qkv {
                Some(qkv) => qkv,
                None => [
                    Self::gpu_linear(ctx, &blk.wq, &n1, Some(&blk.bq), n_pos)?,
                    Self::gpu_linear(ctx, &blk.wk, &n1, Some(&blk.bk), n_pos)?,
                    Self::gpu_linear(ctx, &blk.wv, &n1, Some(&blk.bv), n_pos)?,
                ],
            };
            apply_rope_2d(&mut q);
            apply_rope_2d(&mut k);

            let mut attn = vec![0.0f32; n_pos * h];
            for p in 0..n_pos {
                for head in 0..nh {
                    let qv = &q[(p * nh + head) * hd..(p * nh + head + 1) * hd];
                    let mut scores = vec![0.0f32; n_pos];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..n_pos {
                        let kv = &k[(j * nh + head) * hd..(j * nh + head + 1) * hd];
                        let s = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum::<f32>()
                            * scale;
                        scores[j] = s;
                        mx = mx.max(s);
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        denom += *s;
                    }
                    let dst = &mut attn[(p * nh + head) * hd..(p * nh + head + 1) * hd];
                    for (j, &sc) in scores.iter().enumerate() {
                        let w = sc / denom;
                        let vv = &v[(j * nh + head) * hd..(j * nh + head + 1) * hd];
                        for (o, &vi) in dst.iter_mut().zip(vv) {
                            *o += w * vi;
                        }
                    }
                }
            }
            #[cfg(target_os = "linux")]
            let ane_wo = match &self.ane {
                Some(ane) => ane.run_wo(ctx, blk_idx, &attn, n_pos, h)?,
                None => None,
            };
            #[cfg(not(target_os = "linux"))]
            let ane_wo: Option<Vec<f32>> = None;
            let out_proj = match ane_wo {
                Some(o) => o,
                None => Self::gpu_linear(ctx, &blk.wo, &attn, Some(&blk.bo), n_pos)?,
            };
            for p in 0..n_pos {
                for c in 0..h {
                    cur[p * h + c] += out_proj[p * h + c] * blk.ls1[c];
                }
            }

            let mut n2 = vec![0.0f32; n_pos * h];
            for p in 0..n_pos {
                let nr = layer_norm(
                    &cur[p * h..(p + 1) * h],
                    &blk.ln2_w,
                    &blk.ln2_b,
                    self.cfg.ln_eps,
                );
                n2[p * h..(p + 1) * h].copy_from_slice(&nr);
            }
            #[cfg(target_os = "linux")]
            let ane_ff = match &self.ane {
                Some(ane) => ane.run_ff_mlp(ctx, blk_idx, &n2, n_pos, h)?,
                None => None,
            };
            #[cfg(not(target_os = "linux"))]
            let ane_ff: Option<Vec<f32>> = None;
            let down = match ane_ff {
                Some(d) => d,
                None => {
                    let mut up = Self::gpu_linear(
                        ctx,
                        &blk.ff_up,
                        &n2,
                        Some(&blk.ff_up_b),
                        n_pos,
                    )?;
                    for v in &mut up {
                        *v = gelu_erf(*v);
                    }
                    Self::gpu_linear(
                        ctx,
                        &blk.ff_down,
                        &up,
                        Some(&blk.ff_down_b),
                        n_pos,
                    )?
                }
            };
            for p in 0..n_pos {
                for c in 0..h {
                    cur[p * h + c] += down[p * h + c] * blk.ls2[c];
                }
            }
        }

        // Drop CLS token and perform 2x2 spatial patch merge.
        let mh = grid_h / m;
        let mw = grid_w / m;
        let n_merged = mh * mw;
        let merged_dim = h * m * m;
        let mut merged = vec![0.0f32; n_merged * merged_dim];
        for by in 0..mh {
            for bx in 0..mw {
                let dst_base = (by * mw + bx) * merged_dim;
                let mut k = 0;
                for dy in 0..m {
                    for dx in 0..m {
                        let src_idx = 1 + (by * m + dy) * grid_w + (bx * m + dx);
                        merged[dst_base + k * h..dst_base + (k + 1) * h]
                            .copy_from_slice(&cur[src_idx * h..(src_idx + 1) * h]);
                        k += 1;
                    }
                }
            }
        }

        #[cfg(target_os = "linux")]
        if let Some(ane) = &self.ane
            && let Some(proj_tensor) =
                ane.run_projector(ctx, &merged, n_merged, merged_dim, self.cfg.proj_dim)?
        {
            return Ok(proj_tensor);
        }

        let mut h1 = Self::gpu_linear(ctx, &self.mm1, &merged, None, n_merged)?;
        for v in &mut h1 {
            *v = gelu_erf(*v);
        }
        let proj = Self::gpu_linear(ctx, &self.mm2, &h1, None, n_merged)?;
        Tensor::from_f32(ctx, &proj, &[n_merged, self.cfg.proj_dim])
    }
}
