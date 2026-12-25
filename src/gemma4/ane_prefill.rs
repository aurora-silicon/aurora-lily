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
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};

use super::config::Config;
use crate::ane_ffn::calibration::{SplitPolicy, token_split_ane_rows};
use crate::ane_ffn::load::{
    PrefillSetup, ProgramLoader, ProgramShape, dequant_qweight_f32,
};
use crate::ane_ffn::projection::{
    ProjectionOutput, ProjectionPlan, attention_ane_rows_with_policy,
};
use crate::ane_ffn::{
    AneKickHandle, AneLinear, AneQuant, DEFAULT_MIN_ROWS, PendingRing,
    compile_geglu_ffn_weights, compile_weights_with_bias,
};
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

/// Borrowed per-layer dense projection weights needed to compile Gemma 4 ANE
/// prefill programs.
pub(crate) struct Gemma4AneLayerWeights<'a> {
    pub q: &'a crate::kernels::glm53::QWeight,
    pub k: Option<&'a crate::kernels::glm53::QWeight>,
    pub v: Option<&'a crate::kernels::glm53::QWeight>,
    pub o: &'a crate::kernels::glm53::QWeight,
    pub gate: &'a crate::kernels::glm53::QWeight,
    pub up: &'a crate::kernels::glm53::QWeight,
    pub down: &'a crate::kernels::glm53::QWeight,
}

/// Per-layer ANE programs for Gemma 4 prefill.
pub struct Gemma4AnePrefill {
    pub chunk_m: usize,
    pub o_chunk_m: usize,
    pub min_rows: usize,
    pub quant: AneQuant,
    pub split_policy: SplitPolicy,
    pub default_ane_share: f64,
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
    pub(crate) fn maybe_load_from(
        ctx: &MetalContext,
        cfg: &Config,
        model_layers: &[Gemma4AneLayerWeights<'_>],
        max_ane_bytes: Option<u64>,
    ) -> Result<Option<Self>> {
        let n_layer = cfg.n_layer.min(model_layers.len());
        let Some(setup) =
            PrefillSetup::probe(ctx, "gemma4", AneQuant::Int8, n_layer, max_ane_bytes)
        else {
            return Ok(None);
        };
        let dev = &setup.dev;
        let quant = setup.quant;
        let dmabuf_sync = setup.dmabuf_sync;
        let max_ane_bytes = setup.max_ane_bytes;
        let max_layers = setup.max_layers;
        let explicit_chunk_m = setup.explicit_chunk_m;
        let enable_mixer = setup.enable_mixer;
        let enable_dense = setup.enable_shared;
        if !enable_mixer && !enable_dense {
            return Ok(None);
        }

        let chunk_m = explicit_chunk_m.unwrap_or(GEMMA4_ANE_DEFAULT_CHUNK_M);
        let o_chunk_m = if explicit_chunk_m.is_some() || !dmabuf_sync {
            chunk_m
        } else {
            GEMMA4_ANE_DEFAULT_O_CHUNK_M
        };
        let min_rows = setup.min_rows.unwrap_or(DEFAULT_MIN_ROWS);

        let t0 = Instant::now();
        let chip = dev.chip_family;
        let h = cfg.hidden;

        let mut layers: Vec<Option<Gemma4AneLayer>> =
            (0..n_layer).map(|_| None).collect();
        let mut loader = ProgramLoader::new(ctx, &setup);
        let mut dense_loaded = 0usize;
        let mut mixer_layers_loaded = 0usize;
        let mut mixer_projs_loaded = 0usize;

        // Pass 1: Dense Shared GeGLU MLP (`dense_ffn`). On 26B-A4B MoE this
        // overlaps 100% concurrently with GPU router + SSD expert streaming +
        // routed MoE, giving the highest speedup per byte of ANE RAM.
        if enable_dense {
            for (il, lw) in model_layers.iter().enumerate().take(max_layers) {
                if loader.stopped {
                    break;
                }
                // E2B's layers differ in width (Config::ff).
                let ff = cfg.ff_of(il);
                let dense = ProgramShape::gated(chunk_m, h, ff);
                if !loader.budget.fits(dense.peak(quant, true)) {
                    if let Some(cap) = max_ane_bytes
                        && loader.budget.resident_bytes > 0
                    {
                        eprintln!(
                            "gemma4 ane: reached total ANE budget ({:.0} MiB) before layer {il} (dense_ffn); remaining stay on GPU",
                            cap as f64 / (1u64 << 20) as f64,
                        );
                    }
                    loader.stopped = true;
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
                    dequant_qweight_f32(lw.gate),
                    dequant_qweight_f32(lw.up),
                    dequant_qweight_f32(lw.down),
                ) else {
                    continue;
                };
                match compile_geglu_ffn_weights(
                    chip, quant, chunk_m, h, ff, &wg, &wu, &wd,
                ) {
                    Ok(hwx) => {
                        if let Some(lin) = loader.load(hwx, dense, il, "dense_ffn") {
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
        if enable_mixer && !loader.stopped {
            for (il, lw) in model_layers.iter().enumerate().take(max_layers) {
                if loader.stopped {
                    break;
                }
                let qw = lw.q.rows;
                let fuse_k = lw.v.is_some() && lw.k.is_some();
                let qk_out = if fuse_k { qw + lw.k.map_or(0, |k| k.rows) } else { qw };
                let qk = ProgramShape::linear(chunk_m, h, qk_out);
                let mut qk_lin = None;
                if lw.q.cols == h {
                    if !loader.budget.fits(qk.peak(quant, true)) {
                        loader.stopped = true;
                    } else if let Ok(mut w_qk) = dequant_qweight_f32(lw.q) {
                        let ok_k = if fuse_k {
                            if let Some(kw) = lw.k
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
                            qk_lin = loader.load(hwx, qk, il, "attn_qk");
                        }
                    }
                }

                let mut o_lin = None;
                if !loader.stopped && lw.o.cols == qw && lw.o.rows == h {
                    let o = ProgramShape::linear(o_chunk_m, qw, h);
                    if !loader.budget.fits(o.peak(quant, true)) {
                        loader.stopped = true;
                    } else if let Ok(w_o) = dequant_qweight_f32(lw.o)
                        && let Ok(hwx) = compile_weights_with_bias(
                            chip, quant, o_chunk_m, qw, h, &w_o, None,
                        )
                    {
                        o_lin = loader.load(hwx, o, il, "attn_o");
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

        let budget = loader.budget;
        let mode = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "gemma4 ane: loaded {dense_loaded}/{n_layer} dense GeGLU subgraphs + \
             {mixer_layers_loaded}/{n_layer} attn layers ({mixer_projs_loaded} projs) \
             on {} ({}, {}, {mode}, chunk_m={chunk_m}/{o_chunk_m}, min_rows={min_rows}, \
             hwx={:.0} MiB, surfaces={:.0} MiB, non_vk={:.0} MiB) in {:.2}s",
            dev.path.display(),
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
            split_policy: setup.split_policy,
            default_ane_share: setup.default_token_ane_share,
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
        pass: ComputePass<'a>,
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
        let output = if fused_k {
            let k_dst = k_out.ok_or_else(|| anyhow!("fused attn_qk requires k_out"))?;
            ProjectionOutput::F32Pair((q_out, qw), (k_dst, kw))
        } else {
            ProjectionOutput::F32(q_out, qw)
        };
        proj.run_projection(
            ctx,
            pass,
            ring,
            begin_pass,
            input,
            output,
            ProjectionPlan::all(0..m, self.chunk_m),
            |p, sub| while_ane_runs(p, sub.index, sub.count),
        )
    }

    /// Runs `attn_o` (`[m, qw] -> [m, H]`) split ~75% ANE / ~25% GPU by rows
    /// when `dmabuf_sync` is active and `m >= 128`, running the GPU tail slice
    /// concurrently inside `while_ane_runs`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_o<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
        gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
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
        let m_ane = attention_ane_rows_with_policy(
            self.dmabuf_sync,
            self.split_policy,
            self.default_ane_share,
            self.o_chunk_m,
            m,
        );
        proj.run_projection_token_split(
            ctx,
            pass,
            ring,
            begin_pass,
            input,
            ProjectionOutput::F32(output, proj.out_channels()),
            0..m_ane,
            m,
            self.o_chunk_m,
            32,
            gpu_row_slice,
        )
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
        let (next, handle) =
            proj.kick_f32(ctx, pass, ring, begin_pass, &in_view, cm)?;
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

    /// Runs the dense GeGLU MLP over `start_row..total_m`. Start at zero
    /// for a synchronous projection or after the overlapped first launch.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_ffn_tail<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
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
        proj.run_projection(
            ctx,
            pass,
            ring,
            begin_pass,
            input,
            ProjectionOutput::F32(output, proj.out_channels()),
            ProjectionPlan::all(start_row..total_m, self.chunk_m),
            |_, _| Ok(()),
        )
    }

    /// Runs layer `il`'s dense GeGLU MLP synchronously on ANE (used on dense
    /// Gemma 4 E2B / E4B / 31B layers that have no parallel routed MoE).
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_ffn<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Gemma4 ANE run_dense_ffn called with m == 0");
        self.run_dense_ffn_tail(ctx, pass, ring, begin_pass, il, input, output, 0, m)
    }

    /// Runs the dense GeGLU MLP over `start_row..total_m` split simultaneously
    /// across ANE (`start_row..ane_end`) and GPU (`ane_end..total_m`) via
    /// `dma-buf` + `SYNC_FD`, honoring `LILY_ANE_GPU_SPLIT` and per-chip
    /// `default_ane_share`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_ffn_tail_split<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        start_row: usize,
        total_m: usize,
        gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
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
        let rem = total_m - start_row;
        let ane_rem = token_split_ane_rows(
            self.dmabuf_sync,
            self.split_policy,
            self.default_ane_share,
            self.chunk_m,
            32,
            128,
            rem,
        );
        proj.run_projection_token_split(
            ctx,
            pass,
            ring,
            begin_pass,
            input,
            ProjectionOutput::F32(output, proj.out_channels()),
            start_row..start_row + ane_rem,
            total_m,
            self.chunk_m,
            32,
            gpu_row_slice,
        )
    }

    /// Runs layer `il`'s dense GeGLU MLP over `0..m` split simultaneously
    /// across ANE `[0..split)` and GPU `[split..m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_ffn_split<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
        gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Gemma4 ANE run_dense_ffn_split called with m == 0");
        self.run_dense_ffn_tail_split(
            ctx,
            pass,
            ring,
            begin_pass,
            il,
            input,
            output,
            0,
            m,
            gpu_row_slice,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/gemma4_ane_prefill.rs"]
mod tests;
