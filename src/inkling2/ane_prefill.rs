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
use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use rayon::prelude::*;

use super::config::Config;
use crate::ane_ffn::calibration::SplitPolicy;
use crate::ane_ffn::load::{
    PrefillSetup, ProgramLoader, ProgramShape, dequant_qweight_f32,
};
use crate::ane_ffn::projection::{
    ProjectionOutput, ProjectionPlan, attention_ane_rows_with_policy,
};
use crate::ane_ffn::{
    AneLinear, AneQuant, DEFAULT_MIN_ROWS, PendingRing, compile_weights_with_bias,
};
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

/// Borrowed dense attention projections for one physical layer so standalone
/// executors (e.g. `graph_ir::inkling2_exec`) can load ANE prefill programs
/// without depending on `Inkling2Model`'s private `LayerW`.
pub(crate) struct Inkling2AneLayerWeights<'a> {
    pub(crate) wq: &'a QWeight,
    pub(crate) attn_gate: &'a QWeight,
    pub(crate) wo: &'a QWeight,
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
    pub split_policy: SplitPolicy,
    pub default_ane_share: f64,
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
    /// Loads ANE attention prefill projections from borrowed per-layer weights
    /// without depending on the removed native `Inkling2Model`.
    pub(crate) fn maybe_load_weights(
        ctx: &MetalContext,
        cfg: &Config,
        model_layers: &[Inkling2AneLayerWeights<'_>],
        max_ane_bytes: Option<u64>,
    ) -> Result<Option<Self>> {
        let n_phys = cfg.n_phys.min(model_layers.len());
        let Some(setup) =
            PrefillSetup::probe(ctx, "inkling2", AneQuant::Int8, n_phys, max_ane_bytes)
        else {
            return Ok(None);
        };
        let dev = &setup.dev;
        let quant = setup.quant;
        let dmabuf_sync = setup.dmabuf_sync;
        let max_ane_bytes = setup.max_ane_bytes;
        let max_layers = setup.max_layers;
        let explicit_chunk_m = setup.explicit_chunk_m;
        if !setup.enable_mixer {
            return Ok(None);
        }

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
        let min_rows = setup.min_rows.unwrap_or(DEFAULT_MIN_ROWS);

        let t0 = Instant::now();
        let chip = dev.chip_family;
        let h = cfg.hidden;

        let mut layers: Vec<Option<RefCell<Inkling2AneLayer>>> =
            (0..n_phys).map(|_| None).collect();
        let mut loader = ProgramLoader::new(ctx, &setup);
        let mut loaded_layers = 0usize;
        let mut loaded_projs = 0usize;

        // Under a memory cap, compile one physical layer at a time so peak
        // transient f32 dequant + HWX compiler buffers stay ~85 MiB instead of
        // ~400-600 MiB on 16 GB devices.
        let batch_layers = loader.budget.compile_batch_size(COMPILE_BATCH_LAYERS);
        for batch_start in (0..max_layers).step_by(batch_layers) {
            if loader.stopped {
                break;
            }
            let first_qw = cfg.n_head[batch_start] * cfg.head_dim;
            let first_peak =
                ProgramShape::linear(chunk_m, h, 2 * first_qw).peak(quant, true);
            if let Some(cap) = max_ane_bytes
                && !loader.budget.fits(first_peak)
            {
                if loader.budget.resident_bytes > 0 {
                    eprintln!(
                        "inkling2 ane: reached total ANE budget ({:.0} MiB) before physical layer {batch_start}; remaining layers stay on GPU",
                        cap as f64 / (1u64 << 20) as f64
                    );
                }
                break;
            }

            let batch_end = (batch_start + batch_layers).min(max_layers);
            let raw_batch: Vec<RawLayerWeights> = (batch_start..batch_end)
                .map(|ip| {
                    let lw = &model_layers[ip];
                    let q_w = lw.wq.rows;
                    let q_gate = if lw.wq.cols == h
                        && lw.attn_gate.cols == h
                        && lw.attn_gate.rows == q_w
                    {
                        match (
                            dequant_qweight_f32(lw.wq),
                            dequant_qweight_f32(lw.attn_gate),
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
                        match dequant_qweight_f32(lw.wo) {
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
                if loader.stopped {
                    break;
                }
                let mut load = |(hwx, in_c, out_c), cm, label| {
                    loader.load(
                        hwx,
                        ProgramShape::linear(cm, in_c, out_c),
                        item.ip,
                        label,
                    )
                };
                let q_gate = item.q_gate.and_then(|spec| load(spec, chunk_m, "q_gate"));
                let wo = item.wo.and_then(|spec| load(spec, wo_chunk_m, "wo"));
                loaded_projs +=
                    usize::from(q_gate.is_some()) + usize::from(wo.is_some());
                let l = Inkling2AneLayer { q_gate, wo };
                if l.q_gate.is_some() || l.wo.is_some() {
                    loaded_layers += 1;
                    layers[item.ip] = Some(RefCell::new(l));
                }
            }
        }

        if loaded_projs == 0 {
            return Ok(None);
        }
        let budget = loader.budget;
        let mode = if dmabuf_sync { "dmabuf+sync_fd" } else { "mmap-in-place" };
        eprintln!(
            "inkling2 ane: loaded {loaded_layers}/{n_phys} physical layers ({loaded_projs} projs, reused across {} visits) on {} ({}, {}, {mode}, chunk_m={chunk_m}/{wo_chunk_m}, min_rows={min_rows}, hwx={:.0} MiB, surfaces={:.0} MiB, non_vk={:.0} MiB) in {:.2}s",
            cfg.n_visits,
            dev.path.display(),
            dev.chip_name(),
            quant.name(),
            budget.hwx_bytes as f64 / (1u64 << 20) as f64,
            budget.surface_bytes as f64 / (1u64 << 20) as f64,
            budget.non_vulkan_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64(),
        );
        Ok(Some(Self {
            chunk_m,
            wo_chunk_m,
            min_rows,
            quant,
            split_policy: setup.split_policy,
            default_ane_share: setup.default_token_ane_share,
            dmabuf_sync,
            surface_bytes: budget.surface_bytes,
            non_vulkan_bytes: budget.non_vulkan_bytes,
            total_resident_bytes: budget.resident_bytes,
            layers,
        }))
    }

    pub fn has_q_gate(&self, ip: usize) -> bool {
        self.layers.get(ip).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().q_gate.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_wo(&self, ip: usize) -> bool {
        self.layers
            .get(ip)
            .and_then(|o| o.as_ref())
            .is_some_and(|c| c.borrow().wo.as_ref().is_some_and(AneLinear::is_healthy))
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
        pass: ComputePass<'a>,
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
        let cell =
            self.layers.get(ip).and_then(|o| o.as_ref()).ok_or_else(|| {
                anyhow!("physical layer {ip} has no Inkling2 ANE layer")
            })?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .q_gate
            .as_mut()
            .ok_or_else(|| anyhow!("physical layer {ip} has no ANE q_gate"))?;
        let q_w = proj.out_channels() / 2;
        proj.run_projection(
            ctx,
            pass,
            ring,
            begin_pass,
            inp_q,
            ProjectionOutput::F32Pair((q_out, q_w), (gate_out, q_w)),
            ProjectionPlan::all(0..m, self.chunk_m),
            |p, sub| while_ane_runs(p, sub.index, sub.count),
        )
    }

    /// Runs `wo` (`[m, q_w] -> [m, H]`) split ~75% ANE / ~25% GPU by rows when
    /// `dmabuf_sync` is active and `m >= 128`, running the GPU tail slice
    /// concurrently inside `while_ane_runs`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wo<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        ip: usize,
        input: &Tensor,
        output: &Tensor,
        m: usize,
        gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "Inkling2 ANE wo called with m == 0");
        let cell =
            self.layers.get(ip).and_then(|o| o.as_ref()).ok_or_else(|| {
                anyhow!("physical layer {ip} has no Inkling2 ANE layer")
            })?;
        let mut layer = cell.borrow_mut();
        let proj = layer
            .wo
            .as_mut()
            .ok_or_else(|| anyhow!("physical layer {ip} has no ANE wo"))?;
        let m_ane = attention_ane_rows_with_policy(
            self.dmabuf_sync,
            self.split_policy,
            self.default_ane_share,
            self.wo_chunk_m,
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
            self.wo_chunk_m,
            32,
            gpu_row_slice,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::ane_ffn::calibration::SplitPolicy;
    use crate::ane_ffn::projection::{
        attention_ane_rows as wo_ane_rows_for, attention_ane_rows_with_policy,
    };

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

        // Policy overrides: GpuOnly -> 0, FullAne -> m, Explicit(0.5) -> 50/50.
        assert_eq!(
            attention_ane_rows_with_policy(true, SplitPolicy::GpuOnly, 0.75, 768, 1024),
            0
        );
        assert_eq!(
            attention_ane_rows_with_policy(true, SplitPolicy::FullAne, 0.75, 768, 1024),
            1024
        );
        assert_eq!(
            attention_ane_rows_with_policy(
                true,
                SplitPolicy::Explicit(0.5),
                0.75,
                512,
                1024
            ),
            512
        );
    }
}
