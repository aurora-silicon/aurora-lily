//! GDP has four large projections of the same normalized input. One ANE
//! program can produce all four while Borealis evaluates the shortcut MoE.
//! Keep the BF16 tensors for decode, verification and short prompt tails.

use super::*;
use crate::{
    ane::{DRM_ANE_ABI_V3, DRM_ANE_CHIP_H17, probe_devices},
    ane_ffn::{
        AneQuant, estimate_linear_resident_bytes, group::ProjectionGroup,
        resolve_prefill_config_with_default,
    },
    ane_hwx::{AneTarget, Fp16Projection},
};
use anyhow::Context;
use half::f16;
use rayon::prelude::*;
use std::{cell::RefCell, time::Instant};

pub(super) const MAX_ROWS: usize = 1024;
pub(super) const SCORE_ROWS: usize = 32;
pub(super) const SPLIT_WORDS: usize = 10 * 4096;
const INPUT: usize = 3072;
pub(super) const GDP_WIDTHS: [usize; 4] = [3072, 9216, 4608, 1536];
const OUTPUT: usize = GDP_WIDTHS[0] + GDP_WIDTHS[1] + GDP_WIDTHS[2] + GDP_WIDTHS[3];

pub(super) struct Prefill {
    pub layers: Vec<Option<RefCell<ProjectionGroup>>>,
    pub min_rows: usize,
    pub driver_key: String,
    pub non_vulkan: usize,
    pub cache_tag: String,
}

impl Prefill {
    pub(super) fn quarantine(&self) {
        for layer in self.layers.iter().flatten() {
            layer.borrow().quarantine();
        }
    }
}

pub(super) fn extra_scratch(rows: usize) -> u64 {
    // At full width the split buffer covers the entire score window.
    // The remaining row-scaled tensors including split and MTP need
    // 555 KiB/row. Round up and count all rows, including the first eight.
    // Without matrix support the scores replace the larger split buffer.
    if rows * SPLIT_WORDS >= SCORE_ROWS * CONTEXT {
        return rows as u64 * (576 << 10);
    }
    // Keep the original separate score reservation for narrower graphs.
    (rows.saturating_sub(ROWS) as u64 * (640 << 10))
        + (rows.min(SCORE_ROWS).saturating_sub(ROWS) * CONTEXT * 4) as u64
}

fn number(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.parse().ok()
}

pub(super) fn matrix_enabled(units: bool, setting: Option<&str>) -> bool {
    units && setting.is_none_or(|v| crate::ane_ffn::parse_bool_env(v) == Some(true))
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

// ANE programs always execute their compiled width, even for a short
// tail. At 1,024 rows the GPU alone wins below half a chunk. Only the
// wide matrix path has been checked with more than eight late layers.
// See docs/mistral5.md for the timing and sparse-boundary comparisons.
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
    let gpu = gpu_width(wide, spare, number("LILY_PREFILL_CHUNK"));
    // Only try automatic offload with the wide graph. An explicit FP16
    // request can still run independently with the float projections.
    let env = std::env::var("LILY_ANE_PREFILL").ok();
    let Some(cfg) = resolve_prefill_config_with_default(
        env.as_deref(),
        None,
        wide && gpu >= 32,
        AneQuant::Fp16,
    ) else {
        return (gpu, None);
    };
    let rows = number("LILY_ANE_PREFILL_M").unwrap_or(if wide { gpu } else { 128 });
    let (default_min, max_layers) = defaults(wide, rows);
    let min_rows = number("LILY_ANE_PREFILL_MIN_ROWS").unwrap_or(default_min);
    let cap = number("LILY_ANE_PREFILL_LAYERS").unwrap_or(max_layers).min(max_layers);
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
    let ram = crate::engine::memory::available_memory()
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
    // H17 drivers advertising extended LOAD may still impose a smaller
    // limit. The loader checks the actual caps before submitting the HWX.
    let mut multi = dev.chip_family == DRM_ANE_CHIP_H17
        && dev.drm_minor >= 3
        && std::env::var("LILY_NANO_ANE_MULTI_OUTPUT").as_deref() == Ok("1");
    let quant = AneQuant::Fp16;
    let estimate = estimate_linear_resident_bytes(quant, INPUT, OUTPUT, rows);
    let mut layers: Vec<_> = (0..w.blocks.len()).map(|_| None).collect();
    let mut n = 0;
    let surfaces = (crate::ane_hwx::surface_alloc_bytes(INPUT, rows)
        + crate::ane_hwx::surface_alloc_bytes(OUTPUT, rows)) as u64;
    let mut non_vulkan = 0;
    // Start at the output end. Early projection rounding can change many
    // subsequent router decisions. Only routed layers have independent
    // GPU work to hide the ANE execution behind.
    for (slot, b) in layers.iter_mut().zip(&w.blocks).rev() {
        if b.ffn.as_ref().is_none_or(|f| f.routed.is_none()) {
            continue;
        }
        let Some(Attention { proj, mixer: Mixer::Gdp(gdp), .. }) = &b.attention else {
            continue;
        };
        // Leave room for the transient F32 conversion and HWX compiler.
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
                    // A later allocation failure must not mix layouts under
                    // a cache tag that describes a single projection plan.
                    eprintln!("Nano ANE: stopping at {n} multi-output layers ({e:#})");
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
