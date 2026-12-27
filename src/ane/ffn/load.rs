//! Discovery and memory admission for dense prefill projections. Models
//! choose program order, chunk widths, and which roles share surfaces.

use anyhow::{Result, anyhow, ensure};

use super::calibration::{
    SplitPolicy, default_token_split_ane_share, gpu_split_policy_from_env,
};
use super::{
    AneLinear, AneQuant, AneSharedSurfacePair, estimate_gated_ffn_resident_bytes_for,
    estimate_linear_resident_bytes_for, h16_load_transient_hwx_bytes, parse_bool_env,
    parse_prefill_env_with_default, resolve_prefill_config_with_default,
};
use crate::ane::{AneDeviceInfo, DRM_ANE_ABI_V3, probe_devices};
use crate::ane_hwx::AneTarget;
use crate::kernels::glm53::QWeight;
use crate::metal::MetalContext;

pub(crate) struct PrefillSetup {
    model: &'static str,
    pub dev: AneDeviceInfo,
    pub dmabuf_sync: bool,
    pub quant: AneQuant,
    pub split_policy: SplitPolicy,
    pub default_token_ane_share: f64,
    pub enable_mixer: bool,
    pub enable_shared: bool,
    pub max_layers: usize,
    pub max_ane_bytes: Option<u64>,
    pub explicit_chunk_m: Option<usize>,
    pub min_rows: Option<usize>,
}

impl PrefillSetup {
    /// Explicit disablement skips probing. Automatic offload requires full
    /// zero-copy interop and a GPU without native matrix units. Explicit ANE
    /// requests can still use mmap on a compatible device.
    pub fn probe(
        ctx: &MetalContext,
        model: &'static str,
        default_quant: AneQuant,
        layers: usize,
        max_ane_bytes: Option<u64>,
    ) -> Option<Self> {
        let env_prefill = std::env::var("LILY_ANE_PREFILL").ok();
        let env_mixer = std::env::var("LILY_ANE_PREFILL_MIXER").ok();
        if let Some(raw) = env_prefill.as_deref() {
            parse_prefill_env_with_default(
                Some(raw),
                env_mixer.as_deref(),
                default_quant,
            )?;
        }
        let devs = match probe_devices() {
            Ok(d) => d,
            Err(e) => {
                if env_prefill.is_some() {
                    eprintln!(
                        "{model} ane: probing /dev/accel failed ({e:#}); staying on GPU"
                    );
                }
                return None;
            }
        };
        let Some(dev) = devs.into_iter().find(|d| {
            d.abi_version == DRM_ANE_ABI_V3
                && d.supports_h16_in_place()
                && d.wedged != Some(true)
                && AneTarget::from_chip_family(d.chip_family).is_ok()
        }) else {
            if env_prefill.is_some() {
                eprintln!(
                    "{model} ane: no healthy ABI v3 H16/H17 ANE node found; staying on GPU"
                );
            }
            return None;
        };
        let flag =
            |name: &str| std::env::var(name).ok().and_then(|v| parse_bool_env(&v));
        let number =
            |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
        let vk_caps = ctx.external_interop_caps();
        let dmabuf_sync = !flag("LILY_ANE_NO_DMABUF").unwrap_or(false)
            && dev.supports_h16_dmabuf_sync()
            && vk_caps.dma_buf
            && vk_caps.queue_family_foreign
            && vk_caps.sync_file_import
            && vk_caps.sync_file_export;
        let cfg = resolve_prefill_config_with_default(
            env_prefill.as_deref(),
            env_mixer.as_deref(),
            !ctx.matrix_units() && dmabuf_sync,
            default_quant,
        )?;
        let split_policy = match gpu_split_policy_from_env() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{model} ane: {e:#}; keeping auto ANE+GPU split");
                SplitPolicy::Auto
            }
        };
        if split_policy == SplitPolicy::GpuOnly {
            eprintln!("{model} ane: LILY_ANE_GPU_SPLIT=0.0; staying on GPU");
            return None;
        }
        let default_token_ane_share =
            default_token_split_ane_share(dev.chip_family, ctx.matrix_units());
        let explicit_layers = number("LILY_ANE_PREFILL_LAYERS");
        Some(Self {
            model,
            dev,
            dmabuf_sync,
            quant: cfg.quant,
            split_policy,
            default_token_ane_share,
            enable_mixer: cfg.enable_mixer,
            enable_shared: flag("LILY_ANE_PREFILL_SHARED").unwrap_or(true)
                && !flag("LILY_ANE_NO_SUBGRAPH").unwrap_or(false),
            max_layers: explicit_layers.unwrap_or(layers).min(layers),
            max_ane_bytes: effective_max_ane_bytes(explicit_layers, max_ane_bytes),
            explicit_chunk_m: number("LILY_ANE_PREFILL_M").filter(|&v| v > 0),
            min_rows: number("LILY_ANE_PREFILL_MIN_ROWS").filter(|&v| v > 0),
        })
    }
}

/// Clears the automatic ANE memory budget when `LILY_ANE_PREFILL_LAYERS` pins
/// an explicit layer count.
pub(crate) fn effective_max_ane_bytes(
    explicit_layers: Option<usize>,
    max_ane_bytes: Option<u64>,
) -> Option<u64> {
    if explicit_layers.is_some() { None } else { max_ane_bytes }
}

pub(crate) fn dequant_qweight_f32(w: &QWeight) -> Result<Vec<f32>> {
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

pub(crate) enum LazySharedPool {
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
    pub fn new(enabled: bool, in_bytes: usize, out_bytes: usize) -> Self {
        if enabled && in_bytes > 0 && out_bytes > 0 {
            Self::Pending { in_bytes, out_bytes }
        } else {
            Self::Disabled
        }
    }

    pub fn uses_shared(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    pub fn pending_bytes(&self) -> u64 {
        match *self {
            Self::Pending { in_bytes, out_bytes } => {
                (in_bytes as u64).saturating_add(out_bytes as u64)
            }
            Self::Disabled | Self::Ready(_) => 0,
        }
    }

    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    fn as_pair(&self) -> Option<&AneSharedSurfacePair> {
        match self {
            Self::Ready(pair) => Some(pair),
            Self::Disabled | Self::Pending { .. } => None,
        }
    }
}

/// A gated FFN has equal input and output widths, but its internal width
/// determines the cost of the three weight matrices and scratch storage.
#[derive(Clone, Copy)]
pub(crate) struct ProgramShape {
    chunk_m: usize,
    in_c: usize,
    out_c: usize,
    ff: Option<usize>,
}

impl ProgramShape {
    pub fn linear(chunk_m: usize, in_c: usize, out_c: usize) -> Self {
        Self { chunk_m, in_c, out_c, ff: None }
    }

    pub fn gated(chunk_m: usize, hidden: usize, ff: usize) -> Self {
        Self { chunk_m, in_c: hidden, out_c: hidden, ff: Some(ff) }
    }

    /// H16_LOAD holds a replay copy even on kernels that drop it before
    /// returning. Use that peak for admission before HWX bytes are known.
    pub fn peak(self, quant: AneQuant, include_surfaces: bool) -> u64 {
        self.estimate(quant, true, include_surfaces)
    }

    fn estimate(
        self,
        quant: AneQuant,
        retain_snapshot: bool,
        include_surfaces: bool,
    ) -> u64 {
        match self.ff {
            Some(ff) => estimate_gated_ffn_resident_bytes_for(
                quant,
                self.in_c,
                ff,
                self.chunk_m,
                retain_snapshot,
                include_surfaces,
            ),
            None => estimate_linear_resident_bytes_for(
                quant,
                self.in_c,
                self.out_c,
                self.chunk_m,
                retain_snapshot,
                include_surfaces,
            ),
        }
    }
}

#[derive(Default)]
pub(crate) struct LoadBudget {
    cap: Option<u64>,
    pub hwx_bytes: u64,
    pub surface_bytes: u64,
    pub non_vulkan_bytes: u64,
    pub resident_bytes: u64,
}

impl LoadBudget {
    pub(super) fn new(cap: Option<u64>) -> Self {
        Self { cap, ..Default::default() }
    }

    /// The dense loader tracks its own Vulkan/non-Vulkan breakdown.
    pub(super) fn reserve(&mut self, resident: u64) -> bool {
        self.charge(0, 0, 0, resident)
    }

    /// Bound temporary dequantization and compiler buffers to one layer
    /// whenever a memory cap applies. This lets each batch use the actual
    /// reservations of all previous layers for its first projection check.
    pub fn compile_batch_size(&self, uncapped: usize) -> usize {
        if self.cap.is_some() { 1 } else { uncapped }
    }

    pub fn fits(&self, additional: u64) -> bool {
        self.cap.is_none_or(|cap| self.resident_bytes.saturating_add(additional) <= cap)
    }

    /// Before H16_LOAD, include the temporary replay copy on kernels that
    /// discard it. The resident estimate already includes it on other kernels.
    fn fits_load(&self, estimate: u64, pool: u64, transient: u64) -> bool {
        self.fits(pool.saturating_add(estimate).saturating_add(transient))
    }

    /// Charge only successful loads, using actual reservations. The imported
    /// surface length and the physical reservation can differ.
    fn charge(
        &mut self,
        hwx: u64,
        surfaces: u64,
        non_vulkan: u64,
        resident: u64,
    ) -> bool {
        if !self.fits(resident) {
            return false;
        }
        self.hwx_bytes = self.hwx_bytes.saturating_add(hwx);
        self.surface_bytes = self.surface_bytes.saturating_add(surfaces);
        self.non_vulkan_bytes = self.non_vulkan_bytes.saturating_add(non_vulkan);
        self.resident_bytes = self.resident_bytes.saturating_add(resident);
        true
    }
}

pub(crate) struct ProgramLoader<'a> {
    ctx: &'a MetalContext,
    setup: &'a PrefillSetup,
    pub budget: LoadBudget,
    pub stopped: bool,
}

impl<'a> ProgramLoader<'a> {
    pub fn new(ctx: &'a MetalContext, setup: &'a PrefillSetup) -> Self {
        Self {
            ctx,
            setup,
            budget: LoadBudget::new(setup.max_ane_bytes),
            stopped: false,
        }
    }

    pub fn load(
        &mut self,
        hwx: Vec<u8>,
        shape: ProgramShape,
        layer: usize,
        label: &str,
    ) -> Option<AneLinear> {
        self.load_with_pool(hwx, shape, layer, label, &mut LazySharedPool::Disabled)
    }

    pub fn load_with_pool(
        &mut self,
        hwx: Vec<u8>,
        shape: ProgramShape,
        layer: usize,
        label: &str,
        pool: &mut LazySharedPool,
    ) -> Option<AneLinear> {
        if self.stopped {
            return None;
        }
        let model = self.setup.model;
        match self.try_load(&hwx, shape, label, pool) {
            Ok(Some(lin)) => return Some(lin),
            Ok(None) => {
                if let Some(cap) = self.budget.cap {
                    eprintln!(
                        "{model} ane: reached total ANE budget ({:.0} MiB) at layer {layer} ({label}); remaining stay on GPU",
                        cap as f64 / (1u64 << 20) as f64,
                    );
                }
            }
            Err(e) => eprintln!(
                "{model} ane: stopped loading at layer {layer} ({label}): {e:#}"
            ),
        }
        self.stopped = true;
        None
    }

    /// Keep a new role pool local until its first program is admitted. On
    /// failure the new pair drops with the program, while an existing pool
    /// continues to back all previously admitted projections.
    fn try_load(
        &mut self,
        hwx: &[u8],
        shape: ProgramShape,
        label: &str,
        pool: &mut LazySharedPool,
    ) -> Result<Option<AneLinear>> {
        let setup = self.setup;
        let dev_path = &setup.dev.path;
        let retain = !setup.dev.drops_h16_replay_snapshot();
        let transient = h16_load_transient_hwx_bytes(hwx.len(), retain);
        let fits = |include_surfaces, pool_bytes| {
            let estimate = shape.estimate(setup.quant, retain, include_surfaces);
            self.budget.fits_load(estimate, pool_bytes, transient)
        };
        if !fits(!pool.uses_shared(), pool.pending_bytes()) {
            return Ok(None);
        }

        let mut created = None;
        let mut pool_bytes = 0;
        let mut pool_surface = 0;
        if let LazySharedPool::Pending { in_bytes, out_bytes } = *pool {
            match AneSharedSurfacePair::create(self.ctx, dev_path, in_bytes, out_bytes)
            {
                Ok(pair) => {
                    pool_bytes = pair.total_bytes() as u64;
                    pool_surface = pair.surface_bytes() as u64;
                    if !fits(false, pool_bytes) {
                        return Ok(None);
                    }
                    created = Some(pair);
                }
                Err(e) => {
                    eprintln!(
                        "{} ane: shared surface pool create failed ({label}: {e:#}); falling back to per-program surfaces",
                        setup.model
                    );
                    *pool = LazySharedPool::Disabled;
                    if !fits(true, 0) {
                        return Ok(None);
                    }
                }
            }
        }
        let lin = AneLinear::load_hwx_with_shared_surfaces(
            self.ctx,
            dev_path,
            hwx,
            shape.chunk_m,
            shape.in_c,
            shape.out_c,
            setup.dmabuf_sync,
            created.as_ref().or_else(|| pool.as_pair()),
        )?;
        if !self.budget.charge(
            hwx.len() as u64,
            pool_surface.saturating_add(lin.surface_bytes() as u64),
            lin.non_vulkan_resident_bytes() as u64,
            pool_bytes.saturating_add(lin.total_resident_bytes() as u64),
        ) {
            return Ok(None);
        }
        if let Some(pair) = created {
            *pool = LazySharedPool::Ready(pair);
        }
        Ok(Some(lin))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/ane_load.rs"]
mod tests;
