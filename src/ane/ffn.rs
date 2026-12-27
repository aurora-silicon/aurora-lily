//! ANE-accelerated dense SwiGLU FFN and mixer dense projections for prefill on
//! non-matrix-unit Apple Silicon GPUs (M3/M4 H15/H16, and H17 where requested).
//!
//! Compiles dense FFN (`[gate; up]`, `down`) and optionally Qwen3.5 mixer dense
//! projections (GDN `[qkv; gate]` + `ssm_out`, Attention `[q; k; v]` + `o`)
//! directly from the GGUF checkpoint into native H16/H17 `.hwx` programs via
//! [`crate::ane_hwx`], loads as many layers as fit inside the kernel's
//! `ANE_H16_PROGRAM_WINDOW`, and executes them on `/dev/accel/accel*`.
//!
//! Two interop backends are supported per [`AneLinear`]:
//! - **Zero-copy `dma-buf` + `SYNC_FD`** (default when `accel/ane` reports
//!   `drm_minor >= 2` and Borealis exposes `dma-buf` + `SYNC_FILE` external
//!   semaphores, unless `LILY_ANE_NO_DMABUF=1`): exports ANE surfaces as
//!   `dma-buf`s, imports them into Borealis, runs pack/SwiGLU/unpack compute
//!   shaders (`src/kernels/vulkan/ane_interop.comp`) directly on those
//!   surfaces, and chains GPU <-> ANE via in-kernel `SYNC_FD` fences with zero
//!   CPU copies and zero CPU waits for GPU/ANE execution.
//! - **In-place `mmap` fallback** (`drm_minor == 1` or `LILY_ANE_NO_DMABUF=1`):
//!   packs/SwiGLUs/unpacks in parallel on the CPU directly on `mmap()`ed ANE
//!   surfaces and executes via `DRM_ANE_H16_EXEC_IN_PLACE`.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::OwnedFd;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use half::f16;
use rayon::prelude::*;

use crate::ane::{
    AneDeviceInfo, AneH16Program, AneH16SharedSurface, AneSurfaceMapping,
    DRM_ANE_ABI_V3, dup_fd_cloexec, hwx_surface_descs, probe_devices,
    sync_file_wait_and_check,
};
use crate::ane_hwx::{
    AneTarget, WeightMatrix, compile_geglu_ffn, compile_gelu_mlp, compile_linear_fp16,
    compile_linear_int4, compile_linear_int8, compile_swiglu_ffn,
    quantize_weights_per_channel_int4, quantize_weights_per_channel_int8,
    surface_alloc_bytes, surface_row_stride,
};
use crate::gguf::{GgmlType, Gguf};
use crate::kernels::{
    ane as ane_k, dflash2, elementwise, gemm, glm53::QWeight, qwen_gguf,
};
use crate::metal::{Buffer, ComputePass, ExternalSemaphore, MetalContext, PendingPass};
use crate::qwen36::config::Config as Qwen36Config;
use crate::tensor::{DType, Tensor};

pub mod calibration;
pub(crate) mod group;
pub(crate) mod load;
pub(crate) mod projection;

/// Default prefill chunk rows compiled into each ANE program without shared
/// external surfaces.
pub const DEFAULT_CHUNK_M: usize = 256;
/// Default prefill chunk rows when zero-copy `dma-buf` + shared external
/// surfaces are available (doubles ANE spatial width with minimal extra
/// surface memory, cutting `SYNC_FD` handoffs in half; measured on J713 M4 Air
/// Qwen3.5-4B-Q4_K 2048p: 1101 tok/s vs 1051 tok/s at 256, +4.8%).
pub const DEFAULT_SHARED_POOL_CHUNK_M: usize = 512;
/// Minimum rows in a prefill step before routing dense layers to ANE.
pub const DEFAULT_MIN_ROWS: usize = 32;
/// Bounded ring size for asynchronous in-flight GPU passes during ANE prefill.
pub const DEFAULT_PENDING_RING: usize = 8;
/// External semaphore pairs per `AneLinear` so consecutive sub-chunks on the
/// same program can chain in-kernel via `SYNC_FD` without draining the GPU
/// queue between sub-chunks. Strictly larger than `DEFAULT_PENDING_RING + 2`
/// so a slot is always retired before wrap-around.
pub const SEM_RING_SLOTS: usize = DEFAULT_PENDING_RING + 4;

/// Weight quantization format used when compiling GGUF weights for ANE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneQuant {
    Int4,
    Int8,
    Fp16,
}

impl AneQuant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Int4 => "int4",
            Self::Int8 => "int8",
            Self::Fp16 => "fp16",
        }
    }
}

/// Parsed ANE prefill mode from `LILY_ANE_PREFILL` and `LILY_ANE_PREFILL_MIXER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnePrefillConfig {
    pub quant: AneQuant,
    pub enable_mixer: bool,
}

pub(crate) fn parse_bool_env(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Parses `LILY_ANE_PREFILL` (`int4`/`int8`/`fp16`/`f16`/`1`/`all`/`all:int4`/
/// `all:int8`/`all:fp16`/`all:f16`) and optional `LILY_ANE_PREFILL_MIXER`
/// override, using `default_quant` when the env value enables ANE without
/// naming an explicit precision (e.g. `1`, `true`, `on`, `ffn`, `all`).
pub fn parse_prefill_env_with_default(
    prefill: Option<&str>,
    mixer: Option<&str>,
    default_quant: AneQuant,
) -> Option<AnePrefillConfig> {
    let raw = prefill?.trim().to_ascii_lowercase();
    let (quant, mut enable_mixer) = match raw.as_str() {
        "1" | "true" | "on" | "ffn" => (default_quant, false),
        "int4" | "ffn:int4" => (AneQuant::Int4, false),
        "int8" | "ffn:int8" => (AneQuant::Int8, false),
        "fp16" | "f16" | "ffn:fp16" | "ffn:f16" => (AneQuant::Fp16, false),
        "all" => (default_quant, true),
        "all:int4" => (AneQuant::Int4, true),
        "all:int8" => (AneQuant::Int8, true),
        "all:fp16" | "all:f16" => (AneQuant::Fp16, true),
        _ => return None,
    };
    if let Some(m) = mixer.and_then(parse_bool_env) {
        enable_mixer = m;
    }
    Some(AnePrefillConfig { quant, enable_mixer })
}

/// Parses `LILY_ANE_PREFILL` (`int4`/`int8`/`fp16`/`1`/`all`/`all:int4`/
/// `all:int8`/`all:fp16`) and optional `LILY_ANE_PREFILL_MIXER` override,
/// defaulting unquantized tokens to `AneQuant::Int4`.
pub fn parse_prefill_env(
    prefill: Option<&str>,
    mixer: Option<&str>,
) -> Option<AnePrefillConfig> {
    parse_prefill_env_with_default(prefill, mixer, AneQuant::Int4)
}

/// Resolves the effective ANE prefill configuration with a caller-chosen
/// `default_quant`: explicit `LILY_ANE_PREFILL` always takes precedence
/// (including `"0"`/`"off"` to disable); when unset, auto-enables
/// `all:<default_quant>` whenever `auto_supported` is true.
pub fn resolve_prefill_config_with_default(
    prefill: Option<&str>,
    mixer: Option<&str>,
    auto_supported: bool,
    default_quant: AneQuant,
) -> Option<AnePrefillConfig> {
    if prefill.is_some() {
        return parse_prefill_env_with_default(prefill, mixer, default_quant);
    }
    if !auto_supported {
        return None;
    }
    let enable_mixer = mixer.and_then(parse_bool_env).unwrap_or(true);
    Some(AnePrefillConfig { quant: default_quant, enable_mixer })
}

/// Resolves the effective ANE prefill configuration with `AneQuant::Int4` as
/// the default quantization (see [`resolve_prefill_config_with_default`]).
pub fn resolve_prefill_config(
    prefill: Option<&str>,
    mixer: Option<&str>,
    auto_supported: bool,
) -> Option<AnePrefillConfig> {
    resolve_prefill_config_with_default(prefill, mixer, auto_supported, AneQuant::Int4)
}

/// Conservative pre-compile estimate of total physical ANE resident bytes for a
/// single linear projection `[out_c, in_c]` at spatial width `chunk_m`.
///
/// Includes mapped `__KERN_0` weights, aux buffers, 2 MiB `EXPP` pool, the
/// retained `.hwx` replay snapshot when `retain_snapshot` is true (kernels
/// without `DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT`), and program-owned I/O
/// surfaces when `include_surfaces` is true (omit when binding shared external
/// surfaces owned by a pool).
pub fn estimate_linear_resident_bytes_for(
    quant: AneQuant,
    in_c: usize,
    out_c: usize,
    chunk_m: usize,
    retain_snapshot: bool,
    include_surfaces: bool,
) -> u64 {
    const ANE_PAGE: u64 = 16384;
    let surfaces = if include_surfaces {
        (surface_alloc_bytes(in_c, chunk_m) as u64)
            .saturating_add(surface_alloc_bytes(out_c, chunk_m) as u64)
    } else {
        0
    };
    let elems = (in_c as u64).saturating_mul(out_c as u64);
    let weight_bytes = match quant {
        AneQuant::Int4 => elems.div_ceil(2).saturating_add((out_c as u64) * 2),
        AneQuant::Int8 => elems.saturating_add((out_c as u64) * 2),
        AneQuant::Fp16 => elems.saturating_mul(2),
    };
    let aligned_w = weight_bytes.next_multiple_of(ANE_PAGE);
    // Drivers without `DRM_ANE_CAP_H16_NO_REPLAY_SNAPSHOT` retain both the
    // mapped `__KERN_0` segment and the full `.hwx` replay snapshot; drivers
    // with the capability drop the snapshot before `H16_LOAD` returns. Every
    // live program also holds text + 4x16 KiB aux buffers (~192 KiB) and one
    // 2 MiB `EXPP` process pool.
    let weight_copies = if retain_snapshot { 2 } else { 1 };
    surfaces
        .saturating_add(aligned_w.saturating_mul(weight_copies))
        .saturating_add(192 << 10)
        .saturating_add(crate::ane::H16_EXPP_POOL_BYTES as u64)
}

/// Conservative pre-compile estimate of total physical ANE resident bytes
/// (including program-owned I/O surfaces, mapped `__KERN_0` weights, aux
/// buffers, 2 MiB `EXPP` pool, and the retained `.hwx` replay snapshot when
/// `retain_snapshot` is true) for a single linear projection `[out_c, in_c]`
/// at spatial width `chunk_m`.
pub fn estimate_linear_resident_bytes_with_snapshot(
    quant: AneQuant,
    in_c: usize,
    out_c: usize,
    chunk_m: usize,
    retain_snapshot: bool,
) -> u64 {
    estimate_linear_resident_bytes_for(
        quant,
        in_c,
        out_c,
        chunk_m,
        retain_snapshot,
        true,
    )
}

/// Conservative pre-compile estimate of total physical ANE resident bytes
/// assuming the kernel retains the `.hwx` replay snapshot alongside mapped
/// segments, aux buffers, and the 2 MiB `EXPP` pool.
pub fn estimate_linear_resident_bytes(
    quant: AneQuant,
    in_c: usize,
    out_c: usize,
    chunk_m: usize,
) -> u64 {
    estimate_linear_resident_bytes_with_snapshot(quant, in_c, out_c, chunk_m, true)
}

/// Conservative pre-compile estimate of total physical ANE resident bytes for
/// a fused gated FFN subgraph (`gate`, `up`, `down`: `hidden -> ff -> hidden`)
/// at spatial width `chunk_m`, including per-program `__DATA,__bss` scratch
/// (`ff` channels), the 2 MiB `EXPP` pool, the retained `.hwx` replay snapshot
/// when `retain_snapshot` is true, and program-owned I/O surfaces (`2 * hidden`)
/// when `include_surfaces` is true.
pub fn estimate_gated_ffn_resident_bytes_for(
    quant: AneQuant,
    hidden: usize,
    ff: usize,
    chunk_m: usize,
    retain_snapshot: bool,
    include_surfaces: bool,
) -> u64 {
    const ANE_PAGE: u64 = 16384;
    let io_surfaces = if include_surfaces {
        (surface_alloc_bytes(hidden, chunk_m) as u64).saturating_mul(2)
    } else {
        0
    };
    // `__DATA,__bss` intermediate scratch is always kernel-owned per program,
    // even when the input and output `__FVMLIB` surfaces come from a shared pool.
    let scratch = surface_alloc_bytes(ff, chunk_m) as u64;
    let elems = (hidden as u64).saturating_mul(ff as u64).saturating_mul(3);
    let scales =
        ((ff as u64).saturating_mul(2).saturating_add(hidden as u64)).saturating_mul(2);
    let weight_bytes = match quant {
        AneQuant::Int4 => elems.div_ceil(2).saturating_add(scales),
        AneQuant::Int8 => elems.saturating_add(scales),
        AneQuant::Fp16 => elems.saturating_mul(2),
    };
    let aligned_w = weight_bytes.next_multiple_of(ANE_PAGE);
    let weight_copies = if retain_snapshot { 2 } else { 1 };
    io_surfaces
        .saturating_add(scratch)
        .saturating_add(aligned_w.saturating_mul(weight_copies))
        .saturating_add(256 << 10)
        .saturating_add(crate::ane::H16_EXPP_POOL_BYTES as u64)
}

/// Conservative pre-compile estimate of total physical ANE resident bytes for
/// a fused gated FFN subgraph (`gate`, `up`, `down`: `hidden -> ff -> hidden`)
/// at spatial width `chunk_m`, including program-owned I/O surfaces, scratch,
/// the 2 MiB `EXPP` pool, and (when `retain_snapshot` is true) the retained
/// `.hwx` replay snapshot.
pub fn estimate_gated_ffn_resident_bytes_with_snapshot(
    quant: AneQuant,
    hidden: usize,
    ff: usize,
    chunk_m: usize,
    retain_snapshot: bool,
) -> u64 {
    estimate_gated_ffn_resident_bytes_for(
        quant,
        hidden,
        ff,
        chunk_m,
        retain_snapshot,
        true,
    )
}

/// Conservative pre-compile estimate of total physical ANE resident bytes for
/// a fused gated FFN subgraph assuming the kernel retains the `.hwx` replay
/// snapshot alongside mapped segments, aux buffers, and the 2 MiB `EXPP` pool.
pub fn estimate_gated_ffn_resident_bytes(
    quant: AneQuant,
    hidden: usize,
    ff: usize,
    chunk_m: usize,
) -> u64 {
    estimate_gated_ffn_resident_bytes_with_snapshot(quant, hidden, ff, chunk_m, true)
}

/// Extra transient physical bytes held inside `DRM_IOCTL_ANE_H16_LOAD` while
/// mapping a program on kernels that drop the `.hwx` replay snapshot before
/// returning (`retain_snapshot == false`). When `retain_snapshot == true`, the
/// snapshot is already counted in the steady-state resident estimate.
pub fn h16_load_transient_hwx_bytes(hwx_len: usize, retain_snapshot: bool) -> u64 {
    const ANE_PAGE: u64 = 16384;
    if retain_snapshot { 0 } else { (hwx_len as u64).next_multiple_of(ANE_PAGE) }
}

/// Timeout when draining an accepted ANE `sync_file` completion handle.
const ANE_SYNC_WAIT_MS: i32 = 30_000;

struct TrackedAneFence {
    fd: OwnedFd,
    quarantine: Arc<AtomicBool>,
}

fn drain_ane_fence_with(
    entry: TrackedAneFence,
    wait_fn: impl FnOnce(&OwnedFd) -> Result<()>,
) -> Result<()> {
    match wait_fn(&entry.fd) {
        Ok(()) => Ok(()),
        Err(e) => {
            // Any failure draining the kernel fence — poll timeout, wait error,
            // or a negative error status signaled by ANE — leaves the program
            // or shared pool's surfaces/semaphores suspect; quarantine them so
            // future requests fall back to GPU cleanly.
            entry.quarantine.store(true, Ordering::Release);
            Err(e)
        }
    }
}

fn drain_ane_fence(entry: TrackedAneFence) -> Result<()> {
    drain_ane_fence_with(entry, |fd| sync_file_wait_and_check(fd, ANE_SYNC_WAIT_MS))
}

/// Bounded ring of asynchronous [`PendingPass`] handles and duplicated ANE
/// `sync_file` completion handles kept alive while GPU <-> ANE passes chain
/// in-kernel via `SYNC_FD`.
///
/// Keeping submitted passes alive avoids blocking in [`PendingPass::drop`] on
/// every handoff; draining once the ring exceeds `max_in_flight` bounds command
/// pool / arena memory and checks every accepted ANE job's kernel fence status
/// so async ANE errors never silently yield stale activations.
pub struct PendingRing<'a> {
    in_flight: VecDeque<PendingPass<'a>>,
    ane_fences: VecDeque<TrackedAneFence>,
    max_in_flight: usize,
}

impl<'a> PendingRing<'a> {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            in_flight: VecDeque::with_capacity(max_in_flight.saturating_add(1)),
            ane_fences: VecDeque::with_capacity(max_in_flight.saturating_add(2)),
            max_in_flight: max_in_flight.max(1),
        }
    }

    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    /// Duplicates `out_fd` to track completion in this ring and returns the
    /// original handle for `import_sync_file`. If duplication fails, retains
    /// the original `out_fd` in the ring so cleanup still drains or quarantines
    /// the accepted ANE job before returning.
    fn track_and_split_ane_fence(
        &mut self,
        out_fd: OwnedFd,
        quarantine: Arc<AtomicBool>,
    ) -> Result<OwnedFd> {
        match dup_fd_cloexec(&out_fd) {
            Ok(dup) => {
                self.ane_fences.push_back(TrackedAneFence { fd: dup, quarantine });
                Ok(out_fd)
            }
            Err(e) => {
                self.ane_fences.push_back(TrackedAneFence { fd: out_fd, quarantine });
                Err(e)
            }
        }
    }

    /// Records a submitted pass and waits on the oldest only when the ring
    /// exceeds its in-flight cap. Drains the oldest ANE fence before waiting on
    /// GPU passes so a stalled ANE job trips `ANE_SYNC_WAIT_MS` immediately.
    pub fn push(&mut self, pending: PendingPass<'a>) -> Result<()> {
        self.in_flight.push_back(pending);
        while self.in_flight.len() > self.max_in_flight {
            let mut popped_quarantine = None;
            if self.ane_fences.len() > self.max_in_flight
                && let Some(entry) = self.ane_fences.pop_front()
            {
                let q = entry.quarantine.clone();
                if let Err(e) = drain_ane_fence(entry) {
                    q.store(true, Ordering::Release);
                    return Err(e);
                }
                popped_quarantine = Some(q);
            }
            if let Some(oldest) = self.in_flight.pop_front()
                && let Err(e) = oldest.wait()
            {
                if let Some(q) = popped_quarantine {
                    q.store(true, Ordering::Release);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    /// Drains all in-flight ANE fences and GPU passes without consuming the ring,
    /// allowing safe reuse of per-program external semaphores across chunks.
    pub fn drain(&mut self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        while let Some(entry) = self.ane_fences.pop_front() {
            if let Err(e) = drain_ane_fence(entry) {
                first_err.get_or_insert(e);
            }
        }
        while let Some(p) = self.in_flight.pop_front() {
            if let Err(e) = p.wait() {
                first_err.get_or_insert(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Checks every accepted ANE `sync_file` fence status first (enforcing
    /// `ANE_SYNC_WAIT_MS` even when a GPU pass is waiting on it), then waits
    /// for every remaining in-flight GPU pass.
    pub fn wait_all(mut self) -> Result<()> {
        self.drain()
    }
}

impl Drop for PendingRing<'_> {
    fn drop(&mut self) {
        // Drain every remaining tracked ANE fence before dropping in-flight GPU
        // passes so a stalled ANE job trips `ANE_SYNC_WAIT_MS` and quarantines
        // its program/pool instead of hanging GPU waits. Unsubmitted
        // `wait_external_semaphore` passes and unconsumed `AneKickHandle`s are
        // guarded by `ComputePass::on_abandon` and `AneKickHandle::drop`, so
        // healthy already-submitted fences stay unquarantined on unrelated
        // error unwinds; only fences that fail to drain are quarantined.
        while let Some(entry) = self.ane_fences.pop_front() {
            let _ = drain_ane_fence(entry);
        }
    }
}

struct ExternalSemRing {
    g2a: Vec<ExternalSemaphore>,
    a2g: Vec<ExternalSemaphore>,
    next: usize,
}

impl ExternalSemRing {
    fn new(ctx: &MetalContext, slots: usize) -> Result<Self> {
        let mut g2a = Vec::with_capacity(slots);
        let mut a2g = Vec::with_capacity(slots);
        for _ in 0..slots {
            g2a.push(ctx.new_external_semaphore_sync_file()?);
            a2g.push(ctx.new_external_semaphore_sync_file()?);
        }
        Ok(Self { g2a, a2g, next: 0 })
    }

    fn alloc_slot(&mut self) -> usize {
        let slot = self.next;
        self.next = (self.next + 1) % self.g2a.len();
        slot
    }

    fn pair(&self, slot: usize) -> (&ExternalSemaphore, &ExternalSemaphore) {
        (&self.g2a[slot], &self.a2g[slot])
    }

    fn next_pair(&mut self) -> (&ExternalSemaphore, &ExternalSemaphore) {
        let slot = self.alloc_slot();
        self.pair(slot)
    }
}

/// A standalone session-scoped ANE `dma-buf` surface imported once into
/// Borealis Vulkan and shared across sequentially-executing [`AneLinear`]
/// programs.
pub struct AneSharedSurface {
    // Dropped before `surface` so Borealis releases its external memory import
    // before the pool closes its own dma-buf fd.
    gpu: Buffer,
    surface: AneH16SharedSurface,
    /// Shared queue-family ownership state across all programs bound to this
    /// surface (`true` whenever released to `VK_QUEUE_FAMILY_FOREIGN_EXT`).
    in_foreign: Rc<AtomicBool>,
}

impl AneSharedSurface {
    /// Allocates a 16 KiB-aligned standalone ANE `dma-buf` surface of at least
    /// `min_bytes` bytes on `dev_path` and imports it once into Borealis.
    pub fn create(
        ctx: &MetalContext,
        dev_path: &Path,
        min_bytes: usize,
    ) -> Result<Self> {
        let surface = AneH16SharedSurface::create(dev_path, min_bytes)?;
        let dup_fd = surface.dup_dmabuf_fd()?;
        let gpu = ctx.import_dma_buf_device_only(dup_fd, surface.byte_len())?;
        Ok(Self { gpu, surface, in_foreign: Rc::new(AtomicBool::new(false)) })
    }

    pub fn byte_len(&self) -> usize {
        self.surface.byte_len()
    }

    pub fn reserved_bytes(&self) -> usize {
        self.gpu.reserved_bytes()
    }

    pub fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.surface.as_raw_fd()
    }
}

/// Distinct `(input, output)` pair of shared ANE `dma-buf` surfaces bound by a
/// group of sequentially-executing [`AneLinear`] programs.
///
/// Because input and output are distinct surfaces, no program ever aliases
/// input == output. Every program bound to this pair shares one `quarantined`
/// flag so an unconfirmed fence or timeout on any layer prevents reuse of the
/// potentially-live surfaces by any other layer.
#[derive(Clone)]
pub struct AneSharedSurfacePair {
    input: Rc<AneSharedSurface>,
    output: Rc<AneSharedSurface>,
    quarantined: Arc<AtomicBool>,
}

impl AneSharedSurfacePair {
    /// Allocates a distinct `(input, output)` pair of standalone ANE `dma-buf`
    /// surfaces sized for at least `in_bytes` and `out_bytes` bytes respectively
    /// and imports each once into Borealis Vulkan.
    pub fn create(
        ctx: &MetalContext,
        dev_path: &Path,
        in_bytes: usize,
        out_bytes: usize,
    ) -> Result<Self> {
        let input = Rc::new(AneSharedSurface::create(ctx, dev_path, in_bytes)?);
        let output = Rc::new(AneSharedSurface::create(ctx, dev_path, out_bytes)?);
        Ok(Self { input, output, quarantined: Arc::new(AtomicBool::new(false)) })
    }

    pub fn input_byte_len(&self) -> usize {
        self.input.byte_len()
    }

    pub fn output_byte_len(&self) -> usize {
        self.output.byte_len()
    }

    /// Logical 16 KiB-aligned byte length of both shared surfaces combined.
    pub fn surface_bytes(&self) -> usize {
        self.input.byte_len().saturating_add(self.output.byte_len())
    }

    /// Vulkan-imported backing bytes accounted in `ctx.current_allocated()`.
    pub fn reserved_bytes(&self) -> usize {
        self.input.reserved_bytes().saturating_add(self.output.reserved_bytes())
    }

    /// Total physical bytes held by this shared surface pair.
    pub fn total_bytes(&self) -> usize {
        self.surface_bytes().max(self.reserved_bytes())
    }

    pub fn is_healthy(&self) -> bool {
        !self.quarantined.load(Ordering::Acquire)
    }

    pub fn quarantine(&self) {
        self.quarantined.store(true, Ordering::Release);
    }
}

enum AneLinearBackend {
    /// Zero-copy `dma-buf` surfaces imported into Borealis + ring of in-kernel
    /// `SYNC_FD` semaphores (per-program ring so consecutive sub-chunks chain
    /// without CPU/GPU stalls and semaphores never collide across layers).
    DmaBufSync {
        in_gpu: Buffer,
        out_gpu: Buffer,
        sems: ExternalSemRing,
        /// True whenever `in_gpu` was released to `VK_QUEUE_FAMILY_FOREIGN_EXT`
        /// and has not yet been reacquired onto the Vulkan compute queue.
        /// Shared across programs when backed by an [`AneSharedSurfacePair`].
        in_foreign: Rc<AtomicBool>,
        /// Keeps shared external surfaces alive when bound via
        /// `DRM_ANE_H16_LOAD_EXTERNAL_SURFACES` (`None` for program-owned surfaces).
        shared_surfaces: Option<AneSharedSurfacePair>,
    },
    /// CPU-mapped surfaces with synchronous `DRM_ANE_H16_EXEC_IN_PLACE`.
    MmapInPlace { in_map: AneSurfaceMapping, out_map: AneSurfaceMapping },
}

/// RAII guard for an imported `sem_ane_to_gpu` `SYNC_FILE` payload whose
/// matching `wait_external_semaphore` has not yet been transferred onto a
/// GPU [`ComputePass`]. Dropping it before [`Self::transfer_to_pass`] or
/// [`Self::into_flag`] quarantines the program/pool so an unconsumed payload
/// is never reused on a later request.
#[must_use]
struct QuarantineGuard(Option<Arc<AtomicBool>>);

impl QuarantineGuard {
    fn new(flag: &Arc<AtomicBool>) -> Self {
        Self(Some(flag.clone()))
    }

    fn into_flag(mut self) -> Option<Arc<AtomicBool>> {
        self.0.take()
    }

    /// Transfers quarantine responsibility onto `pass`: disarms this guard and
    /// registers an [`ComputePass::on_abandon`] hook that quarantines the
    /// program/pool if `pass` is dropped unsubmitted or if `vkQueueSubmit`
    /// fails. Once `vkQueueSubmit` succeeds (consuming the imported
    /// `SYNC_FILE` payload), the pass disarms the hook.
    fn transfer_to_pass(mut self, pass: &ComputePass<'_>) {
        if let Some(q) = self.0.take() {
            pass.on_abandon(move || {
                q.store(true, Ordering::Release);
            });
        }
    }
}

impl Drop for QuarantineGuard {
    fn drop(&mut self) {
        if let Some(flag) = self.0.take() {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Launch handle returned by [`AneLinear::kick_bf16`] / [`AneLinear::kick_f32`]
/// and consumed by [`AneLinear::finish_bf16`] / [`AneLinear::finish_bf16_slices`]
/// / [`AneLinear::finish_f32`], pinning the active row count and semaphore slot
/// so phase 2 always unpacks the exact rows launched in phase 1.
///
/// In `DmaBufSync` mode, carries the program/pool's shared quarantine flag and
/// sets it on [`Drop`] if dropped before `finish_*` transfers responsibility
/// onto the waiting GPU [`ComputePass`] via [`ComputePass::on_abandon`],
/// preventing an unconsumed imported `sync_file` payload from being reused on
/// a later request.
#[derive(Debug)]
pub struct AneKickHandle {
    m: usize,
    sem_slot: usize,
    quarantine: Option<Arc<AtomicBool>>,
}

impl AneKickHandle {
    pub fn rows(&self) -> usize {
        self.m
    }

    fn disarm(&mut self) {
        self.quarantine = None;
    }

    /// Disarms this handle and transfers its quarantine flag onto `pass`'s
    /// [`ComputePass::on_abandon`] hooks so the program/pool is quarantined if
    /// `pass` is dropped unsubmitted or `vkQueueSubmit` fails, and stays
    /// healthy once submission consumes the imported `SYNC_FILE` payload.
    fn transfer_to_pass(&mut self, pass: &ComputePass<'_>) {
        if let Some(q) = self.quarantine.take() {
            pass.on_abandon(move || {
                q.store(true, Ordering::Release);
            });
        }
    }
}

impl Drop for AneKickHandle {
    fn drop(&mut self) {
        if let Some(flag) = self.quarantine.take() {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Completes a post-commit GPU -> ANE -> GPU `SYNC_FD` handoff.
///
/// Once `sem_gpu_to_ane` has been signaled by a committed GPU submission, any
/// failure before the completion fence is imported leaves the external
/// semaphore and surface ownership state uncertain: quarantines `quarantined`
/// (which covers every program sharing a surface pair) and retains `pending` in
/// `ring` so future requests route back to GPU cleanly. On success, returns a
/// [`QuarantineGuard`] that remains armed until transferred to the waiting GPU
/// [`ComputePass`] (or handed off into an [`AneKickHandle`]).
fn handoff_ane_sync<'a>(
    prog: &AneH16Program,
    pending: PendingPass<'a>,
    sem_gpu_to_ane: &ExternalSemaphore,
    sem_ane_to_gpu: &ExternalSemaphore,
    ring: &mut PendingRing<'a>,
    quarantined: &Arc<AtomicBool>,
    label: &str,
) -> Result<QuarantineGuard> {
    let handoff = (|| -> Result<QuarantineGuard> {
        pending.wait_submitted()?;
        let in_fd = sem_gpu_to_ane.export_sync_file()?;
        let out_fd = prog
            .exec_sync(in_fd.as_ref(), true)?
            .ok_or_else(|| anyhow!("H16_EXEC_SYNC ({label}) returned no out_fence"))?;
        let out_fd = ring.track_and_split_ane_fence(out_fd, quarantined.clone())?;
        sem_ane_to_gpu.import_sync_file(Some(out_fd))?;
        Ok(QuarantineGuard::new(quarantined))
    })();
    let guard = match handoff {
        Ok(guard) => guard,
        Err(e) => {
            quarantined.store(true, Ordering::Release);
            let _ = ring.push(pending);
            return Err(e);
        }
    };
    ring.push(pending)?;
    Ok(guard)
}

/// Clamps finite BF16 outliers and infinities to FP16 max (`±65504.0`) while
/// preserving NaNs explicitly, matching `KERNEL_ane_pack_bf16_to_f16`.
#[inline]
fn clamp_bf16_for_fp16(v: f32) -> f32 {
    if v.is_nan() { v } else { v.clamp(-65504.0, 65504.0) }
}

/// A loaded ABI v3 ANE linear projection (`[m, in_channels] -> [m, out_channels]`)
/// supporting both zero-copy `dma-buf` + `SYNC_FD` execution and `mmap` fallback.
pub struct AneLinear {
    // Dropped before `prog` so imported GPU buffers / mmaps release before closing the fd.
    backend: AneLinearBackend,
    prog: AneH16Program,
    quarantined: Arc<AtomicBool>,
    chunk_m: usize,
    in_stride: usize,
    out_stride: usize,
    in_channels: usize,
    out_channels: usize,
}

impl AneLinear {
    /// Loads a compiled linear `.hwx` program onto `dev_path` and initializes
    /// either zero-copy `dma-buf` + `SYNC_FD` buffers or CPU `mmap` surfaces.
    pub fn load_hwx(
        ctx: &MetalContext,
        dev_path: &Path,
        hwx: &[u8],
        chunk_m: usize,
        in_channels: usize,
        out_channels: usize,
        use_dmabuf: bool,
    ) -> Result<Self> {
        Self::load_hwx_with_shared_surfaces(
            ctx,
            dev_path,
            hwx,
            chunk_m,
            in_channels,
            out_channels,
            use_dmabuf,
            None,
        )
    }

    /// Loads a compiled linear or fused-subgraph `.hwx` program onto `dev_path`,
    /// binding `shared_surfaces` via `DRM_ANE_H16_LOAD_EXTERNAL_SURFACES` when
    /// provided in `dma-buf` mode, or allocating program-owned surfaces otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn load_hwx_with_shared_surfaces(
        ctx: &MetalContext,
        dev_path: &Path,
        hwx: &[u8],
        chunk_m: usize,
        in_channels: usize,
        out_channels: usize,
        use_dmabuf: bool,
        shared_surfaces: Option<&AneSharedSurfacePair>,
    ) -> Result<Self> {
        let stride = surface_row_stride(chunk_m);
        let (prog, backend, quarantined) = if use_dmabuf
            && let Some(pair) = shared_surfaces
        {
            let hwx_descs = hwx_surface_descs(hwx)?;
            ensure!(
                hwx_descs.len() == 2,
                "ANE shared-surface program must have exactly 2 surfaces, found {}",
                hwx_descs.len()
            );
            let in_hwx =
                hwx_descs.iter().copied().find(|s| s.is_input()).ok_or_else(|| {
                    anyhow!("ANE linear program has no input surface")
                })?;
            let out_hwx =
                hwx_descs.iter().copied().find(|s| s.is_output()).ok_or_else(|| {
                    anyhow!("ANE linear program has no output surface")
                })?;
            ensure!(
                in_hwx.index != out_hwx.index,
                "ANE program input and output surface indices collide"
            );
            ensure!(
                pair.input_byte_len() >= in_hwx.size
                    && pair.output_byte_len() >= out_hwx.size,
                "shared ANE surfaces ({}, {}) smaller than HWX surfaces ({}, {})",
                pair.input_byte_len(),
                pair.output_byte_len(),
                in_hwx.size,
                out_hwx.size
            );
            let mut ext_fds = [-1i32; 2];
            ext_fds[in_hwx.index] = pair.input.as_raw_fd();
            ext_fds[out_hwx.index] = pair.output.as_raw_fd();

            let prog = AneH16Program::load_with_external_surfaces(
                dev_path,
                hwx,
                None,
                Some(&ext_fds),
            )?;
            let in_desc =
                prog.surfaces().iter().copied().find(|s| s.is_input()).ok_or_else(
                    || anyhow!("ANE linear program has no input surface"),
                )?;
            let out_desc =
                prog.surfaces().iter().copied().find(|s| s.is_output()).ok_or_else(
                    || anyhow!("ANE linear program has no output surface"),
                )?;
            ensure!(
                in_desc.size >= in_channels * stride
                    && out_desc.size >= out_channels * stride,
                "ANE surface sizes ({}, {}) smaller than [{in_channels}, {out_channels}] x stride {stride}",
                in_desc.size,
                out_desc.size
            );
            let sems = ExternalSemRing::new(ctx, SEM_RING_SLOTS)?;
            let backend = AneLinearBackend::DmaBufSync {
                in_gpu: Rc::clone(&pair.input.gpu),
                out_gpu: Rc::clone(&pair.output.gpu),
                sems,
                in_foreign: Rc::clone(&pair.input.in_foreign),
                shared_surfaces: Some(pair.clone()),
            };
            (prog, backend, Arc::clone(&pair.quarantined))
        } else {
            let prog = AneH16Program::load(dev_path, hwx, None)?;
            let in_desc =
                prog.surfaces().iter().copied().find(|s| s.is_input()).ok_or_else(
                    || anyhow!("ANE linear program has no input surface"),
                )?;
            let out_desc =
                prog.surfaces().iter().copied().find(|s| s.is_output()).ok_or_else(
                    || anyhow!("ANE linear program has no output surface"),
                )?;
            ensure!(
                in_desc.size >= in_channels * stride
                    && out_desc.size >= out_channels * stride,
                "ANE surface sizes ({}, {}) smaller than [{in_channels}, {out_channels}] x stride {stride}",
                in_desc.size,
                out_desc.size
            );
            let backend = if use_dmabuf {
                let in_fd = prog.export_surface_dmabuf(in_desc.index, true)?;
                let out_fd = prog.export_surface_dmabuf(out_desc.index, false)?;
                let in_gpu = ctx.import_dma_buf_device_only(in_fd, in_desc.size)?;
                let out_gpu = ctx.import_dma_buf_device_only(out_fd, out_desc.size)?;
                let sems = ExternalSemRing::new(ctx, SEM_RING_SLOTS)?;
                AneLinearBackend::DmaBufSync {
                    in_gpu,
                    out_gpu,
                    sems,
                    in_foreign: Rc::new(AtomicBool::new(false)),
                    shared_surfaces: None,
                }
            } else {
                let in_map = prog.map_surface(in_desc.index)?;
                let out_map = prog.map_surface(out_desc.index)?;
                AneLinearBackend::MmapInPlace { in_map, out_map }
            };
            (prog, backend, Arc::new(AtomicBool::new(false)))
        };
        Ok(Self {
            backend,
            prog,
            quarantined,
            chunk_m,
            in_stride: stride,
            out_stride: stride,
            in_channels,
            out_channels,
        })
    }

    pub fn is_healthy(&self) -> bool {
        !self.quarantined.load(Ordering::Acquire)
    }

    /// Marks this program's surfaces and external semaphores as quarantined so
    /// subsequent calls route back to GPU rather than reusing unconfirmed state.
    pub fn quarantine(&self) {
        self.quarantined.store(true, Ordering::Release);
    }

    fn ensure_healthy(&self) -> Result<()> {
        ensure!(
            self.is_healthy(),
            "ANE program surfaces are quarantined after an unconfirmed completion or fence error"
        );
        Ok(())
    }

    pub fn is_dmabuf_sync(&self) -> bool {
        matches!(self.backend, AneLinearBackend::DmaBufSync { .. })
    }

    /// Whether this program binds shared external `dma-buf` surfaces from a
    /// pool rather than owning per-program surfaces.
    pub fn uses_shared_surfaces(&self) -> bool {
        matches!(
            self.backend,
            AneLinearBackend::DmaBufSync { shared_surfaces: Some(_), .. }
        )
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// Kernel-side ANE memory held by this program outside Vulkan's
    /// `current_allocated()`.
    ///
    /// For program-owned `dma-buf` surfaces, subtracts the Vulkan-imported
    /// surface `reserved_bytes` so they are not double-counted. For shared
    /// external surfaces, `prog.kernel_resident_bytes()` already excludes the
    /// pool-owned surfaces and reflects only this program's non-Vulkan kernel
    /// allocations.
    pub fn non_vulkan_resident_bytes(&self) -> usize {
        match &self.backend {
            AneLinearBackend::DmaBufSync { shared_surfaces: Some(_), .. } => {
                self.prog.kernel_resident_bytes()
            }
            AneLinearBackend::DmaBufSync { in_gpu, out_gpu, .. } => {
                let imported = in_gpu.reserved_bytes() + out_gpu.reserved_bytes();
                self.prog.kernel_resident_bytes().saturating_sub(imported)
            }
            AneLinearBackend::MmapInPlace { .. } => self.prog.kernel_resident_bytes(),
        }
    }

    /// Total physical memory exclusively owned by this program across both
    /// Vulkan-imported per-program `dma-buf` surfaces and kernel-side ANE
    /// allocations (`hwx` segments, aux buffers, 2 MiB `EXPP` pool, and the
    /// replay snapshot when retained).
    ///
    /// When bound to a shared surface pool, returns only this program's
    /// non-surface kernel allocations so the caller accounts the shared pool's
    /// surface bytes exactly once.
    pub fn total_resident_bytes(&self) -> usize {
        match &self.backend {
            AneLinearBackend::DmaBufSync { shared_surfaces: Some(_), .. } => {
                self.prog.kernel_resident_bytes()
            }
            AneLinearBackend::DmaBufSync { in_gpu, out_gpu, .. } => {
                let imported = in_gpu.reserved_bytes() + out_gpu.reserved_bytes();
                self.prog.kernel_resident_bytes().max(imported)
            }
            AneLinearBackend::MmapInPlace { .. } => self.prog.kernel_resident_bytes(),
        }
    }

    /// Bytes of Borealis GPU memory exclusively imported for this program's
    /// own input and output `dma-buf` surfaces (`0` for shared pool surfaces
    /// and `MmapInPlace` mode).
    pub fn surface_bytes(&self) -> usize {
        match &self.backend {
            AneLinearBackend::DmaBufSync { shared_surfaces: Some(_), .. } => 0,
            AneLinearBackend::DmaBufSync { in_gpu, out_gpu, .. } => {
                in_gpu.length().saturating_add(out_gpu.length())
            }
            AneLinearBackend::MmapInPlace { .. } => 0,
        }
    }

    /// Runs a chained `first -> GELU_ERF -> second` MLP directly between two
    /// ANE linear programs. In `DmaBufSync` mode this executes
    /// `pack -> ANE first -> GPU ane_gelu_erf_f16 -> ANE second -> unpack`
    /// purely in-kernel via `dma-buf` + `SYNC_FD` with zero CPU copies and zero
    /// intermediate transpose.
    #[allow(clippy::too_many_arguments)]
    pub fn run_gelu_erf_pair<'a>(
        first: &mut Self,
        second: &mut Self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        output: &Tensor,
        m: usize,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "ANE GELU MLP run with m == 0");
        ensure!(
            input.dtype() == DType::F32 && output.dtype() == DType::F32,
            "ANE GELU MLP expects F32 tensors"
        );
        ensure!(
            first.out_channels == second.in_channels,
            "ANE GELU MLP channel mismatch: {} != {}",
            first.out_channels,
            second.in_channels
        );
        let mid_c = first.out_channels;

        first.ensure_healthy()?;
        second.ensure_healthy()?;
        match (&mut first.backend, &mut second.backend) {
            (
                AneLinearBackend::DmaBufSync {
                    in_gpu: first_in,
                    out_gpu: first_out,
                    sems: first_sems,
                    in_foreign: first_in_foreign,
                    ..
                },
                AneLinearBackend::DmaBufSync {
                    in_gpu: second_in,
                    out_gpu: second_out,
                    sems: second_sems,
                    in_foreign: second_in_foreign,
                    ..
                },
            ) => {
                let (first_sem_in, first_sem_out) = first_sems.next_pair();
                let (second_sem_in, second_sem_out) = second_sems.next_pair();
                if first_in_foreign.load(Ordering::Acquire) {
                    pass.external_buffer_acquire(first_in)?;
                }
                ane_k::pack_f32_to_f16(
                    ctx,
                    &pass,
                    input,
                    first_in,
                    m,
                    first.in_channels,
                    first.in_stride,
                )?;
                pass.external_buffer_release(first_in)?;
                pass.signal_external_semaphore(first_sem_in)?;
                let pending1 = pass.commit()?;
                first_in_foreign.store(true, Ordering::Release);
                let first_guard = handoff_ane_sync(
                    &first.prog,
                    pending1,
                    first_sem_in,
                    first_sem_out,
                    ring,
                    &first.quarantined,
                    "mlp first",
                )?;

                let mid = ctx.begin()?;
                mid.set_short();
                mid.wait_external_semaphore(first_sem_out)?;
                first_guard.transfer_to_pass(&mid);
                mid.external_buffer_acquire(first_out)?;
                if second_in_foreign.load(Ordering::Acquire) {
                    mid.external_buffer_acquire(second_in)?;
                }
                ane_k::gelu_erf_f16(
                    ctx,
                    &mid,
                    first_out,
                    first.out_stride,
                    second_in,
                    second.in_stride,
                    m,
                    mid_c,
                )?;
                mid.external_buffer_release(first_out)?;
                mid.external_buffer_release(second_in)?;
                mid.signal_external_semaphore(second_sem_in)?;
                let pending2 = mid.commit()?;
                second_in_foreign.store(true, Ordering::Release);
                let second_guard = handoff_ane_sync(
                    &second.prog,
                    pending2,
                    second_sem_in,
                    second_sem_out,
                    ring,
                    &second.quarantined,
                    "mlp second",
                )?;

                let next = begin_pass(ctx)?;
                next.wait_external_semaphore(second_sem_out)?;
                second_guard.transfer_to_pass(&next);
                next.external_buffer_acquire(second_out)?;
                ane_k::unpack_f16_to_f32(
                    ctx,
                    &next,
                    second_out,
                    second.out_stride,
                    0,
                    output,
                    m,
                    second.out_channels,
                )?;
                next.external_buffer_release(second_out)?;
                next.memory_barrier()?;
                Ok(next)
            }
            (
                AneLinearBackend::MmapInPlace { in_map: first_in, out_map: first_out },
                AneLinearBackend::MmapInPlace {
                    in_map: second_in,
                    out_map: second_out,
                },
            ) => {
                pass.commit_wait()?;
                let in_f32 = read_tensor_f32_prefix(input, m * first.in_channels)?;
                // SAFETY: GPU pass finished and ANE is idle on `first`.
                pack_f32_to_fp16_surface(
                    &in_f32,
                    m,
                    first.in_channels,
                    first.in_stride,
                    unsafe { first_in.as_mut_slice()? },
                )?;
                first.prog.exec_in_place()?;
                // SAFETY: `first` finished and `second` is idle.
                gelu_erf_fp16_surfaces(
                    unsafe { first_out.as_slice() },
                    first.out_stride,
                    m,
                    mid_c,
                    second.in_stride,
                    unsafe { second_in.as_mut_slice()? },
                )?;
                second.prog.exec_in_place()?;
                let mut out_f32 = vec![0.0f32; m * second.out_channels];
                // SAFETY: `second` finished before reading output surface.
                unpack_fp16_surface_to_f32(
                    unsafe { second_out.as_slice() },
                    second.out_stride,
                    m,
                    second.out_channels,
                    &mut out_f32,
                )?;
                write_tensor_f32_prefix(output, &out_f32)?;
                begin_pass(ctx)
            }
            _ => bail!("mismatched ANE backends in run_gelu_erf_pair"),
        }
    }

    /// Executes this linear projection on `input` (`[m, in_channels]` F32) and
    /// unpacks channel slices `(dst, ch_offset, out_c)` into F32 scratch tensors.
    ///
    /// Caller must ensure `pass` has already issued a memory barrier after the
    /// producer of `input`. On return, the returned `ComputePass` has issued a
    /// memory barrier after all unpacked outputs (and after `while_ane_runs`).
    ///
    /// `while_ane_runs` encodes independent GPU work (e.g. tiny GDN `alpha`/`beta`
    /// projections reading `input`) that can execute on Borealis in parallel while
    /// ANE computes this linear projection in `DmaBufSync` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn run<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        m: usize,
        outputs: &[(&Tensor, usize, usize)],
        while_ane_runs: impl FnOnce(&ComputePass<'a>) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "ANE linear run with m == 0");
        ensure!(input.dtype() == DType::F32, "ANE linear input must be F32");
        for &(dst, ch_off, out_c) in outputs {
            ensure!(dst.dtype() == DType::F32, "ANE linear output must be F32");
            ensure!(
                ch_off + out_c <= self.out_channels,
                "ANE linear unpack slice {ch_off}..{} exceeds out_channels {}",
                ch_off + out_c,
                self.out_channels
            );
        }

        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync {
                in_gpu, out_gpu, sems, in_foreign, ..
            } => {
                let (sem_gpu_to_ane, sem_ane_to_gpu) = sems.next_pair();
                if in_foreign.load(Ordering::Acquire) {
                    pass.external_buffer_acquire(in_gpu)?;
                }
                ane_k::pack_f32_to_f16(
                    ctx,
                    &pass,
                    input,
                    in_gpu,
                    m,
                    self.in_channels,
                    self.in_stride,
                )?;
                pass.external_buffer_release(in_gpu)?;
                pass.signal_external_semaphore(sem_gpu_to_ane)?;
                let pending = pass.commit()?;
                in_foreign.store(true, Ordering::Release);
                let guard = handoff_ane_sync(
                    &self.prog,
                    pending,
                    sem_gpu_to_ane,
                    sem_ane_to_gpu,
                    ring,
                    &self.quarantined,
                    "linear",
                )?;

                let next = begin_pass(ctx)?;
                while_ane_runs(&next)?;
                next.wait_external_semaphore(sem_ane_to_gpu)?;
                guard.transfer_to_pass(&next);
                next.external_buffer_acquire(out_gpu)?;
                for &(dst, ch_off, out_c) in outputs {
                    ane_k::unpack_f16_to_f32(
                        ctx,
                        &next,
                        out_gpu,
                        self.out_stride,
                        ch_off,
                        dst,
                        m,
                        out_c,
                    )?;
                }
                next.external_buffer_release(out_gpu)?;
                next.memory_barrier()?;
                Ok(next)
            }
            AneLinearBackend::MmapInPlace { in_map, out_map } => {
                while_ane_runs(&pass)?;
                pass.commit_wait()?;
                let in_f32 = read_tensor_f32_prefix(input, m * self.in_channels)?;
                // SAFETY: GPU pass finished and ANE is idle on `self.prog`.
                pack_f32_to_fp16_surface(
                    &in_f32,
                    m,
                    self.in_channels,
                    self.in_stride,
                    unsafe { in_map.as_mut_slice()? },
                )?;
                self.prog.exec_in_place()?;
                for &(dst, ch_off, out_c) in outputs {
                    let mut dst_f32 = vec![0.0f32; m * out_c];
                    // SAFETY: `exec_in_place` completed before reading output surface.
                    unpack_fp16_surface_slice_to_f32(
                        unsafe { out_map.as_slice() },
                        self.out_stride,
                        ch_off,
                        m,
                        out_c,
                        &mut dst_f32,
                    )?;
                    write_tensor_f32_prefix(dst, &dst_f32)?;
                }
                begin_pass(ctx)
            }
        }
    }

    /// Executes this linear or fused-subgraph program on row-major BF16 `input`
    /// (`[m, in_channels]`) and unpacks channel slices `(dst, ch_offset, out_c)`
    /// into row-major BF16 scratch tensors. Runs `while_ane_runs` on Borealis
    /// concurrently while ANE executes in `DmaBufSync` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bf16<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        m: usize,
        outputs: &[(&Tensor, usize, usize)],
        while_ane_runs: impl FnOnce(&ComputePass<'a>) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE BF16 run rows {m} outside compiled 1..={}",
            self.chunk_m
        );
        ensure!(input.dtype() == DType::BF16, "ANE BF16 input must be BF16");
        let need_in =
            m.checked_mul(self.in_channels).context("ANE BF16 input overflow")?;
        ensure!(
            input.numel() >= need_in,
            "ANE BF16 input has {} elems, need {need_in}",
            input.numel()
        );
        for &(dst, ch_off, out_c) in outputs {
            ensure!(out_c > 0, "ANE BF16 output slice must have out_c > 0");
            ensure!(dst.dtype() == DType::BF16, "ANE BF16 output must be BF16");
            let end_c = ch_off
                .checked_add(out_c)
                .context("ANE BF16 unpack channel slice overflow")?;
            ensure!(
                end_c <= self.out_channels,
                "ANE BF16 unpack slice {ch_off}..{end_c} exceeds out_channels {}",
                self.out_channels
            );
            let need_out = m.checked_mul(out_c).context("ANE BF16 output overflow")?;
            ensure!(
                dst.numel() >= need_out,
                "ANE BF16 output has {} elems, need {need_out}",
                dst.numel()
            );
        }
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync {
                in_gpu, out_gpu, sems, in_foreign, ..
            } => {
                let (sem_gpu_to_ane, sem_ane_to_gpu) = sems.next_pair();
                if in_foreign.load(Ordering::Acquire) {
                    pass.external_buffer_acquire(in_gpu)?;
                }
                ane_k::pack_bf16_to_f16(
                    ctx,
                    &pass,
                    input,
                    in_gpu,
                    m,
                    self.in_channels,
                    self.in_stride,
                )?;
                pass.external_buffer_release(in_gpu)?;
                pass.signal_external_semaphore(sem_gpu_to_ane)?;
                let pending = pass.commit()?;
                in_foreign.store(true, Ordering::Release);
                let guard = handoff_ane_sync(
                    &self.prog,
                    pending,
                    sem_gpu_to_ane,
                    sem_ane_to_gpu,
                    ring,
                    &self.quarantined,
                    "linear bf16",
                )?;

                let next = begin_pass(ctx)?;
                while_ane_runs(&next)?;
                next.wait_external_semaphore(sem_ane_to_gpu)?;
                guard.transfer_to_pass(&next);
                next.external_buffer_acquire(out_gpu)?;
                for &(dst, ch_off, out_c) in outputs {
                    ane_k::unpack_f16_to_bf16(
                        ctx,
                        &next,
                        out_gpu,
                        self.out_stride,
                        ch_off,
                        dst,
                        m,
                        out_c,
                    )?;
                }
                next.external_buffer_release(out_gpu)?;
                next.memory_barrier()?;
                Ok(next)
            }
            AneLinearBackend::MmapInPlace { in_map, out_map } => {
                while_ane_runs(&pass)?;
                pass.commit_wait()?;
                let in_u16: &[u16] = bytemuck::cast_slice(input.contents());
                ensure!(in_u16.len() >= need_in, "ANE BF16 input too small");
                let in_f32: Vec<f32> = in_u16[..need_in]
                    .iter()
                    .map(|&bits| {
                        clamp_bf16_for_fp16(half::bf16::from_bits(bits).to_f32())
                    })
                    .collect();
                // SAFETY: GPU pass finished and ANE is idle on `self.prog`.
                pack_f32_to_fp16_surface(
                    &in_f32,
                    m,
                    self.in_channels,
                    self.in_stride,
                    unsafe { in_map.as_mut_slice()? },
                )?;
                self.prog.exec_in_place()?;
                for &(dst, ch_off, out_c) in outputs {
                    let mut dst_f32 = vec![0.0f32; m * out_c];
                    // SAFETY: `exec_in_place` completed before reading output surface.
                    unpack_fp16_surface_slice_to_f32(
                        unsafe { out_map.as_slice() },
                        self.out_stride,
                        ch_off,
                        m,
                        out_c,
                        &mut dst_f32,
                    )?;
                    let out_bf16: Vec<u16> = dst_f32
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_bits())
                        .collect();
                    dst.view(0, &[m * out_c])?
                        .write_bytes(bytemuck::cast_slice(&out_bf16))?;
                }
                begin_pass(ctx)
            }
        }
    }

    /// Two-phase BF16 ANE launch (phase 1): packs `input` and submits this
    /// program to ANE, immediately returning a fresh GPU `ComputePass` on which
    /// independent GPU work (such as MoE routing + routed experts) can run
    /// concurrently, together with an [`AneKickHandle`] consumed by
    /// [`Self::finish_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn kick_bf16<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        m: usize,
    ) -> Result<(ComputePass<'a>, AneKickHandle)> {
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE BF16 kick rows {m} outside compiled 1..={}",
            self.chunk_m
        );
        ensure!(input.dtype() == DType::BF16, "ANE BF16 input must be BF16");
        let need_in =
            m.checked_mul(self.in_channels).context("ANE BF16 input overflow")?;
        ensure!(
            input.numel() >= need_in,
            "ANE BF16 input has {} elems, need {need_in}",
            input.numel()
        );
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync { in_gpu, sems, in_foreign, .. } => {
                let sem_slot = sems.alloc_slot();
                let (sem_gpu_to_ane, sem_ane_to_gpu) = sems.pair(sem_slot);
                if in_foreign.load(Ordering::Acquire) {
                    pass.external_buffer_acquire(in_gpu)?;
                }
                ane_k::pack_bf16_to_f16(
                    ctx,
                    &pass,
                    input,
                    in_gpu,
                    m,
                    self.in_channels,
                    self.in_stride,
                )?;
                pass.external_buffer_release(in_gpu)?;
                pass.signal_external_semaphore(sem_gpu_to_ane)?;
                let pending = pass.commit()?;
                in_foreign.store(true, Ordering::Release);
                let guard = handoff_ane_sync(
                    &self.prog,
                    pending,
                    sem_gpu_to_ane,
                    sem_ane_to_gpu,
                    ring,
                    &self.quarantined,
                    "kick bf16",
                )?;
                let handle =
                    AneKickHandle { m, sem_slot, quarantine: guard.into_flag() };
                Ok((begin_pass(ctx)?, handle))
            }
            AneLinearBackend::MmapInPlace { in_map, .. } => {
                pass.commit_wait()?;
                let in_u16: &[u16] = bytemuck::cast_slice(input.contents());
                ensure!(in_u16.len() >= need_in, "ANE BF16 input too small");
                let in_f32: Vec<f32> = in_u16[..need_in]
                    .iter()
                    .map(|&bits| {
                        clamp_bf16_for_fp16(half::bf16::from_bits(bits).to_f32())
                    })
                    .collect();
                // SAFETY: GPU pass finished and ANE is idle on `self.prog`.
                pack_f32_to_fp16_surface(
                    &in_f32,
                    m,
                    self.in_channels,
                    self.in_stride,
                    unsafe { in_map.as_mut_slice()? },
                )?;
                self.prog.exec_in_place()?;
                Ok((
                    begin_pass(ctx)?,
                    AneKickHandle { m, sem_slot: 0, quarantine: None },
                ))
            }
        }
    }

    /// Two-phase BF16 ANE launch (phase 2): consumes the [`AneKickHandle`]
    /// from [`Self::kick_bf16`], waits for the ANE completion fence, and
    /// unpacks the output surface into BF16 `dst`.
    pub fn finish_bf16(
        &mut self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &Tensor,
        handle: AneKickHandle,
    ) -> Result<()> {
        let out_c = self.out_channels;
        self.finish_bf16_slices(ctx, pass, &[(dst, 0, out_c)], handle)
    }

    /// Two-phase BF16 ANE launch (phase 2, multi-slice unpack): consumes the
    /// [`AneKickHandle`] from [`Self::kick_bf16`], waits for the ANE
    /// completion fence, and unpacks each `(dst, ch_off, out_c)` channel slice
    /// into row-major BF16 tensors.
    pub fn finish_bf16_slices(
        &mut self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        outputs: &[(&Tensor, usize, usize)],
        mut handle: AneKickHandle,
    ) -> Result<()> {
        let m = handle.m;
        let sem_slot = handle.sem_slot;
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE BF16 finish rows {m} outside compiled 1..={}",
            self.chunk_m
        );
        for &(dst, ch_off, out_c) in outputs {
            ensure!(out_c > 0, "ANE BF16 finish slice must have out_c > 0");
            ensure!(dst.dtype() == DType::BF16, "ANE BF16 finish expects BF16 dst");
            let end_c = ch_off
                .checked_add(out_c)
                .context("ANE BF16 unpack channel slice overflow")?;
            ensure!(
                end_c <= self.out_channels,
                "ANE BF16 unpack slice {ch_off}..{end_c} exceeds out_channels {}",
                self.out_channels
            );
            let need_out = m.checked_mul(out_c).context("ANE BF16 output overflow")?;
            ensure!(
                dst.numel() >= need_out,
                "ANE BF16 finish dst has {} elems, need {need_out}",
                dst.numel()
            );
        }
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync { out_gpu, sems, .. } => {
                let (_, sem_ane_to_gpu) = sems.pair(sem_slot);
                pass.wait_external_semaphore(sem_ane_to_gpu)?;
                handle.transfer_to_pass(pass);
                pass.external_buffer_acquire(out_gpu)?;
                for &(dst, ch_off, out_c) in outputs {
                    ane_k::unpack_f16_to_bf16(
                        ctx,
                        pass,
                        out_gpu,
                        self.out_stride,
                        ch_off,
                        dst,
                        m,
                        out_c,
                    )?;
                }
                pass.external_buffer_release(out_gpu)?;
                pass.memory_barrier()
            }
            AneLinearBackend::MmapInPlace { out_map, .. } => {
                handle.disarm();
                for &(dst, ch_off, out_c) in outputs {
                    let need_out = m * out_c;
                    let mut dst_f32 = vec![0.0f32; need_out];
                    // SAFETY: `exec_in_place` already completed in `kick_bf16`.
                    unpack_fp16_surface_slice_to_f32(
                        unsafe { out_map.as_slice() },
                        self.out_stride,
                        ch_off,
                        m,
                        out_c,
                        &mut dst_f32,
                    )?;
                    let out_bf16: Vec<u16> = dst_f32
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_bits())
                        .collect();
                    dst.view(0, &[need_out])?
                        .write_bytes(bytemuck::cast_slice(&out_bf16))?;
                }
                pass.memory_barrier()
            }
        }
    }

    /// Two-phase F32 ANE launch (phase 1): packs `input` (`[m, in_channels]`
    /// F32) and submits this program to ANE, returning a fresh GPU
    /// `ComputePass` on which independent GPU work (such as Gemma 4 MoE routing
    /// and routed experts) can run concurrently.
    #[allow(clippy::too_many_arguments)]
    pub fn kick_f32<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        m: usize,
    ) -> Result<(ComputePass<'a>, AneKickHandle)> {
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE F32 kick rows {m} outside compiled 1..={}",
            self.chunk_m
        );
        ensure!(input.dtype() == DType::F32, "ANE F32 input must be F32");
        let need_in =
            m.checked_mul(self.in_channels).context("ANE F32 input overflow")?;
        ensure!(
            input.numel() >= need_in,
            "ANE F32 input has {} elems, need {need_in}",
            input.numel()
        );
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync { in_gpu, sems, in_foreign, .. } => {
                let sem_slot = sems.alloc_slot();
                let (sem_gpu_to_ane, sem_ane_to_gpu) = sems.pair(sem_slot);
                if in_foreign.load(Ordering::Acquire) {
                    pass.external_buffer_acquire(in_gpu)?;
                }
                ane_k::pack_f32_to_f16(
                    ctx,
                    &pass,
                    input,
                    in_gpu,
                    m,
                    self.in_channels,
                    self.in_stride,
                )?;
                pass.external_buffer_release(in_gpu)?;
                pass.signal_external_semaphore(sem_gpu_to_ane)?;
                let pending = pass.commit()?;
                in_foreign.store(true, Ordering::Release);
                let guard = handoff_ane_sync(
                    &self.prog,
                    pending,
                    sem_gpu_to_ane,
                    sem_ane_to_gpu,
                    ring,
                    &self.quarantined,
                    "kick f32",
                )?;
                let handle =
                    AneKickHandle { m, sem_slot, quarantine: guard.into_flag() };
                Ok((begin_pass(ctx)?, handle))
            }
            AneLinearBackend::MmapInPlace { in_map, .. } => {
                pass.commit_wait()?;
                let in_f32 = read_tensor_f32_prefix(input, need_in)?;
                // SAFETY: GPU pass finished and ANE is idle on `self.prog`.
                pack_f32_to_fp16_surface(
                    &in_f32,
                    m,
                    self.in_channels,
                    self.in_stride,
                    unsafe { in_map.as_mut_slice()? },
                )?;
                self.prog.exec_in_place()?;
                Ok((
                    begin_pass(ctx)?,
                    AneKickHandle { m, sem_slot: 0, quarantine: None },
                ))
            }
        }
    }

    /// Two-phase F32 ANE launch (phase 2): consumes the [`AneKickHandle`]
    /// from [`Self::kick_f32`], waits for the ANE completion fence, and unpacks
    /// the output surface into F32 `dst`.
    pub fn finish_f32(
        &mut self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        dst: &Tensor,
        handle: AneKickHandle,
    ) -> Result<()> {
        self.finish_f32_slices(ctx, pass, &[(dst, 0, self.out_channels)], handle)
    }

    /// Join a fused projection once and unpack its separate channel ranges
    /// directly into the tensors consumed by the next GPU kernels.
    pub(crate) fn finish_f32_slices(
        &mut self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        outputs: &[(&Tensor, usize, usize)],
        mut handle: AneKickHandle,
    ) -> Result<()> {
        let m = handle.m;
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE F32 finish rows {m} outside compiled 1..={}",
            self.chunk_m
        );
        for &(dst, offset, width) in outputs {
            ensure!(
                width > 0
                    && offset
                        .checked_add(width)
                        .is_some_and(|n| n <= self.out_channels)
                    && dst.dtype() == DType::F32
                    && dst.numel() / width >= m,
                "invalid ANE F32 output slice"
            );
        }
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync { out_gpu, sems, .. } => {
                let (_, sem_ane_to_gpu) = sems.pair(handle.sem_slot);
                pass.wait_external_semaphore(sem_ane_to_gpu)?;
                handle.transfer_to_pass(pass);
                pass.external_buffer_acquire(out_gpu)?;
                for &(dst, offset, width) in outputs {
                    ane_k::unpack_f16_to_f32(
                        ctx,
                        pass,
                        out_gpu,
                        self.out_stride,
                        offset,
                        dst,
                        m,
                        width,
                    )?;
                }
                pass.external_buffer_release(out_gpu)?;
                pass.memory_barrier()
            }
            AneLinearBackend::MmapInPlace { out_map, .. } => {
                handle.disarm();
                for &(dst, offset, width) in outputs {
                    let mut dst_f32 = vec![0.0f32; m * width];
                    // SAFETY: `exec_in_place` completed before reading output.
                    unpack_fp16_surface_slice_to_f32(
                        unsafe { out_map.as_slice() },
                        self.out_stride,
                        offset,
                        m,
                        width,
                        &mut dst_f32,
                    )?;
                    write_tensor_f32_prefix(dst, &dst_f32)?;
                }
                Ok(())
            }
        }
    }

    /// Two-phase F32 ANE join with fused unpack-accumulate: waits on the ANE
    /// completion fence and adds the ANE output directly into `dst`
    /// (`dst += y_ane`) in place, without an extra scratch buffer or add pass.
    ///
    /// On `DmaBufSync`, callers may encode independent GPU work (such as the
    /// complementary `I_gpu` FFN slice) onto `pass` before calling this
    /// method; `wait_external_semaphore` splits the command buffer so the GPU
    /// executes that work concurrently with the ANE.
    pub(crate) fn finish_f32_add<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        dst: &Tensor,
        mut handle: AneKickHandle,
    ) -> Result<ComputePass<'a>> {
        let m = handle.m;
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE F32 finish_add rows {m} outside compiled 1..={}",
            self.chunk_m
        );
        let width = self.out_channels;
        ensure!(
            dst.dtype() == DType::F32 && dst.numel() / width >= m,
            "invalid ANE F32 accumulate output tensor"
        );
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync { out_gpu, sems, .. } => {
                let (_, sem_ane_to_gpu) = sems.pair(handle.sem_slot);
                pass.wait_external_semaphore(sem_ane_to_gpu)?;
                handle.transfer_to_pass(&pass);
                pass.external_buffer_acquire(out_gpu)?;
                ane_k::unpack_add_f16_to_f32(
                    ctx,
                    &pass,
                    out_gpu,
                    self.out_stride,
                    0,
                    dst,
                    m,
                    width,
                )?;
                pass.external_buffer_release(out_gpu)?;
                pass.memory_barrier()?;
                Ok(pass)
            }
            AneLinearBackend::MmapInPlace { out_map, .. } => {
                handle.disarm();
                pass.commit_wait()?;
                let len = m * width;
                let mut ane_f32 = vec![0.0f32; len];
                // SAFETY: `exec_in_place` completed before reading output.
                unpack_fp16_surface_slice_to_f32(
                    unsafe { out_map.as_slice() },
                    self.out_stride,
                    0,
                    m,
                    width,
                    &mut ane_f32,
                )?;
                let mut acc = read_tensor_f32_prefix(dst, len)?;
                for (a, b) in acc.iter_mut().zip(&ane_f32) {
                    *a += *b;
                }
                write_tensor_f32_prefix(dst, &acc)?;
                begin_pass(ctx)
            }
        }
    }

    /// Runs `[total_m, in_channels] -> [total_m, out_channels]` directly over
    /// row-major BF16 GPU tensors in chunks of at most `chunk_m`, chaining
    /// Borealis <-> ANE in-kernel via `dma-buf` + `SYNC_FD`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bf16_chunked<'a>(
        &mut self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        input: &Tensor,
        output: &Tensor,
        total_m: usize,
        chunk_m: usize,
    ) -> Result<ComputePass<'a>> {
        ensure!(total_m > 0 && chunk_m > 0, "ANE BF16 run with empty m");
        ensure!(
            input.dtype() == DType::BF16 && output.dtype() == DType::BF16,
            "run_bf16_chunked expects BF16 tensors"
        );
        let need_in = total_m
            .checked_mul(self.in_channels)
            .context("ANE BF16 input size overflow")?;
        let need_out = total_m
            .checked_mul(self.out_channels)
            .context("ANE BF16 output size overflow")?;
        ensure!(
            input.numel() >= need_in && output.numel() >= need_out,
            "ANE BF16 tensor too small (in {} < {need_in} or out {} < {need_out})",
            input.numel(),
            output.numel()
        );
        self.ensure_healthy()?;

        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let mut row_off = 0usize;
        while row_off < total_m {
            let cm = (total_m - row_off).min(chunk_m);
            match &mut self.backend {
                AneLinearBackend::DmaBufSync {
                    in_gpu,
                    out_gpu,
                    sems,
                    in_foreign,
                    ..
                } => {
                    let (sem_gpu_to_ane, sem_ane_to_gpu) = sems.next_pair();
                    if in_foreign.load(Ordering::Acquire) {
                        pass.external_buffer_acquire(in_gpu)?;
                    }
                    crate::kernels::mistral_embed::ane_pack_bf16_to_f16(
                        ctx,
                        &pass,
                        input,
                        in_gpu,
                        row_off,
                        cm,
                        self.in_channels,
                        self.in_stride,
                    )?;
                    pass.external_buffer_release(in_gpu)?;
                    pass.signal_external_semaphore(sem_gpu_to_ane)?;
                    let pending = pass.commit()?;
                    in_foreign.store(true, Ordering::Release);
                    let guard = handoff_ane_sync(
                        &self.prog,
                        pending,
                        sem_gpu_to_ane,
                        sem_ane_to_gpu,
                        ring,
                        &self.quarantined,
                        "linear bf16 chunked",
                    )?;

                    let next = begin_pass(ctx)?;
                    next.wait_external_semaphore(sem_ane_to_gpu)?;
                    guard.transfer_to_pass(&next);
                    next.external_buffer_acquire(out_gpu)?;
                    crate::kernels::mistral_embed::ane_unpack_f16_to_bf16(
                        ctx,
                        &next,
                        out_gpu,
                        self.out_stride,
                        output,
                        row_off,
                        cm,
                        self.out_channels,
                    )?;
                    next.external_buffer_release(out_gpu)?;
                    next.memory_barrier()?;
                    if row_off + cm < total_m && need_retire {
                        next.commit_wait()?;
                        ring.drain()?;
                        pass = begin_pass(ctx)?;
                    } else {
                        pass = next;
                    }
                }
                AneLinearBackend::MmapInPlace { in_map, out_map } => {
                    pass.commit_wait()?;
                    let in_bytes = input.contents();
                    let in_u16: &[u16] = bytemuck::cast_slice(in_bytes);
                    let mut in_f32 = vec![0.0f32; cm * self.in_channels];
                    let base = row_off * self.in_channels;
                    for (dst, &bits) in in_f32
                        .iter_mut()
                        .zip(in_u16[base..base + cm * self.in_channels].iter())
                    {
                        *dst = half::bf16::from_bits(bits).to_f32();
                    }
                    // SAFETY: GPU pass finished and ANE is idle on `self.prog`.
                    pack_f32_to_fp16_surface(
                        &in_f32,
                        cm,
                        self.in_channels,
                        self.in_stride,
                        unsafe { in_map.as_mut_slice()? },
                    )?;
                    self.prog.exec_in_place()?;
                    let mut out_f32 = vec![0.0f32; cm * self.out_channels];
                    // SAFETY: `exec_in_place` completed before reading output surface.
                    unpack_fp16_surface_slice_to_f32(
                        unsafe { out_map.as_slice() },
                        self.out_stride,
                        0,
                        cm,
                        self.out_channels,
                        &mut out_f32,
                    )?;
                    let out_bf16: Vec<u16> = out_f32
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_bits())
                        .collect();
                    output
                        .view(row_off * self.out_channels, &[cm, self.out_channels])?
                        .write_bytes(bytemuck::cast_slice(&out_bf16))?;
                    pass = begin_pass(ctx)?;
                }
            }
            row_off += cm;
        }
        Ok(pass)
    }

    /// Acquires the ANE input `dma-buf` surface on `pass` (if currently owned by
    /// the foreign ANE queue) and returns `(in_gpu, in_stride_bytes)` so a caller
    /// can write directly into it with a fused GPU kernel (e.g. `rmsnorm_to_ane_f16`).
    pub fn acquire_dmabuf_input<'a>(
        &mut self,
        pass: &ComputePass<'a>,
    ) -> Result<(&crate::metal::GpuBuffer, usize)> {
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync { in_gpu, in_foreign, .. } => {
                if in_foreign.load(Ordering::Acquire) {
                    pass.external_buffer_acquire(in_gpu)?;
                }
                Ok((in_gpu, self.in_stride))
            }
            AneLinearBackend::MmapInPlace { .. } => {
                bail!("acquire_dmabuf_input requires DmaBufSync backend")
            }
        }
    }

    /// Releases the ANE input surface, commits `pass` with `sem_gpu_to_ane`,
    /// runs `H16_EXEC_SYNC`, imports the ANE completion fence, opens a new GPU
    /// pass waiting on it, and acquires `out_gpu` so a caller can consume the
    /// output directly with a fused GPU kernel.
    pub fn launch_dmabuf_sync<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
    ) -> Result<(ComputePass<'a>, &crate::metal::GpuBuffer, usize)> {
        self.ensure_healthy()?;
        match &mut self.backend {
            AneLinearBackend::DmaBufSync {
                in_gpu, out_gpu, sems, in_foreign, ..
            } => {
                let (sem_gpu_to_ane, sem_ane_to_gpu) = sems.next_pair();
                pass.external_buffer_release(in_gpu)?;
                pass.signal_external_semaphore(sem_gpu_to_ane)?;
                let pending = pass.commit()?;
                in_foreign.store(true, Ordering::Release);
                let guard = handoff_ane_sync(
                    &self.prog,
                    pending,
                    sem_gpu_to_ane,
                    sem_ane_to_gpu,
                    ring,
                    &self.quarantined,
                    "launch_dmabuf_sync",
                )?;

                let next = begin_pass(ctx)?;
                next.wait_external_semaphore(sem_ane_to_gpu)?;
                guard.transfer_to_pass(&next);
                next.external_buffer_acquire(out_gpu)?;
                Ok((next, out_gpu, self.out_stride))
            }
            AneLinearBackend::MmapInPlace { .. } => {
                bail!("launch_dmabuf_sync requires DmaBufSync backend")
            }
        }
    }

    /// Releases the ANE output `dma-buf` surface back to the foreign queue and
    /// inserts a compute memory barrier.
    pub fn release_dmabuf_output(&self, pass: &ComputePass<'_>) -> Result<()> {
        match &self.backend {
            AneLinearBackend::DmaBufSync { out_gpu, .. } => {
                pass.external_buffer_release(out_gpu)?;
                pass.memory_barrier()?;
                Ok(())
            }
            AneLinearBackend::MmapInPlace { .. } => {
                bail!("release_dmabuf_output requires DmaBufSync backend")
            }
        }
    }
}

fn read_tensor_f32_prefix(t: &Tensor, len: usize) -> Result<Vec<f32>> {
    ensure!(t.dtype() == DType::F32, "expected F32 tensor");
    ensure!(
        t.numel() >= len,
        "ANE F32 tensor read out of bounds (len {len} > numel {})",
        t.numel()
    );
    t.view(0, &[len])?.to_f32()
}

fn write_tensor_f32_prefix(t: &Tensor, src: &[f32]) -> Result<()> {
    ensure!(t.dtype() == DType::F32, "expected F32 tensor");
    ensure!(
        t.numel() >= src.len(),
        "ANE F32 tensor write out of bounds (len {} > numel {})",
        src.len(),
        t.numel()
    );
    t.view(0, &[src.len()])?.write_bytes(bytemuck::cast_slice(src))
}

#[allow(clippy::large_enum_variant)]
enum GateUpProj {
    Fused(AneLinear),
    Split { gate: AneLinear, up: AneLinear },
}

#[allow(clippy::large_enum_variant)]
enum AneFfnLayer {
    /// Single fused SwiGLU subgraph (`gate -> SiLU -> up -> PE mul -> down`)
    /// executing entirely on ANE with L2-resident intermediates and `__DATA,__bss`
    /// scratch.
    FusedSubgraph(AneLinear),
    /// Split fallback (`gate_up` -> GPU/CPU SwiGLU -> `down`).
    Split { gate_up: GateUpProj, down: AneLinear },
}

impl AneFfnLayer {
    fn is_healthy(&self) -> bool {
        match self {
            Self::FusedSubgraph(lin) => lin.is_healthy(),
            Self::Split { gate_up, down } => {
                let gu_ok = match gate_up {
                    GateUpProj::Fused(lin) => lin.is_healthy(),
                    GateUpProj::Split { gate, up } => {
                        gate.is_healthy() && up.is_healthy()
                    }
                };
                gu_ok && down.is_healthy()
            }
        }
    }
}

struct AneMixerLayer {
    in_proj: Option<AneLinear>,
    out_proj: Option<AneLinear>,
}

/// Collection of ANE-resident dense SwiGLU FFN layers (prefix `0..ffn_layers.len()`)
/// and optional per-layer mixer dense projections (`mixer_layers[il]`).
pub struct AneDenseFfn {
    pub chunk_m: usize,
    pub min_rows: usize,
    pub hidden: usize,
    pub ff: usize,
    /// Intermediate channels executed on ANE (`0..i_ane`).
    pub i_ane: usize,
    /// Complementary intermediate channels executed concurrently on Borealis
    /// Vulkan (`i_ane..ff`, `i_ane + i_gpu == ff`).
    pub i_gpu: usize,
    pub split_policy: calibration::SplitPolicy,
    /// Calibrated per-chip default ANE share for auto channel-split ratios.
    pub default_ane_share: f64,
    /// Per-chip default ANE share for token-row split fallback (kept distinct
    /// from calibrated channel fraction).
    default_token_ane_share: f64,
    pub quant: AneQuant,
    pub dmabuf_sync: bool,
    ffn_layers: Vec<std::cell::RefCell<AneFfnLayer>>,
    mixer_layers: Vec<Option<std::cell::RefCell<AneMixerLayer>>>,
}

fn read_gguf_raw(
    file: &mut File,
    gguf: &Gguf,
    name: &str,
) -> Result<(GgmlType, Vec<u8>, usize)> {
    let info = gguf.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    file.seek(SeekFrom::Start(info.offset))?;
    let mut raw = vec![0u8; usize::try_from(info.bytes)?];
    file.read_exact(&mut raw)?;
    let numel = info
        .row_len()
        .checked_mul(info.rows())
        .ok_or_else(|| anyhow!("tensor {name} element count overflow"))?;
    Ok((info.ty, raw, numel))
}

fn read_gguf_f32(file: &mut File, gguf: &Gguf, name: &str) -> Result<Vec<f32>> {
    let (ty, raw, numel) = read_gguf_raw(file, gguf, name)?;
    let mut out = vec![0.0f32; numel];
    crate::gguf::dequantize(ty, &raw, &mut out)?;
    Ok(out)
}

/// Compiles a dense linear weight matrix `[n, k]` (and optional bias `[n]`)
/// into an ABI v3 `.hwx` program for `chip` with the requested quantization.
pub fn compile_weights_with_bias(
    chip: u32,
    quant: AneQuant,
    m: usize,
    k: usize,
    n: usize,
    w_f32: &[f32],
    bias_f32: Option<&[f32]>,
) -> Result<Vec<u8>> {
    let bias_f16: Option<Vec<u16>> =
        bias_f32.map(|b| b.iter().map(|&v| f16::from_f32(v).to_bits()).collect());
    let compiled = match quant {
        AneQuant::Int4 => {
            let (codes, scales) = quantize_weights_per_channel_int4(w_f32, n, k)?;
            compile_linear_int4(chip, m, k, n, &codes, &scales, bias_f16.as_deref())?
        }
        AneQuant::Int8 => {
            let (codes, scales) = quantize_weights_per_channel_int8(w_f32, n, k)?;
            compile_linear_int8(chip, m, k, n, &codes, &scales, bias_f16.as_deref())?
        }
        AneQuant::Fp16 => {
            let w_f16: Vec<u16> =
                w_f32.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            compile_linear_fp16(chip, m, k, n, &w_f16, bias_f16.as_deref())?
        }
    };
    Ok(compiled.hwx)
}

fn compile_weights(
    chip: u32,
    quant: AneQuant,
    m: usize,
    k: usize,
    n: usize,
    w_f32: &[f32],
) -> Result<Vec<u8>> {
    compile_weights_with_bias(chip, quant, m, k, n, w_f32, None)
}

/// Compiles a full dense SwiGLU FFN (`gate`, `up`, `down`) into a single
/// multi-op ABI v3 `.hwx` subgraph program.
#[allow(clippy::too_many_arguments)]
pub fn compile_swiglu_ffn_weights(
    chip: u32,
    quant: AneQuant,
    m: usize,
    hidden: usize,
    ff: usize,
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
) -> Result<Vec<u8>> {
    compile_gated_ffn_weights(
        chip, quant, m, hidden, ff, gate_f32, up_f32, down_f32, false,
    )
}

/// Compiles a full dense GeGLU FFN (`gate`, `up`, `down` with tanh-GELU) into
/// a single multi-op ABI v3 `.hwx` subgraph program.
#[allow(clippy::too_many_arguments)]
pub fn compile_geglu_ffn_weights(
    chip: u32,
    quant: AneQuant,
    m: usize,
    hidden: usize,
    ff: usize,
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
) -> Result<Vec<u8>> {
    compile_gated_ffn_weights(
        chip, quant, m, hidden, ff, gate_f32, up_f32, down_f32, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_gated_ffn_weights(
    chip: u32,
    quant: AneQuant,
    m: usize,
    hidden: usize,
    ff: usize,
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
    geglu: bool,
) -> Result<Vec<u8>> {
    let kind = if geglu { "GeGLU" } else { "SwiGLU" };
    ensure!(
        m > 0 && hidden > 0 && ff > 0,
        "{kind} FFN dimensions must be non-zero (m={m}, hidden={hidden}, ff={ff})"
    );
    let expected = ff
        .checked_mul(hidden)
        .ok_or_else(|| anyhow!("{kind} FFN weight size overflow ({ff} x {hidden})"))?;
    ensure!(
        gate_f32.len() == expected
            && up_f32.len() == expected
            && down_f32.len() == expected,
        "{kind} FFN weight len mismatch (gate={}, up={}, down={}, expected={expected})",
        gate_f32.len(),
        up_f32.len(),
        down_f32.len(),
    );
    let compile = if geglu { compile_geglu_ffn } else { compile_swiglu_ffn };
    let compiled = match quant {
        AneQuant::Int4 => {
            let (g_c, g_s) = quantize_weights_per_channel_int4(gate_f32, ff, hidden)?;
            let (u_c, u_s) = quantize_weights_per_channel_int4(up_f32, ff, hidden)?;
            let (d_c, d_s) = quantize_weights_per_channel_int4(down_f32, hidden, ff)?;
            compile(
                chip,
                m,
                hidden,
                ff,
                WeightMatrix::Int4 { codes: &g_c, scales: &g_s, bias: None },
                WeightMatrix::Int4 { codes: &u_c, scales: &u_s, bias: None },
                WeightMatrix::Int4 { codes: &d_c, scales: &d_s, bias: None },
            )?
        }
        AneQuant::Int8 => {
            let (g_c, g_s) = quantize_weights_per_channel_int8(gate_f32, ff, hidden)?;
            let (u_c, u_s) = quantize_weights_per_channel_int8(up_f32, ff, hidden)?;
            let (d_c, d_s) = quantize_weights_per_channel_int8(down_f32, hidden, ff)?;
            compile(
                chip,
                m,
                hidden,
                ff,
                WeightMatrix::Int8 { codes: &g_c, scales: &g_s, bias: None },
                WeightMatrix::Int8 { codes: &u_c, scales: &u_s, bias: None },
                WeightMatrix::Int8 { codes: &d_c, scales: &d_s, bias: None },
            )?
        }
        AneQuant::Fp16 => {
            let g_f16: Vec<u16> =
                gate_f32.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let u_f16: Vec<u16> =
                up_f32.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let d_f16: Vec<u16> =
                down_f32.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            compile(
                chip,
                m,
                hidden,
                ff,
                WeightMatrix::Fp16 { weights: &g_f16, bias: None },
                WeightMatrix::Fp16 { weights: &u_f16, bias: None },
                WeightMatrix::Fp16 { weights: &d_f16, bias: None },
            )?
        }
    };
    Ok(compiled.hwx)
}

/// Compiles a full GELU-ERF MLP (`up` + optional bias -> GELU -> `down` +
/// optional bias) into a single multi-op ABI v3 `.hwx` subgraph program.
#[allow(clippy::too_many_arguments)]
pub fn compile_gelu_mlp_weights(
    chip: u32,
    quant: AneQuant,
    m: usize,
    in_c: usize,
    mid_c: usize,
    out_c: usize,
    up_f32: &[f32],
    up_bias_f32: Option<&[f32]>,
    down_f32: &[f32],
    down_bias_f32: Option<&[f32]>,
) -> Result<Vec<u8>> {
    ensure!(
        m > 0 && in_c > 0 && mid_c > 0 && out_c > 0,
        "GELU MLP dimensions must be non-zero (m={m}, in_c={in_c}, mid_c={mid_c}, out_c={out_c})"
    );
    let up_expected = mid_c.checked_mul(in_c).ok_or_else(|| {
        anyhow!("GELU MLP up weight size overflow ({mid_c} x {in_c})")
    })?;
    let down_expected = out_c.checked_mul(mid_c).ok_or_else(|| {
        anyhow!("GELU MLP down weight size overflow ({out_c} x {mid_c})")
    })?;
    ensure!(
        up_f32.len() == up_expected,
        "GELU MLP up weight len {} != {up_expected}",
        up_f32.len()
    );
    ensure!(
        down_f32.len() == down_expected,
        "GELU MLP down weight len {} != {down_expected}",
        down_f32.len()
    );
    if let Some(b) = up_bias_f32 {
        ensure!(b.len() == mid_c, "GELU MLP up bias len {} != {mid_c}", b.len());
    }
    if let Some(b) = down_bias_f32 {
        ensure!(b.len() == out_c, "GELU MLP down bias len {} != {out_c}", b.len());
    }
    let up_bias_f16: Option<Vec<u16>> =
        up_bias_f32.map(|b| b.iter().map(|&v| f16::from_f32(v).to_bits()).collect());
    let down_bias_f16: Option<Vec<u16>> =
        down_bias_f32.map(|b| b.iter().map(|&v| f16::from_f32(v).to_bits()).collect());
    let compiled = match quant {
        AneQuant::Int4 => {
            let (u_c, u_s) = quantize_weights_per_channel_int4(up_f32, mid_c, in_c)?;
            let (d_c, d_s) = quantize_weights_per_channel_int4(down_f32, out_c, mid_c)?;
            compile_gelu_mlp(
                chip,
                m,
                in_c,
                mid_c,
                out_c,
                WeightMatrix::Int4 {
                    codes: &u_c,
                    scales: &u_s,
                    bias: up_bias_f16.as_deref(),
                },
                WeightMatrix::Int4 {
                    codes: &d_c,
                    scales: &d_s,
                    bias: down_bias_f16.as_deref(),
                },
            )?
        }
        AneQuant::Int8 => {
            let (u_c, u_s) = quantize_weights_per_channel_int8(up_f32, mid_c, in_c)?;
            let (d_c, d_s) = quantize_weights_per_channel_int8(down_f32, out_c, mid_c)?;
            compile_gelu_mlp(
                chip,
                m,
                in_c,
                mid_c,
                out_c,
                WeightMatrix::Int8 {
                    codes: &u_c,
                    scales: &u_s,
                    bias: up_bias_f16.as_deref(),
                },
                WeightMatrix::Int8 {
                    codes: &d_c,
                    scales: &d_s,
                    bias: down_bias_f16.as_deref(),
                },
            )?
        }
        AneQuant::Fp16 => {
            let u_f16: Vec<u16> =
                up_f32.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let d_f16: Vec<u16> =
                down_f32.par_iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            compile_gelu_mlp(
                chip,
                m,
                in_c,
                mid_c,
                out_c,
                WeightMatrix::Fp16 { weights: &u_f16, bias: up_bias_f16.as_deref() },
                WeightMatrix::Fp16 { weights: &d_f16, bias: down_bias_f16.as_deref() },
            )?
        }
    };
    Ok(compiled.hwx)
}

/// Resolved ANE dense FFN setup shared between startup calibration
/// (`engine::tune`) and full-model loading (`AneDenseFfn::maybe_load`).
pub(crate) struct DenseFfnPlan {
    pub dev: AneDeviceInfo,
    pub dmabuf_sync: bool,
    pub no_subgraph: bool,
    pub prefill_cfg: AnePrefillConfig,
    pub chunk_m: usize,
    pub min_rows: usize,
    pub max_layers: usize,
    pub layers_pinned: bool,
    pub max_mixer_layers: usize,
    pub split_policy: calibration::SplitPolicy,
    pub explicit_calibrate: bool,
    pub default_ane_share: f64,
    pub default_token_ane_share: f64,
    pub split_unit: usize,
    pub rep_layer: usize,
    pub gate_ty: Option<GgmlType>,
    pub up_ty: Option<GgmlType>,
    pub down_ty: Option<GgmlType>,
    pub cache_key: calibration::AneChannelCacheKey,
}

impl DenseFfnPlan {
    /// Returns true when this configuration is eligible for measured two-point
    /// channel-split calibration (requires `dma-buf`+`SYNC_FD` overlap, fused
    /// subgraph path, `SplitPolicy::Auto`, and at least 3 aligned channel units).
    pub(crate) fn can_calibrate_channel_split(&self, ff: usize) -> bool {
        self.dmabuf_sync
            && !self.no_subgraph
            && calibration::policy_allows_calibration(self.split_policy)
            && self.max_layers > 0
            && self.split_unit > 0
            && ff.is_multiple_of(self.split_unit)
            && self.gate_ty.is_some()
            && self.up_ty.is_some()
            && self.down_ty.is_some()
            && calibration::probe_unit_pair((ff / self.split_unit) as u32).is_some()
    }
}

fn representative_ffn_layer(
    gguf: &Gguf,
    max_layers: usize,
) -> (usize, Option<(GgmlType, GgmlType, GgmlType)>) {
    let mut counts: Vec<((GgmlType, GgmlType, GgmlType), usize, usize)> = Vec::new();
    for il in 0..max_layers {
        let Some(g) = gguf.tensor(&format!("blk.{il}.ffn_gate.weight")) else {
            continue;
        };
        let Some(u) = gguf.tensor(&format!("blk.{il}.ffn_up.weight")) else {
            continue;
        };
        let Some(d) = gguf.tensor(&format!("blk.{il}.ffn_down.weight")) else {
            continue;
        };
        let triple = (g.ty, u.ty, d.ty);
        if let Some(entry) = counts.iter_mut().find(|(t, _, _)| *t == triple) {
            entry.1 += 1;
        } else {
            counts.push((triple, 1, il));
        }
    }
    // Pick the modal quantization triple, breaking equal-count ties toward the
    // lowest layer index for deterministic selection.
    if let Some(&(triple, _, modal_layer_idx)) =
        counts.iter().max_by_key(|(_, c, idx)| (*c, std::cmp::Reverse(*idx)))
    {
        (modal_layer_idx, Some(triple))
    } else {
        (0, None)
    }
}

fn channel_probe_env_tuning() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for name in
        ["LILY_BF16_GEMM", "LILY_G16_KERNELS", "LILY_M8_PINGPONG", "LILY_QG_M8_F16"]
    {
        if let Ok(val) = std::env::var(name) {
            out.push((name.to_owned(), val));
        }
    }
    out.sort_unstable();
    out
}

/// Probes device capabilities, parses ANE FFN environment overrides, and builds
/// the cache key for measured channel-split calibration without loading any
/// weights.
pub(crate) fn plan_dense_ffn(
    ctx: &MetalContext,
    gguf: &Gguf,
    cfg: &Qwen36Config,
) -> Result<Option<DenseFfnPlan>> {
    let env_prefill = std::env::var("LILY_ANE_PREFILL").ok();
    let env_mixer = std::env::var("LILY_ANE_PREFILL_MIXER").ok();
    if let Some(raw) = env_prefill.as_deref()
        && parse_prefill_env(Some(raw), env_mixer.as_deref()).is_none()
    {
        return Ok(None);
    }

    let no_dmabuf = std::env::var("LILY_ANE_NO_DMABUF")
        .ok()
        .and_then(|v| parse_bool_env(&v))
        .unwrap_or(false);
    let no_subgraph = std::env::var("LILY_ANE_NO_SUBGRAPH")
        .ok()
        .and_then(|v| parse_bool_env(&v))
        .unwrap_or(false);

    let devs = match probe_devices() {
        Ok(d) => d,
        Err(e) => {
            if env_prefill.is_some() {
                eprintln!("ane_ffn: probing /dev/accel failed ({e:#}); staying on GPU");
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
                "ane_ffn: no healthy ABI v3 H16/H17 ANE node found; staying on GPU"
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
    let Some(prefill_cfg) = resolve_prefill_config(
        env_prefill.as_deref(),
        env_mixer.as_deref(),
        auto_supported,
    ) else {
        return Ok(None);
    };
    let n_layer = cfg.n_layer;
    let hidden = cfg.hidden;
    let ff = cfg.ff_dense;

    let default_chunk_m = if dmabuf_sync && dev.supports_h16_external_surfaces() {
        DEFAULT_SHARED_POOL_CHUNK_M
    } else {
        DEFAULT_CHUNK_M
    };
    let chunk_m = std::env::var("LILY_ANE_PREFILL_M")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_chunk_m);
    let min_rows = std::env::var("LILY_ANE_PREFILL_MIN_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MIN_ROWS);
    let explicit_layers = std::env::var("LILY_ANE_PREFILL_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let max_layers = explicit_layers.unwrap_or(n_layer).min(n_layer);
    let max_mixer_layers = std::env::var("LILY_ANE_PREFILL_MIXER_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(max_layers)
        .min(n_layer);

    let split_policy = match calibration::gpu_split_policy_from_env() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("ane_ffn: {e:#}; keeping full ANE FFN");
            calibration::SplitPolicy::FullAne
        }
    };
    if split_policy == calibration::SplitPolicy::GpuOnly {
        eprintln!("ane_ffn: LILY_ANE_GPU_SPLIT=0.0; staying on GPU");
        return Ok(None);
    }
    let explicit_calibrate = calibration::explicit_calibrate_from_env();
    let default_ane_share =
        calibration::default_auto_ane_share(dev.chip_family, ctx.matrix_units());
    let default_token_ane_share =
        calibration::default_token_split_ane_share(dev.chip_family, ctx.matrix_units());

    // Align `i_ane` to both ANE tiling and every loaded layer's `ffn_down`
    // GGUF block size so the GPU slice `down[:, i_ane..ff]` is a lossless,
    // zero-requant raw-block copy even on mixed-quant checkpoints.
    let mut down_block_values = 1usize;
    for il in 0..max_layers {
        let name = format!("blk.{il}.ffn_down.weight");
        if let Some(info) = gguf.tensor(&name) {
            let bv = info.ty.block_values();
            down_block_values = calibration::lcm(down_block_values, bv).unwrap_or(bv);
        }
    }
    let split_unit = calibration::ane_split_unit(ff, down_block_values);
    let (rep_layer, rep_tys) = representative_ffn_layer(gguf, max_layers);
    let (gate_ty, up_ty, down_ty) = match rep_tys {
        Some((g, u, d)) => (Some(g), Some(u), Some(d)),
        None => (None, None, None),
    };
    let fmt_ty = |t: Option<GgmlType>| {
        t.map_or_else(|| "none".to_owned(), |ty| format!("{ty:?}"))
    };
    let cache_key = calibration::AneChannelCacheKey {
        vk_fingerprint: ctx.calibration_fingerprint(),
        ane_driver_name: dev.driver_name.clone(),
        ane_driver_desc: dev.driver_desc.clone(),
        ane_drm_major: dev.drm_major,
        ane_drm_minor: dev.drm_minor,
        ane_abi_version: dev.abi_version,
        ane_chip_family: dev.chip_family,
        ane_cap_flags: dev.cap_flags,
        dmabuf_sync,
        no_subgraph,
        chunk_m,
        ane_quant: prefill_cfg.quant.name().to_owned(),
        hidden,
        ff,
        split_unit,
        gate_ty: fmt_ty(gate_ty),
        up_ty: fmt_ty(up_ty),
        down_ty: fmt_ty(down_ty),
        env_tuning: channel_probe_env_tuning(),
    };

    Ok(Some(DenseFfnPlan {
        dev,
        dmabuf_sync,
        no_subgraph,
        prefill_cfg,
        chunk_m,
        min_rows,
        max_layers,
        layers_pinned: explicit_layers.is_some(),
        max_mixer_layers,
        split_policy,
        explicit_calibrate,
        default_ane_share,
        default_token_ane_share,
        split_unit,
        rep_layer,
        gate_ty,
        up_ty,
        down_ty,
        cache_key,
    }))
}

fn dispatch_probe_qweight(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    if q.ty == GgmlType::Bf16 && q.row_bytes == q.cols * 2 {
        if !ctx.matrix_units() && !ctx.matrix8_bf16() && q.cols.is_multiple_of(32) {
            return qwen_gguf::sgemm_part(ctx, pass, x, q, y, m, q.cols, q.rows, 0);
        }
        let x2 = x.view(0, &[m, q.cols])?;
        return gemm::gemm_bf16_nt_raw(ctx, pass, &x2, q, y);
    }
    ensure!(
        qwen_gguf::sgemm_supports_type(q.ty) && q.cols.is_multiple_of(32),
        "unsupported GGUF weight type {:?} (cols={}) for ANE channel probe",
        q.ty,
        q.cols
    );
    qwen_gguf::sgemm_part(ctx, pass, x, q, y, m, q.cols, q.rows, 0)
}

#[allow(clippy::too_many_arguments)]
fn encode_probe_gpu_ffn(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &QWeight,
    up: &QWeight,
    down: &QWeight,
    inp_bf: &Tensor,
    sg: &Tensor,
    su: &Tensor,
    sa: &Tensor,
    so_bf: &Tensor,
    cast_out_f32: Option<&Tensor>,
    m: usize,
    hidden: usize,
) -> Result<()> {
    dispatch_probe_qweight(ctx, pass, gate, inp_bf, sg, m)?;
    dispatch_probe_qweight(ctx, pass, up, inp_bf, su, m)?;
    pass.memory_barrier()?;
    elementwise::silu_mul_bf16(ctx, pass, sg, su, sa)?;
    pass.memory_barrier()?;
    dispatch_probe_qweight(ctx, pass, down, sa, so_bf, m)?;
    pass.memory_barrier()?;
    if let Some(sout_f32) = cast_out_f32 {
        dflash2::cast_bf16_to_f32(ctx, pass, so_bf, sout_f32, m * hidden)?;
        pass.memory_barrier()?;
    }
    Ok(())
}

/// Runs a bounded single-layer two-point calibration probe on `plan.rep_layer`
/// BEFORE compiling or loading all layers' ANE programs.
///
/// Measures GPU-alone (100% channels) and, sequentially at `low` and `high`
/// split points (so at most one temporary ANE program is resident at a time),
/// interleaved isolated GPU slice, isolated ANE slice, and concurrent GPU+ANE
/// split latencies. Uses synthetic finite inputs only; never reads user prompts.
pub(crate) fn probe_dense_ffn_channel_calibration(
    ctx: &MetalContext,
    gguf: &Gguf,
    cfg: &Qwen36Config,
    plan: &DenseFfnPlan,
) -> Result<calibration::ChannelCalibrationSamples> {
    let hidden = cfg.hidden;
    let ff = cfg.ff_dense;
    let m = plan.chunk_m;
    let split_unit = plan.split_unit;
    ensure!(
        plan.can_calibrate_channel_split(ff),
        "dense FFN plan is not eligible for channel-split calibration"
    );
    let units = u32::try_from(ff / split_unit)?;
    let (low_units, high_units) =
        calibration::probe_unit_pair(units).ok_or_else(|| {
            anyhow!("cannot pick two channel probe points for units={units}")
        })?;

    let il = plan.rep_layer;
    let mut file = File::open(&gguf.path).with_context(|| {
        format!("opening {} for ANE channel probe", gguf.path.display())
    })?;
    let (gate_ty, gate_raw, gate_numel) =
        read_gguf_raw(&mut file, gguf, &format!("blk.{il}.ffn_gate.weight"))?;
    let (up_ty, up_raw, up_numel) =
        read_gguf_raw(&mut file, gguf, &format!("blk.{il}.ffn_up.weight"))?;
    let (down_ty, down_raw, down_numel) =
        read_gguf_raw(&mut file, gguf, &format!("blk.{il}.ffn_down.weight"))?;
    let expected = ff
        .checked_mul(hidden)
        .ok_or_else(|| anyhow!("FFN weight size overflow ({ff} x {hidden})"))?;
    ensure!(
        gate_numel == expected && up_numel == expected && down_numel == expected,
        "layer {il} dense FFN weight shape mismatch during probe"
    );

    // Deterministic synthetic finite BF16 input (never zero, never prompt data).
    let inp_bf = Tensor::zeros(ctx, &[m, hidden], DType::BF16)?;
    let synth_u16: Vec<u16> = (0..m * hidden)
        .map(|i| {
            let v = (((i % 97) as f32) - 48.0) * 0.01;
            half::bf16::from_f32(v).to_bits()
        })
        .collect();
    inp_bf.write_bytes(bytemuck::cast_slice(&synth_u16))?;
    drop(synth_u16);

    let xn_f32 = Tensor::zeros(ctx, &[m, hidden], DType::F32)?;
    let sout_f32 = Tensor::zeros(ctx, &[m, hidden], DType::F32)?;
    let so_bf = Tensor::zeros(ctx, &[m, hidden], DType::BF16)?;
    let out_bf = Tensor::zeros(ctx, &[m, hidden], DType::BF16)?;
    let sg_full = Tensor::zeros(ctx, &[m, ff], DType::BF16)?;
    let su_full = Tensor::zeros(ctx, &[m, ff], DType::BF16)?;
    let sa_full = Tensor::zeros(ctx, &[m, ff], DType::BF16)?;

    // 1. Measure GPU-alone (100% of channels on Borealis) once, then release
    //    `down_full_q` while keeping `gate_full_q`/`up_full_q` for zero-copy
    //    row-range views during the two split probes.
    let gate_full_q = QWeight::from_bytes(ctx, &gate_raw, gate_ty, hidden, ff)?;
    let up_full_q = QWeight::from_bytes(ctx, &up_raw, up_ty, hidden, ff)?;
    let down_full_q = QWeight::from_bytes(ctx, &down_raw, down_ty, ff, hidden)?;
    let mut gpu_alone_ns = [0u64; calibration::PROBE_SAMPLES];
    for round in 0..=calibration::PROBE_SAMPLES {
        let t0 = Instant::now();
        let pass = ctx.begin_concurrent()?;
        encode_probe_gpu_ffn(
            ctx,
            &pass,
            &gate_full_q,
            &up_full_q,
            &down_full_q,
            &inp_bf,
            &sg_full,
            &su_full,
            &sa_full,
            &so_bf,
            None,
            m,
            hidden,
        )?;
        pass.commit_wait()?;
        if round > 0 {
            gpu_alone_ns[round - 1] = t0.elapsed().as_nanos() as u64;
        }
    }
    drop(down_full_q);

    // 2. Dequantize the single representative layer once for compiling the two
    //    temporary ANE probe subgraphs, dropping raw gate/up bytes immediately.
    let mut gate_f32 = vec![0.0f32; expected];
    crate::gguf::dequantize(gate_ty, &gate_raw, &mut gate_f32)?;
    drop(gate_raw);
    let mut up_f32 = vec![0.0f32; expected];
    crate::gguf::dequantize(up_ty, &up_raw, &mut up_f32)?;
    drop(up_raw);
    let mut down_f32 = vec![0.0f32; expected];
    crate::gguf::dequantize(down_ty, &down_raw, &mut down_f32)?;

    let shared_pool = if plan.dev.supports_h16_external_surfaces() {
        let surf_bytes = surface_alloc_bytes(hidden, m);
        AneSharedSurfacePair::create(ctx, &plan.dev.path, surf_bytes, surf_bytes).ok()
    } else {
        None
    };

    // 3. Probe `low_units` and `high_units` sequentially so at most one probe
    //    ANE program and one sliced `down_s` buffer exist at a time.
    let probe_point = |ane_units: u32| -> Result<calibration::ChannelPointSamples> {
        let i_ane = (ane_units as usize) * split_unit;
        let i_gpu = ff - i_ane;

        let (ga, ua, da) = calibration::slice_f32_channel_range(
            &gate_f32, &up_f32, &down_f32, hidden, ff, 0, i_ane,
        )?;
        let hwx = compile_swiglu_ffn_weights(
            plan.dev.chip_family,
            plan.prefill_cfg.quant,
            m,
            hidden,
            i_ane,
            &ga,
            &ua,
            &da,
        )?;
        drop((ga, ua, da));
        let mut prog = AneLinear::load_hwx_with_shared_surfaces(
            ctx,
            &plan.dev.path,
            &hwx,
            m,
            hidden,
            hidden,
            plan.dmabuf_sync,
            shared_pool.as_ref(),
        )?;
        drop(hwx);

        let g_off = i_ane * gate_full_q.row_bytes;
        let g_bytes = i_gpu * gate_full_q.row_bytes;
        let u_off = i_ane * up_full_q.row_bytes;
        let u_bytes = i_gpu * up_full_q.row_bytes;
        let gate_s = QWeight::new(
            gate_full_q.t.view(g_off, &[g_bytes])?,
            gate_ty,
            hidden,
            i_gpu,
        )?;
        let up_s =
            QWeight::new(up_full_q.t.view(u_off, &[u_bytes])?, up_ty, hidden, i_gpu)?;
        let down_s_raw = calibration::slice_quant_cols(
            &down_raw, down_ty, hidden, ff, i_ane, i_gpu,
        )?;
        let down_s = QWeight::from_bytes(ctx, &down_s_raw, down_ty, i_gpu, hidden)?;
        drop(down_s_raw);

        let sg = sg_full.view(0, &[m, i_gpu])?;
        let su = su_full.view(0, &[m, i_gpu])?;
        let sa = sa_full.view(0, &[m, i_gpu])?;

        let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
        let mut gpu_ns = [0u64; calibration::PROBE_SAMPLES];
        let mut ane_ns = [0u64; calibration::PROBE_SAMPLES];
        let mut split_ns = [0u64; calibration::PROBE_SAMPLES];

        // Interleave GPU-slice, ANE-slice, and concurrent split with rotating
        // order across rounds to cancel clock ramp or thermal drift bias.
        for round in 0..=calibration::PROBE_SAMPLES {
            for step in 0..3usize {
                let kind = (round + step) % 3;
                let t0 = Instant::now();
                match kind {
                    0 => {
                        let pass = ctx.begin_concurrent()?;
                        encode_probe_gpu_ffn(
                            ctx,
                            &pass,
                            &gate_s,
                            &up_s,
                            &down_s,
                            &inp_bf,
                            &sg,
                            &su,
                            &sa,
                            &so_bf,
                            Some(&sout_f32),
                            m,
                            hidden,
                        )?;
                        pass.commit_wait()?;
                    }
                    1 => {
                        let pass = ctx.begin_concurrent()?;
                        dflash2::cast_bf16_to_f32(
                            ctx,
                            &pass,
                            &inp_bf,
                            &xn_f32,
                            m * hidden,
                        )?;
                        pass.memory_barrier()?;
                        let next = prog.run(
                            ctx,
                            pass,
                            &mut ring,
                            |c| c.begin_concurrent(),
                            &xn_f32,
                            m,
                            &[(&sout_f32, 0, hidden)],
                            |_| Ok(()),
                        )?;
                        elementwise::cast_f32_to_bf16(ctx, &next, &sout_f32, &out_bf)?;
                        next.memory_barrier()?;
                        ring.push(next.commit()?)?;
                        ring.drain()?;
                    }
                    _ => {
                        let pass = ctx.begin_concurrent()?;
                        dflash2::cast_bf16_to_f32(
                            ctx,
                            &pass,
                            &inp_bf,
                            &xn_f32,
                            m * hidden,
                        )?;
                        pass.memory_barrier()?;
                        let (next, handle) = prog.kick_f32(
                            ctx,
                            pass,
                            &mut ring,
                            |c| c.begin_concurrent(),
                            &xn_f32,
                            m,
                        )?;
                        encode_probe_gpu_ffn(
                            ctx,
                            &next,
                            &gate_s,
                            &up_s,
                            &down_s,
                            &inp_bf,
                            &sg,
                            &su,
                            &sa,
                            &so_bf,
                            Some(&sout_f32),
                            m,
                            hidden,
                        )?;
                        let next = prog.finish_f32_add(
                            ctx,
                            next,
                            |c| c.begin_concurrent(),
                            &sout_f32,
                            handle,
                        )?;
                        elementwise::cast_f32_to_bf16(ctx, &next, &sout_f32, &out_bf)?;
                        next.memory_barrier()?;
                        ring.push(next.commit()?)?;
                        ring.drain()?;
                    }
                }
                if round > 0 {
                    let ns = t0.elapsed().as_nanos() as u64;
                    match kind {
                        0 => gpu_ns[round - 1] = ns,
                        1 => ane_ns[round - 1] = ns,
                        _ => split_ns[round - 1] = ns,
                    }
                }
            }
        }
        ring.wait_all()?;
        Ok(calibration::ChannelPointSamples { ane_units, gpu_ns, ane_ns, split_ns })
    };

    let low = probe_point(low_units)?;
    let high = probe_point(high_units)?;

    let mut samples = calibration::ChannelCalibrationSamples {
        version: calibration::CHANNEL_CALIBRATION_VERSION,
        key: plan.cache_key.clone(),
        units,
        gpu_alone_ns,
        low,
        high,
        refine: Vec::new(),
    };
    if let Ok(initial_fit) = calibration::fit_measured(&samples) {
        for cand_units in
            calibration::refinement_units(&initial_fit, units, low_units, high_units)
        {
            if let Ok(pt) = probe_point(cand_units)
                && calibration::validate_channel_point(&pt, units).is_ok()
            {
                samples.refine.push(pt);
            }
        }
        if let Some(bracket_units) = calibration::next_bracket_unit(&samples)
            && let Ok(pt) = probe_point(bracket_units)
            && calibration::validate_channel_point(&pt, units).is_ok()
        {
            samples.refine.push(pt);
        }
    }

    Ok(samples)
}

// H16_LOAD errors have ioctl and path context. Retrying a smaller program
// after ENOMEM can leave the GPU unable to allocate its first session.
fn dense_out_of_memory(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|e| e.kind() == std::io::ErrorKind::OutOfMemory)
}

fn dense_surface_pool(
    ctx: &MetalContext,
    path: &Path,
    input: usize,
    output: usize,
    budget: &mut load::LoadBudget,
) -> Result<Option<AneSharedSurfacePair>> {
    if !budget.fits((input as u64).saturating_add(output as u64)) {
        return Ok(None);
    }
    match AneSharedSurfacePair::create(ctx, path, input, output) {
        Ok(pair) => Ok(budget.reserve(pair.total_bytes() as u64).then_some(pair)),
        Err(e) if dense_out_of_memory(&e) => Err(e),
        Err(e) => {
            eprintln!(
                "ane_ffn: shared surface pool create failed ({e:#}); falling back to per-program surfaces"
            );
            Ok(None)
        }
    }
}

/// Extra AneExecScratch for a dense FFN. Its normalized input and output
/// are F32. A channel split adds three BF16 intermediates and one output.
fn dense_ffn_scratch(chunk_m: usize, hidden: usize, i_gpu: usize) -> u64 {
    let split = if i_gpu > 0 { 2 * (3 * i_gpu + hidden) } else { 0 };
    (chunk_m as u64).saturating_mul((8 * hidden + split) as u64)
}

fn admit_dense_ffn(
    budget: &mut load::LoadBudget,
    peak: u64,
    down_ty: GgmlType,
    hidden: usize,
    i_gpu: usize,
) -> Result<bool> {
    // Gate and up are views. Down needs a packed GPU column slice,
    // whose row size can differ between layers on mixed GGUFs.
    let gpu = (down_ty.row_bytes(i_gpu)? as u64).saturating_mul(hidden as u64);
    Ok(budget.fits(gpu.saturating_add(peak)) && budget.reserve(gpu))
}

impl AneDenseFfn {
    /// Probes device capabilities and honors `LILY_ANE_PREFILL` (and
    /// `LILY_ANE_PREFILL_MIXER` / `LILY_ANE_NO_DMABUF`) overrides. When
    /// `LILY_ANE_PREFILL` is unset, automatically enables `all:int4` prefill
    /// offload on non-matrix-unit GPUs paired with a healthy ABI v3
    /// `dma-buf`+`SYNC_FD` ANE node and Borealis `VK_EXT_queue_family_foreign`
    /// + `SYNC_FILE` support; set `LILY_ANE_PREFILL=0` to stay on GPU.
    pub fn maybe_load(
        ctx: &MetalContext,
        gguf: &Gguf,
        cfg: &Qwen36Config,
    ) -> Result<Option<Self>> {
        Self::maybe_load_with_budget(ctx, gguf, cfg, |_| Ok(None))
    }

    pub(crate) fn maybe_load_with_budget(
        ctx: &MetalContext,
        gguf: &Gguf,
        cfg: &Qwen36Config,
        budget: impl FnOnce(usize) -> Result<Option<u64>>,
    ) -> Result<Option<Self>> {
        use load::ProgramShape;
        let Some(plan) = plan_dense_ffn(ctx, gguf, cfg)? else {
            calibration::clear_staged_channel_calibration();
            return Ok(None);
        };
        let n_layer = cfg.n_layer;
        let hidden = cfg.hidden;
        let ff = cfg.ff_dense;

        let staged_samples = if plan.can_calibrate_channel_split(ff) {
            match calibration::take_staged_channel_calibration(&plan.cache_key) {
                calibration::StagedChannelCalibration::Ready(samples) => Some(*samples),
                calibration::StagedChannelCalibration::AlreadyAttempted => None,
                calibration::StagedChannelCalibration::None => {
                    if plan.explicit_calibrate {
                        match probe_dense_ffn_channel_calibration(ctx, gguf, cfg, &plan)
                        {
                            Ok(samples) => Some(samples),
                            Err(e) => {
                                eprintln!(
                                    "ane_ffn: channel calibration probe failed ({e:#}); keeping default {:.1}%",
                                    100.0 * plan.default_ane_share,
                                );
                                None
                            }
                        }
                    } else {
                        None
                    }
                }
            }
        } else {
            calibration::clear_staged_channel_calibration();
            None
        };
        let measured_fit = staged_samples.and_then(|samples| {
            match calibration::fit_measured(&samples) {
                Ok(fit) => Some(fit),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: measured channel calibration inconclusive ({e:#}); keeping default {:.1}%",
                        100.0 * plan.default_ane_share,
                    );
                    None
                }
            }
        });

        let dev = plan.dev;
        let dmabuf_sync = plan.dmabuf_sync;
        let no_subgraph = plan.no_subgraph;
        let prefill_cfg = plan.prefill_cfg;
        let quant = prefill_cfg.quant;
        let chunk_m = plan.chunk_m;
        let min_rows = plan.min_rows;
        let max_layers = plan.max_layers;
        let max_mixer_layers = plan.max_mixer_layers;
        let split_policy = plan.split_policy;
        let default_ane_share = plan.default_ane_share;
        let default_token_ane_share = plan.default_token_ane_share;
        let split_unit = plan.split_unit;

        let (i_ane, i_gpu) =
            if !dmabuf_sync && split_policy == calibration::SplitPolicy::Auto {
                // Without `dma-buf` + `SYNC_FD` there is no concurrent GPU/ANE overlap.
                (ff, 0)
            } else {
                calibration::choose_measured_channels(
                    ff,
                    split_policy,
                    split_unit,
                    default_ane_share,
                    measured_fit.as_ref(),
                )
            };
        if i_ane == 0 {
            eprintln!(
                "ane_ffn: split policy {} selected GPU-only (0/{ff} ANE channels)",
                split_policy.label()
            );
            return Ok(None);
        }
        if i_gpu > 0 {
            if let Some(fit) = measured_fit {
                eprintln!(
                    "ane_ffn: channel-split enabled ({}, calibrated, u={:.3}): ANE={i_ane}/{ff} ({:.1}%, default {:.1}%), GPU={i_gpu}/{ff} (unit={split_unit})",
                    split_policy.label(),
                    fit.model.u,
                    100.0 * (i_ane as f64) / (ff as f64),
                    100.0 * default_ane_share,
                );
            } else {
                eprintln!(
                    "ane_ffn: channel-split enabled ({}): ANE={i_ane}/{ff} ({:.1}%), GPU={i_gpu}/{ff} (unit={split_unit})",
                    split_policy.label(),
                    100.0 * (i_ane as f64) / (ff as f64),
                );
            }
        } else if let Some(fit) = measured_fit {
            eprintln!(
                "ane_ffn: calibrated channel-split selected full ANE ({ff}/{ff}, u={:.3}, default {:.1}%)",
                fit.model.u,
                100.0 * default_ane_share,
            );
        }

        // Probe only on supported devices, after calibration, and preserve
        // explicit layer pins just like the other ANE loaders.
        let mut budget = load::LoadBudget::new(if plan.layers_pinned {
            None
        } else {
            budget(chunk_m)?
        });
        if !budget.reserve(dense_ffn_scratch(chunk_m, hidden, i_gpu)) {
            return Ok(None);
        }
        let t0 = Instant::now();
        let use_shared_surfaces = dmabuf_sync && dev.supports_h16_external_surfaces();
        let ffn_pool = if use_shared_surfaces && !no_subgraph && max_layers > 0 {
            let ffn_surf = surface_alloc_bytes(hidden, chunk_m);
            dense_surface_pool(ctx, &dev.path, ffn_surf, ffn_surf, &mut budget)?
        } else {
            None
        };
        let mut file = File::open(&gguf.path).with_context(|| {
            format!("opening {} for ANE weights", gguf.path.display())
        })?;
        let mut ffn_layers = Vec::with_capacity(max_layers);
        let mut fused_ffn_layers = 0usize;

        let fused_peak =
            ProgramShape::gated(chunk_m, hidden, i_ane).peak(quant, ffn_pool.is_none());
        // The fallback can require three programs with private surfaces.
        let split_peak = ProgramShape::linear(chunk_m, hidden, i_ane)
            .peak(quant, true)
            .saturating_mul(2)
            .saturating_add(
                ProgramShape::linear(chunk_m, i_ane, hidden).peak(quant, true),
            );
        for il in 0..max_layers {
            let down_ty = gguf.require(&format!("blk.{il}.ffn_down.weight"))?.ty;
            let peak = if no_subgraph { split_peak } else { fused_peak };
            if !admit_dense_ffn(&mut budget, peak, down_ty, hidden, i_gpu)? {
                break;
            }
            let gate_full =
                read_gguf_f32(&mut file, gguf, &format!("blk.{il}.ffn_gate.weight"))?;
            let up_full =
                read_gguf_f32(&mut file, gguf, &format!("blk.{il}.ffn_up.weight"))?;
            let down_full =
                read_gguf_f32(&mut file, gguf, &format!("blk.{il}.ffn_down.weight"))?;
            ensure!(
                gate_full.len() == ff * hidden
                    && up_full.len() == ff * hidden
                    && down_full.len() == hidden * ff,
                "layer {il} dense FFN weight shape mismatch"
            );
            let (gate_f32, up_f32, down_f32) = if i_gpu > 0 {
                calibration::slice_f32_channel_range(
                    &gate_full, &up_full, &down_full, hidden, ff, 0, i_ane,
                )?
            } else {
                (gate_full, up_full, down_full)
            };

            // Prefer compiling the full SwiGLU FFN (`gate -> SiLU -> up -> mul -> down`)
            // into a single multi-op HWX subgraph with on-chip L2 intermediates and
            // `__DATA,__bss` scratch: 1 ANE program slot, 1 launch, 0 GPU SwiGLU passes.
            if !no_subgraph
                && let Ok(subgraph_hwx) = compile_swiglu_ffn_weights(
                    dev.chip_family,
                    quant,
                    chunk_m,
                    hidden,
                    i_ane,
                    &gate_f32,
                    &up_f32,
                    &down_f32,
                )
            {
                match AneLinear::load_hwx_with_shared_surfaces(
                    ctx,
                    &dev.path,
                    &subgraph_hwx,
                    chunk_m,
                    hidden,
                    hidden,
                    dmabuf_sync,
                    ffn_pool.as_ref(),
                ) {
                    Ok(prog) => {
                        if !budget.reserve(prog.total_resident_bytes() as u64) {
                            break;
                        }
                        ffn_layers.push(std::cell::RefCell::new(
                            AneFfnLayer::FusedSubgraph(prog),
                        ));
                        fused_ffn_layers += 1;
                        continue;
                    }
                    Err(e) if dense_out_of_memory(&e) => return Err(e),
                    Err(e) => {
                        eprintln!(
                            "ane_ffn: layer {il}/{max_layers} fused subgraph load failed ({e:#}); trying split fallback"
                        );
                    }
                }
            }

            // Fallback: fused [gate; up] (or split gate + up) -> GPU SwiGLU -> down.
            if !budget.fits(split_peak) {
                break;
            }
            let mut fused_w = Vec::with_capacity(2 * i_ane * hidden);
            fused_w.extend_from_slice(&gate_f32);
            fused_w.extend_from_slice(&up_f32);
            let fused_hwx = compile_weights(
                dev.chip_family,
                quant,
                chunk_m,
                hidden,
                2 * i_ane,
                &fused_w,
            );
            drop(fused_w);

            let gate_up = match fused_hwx {
                Ok(hwx) => match AneLinear::load_hwx(
                    ctx,
                    &dev.path,
                    &hwx,
                    chunk_m,
                    hidden,
                    2 * i_ane,
                    dmabuf_sync,
                ) {
                    Ok(m) => GateUpProj::Fused(m),
                    Err(e) if dense_out_of_memory(&e) => return Err(e),
                    Err(e) => {
                        eprintln!(
                            "ane_ffn: stopped loading FFN at layer {il}/{max_layers} (gate_up): {e:#}"
                        );
                        break;
                    }
                },
                Err(_) => {
                    let gate_hwx = match compile_weights(
                        dev.chip_family,
                        quant,
                        chunk_m,
                        hidden,
                        i_ane,
                        &gate_f32,
                    ) {
                        Ok(h) => h,
                        Err(e) => {
                            eprintln!(
                                "ane_ffn: stopped compiling FFN at layer {il}/{max_layers} (gate): {e:#}"
                            );
                            break;
                        }
                    };
                    let up_hwx = match compile_weights(
                        dev.chip_family,
                        quant,
                        chunk_m,
                        hidden,
                        i_ane,
                        &up_f32,
                    ) {
                        Ok(h) => h,
                        Err(e) => {
                            eprintln!(
                                "ane_ffn: stopped compiling FFN at layer {il}/{max_layers} (up): {e:#}"
                            );
                            break;
                        }
                    };
                    let gate = match AneLinear::load_hwx(
                        ctx,
                        &dev.path,
                        &gate_hwx,
                        chunk_m,
                        hidden,
                        i_ane,
                        dmabuf_sync,
                    ) {
                        Ok(m) => m,
                        Err(e) if dense_out_of_memory(&e) => return Err(e),
                        Err(e) => {
                            eprintln!(
                                "ane_ffn: stopped loading FFN at layer {il}/{max_layers} (gate): {e:#}"
                            );
                            break;
                        }
                    };
                    let up = match AneLinear::load_hwx(
                        ctx,
                        &dev.path,
                        &up_hwx,
                        chunk_m,
                        hidden,
                        i_ane,
                        dmabuf_sync,
                    ) {
                        Ok(m) => m,
                        Err(e) if dense_out_of_memory(&e) => return Err(e),
                        Err(e) => {
                            eprintln!(
                                "ane_ffn: stopped loading FFN at layer {il}/{max_layers} (up): {e:#}"
                            );
                            break;
                        }
                    };
                    GateUpProj::Split { gate, up }
                }
            };

            let down_hwx = match compile_weights(
                dev.chip_family,
                quant,
                chunk_m,
                i_ane,
                hidden,
                &down_f32,
            ) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!(
                        "ane_ffn: stopped compiling FFN at layer {il}/{max_layers} (down): {e:#}"
                    );
                    break;
                }
            };
            let down = match AneLinear::load_hwx(
                ctx,
                &dev.path,
                &down_hwx,
                chunk_m,
                i_ane,
                hidden,
                dmabuf_sync,
            ) {
                Ok(m) => m,
                Err(e) if dense_out_of_memory(&e) => return Err(e),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: stopped loading FFN at layer {il}/{max_layers} (down): {e:#}"
                    );
                    break;
                }
            };

            let gu = match &gate_up {
                GateUpProj::Fused(lin) => lin.total_resident_bytes(),
                GateUpProj::Split { gate, up } => {
                    gate.total_resident_bytes() + up.total_resident_bytes()
                }
            };
            if !budget.reserve((gu + down.total_resident_bytes()) as u64) {
                break;
            }
            ffn_layers
                .push(std::cell::RefCell::new(AneFfnLayer::Split { gate_up, down }));
        }

        if ffn_layers.is_empty() {
            eprintln!(
                "ane_ffn: no dense FFN layers loaded on {}; falling back to GPU prefill",
                dev.path.display()
            );
            return Ok(None);
        }

        // Load optional mixer dense projections after FFN so the higher-FLOP FFN
        // layers always claim kernel program slots first.
        let mut mixer_layers: Vec<Option<std::cell::RefCell<AneMixerLayer>>> =
            (0..n_layer).map(|_| None).collect();
        let mut mixer_loaded_layers = 0usize;
        let mut mixer_loaded_projs = 0usize;
        let mut used_mixer_pool = false;

        if prefill_cfg.enable_mixer && max_mixer_layers > 0 {
            let gdn = (cfg.gdn_qkv() + cfg.gdn_inner(), cfg.gdn_inner());
            let attn = (cfg.q_gate() + 2 * cfg.kv_width(), cfg.n_head * cfg.head_dim);
            let kinds = &cfg.recurrent[..max_mixer_layers];
            let mut max_in_c = hidden;
            let mut max_out_c = hidden;
            let mut staging = 0;
            // Mixed graphs reuse each kind's F32 staging across layers.
            for (recurrent, (out_c, in_c)) in [(true, gdn), (false, attn)] {
                if kinds.contains(&recurrent) {
                    max_in_c = max_in_c.max(in_c);
                    max_out_c = max_out_c.max(out_c);
                    staging += if recurrent { in_c } else { in_c + out_c };
                }
            }
            let mixer_room =
                budget.reserve((chunk_m as u64).saturating_mul((4 * staging) as u64));
            let mixer_pool = if mixer_room && use_shared_surfaces {
                dense_surface_pool(
                    ctx,
                    &dev.path,
                    surface_alloc_bytes(max_in_c, chunk_m),
                    surface_alloc_bytes(max_out_c, chunk_m),
                    &mut budget,
                )?
            } else {
                None
            };
            used_mixer_pool = mixer_pool.is_some();

            for (il, slot) in mixer_layers.iter_mut().enumerate().take(max_mixer_layers)
            {
                let (out_c, in_c) = if cfg.recurrent[il] { gdn } else { attn };
                let peak = |i, o| {
                    ProgramShape::linear(chunk_m, i, o)
                        .peak(quant, mixer_pool.is_none())
                };
                let norms =
                    if cfg.recurrent[il] { 0 } else { (2 * cfg.head_dim * 4) as u64 };
                if !mixer_room
                    || !budget.fits(
                        peak(hidden, out_c)
                            .saturating_add(peak(in_c, hidden))
                            .saturating_add(norms),
                    )
                {
                    break;
                }
                let (in_proj, out_proj, stopped) = if cfg.recurrent[il] {
                    Self::load_gdn_mixer_layer(
                        ctx,
                        &mut file,
                        gguf,
                        cfg,
                        &dev.path,
                        dev.chip_family,
                        quant,
                        chunk_m,
                        dmabuf_sync,
                        mixer_pool.as_ref(),
                        il,
                    )?
                } else {
                    Self::load_attn_mixer_layer(
                        ctx,
                        &mut file,
                        gguf,
                        cfg,
                        &dev.path,
                        dev.chip_family,
                        quant,
                        chunk_m,
                        dmabuf_sync,
                        mixer_pool.as_ref(),
                        il,
                    )?
                };
                let count =
                    usize::from(in_proj.is_some()) + usize::from(out_proj.is_some());
                if count > 0 {
                    let actual = in_proj
                        .iter()
                        .chain(&out_proj)
                        .map(AneLinear::total_resident_bytes)
                        .sum::<usize>();
                    if !budget.reserve(actual as u64 + norms) {
                        break;
                    }
                    mixer_loaded_layers += 1;
                    mixer_loaded_projs += count;
                    *slot = Some(std::cell::RefCell::new(AneMixerLayer {
                        in_proj,
                        out_proj,
                    }));
                }
                if stopped {
                    break;
                }
            }
        }

        let loaded = Self {
            chunk_m,
            min_rows,
            hidden,
            ff,
            i_ane,
            i_gpu,
            split_policy,
            default_ane_share,
            default_token_ane_share,
            quant,
            dmabuf_sync,
            ffn_layers,
            mixer_layers,
        };
        let using_shared = (ffn_pool.is_some() && fused_ffn_layers > 0)
            || (used_mixer_pool && mixer_loaded_projs > 0);
        let mode_label = if dmabuf_sync && using_shared {
            "dmabuf+sync_fd (shared pool)"
        } else if dmabuf_sync {
            "dmabuf+sync_fd"
        } else {
            "mmap-in-place"
        };
        eprintln!(
            "ane_ffn: loaded {}/{} FFN layers ({} fused subgraphs), {}/{} mixer layers ({} mixer projs) on {} \
             ({}, {}, {}, chunk_m={}, min_rows={}, {:.2} GB outside Vulkan) in {:.2}s",
            loaded.ffn_layers.len(),
            n_layer,
            fused_ffn_layers,
            mixer_loaded_layers,
            if prefill_cfg.enable_mixer { max_mixer_layers } else { 0 },
            mixer_loaded_projs,
            dev.path.display(),
            dev.chip_name(),
            quant.name(),
            mode_label,
            chunk_m,
            min_rows,
            loaded.non_vulkan_resident_bytes() as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
        );
        Ok(Some(loaded))
    }

    /// Total kernel-side ANE memory held by all loaded FFN and mixer programs
    /// outside Vulkan's `current_allocated()`.
    pub fn non_vulkan_resident_bytes(&self) -> usize {
        let ffn_bytes: usize = self
            .ffn_layers
            .iter()
            .map(|cell| match &*cell.borrow() {
                AneFfnLayer::FusedSubgraph(lin) => lin.non_vulkan_resident_bytes(),
                AneFfnLayer::Split { gate_up, down } => {
                    let gu = match gate_up {
                        GateUpProj::Fused(lin) => lin.non_vulkan_resident_bytes(),
                        GateUpProj::Split { gate, up } => {
                            gate.non_vulkan_resident_bytes()
                                + up.non_vulkan_resident_bytes()
                        }
                    };
                    gu + down.non_vulkan_resident_bytes()
                }
            })
            .sum();
        let mixer_bytes: usize = self
            .mixer_layers
            .iter()
            .filter_map(|opt| opt.as_ref())
            .map(|cell| {
                let m = cell.borrow();
                m.in_proj.as_ref().map_or(0, AneLinear::non_vulkan_resident_bytes)
                    + m.out_proj
                        .as_ref()
                        .map_or(0, AneLinear::non_vulkan_resident_bytes)
            })
            .sum();
        ffn_bytes + mixer_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn load_gdn_mixer_layer(
        ctx: &MetalContext,
        file: &mut File,
        gguf: &Gguf,
        cfg: &Qwen36Config,
        dev_path: &Path,
        chip: u32,
        quant: AneQuant,
        chunk_m: usize,
        dmabuf_sync: bool,
        shared_surfaces: Option<&AneSharedSurfacePair>,
        il: usize,
    ) -> Result<(Option<AneLinear>, Option<AneLinear>, bool)> {
        let hidden = cfg.hidden;
        let qkv_w = cfg.gdn_qkv();
        let inner = cfg.gdn_inner();
        let in_out = qkv_w + inner;

        let qkv_f32 = read_gguf_f32(file, gguf, &format!("blk.{il}.attn_qkv.weight"))?;
        let gate_f32 =
            read_gguf_f32(file, gguf, &format!("blk.{il}.attn_gate.weight"))?;
        let out_f32 = read_gguf_f32(file, gguf, &format!("blk.{il}.ssm_out.weight"))?;
        ensure!(
            qkv_f32.len() == qkv_w * hidden
                && gate_f32.len() == inner * hidden
                && out_f32.len() == hidden * inner,
            "layer {il} GDN mixer weight shape mismatch"
        );

        let mut fused_in = Vec::with_capacity(in_out * hidden);
        fused_in.extend_from_slice(&qkv_f32);
        fused_in.extend_from_slice(&gate_f32);
        let in_proj = match compile_weights(
            chip, quant, chunk_m, hidden, in_out, &fused_in,
        ) {
            Ok(hwx) => match AneLinear::load_hwx_with_shared_surfaces(
                ctx,
                dev_path,
                &hwx,
                chunk_m,
                hidden,
                in_out,
                dmabuf_sync,
                shared_surfaces,
            ) {
                Ok(m) => Some(m),
                Err(e) if dense_out_of_memory(&e) => return Err(e),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: stopped loading mixer at layer {il} (gdn qkv+gate): {e:#}"
                    );
                    return Ok((None, None, true));
                }
            },
            Err(e) => {
                eprintln!(
                    "ane_ffn: layer {il} gdn qkv+gate compile skipped (staying on GPU): {e:#}"
                );
                None
            }
        };
        drop(fused_in);

        let out_proj = match compile_weights(
            chip, quant, chunk_m, inner, hidden, &out_f32,
        ) {
            Ok(hwx) => match AneLinear::load_hwx_with_shared_surfaces(
                ctx,
                dev_path,
                &hwx,
                chunk_m,
                inner,
                hidden,
                dmabuf_sync,
                shared_surfaces,
            ) {
                Ok(m) => Some(m),
                Err(e) if dense_out_of_memory(&e) => return Err(e),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: stopped loading mixer at layer {il} (gdn out): {e:#}"
                    );
                    return Ok((in_proj, None, true));
                }
            },
            Err(e) => {
                eprintln!(
                    "ane_ffn: layer {il} gdn out compile skipped (staying on GPU): {e:#}"
                );
                None
            }
        };

        Ok((in_proj, out_proj, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_attn_mixer_layer(
        ctx: &MetalContext,
        file: &mut File,
        gguf: &Gguf,
        cfg: &Qwen36Config,
        dev_path: &Path,
        chip: u32,
        quant: AneQuant,
        chunk_m: usize,
        dmabuf_sync: bool,
        shared_surfaces: Option<&AneSharedSurfacePair>,
        il: usize,
    ) -> Result<(Option<AneLinear>, Option<AneLinear>, bool)> {
        let hidden = cfg.hidden;
        let qg_w = cfg.q_gate();
        let kv_w = cfg.kv_width();
        let hq = cfg.n_head * cfg.head_dim;
        let qkv_total = qg_w + 2 * kv_w;

        let q_f32 = read_gguf_f32(file, gguf, &format!("blk.{il}.attn_q.weight"))?;
        let k_f32 = read_gguf_f32(file, gguf, &format!("blk.{il}.attn_k.weight"))?;
        let v_f32 = read_gguf_f32(file, gguf, &format!("blk.{il}.attn_v.weight"))?;
        let o_f32 = read_gguf_f32(file, gguf, &format!("blk.{il}.attn_output.weight"))?;
        ensure!(
            q_f32.len() == qg_w * hidden
                && k_f32.len() == kv_w * hidden
                && v_f32.len() == kv_w * hidden
                && o_f32.len() == hidden * hq,
            "layer {il} Attention mixer weight shape mismatch"
        );

        let mut fused_qkv = Vec::with_capacity(qkv_total * hidden);
        fused_qkv.extend_from_slice(&q_f32);
        fused_qkv.extend_from_slice(&k_f32);
        fused_qkv.extend_from_slice(&v_f32);
        let in_proj = match compile_weights(
            chip, quant, chunk_m, hidden, qkv_total, &fused_qkv,
        ) {
            Ok(hwx) => match AneLinear::load_hwx_with_shared_surfaces(
                ctx,
                dev_path,
                &hwx,
                chunk_m,
                hidden,
                qkv_total,
                dmabuf_sync,
                shared_surfaces,
            ) {
                Ok(m) => Some(m),
                Err(e) if dense_out_of_memory(&e) => return Err(e),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: stopped loading mixer at layer {il} (attn q+k+v): {e:#}"
                    );
                    return Ok((None, None, true));
                }
            },
            Err(e) => {
                eprintln!(
                    "ane_ffn: layer {il} attn q+k+v compile skipped (staying on GPU): {e:#}"
                );
                None
            }
        };
        drop(fused_qkv);

        let out_proj = match compile_weights(chip, quant, chunk_m, hq, hidden, &o_f32) {
            Ok(hwx) => match AneLinear::load_hwx_with_shared_surfaces(
                ctx,
                dev_path,
                &hwx,
                chunk_m,
                hq,
                hidden,
                dmabuf_sync,
                shared_surfaces,
            ) {
                Ok(m) => Some(m),
                Err(e) if dense_out_of_memory(&e) => return Err(e),
                Err(e) => {
                    eprintln!(
                        "ane_ffn: stopped loading mixer at layer {il} (attn o): {e:#}"
                    );
                    return Ok((in_proj, None, true));
                }
            },
            Err(e) => {
                eprintln!(
                    "ane_ffn: layer {il} attn o compile skipped (staying on GPU): {e:#}"
                );
                None
            }
        };

        Ok((in_proj, out_proj, false))
    }

    pub fn num_layers(&self) -> usize {
        self.ffn_layers.len()
    }

    pub fn has_layer(&self, il: usize) -> bool {
        self.ffn_layers.get(il).is_some_and(|c| c.borrow().is_healthy())
    }

    pub fn has_mixer_layer(&self, il: usize) -> bool {
        self.mixer_layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            let m = c.borrow();
            m.in_proj.as_ref().is_some_and(AneLinear::is_healthy)
                || m.out_proj.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_mixer_in(&self, il: usize) -> bool {
        self.mixer_layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().in_proj.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    pub fn has_mixer_out(&self, il: usize) -> bool {
        self.mixer_layers.get(il).and_then(|o| o.as_ref()).is_some_and(|c| {
            c.borrow().out_proj.as_ref().is_some_and(AneLinear::is_healthy)
        })
    }

    /// Runs a layer's ANE mixer input projection (`[qkv; gate]` or `[q; k; v]`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_mixer_in<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        input: &Tensor,
        m: usize,
        outputs: &[(&Tensor, usize, usize)],
        while_ane_runs: impl FnOnce(&ComputePass<'a>) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE mixer rows {m} outside 1..={}",
            self.chunk_m
        );
        let cell = self
            .mixer_layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no ANE mixer loaded"))?;
        let mut mixer = cell.borrow_mut();
        let proj = mixer
            .in_proj
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE mixer in_proj"))?;
        proj.run(ctx, pass, ring, begin_pass, input, m, outputs, while_ane_runs)
    }

    /// Runs a layer's ANE mixer output projection (`ssm_out` or `attn_output`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_mixer_out<'a>(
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
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE mixer rows {m} outside 1..={}",
            self.chunk_m
        );
        let cell = self
            .mixer_layers
            .get(il)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| anyhow!("layer {il} has no ANE mixer loaded"))?;
        let mut mixer = cell.borrow_mut();
        let proj = mixer
            .out_proj
            .as_mut()
            .ok_or_else(|| anyhow!("layer {il} has no ANE mixer out_proj"))?;
        proj.run(
            ctx,
            pass,
            ring,
            begin_pass,
            input,
            m,
            &[(output, 0, self.hidden)],
            |_| Ok(()),
        )
    }

    /// Runs dense SwiGLU FFN for layer `il` over `m` rows (`1 <= m <= chunk_m`),
    /// reading `xn` (`[m, hidden]` F32) and writing `sout` (`[m, hidden]` F32).
    ///
    /// In `DmaBufSync` mode, chains `pack -> ANE gate_up -> swiglu_f16 -> ANE down -> unpack`
    /// purely in-kernel via `dma-buf` + `SYNC_FD` with zero CPU waits for GPU/ANE.
    /// In `MmapInPlace` mode, commits `pass` and runs the CPU-packed in-place path.
    #[allow(clippy::too_many_arguments)]
    pub fn run_ffn_layer<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        xn: &Tensor,
        sout: &Tensor,
        m: usize,
    ) -> Result<ComputePass<'a>> {
        ensure!(
            self.i_gpu == 0,
            "layer {il} is channel-split (i_ane={}, i_gpu={}); call run_ffn_layer_split",
            self.i_ane,
            self.i_gpu
        );
        self.run_ffn_layer_inner(
            ctx,
            pass,
            ring,
            begin_pass,
            il,
            xn,
            sout,
            m,
            None::<fn(&ComputePass<'a>) -> Result<()>>,
        )
    }

    /// Computes the token split point `split` in `0..=m` for simultaneous
    /// token-row ANE `[0..split)` + GPU `[split..m)` FFN prefill.
    pub fn token_split_ane_rows(&self, m: usize) -> usize {
        calibration::token_split_ane_rows(
            self.dmabuf_sync,
            self.split_policy,
            self.default_token_ane_share,
            self.chunk_m,
            32,
            128,
            m,
        )
    }

    /// Runs a full-channel dense SwiGLU FFN for layer `il` over `m` tokens
    /// split simultaneously across ANE (`0..split`) and Borealis GPU
    /// (`split..m`) via `dma-buf` + `SYNC_FD`.
    ///
    /// Falls back cleanly to GPU-only when `split == 0`, or full ANE when
    /// `dma-buf` is unavailable or `m < 128`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_ffn_layer_token_split<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        xn: &Tensor,
        sout: &Tensor,
        m: usize,
        mut gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(m > 0, "ANE token-split FFN called with m == 0");
        ensure!(
            self.i_gpu == 0,
            "layer {il} is channel-split (i_ane={}, i_gpu={}); call run_ffn_layer_split",
            self.i_ane,
            self.i_gpu
        );
        ensure!(
            xn.dtype() == DType::F32 && sout.dtype() == DType::F32,
            "expected F32 tensors"
        );
        let split = self.token_split_ane_rows(m);
        if split == 0 {
            gpu_row_slice(&pass, 0, m)?;
            pass.memory_barrier()?;
            return Ok(pass);
        }
        let layer_cell = self
            .ffn_layers
            .get(il)
            .ok_or_else(|| anyhow!("layer {il} is not loaded on ANE"))?;
        let mut layer = layer_cell.borrow_mut();
        match &mut *layer {
            AneFfnLayer::FusedSubgraph(prog) => prog.run_projection_token_split(
                ctx,
                pass,
                ring,
                begin_pass,
                xn,
                projection::ProjectionOutput::F32(sout, self.hidden),
                0..split,
                m,
                self.chunk_m,
                32,
                gpu_row_slice,
            ),
            AneFfnLayer::Split { .. } => {
                drop(layer);
                let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
                let mut cur = pass;
                let mut row = 0;
                while row < split {
                    let cm = (split - row).min(self.chunk_m);
                    let xn_sub = xn.view(row * self.hidden, &[cm, self.hidden])?;
                    let sout_sub = sout.view(row * self.hidden, &[cm, self.hidden])?;
                    cur = self.run_ffn_layer_inner(
                        ctx,
                        cur,
                        ring,
                        &begin_pass,
                        il,
                        &xn_sub,
                        &sout_sub,
                        cm,
                        None::<fn(&ComputePass<'a>) -> Result<()>>,
                    )?;
                    row += cm;
                    if need_retire && row < split {
                        if let Err(e) = ring.drain() {
                            if let Some(cell) = self.ffn_layers.get(il) {
                                match &*cell.borrow() {
                                    AneFfnLayer::FusedSubgraph(lin) => {
                                        lin.quarantine();
                                    }
                                    AneFfnLayer::Split { gate_up, down } => {
                                        match gate_up {
                                            GateUpProj::Fused(gu) => gu.quarantine(),
                                            GateUpProj::Split { gate, up } => {
                                                gate.quarantine();
                                                up.quarantine();
                                            }
                                        }
                                        down.quarantine();
                                    }
                                }
                            }
                            return Err(e);
                        }
                        cur.commit_wait()?;
                        cur = begin_pass(ctx)?;
                    }
                }
                if split < m {
                    gpu_row_slice(&cur, split, m - split)?;
                    cur.memory_barrier()?;
                }
                Ok(cur)
            }
        }
    }

    /// Runs a channel-split dense SwiGLU FFN for layer `il` over `m` rows:
    /// kicks the ANE's `0..i_ane` slice asynchronously over `dma-buf` +
    /// `SYNC_FD`, immediately encodes and submits `run_gpu_slice` (`i_ane..ff`
    /// writing `y_gpu` into `sout`) concurrently on Borealis Vulkan, then waits
    /// on the ANE output fence and accumulates `sout += y_ane` in place via
    /// `ane_unpack_add_f16_to_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_ffn_layer_split<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        xn: &Tensor,
        sout: &Tensor,
        m: usize,
        run_gpu_slice: impl FnOnce(&ComputePass<'a>) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        self.run_ffn_layer_inner(
            ctx,
            pass,
            ring,
            begin_pass,
            il,
            xn,
            sout,
            m,
            Some(run_gpu_slice),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ffn_layer_inner<'a>(
        &self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        begin_pass: impl Fn(&'a MetalContext) -> Result<ComputePass<'a>>,
        il: usize,
        xn: &Tensor,
        sout: &Tensor,
        m: usize,
        gpu_slice: Option<impl FnOnce(&ComputePass<'a>) -> Result<()>>,
    ) -> Result<ComputePass<'a>> {
        ensure!(
            m > 0 && m <= self.chunk_m,
            "ANE FFN rows {m} outside 1..={}",
            self.chunk_m
        );
        ensure!(
            xn.dtype() == DType::F32 && sout.dtype() == DType::F32,
            "expected F32 tensors"
        );
        let layer_cell = self
            .ffn_layers
            .get(il)
            .ok_or_else(|| anyhow!("layer {il} is not loaded on ANE"))?;
        let mut layer = layer_cell.borrow_mut();

        let ff = self.i_ane;
        let hidden = self.hidden;
        let (gate_up, down) = match &mut *layer {
            AneFfnLayer::FusedSubgraph(prog) => {
                if let Some(run_gpu) = gpu_slice {
                    let (next, handle) =
                        prog.kick_f32(ctx, pass, ring, &begin_pass, xn, m)?;
                    // Encode the complementary GPU FFN slice before waiting on
                    // `sem_ane_to_gpu`; `finish_f32_add` splits the submit so
                    // Borealis executes `run_gpu` concurrently with the ANE.
                    run_gpu(&next)?;
                    return prog.finish_f32_add(ctx, next, begin_pass, sout, handle);
                }
                return prog.run(
                    ctx,
                    pass,
                    ring,
                    begin_pass,
                    xn,
                    m,
                    &[(sout, 0, hidden)],
                    |_| Ok(()),
                );
            }
            AneFfnLayer::Split { gate_up, down } => (gate_up, down),
        };

        let accumulate = gpu_slice.is_some();

        if down.is_dmabuf_sync() {
            down.ensure_healthy()?;
            match gate_up {
                GateUpProj::Fused(gu) => gu.ensure_healthy()?,
                GateUpProj::Split { gate, up } => {
                    gate.ensure_healthy()?;
                    up.ensure_healthy()?;
                }
            }
            let AneLinearBackend::DmaBufSync {
                in_gpu: down_in_gpu,
                out_gpu: down_out_gpu,
                sems: down_sems,
                in_foreign: down_in_foreign,
                ..
            } = &mut down.backend
            else {
                bail!("unexpected ANE backend mismatch on down projection");
            };
            let (down_sem_in, down_sem_out) = down_sems.next_pair();

            // 1. Pack `xn` -> `gate_up` input dma-buf, kick `gate_up` on ANE, then
            //    encode zero-transpose `ane_swiglu_f16` -> `down` input dma-buf.
            let mid = match gate_up {
                GateUpProj::Fused(gu) => {
                    let AneLinearBackend::DmaBufSync {
                        in_gpu: gu_in_gpu,
                        out_gpu: gu_out_gpu,
                        sems: gu_sems,
                        in_foreign: gu_in_foreign,
                        ..
                    } = &mut gu.backend
                    else {
                        bail!("unexpected ANE backend mismatch on fused gate_up");
                    };
                    let (gu_sem_in, gu_sem_out) = gu_sems.next_pair();
                    if gu_in_foreign.load(Ordering::Acquire) {
                        pass.external_buffer_acquire(gu_in_gpu)?;
                    }
                    ane_k::pack_f32_to_f16(
                        ctx,
                        &pass,
                        xn,
                        gu_in_gpu,
                        m,
                        hidden,
                        gu.in_stride,
                    )?;
                    pass.external_buffer_release(gu_in_gpu)?;
                    pass.signal_external_semaphore(gu_sem_in)?;
                    let pending1 = pass.commit()?;
                    gu_in_foreign.store(true, Ordering::Release);
                    let gu_guard = handoff_ane_sync(
                        &gu.prog,
                        pending1,
                        gu_sem_in,
                        gu_sem_out,
                        ring,
                        &gu.quarantined,
                        "gate_up",
                    )?;

                    let mid = ctx.begin()?;
                    mid.set_short();
                    mid.wait_external_semaphore(gu_sem_out)?;
                    gu_guard.transfer_to_pass(&mid);
                    mid.external_buffer_acquire(gu_out_gpu)?;
                    if down_in_foreign.load(Ordering::Acquire) {
                        mid.external_buffer_acquire(down_in_gpu)?;
                    }
                    ane_k::swiglu_f16(
                        ctx,
                        &mid,
                        gu_out_gpu,
                        gu.out_stride,
                        gu_out_gpu,
                        gu.out_stride,
                        ff,
                        down_in_gpu,
                        down.in_stride,
                        m,
                        ff,
                    )?;
                    mid.external_buffer_release(gu_out_gpu)?;
                    mid.external_buffer_release(down_in_gpu)?;
                    mid.signal_external_semaphore(down_sem_in)?;
                    mid
                }
                GateUpProj::Split { gate, up } => {
                    let (
                        AneLinearBackend::DmaBufSync {
                            in_gpu: gate_in_gpu,
                            out_gpu: gate_out_gpu,
                            sems: gate_sems,
                            in_foreign: gate_in_foreign,
                            ..
                        },
                        AneLinearBackend::DmaBufSync {
                            in_gpu: up_in_gpu,
                            out_gpu: up_out_gpu,
                            sems: up_sems,
                            in_foreign: up_in_foreign,
                            ..
                        },
                    ) = (&mut gate.backend, &mut up.backend)
                    else {
                        bail!("unexpected ANE backend mismatch on split gate/up");
                    };
                    let (gate_sem_in, gate_sem_out) = gate_sems.next_pair();
                    let (up_sem_in, up_sem_out) = up_sems.next_pair();
                    if gate_in_foreign.load(Ordering::Acquire) {
                        pass.external_buffer_acquire(gate_in_gpu)?;
                    }
                    if up_in_foreign.load(Ordering::Acquire) {
                        pass.external_buffer_acquire(up_in_gpu)?;
                    }
                    ane_k::pack_f32_to_f16(
                        ctx,
                        &pass,
                        xn,
                        gate_in_gpu,
                        m,
                        hidden,
                        gate.in_stride,
                    )?;
                    ane_k::pack_f32_to_f16(
                        ctx,
                        &pass,
                        xn,
                        up_in_gpu,
                        m,
                        hidden,
                        up.in_stride,
                    )?;
                    pass.external_buffer_release(gate_in_gpu)?;
                    pass.external_buffer_release(up_in_gpu)?;
                    pass.signal_external_semaphore(gate_sem_in)?;
                    pass.signal_external_semaphore(up_sem_in)?;
                    let pending1 = pass.commit()?;
                    gate_in_foreign.store(true, Ordering::Release);
                    up_in_foreign.store(true, Ordering::Release);
                    let handoff = (|| -> Result<(QuarantineGuard, QuarantineGuard)> {
                        pending1.wait_submitted()?;
                        let gate_in_fd = gate_sem_in.export_sync_file()?;
                        let up_in_fd = up_sem_in.export_sync_file()?;
                        let gate_out_fd = gate
                            .prog
                            .exec_sync(gate_in_fd.as_ref(), true)?
                            .ok_or_else(|| {
                                anyhow!("H16_EXEC_SYNC (gate) returned no out_fence")
                            })?;
                        // Track gate fence immediately (retaining original on dup failure) so
                        // PendingRing::drop drains or quarantines ANE if `up` submission fails.
                        let gate_out_fd = ring.track_and_split_ane_fence(
                            gate_out_fd,
                            gate.quarantined.clone(),
                        )?;
                        let up_out_fd =
                            up.prog.exec_sync(up_in_fd.as_ref(), true)?.ok_or_else(
                                || anyhow!("H16_EXEC_SYNC (up) returned no out_fence"),
                            )?;
                        let up_out_fd = ring.track_and_split_ane_fence(
                            up_out_fd,
                            up.quarantined.clone(),
                        )?;
                        gate_sem_out.import_sync_file(Some(gate_out_fd))?;
                        let gate_guard = QuarantineGuard::new(&gate.quarantined);
                        up_sem_out.import_sync_file(Some(up_out_fd))?;
                        let up_guard = QuarantineGuard::new(&up.quarantined);
                        Ok((gate_guard, up_guard))
                    })();
                    let (gate_guard, up_guard) = match handoff {
                        Ok(guards) => guards,
                        Err(e) => {
                            gate.quarantined.store(true, Ordering::Release);
                            up.quarantined.store(true, Ordering::Release);
                            let _ = ring.push(pending1);
                            return Err(e);
                        }
                    };
                    ring.push(pending1)?;

                    let mid = ctx.begin()?;
                    mid.set_short();
                    mid.wait_external_semaphore(gate_sem_out)?;
                    gate_guard.transfer_to_pass(&mid);
                    mid.wait_external_semaphore(up_sem_out)?;
                    up_guard.transfer_to_pass(&mid);
                    mid.external_buffer_acquire(gate_out_gpu)?;
                    mid.external_buffer_acquire(up_out_gpu)?;
                    if down_in_foreign.load(Ordering::Acquire) {
                        mid.external_buffer_acquire(down_in_gpu)?;
                    }
                    ane_k::swiglu_f16(
                        ctx,
                        &mid,
                        gate_out_gpu,
                        gate.out_stride,
                        up_out_gpu,
                        up.out_stride,
                        0,
                        down_in_gpu,
                        down.in_stride,
                        m,
                        ff,
                    )?;
                    mid.external_buffer_release(gate_out_gpu)?;
                    mid.external_buffer_release(up_out_gpu)?;
                    mid.external_buffer_release(down_in_gpu)?;
                    mid.signal_external_semaphore(down_sem_in)?;
                    mid
                }
            };

            // 2. Kick `down` on ANE waiting on SwiGLU's fence, then unpack `down` -> `sout`.
            let pending2 = mid.commit()?;
            down_in_foreign.store(true, Ordering::Release);
            let down_guard = handoff_ane_sync(
                &down.prog,
                pending2,
                down_sem_in,
                down_sem_out,
                ring,
                &down.quarantined,
                "down",
            )?;

            let next = begin_pass(ctx)?;
            if let Some(run_gpu) = gpu_slice {
                run_gpu(&next)?;
            }
            next.wait_external_semaphore(down_sem_out)?;
            down_guard.transfer_to_pass(&next);
            next.external_buffer_acquire(down_out_gpu)?;
            if accumulate {
                ane_k::unpack_add_f16_to_f32(
                    ctx,
                    &next,
                    down_out_gpu,
                    down.out_stride,
                    0,
                    sout,
                    m,
                    hidden,
                )?;
            } else {
                ane_k::unpack_f16_to_f32(
                    ctx,
                    &next,
                    down_out_gpu,
                    down.out_stride,
                    0,
                    sout,
                    m,
                    hidden,
                )?;
            }
            next.external_buffer_release(down_out_gpu)?;
            next.memory_barrier()?;
            return Ok(next);
        }

        // Fallback: `drm_minor == 1` or `LILY_ANE_NO_DMABUF=1` CPU-mapped in-place path.
        if let Some(run_gpu) = gpu_slice {
            run_gpu(&pass)?;
        }
        pass.commit_wait()?;
        let xn_f32 = read_tensor_f32_prefix(xn, m * hidden)?;

        let AneLinearBackend::MmapInPlace {
            in_map: down_in_map,
            out_map: down_out_map,
        } = &mut down.backend
        else {
            bail!("unexpected ANE backend mismatch on down projection");
        };
        let down_stride = down.in_stride;
        match gate_up {
            GateUpProj::Fused(gu) => {
                let AneLinearBackend::MmapInPlace {
                    in_map: gu_in_map,
                    out_map: gu_out_map,
                } = &mut gu.backend
                else {
                    bail!("unexpected ANE backend mismatch on fused gate_up");
                };
                // SAFETY: GPU pass finished and ANE is idle on `gu`.
                pack_f32_to_fp16_surface(&xn_f32, m, hidden, gu.in_stride, unsafe {
                    gu_in_map.as_mut_slice()?
                })?;
                gu.prog.exec_in_place()?;
                // SAFETY: `gu` finished and `down` is idle.
                let gu_out = unsafe { gu_out_map.as_slice() };
                fused_swiglu_fp16_surfaces(
                    gu_out,
                    gu.out_stride,
                    gu_out,
                    gu.out_stride,
                    ff,
                    m,
                    ff,
                    down_stride,
                    unsafe { down_in_map.as_mut_slice()? },
                )?;
            }
            GateUpProj::Split { gate, up } => {
                let (
                    AneLinearBackend::MmapInPlace {
                        in_map: gate_in_map,
                        out_map: gate_out_map,
                    },
                    AneLinearBackend::MmapInPlace {
                        in_map: up_in_map,
                        out_map: up_out_map,
                    },
                ) = (&mut gate.backend, &mut up.backend)
                else {
                    bail!("unexpected ANE backend mismatch on split gate/up");
                };
                // SAFETY: GPU pass finished and ANE is idle on `gate` and `up`.
                pack_f32_to_fp16_surface(&xn_f32, m, hidden, gate.in_stride, unsafe {
                    gate_in_map.as_mut_slice()?
                })?;
                pack_f32_to_fp16_surface(&xn_f32, m, hidden, up.in_stride, unsafe {
                    up_in_map.as_mut_slice()?
                })?;
                gate.prog.exec_in_place()?;
                up.prog.exec_in_place()?;
                // SAFETY: `gate` and `up` finished and `down` is idle.
                fused_swiglu_fp16_surfaces(
                    unsafe { gate_out_map.as_slice() },
                    gate.out_stride,
                    unsafe { up_out_map.as_slice() },
                    up.out_stride,
                    0,
                    m,
                    ff,
                    down_stride,
                    unsafe { down_in_map.as_mut_slice()? },
                )?;
            }
        }

        down.prog.exec_in_place()?;
        let mut sout_f32 = vec![0.0f32; m * hidden];
        // SAFETY: `down` finished before reading output surface.
        unpack_fp16_surface_to_f32(
            unsafe { down_out_map.as_slice() },
            down.out_stride,
            m,
            hidden,
            &mut sout_f32,
        )?;
        if accumulate {
            let mut acc = read_tensor_f32_prefix(sout, m * hidden)?;
            for (a, b) in acc.iter_mut().zip(&sout_f32) {
                *a += *b;
            }
            write_tensor_f32_prefix(sout, &acc)?;
        } else {
            write_tensor_f32_prefix(sout, &sout_f32)?;
        }
        begin_pass(ctx)
    }
}

/// Packs row-major `[m, channels]` f32 into an ANE `[1, channels, 1, chunk_m]`
/// 64B-strided FP16 surface in parallel across channels.
pub fn pack_f32_to_fp16_surface(
    src: &[f32],
    m: usize,
    channels: usize,
    row_stride: usize,
    dst: &mut [u8],
) -> Result<()> {
    ensure!(src.len() >= m * channels, "src too small for [{m}, {channels}]");
    ensure!(
        dst.len() >= channels * row_stride && row_stride >= 2 * m,
        "dst surface too small"
    );
    dst[..channels * row_stride].par_chunks_exact_mut(row_stride).enumerate().for_each(
        |(c, row)| {
            for r in 0..m {
                let bits = f16::from_f32(src[r * channels + c]).to_bits().to_le_bytes();
                row[2 * r] = bits[0];
                row[2 * r + 1] = bits[1];
            }
        },
    );
    Ok(())
}

/// Computes `dst[c, r] = silu(gate[c, r]) * up[up_ch_offset + c, r]` directly in
/// ANE channel-major `[1, ff, 1, chunk_m]` 64B-strided FP16 layout with zero transpose.
#[allow(clippy::too_many_arguments)]
pub fn fused_swiglu_fp16_surfaces(
    gate_surf: &[u8],
    gate_stride: usize,
    up_surf: &[u8],
    up_stride: usize,
    up_ch_offset: usize,
    m: usize,
    ff: usize,
    dst_stride: usize,
    dst_surf: &mut [u8],
) -> Result<()> {
    ensure!(
        gate_surf.len() >= ff * gate_stride
            && up_surf.len() >= (up_ch_offset + ff) * up_stride
            && dst_surf.len() >= ff * dst_stride
            && gate_stride >= 2 * m
            && up_stride >= 2 * m
            && dst_stride >= 2 * m,
        "SwiGLU surface buffer too small"
    );
    dst_surf[..ff * dst_stride].par_chunks_exact_mut(dst_stride).enumerate().for_each(
        |(c, dst_row)| {
            let g_row = &gate_surf[c * gate_stride..c * gate_stride + 2 * m];
            let u_base = (up_ch_offset + c) * up_stride;
            let u_row = &up_surf[u_base..u_base + 2 * m];
            for r in 0..m {
                let g = f16::from_le_bytes([g_row[2 * r], g_row[2 * r + 1]]).to_f32();
                let u = f16::from_le_bytes([u_row[2 * r], u_row[2 * r + 1]]).to_f32();
                let y = (g / (1.0 + (-g).exp())) * u;
                let bits = f16::from_f32(y).to_bits().to_le_bytes();
                dst_row[2 * r] = bits[0];
                dst_row[2 * r + 1] = bits[1];
            }
        },
    );
    Ok(())
}

/// Computes `dst[c, r] = gelu_erf(src[c, r])` directly in ANE channel-major
/// `[1, channels, 1, chunk_m]` 64B-strided FP16 layout with zero transpose.
#[allow(clippy::excessive_precision)]
pub fn gelu_erf_fp16_surfaces(
    src_surf: &[u8],
    src_stride: usize,
    m: usize,
    channels: usize,
    dst_stride: usize,
    dst_surf: &mut [u8],
) -> Result<()> {
    ensure!(
        src_surf.len() >= channels * src_stride
            && dst_surf.len() >= channels * dst_stride
            && src_stride >= 2 * m
            && dst_stride >= 2 * m,
        "GELU-ERF surface buffer too small"
    );
    dst_surf[..channels * dst_stride]
        .par_chunks_exact_mut(dst_stride)
        .enumerate()
        .for_each(|(c, dst_row)| {
            let src_row = &src_surf[c * src_stride..c * src_stride + 2 * m];
            for r in 0..m {
                let x =
                    f16::from_le_bytes([src_row[2 * r], src_row[2 * r + 1]]).to_f32();
                let z = x * std::f32::consts::FRAC_1_SQRT_2;
                let sign = if z < 0.0 { -1.0 } else { 1.0 };
                let a = z.abs();
                let t = 1.0 / (1.0 + 0.3275911 * a);
                let poly = t
                    * (0.254829592
                        + t * (-0.284496736
                            + t * (1.421413741
                                + t * (-1.453152027 + t * 1.061405429))));
                let erf = sign * (1.0 - poly * (-a * a).exp());
                let y = 0.5 * x * (1.0 + erf);
                let bits = f16::from_f32(y).to_bits().to_le_bytes();
                dst_row[2 * r] = bits[0];
                dst_row[2 * r + 1] = bits[1];
            }
        });
    Ok(())
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an ANE
/// `[1, total_c, 1, chunk_m]` 64B-strided FP16 surface into row-major
/// `[m, out_channels]` f32 in parallel across rows.
pub fn unpack_fp16_surface_slice_to_f32(
    src: &[u8],
    row_stride: usize,
    ch_offset: usize,
    m: usize,
    out_channels: usize,
    dst: &mut [f32],
) -> Result<()> {
    ensure!(
        src.len() >= (ch_offset + out_channels) * row_stride && row_stride >= 2 * m,
        "src surface too small for channels {ch_offset}..{}",
        ch_offset + out_channels
    );
    ensure!(dst.len() >= m * out_channels, "dst too small for [{m}, {out_channels}]");
    dst[..m * out_channels].par_chunks_exact_mut(out_channels).enumerate().for_each(
        |(r, out_row)| {
            let off = 2 * r;
            for (c, slot) in out_row.iter_mut().enumerate() {
                let base = (ch_offset + c) * row_stride + off;
                *slot = f16::from_le_bytes([src[base], src[base + 1]]).to_f32();
            }
        },
    );
    Ok(())
}

/// Unpacks ANE `[1, channels, 1, chunk_m]` 64B-strided FP16 surface into
/// row-major `[m, channels]` f32 in parallel across rows.
pub fn unpack_fp16_surface_to_f32(
    src: &[u8],
    row_stride: usize,
    m: usize,
    channels: usize,
    dst: &mut [f32],
) -> Result<()> {
    unpack_fp16_surface_slice_to_f32(src, row_stride, 0, m, channels, dst)
}

#[cfg(test)]
#[path = "../../tests/unit/ane_ffn.rs"]
mod tests;
