//! Vulkan device context for Linux (Honeykrisp on Apple GPUs), with the API of
//! `metal.rs`: `lib.rs` mounts this file as `crate::metal` there, so the
//! kernels, the model and the server use one set of names on both systems.
//!
//! How the Metal 4 model of `metal.rs` maps to Vulkan:
//!
//! - **Kernels** are GLSL compute shaders in `src/kernels/vulkan/`, compiled
//!   to SPIR-V by `build.rs` and embedded, one per Metal kernel function and
//!   under its name ([`MetalContext::pipeline`] ignores the MSL source it is
//!   given). A dispatch's threadgroup size is the pipeline's local size, set
//!   through specialization constants 0 to 2, so there is one pipeline per
//!   kernel and threadgroup size.
//! - **Arguments** bind by GPU address, as on Metal 4: a dispatch's buffer
//!   and param addresses, with its thread grid, are its push constants
//!   (`common.glsl`), which the compiler reads once per dispatch, not per
//!   thread. A host param travels by the address of its copy in the pass's
//!   arena.
//! - **Ordering.** Dispatches of one command buffer overlap unless a barrier
//!   separates them (Honeykrisp encodes a barrier in the compute stream), so
//!   serial passes place one after every dispatch and concurrent passes at
//!   their levels, as on Metal. Command buffers run in submission order.
//! - **Events** ([`SharedEvent`]) are host objects. One thread per context
//!   submits every pass's program in commit order: a wait blocks it until the
//!   host has signalled, so the queue never holds a wait, as a gated Metal
//!   pass's feeder does ([`ComputePass::gate_host_waits`] is how every pass
//!   is submitted here). A second thread watches the queue's completion
//!   counter (a timeline semaphore each submission signals) and raises the
//!   events a program signals, the fence among them.
//! - **Jobs.** The kernel driver gives a GPU job about two seconds from its
//!   submission, so a pass is submitted as command buffers of a bounded
//!   number of dispatches, a few in flight at a time; a pass that says it
//!   is short ([`ComputePass::set_short`]) goes as one.
//! - **GPU time** is the host's: a pass's span runs from its first
//!   submission, or the end of the pass before it, to the completion the
//!   watcher saw. The per-kernel profile submits and waits for each dispatch
//!   alone and times it with GPU timestamps written around its dispatch
//!   ([`ProfileStamps`]), so a job's fixed cost (some 150 us, against kernels
//!   of 10 to 100) is not in the sample. On a device without timestamps it
//!   takes host time around each dispatch instead, less that cost as a
//!   trivial dispatch measures it when the context is made
//!   ([`MetalContext::calibrate_profile`]).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CStr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use ash::vk;
use core::ffi::c_void;
use core::ptr::NonNull;

use crate::tensor::Tensor;

include!(concat!(env!("OUT_DIR"), "/vulkan_kernels.rs"));

pub type Pipeline = vk::Pipeline;

/// A device buffer handle. Cloning shares the allocation, which is freed
/// when the last handle drops; the owner drops it only once every pass that
/// used it has completed. Like the context, a buffer stays on its thread.
pub type Buffer = Rc<GpuBuffer>;

pub struct Kernel {
    /// The kernel function's name (the pipeline's and the profile's key).
    pub name: &'static str,
}

impl Kernel {
    /// The subgroup size, 32 on every Apple GPU.
    pub fn thread_execution_width(&self) -> usize {
        32
    }

    /// Metal reports the threadgroup memory a pipeline reserves; SPIR-V
    /// pipelines do not, and nothing sizes anything by it.
    pub fn static_threadgroup_memory_length(&self) -> usize {
        0
    }
}

/// The MSL language version a kernel source requires. The shaders here are
/// built ahead of time, so every version names the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MslVersion {
    V3_1,
    V4_0,
    V4_1,
}

/// Largest `params` slice any dispatch passes.
const MAX_KERNEL_PARAMS: usize = 16;

/// The arguments of a dispatch (Metal allows 31; the kernels use up to
/// 30, e.g. `gemv_cmat_bf16_sets_x3`): what the push constants hold beside
/// the grid.
const MAX_BUFFER_BINDINGS: usize = 30;

/// Alignment of every inline param and address table in the arena.
const PARAM_ALIGN: usize = 16;

/// First arena chunk; a pass that outgrows it gets a larger one appended.
const ARENA_CHUNK: usize = 1 << 20;

/// The push constants of every kernel (`common.glsl`): the thread grid, a
/// reserved word (zero), and the arguments.
const PUSH_HEADER: usize = 16;
const PUSH_BYTES: u32 = (PUSH_HEADER + 8 * MAX_BUFFER_BINDINGS) as u32;

/// Total size of the static IQ lookup-table buffer uploaded once per device
/// (`glm53_quant.glsl`, `GLM53_LUT_*` offsets).
const IQ_LUTS_BYTES: usize = 45_056;

/// Static read-only GPU buffer holding ggml's IQ lookup tables, owned by
/// [`Dev`] and passed to shaders via specialization constants 3 and 4
/// (`LILY_IQ_LUTS_LO` / `LILY_IQ_LUTS_HI` in `common.glsl`).
struct IqLuts {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// 16-byte-aligned device address of the packed IQ lookup tables.
    address: u64,
}

impl IqLuts {
    /// Allocates and uploads the static IQ lookup tables on `device`. Adds up
    /// to 16 bytes of leading padding so `address` is guaranteed 16-byte
    /// aligned even on Vulkan implementations whose minimum buffer device
    /// address alignment is below 16 bytes.
    unsafe fn new(device: &ash::Device, memory_type: u32) -> Result<Self> {
        let alloc_size = (IQ_LUTS_BYTES + 16) as u64;
        // SAFETY: plain Vulkan calls; every error path cleans up handles made so far.
        unsafe {
            let buffer = device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(alloc_size)
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .context("creating IQ LUT buffer")?;
            let requirements = device.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = match device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut flags),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    device.destroy_buffer(buffer, None);
                    bail!("allocating {alloc_size}-byte IQ LUT buffer: {e}");
                }
            };
            if let Err(e) = device.bind_buffer_memory(buffer, memory, 0) {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                bail!("binding IQ LUT buffer memory: {e}");
            }
            let raw_addr = device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer),
            );
            let align_pad = ((16 - (raw_addr % 16)) % 16) as usize;
            let address = raw_addr + align_pad as u64;
            debug_assert!(address.is_multiple_of(16));
            let ptr = match device.map_memory(
                memory,
                0,
                alloc_size,
                vk::MemoryMapFlags::empty(),
            ) {
                Ok(ptr) => ptr.cast::<u8>(),
                Err(e) => {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                    bail!("mapping IQ LUT buffer memory: {e}");
                }
            };
            let lut_bytes = build_iq_luts();
            std::ptr::copy_nonoverlapping(
                lut_bytes.as_ptr(),
                ptr.add(align_pad),
                lut_bytes.len(),
            );
            device.unmap_memory(memory);
            Ok(Self { buffer, memory, address })
        }
    }
}

/// Packs ggml's IQ lookup tables at the fixed 16-byte-aligned offsets expected
/// by `src/kernels/vulkan/glm53_quant.glsl`.
fn build_iq_luts() -> Vec<u8> {
    let mut out = Vec::with_capacity(IQ_LUTS_BYTES);
    // 0..2048: IQ2_XXS grid (512 x u32).
    for &entry in &crate::gguf::IQ2XXS_GRID {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 2048);
    // 2048..6144: IQ2_XXS f16 grid (256 x uvec4: value p in low f16, p+4 in high f16).
    for &entry in &crate::gguf::IQ2XXS_GRID {
        let bytes = entry.to_le_bytes();
        for p in 0..4 {
            let lo = half::f16::from_f32(f32::from(bytes[p])).to_bits() as u32;
            let hi = half::f16::from_f32(f32::from(bytes[p + 4])).to_bits() as u32;
            out.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), 6144);
    // 6144..8192: IQ2_XXS f16 sign masks (128 x uvec4).
    for &signs in &crate::gguf::KSIGNS_IQ2XS {
        for p in 0..4 {
            let lo = if (signs >> p) & 1 != 0 { 0x8000u32 } else { 0 };
            let hi = if (signs >> (p + 4)) & 1 != 0 { 0x8000u32 } else { 0 };
            out.extend_from_slice(&(lo | (hi << 16)).to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), 8192);
    // 8192..12288: IQ2_XS grid (1024 x u32).
    for &entry in &crate::gguf_tables::IQ2XS_GRID {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 12288);
    // 12288..20480: IQ2_S grid (2048 x u32).
    for &entry in &crate::gguf::IQ2S_GRID {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 20480);
    // 20480..21504: IQ3_XXS grid (256 x u32).
    for &entry in &crate::gguf_tables::IQ3XXS_GRID {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 21504);
    // 21504..37888: IQ1_S grid (4096 x u32).
    for &entry in &crate::gguf_tables::IQ1S_GRID {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 37888);
    // 37888..41984: packed 2-bit signed ternary IQ1_S grid (1024 x u32).
    for pair in crate::gguf_tables::IQ1S_GRID.chunks_exact(2) {
        let pack16 = |entry: u64| -> u32 {
            let mut bits = 0u32;
            for (k, b) in entry.to_le_bytes().into_iter().enumerate() {
                bits |= u32::from(b & 3) << (2 * k);
            }
            bits
        };
        let word = pack16(pair[0]) | (pack16(pair[1]) << 16);
        out.extend_from_slice(&word.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 41984);
    fn push_iq2_packed(out: &mut Vec<u8>, grid: &[u64]) {
        for pair in grid.chunks_exact(2) {
            let mut word = 0u32;
            for (h, &entry) in pair.iter().enumerate() {
                for (k, b) in entry.to_le_bytes().into_iter().enumerate() {
                    debug_assert!(matches!(b, 8 | 25 | 43));
                    let code: u32 = match b {
                        8 => 0,
                        25 => 1,
                        _ => 2,
                    };
                    word |= code << (16 * h + 2 * k);
                }
            }
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    // 41984..44032: packed 2-bit IQ2_S grid (512 x u32).
    push_iq2_packed(&mut out, &crate::gguf::IQ2S_GRID);
    debug_assert_eq!(out.len(), 44032);
    // 44032..45056: packed 2-bit IQ2_XS grid (256 x u32).
    push_iq2_packed(&mut out, &crate::gguf_tables::IQ2XS_GRID);
    debug_assert_eq!(out.len(), IQ_LUTS_BYTES);
    out
}

/// Dispatches per command buffer of a serial and of a concurrent pass
/// (`LILY_VK_BATCH` sets both), and command buffers in flight
/// (`LILY_VK_WINDOW`). A prefill dispatch can take milliseconds and a decode
/// one tens of microseconds; the kernel times a job from its submission.
const SERIAL_BATCH: usize = 32;
const CONCURRENT_BATCH: usize = 128;
const WINDOW: u64 = 3;

/// Asks the scheduler to clock the calling thread's CPU as for a busy one
/// whenever the thread runs (a utilization clamp: `sched_setattr` with
/// `SCHED_FLAG_UTIL_CLAMP_MIN`; needs no privilege, and a kernel without
/// utilization clamps refuses it, which is ignored). What macOS does for a
/// user-interactive thread. The threads of a decode step run in bursts
/// between sleeps (the engine thread encodes a pass for under a millisecond
/// and then waits for tens; the submitter and the watcher wake for
/// microseconds), so the frequency governor sees little load and clocks
/// their CPUs low: on the M5 Max under `schedutil`, which changes a
/// cluster's frequency at most every 6 ms, a verify pass's encoding took
/// 6.4 ms where it takes 0.65 at the top clock, its n-gram staging 1.4 ms
/// where it takes 0.19, and a decode step's 0.5 where it takes 0.08, all
/// with the GPU idle (2026-11-11: speculative decode 31.4 to 27.6 ms per
/// step, plain 15.3 to 15.0). A thread that wakes after such a change is
/// still clocked low until the next one is allowed, which is what is left
/// of it (about one wait in ten). `LILY_VK_CLOCK=0` leaves the threads
/// alone.
fn clock_thread_high() {
    #[repr(C)]
    struct SchedAttr {
        size: u32,
        sched_policy: u32,
        sched_flags: u64,
        sched_nice: i32,
        sched_priority: u32,
        sched_runtime: u64,
        sched_deadline: u64,
        sched_period: u64,
        sched_util_min: u32,
        sched_util_max: u32,
    }
    const SCHED_FLAG_KEEP_POLICY: u64 = 0x08;
    const SCHED_FLAG_KEEP_PARAMS: u64 = 0x10;
    const SCHED_FLAG_UTIL_CLAMP_MIN: u64 = 0x20;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LILY_VK_CLOCK").is_none_or(|v| v != "0")) {
        return;
    }
    let attr = SchedAttr {
        size: size_of::<SchedAttr>() as u32,
        sched_policy: 0,
        sched_flags: SCHED_FLAG_KEEP_POLICY
            | SCHED_FLAG_KEEP_PARAMS
            | SCHED_FLAG_UTIL_CLAMP_MIN,
        sched_nice: 0,
        sched_priority: 0,
        sched_runtime: 0,
        sched_deadline: 0,
        sched_period: 0,
        sched_util_min: 1024,
        sched_util_max: 0,
    };
    // SAFETY: a valid attribute block of the size it states, for the calling
    // thread (0).
    let set = unsafe { libc::syscall(libc::SYS_sched_setattr, 0, &raw const attr, 0) };
    if set != 0 && std::env::var_os("LILY_VK_TRACE").is_some() {
        eprintln!("vulkan: no utilization clamp: {}", std::io::Error::last_os_error());
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok().filter(|&v| v > 0)
}

// The per-kernel profile (`profile`) and the busy time (`busy`), shared with
// the Metal backend.
include!("gpu_stats.rs");

/// A timeline of the passes and their command buffers
/// (`LILY_VK_TRACE=<file>`), for finding where a decode step's wall time goes
/// beside its kernels: every event is one line of the file, written when the
/// context is dropped, with its time on the host clock ([`host_secs`]). The
/// GPU's start and end of a pass are timestamps it writes itself, moved to
/// the host clock with VK_KHR_calibrated_timestamps. Under the trace the
/// watcher waits for every command buffer, and a stamp at the boundary of
/// two command buffers holds the second back about 0.2 ms (which is why
/// only a pass's ends are stamped unless asked): wall times under it are
/// close to, not exactly, production's. The kernel driver's own trace
/// events (`aurora_g17_complete`) carry every job's start and end without
/// that cost, and its `seq` is the queue serial here.
///
/// Events, as `secs kind label pass a b`:
///
/// - `open`/`close`: a command buffer's recording began and ended (`a` its
///   slot, `b` its dispatches); `end` the pass's encoding ended (`a` the
///   nanoseconds of it spent in the driver's recording calls, `b` those in
///   [`ComputePass::dispatch_with`] as a whole); `commit` it went to the
///   submitter; `taken` the submitter reached it.
/// - `window`/`submit`/`submitted`: the submitter began waiting for room in
///   the window, entered `vkQueueSubmit` and returned from it (`a` the slot,
///   `b` the queue serial); `gate`/`gated` it began and ended a host wait.
/// - `gpu_start`/`gpu_end`: the GPU's own stamps of slot `a` (a pass's
///   first start and last end, or every command buffer's: [`stamp_all`]);
///   `seen`: the watcher saw serial `b` (slot `a`) complete.
/// - `signal`/`fence`: the watcher raised an event of the pass, and its
///   fence; `woke`: the thread waiting for the pass ran again.
/// - `mark`: a point of the host's own work ([`mark`]).
pub mod trace {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    struct Event {
        secs: f64,
        kind: &'static str,
        label: &'static str,
        pass: u64,
        a: u64,
        b: u64,
    }

    struct Trace {
        path: PathBuf,
        events: Mutex<Vec<Event>>,
    }

    static TRACE: OnceLock<Option<Trace>> = OnceLock::new();
    static PASSES: AtomicU64 = AtomicU64::new(0);

    fn get() -> Option<&'static Trace> {
        TRACE
            .get_or_init(|| {
                std::env::var_os("LILY_VK_TRACE").filter(|v| !v.is_empty()).map(
                    |path| Trace {
                        path: path.into(),
                        events: Mutex::new(Vec::with_capacity(1 << 16)),
                    },
                )
            })
            .as_ref()
    }

    /// Whether the trace is on.
    pub fn on() -> bool {
        get().is_some()
    }

    pub(super) fn next_pass() -> u64 {
        PASSES.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) fn event_at(
        secs: f64,
        kind: &'static str,
        label: &'static str,
        pass: u64,
        a: u64,
        b: u64,
    ) {
        if let Some(trace) = get()
            && let Ok(mut events) = trace.events.lock()
        {
            events.push(Event { secs, kind, label, pass, a, b });
        }
    }

    pub(super) fn event(
        kind: &'static str,
        label: &'static str,
        pass: u64,
        a: u64,
        b: u64,
    ) {
        if on() {
            event_at(super::host_secs(), kind, label, pass, a, b);
        }
    }

    /// Records a point of the host's own work, by name, with the CPU the
    /// calling thread is on.
    pub fn mark(label: &'static str) {
        if on() {
            // SAFETY: no preconditions.
            let cpu = unsafe { libc::sched_getcpu() };
            event("mark", label, 0, cpu.max(0) as u64, 0);
        }
    }

    /// Whether every command buffer is stamped by the GPU
    /// (`LILY_VK_TRACE_STAMPS=all`), not only a pass's first and last. A
    /// stamped boundary between two command buffers costs about 0.2 ms the
    /// unstamped one does not (2026-11-11), so the default leaves the inner
    /// ones alone.
    pub(super) fn stamp_all() -> bool {
        static ALL: OnceLock<bool> = OnceLock::new();
        *ALL.get_or_init(|| {
            std::env::var_os("LILY_VK_TRACE_STAMPS").is_some_and(|v| v == "all")
        })
    }

    /// Whether no command buffer is stamped (`LILY_VK_TRACE_STAMPS=none`):
    /// the host's events alone, for a run timed from outside (the kernel
    /// driver's own trace events carry the GPU's start and end of every job).
    pub(super) fn stamp_none() -> bool {
        std::env::var_os("LILY_VK_TRACE_STAMPS").is_some_and(|v| v == "none")
    }

    /// Writes the events recorded so far to the trace file and forgets them.
    pub fn dump() {
        use std::io::Write;
        let Some(trace) = get() else { return };
        let Ok(mut events) = trace.events.lock() else { return };
        let written = std::fs::File::create(&trace.path).and_then(|file| {
            let mut out = std::io::BufWriter::new(file);
            for e in events.iter() {
                writeln!(
                    out,
                    "{:.7}\t{}\t{}\t{}\t{}\t{}",
                    e.secs,
                    e.kind,
                    if e.label.is_empty() { "-" } else { e.label },
                    e.pass,
                    e.a,
                    e.b
                )?;
            }
            out.flush()
        });
        if let Err(e) = written {
            eprintln!("vulkan: writing the trace {}: {e}", trace.path.display());
        }
        events.clear();
    }
}

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR`, which the `ash` release in
/// use predates.
#[repr(C)]
struct Bfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    shader_bfloat16_type: vk::Bool32,
    shader_bfloat16_dot_product: vk::Bool32,
    shader_bfloat16_cooperative_matrix: vk::Bool32,
}
const BFLOAT16_FEATURES: vk::StructureType = vk::StructureType::from_raw(1000141000);
const BFLOAT16_EXTENSION: &CStr = c"VK_KHR_shader_bfloat16";
/// `VK_COMPONENT_TYPE_BFLOAT16_KHR`, which the `ash` release in use predates.
const BFLOAT16_COMPONENT: vk::ComponentTypeKHR =
    vk::ComponentTypeKHR::from_raw(1000141000);
const COOPERATIVE_MATRIX_EXTENSION: &CStr = c"VK_KHR_cooperative_matrix";

/// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`, which the `ash` release
/// in use predates.
#[repr(C)]
struct CooperativeMatrix2Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    workgroup_scope: vk::Bool32,
    flexible_dimensions: vk::Bool32,
    reductions: vk::Bool32,
    conversions: vk::Bool32,
    per_element_operations: vk::Bool32,
    tensor_addressing: vk::Bool32,
    block_loads: vk::Bool32,
}
const COOPERATIVE_MATRIX2_FEATURES: vk::StructureType =
    vk::StructureType::from_raw(1000593000);
const COOPERATIVE_MATRIX2_EXTENSION: &CStr = c"VK_NV_cooperative_matrix2";

/// Whether a device's cooperative matrix shapes include the subgroup
/// 16 x 16 x 16 products the kernels use: f16 and bfloat inputs summed in
/// f32, and bfloat inputs summed in bfloat.
fn matrix16(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    [
        (T::FLOAT16, T::FLOAT32),
        (BFLOAT16_COMPONENT, T::FLOAT32),
        (BFLOAT16_COMPONENT, BFLOAT16_COMPONENT),
    ]
    .iter()
    .all(|&(input, sum)| {
        props.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && (p.a_type, p.b_type) == (input, input)
                && (p.c_type, p.result_type) == (sum, sum)
                && p.scope == vk::ScopeKHR::SUBGROUP
        })
    })
}

/// Whether a device's cooperative matrix shapes include the unsaturated
/// subgroup 16 x 16 x 16 SINT8 x UINT8 -> SINT32 and SINT8 x SINT8 -> SINT32
/// products.
fn matrix16_int8(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    let has = |b_type| {
        props.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.a_type == T::SINT8
                && p.b_type == b_type
                && (p.c_type, p.result_type) == (T::SINT32, T::SINT32)
                && p.scope == vk::ScopeKHR::SUBGROUP
                && p.saturating_accumulation == vk::FALSE
        })
    };
    has(T::UINT8) && has(T::SINT8)
}

/// Whether a device's cooperative matrix shapes include the subgroup
/// 8 x 8 x 8 bfloat product summed in f32 (supported on non-matrix-unit
/// Apple Silicon GPUs via Borealis).
fn matrix8_bf16(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    props.iter().any(|p| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.m_size == 8
            && p.n_size == 8
            && p.k_size == 8
            && p.a_type == BFLOAT16_COMPONENT
            && p.b_type == BFLOAT16_COMPONENT
            && p.c_type == T::FLOAT32
            && p.result_type == T::FLOAT32
    })
}

/// Whether a device's cooperative matrix shapes include the subgroup
/// 8 x 8 x 8 fp16 product summed in f32.
fn matrix8_f16(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    props.iter().any(|p| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.m_size == 8
            && p.n_size == 8
            && p.k_size == 8
            && p.a_type == T::FLOAT16
            && p.b_type == T::FLOAT16
            && p.c_type == T::FLOAT32
            && p.result_type == T::FLOAT32
    })
}

/// The SPIR-V capabilities a device without matrix units cannot run:
/// BFloat16TypeKHR, BFloat16DotProductKHR, BFloat16CooperativeMatrixKHR,
/// CooperativeMatrixKHR.
const NEEDS_MATRIX_UNITS: [u32; 4] = [5116, 5117, 5118, 6022];
const NEEDS_BFLOAT16: [u32; 3] = [5116, 5117, 5118];
const CAP_COOPERATIVE_MATRIX: u32 = 6022;

/// The capabilities a SPIR-V module declares: its `OpCapability`
/// instructions, which follow the 5-word header.
fn spirv_capabilities(words: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let mut at = 5;
    std::iter::from_fn(move || {
        let (&first, &cap) = (words.get(at)?, words.get(at + 1)?);
        let count = (first >> 16) as usize;
        // OpCapability (17), two words; it precedes every other instruction.
        (first & 0xffff == 17 && count == 2).then(|| {
            at += 2;
            cap
        })
    })
}

/// Whether a SPIR-V module declares any `OpTypeCooperativeMatrixKHR` with rows
/// or columns larger than 8 (e.g. 16x16 matrix-unit shaders).
fn spirv_needs_matrix16(words: &[u32]) -> bool {
    let mut consts = HashMap::new();
    let mut at = 5usize;
    while at < words.len() {
        let first = words[at];
        let count = (first >> 16) as usize;
        let op = first & 0xffff;
        if count == 0 || at + count > words.len() {
            break;
        }
        // OpConstant (43) with a single 32-bit literal word.
        if op == 43 && count == 4 {
            consts.insert(words[at + 2], words[at + 3]);
        } else if op == 4456 && count >= 7 {
            // OpTypeCooperativeMatrixKHR: id, component, scope, rows, cols, use.
            let rows = consts.get(&words[at + 4]).copied().unwrap_or(0);
            let cols = consts.get(&words[at + 5]).copied().unwrap_or(0);
            if rows > 8 || cols > 8 {
                return true;
            }
        }
        at += count;
    }
    false
}

/// Whether a SPIR-V module declares any 16x16 (rows or cols > 8)
/// `OpTypeCooperativeMatrixKHR` with an 8-bit integer component type.
fn spirv_needs_matrix16_int8(words: &[u32]) -> bool {
    let mut consts = HashMap::new();
    let mut int8_types = std::collections::HashSet::new();
    let mut at = 5usize;
    while at < words.len() {
        let first = words[at];
        let count = (first >> 16) as usize;
        let op = first & 0xffff;
        if count == 0 || at + count > words.len() {
            break;
        }
        // OpTypeInt (21): id, width, signedness.
        if op == 21 && count == 4 && words[at + 2] == 8 {
            int8_types.insert(words[at + 1]);
        } else if op == 43 && count == 4 {
            // OpConstant (43) with a single 32-bit literal word.
            consts.insert(words[at + 2], words[at + 3]);
        } else if op == 4456 && count >= 7 {
            // OpTypeCooperativeMatrixKHR: id, component, scope, rows, cols, use.
            let comp = words[at + 2];
            let rows = consts.get(&words[at + 4]).copied().unwrap_or(0);
            let cols = consts.get(&words[at + 5]).copied().unwrap_or(0);
            if int8_types.contains(&comp) && (rows > 8 || cols > 8) {
                return true;
            }
        }
        at += count;
    }
    false
}

/// Embedded SPIR-V bytes of a compiled Vulkan kernel, if built into this crate.
#[cfg(test)]
pub(crate) fn kernel_spirv(name: &str) -> Option<&'static [u8]> {
    KERNELS.iter().find(|(kernel, _)| *kernel == name).map(|(_, bytes)| *bytes)
}

/// Whether the SPIR-V module `bytes` declares any capability in [`NEEDS_MATRIX_UNITS`].
#[cfg(test)]
pub(crate) fn spirv_needs_matrix_units(bytes: &[u8]) -> Result<bool> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
        .context("decoding SPIR-V module")?;
    Ok(spirv_capabilities(&words).any(|c| NEEDS_MATRIX_UNITS.contains(&c)))
}

/// SPIR-V `OpCapability` operands declared by the compiled module `bytes`.
#[cfg(test)]
pub(crate) fn spirv_declared_capabilities(bytes: &[u8]) -> Result<Vec<u32>> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
        .context("decoding SPIR-V module")?;
    Ok(spirv_capabilities(&words).collect())
}

/// The device and what lives as long as it: shared by the context, its
/// buffers and its two threads, destroyed with the last of them.
struct Dev {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    layout: vk::PipelineLayout,
    /// Signalled to `n` by the `n`th command buffer submitted.
    completed: vk::Semaphore,
    /// Primary memory type (VRAM on discrete GPUs; unified memory on iGPUs).
    memory_type: u32,
    /// Separate non-`DEVICE_LOCAL` host-visible system RAM memory type on
    /// discrete GPUs, allowing cold weights to live in system RAM and be read
    /// directly by shaders over PCIe via `SHADER_DEVICE_ADDRESS`.
    host_memory_type: Option<u32>,
    /// True when the physical device is a discrete GPU (separate VRAM and
    /// system RAM heaps).
    is_discrete: bool,
    /// The heap `memory_type` belongs to.
    heap_index: u32,
    /// Size of the primary `DEVICE_LOCAL` heap in bytes.
    heap_bytes: u64,
    /// VK_EXT_memory_budget, when the device has it: the driver's estimate
    /// of how much of the heap this process can allocate now
    /// ([`MetalContext::heap_budget`]).
    memory_budget: bool,
    /// Available budget of the primary `DEVICE_LOCAL` heap (`VK_EXT_memory_budget`
    /// when reported, otherwise `heap_bytes`).
    vram_budget_bytes: u64,
    /// Available budget of the separate host-visible system RAM heap (0 on
    /// unified-memory GPUs).
    host_heap_bytes: u64,
    modules: Mutex<HashMap<&'static str, vk::ShaderModule>>,
    pipelines: Mutex<HashMap<(&'static str, [u32; 3]), vk::Pipeline>>,
    allocated: AtomicUsize,
    vram_allocated: AtomicUsize,
    host_allocated: AtomicUsize,
    allocations: AtomicUsize,
    /// Bytes of host memory that live buffers import (`import_host`).
    imported: AtomicUsize,
    /// How much host memory [`MetalContext::new_buffer_mapped`] imports
    /// before it reads instead ([`aurora_import_limit`]); `None`: no limit.
    import_limit: Option<u64>,
    /// VK_EXT_external_memory_host, when the device has it: buffers over host
    /// memory, without a copy.
    host_import: Option<HostImport>,
    /// VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf, when the
    /// device has both and reports DMA-BUF import/export support for our buffer
    /// usage flags: zero-copy DMA-BUF buffer import/export with other DRM or
    /// accel devices (such as `accel/ane`).
    dma_buf: Option<DmaBufExt>,
    /// VK_EXT_queue_family_foreign, required for queue-family ownership
    /// transfers between Vulkan and a separate device/driver (`accel/ane`).
    queue_family_foreign: bool,
    /// VK_KHR_external_semaphore_fd, when the device has it: cross-device
    /// `SYNC_FILE` / `OPAQUE_FD` semaphore import/export for in-kernel fencing.
    ext_sem_fd: Option<ExtSemaphoreFd>,
    /// Number of submitted Vulkan batches currently waiting on an external
    /// semaphore (`WaitExternal`), decremented once the batch's fence completes.
    ext_wait_in_flight: AtomicUsize,
    /// Set once any accepted queue wait fails without confirmed completion
    /// (e.g. a timed-out external semaphore wait); prevents Drop paths from
    /// destroying buffers, semaphores, query pools, or command pools that the
    /// GPU may still reference.
    queue_unconfirmed: AtomicBool,
    /// VK_EXT_pageable_device_local_memory, when the device has it: memory
    /// priority 1.0 keeps a buffer's memory resident.
    priority: Option<ash::ext::pageable_device_local_memory::Device>,
    /// Whether the device exposes VK_EXT_pageable_device_local_memory
    /// ([`MetalContext::pages_device_memory`]), enabled or not.
    pageable_memory: bool,
    /// Whether VK_KHR_cooperative_matrix and VK_KHR_shader_bfloat16 are
    /// enabled with 16x16x16 shapes: the 16x16 matrix-unit kernels (`_nax`,
    /// `_mu`) need both.
    matrix_units: bool,
    /// Whether the device advertises unsaturated subgroup 16x16x16
    /// SINT8 x UINT8 -> SINT32 cooperative matrices plus the 8-bit storage and
    /// subgroup features the INT8 grouped kernels require.
    matrix16_int8_hw: bool,
    /// Whether `matrix16_int8_hw` is true and the startup layout probe
    /// confirmed the driver's cooperative-matrix lane layout matches
    /// `matmul.glsl`.
    matrix16_int8: AtomicBool,
    /// Whether VK_KHR_cooperative_matrix and VK_KHR_shader_bfloat16 are
    /// enabled with subgroup 8x8x8 BF16 -> F32 shapes (`_m8` kernels).
    matrix8_bf16: bool,
    /// Whether VK_KHR_cooperative_matrix and shaderFloat16 are enabled with
    /// subgroup 8x8x8 FP16 -> F32 shapes.
    matrix8_f16: bool,
    /// Whether Vulkan 1.2 `shaderInt8` is enabled: shaders using `unpack8`
    /// (`OpCapability Int8`) require this feature.
    shader_int8: bool,
    /// Whether VK_NV_cooperative_matrix2's conversions, reductions and
    /// per-element operations are enabled (the operations on a matrix in
    /// registers that the `_cm2` kernels use).
    cooperative_matrix_register_ops: bool,
    /// Whether the GPU is an Apple G13..G16 (M1..M4: no matrix units, 32-wide
    /// subgroups): its decode GEMVs take the G16 kernels (`gemv_g16.comp`).
    g16: bool,
    /// Whether the GPU is an Apple G13 (M1): its smaller register file prefers
    /// `sgemm_*_m8_small` (32x64, 128 threads, 8 MatC8 accumulators/subgroup)
    /// over the 64x128 16-accumulator tile (+33% prefill on M1 Air, 2026-12-06).
    prefer_small_m8: bool,
    /// Whether every pipeline requests 32-lane subgroups. The kernels are
    /// written for 32 lanes, the only width Apple's GPUs have; a device
    /// that defaults to another width (RADV runs RDNA compute in wave64) but
    /// can run 32 gets them requested, and one that can do neither is
    /// refused. On Apple's GPUs the request is never made.
    subgroup32: bool,
    /// VK_KHR_calibrated_timestamps, enabled for the trace ([`trace`]).
    calibrated: Option<ash::khr::calibrated_timestamps::Device>,
    /// `limits.maxComputeWorkGroupInvocations` (capped by `maxComputeWorkGroupSize[0]`).
    max_workgroup_invocations: usize,
    /// `limits.maxComputeSharedMemorySize`, in bytes.
    max_workgroup_shared_memory: usize,
    /// Whether compute shaders support `VK_SUBGROUP_FEATURE_ARITHMETIC_BIT` and
    /// `VK_SUBGROUP_FEATURE_VOTE_BIT`.
    subgroup_arithmetic_vote: bool,
    /// Static read-only GPU buffer holding ggml's IQ lookup tables.
    iq_luts: IqLuts,
}

/// How the device imports host memory.
struct HostImport {
    fns: ash::ext::external_memory_host::Device,
    /// `minImportedHostPointerAlignment`: the address and size of host memory
    /// a buffer is made over are multiples of it.
    alignment: usize,
}

/// How the device imports and exports DMA-BUF file descriptors.
struct DmaBufExt {
    fns: ash::khr::external_memory_fd::Device,
    importable: bool,
    exportable: bool,
    dedicated_only: bool,
}

/// How the device imports and exports external semaphore file descriptors.
struct ExtSemaphoreFd {
    fns: ash::khr::external_semaphore_fd::Device,
    sync_file_import: bool,
    sync_file_export: bool,
    opaque_fd_import: bool,
    opaque_fd_export: bool,
}

/// External memory and synchronization capabilities reported by the Vulkan
/// device, for zero-copy cross-accelerator interop (e.g. `accel/ane` <-> AGX).
#[derive(Clone, Copy, Debug)]
pub struct ExternalInteropCaps {
    pub host_memory: bool,
    pub host_alignment: usize,
    pub dma_buf: bool,
    pub queue_family_foreign: bool,
    pub external_semaphore_fd: bool,
    pub sync_file_import: bool,
    pub sync_file_export: bool,
    pub opaque_fd_import: bool,
    pub opaque_fd_export: bool,
}

// SAFETY: Vulkan handles are plain values; the queue is used by the
// submitter thread alone and everything else here is internally
// synchronized by Vulkan or by the mutexes.
unsafe impl Send for Dev {}
unsafe impl Sync for Dev {}

impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: the last owner; nothing uses the device any more.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(pipelines) = self.pipelines.lock() {
                for &pipeline in pipelines.values() {
                    self.device.destroy_pipeline(pipeline, None);
                }
            }
            if let Ok(modules) = self.modules.lock() {
                for &module in modules.values() {
                    self.device.destroy_shader_module(module, None);
                }
            }
            if !self.queue_unconfirmed.load(Ordering::Acquire) {
                self.device.destroy_buffer(self.iq_luts.buffer, None);
                self.device.free_memory(self.iq_luts.memory, None);
            }
            self.device.destroy_semaphore(self.completed, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Priority rank for automatic Vulkan physical device selection: discrete GPUs
/// beat integrated GPUs, which beat virtual/other devices and software CPUs.
fn device_type_rank(ty: vk::PhysicalDeviceType) -> u8 {
    match ty {
        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::OTHER => 1,
        vk::PhysicalDeviceType::CPU => 0,
        _ => 1,
    }
}

/// Chooses the best physical device index given `(name, type, device_local_bytes,
/// eligible)` tuples and an optional `LILY_VK_DEVICE` selector (index or
/// case-insensitive substring match).
fn select_physical_device_index(
    candidates: &[(String, vk::PhysicalDeviceType, u64, bool)],
    selector: Option<&str>,
) -> Result<usize> {
    ensure!(!candidates.is_empty(), "no Vulkan device found");
    if let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(idx) = sel.parse::<usize>() {
            ensure!(
                idx < candidates.len(),
                "LILY_VK_DEVICE={idx} out of range (found {} Vulkan device(s))",
                candidates.len()
            );
            return Ok(idx);
        }
        let needle = sel.to_ascii_lowercase();
        if let Some(idx) = candidates
            .iter()
            .position(|(name, _, _, _)| name.to_ascii_lowercase().contains(&needle))
        {
            return Ok(idx);
        }
        let available: Vec<String> = candidates
            .iter()
            .enumerate()
            .map(|(i, (name, _, _, _))| format!("[{i}] {name}"))
            .collect();
        bail!(
            "LILY_VK_DEVICE={sel:?} matched no Vulkan device (available: {})",
            available.join(", ")
        );
    }
    let best = candidates
        .iter()
        .enumerate()
        .max_by_key(|&(idx, &(_, ty, vram, eligible))| {
            (eligible, device_type_rank(ty), vram, usize::MAX - idx)
        })
        .map(|(idx, _)| idx)
        .ok_or_else(|| anyhow!("no Vulkan device found"))?;
    Ok(best)
}

/// Picks the Vulkan physical device to open, honoring `LILY_VK_DEVICE` when
/// set and otherwise preferring discrete GPUs over integrated GPUs and CPUs.
///
/// # Safety
///
/// `instance` and every handle in `devices` must be valid Vulkan handles.
unsafe fn pick_physical_device(
    instance: &ash::Instance,
    devices: &[vk::PhysicalDevice],
) -> Result<vk::PhysicalDevice> {
    let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut candidates = Vec::with_capacity(devices.len());
    for &dev in devices {
        // SAFETY: caller guarantees valid instance and device handles.
        let (props, mem, queues, features) = unsafe {
            (
                instance.get_physical_device_properties(dev),
                instance.get_physical_device_memory_properties(dev),
                instance.get_physical_device_queue_family_properties(dev),
                instance.get_physical_device_features(dev),
            )
        };
        let name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from("unknown"));
        let has_compute =
            queues.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE));
        let has_mem = (0..mem.memory_type_count)
            .any(|i| mem.memory_types[i as usize].property_flags.contains(wanted));
        let vram: u64 = (0..mem.memory_heap_count)
            .filter(|&i| {
                mem.memory_heaps[i as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|i| mem.memory_heaps[i as usize].size)
            .max()
            .unwrap_or(0);
        let has_integers = features.shader_int64 == vk::TRUE && features.shader_int16 == vk::TRUE;
        candidates.push((name, props.device_type, vram, has_compute && has_mem && has_integers));
    }
    let selector = std::env::var("LILY_VK_DEVICE").ok();
    let idx = select_physical_device_index(&candidates, selector.as_deref())?;
    Ok(devices[idx])
}

impl Dev {
    fn new() -> Result<Arc<Self>> {
        // SAFETY: plain Vulkan calls on valid handles throughout.
        unsafe {
            let entry =
                ash::Entry::load().context("loading the Vulkan loader (libvulkan)")?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"lily")
                .api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .context("creating a Vulkan instance")?;
            let devices = instance.enumerate_physical_devices()?;
            let physical = pick_physical_device(&instance, &devices)?;
            let phys_props = instance.get_physical_device_properties(physical);
            let is_discrete =
                phys_props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let extensions =
                instance.enumerate_device_extension_properties(physical)?;
            let has = |name: &CStr| {
                extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
            };
            let coop_inst = has(COOPERATIVE_MATRIX_EXTENSION).then(|| {
                ash::khr::cooperative_matrix::Instance::new(&entry, &instance)
            });
            let coop_props = match &coop_inst {
                Some(inst) => inst
                    .get_physical_device_cooperative_matrix_properties(physical)
                    .context("querying the cooperative matrix shapes")?,
                None => Vec::new(),
            };
            let has_cmat_ext = has(COOPERATIVE_MATRIX_EXTENSION);
            let has_bf16_ext = has(BFLOAT16_EXTENSION);
            let want_matrix_units =
                has_cmat_ext && has_bf16_ext && matrix16(&coop_props);
            let want_matrix16_int8 =
                want_matrix_units && matrix16_int8(&coop_props);
            let want_matrix8_bf16 =
                has_cmat_ext && has_bf16_ext && matrix8_bf16(&coop_props);
            let want_matrix8_f16 = has_cmat_ext && matrix8_f16(&coop_props);
            let query_cmat = want_matrix_units || want_matrix8_bf16 || want_matrix8_f16;
            let query_bf16 = want_matrix_units || want_matrix8_bf16;
            let queue_family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or_else(|| anyhow!("no compute queue"))?
                as u32;

            // Everything the device supports of the feature sets the shaders
            // draw on, enabled as queried.
            let mut bfloat = Bfloat16Features {
                s_type: BFLOAT16_FEATURES,
                p_next: std::ptr::null_mut(),
                shader_bfloat16_type: 0,
                shader_bfloat16_dot_product: 0,
                shader_bfloat16_cooperative_matrix: 0,
            };
            // Memory priorities, when the driver can keep memory resident:
            // linked into the optional tail while queried, and pruned when
            // either feature is absent.
            let can_prioritize = has(ash::ext::memory_priority::NAME)
                && has(ash::ext::pageable_device_local_memory::NAME);
            let mut pageable =
                vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
            let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
            let mut tail: *mut std::ffi::c_void = std::ptr::null_mut();
            if can_prioritize {
                priority.p_next = (&raw mut pageable).cast();
                tail = (&raw mut priority).cast();
            }
            // VK_NV_cooperative_matrix2, when the device has it: chained
            // ahead of memory priorities while queried, and pruned when it
            // offers no feature or 16x16 matrix units are unavailable.
            let has_cooperative2 =
                want_matrix_units && has(COOPERATIVE_MATRIX2_EXTENSION);
            let mut cooperative2 = CooperativeMatrix2Features {
                s_type: COOPERATIVE_MATRIX2_FEATURES,
                p_next: tail,
                workgroup_scope: 0,
                flexible_dimensions: 0,
                reductions: 0,
                conversions: 0,
                per_element_operations: 0,
                tensor_addressing: 0,
                block_loads: 0,
            };
            if has_cooperative2 {
                tail = (&raw mut cooperative2).cast();
            }
            if query_bf16 {
                bfloat.p_next = tail;
                tail = (&raw mut bfloat).cast();
            }
            let mut cooperative =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            if query_cmat {
                cooperative.p_next = tail;
                tail = (&raw mut cooperative).cast();
            }
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
            // Keep v13 -> v12 -> v11 at the head of the p_next chain and attach
            // all optional feature structs after v11 so pruning any optional
            // struct never drops v13/v12/v11.
            v11.p_next = tail;
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
            instance.get_physical_device_features2(physical, &mut features);
            let core = features.features;
            ensure!(
                core.shader_int64 == vk::TRUE && core.shader_int16 == vk::TRUE,
                "the Vulkan device lacks 64-bit or 16-bit integers"
            );
            // Of the core features only the integer widths: a feature that
            // is enabled is paid for whether it is used or not. With sparse
            // residency on, Borealis compiles a residency lookup around
            // every load through a pointer (measured on the MoE gathers,
            // 2026-11-10); robust buffer access is a bounds check each.
            features.features = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(true);
            // Nor capture/replay of buffer addresses, which lily never uses:
            // with it a driver must assume memory can have a second GPU
            // address, and Borealis on M5 then flushes with memory scope
            // at every barrier.
            // SAFETY: walks the chain built above through the pointers it
            // holds: `push_next` stored the borrows of v11, v12, v13, and
            // `v11.p_next` holds `&raw mut` pointers to the optional stack
            // structs. Every entry is a live feature structure on this stack
            // frame. Until `create_device` reads the chain, v11/v12/v13 get no
            // direct access or fresh reference; all reads and link pruning
            // below traverse through `features.p_next` via raw pointers.
            let mut found = false;
            let mut v12_vulkan_memory_model = false;
            let mut v12_shader_float16 = false;
            let mut shader_int8 = false;
            let mut storage_buffer8_bit_access = false;
            let mut next = features.p_next.cast::<vk::BaseOutStructure>();
            while !next.is_null() {
                if (*next).s_type
                    == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
                {
                    let v12_ptr = next.cast::<vk::PhysicalDeviceVulkan12Features>();
                    v12_vulkan_memory_model =
                        (*v12_ptr).vulkan_memory_model == vk::TRUE;
                    v12_shader_float16 = (*v12_ptr).shader_float16 == vk::TRUE;
                    shader_int8 = (*v12_ptr).shader_int8 == vk::TRUE;
                    storage_buffer8_bit_access =
                        (*v12_ptr).storage_buffer8_bit_access == vk::TRUE;
                    (*v12_ptr).buffer_device_address_capture_replay = vk::FALSE;
                    (*v12_ptr).buffer_device_address_multi_device = vk::FALSE;
                    found = true;
                }
                next = (*next).p_next;
            }
            ensure!(
                found,
                "the Vulkan 1.2 features are not in the device feature chain"
            );
            let prioritize = can_prioritize
                && priority.memory_priority == vk::TRUE
                && pageable.pageable_device_local_memory == vk::TRUE;
            let coop_ok = query_cmat && cooperative.cooperative_matrix == vk::TRUE;
            let bf16_ok = query_bf16
                && bfloat.shader_bfloat16_type == vk::TRUE
                && bfloat.shader_bfloat16_cooperative_matrix == vk::TRUE;
            let matrix_units =
                want_matrix_units && coop_ok && bf16_ok && v12_vulkan_memory_model;
            let matrix16_int8_features =
                want_matrix16_int8 && matrix_units && shader_int8 && storage_buffer8_bit_access;
            let matrix8_bf16 =
                want_matrix8_bf16 && coop_ok && bf16_ok && v12_vulkan_memory_model;
            let matrix8_f16 = want_matrix8_f16
                && coop_ok
                && v12_shader_float16
                && v12_vulkan_memory_model;
            let enable_cmat = matrix_units || matrix8_bf16 || matrix8_f16;
            let enable_bf16 = matrix_units || matrix8_bf16;
            let enable_cooperative2 = matrix_units
                && has_cooperative2
                && [
                    cooperative2.workgroup_scope,
                    cooperative2.flexible_dimensions,
                    cooperative2.reductions,
                    cooperative2.conversions,
                    cooperative2.per_element_operations,
                    cooperative2.tensor_addressing,
                    cooperative2.block_loads,
                ]
                .contains(&vk::TRUE);
            let mut unlink_stype = |target: vk::StructureType| {
                let mut cur = (&raw mut features).cast::<vk::BaseOutStructure>();
                while !cur.is_null() {
                    let after = (*cur).p_next;
                    if !after.is_null() && (*after).s_type == target {
                        (*cur).p_next = (*after).p_next;
                    } else {
                        cur = after;
                    }
                }
            };
            if query_cmat && !enable_cmat {
                unlink_stype(
                    vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
                );
            }
            if query_bf16 && !enable_bf16 {
                unlink_stype(BFLOAT16_FEATURES);
            }
            if has_cooperative2 && !enable_cooperative2 {
                unlink_stype(COOPERATIVE_MATRIX2_FEATURES);
            }
            if can_prioritize && !prioritize {
                unlink_stype(
                    vk::StructureType::PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
                );
                unlink_stype(
                    vk::StructureType::PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT,
                );
            }
            let cooperative_matrix_register_ops = enable_cooperative2
                && cooperative2.conversions == vk::TRUE
                && cooperative2.reductions == vk::TRUE
                && cooperative2.per_element_operations == vk::TRUE;
            let import = has(ash::ext::external_memory_host::NAME);
            let memory_budget = has(ash::ext::memory_budget::NAME);
            let pageable_memory = has(ash::ext::pageable_device_local_memory::NAME);
            let has_dma_buf = has(ash::khr::external_memory_fd::NAME)
                && has(ash::ext::external_memory_dma_buf::NAME);
            let queue_family_foreign = has(ash::ext::queue_family_foreign::NAME);
            let has_ext_sem_fd = has(ash::khr::external_semaphore_fd::NAME);

            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&[1.0])];
            let mut names = Vec::new();
            if enable_cmat {
                names.push(COOPERATIVE_MATRIX_EXTENSION.as_ptr());
            }
            if enable_bf16 {
                names.push(BFLOAT16_EXTENSION.as_ptr());
            }
            if prioritize {
                names.push(ash::ext::memory_priority::NAME.as_ptr());
                names.push(ash::ext::pageable_device_local_memory::NAME.as_ptr());
            }
            if import {
                names.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            if memory_budget {
                names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if has_dma_buf {
                names.push(ash::khr::external_memory_fd::NAME.as_ptr());
                names.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
            }
            if queue_family_foreign {
                names.push(ash::ext::queue_family_foreign::NAME.as_ptr());
            }
            if has_ext_sem_fd {
                names.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
            }
            if enable_cooperative2 {
                names.push(COOPERATIVE_MATRIX2_EXTENSION.as_ptr());
            }
            let calibrate = trace::on() && has(ash::khr::calibrated_timestamps::NAME);
            if calibrate {
                names.push(ash::khr::calibrated_timestamps::NAME.as_ptr());
            }
            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&names);
            info.p_next = (&raw const features).cast();
            let device = instance
                .create_device(physical, &info, None)
                .context("creating the Vulkan device")?;
            let queue = device.get_device_queue(queue_family, 0);

            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(PUSH_BYTES)];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )?;
            let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let completed = device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                None,
            )?;

            let mut budget_props =
                vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let has_memory_budget = has(ash::ext::memory_budget::NAME);
            let memory = if has_memory_budget {
                let mut mem2 = vk::PhysicalDeviceMemoryProperties2::default()
                    .push_next(&mut budget_props);
                instance.get_physical_device_memory_properties2(physical, &mut mem2);
                mem2.memory_properties
            } else {
                instance.get_physical_device_memory_properties(physical)
            };
            let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let memory_type = (0..memory.memory_type_count)
                .find(|&i| {
                    memory.memory_types[i as usize].property_flags.contains(wanted)
                })
                .ok_or_else(|| anyhow!("no host-visible device memory type"))?;
            let heap = memory.memory_types[memory_type as usize].heap_index;
            let heap_bytes = memory.memory_heaps[heap as usize].size;
            let vram_budget_bytes = if has_memory_budget {
                let b = budget_props.heap_budget[heap as usize];
                if b > 0 { b.min(heap_bytes) } else { heap_bytes }
            } else {
                heap_bytes
            };
            // On discrete GPUs, also locate a host-visible system RAM memory
            // type on a separate (non-DEVICE_LOCAL) heap so cold weights can
            // spill into system RAM while staying directly GPU-addressable over
            // PCIe. Prefer HOST_CACHED for fast CPU loading and coherent PCIe
            // reads unless `LILY_VK_HOST_UNCACHED=1` requests write-combined.
            let prefer_uncached =
                std::env::var_os("LILY_VK_HOST_UNCACHED").is_some_and(|v| v == "1");
            let host_wanted_cached = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            let host_wanted_plain = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let find_host_mt = |required: vk::MemoryPropertyFlags| {
                (0..memory.memory_type_count).find(|&i| {
                    let mt = memory.memory_types[i as usize];
                    mt.heap_index != heap
                        && !mt
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                        && mt.property_flags.contains(required)
                })
            };
            let host_memory_type = if prefer_uncached {
                find_host_mt(host_wanted_plain)
            } else {
                find_host_mt(host_wanted_cached)
                    .or_else(|| find_host_mt(host_wanted_plain))
            };
            let host_heap_bytes = match host_memory_type {
                Some(hmt) => {
                    let h_idx = memory.memory_types[hmt as usize].heap_index as usize;
                    let size = memory.memory_heaps[h_idx].size;
                    if has_memory_budget {
                        let b = budget_props.heap_budget[h_idx];
                        if b > 0 { b.min(size) } else { size }
                    } else {
                        size
                    }
                }
                None => 0,
            };

            let host_import = if import {
                let mut host =
                    vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut properties =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut host);
                instance.get_physical_device_properties2(physical, &mut properties);
                Some(HostImport {
                    fns: ash::ext::external_memory_host::Device::new(
                        &instance, &device,
                    ),
                    alignment: usize::try_from(
                        host.min_imported_host_pointer_alignment,
                    )?
                    .max(1),
                })
            } else {
                None
            };
            let dma_buf = has_dma_buf.then(|| {
                let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
                let info = vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(usage)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
                let mut props = vk::ExternalBufferProperties::default();
                instance.get_physical_device_external_buffer_properties(
                    physical, &info, &mut props,
                );
                let feats = props.external_memory_properties.external_memory_features;
                DmaBufExt {
                    fns: ash::khr::external_memory_fd::Device::new(&instance, &device),
                    importable: feats
                        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
                    exportable: feats
                        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE),
                    dedicated_only: feats
                        .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY),
                }
            });
            let ext_sem_fd = has_ext_sem_fd.then(|| {
                let query = |handle_type: vk::ExternalSemaphoreHandleTypeFlags| {
                    let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                        .handle_type(handle_type);
                    let mut props = vk::ExternalSemaphoreProperties::default();
                    instance.get_physical_device_external_semaphore_properties(
                        physical, &info, &mut props,
                    );
                    (
                        props
                            .external_semaphore_features
                            .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE),
                        props
                            .external_semaphore_features
                            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE),
                    )
                };
                let (sync_file_import, sync_file_export) =
                    query(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                let (opaque_fd_import, opaque_fd_export) =
                    query(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
                ExtSemaphoreFd {
                    fns: ash::khr::external_semaphore_fd::Device::new(
                        &instance, &device,
                    ),
                    sync_file_import,
                    sync_file_export,
                    opaque_fd_import,
                    opaque_fd_export,
                }
            });
            let priority = prioritize.then(|| {
                ash::ext::pageable_device_local_memory::Device::new(&instance, &device)
            });
            let dev_props = instance.get_physical_device_properties(physical);
            let dev_name_bytes =
                dev_props.device_name_as_c_str().map(|n| n.to_bytes()).unwrap_or(&[]);
            let g16 = dev_name_bytes
                .windows(4)
                .any(|w| matches!(w, b"(G13" | b"(G14" | b"(G15" | b"(G16"))
                && std::env::var_os("LILY_G16_KERNELS").is_none_or(|v| v != "0");
            let prefer_small_m8 = dev_name_bytes.windows(4).any(|w| w == b"(G13");
            let calibrated = calibrate.then(|| {
                ash::khr::calibrated_timestamps::Device::new(&instance, &device)
            });
            // The kernels index subgroups as 32 lanes. Where the default
            // width differs, 32 is requested per pipeline (the feature is
            // enabled with the rest of the queried Vulkan 1.3 features);
            // without the feature or the width, the device is refused:
            // other widths read out of bounds (GPU page faults on RADV).
            let mut v11_props = vk::PhysicalDeviceVulkan11Properties::default();
            let mut v13_props = vk::PhysicalDeviceVulkan13Properties::default();
            let mut props = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut v11_props)
                .push_next(&mut v13_props);
            instance.get_physical_device_properties2(physical, &mut props);
            let max_workgroup_invocations = props
                .properties
                .limits
                .max_compute_work_group_invocations
                .min(props.properties.limits.max_compute_work_group_size[0])
                as usize;
            let max_workgroup_shared_memory =
                props.properties.limits.max_compute_shared_memory_size as usize;
            let default_width = v11_props.subgroup_size;
            // SPIR-V 1.6 allows a Vulkan 1.3 driver to choose a varying
            // subgroup size whenever min != max unless required_subgroup_size
            // is requested explicitly on the pipeline stage. On Apple GPUs
            // (min == max == 32), subgroup32 stays false.
            let varying_width = v13.subgroup_size_control == vk::TRUE
                && (v13_props.min_subgroup_size != 32
                    || v13_props.max_subgroup_size != 32);
            let subgroup32 = default_width != 32 || varying_width;
            ensure!(
                !subgroup32
                    || (v13.subgroup_size_control == vk::TRUE
                        && v13_props
                            .required_subgroup_size_stages
                            .contains(vk::ShaderStageFlags::COMPUTE)
                        && (v13_props.min_subgroup_size..=v13_props.max_subgroup_size)
                            .contains(&32)),
                "the Vulkan device runs {default_width}-lane subgroups and cannot be asked \
                 for the 32 lily's kernels are written for"
            );
            // With required_subgroup_size(32), Vulkan also caps the workgroup
            // size at 32 * maxComputeWorkgroupSubgroups.
            let max_workgroup_invocations =
                if subgroup32 {
                    max_workgroup_invocations.min(32usize.saturating_mul(
                        v13_props.max_compute_workgroup_subgroups as usize,
                    ))
                } else {
                    max_workgroup_invocations
                };

            let subgroup_arithmetic_vote = v11_props
                .subgroup_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                && v11_props.subgroup_supported_operations.contains(
                    vk::SubgroupFeatureFlags::ARITHMETIC
                        | vk::SubgroupFeatureFlags::VOTE,
                );
            let matrix16_int8_hw = matrix16_int8_features
                && subgroup_arithmetic_vote
                && v11_props
                    .subgroup_supported_operations
                    .contains(vk::SubgroupFeatureFlags::SHUFFLE);

            let iq_luts = match IqLuts::new(&device, memory_type) {
                Ok(luts) => luts,
                Err(e) => {
                    device.destroy_semaphore(completed, None);
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                    return Err(e);
                }
            };

            Ok(Arc::new(Self {
                _entry: entry,
                instance,
                physical,
                device,
                queue,
                queue_family,
                layout,
                completed,
                memory_type,
                host_memory_type,
                is_discrete,
                heap_index: heap,
                heap_bytes,
                memory_budget,
                vram_budget_bytes,
                host_heap_bytes,
                modules: Mutex::new(HashMap::new()),
                pipelines: Mutex::new(HashMap::new()),
                allocated: AtomicUsize::new(0),
                vram_allocated: AtomicUsize::new(0),
                host_allocated: AtomicUsize::new(0),
                allocations: AtomicUsize::new(0),
                imported: AtomicUsize::new(0),
                import_limit: aurora_import_limit(),
                host_import,
                dma_buf,
                queue_family_foreign,
                ext_sem_fd,
                ext_wait_in_flight: AtomicUsize::new(0),
                queue_unconfirmed: AtomicBool::new(false),
                priority,
                pageable_memory,
                matrix_units,
                matrix16_int8_hw,
                matrix16_int8: AtomicBool::new(false),
                matrix8_bf16,
                matrix8_f16,
                shader_int8,
                cooperative_matrix_register_ops,
                g16,
                prefer_small_m8,
                subgroup32,
                calibrated,
                max_workgroup_invocations,
                max_workgroup_shared_memory,
                subgroup_arithmetic_vote,
                iq_luts,
            }))
        }
    }

    /// The shader module of kernel `name`: its embedded SPIR-V, or
    /// `$LILY_VK_SHADER_DIR/<name>.spv` when that file exists (a shader under
    /// work, without a rebuild).
    fn module(&self, name: &'static str) -> Result<vk::ShaderModule> {
        let mut modules =
            self.modules.lock().map_err(|e| anyhow!("module cache poisoned: {e}"))?;
        if let Some(&module) = modules.get(name) {
            return Ok(module);
        }
        let external = std::env::var_os("LILY_VK_SHADER_DIR")
            .map(|dir| std::path::PathBuf::from(dir).join(format!("{name}.spv")))
            .filter(|path| path.is_file());
        let bytes = match &external {
            Some(path) => std::fs::read(path)
                .with_context(|| format!("reading {}", path.display()))?,
            None => KERNELS
                .iter()
                .find(|(kernel, _)| *kernel == name)
                .map(|(_, bytes)| bytes.to_vec())
                .ok_or_else(|| {
                    anyhow!("kernel '{name}' has no Vulkan shader (src/kernels/vulkan)")
                })?,
        };
        let words = ash::util::read_spv(&mut std::io::Cursor::new(&bytes))
            .with_context(|| format!("SPIR-V of {name}"))?;
        // Without matrix units the context enables neither bfloat nor the
        // cooperative matrices: a module declaring them is invalid there,
        // and Mesa's compiler fails on it or crashes the process.
        if !self.matrix_units
            && !self.matrix8_bf16
            && let Some(cap) =
                spirv_capabilities(&words).find(|c| NEEDS_BFLOAT16.contains(c))
        {
            bail!(
                "kernel '{name}' needs bfloat16 (SPIR-V capability {cap}), which this GPU lacks"
            );
        }
        if !self.matrix_units
            && !self.matrix8_bf16
            && !self.matrix8_f16
            && spirv_capabilities(&words).any(|c| c == CAP_COOPERATIVE_MATRIX)
        {
            bail!(
                "kernel '{name}' needs cooperative matrices (SPIR-V capability {CAP_COOPERATIVE_MATRIX}), which this GPU lacks"
            );
        }
        if !self.matrix_units
            && (self.matrix8_bf16 || self.matrix8_f16)
            && spirv_needs_matrix16(&words)
        {
            bail!("kernel '{name}' needs 16x16 matrix units, which this GPU lacks");
        }
        if !self.matrix16_int8_hw && spirv_needs_matrix16_int8(&words) {
            bail!("kernel '{name}' needs 16x16 INT8 matrix units, which this GPU lacks");
        }
        // SAFETY: `words` is a SPIR-V module.
        let module = unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&words),
                None,
            )
        }
        .with_context(|| format!("creating the shader module of {name}"))?;
        modules.insert(name, module);
        Ok(module)
    }

    /// The pipeline of kernel `name` at threadgroup size `local`, plus the
    /// compilation duration in nanoseconds when newly compiled on this call.
    fn pipeline_cached(
        &self,
        name: &'static str,
        local: [u32; 3],
    ) -> Result<(vk::Pipeline, Option<u64>)> {
        {
            let pipelines = self
                .pipelines
                .lock()
                .map_err(|e| anyhow!("pipeline cache poisoned: {e}"))?;
            if let Some(&pipeline) = pipelines.get(&(name, local)) {
                return Ok((pipeline, None));
            }
        }
        let started = Instant::now();
        let module = self.module(name)?;
        let entries = [0u32, 1, 2, 3, 4].map(|i| {
            vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4)
        });
        let spec = [
            local[0],
            local[1],
            local[2],
            self.iq_luts.address as u32,
            (self.iq_luts.address >> 32) as u32,
        ];
        let data: Vec<u8> = spec.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let specialization =
            vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let local_invocations = (local[0] as usize)
            .saturating_mul(local[1] as usize)
            .saturating_mul(local[2] as usize);
        ensure!(
            local_invocations <= self.max_workgroup_invocations,
            "pipeline {name} workgroup {local:?} ({local_invocations} invocations) exceeds \
             device limit {}",
            self.max_workgroup_invocations
        );
        let mut width =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&specialization);
        if self.subgroup32 {
            stage = stage.push_next(&mut width);
        }
        let info =
            [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
        // SAFETY: valid module and layout.
        let pipeline = unsafe {
            self.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None)
        }
        .map_err(|(_, e)| {
            anyhow!("creating the pipeline of {name} at {local:?}: {e}")
        })?[0];
        let elapsed_ns = started.elapsed().as_nanos() as u64;
        self.pipelines
            .lock()
            .map_err(|e| anyhow!("pipeline cache poisoned: {e}"))?
            .insert((name, local), pipeline);
        Ok((pipeline, Some(elapsed_ns)))
    }

    fn new_buffer(self: &Arc<Self>, len: usize, zero: bool) -> Result<Buffer> {
        self.new_buffer_in(len, zero, false)
    }

    fn new_buffer_in(
        self: &Arc<Self>,
        len: usize,
        zero: bool,
        host_spill: bool,
    ) -> Result<Buffer> {
        let (memory_type, in_vram) = if host_spill {
            match self.host_memory_type {
                Some(hmt) => (hmt, false),
                None => (self.memory_type, true),
            }
        } else {
            (self.memory_type, true)
        };
        let size = len.max(1).next_multiple_of(16) as u64;
        // SAFETY: plain Vulkan calls; every failure path frees what it made.
        unsafe {
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::INDIRECT_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type)
                    .push_next(&mut flags),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                        && in_vram
                        && let Some(hint) = aurora_mem_limit_hint(
                            self.allocated.load(Ordering::Relaxed),
                            len,
                            self.pageable_memory,
                        )
                    {
                        bail!("failed to allocate {len}-byte buffer: {e} ({hint})");
                    }
                    let tier = if in_vram { "VRAM" } else { "host-visible system RAM" };
                    bail!("failed to allocate {len}-byte buffer in {tier}: {e}");
                }
            };
            let mapped =
                self.device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                    self.device.map_memory(
                        memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    )
                });
            let ptr = match mapped {
                Ok(ptr) => NonNull::new(ptr).expect("mapped memory is not null"),
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    bail!("failed to map {len}-byte buffer: {e}");
                }
            };
            if zero {
                // The driver recycles freed memory without clearing it.
                core::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, len);
            }
            let address = self.device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer),
            );
            let reserved = requirements.size as usize;
            self.allocated.fetch_add(reserved, Ordering::Relaxed);
            if in_vram {
                self.vram_allocated.fetch_add(reserved, Ordering::Relaxed);
            } else {
                self.host_allocated.fetch_add(reserved, Ordering::Relaxed);
            }
            self.allocations.fetch_add(1, Ordering::Relaxed);
            Ok(Rc::new(GpuBuffer {
                dev: self.clone(),
                buffer,
                memory,
                ptr: Some(ptr),
                len,
                reserved,
                in_vram,
                address,
                file: None,
                dmabuf_id: None,
                kept: Arc::new(AtomicBool::new(false)),
                imported: 0,
            }))
        }
    }

    /// A buffer over the `len` bytes of host memory at `ptr`, which the GPU
    /// then reads and writes in place (VK_EXT_external_memory_host). `ptr`
    /// must be aligned to the import alignment; the buffer covers whole
    /// alignment units, so the memory up to the next one must be the
    /// caller's too. `file`, a mapping of a file, is unmapped when the buffer
    /// is dropped.
    ///
    /// # Safety
    ///
    /// The memory stays allocated and mapped while the buffer lives.
    unsafe fn import_host(
        self: &Arc<Self>,
        ptr: NonNull<c_void>,
        len: usize,
        file: Option<FileMapping>,
    ) -> Result<Buffer> {
        let host = self
            .host_import
            .as_ref()
            .ok_or_else(|| anyhow!("the Vulkan device cannot import host memory"))?;
        ensure!(len > 0, "a buffer over zero bytes of host memory");
        ensure!(
            ptr.as_ptr() as usize % host.alignment == 0,
            "host memory at {:p} is not aligned to {} bytes",
            ptr.as_ptr(),
            host.alignment
        );
        let size = len.next_multiple_of(host.alignment) as u64;
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: plain Vulkan calls; every failure path frees what it made.
        unsafe {
            let mut pointer = vk::MemoryHostPointerPropertiesEXT::default();
            (host.fns.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                handle,
                ptr.as_ptr(),
                &mut pointer,
            )
            .result()
            .context("querying the memory types of host memory")?;
            let mut external =
                vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::INDIRECT_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut external),
                None,
            )?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let types = pointer.memory_type_bits & requirements.memory_type_bits;
            if types == 0 || requirements.size > size {
                self.device.destroy_buffer(buffer, None);
                bail!(
                    "no memory type for a {size}-byte buffer over host memory \
                     (host types {:#x}, buffer types {:#x}, {} bytes needed)",
                    pointer.memory_type_bits,
                    requirements.memory_type_bits,
                    requirements.size
                );
            }
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(handle)
                .host_pointer(ptr.as_ptr());
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size)
                    .memory_type_index(types.trailing_zeros())
                    .push_next(&mut flags)
                    .push_next(&mut import),
                None,
            ) {
                Ok(memory) => memory,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    bail!(
                        "failed to import {size} bytes of host memory at {:p}: {e}",
                        ptr.as_ptr()
                    );
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
                bail!("failed to bind a buffer over host memory: {e}");
            }
            let address = self.device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer),
            );
            let in_vram = !self.is_discrete;
            self.allocated.fetch_add(size as usize, Ordering::Relaxed);
            if in_vram {
                self.vram_allocated.fetch_add(size as usize, Ordering::Relaxed);
            } else {
                self.host_allocated.fetch_add(size as usize, Ordering::Relaxed);
            }
            self.allocations.fetch_add(1, Ordering::Relaxed);
            self.imported.fetch_add(size as usize, Ordering::Relaxed);
            Ok(Rc::new(GpuBuffer {
                dev: self.clone(),
                buffer,
                memory,
                ptr: Some(ptr),
                len,
                reserved: size as usize,
                in_vram,
                address,
                file,
                dmabuf_id: None,
                kept: Arc::new(AtomicBool::new(false)),
                imported: size as usize,
            }))
        }
    }

    /// Allocates a host-visible buffer whose backing pages can be exported as a
    /// Linux `dma-buf` file descriptor (`VK_KHR_external_memory_fd` +
    /// `VK_EXT_external_memory_dma_buf`) for zero-copy sharing with another
    /// device such as `accel/ane`.
    fn new_buffer_exportable_dma_buf(
        self: &Arc<Self>,
        len: usize,
        zero: bool,
    ) -> Result<(Buffer, OwnedFd)> {
        let ext = self.dma_buf.as_ref().ok_or_else(|| {
            anyhow!(
                "the Vulkan device lacks VK_KHR_external_memory_fd / \
                 VK_EXT_external_memory_dma_buf"
            )
        })?;
        ensure!(
            ext.exportable,
            "the Vulkan device does not support exporting DMA-BUF storage buffers"
        );
        let fns = &ext.fns;
        ensure!(len > 0, "exportable dma-buf buffer of zero bytes");
        // SAFETY: sysconf has no preconditions.
        let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as usize;
        let size = len.next_multiple_of(page) as u64;
        let handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        // SAFETY: plain Vulkan calls; every error path cleans up its handles.
        unsafe {
            let mut ext_buf =
                vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::INDIRECT_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut ext_buf),
                None,
            )?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut export =
                vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
            let mut dedicated =
                vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(self.memory_type)
                .push_next(&mut flags)
                .push_next(&mut export);
            if ext.dedicated_only {
                alloc = alloc.push_next(&mut dedicated);
            }
            let memory = match self.device.allocate_memory(&alloc, None) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    bail!(
                        "failed to allocate {size}-byte exportable dma-buf buffer: {e}"
                    );
                }
            };
            let mapped =
                self.device.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                    self.device.map_memory(
                        memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    )
                });
            let ptr = match mapped {
                Ok(ptr) => NonNull::new(ptr).ok_or_else(|| {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    anyhow!("mapped exportable dma-buf memory is null")
                })?,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    bail!("failed to map {size}-byte exportable dma-buf buffer: {e}");
                }
            };
            let fd_raw = match fns.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(handle_type),
            ) {
                Ok(fd) => fd,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    bail!("vkGetMemoryFdKHR (dma-buf) failed: {e}");
                }
            };
            let fd = OwnedFd::from_raw_fd(fd_raw);
            let dmabuf_id = match fd_identity(fd.as_raw_fd()) {
                Ok(id) => id,
                Err(e) => {
                    self.device.unmap_memory(memory);
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    return Err(e);
                }
            };
            if zero {
                core::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, len);
            }
            let address = self.device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer),
            );
            self.allocated.fetch_add(requirements.size as usize, Ordering::Relaxed);
            self.vram_allocated
                .fetch_add(requirements.size as usize, Ordering::Relaxed);
            self.allocations.fetch_add(1, Ordering::Relaxed);
            let buf = Rc::new(GpuBuffer {
                dev: self.clone(),
                buffer,
                memory,
                ptr: Some(ptr),
                len,
                reserved: requirements.size as usize,
                in_vram: true,
                address,
                file: None,
                dmabuf_id: Some(dmabuf_id),
                kept: Arc::new(AtomicBool::new(false)),
                imported: 0,
            });
            Ok((buf, fd))
        }
    }

    /// Imports an existing Linux `dma-buf` file descriptor into Vulkan as a
    /// zero-copy GPU buffer (`VK_KHR_external_memory_fd` +
    /// `VK_EXT_external_memory_dma_buf`). When `map_cpu` is false, skips
    /// `vkMapMemory` (required for read-only exported dma-bufs such as ANE
    /// output surfaces and avoids unused CPU VMAs).
    fn import_dma_buf(
        self: &Arc<Self>,
        fd: OwnedFd,
        len: usize,
        map_cpu: bool,
    ) -> Result<Buffer> {
        let ext = self.dma_buf.as_ref().ok_or_else(|| {
            anyhow!(
                "the Vulkan device lacks VK_KHR_external_memory_fd / \
                 VK_EXT_external_memory_dma_buf"
            )
        })?;
        ensure!(
            ext.importable,
            "the Vulkan device does not support importing DMA-BUF storage buffers"
        );
        let fns = &ext.fns;
        ensure!(len > 0, "importing a zero-byte dma-buf");
        let dmabuf_id = fd_identity(fd.as_raw_fd())?;
        // SAFETY: `lseek(..., 0, SEEK_END)` on a Linux dma-buf returns its exact byte size.
        let dmabuf_size = unsafe { libc::lseek(fd.as_raw_fd(), 0, libc::SEEK_END) };
        let alloc_size = if dmabuf_size > 0 {
            let s = u64::try_from(dmabuf_size)?;
            ensure!(
                s >= len as u64,
                "dma-buf size {s} is smaller than requested {len} bytes"
            );
            s
        } else {
            // SAFETY: sysconf has no preconditions.
            let page =
                (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as usize;
            len.next_multiple_of(page) as u64
        };
        let handle_type = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        // SAFETY: plain Vulkan calls; `fd` ownership transfers to Vulkan only if
        // `allocate_memory` succeeds (`std::mem::forget(fd)`), otherwise `fd` drops cleanly.
        unsafe {
            let mut fd_props = vk::MemoryFdPropertiesKHR::default();
            (fns.fp().get_memory_fd_properties_khr)(
                self.device.handle(),
                handle_type,
                fd.as_raw_fd(),
                &mut fd_props,
            )
            .result()
            .context("vkGetMemoryFdPropertiesKHR (dma-buf)")?;
            let mut ext_buf =
                vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(alloc_size)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::INDIRECT_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut ext_buf),
                None,
            )?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let types = fd_props.memory_type_bits & requirements.memory_type_bits;
            if types == 0 || requirements.size > alloc_size {
                self.device.destroy_buffer(buffer, None);
                bail!(
                    "no memory type for {alloc_size}-byte dma-buf \
                     (fd types {:#x}, buffer types {:#x}, {} bytes needed)",
                    fd_props.memory_type_bits,
                    requirements.memory_type_bits,
                    requirements.size
                );
            }
            let memory_type_index = if (types & (1u32 << self.memory_type)) != 0 {
                self.memory_type
            } else {
                types.trailing_zeros()
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(handle_type)
                .fd(fd.as_raw_fd());
            let mut dedicated =
                vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(memory_type_index)
                .push_next(&mut flags)
                .push_next(&mut import);
            if ext.dedicated_only {
                alloc = alloc.push_next(&mut dedicated);
            }
            let memory = match self.device.allocate_memory(&alloc, None) {
                Ok(m) => {
                    // Per VK_KHR_external_memory_fd, a successful import takes ownership of `fd`.
                    std::mem::forget(fd);
                    m
                }
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    bail!("failed to import {alloc_size}-byte dma-buf: {e}");
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
                bail!("failed to bind imported {alloc_size}-byte dma-buf: {e}");
            }
            // Read-only dma-bufs (such as ANE output surfaces exported with O_RDONLY)
            // cannot be CPU-mapped read-write via `vkMapMemory`, and GPU-only paths
            // only need their device address / buffer handle.
            let ptr = if map_cpu {
                self.device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .ok()
                    .and_then(NonNull::new)
            } else {
                None
            };
            let address = self.device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(buffer),
            );
            self.allocated.fetch_add(alloc_size as usize, Ordering::Relaxed);
            self.vram_allocated.fetch_add(alloc_size as usize, Ordering::Relaxed);
            self.allocations.fetch_add(1, Ordering::Relaxed);
            Ok(Rc::new(GpuBuffer {
                dev: self.clone(),
                buffer,
                memory,
                ptr,
                len,
                reserved: alloc_size as usize,
                in_vram: true,
                address,
                file: None,
                dmabuf_id: Some(dmabuf_id),
                kept: Arc::new(AtomicBool::new(false)),
                imported: 0,
            }))
        }
    }
}

/// Returns the kernel `(st_dev, st_ino)` identity of a Linux `dma-buf` fd so
/// distinct `GpuBuffer` handles imported from the same underlying `dma-buf`
/// can still be recognized as sharing backing storage.
fn fd_identity(fd: std::os::fd::RawFd) -> Result<(u64, u64)> {
    let mut st = core::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `st` is valid for writes and `fd` is an open file descriptor.
    let rc = unsafe { libc::fstat(fd, st.as_mut_ptr()) };
    ensure!(
        rc == 0,
        "fstat(dma-buf fd {fd}) failed: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: `fstat` succeeded and initialized `st`.
    let st = unsafe { st.assume_init() };
    Ok((st.st_dev, st.st_ino))
}

/// A read-only shared mapping of part of a file, which a buffer over it
/// unmaps when it is dropped.
struct FileMapping {
    ptr: NonNull<c_void>,
    len: usize,
}

impl FileMapping {
    /// Maps `len` bytes of `file` at `offset`, both multiples of the page
    /// size, covering only pages backed by the file (including a partial
    /// final OS page at EOF, which the kernel zero-pads).
    fn new(file: &std::fs::File, offset: u64, len: usize) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let file_len = file.metadata()?.len();
        // SAFETY: sysconf has no preconditions.
        let sys_page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as u64;
        let mapped_limit = file_len
            .checked_add(sys_page - 1)
            .map(|v| v & !(sys_page - 1))
            .ok_or_else(|| anyhow!("file length past 2^64"))?;
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| anyhow!("mapping past 2^64"))?;
        ensure!(end <= mapped_limit, "mapping past the end of the file");
        // SAFETY: a new mapping the kernel places; checked below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                libc::off_t::try_from(offset)?,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!("mmap of {len} bytes: {}", std::io::Error::last_os_error());
        }
        Ok(Self { ptr: NonNull::new(ptr).ok_or_else(|| anyhow!("mmap at 0"))?, len })
    }
}

impl Drop for FileMapping {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`, which nothing uses any more.
        unsafe { libc::munmap(self.ptr.as_ptr(), self.len) };
    }
}

/// Keeps a buffer's memory resident or lets the driver reclaim it again
/// (memory priority 1.0 or the default 0.5), from any thread: the pin's
/// monitor thread releases through it. The buffer it was taken from must
/// outlive it.
pub struct Residency {
    dev: Arc<Dev>,
    memory: vk::DeviceMemory,
    kept: Arc<AtomicBool>,
}

impl Residency {
    pub fn keep(&self, keep: bool) {
        if let Some(priority) = &self.dev.priority {
            // SAFETY: memory of the live buffer this was taken from.
            unsafe {
                (priority.fp().set_device_memory_priority_ext)(
                    self.dev.device.handle(),
                    self.memory,
                    if keep { 1.0 } else { 0.5 },
                )
            };
            self.kept.store(keep, Ordering::Release);
        }
    }
}

pub struct GpuBuffer {
    dev: Arc<Dev>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: Option<NonNull<c_void>>,
    len: usize,
    reserved: usize,
    in_vram: bool,
    address: u64,
    /// The file mapping the buffer is made over, unmapped after it.
    file: Option<FileMapping>,
    /// Kernel `(st_dev, st_ino)` of an exported or imported `dma-buf` backing.
    dmabuf_id: Option<(u64, u64)>,
    /// Whether [`Residency::keep`] last kept the memory resident.
    kept: Arc<AtomicBool>,
    /// Bytes of host memory the buffer imports, counted in `Dev::imported`
    /// while it lives; 0 for device memory.
    imported: usize,
}

impl GpuBuffer {
    /// Returns whether two byte ranges `[ao, ao + a_len)` in `self` and
    /// `[bo, bo + b_len)` in `other` can alias the same underlying memory,
    /// including distinct `GpuBuffer` handles backed by the same `dma-buf`
    /// or overlapping host mappings. Empty ranges never overlap.
    pub(crate) fn ranges_may_overlap(
        &self,
        ao: usize,
        a_len: usize,
        other: &Self,
        bo: usize,
        b_len: usize,
    ) -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let same_backing = std::ptr::eq(self, other)
            || (self.dmabuf_id.is_some() && self.dmabuf_id == other.dmabuf_id);
        if same_backing
            && ao < bo.saturating_add(b_len)
            && bo < ao.saturating_add(a_len)
        {
            return true;
        }
        if let (Some(ap), Some(bp)) = (self.ptr, other.ptr) {
            let a0 = (ap.as_ptr() as usize).saturating_add(ao);
            let b0 = (bp.as_ptr() as usize).saturating_add(bo);
            if a0 < b0.saturating_add(b_len) && b0 < a0.saturating_add(a_len) {
                return true;
            }
        }
        false
    }
    /// The buffer's address on the GPU.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The buffer's memory, mapped for as long as it lives.
    pub fn contents(&self) -> NonNull<c_void> {
        self.ptr.expect(
            "GpuBuffer has no CPU mapping (device-only or read-only imported dma-buf)",
        )
    }

    /// Whether the buffer has a live CPU mapping.
    pub fn is_mapped(&self) -> bool {
        self.ptr.is_some()
    }

    /// Whether the buffer lives in `DEVICE_LOCAL` VRAM (always true on
    /// unified-memory GPUs; false for host-visible system RAM spill buffers).
    pub fn is_in_vram(&self) -> bool {
        self.in_vram
    }

    /// The buffer's size in bytes, as requested.
    pub fn length(&self) -> usize {
        self.len
    }

    /// Backing bytes accounted against [`Device::current_allocated`].
    pub fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    /// The handle that keeps this buffer's memory resident, when the device
    /// can (VK_EXT_pageable_device_local_memory). Only `DEVICE_LOCAL` VRAM
    /// allocations support device-local memory priority.
    pub fn residency(&self) -> Option<Residency> {
        if !self.in_vram {
            return None;
        }
        self.dev.priority.as_ref()?;
        Some(Residency {
            dev: self.dev.clone(),
            memory: self.memory,
            kept: self.kept.clone(),
        })
    }

    /// Whether the memory is kept resident ([`Residency::keep`]).
    pub fn kept_resident(&self) -> bool {
        self.kept.load(Ordering::Acquire)
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if self.dev.queue_unconfirmed.load(Ordering::Acquire) {
            // Queue completion was not confirmed: retain the Vulkan buffer,
            // device memory, and any host/file mapping backing it so in-flight
            // GPU work cannot reference destroyed handles.
            std::mem::forget(self.file.take());
            return;
        }
        // SAFETY: the owner dropped the last handle after every pass that
        // used the buffer completed.
        unsafe {
            self.dev.device.destroy_buffer(self.buffer, None);
            self.dev.device.free_memory(self.memory, None);
        }
        // A file mapping goes after the memory made over it.
        self.file = None;
        self.dev.allocated.fetch_sub(self.reserved, Ordering::Relaxed);
        if self.in_vram {
            self.dev.vram_allocated.fetch_sub(self.reserved, Ordering::Relaxed);
        } else {
            self.dev.host_allocated.fetch_sub(self.reserved, Ordering::Relaxed);
        }
        self.dev.allocations.fetch_sub(1, Ordering::Relaxed);
        self.dev.imported.fetch_sub(self.imported, Ordering::Relaxed);
    }
}

/// A host/GPU synchronization counter, as `MTLSharedEvent` is on Metal: the
/// host raises it ([`Self::signal`]) and so does a pass at a point of its
/// program ([`ComputePass::signal_event`]); a pass waits for it at a point
/// of its program ([`ComputePass::wait_event`]) and so does the host.
#[derive(Clone)]
pub struct SharedEvent {
    inner: Arc<EventInner>,
}

struct EventInner {
    value: AtomicU64,
    lock: Mutex<()>,
    raised: Condvar,
}

impl SharedEvent {
    fn new() -> Self {
        Self {
            inner: Arc::new(EventInner {
                value: AtomicU64::new(0),
                lock: Mutex::new(()),
                raised: Condvar::new(),
            }),
        }
    }

    /// Raises the counter to `value`; a lower value is ignored.
    pub fn signal(&self, value: u64) {
        let _guard = self.inner.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.inner.value.fetch_max(value, Ordering::AcqRel) < value {
            self.inner.raised.notify_all();
        }
    }

    pub fn signaled_value(&self) -> u64 {
        self.inner.value.load(Ordering::Acquire)
    }

    /// Blocks until the counter reaches `value` or `timeout_ms` passes;
    /// true when it did.
    pub fn wait_until(&self, value: u64, timeout_ms: u64) -> bool {
        if self.signaled_value() >= value {
            return true;
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut guard = self.inner.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.signaled_value() < value {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            guard = self
                .inner
                .raised
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    /// Releases every pending and future wait, for error paths that would
    /// otherwise leave a committed pass waiting forever.
    pub fn release_all(&self) {
        self.signal(u64::MAX);
    }
}

/// First GPU error, context-wide.
#[derive(Default)]
struct Fault {
    message: Mutex<Option<String>>,
    set: AtomicBool,
}

impl Fault {
    fn record(&self, message: String) {
        if let Ok(mut slot) = self.message.lock() {
            slot.get_or_insert(message);
        }
        self.set.store(true, Ordering::Release);
    }

    fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }

    fn check(&self) -> Result<()> {
        if !self.is_set() {
            return Ok(());
        }
        match self.message.lock() {
            Ok(slot) => match &*slot {
                Some(message) => bail!("Vulkan command buffer failed: {message}"),
                None => Ok(()),
            },
            Err(e) => bail!("fault lock poisoned: {e}"),
        }
    }

    fn message(&self) -> Option<String> {
        self.message.lock().ok().and_then(|slot| slot.clone())
    }
}

/// A Vulkan binary semaphore enabled for cross-device `SYNC_FILE` (or
/// `OPAQUE_FD`) import/export (`VK_KHR_external_semaphore_fd`).
///
/// Used to chain GPU submissions directly with another DRM/accel device's
/// `dma_fence` / `sync_file` in kernel space without bouncing back to userspace.
#[derive(Clone)]
pub struct ExternalSemaphore {
    inner: Arc<ExternalSemaphoreInner>,
}

#[derive(Default)]
struct ExternalSemaphoreState {
    /// Number of in-flight queue submissions referencing this semaphore
    /// (decremented by the watcher only after the submission's fence signals).
    in_flight: usize,
    /// Whether a wait payload has been imported and not yet consumed by a
    /// submitted wait or export.
    wait_ready: bool,
    /// Whether a `vkQueueSubmit` has queued a signal whose `SYNC_FD` payload
    /// has not yet been exported.
    exportable_signal: bool,
}

struct ExternalSemaphoreInner {
    dev: Arc<Dev>,
    semaphore: vk::Semaphore,
    /// Host synchronization lock per Vulkan external-sync rules, serializing
    /// `vkImportSemaphoreFdKHR`, `vkGetSemaphoreFdKHR`, and `vkQueueSubmit`
    /// state transitions on this semaphore.
    state: Mutex<ExternalSemaphoreState>,
}

impl Drop for ExternalSemaphoreInner {
    fn drop(&mut self) {
        if self.dev.queue_unconfirmed.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: the watcher holds an Arc clone until the submission's
        // `vk::Fence` signals, so `drop` runs only after every wait/signal
        // operation on this semaphore has completed.
        unsafe { self.dev.device.destroy_semaphore(self.semaphore, None) };
    }
}

impl ExternalSemaphore {
    fn new_sync_file(dev: &Arc<Dev>) -> Result<Self> {
        let ext = dev.ext_sem_fd.as_ref().ok_or_else(|| {
            anyhow!("the Vulkan device lacks VK_KHR_external_semaphore_fd")
        })?;
        ensure!(
            ext.sync_file_import && ext.sync_file_export,
            "the Vulkan device does not support SYNC_FILE semaphore import/export"
        );
        let mut export = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: valid device handle with VK_KHR_external_semaphore_fd enabled.
        let semaphore = unsafe {
            dev.device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut export),
                None,
            )
        }
        .context("creating SYNC_FILE external semaphore")?;
        Ok(Self {
            inner: Arc::new(ExternalSemaphoreInner {
                dev: dev.clone(),
                semaphore,
                state: Mutex::new(ExternalSemaphoreState::default()),
            }),
        })
    }

    /// Temporarily imports a Linux `sync_file` fd into this semaphore
    /// (`VK_SEMAPHORE_IMPORT_TEMPORARY_BIT`) so the next `vkQueueSubmit` wait
    /// stalls in-kernel on that fence. `None` imports `-1` (already signaled
    /// per Vulkan `SYNC_FD` rules). Ownership of `fd` transfers to Vulkan on
    /// success.
    ///
    /// Returns an error if a previous GPU submission using this semaphore has
    /// not yet completed.
    pub fn import_sync_file(&self, fd: Option<OwnedFd>) -> Result<()> {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            state.in_flight == 0,
            "cannot import into ExternalSemaphore while a prior GPU submission is still in flight"
        );
        ensure!(
            !state.exportable_signal,
            "cannot import into ExternalSemaphore while an unexported signal payload is pending"
        );
        let ext = self.inner.dev.ext_sem_fd.as_ref().ok_or_else(|| {
            anyhow!("the Vulkan device lacks VK_KHR_external_semaphore_fd")
        })?;
        let raw_fd = fd.as_ref().map_or(-1, AsRawFd::as_raw_fd);
        let info = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(self.inner.semaphore)
            .flags(vk::SemaphoreImportFlags::TEMPORARY)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
            .fd(raw_fd);
        // SAFETY: valid semaphore and open sync_file fd (or -1), serialized
        // against submission under `state`; ownership transfers on Ok(()).
        match unsafe { ext.fns.import_semaphore_fd(&info) } {
            Ok(()) => {
                if let Some(owned) = fd {
                    std::mem::forget(owned);
                }
                state.wait_ready = true;
                state.exportable_signal = false;
                Ok(())
            }
            Err(e) => bail!("vkImportSemaphoreFdKHR (SYNC_FILE) failed: {e}"),
        }
    }

    /// Exports the `sync_file` fd representing the fence of the most recently
    /// submitted signal operation on this semaphore. Returns `Ok(None)` when
    /// Vulkan returns `-1` (signal already completed). Returns an error if no
    /// unexported signal operation has been submitted on this semaphore.
    pub fn export_sync_file(&self) -> Result<Option<OwnedFd>> {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            state.exportable_signal,
            "ExternalSemaphore has no submitted signal payload to export"
        );
        let ext = self.inner.dev.ext_sem_fd.as_ref().ok_or_else(|| {
            anyhow!("the Vulkan device lacks VK_KHR_external_semaphore_fd")
        })?;
        let info = vk::SemaphoreGetFdInfoKHR::default()
            .semaphore(self.inner.semaphore)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: valid semaphore handle with an unexported signal payload,
        // serialized against submission under `state`.
        let raw = unsafe { ext.fns.get_semaphore_fd(&info) }
            .map_err(|e| anyhow!("vkGetSemaphoreFdKHR (SYNC_FILE) failed: {e}"))?;
        // SYNC_FD export has transference semantics: payload is consumed.
        state.exportable_signal = false;
        state.wait_ready = false;
        if raw < 0 {
            return Ok(None);
        }
        // SAFETY: `raw >= 0` is a newly created fd returned by Vulkan.
        Ok(Some(unsafe { OwnedFd::from_raw_fd(raw) }))
    }
}

/// One step of a pass's program.
enum Item {
    /// A command buffer, in profile mode the kernel it holds, and under the
    /// trace its slot ([`NO_SLOT`] without).
    Cmd(vk::CommandBuffer, &'static str, u32),
    Wait(SharedEvent, u64),
    Signal(SharedEvent, u64),
    /// In-kernel Vulkan semaphore wait attached to the next `vkQueueSubmit`.
    WaitExternal(ExternalSemaphore),
    /// In-kernel Vulkan semaphore signal attached to the preceding `vkQueueSubmit`.
    SignalExternal(ExternalSemaphore),
}

/// What the submitter learns of a pass as it runs, for
/// [`CompletedPass::timing`], [`PendingPass::wait_submitted`], and the profile.
#[derive(Default)]
struct FeedbackState {
    submitted: bool,
    done: bool,
    gpu_start_secs: f64,
    gpu_end_secs: f64,
}

#[derive(Default)]
struct Feedback {
    state: Mutex<FeedbackState>,
    changed: Condvar,
}

impl Feedback {
    fn mark_submitted(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.submitted = true;
        self.changed.notify_all();
    }

    fn wait_submitted(&self, fault: &Fault) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.submitted {
            fault.check()?;
            state = self
                .changed
                .wait_timeout(state, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        fault.check()
    }

    fn finish(&self, start: f64, end: f64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.submitted = true;
        state.done = true;
        state.gpu_start_secs = start;
        state.gpu_end_secs = end;
        self.changed.notify_all();
    }

    fn complete(&self, fault: &Fault) -> Result<(f64, f64)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !state.done {
            fault.check()?;
            state = self
                .changed
                .wait_timeout(state, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        Ok((state.gpu_start_secs, state.gpu_end_secs))
    }
}

/// The slot of a command buffer outside the trace.
const NO_SLOT: u32 = u32::MAX;

/// A committed pass on its way to the submitter thread.
struct Submission {
    items: Vec<Item>,
    /// The pass's number in the trace.
    pass: u64,
    fence_value: u64,
    feedback: Arc<Feedback>,
    /// Abandonment hooks held armed until every item in this submission has
    /// been scheduled cleanly (so a mid-pass Vulkan submit fault cancels any
    /// queued host-side requests instead of stranding their worker).
    on_abandon: AbandonHooks,
    /// Profile mode: the pass's label.
    profile: Option<&'static str>,
}

/// What the watcher does once the queue has completed `serial` command
/// buffers.
struct Completion {
    serial: u64,
    then: Then,
}

enum Then {
    Signal(SharedEvent, u64),
    /// A pass's end: its feedback, the host time of its first submission
    /// (none for a pass without command buffers), its fence value, and any
    /// submitted `(vk::Fence, has_wait, external semaphores)` batches retained
    /// until each batch's fence confirms every wait and signal semaphore
    /// operation has completed.
    Fence(
        Arc<Feedback>,
        Option<f64>,
        u64,
        Vec<(vk::Fence, bool, Vec<ExternalSemaphore>)>,
    ),
    /// The trace: the command buffer of this slot completed.
    Seen(u32),
}

/// How long the submitter polls a host event before it blocks on it, as a
/// gated Metal pass's feeder does.
const GATE_SPIN: Duration = Duration::from_micros(200);

/// After this long at one wait the submitter gives up and faults the
/// context (`metal.rs`, `GATE_PATIENCE`).
const GATE_PATIENCE: Duration = Duration::from_secs(30);

/// What one dispatch submitted and waited for alone costs beside its
/// kernel, in nanoseconds: taken off every host-timed profile sample.
static PROFILE_FLOOR_NS: AtomicU64 = AtomicU64::new(0);

/// The two timestamps of the per-kernel profile: a profiled command buffer
/// writes query 0 before its dispatch and query 1 after it, and the
/// submitter, which runs it alone, reads them once it completed and resets
/// them for the next.
#[derive(Clone, Copy)]
struct ProfileStamps {
    pool: vk::QueryPool,
    /// Nanoseconds per timestamp tick (`timestampPeriod`).
    period_ns: f64,
    /// The bits of a timestamp the queue writes (`timestampValidBits`).
    mask: u64,
}

impl ProfileStamps {
    /// The pool, if the queue writes timestamps.
    fn new(dev: &Dev) -> Result<Option<Self>> {
        // SAFETY: valid handles.
        let (period_ns, bits) = unsafe {
            let physical = dev.physical;
            let properties = dev.instance.get_physical_device_properties(physical);
            let families =
                dev.instance.get_physical_device_queue_family_properties(physical);
            (
                f64::from(properties.limits.timestamp_period),
                families[dev.queue_family as usize].timestamp_valid_bits,
            )
        };
        if bits == 0 || period_ns <= 0.0 {
            return Ok(None);
        }
        // SAFETY: a valid device; host query reset is core in Vulkan 1.2.
        let pool = unsafe {
            let pool = dev.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )?;
            dev.device.reset_query_pool(pool, 0, 2);
            pool
        };
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        Ok(Some(Self { pool, period_ns, mask }))
    }

    /// The seconds between the two timestamps of the command buffer that
    /// just completed; resets them for the next.
    fn take(&self, device: &ash::Device) -> Result<f64> {
        let mut stamps = [0u64; 2];
        // SAFETY: the command buffer that wrote them has completed; nothing
        // else uses the queries until they are reset here.
        unsafe {
            device.get_query_pool_results(
                self.pool,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            device.reset_query_pool(self.pool, 0, 2);
        }
        let ticks =
            (stamps[1] & self.mask).wrapping_sub(stamps[0] & self.mask) & self.mask;
        Ok(ticks as f64 * self.period_ns * 1e-9)
    }
}

/// Command buffers the trace keeps stamps for at a time: far more than are
/// ever between their recording and the watcher's reading.
const TRACE_SLOTS: u32 = 4096;

/// The trace's timestamps: a command buffer of slot `s` writes query
/// `2 s mod 2 TRACE_SLOTS` when it starts and the next one when it ends, and
/// the watcher reads and resets both once it completed.
#[derive(Clone, Copy)]
struct TraceStamps {
    pool: vk::QueryPool,
    period_ns: f64,
}

impl TraceStamps {
    fn new(dev: &Dev) -> Result<Option<Self>> {
        // SAFETY: valid handles.
        let (period_ns, bits) = unsafe {
            let properties = dev.instance.get_physical_device_properties(dev.physical);
            let families =
                dev.instance.get_physical_device_queue_family_properties(dev.physical);
            (
                f64::from(properties.limits.timestamp_period),
                families[dev.queue_family as usize].timestamp_valid_bits,
            )
        };
        if bits < 64 || period_ns <= 0.0 || dev.calibrated.is_none() {
            eprintln!("vulkan: the trace has no GPU timestamps on this device");
            return Ok(None);
        }
        // SAFETY: a valid device; host query reset is core in Vulkan 1.2.
        let pool = unsafe {
            let pool = dev.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2 * TRACE_SLOTS),
                None,
            )?;
            dev.device.reset_query_pool(pool, 0, 2 * TRACE_SLOTS);
            pool
        };
        Ok(Some(Self { pool, period_ns }))
    }

    fn query(slot: u32) -> u32 {
        2 * (slot % TRACE_SLOTS)
    }

    /// Host time minus GPU time, in seconds, now.
    fn offset(&self, dev: &Dev) -> Option<f64> {
        let fns = dev.calibrated.as_ref()?;
        let domains = [
            vk::CalibratedTimestampInfoKHR::default()
                .time_domain(vk::TimeDomainKHR::DEVICE),
            vk::CalibratedTimestampInfoKHR::default()
                .time_domain(vk::TimeDomainKHR::CLOCK_MONOTONIC),
        ];
        // SAFETY: a valid device with the extension enabled.
        let (stamps, _) = unsafe { fns.get_calibrated_timestamps(&domains) }.ok()?;
        Some(stamps[1] as f64 * 1e-9 - stamps[0] as f64 * self.period_ns * 1e-9)
    }

    /// The GPU's start and end of the completed command buffer of `slot`, in
    /// GPU seconds, each if it was stamped; resets its stamps.
    fn take(&self, dev: &Dev, slot: u32) -> (Option<f64>, Option<f64>) {
        let mut stamps = [[0u64; 2]; 2];
        // SAFETY: the command buffer that wrote them has completed; nothing
        // else uses these two queries until they are reset here.
        unsafe {
            // VK_NOT_READY (a stamp missing) still fills the available ones.
            let _ = dev.device.get_query_pool_results(
                self.pool,
                Self::query(slot),
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            );
            dev.device.reset_query_pool(self.pool, Self::query(slot), 2);
        }
        let secs = |stamp: [u64; 2]| {
            (stamp[1] != 0).then(|| stamp[0] as f64 * self.period_ns * 1e-9)
        };
        (secs(stamps[0]), secs(stamps[1]))
    }
}

struct Submitter {
    dev: Arc<Dev>,
    fault: Arc<Fault>,
    work: Receiver<Submission>,
    completions: Sender<Completion>,
    window: u64,
    profile: bool,
    /// Profile mode: the timestamps around each dispatch, if the device has them.
    stamps: Option<ProfileStamps>,
    serial: u64,
}

impl Submitter {
    fn run(mut self) {
        clock_thread_high();
        while let Ok(submission) = self.work.recv() {
            let mut first = None;
            let mut kernels = Vec::new();
            let began = host_secs();
            let pass = submission.pass;
            trace::event("taken", "", pass, 0, 0);
            let mut pending_waits: Vec<ExternalSemaphore> = Vec::new();
            let mut ext_batches: Vec<(vk::Fence, bool, Vec<ExternalSemaphore>)> =
                Vec::new();
            let mut idx = 0usize;
            while idx < submission.items.len() {
                if self.fault.is_set() {
                    break;
                }
                match &submission.items[idx] {
                    Item::Cmd(cmd, name, slot) => {
                        let cmd = *cmd;
                        let name = *name;
                        let slot = *slot;
                        // Attach any immediately following external signals to this submit
                        // so a `SYNC_FILE` export reflects this command buffer's fence directly.
                        let mut ext_signals: Vec<ExternalSemaphore> = Vec::new();
                        while let Some(Item::SignalExternal(sem)) =
                            submission.items.get(idx + 1)
                        {
                            ext_signals.push(sem.clone());
                            idx += 1;
                        }
                        let at = host_secs();
                        first.get_or_insert(at);
                        let submitted =
                            self.submit(cmd, pass, slot, &pending_waits, &ext_signals);
                        pending_waits.clear();
                        match submitted {
                            Err(e) => {
                                self.fault.record(format!("{e:#}"));
                            }
                            Ok(ext_batch) => {
                                if slot != NO_SLOT {
                                    let _ = self.completions.send(Completion {
                                        serial: self.serial,
                                        then: Then::Seen(slot),
                                    });
                                }
                                if let Some(batch) = ext_batch {
                                    ext_batches.push(batch);
                                }
                                if self.profile && self.wait_completed(self.serial) {
                                    let gpu_secs = match &self.stamps {
                                        Some(stamps) => {
                                            match stamps.take(&self.dev.device) {
                                                Ok(secs) => secs,
                                                Err(e) => {
                                                    self.fault.record(format!(
                                                        "profile timestamps: {e:#}"
                                                    ));
                                                    0.0
                                                }
                                            }
                                        }
                                        None => {
                                            let floor = PROFILE_FLOOR_NS
                                                .load(Ordering::Relaxed)
                                                as f64
                                                * 1e-9;
                                            (host_secs() - at - floor).max(0.0)
                                        }
                                    };
                                    kernels
                                        .push(profile::KernelSample { name, gpu_secs });
                                }
                            }
                        }
                    }
                    Item::Wait(event, value) => {
                        trace::event("gate", "", pass, 0, 0);
                        self.gate(event, *value);
                        trace::event("gated", "", pass, 0, 0);
                    }
                    Item::Signal(event, value) => {
                        let _ = self.completions.send(Completion {
                            serial: self.serial,
                            then: Then::Signal(event.clone(), *value),
                        });
                    }
                    Item::WaitExternal(sem) => {
                        pending_waits.push(sem.clone());
                    }
                    Item::SignalExternal(sem) => {
                        // Standalone signal with no preceding Cmd: submit an empty barrier
                        // batch carrying any pending waits and this signal semaphore.
                        let ext_signals = [sem.clone()];
                        match self.submit_sync_only(pass, &pending_waits, &ext_signals)
                        {
                            Ok(Some(batch)) => ext_batches.push(batch),
                            Ok(None) => {}
                            Err(e) => self.fault.record(format!("{e:#}")),
                        }
                        pending_waits.clear();
                    }
                }
                idx += 1;
            }
            if !pending_waits.is_empty() && !self.fault.is_set() {
                match self.submit_sync_only(pass, &pending_waits, &[]) {
                    Ok(Some(batch)) => ext_batches.push(batch),
                    Ok(None) => {}
                    Err(e) => self.fault.record(format!("{e:#}")),
                }
                pending_waits.clear();
            }
            if !self.fault.is_set() {
                submission.on_abandon.disarm();
            }
            // All `vkQueueSubmit` calls for this pass have returned (or faulted):
            // wake callers of `PendingPass::wait_submitted` so they can export
            // `SYNC_FILE` fds from signaled external semaphores while the GPU runs.
            submission.feedback.mark_submitted();
            if let Some(label) = submission.profile {
                profile::record(profile::PassProfile {
                    label,
                    span_secs: host_secs() - began,
                    kernels,
                });
            }
            let _ = self.completions.send(Completion {
                serial: self.serial,
                then: Then::Fence(
                    submission.feedback,
                    first,
                    submission.fence_value,
                    ext_batches,
                ),
            });
        }
    }

    /// Submits one command buffer, which signals the completion counter (and
    /// any external binary semaphores), once fewer than the window are in flight.
    fn submit(
        &mut self,
        cmd: vk::CommandBuffer,
        pass: u64,
        slot: u32,
        ext_waits: &[ExternalSemaphore],
        ext_signals: &[ExternalSemaphore],
    ) -> Result<Option<(vk::Fence, bool, Vec<ExternalSemaphore>)>> {
        let slot = u64::from(slot);
        if self.serial >= self.window {
            trace::event("window", "", pass, slot, self.serial + 1);
            self.wait_completed(self.serial + 1 - self.window);
        }
        self.fault.check()?;
        let next_serial = self.serial + 1;
        trace::event("submit", "", pass, slot, next_serial);
        let cmds = [cmd];
        let submitted = self.queue_submit(&cmds, next_serial, ext_waits, ext_signals);
        if submitted.is_ok() {
            self.serial = next_serial;
        }
        trace::event("submitted", "", pass, slot, self.serial);
        submitted
    }

    fn submit_sync_only(
        &mut self,
        pass: u64,
        ext_waits: &[ExternalSemaphore],
        ext_signals: &[ExternalSemaphore],
    ) -> Result<Option<(vk::Fence, bool, Vec<ExternalSemaphore>)>> {
        self.fault.check()?;
        let next_serial = self.serial + 1;
        trace::event("submit", "", pass, u64::from(NO_SLOT), next_serial);
        let submitted = self.queue_submit(&[], next_serial, ext_waits, ext_signals);
        if submitted.is_ok() {
            self.serial = next_serial;
        }
        trace::event("submitted", "", pass, u64::from(NO_SLOT), self.serial);
        submitted
    }

    fn queue_submit(
        &self,
        cmds: &[vk::CommandBuffer],
        serial: u64,
        ext_waits: &[ExternalSemaphore],
        ext_signals: &[ExternalSemaphore],
    ) -> Result<Option<(vk::Fence, bool, Vec<ExternalSemaphore>)>> {
        if ext_waits.is_empty() && ext_signals.is_empty() {
            let values = [serial];
            let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
                .signal_semaphore_values(&values);
            let semaphores = [self.dev.completed];
            let info = [vk::SubmitInfo::default()
                .command_buffers(cmds)
                .signal_semaphores(&semaphores)
                .push_next(&mut timeline)];
            // SAFETY: this thread alone uses the queue; the command buffers stay alive until
            // their pass completes.
            unsafe {
                self.dev.device.queue_submit(self.dev.queue, &info, vk::Fence::null())
            }
            .map_err(|e| anyhow!("queue submission failed: {e}"))?;
            return Ok(None);
        }

        // Lock every external semaphore referenced by this batch in canonical
        // pointer order so `vkQueueSubmit` is serialized against host-side
        // `import_sync_file` / `export_sync_file` calls and can never deadlock.
        let mut locked_order: Vec<(usize, bool, &ExternalSemaphore)> =
            Vec::with_capacity(ext_waits.len() + ext_signals.len());
        for sem in ext_waits {
            locked_order.push((Arc::as_ptr(&sem.inner) as usize, false, sem));
        }
        for sem in ext_signals {
            locked_order.push((Arc::as_ptr(&sem.inner) as usize, true, sem));
        }
        locked_order.sort_by_key(|&(addr, _, _)| addr);
        for pair in locked_order.windows(2) {
            ensure!(
                pair[0].0 != pair[1].0,
                "ExternalSemaphore referenced more than once in the same Vulkan submit batch"
            );
        }
        let mut guards: Vec<(bool, std::sync::MutexGuard<'_, ExternalSemaphoreState>)> =
            Vec::with_capacity(locked_order.len());
        for &(_, is_signal, sem) in &locked_order {
            let guard = sem.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if is_signal {
                ensure!(
                    guard.in_flight == 0
                        && !guard.exportable_signal
                        && !guard.wait_ready,
                    "cannot signal ExternalSemaphore while still in flight, holding an unexported signal, or holding an imported wait payload"
                );
            } else {
                ensure!(
                    guard.wait_ready,
                    "cannot wait on ExternalSemaphore without an imported SYNC_FILE payload"
                );
            }
            guards.push((is_signal, guard));
        }

        // Attach a `vk::Fence` to this external-semaphore submit so the watcher
        // confirms every wait and binary signal semaphore operation completed
        // (Vulkan does not order two semaphore signals within the same batch).
        // SAFETY: valid device handle.
        let fence = unsafe {
            self.dev.device.create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| {
            anyhow!("creating external-semaphore submission fence failed: {e}")
        })?;

        let raw_waits: Vec<vk::Semaphore> =
            ext_waits.iter().map(|s| s.inner.semaphore).collect();
        let wait_stages: Vec<vk::PipelineStageFlags> =
            vec![vk::PipelineStageFlags::ALL_COMMANDS; raw_waits.len()];
        let wait_values = vec![0u64; raw_waits.len()];
        let mut sig_sems = Vec::with_capacity(1 + ext_signals.len());
        let mut sig_values = Vec::with_capacity(1 + ext_signals.len());
        sig_sems.push(self.dev.completed);
        sig_values.push(serial);
        for s in ext_signals {
            sig_sems.push(s.inner.semaphore);
            sig_values.push(0);
        }
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&sig_values);
        let info = [vk::SubmitInfo::default()
            .wait_semaphores(&raw_waits)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(cmds)
            .signal_semaphores(&sig_sems)
            .push_next(&mut timeline)];
        // SAFETY: this thread alone uses the queue; every external semaphore is
        // locked in `guards` and kept alive by the returned batch until `fence`
        // signals in the watcher.
        let submit_res =
            unsafe { self.dev.device.queue_submit(self.dev.queue, &info, fence) };
        match submit_res {
            Ok(()) => {
                let has_wait = !ext_waits.is_empty();
                if has_wait {
                    self.dev.ext_wait_in_flight.fetch_add(1, Ordering::AcqRel);
                }
                for (is_signal, guard) in &mut guards {
                    guard.in_flight += 1;
                    if *is_signal {
                        guard.exportable_signal = true;
                        guard.wait_ready = false;
                    } else {
                        guard.wait_ready = false;
                    }
                }
                let batch_sems: Vec<ExternalSemaphore> =
                    locked_order.into_iter().map(|(_, _, s)| s.clone()).collect();
                Ok(Some((fence, has_wait, batch_sems)))
            }
            Err(e) => {
                // SAFETY: `fence` was never submitted to any queue.
                unsafe { self.dev.device.destroy_fence(fence, None) };
                Err(anyhow!("queue submission failed: {e}"))
            }
        }
    }

    /// Blocks until the queue has completed `serial` command buffers, or a
    /// fault. Returns `true` only when completion was confirmed by the device.
    fn wait_completed(&self, serial: u64) -> bool {
        wait_completed(&self.dev, &self.fault, serial)
    }

    /// Blocks until the host has raised `event` to `value`.
    fn gate(&self, event: &SharedEvent, value: u64) {
        let began = Instant::now();
        while event.signaled_value() < value {
            if began.elapsed() < GATE_SPIN {
                std::hint::spin_loop();
                continue;
            }
            if event.wait_until(value, 50) || self.fault.is_set() {
                return;
            }
            if began.elapsed() > GATE_PATIENCE {
                let message = format!(
                    "a pass gave up after {:.1} s waiting for a host event to reach {value}",
                    began.elapsed().as_secs_f64()
                );
                eprintln!("vulkan: {message}");
                self.fault.record(message);
                return;
            }
        }
    }
}

/// Marks queue completion as unconfirmed and keeps the Vulkan device alive
/// (leaking at most one `Arc<Dev>` clone) so subsequent Drops never destroy
/// buffers, semaphores, query pools, or command pools while GPU commands may
/// still reference them.
fn mark_queue_unconfirmed(dev: &Arc<Dev>) {
    if !dev.queue_unconfirmed.swap(true, Ordering::AcqRel) {
        std::mem::forget(dev.clone());
    }
}

/// Blocks until the queue has completed `serial` accepted submissions; a device
/// error becomes the context's fault, which also ends the wait. Even after a
/// later submission faults (e.g. `VK_ERROR_OUT_OF_DEVICE_MEMORY`), still waits
/// for already-accepted work up to `GATE_PATIENCE` so confirmed completion
/// allows normal resource teardown; marks `queue_unconfirmed` only when
/// accepted work cannot be confirmed completed (and device loss did not stop
/// the queue).
///
/// Returns `true` only when `serial == 0` or the timeline semaphore reached
/// `serial`.
fn wait_completed(dev: &Arc<Dev>, fault: &Fault, serial: u64) -> bool {
    if serial == 0 {
        return true;
    }
    if dev.queue_unconfirmed.load(Ordering::Acquire) {
        return false;
    }
    let semaphores = [dev.completed];
    let values = [serial];
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    let started = Instant::now();
    loop {
        let slice_ns = if fault.is_set() { 100_000_000 } else { 1_000_000_000 };
        // SAFETY: a valid timeline semaphore.
        match unsafe { dev.device.wait_semaphores(&info, slice_ns) } {
            Ok(()) => return true,
            Err(vk::Result::TIMEOUT) => {
                if (fault.is_set()
                    || dev.ext_wait_in_flight.load(Ordering::Acquire) > 0)
                    && started.elapsed() > GATE_PATIENCE
                {
                    let message = format!(
                        "waiting for GPU completion timed out after {:.1} s",
                        started.elapsed().as_secs_f64()
                    );
                    eprintln!("vulkan: {message}");
                    fault.record(message);
                    mark_queue_unconfirmed(dev);
                    return false;
                }
            }
            Err(e) => {
                let message = format!("waiting for the GPU failed: {e}");
                eprintln!("vulkan: {message}");
                fault.record(message);
                if e != vk::Result::ERROR_DEVICE_LOST {
                    mark_queue_unconfirmed(dev);
                }
                return false;
            }
        }
    }
}

/// The watcher thread: raises each completion's event once the queue is
/// that far, in order.
fn watch(
    dev: Arc<Dev>,
    fault: Arc<Fault>,
    completions: Receiver<Completion>,
    fence: SharedEvent,
    stamps: Option<TraceStamps>,
) {
    clock_thread_high();
    let mut last_end = 0.0f64;
    // The trace: host time minus GPU time, and when it was last measured.
    let mut calibration = (0.0f64, f64::NEG_INFINITY);
    while let Ok(Completion { serial, then }) = completions.recv() {
        let completed = if serial > 0 {
            wait_completed(&dev, &fault, serial)
        } else {
            !fault.is_set()
        };
        let now = host_secs();
        match then {
            Then::Signal(event, value) => {
                event.signal(value);
                trace::event_at(now, "signal", "", 0, value, serial);
            }
            Then::Seen(slot) => {
                trace::event_at(now, "seen", "", 0, u64::from(slot), serial);
                if completed && let Some(stamps) = &stamps {
                    if now - calibration.1 > 0.05
                        && let Some(offset) = stamps.offset(&dev)
                    {
                        calibration = (offset, now);
                    }
                    let (start, end) = stamps.take(&dev, slot);
                    let slot = u64::from(slot);
                    if let Some(start) = start {
                        trace::event_at(
                            start + calibration.0,
                            "gpu_start",
                            "",
                            0,
                            slot,
                            serial,
                        );
                    }
                    if let Some(end) = end {
                        trace::event_at(
                            end + calibration.0,
                            "gpu_end",
                            "",
                            0,
                            slot,
                            serial,
                        );
                    }
                }
            }
            Then::Fence(feedback, first, value, ext_batches) => {
                // Retire every submitted external-semaphore batch only after its
                // own `vk::Fence` confirms all wait and binary signal semaphore
                // operations have finished. Bound waiting by `GATE_PATIENCE` (and
                // shorten once another submit has faulted) so a stalled external
                // fence cannot hang inference or context teardown; if completion
                // cannot be confirmed, retain both handles and `Dev` so Vulkan
                // never destroys an in-use semaphore, fence, or device.
                for (vk_fence, has_wait, batch_sems) in ext_batches {
                    let wait_start = Instant::now();
                    let wait_res = loop {
                        let unconfirmed = dev.queue_unconfirmed.load(Ordering::Acquire);
                        let slice_ns =
                            if unconfirmed { 50_000_000 } else { 1_000_000_000 };
                        // SAFETY: `vk_fence` was submitted by `Submitter::queue_submit`.
                        match unsafe {
                            dev.device.wait_for_fences(&[vk_fence], true, slice_ns)
                        } {
                            Ok(()) => break Ok(()),
                            Err(vk::Result::TIMEOUT) => {
                                if unconfirmed || wait_start.elapsed() > GATE_PATIENCE {
                                    break Err(vk::Result::TIMEOUT);
                                }
                            }
                            Err(e) => break Err(e),
                        }
                    };
                    match wait_res {
                        Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {
                            if let Err(e) = wait_res {
                                fault.record(format!(
                                    "waiting for external-semaphore fence failed: {e}"
                                ));
                            }
                            if has_wait {
                                dev.ext_wait_in_flight.fetch_sub(1, Ordering::AcqRel);
                            }
                            // SAFETY: fence signaled (or device lost so queue execution stopped).
                            unsafe { dev.device.destroy_fence(vk_fence, None) };
                            for sem in &batch_sems {
                                let mut state = sem
                                    .inner
                                    .state
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                state.in_flight = state.in_flight.saturating_sub(1);
                            }
                            drop(batch_sems);
                        }
                        Err(e) => {
                            fault.record(format!(
                                "waiting for external-semaphore fence timed out or failed: {e}"
                            ));
                            // Queue completion is unconfirmed: keep the semaphores,
                            // fence, buffers, pools, and device alive rather than
                            // destroying in-use Vulkan handles or blocking teardown.
                            mark_queue_unconfirmed(&dev);
                            std::mem::forget(batch_sems);
                        }
                    }
                }
                trace::event_at(now, "fence", "", 0, value, serial);
                let (start, end) = match first {
                    Some(first) => (first.max(last_end), now),
                    None => (now, now),
                };
                if first.is_some() && end > start {
                    busy::record(&[(start, end)]);
                }
                last_end = now;
                feedback.finish(start, end);
                fence.signal(value);
            }
        }
    }
}

pub struct MetalContext {
    /// The exposed 16x16 products also match the register layout used by
    /// the shaders. Module creation itself only needs device support.
    matrix_layout: bool,
    dev: Arc<Dev>,
    pool: Rc<Pool>,
    /// Completion counter: the watcher raises it to a pass's value once the
    /// pass is done.
    fence: SharedEvent,
    fence_value: AtomicU64,
    fault: Arc<Fault>,
    work: Option<Sender<Submission>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    built: AtomicU64,
    build_nanos: AtomicU64,
    profile: bool,
    /// Profile mode: the timestamps around each dispatch ([`ProfileStamps`]).
    stamps: Option<ProfileStamps>,
    /// The trace's timestamps, and the slot of the next command buffer.
    trace_stamps: Option<TraceStamps>,
    trace_slot: Cell<u32>,
    /// Passes begun so far ([`Self::passes_begun`]).
    begun: Cell<u64>,
    batch: (usize, usize),
    recorded: RefCell<Option<Vec<Weak<GpuBuffer>>>>,
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        // Closing the channel ends the submitter, whose end closes the
        // watcher's.
        self.work = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        if !self.dev.queue_unconfirmed.load(Ordering::Acquire) {
            if let Some(stamps) = self.stamps.take() {
                // SAFETY: the submitter, its last user, has ended and queue completion was confirmed.
                unsafe { self.dev.device.destroy_query_pool(stamps.pool, None) };
            }
            if let Some(stamps) = self.trace_stamps.take() {
                // SAFETY: the watcher, its last user, has ended and queue completion was confirmed.
                unsafe { self.dev.device.destroy_query_pool(stamps.pool, None) };
            }
        }
        trace::dump();
    }
}

impl MetalContext {
    /// A context on the first Vulkan device; the per-kernel profile mode is
    /// on when `LILY_KERNEL_PROFILE` is set to anything but `0`.
    pub fn new() -> Result<Self> {
        let profile = std::env::var_os("LILY_KERNEL_PROFILE")
            .is_some_and(|v| !v.is_empty() && v != "0");
        Self::new_with_profile(profile)
    }

    /// Like [`Self::new`], with the per-kernel profile mode chosen explicitly.
    pub fn new_with_profile(profile: bool) -> Result<Self> {
        // The thread that makes the context encodes its passes.
        clock_thread_high();
        let dev = Dev::new()?;
        let stamps = if profile { ProfileStamps::new(&dev)? } else { None };
        let trace_stamps = if trace::on() && !profile && !trace::stamp_none() {
            TraceStamps::new(&dev)?
        } else {
            None
        };
        let fault = Arc::new(Fault::default());
        let fence = SharedEvent::new();
        let (work, submissions) = channel();
        let (completions, completed) = channel();
        let submitter = Submitter {
            dev: dev.clone(),
            fault: fault.clone(),
            work: submissions,
            completions,
            window: env_usize("LILY_VK_WINDOW").map_or(WINDOW, |v| v as u64),
            profile,
            stamps,
            serial: 0,
        };
        let threads = vec![
            std::thread::Builder::new()
                .name("lily-vk-submit".into())
                .spawn(move || submitter.run())?,
            {
                let (dev, fault, fence) = (dev.clone(), fault.clone(), fence.clone());
                std::thread::Builder::new()
                    .name("lily-vk-watch".into())
                    .spawn(move || watch(dev, fault, completed, fence, trace_stamps))?
            },
        ];
        let batch = env_usize("LILY_VK_BATCH")
            .map_or((SERIAL_BATCH, CONCURRENT_BATCH), |v| (v, v));
        let mut ctx = Self {
            matrix_layout: false,
            pool: Rc::new(Pool {
                dev: dev.clone(),
                free: RefCell::new(Vec::new()),
                used: RefCell::new(Vec::new()),
            }),
            dev,
            fence,
            fence_value: AtomicU64::new(0),
            fault,
            work: Some(work),
            threads,
            built: AtomicU64::new(0),
            build_nanos: AtomicU64::new(0),
            profile,
            stamps,
            trace_stamps,
            trace_slot: Cell::new(0),
            begun: Cell::new(0),
            batch,
            recorded: RefCell::new(None),
        };
        ctx.matrix_layout = ctx.dev.matrix_units
            && ctx.subgroup_arithmetic_vote()
            && ctx.probe_matrix16_layout("cmat_bf16_layout_probe");
        if ctx.matrix_layout && ctx.dev.matrix16_int8_hw {
            let ok = ctx.probe_matrix16_layout("cmat_i8_layout_probe");
            ctx.dev.matrix16_int8.store(ok, Ordering::Relaxed);
        }
        if profile && stamps.is_none() {
            ctx.calibrate_profile()?;
        }
        Ok(ctx)
    }

    /// Check the lane coordinates against cooperative loads once at startup.
    /// Two drivers exposing the same shapes can distribute elements differently.
    fn probe_matrix16_layout(&self, name: &'static str) -> bool {
        let before = self.profile.then(profile::take);
        let run = || -> Result<bool> {
            let kernel = self.pipeline(name, "", MslVersion::V4_0)?;
            let out = self.dev.new_buffer(4, true)?;
            let pass = self.begin()?;
            pass.dispatch_at(
                &kernel,
                &[(&out, 0)],
                &[],
                Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (32, 1, 1) },
            )?;
            pass.commit_wait()?;
            // SAFETY: `out` is a 4-byte host-coherent buffer after wait.
            let ok = unsafe { out.contents().as_ptr().cast::<u32>().read() };
            Ok(ok == 1)
        };
        let ok = run().unwrap_or(false);
        if let Some(prev) = before {
            let _ = profile::take();
            for pass in prev {
                profile::record(pass);
            }
        }
        ok
    }

    /// Measures what the profile's one-dispatch command buffers cost beside
    /// their kernel: the median of a word copy's dispatches, each submitted
    /// and waited for alone as every profiled dispatch is. The copy itself
    /// is a few microseconds, so a kernel's sample comes out that much low.
    fn calibrate_profile(&self) -> Result<()> {
        const SAMPLES: usize = 96;
        PROFILE_FLOOR_NS.store(0, Ordering::Relaxed);
        let kernel = self.pipeline("copy_u32", "", MslVersion::V3_1)?;
        let (src, dst) = (self.dev.new_buffer(4, true)?, self.dev.new_buffer(4, true)?);
        let before = profile::take();
        let pass = self.begin()?;
        for _ in 0..SAMPLES {
            pass.dispatch_at(
                &kernel,
                &[(&src, 0), (&dst, 0)],
                &[],
                Grid::Threads { grid: (1, 1, 1), threadgroup: (1, 1, 1) },
            )?;
        }
        pass.commit_wait()?;
        let mut samples: Vec<f64> = profile::take()
            .iter()
            .flat_map(|pass| pass.kernels.iter().map(|k| k.gpu_secs))
            .collect();
        for pass in before {
            profile::record(pass);
        }
        ensure!(samples.len() == SAMPLES, "profile calibration lost samples");
        samples.sort_by(f64::total_cmp);
        // The first dispatches include the pipeline's creation: the median.
        let floor = samples[SAMPLES / 2];
        PROFILE_FLOOR_NS.store((floor * 1e9) as u64, Ordering::Relaxed);
        if std::env::var_os("LILY_VK_PROFILE_LOG").is_some() {
            eprintln!(
                "vulkan: the profile takes {:.1} us off every dispatch",
                floor * 1e6
            );
        }
        Ok(())
    }

    /// Whether the per-kernel profile mode is on; see [`profile`].
    pub fn profiling(&self) -> bool {
        self.profile
    }

    /// The kernel `fn_name`. `source` and `version` are the Metal backend's:
    /// the shader was built with the crate (`src/kernels/vulkan`). Its
    /// pipelines are created per threadgroup size at their first dispatch;
    /// this checks that the shader exists.
    pub fn pipeline(
        &self,
        fn_name: &'static str,
        _source: &str,
        _version: MslVersion,
    ) -> Result<Kernel> {
        self.dev.module(fn_name)?;
        Ok(Kernel { name: fn_name })
    }

    /// Pipelines built so far and the seconds that took.
    pub fn build_stats(&self) -> (u64, f64) {
        (
            self.built.load(Ordering::Relaxed),
            self.build_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
        )
    }

    /// Allocates a zero-initialized buffer the host and the GPU share.
    pub fn new_buffer(&self, len: usize) -> Result<Buffer> {
        let buf = self.dev.new_buffer(len, true)?;
        if let Some(recorded) = self.recorded.borrow_mut().as_mut() {
            recorded.push(Rc::downgrade(&buf));
        }
        Ok(buf)
    }

    /// [`Self::new_buffer`] without the zero fill: the contents are whatever
    /// the driver's recycled memory held, for a buffer the GPU writes before
    /// anything reads it (the zero fill is a host memset: about 10 ms per
    /// 150 MB).
    pub fn new_buffer_uninit(&self, len: usize) -> Result<Buffer> {
        let buf = self.dev.new_buffer(len, false)?;
        if let Some(recorded) = self.recorded.borrow_mut().as_mut() {
            recorded.push(Rc::downgrade(&buf));
        }
        Ok(buf)
    }

    /// Allocates a zero-initialized buffer in host-visible system RAM on
    /// discrete GPUs (directly GPU-addressable over PCIe via device address),
    /// or the unified device heap on unified-memory GPUs.
    pub fn new_buffer_host(&self, len: usize) -> Result<Buffer> {
        let buf = self.dev.new_buffer_in(len, true, true)?;
        if let Some(recorded) = self.recorded.borrow_mut().as_mut() {
            recorded.push(Rc::downgrade(&buf));
        }
        Ok(buf)
    }

    /// [`Self::new_buffer_host`] without the zero fill.
    pub fn new_buffer_host_uninit(&self, len: usize) -> Result<Buffer> {
        let buf = self.dev.new_buffer_in(len, false, true)?;
        if let Some(recorded) = self.recorded.borrow_mut().as_mut() {
            recorded.push(Rc::downgrade(&buf));
        }
        Ok(buf)
    }

    /// Starts recording the buffers [`Self::new_buffer`] allocates, until
    /// [`BufferRecording::finish`] returns the ones still alive.
    pub fn record_buffers(&self) -> Result<BufferRecording<'_>> {
        let mut recorded = self.recorded.borrow_mut();
        ensure!(recorded.is_none(), "a buffer recording is already open");
        *recorded = Some(Vec::new());
        Ok(BufferRecording { ctx: self })
    }

    /// A buffer holding `len` bytes of `path` at `offset`. As on Metal the
    /// buffer starts at the page boundary at or below `offset`, and the
    /// second value is the requested range's offset inside it. On unified-memory
    /// devices with `VK_EXT_external_memory_host`, the buffer is a read-only
    /// mapping of the file (the GPU reads the page cache itself). On discrete
    /// GPUs, file mappings cannot live in `DEVICE_LOCAL` VRAM (and NVIDIA's
    /// driver poisons subsequent device allocations after rejecting a
    /// read-only file `mmap` import), so this reads the bytes directly into
    /// VRAM instead.
    pub fn new_buffer_mapped(
        &self,
        path: &std::path::Path,
        offset: u64,
        len: usize,
    ) -> Result<(Buffer, usize)> {
        self.new_buffer_mapped_in(path, offset, len, false)
    }

    /// Like [`Self::new_buffer_mapped`], placing the buffer in GPU-addressable
    /// host-visible system RAM on discrete GPUs (falls back to unified memory
    /// on integrated/Apple GPUs).
    pub fn new_buffer_mapped_host(
        &self,
        path: &std::path::Path,
        offset: u64,
        len: usize,
    ) -> Result<(Buffer, usize)> {
        self.new_buffer_mapped_in(path, offset, len, true)
    }

    fn new_buffer_mapped_in(
        &self,
        path: &std::path::Path,
        offset: u64,
        len: usize,
        host_spill: bool,
    ) -> Result<(Buffer, usize)> {
        use std::os::unix::fs::FileExt;
        ensure!(len > 0, "mapped buffer of zero bytes");
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening {} for mapping", path.display()))?;
        if !self.dev.is_discrete
            && !host_spill
            && let Some(host) = &self.dev.host_import
        {
            let file_len = file.metadata()?.len();
            let req_end = offset
                .checked_add(len as u64)
                .ok_or_else(|| anyhow!("mapped buffer past 2^64"))?;
            ensure!(req_end <= file_len, "mapping past the end of the file");
            // SAFETY: sysconf has no preconditions.
            let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize)
                .max(host.alignment);
            let base = offset - offset % page as u64;
            let inner = usize::try_from(offset - base)?;
            let trace = std::env::var_os("LILY_TRACE_MAPPED").is_some();
            let size = (inner + len).next_multiple_of(host.alignment) as u64;
            let imported = self.dev.imported.load(Ordering::Relaxed) as u64;
            // A check, not a reservation: an import made meanwhile on another
            // thread can pass it, and the kernel's refusal then falls back to
            // reading as before.
            if import_fits(imported, size, self.dev.import_limit) {
                let mapped =
                    FileMapping::new(&file, base, (inner + len).next_multiple_of(page))
                        .and_then(|mapping| {
                            // SAFETY: the buffer owns the mapping it is made over.
                            unsafe {
                                self.dev.import_host(
                                    mapping.ptr,
                                    inner + len,
                                    Some(mapping),
                                )
                            }
                        });
                match mapped {
                    Ok(buf) => return Ok((buf, inner)),
                    Err(e) if trace => {
                        eprintln!(
                            "mapped buffer of {}: reading instead: {e:#}",
                            path.display()
                        );
                    }
                    Err(_) => {}
                }
            } else if trace {
                eprintln!(
                    "mapped buffer of {}: reading instead: importing {size} more bytes \
                     of host memory ({imported} imported) would pass {} bytes, the \
                     kernel's per-client limit on unreclaimable memory for this device \
                     file less headroom",
                    path.display(),
                    self.dev.import_limit.unwrap_or(0)
                );
            }
        }
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
        let base = offset - offset % page;
        let inner = usize::try_from(offset - base)?;
        let buf = self.dev.new_buffer_in(inner + len, false, host_spill)?;
        // SAFETY: the buffer was just allocated with `inner + len` bytes.
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                buf.contents().as_ptr().cast::<u8>(),
                inner + len,
            )
        };
        file.read_exact_at(bytes, base).with_context(|| {
            format!("reading {} bytes of {}", inner + len, path.display())
        })?;
        Ok((buf, inner))
    }

    /// A buffer over host memory the caller keeps, which the GPU reads and
    /// writes in place: VK_EXT_external_memory_host, where the device has it
    /// (`ptr` aligned to its import alignment, the page size here, and the
    /// memory up to the next multiple of it the caller's). Without it this
    /// fails, as before.
    ///
    /// # Safety
    ///
    /// As on Metal. In addition, the imported range must not alias the same
    /// underlying physical memory as another live buffer through a separate
    /// virtual mapping (e.g. a second `MAP_SHARED` mapping, including one
    /// created via `new_buffer_mapped`) when one is passed as a `readonly`
    /// input and the other as a writable output in the same dispatch,
    /// regardless of which buffer is the output.
    pub unsafe fn new_buffer_no_copy(
        &self,
        ptr: NonNull<c_void>,
        len: usize,
    ) -> Result<Buffer> {
        if self.dev.host_import.is_none() {
            bail!(
                "the Vulkan device has no buffers over host memory \
                 (VK_EXT_external_memory_host; the expert cache needs them)"
            );
        }
        // SAFETY: the caller keeps the memory, as on Metal.
        unsafe { self.dev.import_host(ptr, len, None) }
    }

    /// Vulkan physical device name reported by the driver.
    pub fn device_name(&self) -> String {
        // SAFETY: valid instance and physical device handles.
        let props = unsafe {
            self.dev.instance.get_physical_device_properties(self.dev.physical)
        };
        props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from("unknown"))
    }

    /// External memory and fence interop capabilities reported by this Vulkan
    /// device (`VK_EXT_external_memory_host`, `dma-buf`, `SYNC_FILE` / `OPAQUE_FD`).
    pub fn external_interop_caps(&self) -> ExternalInteropCaps {
        let (host_memory, host_alignment) = match &self.dev.host_import {
            Some(h) => (true, h.alignment),
            None => (false, 0),
        };
        let (ext_sem, sf_in, sf_out, of_in, of_out) = match &self.dev.ext_sem_fd {
            Some(s) => (
                true,
                s.sync_file_import,
                s.sync_file_export,
                s.opaque_fd_import,
                s.opaque_fd_export,
            ),
            None => (false, false, false, false, false),
        };
        ExternalInteropCaps {
            host_memory,
            host_alignment,
            dma_buf: self
                .dev
                .dma_buf
                .as_ref()
                .is_some_and(|d| d.importable && d.exportable),
            queue_family_foreign: self.dev.queue_family_foreign,
            external_semaphore_fd: ext_sem,
            sync_file_import: sf_in,
            sync_file_export: sf_out,
            opaque_fd_import: of_in,
            opaque_fd_export: of_out,
        }
    }

    /// Allocates a zero-initialized GPU buffer and exports its backing pages as
    /// a Linux `dma-buf` fd (`VK_KHR_external_memory_fd` +
    /// `VK_EXT_external_memory_dma_buf`).
    pub fn new_buffer_exportable_dma_buf(
        &self,
        len: usize,
    ) -> Result<(Buffer, OwnedFd)> {
        self.dev.new_buffer_exportable_dma_buf(len, true)
    }

    /// Imports an existing Linux `dma-buf` fd as a zero-copy GPU buffer (and
    /// best-effort CPU mapping when the fd is writable).
    pub fn import_dma_buf(&self, fd: OwnedFd, len: usize) -> Result<Buffer> {
        self.dev.import_dma_buf(fd, len, true)
    }

    /// Imports an existing Linux `dma-buf` fd as a device-addressable GPU
    /// buffer without calling `vkMapMemory` (avoids writable mmap attempts on
    /// read-only dma-bufs such as ANE output surfaces).
    pub fn import_dma_buf_device_only(
        &self,
        fd: OwnedFd,
        len: usize,
    ) -> Result<Buffer> {
        self.dev.import_dma_buf(fd, len, false)
    }

    /// Creates an external binary semaphore supporting `SYNC_FILE` fd
    /// import/export for zero-CPU-round-trip cross-device fencing.
    pub fn new_external_semaphore_sync_file(&self) -> Result<ExternalSemaphore> {
        ExternalSemaphore::new_sync_file(&self.dev)
    }

    /// Whether buffers can be kept resident ([`GpuBuffer::residency`]).
    pub fn can_keep_resident(&self) -> bool {
        self.dev.priority.is_some()
    }

    /// Whether the device supports the 16x16x16 products and the BF16
    /// register layout the matrix kernels use for their loads and stores.
    pub fn matrix_units(&self) -> bool {
        self.matrix_layout
    }

    /// Whether the device supports subgroup 16x16x16 unsaturated
    /// SINT8 x UINT8 -> SINT32 cooperative matrices (`iGeMM16x16x16`) with a
    /// verified `matmul.glsl` register layout.
    pub fn matrix16_int8(&self) -> bool {
        self.dev.matrix16_int8.load(Ordering::Relaxed)
    }

    /// Whether the device supports subgroup 8x8x8 BF16 -> F32 cooperative
    /// matrices (VK_KHR_cooperative_matrix + VK_KHR_shader_bfloat16).
    pub fn matrix8_bf16(&self) -> bool {
        self.dev.matrix8_bf16
    }

    /// Whether the device supports subgroup 8x8x8 FP16 -> F32 cooperative
    /// matrices (VK_KHR_cooperative_matrix + shaderFloat16).
    pub fn matrix8_f16(&self) -> bool {
        self.dev.matrix8_f16
    }

    /// Whether the device supports Vulkan 1.2 `shaderInt8` (`OpCapability Int8`).
    pub fn shader_int8(&self) -> bool {
        self.dev.shader_int8
    }

    /// Maximum 1D compute workgroup size supported by the device.
    pub fn max_workgroup_invocations(&self) -> usize {
        self.dev.max_workgroup_invocations
    }

    /// Maximum compute workgroup shared memory size supported by the device, in bytes.
    pub fn max_workgroup_shared_memory(&self) -> usize {
        self.dev.max_workgroup_shared_memory
    }

    /// Whether compute shaders support subgroup arithmetic and vote operations.
    pub fn subgroup_arithmetic_vote(&self) -> bool {
        self.dev.subgroup_arithmetic_vote
    }

    /// Whether the device offers, and the context enabled, the cooperative
    /// matrix operations on a matrix in registers of VK_NV_cooperative_matrix2
    /// (conversions between uses, reductions, per-element operations): the
    /// `_cm2` kernels need all three.
    pub fn cooperative_matrix_register_ops(&self) -> bool {
        self.dev.cooperative_matrix_register_ops
    }

    /// Whether the GPU is an Apple G13..G16 (M1..M4): the decode GEMVs of some
    /// types take kernels tuned for it (`LILY_G16_KERNELS=0` turns them off).
    pub fn g16(&self) -> bool {
        self.dev.g16
    }

    /// Whether the GPU prefers the smaller 32x64 cooperative-matrix prefill tile
    /// (`sgemm_*_m8_small`, 128 threads): true on Apple G13 (M1).
    pub fn prefer_small_m8(&self) -> bool {
        self.dev.prefer_small_m8
    }

    /// Whether kernel `name` was built into the crate (one that needs a
    /// shader extension the build's glslc lacks is left out).
    pub fn has_kernel(&self, name: &str) -> bool {
        KERNELS.iter().any(|(kernel, _)| *kernel == name)
    }

    pub fn new_buffer_with_bytes(&self, bytes: &[u8]) -> Result<Buffer> {
        let buf = self.new_buffer(bytes.len())?;
        // SAFETY: the buffer was just allocated with exactly `bytes.len()` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buf.contents().as_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        Ok(buf)
    }

    pub fn new_buffer_with_bytes_host(&self, bytes: &[u8]) -> Result<Buffer> {
        let buf = self.new_buffer_host_uninit(bytes.len())?;
        // SAFETY: the buffer was just allocated with exactly `bytes.len()` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buf.contents().as_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        Ok(buf)
    }

    /// Live buffers of this context's device.
    pub fn resident_allocations(&self) -> usize {
        self.dev.allocations.load(Ordering::Relaxed)
    }

    /// Starts a serial compute pass: dispatches execute in encode order (a
    /// barrier follows each one).
    pub fn begin(&self) -> Result<ComputePass<'_>> {
        self.begin_pass(false)
    }

    /// A compute pass whose dispatches may overlap; the caller owns every
    /// hazard via [`ComputePass::memory_barrier`] at dependency boundaries.
    pub fn begin_concurrent(&self) -> Result<ComputePass<'_>> {
        self.begin_pass(true)
    }

    /// How many passes this context has begun encoding: equal before and
    /// after means nothing was encoded in between, which is what keeps a
    /// pass encoded ahead ([`EncodedPass::detach`]) valid.
    pub fn passes_begun(&self) -> u64 {
        self.begun.get()
    }

    fn begin_pass(&self, concurrent: bool) -> Result<ComputePass<'_>> {
        self.begun.set(self.begun.get() + 1);
        let slot = self.pool.take()?;
        let trace = if trace::on() { trace::next_pass() } else { 0 };
        trace::event("begin", "", trace, 0, 0);
        Ok(ComputePass {
            ctx: self,
            program: RefCell::new(Vec::new()),
            open: RefCell::new(None),
            concurrent,
            done: RefCell::new(None),
            milestone: RefCell::new(None),
            label: Cell::new(profile::UNLABELED),
            short: Cell::new(false),
            slot: RefCell::new(slot),
            on_abandon: RefCell::new(AbandonHooks::default()),
            indirect_gate: RefCell::new(None),
            trace,
            trace_ns: Cell::new((0, 0)),
        })
    }

    /// A host/GPU synchronization point for [`ComputePass::wait_event`].
    pub fn new_shared_event(&self) -> Result<SharedEvent> {
        Ok(SharedEvent::new())
    }

    /// As [`Self::new_shared_event`]: no wait can be released early here
    /// (the submitter holds the work behind a wait until the host's signal),
    /// so there is nothing to watch.
    pub fn new_watched_event(&self) -> Result<SharedEvent> {
        Ok(SharedEvent::new())
    }

    /// 10, the family of the GPUs whose matrix units the kernels are written
    /// for: the device was checked for them when the context was made.
    pub fn apple_gpu_family(&self) -> i64 {
        10
    }

    /// Whether this device is a discrete GPU with a separate host-visible
    /// system RAM heap that shaders can read over PCIe alongside VRAM.
    pub fn has_host_spill_memory(&self) -> bool {
        self.dev.host_memory_type.is_some()
    }

    /// Available budget of the primary `DEVICE_LOCAL` VRAM heap in bytes.
    pub fn vram_working_set(&self) -> usize {
        self.dev.vram_budget_bytes as usize
    }

    /// Available budget of the separate host-visible system RAM heap in bytes
    /// (0 on unified-memory GPUs).
    pub fn host_spill_working_set(&self) -> usize {
        self.dev.host_heap_bytes as usize
    }

    /// How much this process may keep accessible to the GPU: on unified memory,
    /// the driver's heap; on discrete GPUs with a separate host-visible system
    /// RAM heap, the combined VRAM + host-visible RAM working set.
    pub fn recommended_working_set(&self) -> usize {
        if self.dev.host_memory_type.is_some() {
            self.dev.vram_budget_bytes.saturating_add(self.dev.host_heap_bytes) as usize
        } else {
            self.dev.heap_bytes as usize
        }
    }

    /// The driver's estimate of how much of the heap this process can
    /// allocate now, what it holds included (VK_EXT_memory_budget
    /// `heapBudget`), or `None` without the extension. Unlike the heap size it
    /// follows free memory and the driver's own admission limit: Borealis
    /// never reports more than it lets the process allocate.
    pub fn heap_budget(&self) -> Option<u64> {
        if !self.dev.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: the instance and physical device live as long as `dev`, and
        // the device reports VK_EXT_memory_budget, so the chained structure is
        // one it fills in.
        unsafe {
            self.dev.instance.get_physical_device_memory_properties2(
                self.dev.physical,
                &mut properties,
            );
        }
        let index = self.dev.heap_index as usize;
        budget.heap_budget.get(index).copied().filter(|&b| b > 0)
    }

    /// Whether the device can page device memory out
    /// (VK_EXT_pageable_device_local_memory). Borealis exposes it only when
    /// the `aurora` kernel gives it residency control, which the kernel does
    /// only for GPUs whose VMs have idle reclaim (G17): on those, the kernel's
    /// per-client unreclaimable limit does not bound device memory
    /// (`qwen4exp::weights::share_spares_device_memory`).
    pub fn pages_device_memory(&self) -> bool {
        self.dev.pageable_memory
    }

    /// Bytes currently allocated on the device by this process (VRAM + host-visible).

    pub fn current_allocated(&self) -> usize {
        self.dev.allocated.load(Ordering::Relaxed)
    }

    /// Bytes currently allocated in `DEVICE_LOCAL` VRAM (equals
    /// [`Self::current_allocated`] on unified-memory GPUs).
    pub fn vram_allocated(&self) -> usize {
        self.dev.vram_allocated.load(Ordering::Relaxed)
    }

    /// Bytes currently allocated in the separate host-visible system RAM heap
    /// (0 on unified-memory GPUs).
    pub fn host_allocated(&self) -> usize {
        self.dev.host_allocated.load(Ordering::Relaxed)
    }

    /// The first GPU error on this context, if any; permanent, as on Metal.
    pub fn fault(&self) -> Option<String> {
        self.fault.message()
    }

    /// Records a fault as if the GPU had reported `message`.
    pub fn inject_fault(&self, message: &str) {
        self.fault.record(message.to_owned());
    }

    /// Metal's return from idle; nothing to start here.
    pub fn wake(&self) -> Result<()> {
        self.fault.check()
    }

    /// Copies byte ranges between buffers on the GPU and waits.
    pub fn blit_copy(&self, copies: &[BlitCopy<'_>]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let pass = self.begin()?;
        for copy in copies {
            ensure!(
                copy.src_offset + copy.len <= copy.src.byte_len()
                    && copy.dst_offset + copy.len <= copy.dst.byte_len(),
                "blit copy out of range"
            );
            if copy.len == 0 {
                continue;
            }
            let (src, src_base) = copy.src.binding();
            let (dst, dst_base) = copy.dst.binding();
            pass.copy_buffer(
                src,
                src_base + copy.src_offset,
                dst,
                dst_base + copy.dst_offset,
                copy.len,
            )?;
        }
        pass.commit_wait()
    }

    /// Hands a pass's program to the submitter and returns the fence value
    /// its end raises.
    fn submit(
        &self,
        items: Vec<Item>,
        on_abandon: AbandonHooks,
        feedback: &Arc<Feedback>,
        label: &'static str,
        pass: u64,
    ) -> Result<u64> {
        self.fault.check()?;
        let fence_value = self.fence_value.fetch_add(1, Ordering::AcqRel) + 1;
        trace::event("commit", label, pass, fence_value, 0);
        self.work
            .as_ref()
            .ok_or_else(|| anyhow!("the context is shutting down"))?
            .send(Submission {
                items,
                pass,
                fence_value,
                feedback: feedback.clone(),
                on_abandon,
                profile: self.profile.then_some(label),
            })
            .map_err(|_| anyhow!("the submitter thread is gone"))?;
        self.pool.clean();
        Ok(fence_value)
    }

    /// Blocks until the watcher reaches `value` (so the submitter has finished
    /// issuing work for this pass and the watcher has confirmed completion of
    /// every accepted submission up through it, or marked `queue_unconfirmed`),
    /// then reports any context fault.
    fn wait_fence(&self, value: u64) -> Result<()> {
        while !self.fence.wait_until(value, 1000) {}
        trace::event("woke", "", 0, value, 0);
        self.fault.check()
    }
}

/// An open [`MetalContext::record_buffers`]; dropping it without
/// [`Self::finish`] (an error path) ends the recording and forgets it.
pub struct BufferRecording<'a> {
    ctx: &'a MetalContext,
}

impl BufferRecording<'_> {
    /// Ends the recording and returns the recorded buffers still alive.
    pub fn finish(self) -> Vec<Buffer> {
        let recorded = self.ctx.recorded.borrow_mut().take().unwrap_or_default();
        recorded.iter().filter_map(Weak::upgrade).collect()
    }
}

impl Drop for BufferRecording<'_> {
    fn drop(&mut self) {
        self.ctx.recorded.borrow_mut().take();
    }
}

/// Command pools with their arenas, recycled across passes. A pool given
/// back is reset before its next use, and where possible while the GPU has
/// work ([`Self::clean`]): resetting the pool of a pass takes the driver
/// 0.1 to 0.3 ms, which right after a pass's wait is time the GPU idles
/// when the host's next commit is what it waits for (2026-11-11).
struct Pool {
    dev: Arc<Dev>,
    free: RefCell<Vec<SlotInner>>,
    /// Given back, not yet reset.
    used: RefCell<Vec<SlotInner>>,
}

impl Pool {
    fn take(self: &Rc<Self>) -> Result<Slot> {
        if self.free.borrow().is_empty() {
            self.clean();
        }
        let recycled = self.free.borrow_mut().pop();
        let inner = match recycled {
            Some(inner) => inner,
            None => {
                // SAFETY: a valid device.
                let pool = unsafe {
                    self.dev.device.create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(self.dev.queue_family),
                        None,
                    )
                }?;
                SlotInner {
                    dev: self.dev.clone(),
                    pool,
                    cmds: Vec::new(),
                    used: 0,
                    arena: Arena::default(),
                }
            }
        };
        Ok(Slot { inner: Some(inner), pool: self.clone() })
    }

    fn recycle(&self, inner: SlotInner) {
        self.used.borrow_mut().push(inner);
    }

    /// Resets the pools given back since the last call. Called after a
    /// commit, when the GPU has that pass to run.
    fn clean(&self) {
        let used = std::mem::take(&mut *self.used.borrow_mut());
        for mut inner in used {
            // SAFETY: the pass that used the pool's command buffers completed
            // (or never submitted them).
            if unsafe {
                inner
                    .dev
                    .device
                    .reset_command_pool(inner.pool, vk::CommandPoolResetFlags::empty())
            }
            .is_ok()
            {
                inner.used = 0;
                inner.arena.reset();
                self.free.borrow_mut().push(inner);
            }
        }
    }
}

struct SlotInner {
    dev: Arc<Dev>,
    pool: vk::CommandPool,
    /// Every command buffer of the pool; the first `used` are this pass's.
    cmds: Vec<vk::CommandBuffer>,
    used: usize,
    arena: Arena,
}

impl SlotInner {
    /// A command buffer in the recording state.
    fn begin(&mut self) -> Result<vk::CommandBuffer> {
        if self.used == self.cmds.len() {
            // SAFETY: a valid pool.
            let more = unsafe {
                self.dev.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(8),
                )
            }?;
            self.cmds.extend(more);
        }
        let cmd = self.cmds[self.used];
        self.used += 1;
        // SAFETY: the command buffer is in the initial state.
        unsafe {
            self.dev.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }?;
        Ok(cmd)
    }
}

impl Drop for SlotInner {
    fn drop(&mut self) {
        if self.dev.queue_unconfirmed.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: dropped with its pool (or after a fault, when nothing is
        // submitted any more).
        unsafe { self.dev.device.destroy_command_pool(self.pool, None) };
    }
}

struct Slot {
    inner: Option<SlotInner>,
    pool: Rc<Pool>,
}

impl Slot {
    fn get(&mut self) -> &mut SlotInner {
        self.inner.as_mut().expect("slot in use")
    }

    /// Gives the slot up without recycling it: after a fault its command
    /// buffers may still be on the queue.
    fn abandon(mut self) {
        if let Some(inner) = self.inner.take() {
            std::mem::forget(inner);
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            self.pool.recycle(inner);
        }
    }
}

#[derive(Default)]
struct Arena {
    chunks: Vec<Buffer>,
    chunk: usize,
    cursor: usize,
}

impl Arena {
    fn reset(&mut self) {
        self.chunk = 0;
        self.cursor = 0;
    }

    /// Copies `bytes` into the arena and returns their GPU address.
    fn push(&mut self, dev: &Arc<Dev>, bytes: &[u8]) -> Result<u64> {
        let len = bytes.len().max(1);
        loop {
            if let Some(chunk) = self.chunks.get(self.chunk) {
                let start = self.cursor.next_multiple_of(PARAM_ALIGN);
                if start + len <= chunk.length() {
                    // SAFETY: the range lies inside the chunk.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            chunk.contents().as_ptr().cast::<u8>().add(start),
                            bytes.len(),
                        );
                    }
                    self.cursor = start + len;
                    return Ok(chunk.address() + start as u64);
                }
                self.chunk += 1;
                self.cursor = 0;
                continue;
            }
            let size =
                ARENA_CHUNK.max(len.next_power_of_two()) << self.chunks.len().min(8);
            let chunk = dev.new_buffer(size, false)?;
            self.chunks.push(chunk);
        }
    }
}

/// The command buffer being encoded.
struct OpenSegment {
    cmd: vk::CommandBuffer,
    dispatches: usize,
    bound: vk::Pipeline,
    kernel: &'static str,
    /// Its slot in the trace ([`NO_SLOT`] without).
    slot: u32,
}

/// Callbacks run if an uncommitted pass is dropped or fails to submit,
/// disarmed once the GPU queue accepts the pass.
#[derive(Default)]
struct AbandonHooks(Vec<Box<dyn FnOnce() + Send>>);

impl AbandonHooks {
    fn push(&mut self, f: impl FnOnce() + Send + 'static) {
        self.0.push(Box::new(f));
    }

    fn disarm(mut self) {
        self.0.clear();
    }
}

impl Drop for AbandonHooks {
    fn drop(&mut self) {
        for f in self.0.drain(..) {
            f();
        }
    }
}

struct IndirectGate {
    buf: vk::Buffer,
    offset: usize,
    cap: usize,
    specs: Vec<[u32; 3]>,
}

/// A batch of GPU work.
pub struct ComputePass<'a> {
    ctx: &'a MetalContext,
    /// Closed command buffers and the queue operations between them.
    program: RefCell<Vec<Item>>,
    open: RefCell<Option<OpenSegment>>,
    concurrent: bool,
    /// The event and value [`Self::signal_done`] encoded, if any.
    done: RefCell<Option<(SharedEvent, u64)>>,
    /// The last host-signalled wait of the pass ([`Self::set_milestone`]).
    milestone: RefCell<Option<(SharedEvent, u64)>>,
    label: Cell<&'static str>,
    /// Whether the pass goes to the queue as one command buffer per part
    /// ([`Self::set_short`]).
    short: Cell<bool>,
    slot: RefCell<Slot>,
    on_abandon: RefCell<AbandonHooks>,
    /// Optional scoped indirect-dispatch gate: redirects every subsequent
    /// [`Self::dispatch_with`] to `vkCmdDispatchIndirect` at consecutive
    /// 12-byte slots of `buf` and records each dispatch's `(gx, gy, gz)` for
    /// the caller to write into the gate spec table before commit.
    indirect_gate: RefCell<Option<IndirectGate>>,
    /// The pass's number in the trace, and the nanoseconds its encoding
    /// spent in the driver's recording calls and in `dispatch_with`.
    trace: u64,
    trace_ns: Cell<(u64, u64)>,
}

impl Drop for ComputePass<'_> {
    fn drop(&mut self) {
        // An error path leaves a segment open: end it so the pool can be
        // reset. Nothing is committed.
        if let Some(seg) = self.open.borrow_mut().take() {
            // SAFETY: the command buffer is recording.
            let _ = unsafe { self.ctx.dev.device.end_command_buffer(seg.cmd) };
        }
    }
}

/// One inline kernel argument (a `constant T&` in MSL) of a dispatch.
#[derive(Clone, Copy)]
pub enum Param<'p> {
    /// A host constant, copied into the pass's params arena.
    Bytes(&'p [u8]),
    /// A host `uint` constant.
    U32(u32),
    /// A host `float` constant.
    F32(f32),
    /// The word at this byte offset of a buffer, read by the GPU when the
    /// dispatch runs (so a kernel earlier in the pass may set it).
    Gpu(&'p GpuBuffer, usize),
}

/// How to map work items onto the GPU for one dispatch.
#[derive(Clone, Copy)]
pub enum Grid {
    /// Exactly this many threads: Vulkan dispatches whole threadgroups, so
    /// the shader leaves the threads outside the grid idle (`common.glsl`,
    /// `LILY_THREAD_IN_GRID`).
    Threads { grid: (usize, usize, usize), threadgroup: (usize, usize, usize) },
    /// An exact threadgroup count.
    Threadgroups { groups: (usize, usize, usize), threadgroup: (usize, usize, usize) },
}

fn barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let stages =
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    let barriers = [vk::MemoryBarrier::default()
        .src_access_mask(
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
        )
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
        )];
    // SAFETY: the command buffer is recording.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            stages,
            stages,
            vk::DependencyFlags::empty(),
            &barriers,
            &[],
            &[],
        )
    };
}

fn barrier_indirect(device: &ash::Device, cmd: vk::CommandBuffer) {
    let src_stages =
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
    let dst_stages = src_stages | vk::PipelineStageFlags::DRAW_INDIRECT;
    let barriers = [vk::MemoryBarrier::default()
        .src_access_mask(
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
        )
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE
                | vk::AccessFlags::INDIRECT_COMMAND_READ,
        )];
    // SAFETY: the command buffer is recording.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stages,
            dst_stages,
            vk::DependencyFlags::empty(),
            &barriers,
            &[],
            &[],
        )
    };
}

impl<'a> ComputePass<'a> {
    /// Runs `f` on the open command buffer, opening one first if none is.
    fn with_cmd<R>(
        &self,
        f: impl FnOnce(&ash::Device, &mut OpenSegment, &mut SlotInner) -> Result<R>,
    ) -> Result<R> {
        let mut open = self.open.borrow_mut();
        let mut slot = self.slot.borrow_mut();
        let inner = slot.get();
        if open.is_none() {
            let cmd = inner.begin()?;
            if let Some(stamps) = &self.ctx.stamps {
                // SAFETY: the command buffer is recording.
                unsafe {
                    self.ctx.dev.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        stamps.pool,
                        0,
                    )
                };
            }
            let mut slot = NO_SLOT;
            if trace::on() && !self.ctx.profile {
                slot = self.ctx.trace_slot.get();
                self.ctx.trace_slot.set(slot.wrapping_add(1) % (NO_SLOT - 1));
                trace::event("open", "", self.trace, u64::from(slot), 0);
            }
            if let Some(stamps) = &self.ctx.trace_stamps {
                // The first of the pass, or of its part behind a wait or a
                // signal.
                let first =
                    !matches!(self.program.borrow().last(), Some(Item::Cmd(..)));
                if trace::stamp_all() || first {
                    // SAFETY: the command buffer is recording.
                    unsafe {
                        self.ctx.dev.device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            stamps.pool,
                            TraceStamps::query(slot),
                        )
                    };
                }
            }
            *open = Some(OpenSegment {
                cmd,
                dispatches: 0,
                bound: vk::Pipeline::null(),
                kernel: "(no dispatch)",
                slot,
            });
        }
        f(&self.ctx.dev.device, open.as_mut().expect("segment open"), inner)
    }

    /// Closes the open command buffer (if any) into the program; `last`
    /// when the pass, or its part before a wait or a signal, ends with it.
    fn close_segment(&self, last: bool) -> Result<()> {
        if let Some(seg) = self.open.borrow_mut().take() {
            // SAFETY: the command buffer is recording.
            unsafe {
                if let Some(stamps) = &self.ctx.stamps {
                    self.ctx.dev.device.cmd_write_timestamp(
                        seg.cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        stamps.pool,
                        1,
                    );
                }
                if let Some(stamps) = &self.ctx.trace_stamps
                    && (last || trace::stamp_all())
                {
                    self.ctx.dev.device.cmd_write_timestamp(
                        seg.cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        stamps.pool,
                        TraceStamps::query(seg.slot) + 1,
                    );
                }
                self.ctx.dev.device.end_command_buffer(seg.cmd)
            }?;
            if seg.slot != NO_SLOT {
                trace::event(
                    "close",
                    "",
                    self.trace,
                    u64::from(seg.slot),
                    seg.dispatches as u64,
                );
            }
            self.program.borrow_mut().push(Item::Cmd(seg.cmd, seg.kernel, seg.slot));
        }
        Ok(())
    }

    /// Closes the command buffer once it holds a batch (in profile mode,
    /// one dispatch).
    fn close_full_segment(&self) -> Result<()> {
        let limit = if self.ctx.profile {
            1
        } else if self.short.get() {
            usize::MAX
        } else if self.concurrent {
            self.ctx.batch.1
        } else {
            self.ctx.batch.0
        };
        let full =
            self.open.borrow().as_ref().is_some_and(|seg| seg.dispatches >= limit);
        if full { self.close_segment(false) } else { Ok(()) }
    }

    /// Says that the pass as a whole runs for milliseconds, far inside the
    /// time the kernel driver gives a job: it then goes to the queue as one
    /// command buffer (one per part between its waits and signals), not in
    /// batches. Between two command buffers of a pass the GPU pauses for 0.8
    /// to 2 ms about once in ten passes, with both already queued, and every
    /// one costs a submission and a completion; as one job each, the verify
    /// and the draft pass of a speculative step together run 0.87 ms
    /// shorter (24.1 against 25.0 ms per step, three runs each, 2026-11-11).
    /// Not for a pass whose dispatches can take milliseconds each (prefill).
    pub fn set_short(&self) {
        self.short.set(true);
    }

    /// Names the pass in the per-kernel profile ([`profile`]).
    pub fn set_label(&self, label: &'static str) {
        self.label.set(label);
    }

    /// Starts an indirect-dispatch gated region backed by `cap` consecutive
    /// 3-word `[gx, gy, gz]` command slots at `indirect`. Every subsequent
    /// [`Self::dispatch_with`] / [`Self::dispatch_at`] emits
    /// `vkCmdDispatchIndirect` from the next slot and records its host grid
    /// triple, returned by [`Self::end_indirect_gate`].
    pub fn begin_indirect_gate(
        &self,
        indirect: (&GpuBuffer, usize),
        cap: usize,
    ) -> Result<()> {
        ensure!(
            self.indirect_gate.borrow().is_none(),
            "nested indirect gate region"
        );
        ensure!(
            indirect.1.is_multiple_of(4) && indirect.1 + cap * 12 <= indirect.0.length(),
            "indirect gate buffer too small for {cap} slots at byte {} (len {})",
            indirect.1,
            indirect.0.length()
        );
        *self.indirect_gate.borrow_mut() = Some(IndirectGate {
            buf: indirect.0.buffer,
            offset: indirect.1,
            cap,
            specs: Vec::with_capacity(cap.min(64)),
        });
        Ok(())
    }

    /// Ends the active indirect-dispatch gated region and returns the recorded
    /// `[gx, gy, gz]` triples in dispatch order.
    pub fn end_indirect_gate(&self) -> Vec<[u32; 3]> {
        self.indirect_gate.borrow_mut().take().map_or_else(Vec::new, |g| g.specs)
    }

    /// Encodes one kernel dispatch with a byte offset per buffer binding.
    /// Every param is a host constant; see [`Self::dispatch_with`].
    pub fn dispatch_at(
        &self,
        kernel: &Kernel,
        buffers: &[(&GpuBuffer, usize)],
        params: &[&[u8]],
        grid: Grid,
    ) -> Result<()> {
        ensure!(
            params.len() <= MAX_KERNEL_PARAMS,
            "{} kernel params exceeds MAX_KERNEL_PARAMS ({MAX_KERNEL_PARAMS})",
            params.len()
        );
        let mut args = [Param::U32(0); MAX_KERNEL_PARAMS];
        for (arg, bytes) in args.iter_mut().zip(params) {
            *arg = Param::Bytes(bytes);
        }
        self.dispatch_with(kernel, buffers, &args[..params.len()], grid)
    }

    /// Like [`Self::dispatch_at`], with each param either a host constant or
    /// the address of a word in a buffer, read when the dispatch runs.
    /// Params bind at indices `buffers.len()..`.
    pub fn dispatch_with(
        &self,
        kernel: &Kernel,
        buffers: &[(&GpuBuffer, usize)],
        params: &[Param<'_>],
        grid: Grid,
    ) -> Result<()> {
        ensure!(
            params.len() <= MAX_KERNEL_PARAMS,
            "{} kernel params exceeds MAX_KERNEL_PARAMS ({MAX_KERNEL_PARAMS})",
            params.len()
        );
        ensure!(
            buffers.len() + params.len() <= MAX_BUFFER_BINDINGS,
            "{} buffer bindings exceeds the limit of {MAX_BUFFER_BINDINGS}",
            buffers.len() + params.len()
        );
        let (threads, groups, local) = match grid {
            Grid::Threads { grid, threadgroup } => (
                grid,
                (
                    grid.0.div_ceil(threadgroup.0),
                    grid.1.div_ceil(threadgroup.1),
                    grid.2.div_ceil(threadgroup.2),
                ),
                threadgroup,
            ),
            Grid::Threadgroups { groups, threadgroup } => (
                (
                    groups.0 * threadgroup.0,
                    groups.1 * threadgroup.1,
                    groups.2 * threadgroup.2,
                ),
                groups,
                threadgroup,
            ),
        };
        let local = [local.0 as u32, local.1 as u32, local.2 as u32];
        let tracing = trace::on();
        let started = tracing.then(Instant::now);
        let (pipeline, built_ns) = self.ctx.dev.pipeline_cached(kernel.name, local)?;
        if let Some(ns) = built_ns {
            self.ctx.built.fetch_add(1, Ordering::Relaxed);
            self.ctx.build_nanos.fetch_add(ns, Ordering::Relaxed);
        }
        let serial = !self.concurrent;
        let dev = &self.ctx.dev;
        self.with_cmd(|device, seg, inner| {
            let mut table = [0u64; MAX_BUFFER_BINDINGS];
            for (slot, (buf, offset)) in table.iter_mut().zip(buffers) {
                *slot = buf.address() + *offset as u64;
            }
            for (i, param) in params.iter().enumerate() {
                let at = buffers.len() + i;
                table[at] = match param {
                    Param::Bytes(bytes) => {
                        ensure!(!bytes.is_empty(), "empty kernel param");
                        inner.arena.push(dev, bytes)?
                    }
                    Param::U32(v) => inner.arena.push(dev, &v.to_ne_bytes())?,
                    Param::F32(v) => inner.arena.push(dev, &v.to_ne_bytes())?,
                    Param::Gpu(buf, offset) => {
                        ensure!(
                            offset.is_multiple_of(4) && *offset + 4 <= buf.length(),
                            "GPU param at byte {offset} is not a word of its buffer"
                        );
                        buf.address() + *offset as u64
                    }
                };
            }
            let bound = buffers.len() + params.len();
            let mut push = [0u8; PUSH_BYTES as usize];
            push[0..4].copy_from_slice(&(threads.0 as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(threads.1 as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&(threads.2 as u32).to_ne_bytes());
            // push[12..16], `by_value` in common.glsl, stays zero.
            push[PUSH_HEADER..PUSH_HEADER + 8 * bound]
                .copy_from_slice(bytemuck::cast_slice(&table[..bound]));
            let push = &push[..PUSH_HEADER + 8 * bound];
            let gate_slot = {
                let mut gate_opt = self.indirect_gate.borrow_mut();
                if let Some(gate) = gate_opt.as_mut() {
                    ensure!(
                        gate.specs.len() < gate.cap,
                        "indirect gate exceeded {} slots",
                        gate.cap
                    );
                    let slot = gate.specs.len();
                    gate.specs.push([
                        groups.0 as u32,
                        groups.1 as u32,
                        groups.2 as u32,
                    ]);
                    Some((gate.buf, (gate.offset + slot * 12) as u64))
                } else {
                    None
                }
            };
            let recording = tracing.then(Instant::now);
            // SAFETY: the command buffer is recording; the pipeline and its
            // layout are the device's.
            unsafe {
                if seg.bound != pipeline {
                    device.cmd_bind_pipeline(
                        seg.cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline,
                    );
                    seg.bound = pipeline;
                }
                device.cmd_push_constants(
                    seg.cmd,
                    dev.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
                if let Some((ind_buf, ind_off)) = gate_slot {
                    device.cmd_dispatch_indirect(seg.cmd, ind_buf, ind_off);
                } else {
                    device.cmd_dispatch(
                        seg.cmd,
                        groups.0 as u32,
                        groups.1 as u32,
                        groups.2 as u32,
                    );
                }
            }
            if serial {
                barrier(device, seg.cmd);
            }
            if let Some(recording) = recording {
                let (driver, whole) = self.trace_ns.get();
                self.trace_ns
                    .set((driver + recording.elapsed().as_nanos() as u64, whole));
            }
            seg.dispatches += 1;
            seg.kernel = kernel.name;
            Ok(())
        })?;
        if let Some(s) = started {
            let (driver, whole) = self.trace_ns.get();
            self.trace_ns.set((driver, whole + s.elapsed().as_nanos() as u64));
        }
        self.close_full_segment()
    }

    /// Encodes an indirect compute dispatch (`vkCmdDispatchIndirect`) whose
    /// workgroup counts `(x, y, z)` live as three `u32`s at `indirect.1` bytes
    /// in `indirect.0`. `fallback_groups` is unused on Vulkan.
    pub fn dispatch_indirect_at(
        &self,
        kernel: &Kernel,
        buffers: &[(&GpuBuffer, usize)],
        params: &[&[u8]],
        indirect: (&GpuBuffer, usize),
        _fallback_groups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        ensure!(
            params.len() <= MAX_KERNEL_PARAMS,
            "{} kernel params exceeds MAX_KERNEL_PARAMS ({MAX_KERNEL_PARAMS})",
            params.len()
        );
        ensure!(
            buffers.len() + params.len() <= MAX_BUFFER_BINDINGS,
            "{} buffer bindings exceeds the limit of {MAX_BUFFER_BINDINGS}",
            buffers.len() + params.len()
        );
        ensure!(
            indirect.1.is_multiple_of(4) && indirect.1 + 12 <= indirect.0.length(),
            "indirect dispatch args at byte {} out of bounds (len {})",
            indirect.1,
            indirect.0.length()
        );
        let local = [threadgroup.0 as u32, threadgroup.1 as u32, threadgroup.2 as u32];
        let tracing = trace::on();
        let started = tracing.then(Instant::now);
        let (pipeline, built_ns) = self.ctx.dev.pipeline_cached(kernel.name, local)?;
        if let Some(ns) = built_ns {
            self.ctx.built.fetch_add(1, Ordering::Relaxed);
            self.ctx.build_nanos.fetch_add(ns, Ordering::Relaxed);
        }
        let serial = !self.concurrent;
        let dev = &self.ctx.dev;
        self.with_cmd(|device, seg, inner| {
            let mut table = [0u64; MAX_BUFFER_BINDINGS];
            for (slot, (buf, offset)) in table.iter_mut().zip(buffers) {
                *slot = buf.address() + *offset as u64;
            }
            for (i, bytes) in params.iter().enumerate() {
                ensure!(!bytes.is_empty(), "empty kernel param");
                table[buffers.len() + i] = inner.arena.push(dev, bytes)?;
            }
            let bound = buffers.len() + params.len();
            let mut push = [0u8; PUSH_BYTES as usize];
            push[PUSH_HEADER..PUSH_HEADER + 8 * bound]
                .copy_from_slice(bytemuck::cast_slice(&table[..bound]));
            let push = &push[..PUSH_HEADER + 8 * bound];
            let recording = tracing.then(Instant::now);
            // SAFETY: the command buffer is recording; the pipeline, layout,
            // and indirect buffer (allocated with INDIRECT_BUFFER) are valid.
            unsafe {
                if seg.bound != pipeline {
                    device.cmd_bind_pipeline(
                        seg.cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline,
                    );
                    seg.bound = pipeline;
                }
                device.cmd_push_constants(
                    seg.cmd,
                    dev.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
                device.cmd_dispatch_indirect(
                    seg.cmd,
                    indirect.0.buffer,
                    indirect.1 as u64,
                );
            }
            if serial {
                barrier(device, seg.cmd);
            }
            if let Some(recording) = recording {
                let (driver, whole) = self.trace_ns.get();
                self.trace_ns
                    .set((driver + recording.elapsed().as_nanos() as u64, whole));
            }
            seg.dispatches += 1;
            seg.kernel = kernel.name;
            Ok(())
        })?;
        if let Some(s) = started {
            let (driver, whole) = self.trace_ns.get();
            self.trace_ns.set((driver, whole + s.elapsed().as_nanos() as u64));
        }
        self.close_full_segment()
    }

    /// Copies `len` bytes between buffers (any alignment), ordered like a
    /// dispatch of this pass.
    pub fn copy_buffer(
        &self,
        src: &GpuBuffer,
        src_offset: usize,
        dst: &GpuBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        let serial = !self.concurrent;
        self.with_cmd(|device, seg, _inner| {
            let regions = [vk::BufferCopy::default()
                .src_offset(src_offset as u64)
                .dst_offset(dst_offset as u64)
                .size(len as u64)];
            // SAFETY: ranges validated by the caller against the buffer sizes.
            unsafe {
                device.cmd_copy_buffer(seg.cmd, src.buffer, dst.buffer, &regions)
            };
            if serial {
                barrier(device, seg.cmd);
            }
            seg.dispatches += 1;
            seg.kernel = "copy_buffer";
            Ok(())
        })?;
        self.close_full_segment()
    }

    /// Orders one dependency level before the next on a concurrent pass.
    pub fn level_barrier(&self, _written: &[&Tensor]) -> Result<()> {
        profile::count_level();
        self.memory_barrier()
    }

    /// Holds everything encoded after this point until the host has
    /// signalled `event` to at least `value`; everything encoded before
    /// completes first. The pass can then be committed before the inputs
    /// read after this point exist. The event must be signalled by another
    /// thread, or after the commit.
    pub fn wait_event(&self, event: &SharedEvent, value: u64) -> Result<()> {
        self.close_segment(true)?;
        self.program.borrow_mut().push(Item::Wait(event.clone(), value));
        Ok(())
    }

    /// Raises `event` to `value` once everything encoded before this point
    /// has completed.
    pub fn signal_event(&self, event: &SharedEvent, value: u64) -> Result<()> {
        self.close_segment(true)?;
        self.program.borrow_mut().push(Item::Signal(event.clone(), value));
        Ok(())
    }

    /// Waits on an external Vulkan binary semaphore (`SYNC_FILE` / `OPAQUE_FD`)
    /// directly in the next `vkQueueSubmit` (in-kernel `drm_sched` wait, no
    /// userspace stall).
    pub fn wait_external_semaphore(&self, sem: &ExternalSemaphore) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&sem.inner.dev, &self.ctx.dev),
            "ExternalSemaphore belongs to a different Vulkan device"
        );
        self.close_segment(true)?;
        self.program.borrow_mut().push(Item::WaitExternal(sem.clone()));
        Ok(())
    }

    /// Signals an external Vulkan binary semaphore directly on completion of
    /// the preceding command buffer inside `vkQueueSubmit`.
    pub fn signal_external_semaphore(&self, sem: &ExternalSemaphore) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&sem.inner.dev, &self.ctx.dev),
            "ExternalSemaphore belongs to a different Vulkan device"
        );
        self.close_segment(true)?;
        self.program.borrow_mut().push(Item::SignalExternal(sem.clone()));
        Ok(())
    }

    /// Releases an external `dma-buf` buffer from the Vulkan compute queue to
    /// `VK_QUEUE_FAMILY_FOREIGN_EXT` so a separate device/driver (e.g.
    /// `accel/ane`) observes prior GPU writes / completed reads once the
    /// accompanying semaphore signals.
    pub fn external_buffer_release(&self, buf: &GpuBuffer) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&buf.dev, &self.ctx.dev),
            "external buffer belongs to a different Vulkan device"
        );
        ensure!(
            self.ctx.dev.queue_family_foreign,
            "the Vulkan device lacks VK_EXT_queue_family_foreign"
        );
        let qf = self.ctx.dev.queue_family;
        self.with_cmd(|device, seg, _| {
            let barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::empty())
                .src_queue_family_index(qf)
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .buffer(buf.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: valid recording command buffer and buffer belonging to this device.
            unsafe {
                device.cmd_pipeline_barrier(
                    seg.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barriers,
                    &[],
                );
            }
            Ok(())
        })
    }

    /// Acquires an external `dma-buf` buffer from `VK_QUEUE_FAMILY_FOREIGN_EXT`
    /// onto the Vulkan compute queue after waiting on an external semaphore so
    /// GPU shaders/transfers observe writes from a separate device/driver and
    /// reclaim ownership of buffers previously released to it.
    pub fn external_buffer_acquire(&self, buf: &GpuBuffer) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&buf.dev, &self.ctx.dev),
            "external buffer belongs to a different Vulkan device"
        );
        ensure!(
            self.ctx.dev.queue_family_foreign,
            "the Vulkan device lacks VK_EXT_queue_family_foreign"
        );
        let qf = self.ctx.dev.queue_family;
        self.with_cmd(|device, seg, _| {
            let barriers = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                )
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(qf)
                .buffer(buf.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: valid recording command buffer and buffer belonging to this device.
            unsafe {
                device.cmd_pipeline_barrier(
                    seg.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barriers,
                    &[],
                );
            }
            Ok(())
        })
    }

    /// Orders all prior dispatches' buffer writes before both subsequent
    /// compute reads and indirect dispatch command reads (`vkCmdDispatchIndirect`).
    pub fn memory_barrier_indirect(&self) -> Result<()> {
        if self.concurrent && !self.ctx.profile {
            let open = self.open.borrow();
            if let Some(seg) = open.as_ref() {
                let recording = trace::on().then(Instant::now);
                barrier_indirect(&self.ctx.dev.device, seg.cmd);
                if let Some(recording) = recording {
                    let (driver, whole) = self.trace_ns.get();
                    self.trace_ns
                        .set((driver + recording.elapsed().as_nanos() as u64, whole));
                }
            }
        }
        Ok(())
    }

    /// Orders all prior dispatches' buffer writes before every subsequent
    /// dispatch: the dependency-level boundary of a concurrent pass. Serial
    /// passes already order every dispatch.
    pub fn memory_barrier(&self) -> Result<()> {
        if self.concurrent && !self.ctx.profile {
            let open = self.open.borrow();
            if let Some(seg) = open.as_ref() {
                let recording = trace::on().then(Instant::now);
                barrier(&self.ctx.dev.device, seg.cmd);
                if let Some(recording) = recording {
                    let (driver, whole) = self.trace_ns.get();
                    self.trace_ns
                        .set((driver + recording.elapsed().as_nanos() as u64, whole));
                }
            }
        }
        Ok(())
    }

    /// Ends encoding and submits without blocking; pair with
    /// [`PendingPass::wait`].
    pub fn commit(self) -> Result<PendingPass<'a>> {
        self.end()?.commit()
    }

    /// Ends encoding without submitting. The host may still write shared
    /// buffers the encoded kernels read before [`EncodedPass::commit`].
    pub fn end(self) -> Result<EncodedPass<'a>> {
        self.close_segment(true)?;
        let program = std::mem::take(&mut *self.program.borrow_mut());
        let done = self.done.borrow().clone();
        let milestone = self.milestone.borrow_mut().take();
        let slot = self.slot.replace(Slot { inner: None, pool: self.ctx.pool.clone() });
        let on_abandon = std::mem::take(&mut *self.on_abandon.borrow_mut());
        let (driver_ns, dispatch_ns) = self.trace_ns.get();
        trace::event("end", self.label.get(), self.trace, driver_ns, dispatch_ns);
        Ok(EncodedPass {
            ctx: self.ctx,
            program,
            done,
            milestone,
            slot,
            on_abandon,
            label: self.label.get(),
            trace: self.trace,
        })
    }

    /// Registers a cleanup callback to run if this pass is abandoned (dropped
    /// before submission or if submission fails).
    pub fn on_abandon(&self, f: impl FnOnce() + Send + 'static) {
        self.on_abandon.borrow_mut().push(f);
    }

    /// Encodes, as the pass's last command, a signal of `event` to `value`,
    /// and remembers it: [`PendingPass::wait_polled`] then polls the event.
    pub fn signal_done(&self, event: &SharedEvent, value: u64) -> Result<()> {
        self.signal_event(event, value)?;
        *self.done.borrow_mut() = Some((event.clone(), value));
        Ok(())
    }

    /// On Metal, submits the pass in parts at its waits; every pass is
    /// submitted that way here.
    pub fn gate_host_waits(&self) {}

    /// Marks `event` reaching `value` as the pass's milestone: a wait the
    /// host satisfies, after which little of the pass is left
    /// ([`PendingPass::wait_polled`]).
    pub fn set_milestone(&self, event: &SharedEvent, value: u64) {
        *self.milestone.borrow_mut() = Some((event.clone(), value));
    }

    /// Ends encoding, submits, and blocks until the GPU finishes.
    pub fn commit_wait(self) -> Result<()> {
        self.commit()?.wait()
    }
}

/// A fully encoded, not yet submitted pass.
pub struct EncodedPass<'a> {
    ctx: &'a MetalContext,
    program: Vec<Item>,
    done: Option<(SharedEvent, u64)>,
    milestone: Option<(SharedEvent, u64)>,
    slot: Slot,
    on_abandon: AbandonHooks,
    label: &'static str,
    trace: u64,
}

/// An encoded pass put aside without its borrow of the context
/// ([`EncodedPass::detach`]), to be committed by a later call that holds the
/// context again. Dropped uncommitted, nothing of it ever runs.
pub struct DetachedPass {
    dev: Arc<Dev>,
    program: Vec<Item>,
    done: Option<(SharedEvent, u64)>,
    milestone: Option<(SharedEvent, u64)>,
    slot: Slot,
    on_abandon: AbandonHooks,
    label: &'static str,
    trace: u64,
}

impl DetachedPass {
    /// The pass again, on the context it was encoded on.
    pub fn attach(self, ctx: &MetalContext) -> Result<EncodedPass<'_>> {
        ensure!(Arc::ptr_eq(&self.dev, &ctx.dev), "a pass of another context");
        let DetachedPass {
            dev: _,
            program,
            done,
            milestone,
            slot,
            on_abandon,
            label,
            trace,
        } = self;
        Ok(EncodedPass {
            ctx,
            program,
            done,
            milestone,
            slot,
            on_abandon,
            label,
            trace,
        })
    }
}

impl<'a> EncodedPass<'a> {
    /// Puts the pass aside; see [`DetachedPass`]. The buffers it reads and
    /// writes must be the same ones, alive, when it is committed: the caller
    /// keeps what tells it so ([`MetalContext::passes_begun`]).
    pub fn detach(self) -> DetachedPass {
        let EncodedPass {
            ctx,
            program,
            done,
            milestone,
            slot,
            on_abandon,
            label,
            trace,
        } = self;
        DetachedPass {
            dev: ctx.dev.clone(),
            program,
            done,
            milestone,
            slot,
            on_abandon,
            label,
            trace,
        }
    }

    /// Submits without blocking.
    pub fn commit(self) -> Result<PendingPass<'a>> {
        let EncodedPass {
            ctx,
            program,
            done,
            milestone,
            slot,
            on_abandon,
            label,
            trace,
        } = self;
        let feedback = Arc::new(Feedback::default());
        let fence_value = ctx.submit(program, on_abandon, &feedback, label, trace)?;
        Ok(PendingPass {
            ctx,
            fence_value,
            done,
            milestone,
            feedback,
            slot: Some(slot),
            trace,
        })
    }
}

/// One buffer-to-buffer copy for [`MetalContext::blit_copy`], in bytes.
pub struct BlitCopy<'t> {
    pub src: &'t Tensor,
    pub src_offset: usize,
    pub dst: &'t Tensor,
    pub dst_offset: usize,
    pub len: usize,
}

/// A committed-but-unawaited pass. Holding one while encoding the next pass
/// is the decode pipelining primitive; hosts must not read buffers the
/// pending pass writes until [`Self::wait`] returns. Dropping it without
/// waiting blocks until the GPU is done (its command memory is recycled).
pub struct PendingPass<'a> {
    ctx: &'a MetalContext,
    fence_value: u64,
    done: Option<(SharedEvent, u64)>,
    milestone: Option<(SharedEvent, u64)>,
    feedback: Arc<Feedback>,
    slot: Option<Slot>,
    trace: u64,
}

impl PendingPass<'_> {
    /// Returns the command memory to the pool, or leaves it alone when the
    /// pass may still be on the queue (a fault ended the wait).
    fn release(&mut self, completed: bool) {
        if let Some(slot) = self.slot.take() {
            if completed { drop(slot) } else { slot.abandon() }
        }
    }
}

impl Drop for PendingPass<'_> {
    fn drop(&mut self) {
        if self.slot.is_some() {
            let _ = self.ctx.wait_fence(self.fence_value);
            self.release(!self.ctx.dev.queue_unconfirmed.load(Ordering::Acquire));
        }
    }
}

/// A pass's GPU execution span, in seconds on the host clock of
/// [`host_secs`], so host and GPU marks can be subtracted.
#[derive(Clone, Copy, Debug)]
pub struct PassTiming {
    pub gpu_start_secs: f64,
    pub gpu_end_secs: f64,
}

/// Host time in seconds on the clock [`PassTiming`] uses (`CLOCK_MONOTONIC`).
pub fn host_secs() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid out-pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

pub struct CompletedPass {
    feedback: Arc<Feedback>,
    fault: Arc<Fault>,
}

impl CompletedPass {
    /// The pass's GPU time span, as the watcher thread saw it.
    pub fn timing(&self) -> Result<PassTiming> {
        let (gpu_start_secs, gpu_end_secs) = self.feedback.complete(&self.fault)?;
        let timing = PassTiming { gpu_start_secs, gpu_end_secs };
        ensure!(
            timing.gpu_start_secs > 0.0 && timing.gpu_end_secs >= timing.gpu_start_secs,
            "invalid GPU timestamps: {timing:?}"
        );
        Ok(timing)
    }
}

impl<'a> PendingPass<'a> {
    /// Returns a no-op completed pass with zero GPU submission or fence wait.
    pub fn already_done(ctx: &'a MetalContext) -> Self {
        Self {
            ctx,
            fence_value: 0,
            done: None,
            milestone: None,
            feedback: Arc::new(Feedback::default()),
            slot: None,
            trace: 0,
        }
    }

    /// Blocks until the submitter thread has issued `vkQueueSubmit` for every
    /// command buffer and semaphore operation in this pass, without waiting for
    /// the GPU to finish executing them.
    ///
    /// Call this before [`ExternalSemaphore::export_sync_file`] on any semaphore
    /// signaled by this pass so the exported `sync_file` captures the live
    /// in-kernel `dma_fence` while the GPU is still running asynchronously.
    pub fn wait_submitted(&self) -> Result<()> {
        if self.fence_value == 0 {
            return Ok(());
        }
        self.feedback.wait_submitted(&self.ctx.fault)
    }

    /// Blocks until the GPU finishes this pass.
    pub fn wait(self) -> Result<()> {
        if self.fence_value == 0 {
            return Ok(());
        }
        self.wait_retain().map(|_| ())
    }

    /// Blocks until completion while retaining the pass's feedback.
    pub fn wait_retain(mut self) -> Result<CompletedPass> {
        if self.fence_value == 0 {
            return self.finished();
        }
        let waited = self.ctx.wait_fence(self.fence_value);
        self.release(!self.ctx.dev.queue_unconfirmed.load(Ordering::Acquire));
        waited?;
        self.finished()
    }

    /// Like [`Self::wait`], on the pass's done signal (see
    /// [`ComputePass::signal_done`], falling back to the fence), which may
    /// lead the fence. Metal polls it every [`POLL_INTERVAL`]; here the
    /// watcher's signal wakes the waiting thread.
    pub fn wait_polled(self) -> Result<()> {
        self.wait_retain_polled().map(|_| ())
    }

    /// Whether this pass's completion event has already been signaled.
    pub fn is_done(&self) -> bool {
        let (event, value) = match &self.done {
            Some((event, value)) => (event, *value),
            None => (&self.ctx.fence, self.fence_value),
        };
        event.signaled_value() >= value || self.ctx.fault.is_set()
    }

    /// [`Self::wait_polled`], keeping the pass's feedback like
    /// [`Self::wait_retain`].
    pub fn wait_retain_polled(mut self) -> Result<CompletedPass> {
        let (event, value) = match &self.done {
            Some((event, value)) => (event.clone(), *value),
            None => (self.ctx.fence.clone(), self.fence_value),
        };
        if let Some((milestone, reached)) = &self.milestone {
            while !milestone.wait_until(*reached, MILESTONE_POLL_MS) {
                if event.signaled_value() >= value || self.ctx.fault.is_set() {
                    break;
                }
            }
        }
        // Blocked on the event, not polled as on Metal. The watcher's
        // signal has this thread running again in about 10 us, where a
        // 20 us sleep lasts 70 here (the default timer slack) and a
        // thread that wakes that often for nothing keeps its CPU's
        // clock low: see `clock_thread_high` (2026-11-11).
        while !event.wait_until(value, FAULT_POLL_MS) {
            if self.ctx.fault.is_set() {
                break;
            }
        }
        trace::event("polled", "", self.trace, self.fence_value, 0);
        // Always wait for the watcher fence before releasing the slot or
        // returning a fault so every accepted submission for this pass has
        // finished (or been marked unconfirmed).
        let polled = self.ctx.wait_fence(self.fence_value);
        self.release(!self.ctx.dev.queue_unconfirmed.load(Ordering::Acquire));
        polled?;
        self.finished()
    }

    fn finished(&mut self) -> Result<CompletedPass> {
        self.ctx.fault.check()?;
        Ok(CompletedPass {
            feedback: self.feedback.clone(),
            fault: self.ctx.fault.clone(),
        })
    }
}

/// How often a polled wait blocked on a milestone checks whether the pass
/// ended without it.
const MILESTONE_POLL_MS: u64 = 50;

/// How often a wait blocked on a pass's done signal checks for a fault.
const FAULT_POLL_MS: u64 = 50;

/// How long a polled wait ([`PendingPass::wait_polled`]) sleeps between
/// checks of the pass's done signal.
pub const POLL_INTERVAL: Duration = Duration::from_micros(20);

/// Parses the smallest nonzero per-client byte limit from an `aurora` DRM
/// `gpu_memory` sysfs file: `client_limit` or, when `share` is set,
/// `client_unreclaimable_limit`.
fn parse_aurora_gpu_memory_limit(text: &str, share: bool) -> Option<u64> {
    let mut best: Option<u64> = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val)) = (parts.next(), parts.next()) else {
            continue;
        };
        let counts =
            key == "client_limit" || (share && key == "client_unreclaimable_limit");
        if counts
            && let Ok(bytes) = val.parse::<u64>()
            && bytes > 0
        {
            best = Some(best.map_or(bytes, |b| b.min(bytes)));
        }
    }
    best
}

/// How much host memory this process may import before the Apple Silicon
/// `aurora` kernel refuses the import (VK_EXT_external_memory_host, which the
/// kernel pins as `GEM_USERPTR`): its per-client limit
/// ([`parse_aurora_gpu_memory_limit`]) less
/// [`AURORA_HEADROOM`](crate::qwen4exp::weights::AURORA_HEADROOM). The limit
/// is per open DRM file, and this process imports through one. On GPUs with
/// idle VM reclaim (G17) `client_unreclaimable_limit` bounds only memory
/// reclaim cannot release, such as these imports, and not device memory, so a
/// GGUF load larger than it maps up to here and reads the rest
/// ([`MetalContext::new_buffer_mapped`]) instead of importing until refused.
/// `None` without an `aurora` kernel or a limit.
fn aurora_import_limit() -> Option<u64> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path().join("device/gpu_memory"))
        else {
            continue;
        };
        if let Some(limit) = parse_aurora_gpu_memory_limit(&text, true) {
            return Some(
                limit.saturating_sub(crate::qwen4exp::weights::AURORA_HEADROOM),
            );
        }
    }
    None
}

/// Whether importing `size` more bytes of host memory, with `imported` bytes
/// imported already, stays within `limit` ([`aurora_import_limit`]).
fn import_fits(imported: u64, size: u64, limit: Option<u64>) -> bool {
    limit.is_none_or(|limit| imported.saturating_add(size) <= limit)
}

/// When `vkAllocateMemory` fails with `ERROR_OUT_OF_DEVICE_MEMORY` on an
/// Apple Silicon `aurora` kernel whose per-client limit is below the
/// process's requested total, returns an actionable sysfs hint. The
/// unreclaimable limit counts only where it bounds device memory: not on a
/// device that pages it out (`pageable`) with idle reclaim
/// (`qwen4exp::weights::share_spares_device_memory`), where the driver's own
/// limit refused the allocation.
fn aurora_mem_limit_hint(
    allocated: usize,
    requested: usize,
    pageable: bool,
) -> Option<String> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let need = (allocated as u64).saturating_add(requested as u64);
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let Ok(text) = std::fs::read_to_string(dev.join("gpu_memory")) else {
            continue;
        };
        let share =
            !crate::qwen4exp::weights::share_spares_device_memory(&text, pageable);
        let Some(limit) = parse_aurora_gpu_memory_limit(&text, share) else {
            continue;
        };
        if need > limit {
            let sysfs = dev.join("gpu_mem_limit_pct");
            return Some(format!(
                "aurora per-client GPU memory limit is {} MiB; raise it live with \
                 `echo 84 | sudo tee {}` or set `options aurora mem_limit_pct=84 \
                 client_mem_limit_pct=84` in /etc/modprobe.d/",
                limit >> 20,
                sysfs.display()
            ));
        }
    }
    None
}

#[cfg(test)]
#[path = "../tests/unit/vulkan.rs"]
mod tests;
