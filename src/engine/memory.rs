//! Device, host and driver limits shared by model loading and serving.

use super::{LanguageModel, scheduling::Schedule};
use crate::kernels::attention::KvFormat;
use crate::metal::MetalContext;

/// Recurrent-state checkpoints kept per session (the newest ones).
pub const CHECKPOINTS_PER_SESSION: usize = 3;
/// Decode checkpoints a generation holds and a session keeps of its latest
/// request (113 MB each on the full model): a 2 048-token interval stays at
/// that spacing up to an 8 192-token answer and thins to 4 096 up to 16 384.
pub const DECODE_CHECKPOINTS_PER_SESSION: usize = 4;

/// Physical memory of this machine in bytes: the physical pages times the
/// page size, the RAM the kernel manages (`MemTotal` in `/proc/meminfo`,
/// which leaves out what the firmware and the kernel image reserved).
pub fn physical_memory() -> Option<u64> {
    // SAFETY: sysconf has no preconditions.
    let (pages, page) = unsafe {
        (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE))
    };
    let (pages, page) = (u64::try_from(pages).ok()?, u64::try_from(page).ok()?);
    pages.checked_mul(page).filter(|&bytes| bytes > 0)
}

/// Currently available memory on Linux (`MemAvailable` in `/proc/meminfo`), in
/// bytes: what the kernel can give a new process without swapping or killing
/// live desktop apps (compositors, browsers, editors).
pub(crate) fn available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024).filter(|&b| b > 0);
        }
    }
    None
}

/// The lines of a `/proc/<pid>/maps` text that are a process's own memory, as
/// `(start, length)`: heap, stacks, private anonymous memory, the program and
/// its libraries. Model files and device memory are left out.
#[cfg(target_os = "linux")]
pub(crate) fn own_mappings(maps: &str, program: &str) -> Vec<(usize, usize)> {
    let own = |line: &str| {
        let mut words = line.split_whitespace();
        let (start, end) = words.next()?.split_once('-')?;
        let access = words.next()?;
        let path = words.nth(3).unwrap_or("");
        let library = path.ends_with(".so") || path.contains(".so.");
        let own = path.is_empty()
            || path.starts_with("[heap")
            || path.starts_with("[stack")
            || path.starts_with("[anon")
            || path == program
            || (path.starts_with('/') && library);
        let start = usize::from_str_radix(start, 16).ok()?;
        let end = usize::from_str_radix(end, 16).ok()?;
        (own && access.starts_with('r') && access.ends_with('p'))
            .then_some((start, end.checked_sub(start)?))
    };
    maps.lines().filter_map(own).collect()
}

/// Locks the process's own executable, shared libraries, heap, stacks, and
/// private anonymous mappings on fault (`mlock2(..., MLOCK_ONFAULT)`), and
/// returns the `(start, len)` ranges that succeeded so [`release_own_pages`]
/// can unlock them when the pin is released.
///
/// With model weights kept resident on a memory-constrained machine, the
/// server's own host pages remain reclaimable by the kernel and can fault back
/// in during step encoding. Resident pages in each locked mapping stay locked
/// immediately; untouched pages are locked on first fault. Calls that exceed
/// `RLIMIT_MEMLOCK` fail silently and are omitted from the returned list.
#[cfg(target_os = "linux")]
pub fn keep_own_pages() -> Vec<(usize, usize)> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let program = std::env::current_exe().unwrap_or_default();
    own_mappings(&maps, &program.to_string_lossy())
        .into_iter()
        .filter(|&(start, len)| {
            // SAFETY: locking does not change memory contents, and a mapping
            // that disappeared since reading /proc/self/maps returns ENOMEM.
            unsafe { libc::mlock2(start as *const _, len, libc::MLOCK_ONFAULT) == 0 }
        })
        .collect()
}

/// Unlocks host mappings previously returned by [`keep_own_pages`].
#[cfg(target_os = "linux")]
pub fn release_own_pages(ranges: &[(usize, usize)]) {
    for &(start, len) in ranges {
        // SAFETY: unlocking does not mutate memory; ranges unmapped since
        // locking simply return ENOMEM and are ignored.
        let _ = unsafe { libc::munlock(start as *const _, len) };
    }
}

/// How far the driver's `heapBudget` must exceed the kernel's per-client
/// unreclaimable share before [`parse_aurora_gpu_budget`] reads it as "the
/// share does not bound the whole load". The stock driver admits half of RAM
/// as it counts RAM now, rounded down to a MiB, and the default share is half
/// of RAM as the kernel counted it when the module loaded: the two differ by
/// the little the RAM total moves after boot (the driver's half was 0.9 MB
/// below the share on a 32 GB M5, 2026-12-13), in either direction. A driver
/// that admits more (`heap_memory_percent`) is gigabytes above it.
const DRIVER_BUDGET_MARGIN: u64 = 256 << 20;

/// Room kept below the Apple Silicon `aurora` kernel's per-client limits for
/// what they count besides the weights: the queues' kernel objects, the
/// small charge each bound object (`GEM_BIND_OBJECT`) makes against the
/// unreclaimable limit, GPU page tables (about 12 MiB for a 20 GB load) and
/// the driver's shareable objects, plus whatever another thread allocates
/// between a check and the allocation it admits (the checks reserve
/// nothing). Used by the automatic GGUF memory limit
/// (`auto_gguf_memory_limit`) and by the host-memory import limit
/// ([`MetalContext::new_buffer_mapped`] on Linux).
pub(crate) const AURORA_HEADROOM: u64 = 384 << 20;

/// Reads one `key value` line of an `aurora` DRM `gpu_memory` sysfs snapshot.
fn gpu_memory_value(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        (parts.next() == Some(key)).then(|| parts.next()?.parse().ok()).flatten()
    })
}

/// Whether the `aurora` kernel's per-client unreclaimable share
/// (`client_unreclaimable_limit`) leaves device memory alone for this
/// process, given its `gpu_memory` snapshot. It does when the GPU's VMs have
/// idle reclaim: the kernel then admits device memory against the reclaimable
/// limits only, and the share bounds what reclaim can never release
/// (host-memory imports, shareable and kernel objects). Two things say so:
///
/// - `pageable` ([`MetalContext::pages_device_memory`]): the device exposes
///   VK_EXT_pageable_device_local_memory. Borealis advertises it only when
///   the kernel gives it residency control (`DRM_ASAHI_FEATURE_GEM_RESIDENCY`),
///   which the kernel reports only for the GPUs whose user VMs have the
///   residency gate idle reclaim works through (G17).
/// - `held_limit` is nonzero: the kernel reclaims idle memory past that
///   ceiling (`DRM_ASAHI_FEATURE_IDLE_VM_RECLAIM`). At 0 it reclaims nothing
///   and exports the share to the driver as its limit.
pub(crate) fn share_spares_device_memory(text: &str, pageable: bool) -> bool {
    pageable && gpu_memory_value(text, "held_limit").is_some_and(|held| held > 0)
}

/// Parses an Apple Silicon `aurora` DRM `gpu_memory` sysfs snapshot into the
/// explicit byte cap available to a new Vulkan client when the kernel reports
/// a nonzero `limit`, `client_limit`, or `client_unreclaimable_limit`.
/// Returns `None` when the kernel reports `0` (unconfigured / dynamic), so
/// callers never artificially cap themselves to half of RAM on kernels that
/// allow more; if a kernel enforces a tighter implicit cap at runtime, the
/// GGUF loader's dynamic slab probe detects and adapts to it directly.
///
/// `limit` (less what is already committed) and `client_limit` bound every
/// object and always count. `client_unreclaimable_limit` (by default half of
/// RAM) bounds every object only on GPUs without idle VM reclaim
/// ([`share_spares_device_memory`], which `pageable` feeds). With idle reclaim
/// it bounds only host-memory imports such as the mapped GGUF
/// ([`MetalContext::new_buffer_mapped`] reads the rest into device memory
/// once imports reach it), shareable and kernel objects, and the limit on
/// device memory is the driver's: Borealis sizes its heap and its admission
/// limit from the limits the kernel exports (none by default with idle
/// reclaim, so half of RAM, or `heap_memory_percent` of it), and its
/// `heapBudget` (`driver_budget`, [`MetalContext::heap_budget`]) never
/// exceeds that admission limit. With idle reclaim and a `driver_budget`
/// clearly above the share (by more than [`DRIVER_BUDGET_MARGIN`]) the share
/// is therefore left out. In every other case it counts as before: GPUs
/// without idle reclaim, whatever their driver reports (an older Borealis or
/// a `BRL_SYSMEM` override can report a heap above the share the kernel
/// enforces); no budget; and the stock driver, whose half of RAM is the share
/// to within the margin.
pub(crate) fn parse_aurora_gpu_budget(
    text: &str,
    driver_budget: Option<u64>,
    pageable: bool,
) -> Option<u64> {
    let mut limit = 0u64;
    let mut client_limit = 0u64;
    let mut unreclaim_limit = 0u64;
    let mut user_committed = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(bytes) = val.parse::<u64>() else {
            continue;
        };
        match key {
            "limit" => limit = bytes,
            "client_limit" => client_limit = bytes,
            "client_unreclaimable_limit" => unreclaim_limit = bytes,
            "user_committed" => user_committed = bytes,
            _ => {}
        }
    }
    if unreclaim_limit > 0
        && share_spares_device_memory(text, pageable)
        && driver_budget.is_some_and(|budget| {
            budget > unreclaim_limit.saturating_add(DRIVER_BUDGET_MARGIN)
        })
    {
        unreclaim_limit = 0;
    }
    let mut cap: Option<u64> = None;
    for v in [client_limit, unreclaim_limit] {
        if v > 0 {
            cap = Some(cap.map_or(v, |c| c.min(v)));
        }
    }
    if limit > 0 {
        let avail = limit.saturating_sub(user_committed);
        cap = Some(cap.map_or(avail, |c| c.min(avail)));
    }
    cap
}

/// Reads the Apple Silicon `aurora` DRM explicit GPU memory cap on Linux, if
/// nonzero, for a load on `ctx` ([`parse_aurora_gpu_budget`]). Says on stderr
/// when the driver's `heapBudget` is above the kernel's per-client
/// unreclaimable share: whether the share is left out, and why not if not.
#[cfg(target_os = "linux")]
pub(crate) fn aurora_gpu_budget(ctx: &MetalContext) -> Option<u64> {
    const GIB: f64 = (1u64 << 30) as f64;
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let budget = ctx.heap_budget();
    let pageable = ctx.pages_device_memory();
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
        let cap = parse_aurora_gpu_budget(&text, budget, pageable);
        let share = gpu_memory_value(&text, "client_unreclaimable_limit").unwrap_or(0);
        if let Some(budget) = budget.filter(|&b| share > 0 && b > share) {
            let (budget_gib, share_gib) = (budget as f64 / GIB, share as f64 / GIB);
            if cap != parse_aurora_gpu_budget(&text, None, false) {
                eprintln!(
                    "aurora: memory limit without the kernel's per-client \
                     unreclaimable limit ({share_gib:.2} GiB): this GPU reclaims idle \
                     memory, so that limit bounds host-memory imports, not device \
                     memory, and the driver's heap budget is {budget_gib:.2} GiB"
                );
            } else if !share_spares_device_memory(&text, pageable) {
                eprintln!(
                    "aurora: the driver's heap budget ({budget_gib:.2} GiB) is above \
                     the kernel's per-client unreclaimable limit ({share_gib:.2} GiB), \
                     which bounds all GPU memory here (no idle reclaim): it stays in \
                     the memory limit"
                );
            }
        }
        if cap.is_some() {
            return cap;
        }
    }
    None
}

/// Derives an automatic memory limit for a GGUF load when `--memory-limit-gb`
/// is not passed. Returns `Some(bytes)` whenever the checkpoint plus
/// unconstrained scratch and session cache would exceed the machine's safe GPU
/// or available-RAM budget, so 16–64 GB machines (including laptops running a
/// desktop session) enable paged embeddings, GGUF SSD expert streaming when
/// needed, and `fit_context` out of the box without manually passing
/// `--memory-limit-gb`. Leaves machines with ample headroom (e.g. 128 GB)
/// unconstrained.
pub(crate) fn auto_gguf_memory_limit(
    file_bytes: u64,
    physical_memory: Option<u64>,
    available_memory: Option<u64>,
    working_set: u64,
    aurora_gpu_budget: Option<u64>,
    simulated_memory: bool,
) -> Option<u64> {
    // Unconstrained serving needs weights + ~2 GB scratch + 5.4 GB cache floor
    // plus headroom (~8 GiB above the weight file).
    const UNCONSTRAINED_OVERHEAD: u64 = 8 * (1 << 30);
    let budget = gguf_memory_ceiling(
        physical_memory,
        available_memory,
        working_set,
        aurora_gpu_budget,
        simulated_memory,
    )?;
    (file_bytes.saturating_add(UNCONSTRAINED_OVERHEAD) > budget).then_some(budget)
}

/// Optional offload programs share the same headroom even when the base
/// checkpoint fits without a global memory limit.
pub(crate) fn gguf_memory_ceiling(
    physical_memory: Option<u64>,
    available_memory: Option<u64>,
    working_set: u64,
    aurora_gpu_budget: Option<u64>,
    simulated_memory: bool,
) -> Option<u64> {
    // Keep 1.5 GB below Vulkan's recommended working set and below live
    // MemAvailable for the compositor, OS, and NVMe page cache.
    const GPU_HEADROOM: u64 = 1_500_000_000;
    const MAX_HOST_RESERVE: u64 = 16 << 30;

    let host_cap =
        physical_memory.map(|ram| ram.saturating_sub((ram / 4).min(MAX_HOST_RESERVE)));
    let avail_cap = (!simulated_memory)
        .then_some(available_memory)
        .flatten()
        .map(|a| a.saturating_sub(GPU_HEADROOM));
    // `host_cap` and `avail_cap` already keep OS/compositor/page-cache RAM
    // free; `working_set` only needs driver-internal headroom (matching
    // `cap_limit_to_working_set`), avoiding an extra 1 GB penalty on 16 GB
    // Macs whose Vulkan heap is already capped at 50% of RAM.
    let gpu_cap = (!simulated_memory && working_set > 0)
        .then(|| working_set.saturating_sub(GPU_WORKING_SET_HEADROOM));
    let aurora_cap = (!simulated_memory)
        .then_some(aurora_gpu_budget)
        .flatten()
        .map(|c| c.saturating_sub(AURORA_HEADROOM));
    [host_cap, avail_cap, gpu_cap, aurora_cap].into_iter().flatten().min()
}

/// Headroom kept below the Linux Vulkan GPU heap size (`recommended_working_set`)
/// for driver-internal allocations (pipelines, command/descriptor pools, page
/// alignment) that count against the kernel's per-client GPU limit but not
/// `ctx.current_allocated()`.
pub(crate) const GPU_WORKING_SET_HEADROOM: u64 = 512 << 20;

/// Caps a `--memory-limit-gb` byte target to what the GPU heap can actually
/// allocate (`working_set - GPU_WORKING_SET_HEADROOM`) when the driver exposes
/// a hard heap limit smaller than the request (for example Linux `drm/asahi`
/// at its default 50% `gpu_mem_limit_pct`).
pub(crate) fn cap_limit_to_working_set(limit: u64, working_set: u64) -> u64 {
    let ceiling = working_set.saturating_sub(GPU_WORKING_SET_HEADROOM);
    if ceiling > 0 && limit > ceiling { ceiling } else { limit }
}

/// Left free when the cache budget is derived automatically: room for the OS
/// and the applications that share the machine with the server (a browser,
/// containers, an IDE), so a full cache does not push them into swap.
pub const BUDGET_HEADROOM_BYTES: usize = 8 << 30;
/// The default session-cache budget: what the device's recommended working
/// set leaves after the weights already allocated, the paged weights that
/// live in the page cache (the n-gram table) and the headroom, floored.
/// Returns the budget and whether the floor applied.
pub fn derive_cache_budget(
    working_set: usize,
    allocated: usize,
    paged: usize,
    floor: usize,
) -> (usize, bool) {
    let derived = working_set
        .saturating_sub(allocated)
        .saturating_sub(paged)
        .saturating_sub(BUDGET_HEADROOM_BYTES);
    (derived.max(floor), derived < floor)
}

/// The derived budget under `--memory-limit-gb`: no more than what the
/// load's footprint target (`crate::engine::MemoryPolicy::memory_limit`) leaves after
/// what is allocated. The page cache is outside the target, so the paged
/// weights do not count here. Returns the budget and whether the limit
/// lowered it.
pub fn cap_cache_budget(
    budget: usize,
    limit: Option<u64>,
    allocated: usize,
) -> (usize, bool) {
    match limit {
        Some(limit) => {
            let room = (limit as usize).saturating_sub(allocated);
            (budget.min(room), room < budget)
        }
        None => (budget, false),
    }
}

/// The session the server keeps room for under an expert cache: its context
/// length and how many recurrent checkpoints a session holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionContext {
    pub max_seq: usize,
    pub checkpoints: usize,
    /// The format of the session's K/V caches.
    pub kv_format: crate::kernels::attention::KvFormat,
}

impl super::LoadOptions {
    /// An environment override changes both the live K/V allocation and
    /// the expert planner's session reserve. Keep tools without a reserve
    /// and explicit programmatic reservations unchanged when unset.
    pub(crate) fn resolve_session_kv(
        &self,
        override_format: Option<KvFormat>,
    ) -> (KvFormat, Option<SessionContext>) {
        let Some(kv_format) = override_format else {
            return (self.kv_format, self.session_context);
        };
        let session = self.session_context.map(|s| SessionContext { kv_format, ..s });
        (kv_format, session)
    }

    /// GGUF keeps decode snapshots when streaming experts. Size the slab
    /// and ANE headroom for the server's configured count. Callers without
    /// one retain their own preliminary estimate. Native affine checkpoints
    /// have a separate, fixed prompt-only reservation.
    pub(crate) fn resolve_gguf_session(
        &self,
        override_format: Option<KvFormat>,
    ) -> (KvFormat, Option<SessionContext>) {
        let (format, session) = self.resolve_session_kv(override_format);
        let session = session.map(|s| SessionContext {
            checkpoints: self.session_checkpoints.unwrap_or(s.checkpoints),
            ..s
        });
        (format, session)
    }
}

/// The derived budget never goes below this with bf16 K/V caches (two full
/// 131k contexts of the Qwen3.8 caches), whatever the arithmetic says; an
/// explicit `--cache-bytes` below it refuses to start with bf16.
pub const BUDGET_FLOOR_BF16_BYTES: usize = 8 << 30;
/// The same floor with q8 K/V caches: about the context the bf16 floor
/// holds (q8 takes 14 976 bytes a token against 27 456), in 3 GiB less
/// memory. `--cache-bytes` overrides it either way.
pub(crate) const BUDGET_FLOOR_Q8_BYTES: usize = 5 << 30;
/// The same floor with q4 K/V caches: 1.7x smaller K/V than q8.
pub(crate) const BUDGET_FLOOR_Q4_BYTES: usize = 4 << 30;
/// The same floor with nvfp4 K/V caches: ~1.9x smaller K/V than q8.
pub(crate) const BUDGET_FLOOR_NVFP4_BYTES: usize = 4 << 30;
/// The derived budget's floor for a K/V format.
pub fn budget_floor(format: KvFormat) -> usize {
    match format {
        KvFormat::Bf16 => BUDGET_FLOOR_BF16_BYTES,
        KvFormat::Q8 => BUDGET_FLOOR_Q8_BYTES,
        KvFormat::Q4 => BUDGET_FLOOR_Q4_BYTES,
        KvFormat::Nvfp4 | KvFormat::Nvfp4H => BUDGET_FLOOR_NVFP4_BYTES,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetSource {
    Explicit,
    Reserved,
    WorkingSet,
}

pub struct ExecutionRequest {
    pub max_seq: usize,
    pub checkpoints: usize,
    pub requested_batch: usize,
    pub before_scratch: usize,
    pub cache_bytes: Option<usize>,
    pub rotate: bool,
}

struct Limits {
    working_set: usize,
    paged: usize,
    floor: usize,
    limit: Option<u64>,
    reserved: Option<u64>,
    gpu_rows: usize,
    session_bytes: usize,
    rotation_bytes: Option<usize>,
}

/// One startup decision for cache eviction, session admission and the
/// scheduler. Resident bytes already include mapped weights and expert slabs.
pub struct ExecutionPlan {
    pub resident: usize,
    pub scratch: usize,
    pub paged: usize,
    pub working_set: usize,
    pub source: BudgetSource,
    pub floored: bool,
    pub limited: bool,
    pub cache_bytes: usize,
    /// Active sessions cannot be evicted to make room for each other.
    pub admission_bytes: usize,
    pub session_bytes: usize,
    pub rotation_bytes: Option<usize>,
    pub schedule: Schedule,
}

impl Limits {
    fn plan(
        &self,
        req: &ExecutionRequest,
        allocated: usize,
        extra: usize,
    ) -> ExecutionPlan {
        let resident = allocated.saturating_add(extra);
        let (target, source, floored) = match (req.cache_bytes, self.reserved) {
            (Some(bytes), _) => (bytes, BudgetSource::Explicit, false),
            (None, Some(bytes)) => (bytes as usize, BudgetSource::Reserved, false),
            _ => {
                let (bytes, floored) = derive_cache_budget(
                    self.working_set,
                    resident,
                    self.paged,
                    self.floor,
                );
                (bytes, BudgetSource::WorkingSet, floored)
            }
        };
        // The loader has already charged its exact single-session reserve.
        let (cache_bytes, limited) = if source == BudgetSource::Reserved {
            (target, false)
        } else {
            cap_cache_budget(target, self.limit, resident)
        };
        // A floor or explicit eviction budget may exceed physical room.
        // Neither is permission to admit another live, unevictable session.
        let admission = cache_bytes.min(self.working_set.saturating_sub(resident));
        let schedule = Schedule::new(
            req.requested_batch,
            self.gpu_rows,
            self.rotation_bytes,
            admission,
        );
        ExecutionPlan {
            resident,
            scratch: allocated.saturating_sub(req.before_scratch),
            paged: self.paged,
            working_set: self.working_set,
            source,
            floored,
            limited,
            cache_bytes,
            admission_bytes: admission,
            session_bytes: self.session_bytes,
            rotation_bytes: self.rotation_bytes,
            schedule,
        }
    }
}

/// Saturate on overflow so a failed estimate never looks like free space
/// during a fit search. Admission rejects that sentinel before allocating slots.
pub(crate) fn with_snapshots(live: u64, snapshot: u64, checkpoints: usize) -> u64 {
    live.saturating_add(snapshot.saturating_mul(checkpoints as u64))
}

fn admission_size(
    bytes: Option<u64>,
    fallback: impl FnOnce() -> usize,
) -> anyhow::Result<usize> {
    let n = match bytes {
        Some(n) => usize::try_from(n)?,
        None => fallback(),
    };
    anyhow::ensure!(n != usize::MAX, "session memory estimate overflow");
    Ok(n)
}

impl ExecutionPlan {
    pub fn build<M: LanguageModel>(
        ctx: &MetalContext,
        model: &M,
        scratch: &mut M::Scratch,
        req: ExecutionRequest,
    ) -> anyhow::Result<Self> {
        let session_bytes =
            admission_size(model.session_bytes(req.max_seq, req.checkpoints), || {
                model.bytes_per_token().saturating_mul(req.max_seq)
            })?;
        let floor = model
            .cache_budget_floor()
            .unwrap_or_else(|| budget_floor(model.kv_format()));
        anyhow::ensure!(floor != usize::MAX, "session cache floor overflow");
        let gpu_rows = model.max_batch_rows();
        let slots = req.requested_batch.min(gpu_rows);
        if slots > 1 {
            model.resize_session_slots(ctx, scratch, slots)?;
        }
        let limit = model.memory_limit();
        let reserved = model.session_reserve();
        let rotation_bytes = Schedule::rr_slots(
            req.requested_batch,
            gpu_rows,
            req.rotate.then_some("1"),
            limit.is_some()
                || reserved.is_some()
                || model.acquire_reserve().is_some()
                || model.uses_single_session_expert_plan(),
        )
        .and_then(|_| model.rotation_reserve(req.max_seq, req.checkpoints));
        // Vulkan reports a total process budget including existing allocations.
        // Clamp the heap size first so resident bytes are subtracted only once.
        let working_set = ctx.recommended_working_set();
        #[cfg(target_os = "linux")]
        let working_set =
            ctx.heap_budget().map_or(working_set, |n| working_set.min(n as usize));
        let limits = Limits {
            working_set,
            paged: model.paged_storage_bytes(),
            floor,
            limit,
            reserved,
            gpu_rows,
            rotation_bytes,
            session_bytes,
        };
        let measure = || {
            let allocated = ctx.current_allocated().saturating_sub(model.lent_bytes());
            limits.plan(&req, allocated, model.extra_resident_bytes())
        };
        let mut plan = measure();
        if plan.schedule.rr_reserve.is_some() {
            let slots = plan.schedule.max_active;
            model.resize_session_slots(ctx, scratch, slots)?;
            plan = measure();
            let admitted = if plan.schedule.rr_reserve.is_some() {
                plan.schedule.max_active
            } else {
                0
            };
            if admitted < slots {
                model.resize_session_slots(ctx, scratch, admitted)?;
                // Reclaim the unused scratch for the cache without oscillating
                // across the admission boundary as samplers come and go.
                let schedule = plan.schedule;
                plan = measure();
                plan.schedule = schedule;
            }
        }
        Ok(plan)
    }
}

/// GLM and DeepSeek replace one compressed store at a time. In both
/// graphs the largest temporary allocation is the old F32 score matrix,
/// one column per four tokens plus a partial column. It is larger than a
/// latent/pooled pair or both rotary tables. Recurrent state stays in place.
pub(crate) fn compressed_peak(
    live: u64,
    capacity: usize,
    prefill: usize,
) -> Option<u64> {
    let scores = (capacity as u64 / 4 + 1).checked_mul(4 * prefill as u64)?;
    live.checked_add(scores)
}

/// A fitted load caps geometric growth at the reserved capacity, including
/// space for a verification block. Unfitted loads retain normal doubling.
#[derive(Clone, Copy)]
pub(crate) struct SessionFit {
    pub limit: u64,
    pub context: usize,
    pub capacity: usize,
    pub reserve: u64,
}

impl SessionFit {
    pub(crate) fn for_compressed<S>(
        ctx: &MetalContext,
        options: &super::LoadOptions,
        context: usize,
        prefill: usize,
        lookahead: usize,
        new_scratch: impl FnOnce() -> anyhow::Result<S>,
        session_bytes: impl Fn(usize, usize) -> Option<u64>,
    ) -> anyhow::Result<Option<Self>> {
        let Some(limit) = options.memory_limit else { return Ok(None) };
        #[cfg(target_os = "linux")]
        let limit =
            cap_limit_to_working_set(limit, ctx.recommended_working_set() as u64);
        let checkpoints = options
            .session_checkpoints
            .unwrap_or(CHECKPOINTS_PER_SESSION + DECODE_CHECKPOINTS_PER_SESSION);
        let before = ctx.current_allocated();
        anyhow::ensure!(
            (before as u64) < limit,
            "model weights exceed the memory limit"
        );
        let scratch = crate::experts::expert_cache::plan::scratch_bytes(
            ctx,
            before,
            new_scratch,
        )?;
        let room = limit.saturating_sub(before as u64).saturating_sub(scratch);
        Self::fit(limit, room, context, lookahead, |capacity| {
            compressed_peak(session_bytes(capacity, checkpoints)?, capacity, prefill)
        })
        .map(Some)
    }

    fn fit(
        limit: u64,
        room: u64,
        context: usize,
        lookahead: usize,
        peak: impl Fn(usize) -> Option<u64>,
    ) -> anyhow::Result<Self> {
        let cost = |n: usize| {
            let capacity = n.checked_add(lookahead)?.checked_next_multiple_of(4)?;
            let reserve = peak(capacity)?;
            (reserve <= room).then_some(Self { limit, context: n, capacity, reserve })
        };
        let mut lo = 512;
        let mut hi = context;
        anyhow::ensure!(
            lo <= hi && cost(lo).is_some(),
            "weights, scratch and a 512-token session exceed the memory limit"
        );
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if cost(mid).is_some() {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        cost(lo).ok_or_else(|| anyhow::anyhow!("session size overflow"))
    }
}

/// Exact-accounting dynamic memory pool allowing [`crate::experts::ExpertCache`]
/// to borrow unused KV cache and vision tower headroom on memory-constrained
/// machines (16–36 GB Macs) when contexts are short and no vision pass is
/// active, and deterministically reclaim borrowed bytes before KV growth or a
/// vision run allocates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdleMemoryPool {
    total_budget_bytes: u64,
    fixed_resident_bytes: u64,
    base_slab_bytes: u64,
    kv_reserved_bytes: u64,
    kv_active_bytes: u64,
    vision_reserved_bytes: u64,
    vision_active_bytes: u64,
    safety_margin_bytes: u64,
    borrowed_bytes: u64,
}

impl IdleMemoryPool {
    /// Creates a dynamic borrow pool with exact byte budgets. Fails if the
    /// permanent fixed footprint (`fixed_resident + base_slab + safety_margin`)
    /// already exceeds `total_budget_bytes`.
    pub fn new(
        total_budget_bytes: u64,
        fixed_resident_bytes: u64,
        base_slab_bytes: u64,
        kv_reserved_bytes: u64,
        vision_reserved_bytes: u64,
        safety_margin_bytes: u64,
    ) -> anyhow::Result<Self> {
        let base_floor = fixed_resident_bytes
            .checked_add(base_slab_bytes)
            .and_then(|v| v.checked_add(safety_margin_bytes))
            .ok_or_else(|| anyhow::anyhow!("idle memory pool budget overflow"))?;
        anyhow::ensure!(
            base_floor <= total_budget_bytes,
            "permanent footprint ({base_floor} B) exceeds total budget ({total_budget_bytes} B)"
        );
        Ok(Self {
            total_budget_bytes,
            fixed_resident_bytes,
            base_slab_bytes,
            kv_reserved_bytes,
            kv_active_bytes: 0,
            vision_reserved_bytes,
            vision_active_bytes: 0,
            safety_margin_bytes,
            borrowed_bytes: 0,
        })
    }

    /// Unused bytes within the worst-case KV reservation.
    pub fn idle_kv_bytes(&self) -> u64 {
        self.kv_reserved_bytes.saturating_sub(self.kv_active_bytes)
    }

    /// Unused bytes within the worst-case vision reservation.
    pub fn idle_vision_bytes(&self) -> u64 {
        self.vision_reserved_bytes.saturating_sub(self.vision_active_bytes)
    }

    /// Bytes currently lent to the expert cache.
    pub fn borrowed_bytes(&self) -> u64 {
        self.borrowed_bytes
    }

    pub fn kv_active_bytes(&self) -> u64 {
        self.kv_active_bytes
    }

    pub fn vision_active_bytes(&self) -> u64 {
        self.vision_active_bytes
    }

    pub fn total_budget_bytes(&self) -> u64 {
        self.total_budget_bytes
    }

    /// Total live committed bytes across fixed weights, base slab, active KV,
    /// active vision, and borrowed expert slots.
    pub fn total_committed_bytes(&self) -> u64 {
        self.fixed_resident_bytes
            .saturating_add(self.base_slab_bytes)
            .saturating_add(self.kv_active_bytes)
            .saturating_add(self.vision_active_bytes)
            .saturating_add(self.borrowed_bytes)
    }

    /// Maximum total bytes that may be lent at `kv_active` and `vision_active`
    /// without violating `total_budget_bytes - safety_margin_bytes` or
    /// exceeding the idle KV + vision reservations.
    fn max_borrowable_at(&self, kv_active: u64, vision_active: u64) -> u64 {
        let idle_kv = self.kv_reserved_bytes.saturating_sub(kv_active);
        let idle_vision = self.vision_reserved_bytes.saturating_sub(vision_active);
        let idle_pool = idle_kv.saturating_add(idle_vision);
        let non_borrowed = self
            .fixed_resident_bytes
            .saturating_add(self.base_slab_bytes)
            .saturating_add(kv_active)
            .saturating_add(vision_active)
            .saturating_add(self.safety_margin_bytes);
        let budget_room = self.total_budget_bytes.saturating_sub(non_borrowed);
        idle_pool.min(budget_room)
    }

    /// Maximum total bytes borrowable at the current active KV and vision usage.
    pub fn max_borrowable_total(&self) -> u64 {
        self.max_borrowable_at(self.kv_active_bytes, self.vision_active_bytes)
    }

    /// Additional bytes available to borrow right now.
    pub fn available_to_borrow(&self) -> u64 {
        self.max_borrowable_total().saturating_sub(self.borrowed_bytes)
    }

    /// Borrows up to `requested` bytes from idle KV/vision headroom and returns
    /// the exact byte count granted.
    pub fn borrow(&mut self, requested: u64) -> u64 {
        let granted = requested.min(self.available_to_borrow());
        self.borrowed_bytes = self.borrowed_bytes.saturating_add(granted);
        granted
    }

    /// Returns up to `bytes` of previously borrowed memory to the pool and
    /// returns the exact byte count returned.
    pub fn return_borrowed(&mut self, bytes: u64) -> u64 {
        let returned = bytes.min(self.borrowed_bytes);
        self.borrowed_bytes -= returned;
        returned
    }

    /// Exact borrowed bytes that must be reclaimed BEFORE growing active KV
    /// usage to `new_kv_active`.
    pub fn reclaim_needed_for_kv(&self, new_kv_active: u64) -> u64 {
        let allowed = self.max_borrowable_at(new_kv_active, self.vision_active_bytes);
        self.borrowed_bytes.saturating_sub(allowed)
    }

    /// Exact borrowed bytes that must be reclaimed BEFORE activating a vision
    /// pass needing `new_vision_active` bytes.
    pub fn reclaim_needed_for_vision(&self, new_vision_active: u64) -> u64 {
        let allowed = self.max_borrowable_at(self.kv_active_bytes, new_vision_active);
        self.borrowed_bytes.saturating_sub(allowed)
    }

    /// Checks that growing active KV usage to `new_kv_active` fits within the
    /// hard budget once borrowed memory is reclaimed (using checked arithmetic
    /// to prevent overflow masking).
    pub fn can_fit_kv(&self, new_kv_active: u64) -> anyhow::Result<()> {
        let required = self
            .fixed_resident_bytes
            .checked_add(self.base_slab_bytes)
            .and_then(|v| v.checked_add(new_kv_active))
            .and_then(|v| v.checked_add(self.vision_active_bytes))
            .and_then(|v| v.checked_add(self.safety_margin_bytes))
            .ok_or_else(|| {
                anyhow::anyhow!("KV footprint {new_kv_active} B overflows budget")
            })?;
        anyhow::ensure!(
            required <= self.total_budget_bytes,
            "KV footprint {new_kv_active} B exceeds total budget ({required} B > {} B)",
            self.total_budget_bytes
        );
        Ok(())
    }

    /// Checks that activating a vision pass needing `new_vision_active` bytes
    /// fits within the hard budget once borrowed memory is reclaimed.
    pub fn can_fit_vision(&self, new_vision_active: u64) -> anyhow::Result<()> {
        let required = self
            .fixed_resident_bytes
            .checked_add(self.base_slab_bytes)
            .and_then(|v| v.checked_add(self.kv_active_bytes))
            .and_then(|v| v.checked_add(new_vision_active))
            .and_then(|v| v.checked_add(self.safety_margin_bytes))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "vision footprint {new_vision_active} B overflows budget"
                )
            })?;
        anyhow::ensure!(
            required <= self.total_budget_bytes,
            "vision footprint {new_vision_active} B exceeds total budget ({required} B > {} B)",
            self.total_budget_bytes
        );
        Ok(())
    }

    /// Commits a new active KV footprint. Fails if borrowed memory has not been
    /// reclaimed first or if the new KV footprint exceeds the hard budget.
    pub fn set_kv_active(&mut self, new_kv_active: u64) -> anyhow::Result<()> {
        let need = self.reclaim_needed_for_kv(new_kv_active);
        anyhow::ensure!(
            need == 0,
            "cannot grow KV to {new_kv_active} B before reclaiming {need} B of borrowed expert cache"
        );
        let required = self
            .fixed_resident_bytes
            .checked_add(self.base_slab_bytes)
            .and_then(|v| v.checked_add(new_kv_active))
            .and_then(|v| v.checked_add(self.vision_active_bytes))
            .and_then(|v| v.checked_add(self.borrowed_bytes))
            .and_then(|v| v.checked_add(self.safety_margin_bytes))
            .ok_or_else(|| {
                anyhow::anyhow!("KV footprint {new_kv_active} B overflows budget")
            })?;
        anyhow::ensure!(
            required <= self.total_budget_bytes,
            "KV footprint {new_kv_active} B exceeds total budget ({required} B > {} B)",
            self.total_budget_bytes
        );
        self.kv_active_bytes = new_kv_active;
        Ok(())
    }

    /// Commits a new active vision footprint. Fails if borrowed memory has not
    /// been reclaimed first or if the new vision footprint exceeds the hard budget.
    pub fn set_vision_active(&mut self, new_vision_active: u64) -> anyhow::Result<()> {
        let need = self.reclaim_needed_for_vision(new_vision_active);
        anyhow::ensure!(
            need == 0,
            "cannot activate {new_vision_active} B vision before reclaiming {need} B of borrowed expert cache"
        );
        let required = self
            .fixed_resident_bytes
            .checked_add(self.base_slab_bytes)
            .and_then(|v| v.checked_add(self.kv_active_bytes))
            .and_then(|v| v.checked_add(new_vision_active))
            .and_then(|v| v.checked_add(self.borrowed_bytes))
            .and_then(|v| v.checked_add(self.safety_margin_bytes))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "vision footprint {new_vision_active} B overflows budget"
                )
            })?;
        anyhow::ensure!(
            required <= self.total_budget_bytes,
            "vision footprint {new_vision_active} B exceeds total budget ({required} B > {} B)",
            self.total_budget_bytes
        );
        self.vision_active_bytes = new_vision_active;
        Ok(())
    }

    /// Whether the hard memory invariant holds (`committed + safety_margin <= total_budget`).
    pub fn invariant_holds(&self) -> bool {
        self.total_committed_bytes().saturating_add(self.safety_margin_bytes)
            <= self.total_budget_bytes
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/memory.rs"]
mod tests;
