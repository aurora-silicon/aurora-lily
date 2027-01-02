//! The expert cache for machines whose memory cannot hold every routed
//! expert (`docs/low-ram-experts.md`): one slab of expert slots on the GPU
//! that every MoE layer's kernels read through a per-layer slot table, and
//! the host side that fills slots from the checkpoint files and resolves
//! misses while a pass waits.
//!
//! A slot holds one expert's three projections in the layout the gather
//! kernels and the grouped GEMM read for a layer's own stacked experts, so
//! the slab is those stacks with `n_slots` experts instead of `E`, shared
//! by all layers: layer `l`'s `MoeWeights` views the slab and carries the
//! table `slot_of[l]` (`U32 [E]`, [`NONE`] where the expert is not
//! resident) that `moe_ffn` remaps the routed ids through.
//!
//! The protocol per cached MoE layer of a pass: after the router's top-k
//! the pass signals `routed` to a sequence number and waits on `ready` for
//! the same number before the remap. A service thread takes the requests
//! in order, waits for the GPU's signal, reads the routed ids from the
//! shared indices buffer, loads every missing expert into a slot chosen by
//! [`SlotPolicy`] (writing the evicted expert's table entry to [`NONE`]
//! and the loaded one's to its slot), and signals `ready`. The GPU is
//! stalled at the wait meanwhile, so no kernel reads a slot being
//! refilled. A prefill pass is gated instead
//! ([`crate::metal::ComputePass::gate_host_waits`]): what follows a layer's
//! wait is submitted only once `ready` is signalled, because a queue wait
//! that blocks for seconds is released by Metal on its own, and the waits
//! of a long prefill add up to that (`docs/low-ram-experts.md`).
//!
//! A split request ([`ExpertCacheLink::enqueue_split`]) raises `ready` twice:
//! first with the resident experts looked up, so the GPU runs them during
//! the read, then with the missing ones loaded. Their slots go to a table of
//! their own and reach `slot_of[l]` when the next request shows the layer
//! has finished.
//!
//! The service thread also keeps [`LiveUsage`]: every resolved expert is
//! counted (decode-time and prefill-time apart), every
//! [`PROMOTE_EVERY`] resolutions the cold experts that out-earned the
//! least-used pinned ones take over their pinned role (no data moves),
//! and the counts, merged with the loaded ranking, are written to the
//! usage file every [`PERSIST_SECS`] and at drop, so the next load places
//! experts by what this machine ran. `LILY_EXPERT_ADAPT=0` keeps the
//! counts but never promotes.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;

use anyhow::{Context, Result, ensure};

use super::expert_prefetch::{
    Launch, PrefetchCounts, PrefetchSetup, Prefetcher, Read, Reads,
};
use super::expert_store::{
    EvictedSlot, ExpertStore, GGUF_REGIONS, GgufExpertStore, LiveUsage, Lookup,
    REGIONS, SlotPolicy, UsageRanking,
};
use crate::config::QuantizationConfig;
use crate::engine::LoadOptions;
use crate::engine::memory::IdleMemoryPool;
use crate::kernels::qwen_gguf::QWeight;
use crate::metal::{
    ComputePass, Grid, Kernel, MetalContext, MslVersion, PassCheck, SharedEvent,
};
use crate::tensor::{DType, Tensor};
use crate::weights::QuantWeights;

pub(crate) mod lend;
pub(crate) mod plan;

use lend::{ExpertLender, LentLayer};
use plan::BorrowPlan;

/// Outcome of a dynamic borrow expand or pressure-triggered shrink step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BorrowDelta {
    /// Positive when slots were added; negative when slots were reclaimed.
    pub slots_delta: isize,
    /// Positive when bytes were borrowed; negative when bytes were returned.
    pub bytes_delta: i64,
    /// `(slot, evicted_expert)` pairs cleared during a shrink.
    pub evicted: Vec<EvictedSlot>,
}

/// Snapshot of [`ExpertBorrowManager`] accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertBorrowStats {
    pub base_slots: usize,
    pub active_slots: usize,
    pub borrowed_slots: usize,
    pub borrowed_bytes: u64,
    pub idle_kv_bytes: u64,
    pub idle_vision_bytes: u64,
    pub reclaims: u64,
    pub evicted_experts: u64,
}

/// Coordinates dynamic [`ExpertCache`] borrowing of idle KV cache and vision
/// tower headroom on memory-constrained Macs (16–36 GB).
///
/// Expands [`SlotPolicy`] + [`LiveUsage`] into unused KV/vision bytes to keep
/// more hot experts resident while contexts are short and no vision pass runs,
/// and deterministically shrinks/evicts borrowed slots (clearing GPU slot table
/// entries via the caller's callback) BEFORE a KV growth or vision pass commits
/// its allocation.
pub struct ExpertBorrowManager {
    pool: IdleMemoryPool,
    plan: BorrowPlan,
    kv_reserved_bytes: u64,
    vision_reserved_bytes: u64,
    reclaims: u64,
    evicted_experts: u64,
}

impl ExpertBorrowManager {
    pub fn new(pool: IdleMemoryPool, plan: BorrowPlan) -> Self {
        let kv_reserved_bytes =
            pool.kv_active_bytes().saturating_add(pool.idle_kv_bytes());
        let vision_reserved_bytes =
            pool.vision_active_bytes().saturating_add(pool.idle_vision_bytes());
        Self {
            pool,
            plan,
            kv_reserved_bytes,
            vision_reserved_bytes,
            reclaims: 0,
            evicted_experts: 0,
        }
    }

    pub fn pool(&self) -> &IdleMemoryPool {
        &self.pool
    }

    pub fn kv_reserved_bytes(&self) -> u64 {
        self.kv_reserved_bytes
    }

    pub fn vision_reserved_bytes(&self) -> u64 {
        self.vision_reserved_bytes
    }

    pub fn plan(&self) -> BorrowPlan {
        self.plan
    }

    pub fn stats(&self, policy: &SlotPolicy) -> ExpertBorrowStats {
        ExpertBorrowStats {
            base_slots: self.plan.base_slots,
            active_slots: policy.n_slots(),
            borrowed_slots: policy.borrowed_slots(),
            borrowed_bytes: self.pool.borrowed_bytes(),
            idle_kv_bytes: self.pool.idle_kv_bytes(),
            idle_vision_bytes: self.pool.idle_vision_bytes(),
            reclaims: self.reclaims,
            evicted_experts: self.evicted_experts,
        }
    }

    /// Expands `policy` and `usage` into any currently idle KV/vision headroom,
    /// borrowing exact slot-aligned bytes from [`IdleMemoryPool`].
    pub fn expand_into_idle(
        &mut self,
        policy: &mut SlotPolicy,
        usage: &mut LiveUsage,
    ) -> Result<BorrowDelta> {
        let avail = self.pool.available_to_borrow();
        let add = self.plan.slots_for_bytes(policy.n_slots(), avail);
        if add == 0 {
            return Ok(BorrowDelta::default());
        }
        let need_bytes = self.plan.bytes_for_slots(add);
        let granted = self.pool.borrow(need_bytes);
        ensure!(
            granted == need_bytes,
            "idle memory pool granted {granted} B for {add} slots needing {need_bytes} B"
        );
        let added = match policy.grow_borrowed(add, false) {
            Ok(added) => added,
            Err(err) => {
                self.pool.return_borrowed(granted);
                return Err(err);
            }
        };
        usage.resize_slots(policy.n_slots());
        debug_assert!(self.pool.invariant_holds());
        Ok(BorrowDelta {
            slots_delta: added as isize,
            bytes_delta: granted as i64,
            evicted: Vec::new(),
        })
    }

    /// Deterministically shrinks borrowed slots to reclaim at least
    /// `reclaim_bytes`, clearing each evicted expert's slot-table entry via
    /// `clear_table` before returning the bytes to [`IdleMemoryPool`].
    fn shrink_by_bytes(
        &mut self,
        reclaim_bytes: u64,
        policy: &mut SlotPolicy,
        usage: &mut LiveUsage,
        busy_from: Option<u64>,
        mut clear_table: impl FnMut(usize, usize),
    ) -> Result<BorrowDelta> {
        let drop_slots =
            self.plan.slots_to_reclaim(policy.borrowed_slots(), reclaim_bytes);
        if drop_slots == 0 {
            return Ok(BorrowDelta::default());
        }
        let evicted = policy.shrink_borrowed(drop_slots, busy_from)?;
        for &(_, held) in &evicted {
            if let Some((l, e)) = held {
                clear_table(l, e);
                self.evicted_experts += 1;
            }
        }
        usage.resize_slots(policy.n_slots());
        let freed_bytes = self.plan.bytes_for_slots(evicted.len());
        let returned = self.pool.return_borrowed(freed_bytes);
        self.reclaims += 1;
        debug_assert!(self.pool.invariant_holds());
        Ok(BorrowDelta {
            slots_delta: -(evicted.len() as isize),
            bytes_delta: -(returned as i64),
            evicted,
        })
    }

    /// Reclaims any conflicting borrowed expert slots BEFORE committing a KV
    /// cache resize to `new_kv_active`. If KV shrank, expands into newly freed
    /// headroom instead.
    pub fn prepare_kv_bytes(
        &mut self,
        new_kv_active: u64,
        policy: &mut SlotPolicy,
        usage: &mut LiveUsage,
        busy_from: Option<u64>,
        clear_table: impl FnMut(usize, usize),
    ) -> Result<BorrowDelta> {
        // Validate hard budget before evicting any borrowed slots so an
        // impossible KV request never destroys warm borrowed experts.
        self.pool.can_fit_kv(new_kv_active)?;
        let need = self.pool.reclaim_needed_for_kv(new_kv_active);
        if need > 0 {
            let delta =
                self.shrink_by_bytes(need, policy, usage, busy_from, clear_table)?;
            self.pool.set_kv_active(new_kv_active)?;
            return Ok(delta);
        }
        self.pool.set_kv_active(new_kv_active)?;
        self.expand_into_idle(policy, usage)
    }

    /// Reclaims any conflicting borrowed expert slots BEFORE activating a
    /// vision pass needing `new_vision_active` bytes. When `new_vision_active`
    /// drops (for example back to `0` after image encoding finishes), expands
    /// back into the freed headroom.
    pub fn prepare_vision_bytes(
        &mut self,
        new_vision_active: u64,
        policy: &mut SlotPolicy,
        usage: &mut LiveUsage,
        busy_from: Option<u64>,
        clear_table: impl FnMut(usize, usize),
    ) -> Result<BorrowDelta> {
        // Validate hard budget before evicting any borrowed slots so an
        // impossible vision request leaves warm borrowed experts intact.
        self.pool.can_fit_vision(new_vision_active)?;
        let need = self.pool.reclaim_needed_for_vision(new_vision_active);
        if need > 0 {
            let delta =
                self.shrink_by_bytes(need, policy, usage, busy_from, clear_table)?;
            self.pool.set_vision_active(new_vision_active)?;
            return Ok(delta);
        }
        self.pool.set_vision_active(new_vision_active)?;
        self.expand_into_idle(policy, usage)
    }
}

/// Memory budget inputs for configuring dynamic [`ExpertBorrowManager`]
/// headroom on an active [`ExpertCache`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct BorrowBudget {
    pub total_budget_bytes: u64,
    pub fixed_resident_bytes: u64,
    pub kv_reserved_bytes: u64,
    pub vision_reserved_bytes: u64,
    pub safety_margin_bytes: u64,
}

/// Validated dynamic borrow initialization attached to an [`ExpertCache`]
/// before its worker thread starts.
pub(crate) struct BorrowInit {
    pub bucket: usize,
    pub pool: IdleMemoryPool,
    pub plan: BorrowPlan,
}

enum BorrowControl {
    Expand,
    PrepareKv {
        new_kv_active: u64,
        busy_from: Option<u64>,
    },
    PrepareVision {
        new_vision_active: u64,
        busy_from: Option<u64>,
    },
    /// Give a layer (its number in the model) a block of its own ([`lend`]).
    Lend(usize, GgufSlabPointers),
    /// Move the layer back to the slab.
    Reclaim(usize),
    Stats,
}

enum BorrowReply {
    Delta(BorrowDelta),
    /// The layer reads its experts where it was asked to.
    Moved,
    Stats(Option<ExpertBorrowStats>),
}

struct ControlRequest {
    op: BorrowControl,
    reply: std::sync::mpsc::SyncSender<Result<BorrowReply>>,
}

thread_local! {
    /// Active thread-local borrow service for the single-instance low-RAM
    /// [`ExpertCache`], registered ONLY when an `ExpertCache` attaches an
    /// [`ExpertBorrowManager`] and cleared automatically on [`ExpertCache::drop`].
    /// Resident models (where `expert_cache` is `None`) never touch this slot.
    static ACTIVE_BORROW: RefCell<Option<Weak<Service>>> = const { RefCell::new(None) };
}

fn register_active_borrow(service: &Arc<Service>) {
    ACTIVE_BORROW.with(|slot| {
        *slot.borrow_mut() = Some(Arc::downgrade(service));
    });
}

fn unregister_active_borrow(service: &Arc<Service>) {
    ACTIVE_BORROW.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|cur| Arc::ptr_eq(&cur, service))
        {
            *guard = None;
        }
    });
}

fn active_borrow_service() -> Option<Arc<Service>> {
    ACTIVE_BORROW.with(|slot| slot.borrow().as_ref().and_then(Weak::upgrade))
}

/// Returns whether a live low-RAM [`ExpertCache`] with dynamic borrowing is
/// registered on the current thread (fast single TLS check; always `false`
/// on resident models).
pub(crate) fn has_active_borrow() -> bool {
    ACTIVE_BORROW.with(|slot| slot.borrow().is_some())
}

/// Ensures `state_id` is registered in the active borrow service with
/// `initial_bytes` on first touch. Steady-state decode steps on the active
/// state take a single relaxed atomic check with zero locking or worker IPC.
pub(crate) fn ensure_active_state_kv_registered(
    state_id: u64,
    initial_bytes: u64,
) -> Result<Option<BorrowDelta>> {
    let Some(service) = active_borrow_service() else {
        return Ok(None);
    };
    service.ensure_state_kv_registered(state_id, initial_bytes)
}

/// Updates the accounted KV bytes of `state_id` (`0` removes the state on
/// drop) and synchronizes the aggregate live KV total across all overlapping
/// states with the active thread-local [`ExpertCache`] borrow worker.
pub(crate) fn set_active_state_kv_bytes(
    state_id: u64,
    bytes: u64,
) -> Result<Option<BorrowDelta>> {
    let Some(service) = active_borrow_service() else {
        return Ok(None);
    };
    Ok(Some(service.set_state_kv_bytes(state_id, bytes)?))
}

/// Notifies the active thread-local [`ExpertCache`] borrow manager before a
/// KV cache resize commits `new_kv_active` bytes. Returns `Ok(None)` with zero
/// synchronization when no borrow-enabled `ExpertCache` is active.
#[allow(dead_code)]
pub(crate) fn prepare_active_kv_bytes(
    new_kv_active: u64,
) -> Result<Option<BorrowDelta>> {
    let Some(service) = active_borrow_service() else {
        return Ok(None);
    };
    match service
        .send_control(BorrowControl::PrepareKv { new_kv_active, busy_from: None })?
    {
        BorrowReply::Delta(delta) => Ok(Some(delta)),
        _ => Ok(None),
    }
}

/// Notifies the active thread-local [`ExpertCache`] borrow manager before or
/// after a vision pass needing `new_vision_active` bytes.
#[allow(dead_code)]
pub(crate) fn prepare_active_vision_bytes(
    new_vision_active: u64,
) -> Result<Option<BorrowDelta>> {
    let Some(service) = active_borrow_service() else {
        return Ok(None);
    };
    match service.send_control(BorrowControl::PrepareVision {
        new_vision_active,
        busy_from: None,
    })? {
        BorrowReply::Delta(delta) => Ok(Some(delta)),
        _ => Ok(None),
    }
}

/// Snapshot of the active thread-local [`ExpertBorrowManager`] stats, if any.
#[allow(dead_code)]
pub(crate) fn active_borrow_stats() -> Option<ExpertBorrowStats> {
    let service = active_borrow_service()?;
    match service.send_control(BorrowControl::Stats).ok()? {
        BorrowReply::Stats(stats) => stats,
        _ => None,
    }
}

/// The slot-table entry of an expert that is not resident.
pub const NONE: u32 = u32::MAX;

/// One layer's request for a pass: the routed ids sit at `ids` (a shared
/// buffer the GPU wrote before signalling `seq`).
#[derive(Clone, Copy)]
struct Request {
    seq: u64,
    /// Immutable GGUF buckets can share a later visit's handshake. Keep
    /// individual sequence numbers for cancellation, usage and promotion.
    signal_seq: u64,
    /// The value `ready` takes once the hits are published, for a split
    /// request ([`ExpertCacheLink::enqueue_split`]).
    hits_seq: Option<u64>,
    layer: usize,
    ids: usize,
    count: usize,
    /// The position of the pass's first row, for a decode or verify pass
    /// ([`ExpertCacheLink::set_position`]); `None` for prefill.
    pos: Option<usize>,
    /// The pass posts to the [`DirectLane`] and polls it for the answer,
    /// instead of signalling `routed` and waiting for `ready`.
    direct: bool,
    /// The next layer's predicted experts, written with `ids`.
    ahead: Option<Ahead>,
}

/// What a pass predicts a later layer will route to
/// ([`ExpertCacheLink::enqueue_ahead`]).
#[derive(Clone, Copy)]
struct Ahead {
    layer: usize,
    ids: usize,
    count: usize,
}

/// Experts of the next layer predicted per row, for a GGUF cache's prefetch
/// (`LILY_EXPERT_LOOKAHEAD`, 0 turns it off). As many as a row routes to by
/// default.
pub(crate) fn lookahead_picks(top_k: usize, experts: usize) -> usize {
    static PICKS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    PICKS
        .get_or_init(|| std::env::var("LILY_EXPERT_LOOKAHEAD").ok()?.parse().ok())
        .unwrap_or(top_k)
        .min(experts)
        .min(crate::kernels::moe::ROUTER_MAX_K)
}

/// Lookahead reads in flight at most. A layer rarely misses more than a few
/// experts, and the drive serves about four at once with little queueing.
const LOOKAHEAD_DEPTH: usize = 4;

/// Cache lines an answer is written to, one per look of the waiting kernel.
const LANE_LINES: usize = 184;
/// Bytes from one answer line to the next (the GPU's cache line).
const LANE_LINE_BYTES: usize = 128;
/// Answers in the ring: more than the layers of the passes in flight.
const LANE_ANSWERS: usize = 256;
/// Ids a request can post.
const LANE_IDS: usize = 256;
/// Offset of the word in which the waiting kernel records that it gave up.
const LANE_FAILED: usize = LANE_IDS * 4;
/// Bytes before the answers: the posted ids and the failed word.
const LANE_HEAD_BYTES: usize = LANE_FAILED + LANE_LINE_BYTES;
/// An answer slower than this sends the next [`LANE_REST`] requests through
/// the events. The driver gives a job about two seconds and a direct pass is
/// one job, so its layers' waits add up, where the events end the job at each
/// layer.
const LANE_SLOW: std::time::Duration = std::time::Duration::from_millis(20);
/// About a hundred tokens of a 40-layer model.
const LANE_REST: u64 = 4096;

/// The words through which a running pass asks the cache thread for a layer's
/// experts and learns that they are loaded. Ending the command buffer at each
/// layer, waiting for its completion and submitting the next one costs about
/// 110 us per layer, 4.4 ms of a 22 ms token; this costs a few microseconds
/// (2026-12-28, M5 Pro). The order of events is the same: the GPU does not
/// pass the layer before the thread has answered.
struct DirectLane {
    /// Faults the context when the kernel gave up on an answer: the pass ran
    /// on without its experts, so no result of it may be used. It reads `words`
    /// through a pointer, so it is declared, and dropped, before them.
    _check: PassCheck,
    words: Tensor,
    post: Kernel,
    wait: Kernel,
}

/// [`DirectLane`] as the cache thread sees it.
#[derive(Clone)]
struct LaneHost {
    words: usize,
}

impl DirectLane {
    /// `None` when turned off (`LILY_EXPERT_DIRECT=0`), and under the
    /// per-kernel profile, which submits every dispatch alone.
    fn new(ctx: &MetalContext) -> Result<Option<Self>> {
        if std::env::var("LILY_EXPERT_DIRECT").as_deref() == Ok("0") || ctx.profiling()
        {
            return Ok(None);
        }
        let bytes = LANE_HEAD_BYTES + LANE_ANSWERS * LANE_LINES * LANE_LINE_BYTES;
        let words = Tensor::zeros(ctx, &[bytes / 4], DType::U32)?;
        let host = LaneHost { words: words.contents_ptr() as usize };
        let check: PassCheck = Arc::new(move || {
            host.gave_up().then(|| {
                "an expert read took longer than a running pass can wait".to_owned()
            })
        });
        ctx.watch(&check);
        Ok(Some(Self {
            words,
            post: ctx.pipeline("expert_cache_post", WARM_SRC, MslVersion::V3_1)?,
            wait: ctx.pipeline("expert_cache_await", WARM_SRC, MslVersion::V3_1)?,
            _check: check,
        }))
    }

    fn host(&self) -> LaneHost {
        LaneHost { words: self.words.contents_ptr() as usize }
    }

    const ONE: Grid = Grid::Threads { grid: (1, 1, 1), threadgroup: (1, 1, 1) };

    fn encode_post(
        &self,
        pass: &ComputePass<'_>,
        seq: u64,
        (ids, count): (&Tensor, usize),
        ahead: Option<(&Tensor, usize)>,
    ) -> Result<()> {
        let (ahead_ids, ahead_count) = ahead.unwrap_or((ids, 0));
        pass.dispatch_at(
            &self.post,
            &[self.words.binding(), ids.binding(), ahead_ids.binding()],
            &[
                &LaneHost::tag(seq).to_ne_bytes(),
                &(count as u32).to_ne_bytes(),
                &(ahead_count as u32).to_ne_bytes(),
            ],
            Self::ONE,
        )?;
        pass.publish()
    }

    fn encode_wait(&self, pass: &ComputePass<'_>, seq: u64) -> Result<()> {
        let (buffer, base) = self.words.binding();
        pass.dispatch_at(
            &self.wait,
            &[(buffer, base + LaneHost::answer(seq)), (buffer, base + LANE_FAILED)],
            &[&(seq as u32).to_ne_bytes(), &(LANE_LINES as u32).to_ne_bytes()],
            Self::ONE,
        )
    }
}

impl LaneHost {
    fn answer(seq: u64) -> usize {
        LANE_HEAD_BYTES + (seq as usize % LANE_ANSWERS) * LANE_LINES * LANE_LINE_BYTES
    }

    fn word(&self, offset: usize) -> &AtomicU32 {
        // SAFETY: an aligned word of the lane's buffer, which the cache keeps
        // until the thread has been joined; the GPU accesses it atomically.
        unsafe { &*((self.words + offset) as *const AtomicU32) }
    }

    /// What marks request `seq`'s ids. Never 0, which marks a taken word.
    fn tag(seq: u64) -> u32 {
        (seq % 0xffff) as u32 + 1
    }

    /// Takes the `count` ids of request `seq`; false while a word of them has
    /// not arrived. Taken words are cleared, so none is left to match when the
    /// tags come round again; the pass posts no more before its answer.
    #[cfg(test)]
    fn take(&self, seq: u64, ids: &mut Vec<u32>, count: usize) -> bool {
        let mut ahead = Vec::new();
        self.take_with_ahead(seq, ids, count, &mut ahead, 0, usize::MAX)
    }

    /// Like [`Self::take`], also taking `ahead_count` predicted ids packed
    /// directly after `ids` (filtered to `< experts`) so both arrive under the
    /// same tagged release/acquire handshake.
    fn take_with_ahead(
        &self,
        seq: u64,
        ids: &mut Vec<u32>,
        count: usize,
        ahead_ids: &mut Vec<u32>,
        ahead_count: usize,
        experts: usize,
    ) -> bool {
        let tag = Self::tag(seq);
        let total = count + ahead_count;
        ids.clear();
        ahead_ids.clear();
        for i in 0..total {
            let word = self.word(i * 4).load(Ordering::Acquire);
            if word >> 16 != tag {
                return false;
            }
            let id = word & 0xffff;
            if i < count {
                ids.push(id);
            } else if (id as usize) < experts {
                ahead_ids.push(id);
            }
        }
        for i in 0..total {
            self.word(i * 4).store(0, Ordering::Relaxed);
        }
        true
    }

    fn signal(&self, seq: u64) {
        let base = Self::answer(seq);
        for line in 0..LANE_LINES {
            self.word(base + line * LANE_LINE_BYTES)
                .store(seq as u32, Ordering::Release);
        }
    }

    fn gave_up(&self) -> bool {
        self.word(LANE_FAILED).load(Ordering::Acquire) != 0
    }
}

struct Service {
    requests: Mutex<VecDeque<Request>>,
    wake: Condvar,
    /// Synchronous dynamic-borrow control request processed by the worker
    /// thread while the GPU is at rest between passes.
    control: Mutex<Option<ControlRequest>>,
    has_control: AtomicBool,
    /// Per-state accounted KV bytes for live session states sharing this
    /// borrow service, so dropping an older/evicted state never zeroes out a
    /// surviving state's KV footprint.
    kv_states: Mutex<HashMap<u64, u64>>,
    /// Aggregate live KV bytes across all entries in `kv_states`.
    live_kv_bytes: AtomicU64,
    /// Most recently registered state ID for O(1) lock-free steady-state
    /// checks in [`Self::ensure_state_kv_registered`].
    last_registered_state: AtomicU64,
    /// Monotonic counter allocating unique borrow state IDs for states without
    /// an intrinsic ID (namespaced with the high bit set).
    next_state_id: AtomicU64,
    /// Sequence ranges (inclusive) of passes that were encoded but will
    /// never run (`QueuedRequests`), for the request the thread may already
    /// hold; queued ones are removed at cancellation. Pruned as served.
    cancelled: Mutex<Vec<(u64, u64)>>,
    stop: AtomicBool,
    lookups: AtomicU64,
    misses: AtomicU64,
    decode_lookups: AtomicU64,
    decode_misses: AtomicU64,
    promotions: AtomicU64,
    stale: AtomicU64,
    /// Resolutions the GPU did not wait for (see `serve`).
    released: AtomicU64,
    /// Requests skipped because their pass was dropped (`QueuedRequests`),
    /// counted at the thread, so the ones the queue purge did not catch.
    skipped: AtomicU64,
    /// Requests up to this one go through the events ([`LANE_SLOW`]).
    lane_rests_to: AtomicU64,
    /// What the prefetch from a prediction file did, if one is served.
    prefetch: Mutex<PrefetchCounts>,
}

impl Service {
    /// Forgets the requests with sequence numbers in `from..=to`: those
    /// still queued are dropped, and the one the thread may hold is skipped
    /// when it checks [`Self::is_cancelled`].
    fn cancel(&self, from: u64, to: u64) {
        let mut queue = self.requests.lock().unwrap_or_else(|e| e.into_inner());
        queue.retain(|r| r.seq < from || r.seq > to);
        drop(queue);
        let mut cancelled = self.cancelled.lock().unwrap_or_else(|e| e.into_inner());
        cancelled.push((from, to));
    }

    /// Whether the request after `last_seq`, of `count` ids, may go through
    /// the [`DirectLane`]: its ids fit there and the lane is not resting.
    fn lane_open(&self, last_seq: u64, count: usize) -> bool {
        count <= LANE_IDS && last_seq >= self.lane_rests_to.load(Ordering::Relaxed)
    }

    /// Rests the lane if its answer to request `seq` took longer than
    /// [`LANE_SLOW`].
    fn lane_answered(&self, seq: u64, took: std::time::Duration) {
        if took > LANE_SLOW {
            self.lane_rests_to.store(seq + LANE_REST, Ordering::Relaxed);
        }
    }

    /// Whether `seq` was cancelled. Requests are served in rising order, so
    /// ranges entirely below `seq` are pruned here.
    fn is_cancelled(&self, seq: u64) -> bool {
        let mut cancelled = self.cancelled.lock().unwrap_or_else(|e| e.into_inner());
        cancelled.retain(|&(_, to)| to >= seq);
        cancelled.iter().any(|&(from, to)| from <= seq && seq <= to)
    }

    /// Dispatches a synchronous borrow-control operation to the worker thread
    /// so `SlotPolicy`, `LiveUsage`, and GPU `slot_of` tables remain strictly
    /// single-owner with zero locking on the per-layer hot path.
    fn send_control(&self, op: BorrowControl) -> Result<BorrowReply> {
        let default_reply = |op: &BorrowControl| match op {
            BorrowControl::Stats => BorrowReply::Stats(None),
            _ => BorrowReply::Delta(BorrowDelta::default()),
        };
        if self.stop.load(Ordering::Acquire) {
            return Ok(default_reply(&op));
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let fallback = default_reply(&op);
        {
            let _queue = self.requests.lock().unwrap_or_else(|e| e.into_inner());
            if self.stop.load(Ordering::Acquire) {
                return Ok(fallback);
            }
            *self.control.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(ControlRequest { op, reply: tx });
            self.has_control.store(true, Ordering::Release);
        }
        self.wake.notify_one();
        match rx.recv() {
            Ok(res) => res,
            Err(_) => Ok(fallback),
        }
    }

    fn next_borrow_state_id(&self) -> u64 {
        (1u64 << 63) | self.next_state_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Updates the accounted KV footprint of `state_id` (`0` removes the state
    /// entry), recomputes the aggregate live KV bytes across all active
    /// states, and synchronizes the borrow worker with the aggregate total.
    fn set_state_kv_bytes(&self, state_id: u64, bytes: u64) -> Result<BorrowDelta> {
        let (prev, total) = {
            let mut map = self.kv_states.lock().unwrap_or_else(|e| e.into_inner());
            let prev = if bytes == 0 {
                map.remove(&state_id)
            } else {
                map.insert(state_id, bytes)
            };
            if prev.unwrap_or(0) == bytes {
                if bytes > 0 {
                    self.last_registered_state.store(state_id, Ordering::Relaxed);
                }
                return Ok(BorrowDelta::default());
            }
            let total = map.values().copied().fold(0u64, u64::saturating_add);
            self.live_kv_bytes.store(total, Ordering::Relaxed);
            if bytes > 0 {
                self.last_registered_state.store(state_id, Ordering::Relaxed);
            } else if self.last_registered_state.load(Ordering::Relaxed) == state_id {
                self.last_registered_state.store(0, Ordering::Relaxed);
            }
            (prev, total)
        };
        match self.send_control(BorrowControl::PrepareKv {
            new_kv_active: total,
            busy_from: None,
        }) {
            Ok(BorrowReply::Delta(delta)) => Ok(delta),
            Ok(_) => Ok(BorrowDelta::default()),
            Err(err) => {
                let mut map = self.kv_states.lock().unwrap_or_else(|e| e.into_inner());
                match prev {
                    Some(old) => {
                        map.insert(state_id, old);
                    }
                    None => {
                        map.remove(&state_id);
                    }
                }
                let restored = map.values().copied().fold(0u64, u64::saturating_add);
                self.live_kv_bytes.store(restored, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    fn ensure_state_kv_registered(
        &self,
        state_id: u64,
        initial_bytes: u64,
    ) -> Result<Option<BorrowDelta>> {
        if self.last_registered_state.load(Ordering::Relaxed) == state_id {
            return Ok(None);
        }
        let already = {
            let map = self.kv_states.lock().unwrap_or_else(|e| e.into_inner());
            map.contains_key(&state_id)
        };
        if already {
            self.last_registered_state.store(state_id, Ordering::Relaxed);
            return Ok(None);
        }
        Ok(Some(self.set_state_kv_bytes(state_id, initial_bytes)?))
    }

    #[cfg(test)]
    fn live_kv_bytes(&self) -> u64 {
        self.live_kv_bytes.load(Ordering::Relaxed)
    }
}

/// The requests a pass enqueued while it was encoded, held by a pass that
/// may never be committed (a verify pass prepared for one of several
/// outcomes). Dropped, it cancels them, so the service thread never resolves
/// a layer the GPU will not run with whatever the indices buffer holds at
/// the time; [`Self::keep`] lets them stand once the pass is committed.
// TODO: unused since verify passes are no longer encoded ahead (2026-10-19,
// `spec.rs`), as are `ExpertCacheLink::queued_since` and `last_seq`; remove
// them with the service's cancellation path and its counters once
// small-machine mode can be retested end to end.
pub struct QueuedRequests {
    service: Arc<Service>,
    from: u64,
    to: u64,
    armed: bool,
}

impl QueuedRequests {
    /// The pass was committed: its requests are served as encoded.
    pub fn keep(mut self) {
        self.armed = false;
    }
}

impl Drop for QueuedRequests {
    fn drop(&mut self) {
        if self.armed {
            self.service.cancel(self.from, self.to);
        }
    }
}

/// Counters of the cache's service so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    /// Distinct expert lookups and the misses among them, all passes.
    pub lookups: u64,
    pub misses: u64,
    /// The same for decode-class passes (batches of a few rows).
    pub decode_lookups: u64,
    pub decode_misses: u64,
    /// Cold experts promoted into the pinned set.
    pub promotions: u64,
    /// Requests of dropped passes the thread skipped (after the queue purge).
    pub skipped: u64,
    /// The prefetch from a prediction file (`expert_prefetch`), if served.
    pub prefetch: PrefetchCounts,
}

impl ExpertCacheStats {
    /// The counters since `earlier`.
    pub fn since(self, earlier: ExpertCacheStats) -> ExpertCacheStats {
        ExpertCacheStats {
            lookups: self.lookups - earlier.lookups,
            misses: self.misses - earlier.misses,
            decode_lookups: self.decode_lookups - earlier.decode_lookups,
            decode_misses: self.decode_misses - earlier.decode_misses,
            promotions: self.promotions - earlier.promotions,
            skipped: self.skipped - earlier.skipped,
            prefetch: self.prefetch.since(earlier.prefetch),
        }
    }

    fn rate(misses: u64, lookups: u64) -> f64 {
        100.0 * misses as f64 / lookups.max(1) as f64
    }

    /// `misses of lookups (x%), decode m of n (y%), p promotions, s skipped`,
    /// then the prefetch's counts when it read anything.
    pub fn describe(&self) -> String {
        let mut s = format!(
            "{} misses of {} lookups ({:.1}%), decode {} of {} ({:.1}%), {} promotions, {} skipped",
            self.misses,
            self.lookups,
            Self::rate(self.misses, self.lookups),
            self.decode_misses,
            self.decode_lookups,
            Self::rate(self.decode_misses, self.decode_lookups),
            self.promotions,
            self.skipped
        );
        if self.prefetch.tokens > 0 {
            s += &format!("; {}", self.prefetch.describe());
        }
        s
    }
}

/// Resolutions between promotion passes: about ten decoded tokens at 48
/// cached layers, or ten prefill chunks; a pass over the slots costs a
/// few tens of microseconds. The replays (`expert_replay`, `cache_replay`)
/// use it too.
pub(crate) const PROMOTE_EVERY: u64 = 480;
/// Seconds between writes of the usage file while serving.
const PERSIST_SECS: u64 = 300;
/// Routed ids per resolution up to which a pass counts as decode-class
/// (a step, a verify pass of a few rows), above it as prefill. The replays
/// (`expert_replay`, `cache_replay`) classify their requests by it too.
pub(crate) const DECODE_IDS: usize = 256;

/// What a cached layer's `MoeWeights` holds: the events of the protocol
/// and the request queue the service thread drains.
pub struct ExpertCacheLink {
    pub routed: SharedEvent,
    /// Watched ([`MetalContext::new_watched_event`]): a pass's waits on it
    /// are checked for having held until the service thread's signal.
    pub ready: SharedEvent,
    next_seq: Cell<u64>,
    service: Arc<Service>,
    /// What [`Self::set_position`] set.
    position: Cell<Option<usize>>,
    /// `None` when the service thread does not answer there.
    lane: Option<DirectLane>,
    /// `U32 [E]`: where a split request's misses landed
    /// ([`Self::enqueue_split`]). `None` when the service thread does not
    /// split requests.
    late_slots: Option<Tensor>,
}

/// The two halves of a split resolution ([`ExpertCacheLink::enqueue_split`]).
pub struct SplitRequest<'a> {
    /// `ready` reaches this once the resident experts are in the layer's
    /// slot table and every missing one reads [`NONE`] there.
    pub hits_seq: u64,
    /// The pass signals `routed` with this, and `ready` reaches it once the
    /// missing experts are loaded and `late_slots` names their slots.
    pub seq: u64,
    pub late_slots: &'a Tensor,
}

/// A request a pass has posted but not yet waited for
/// ([`ExpertCacheLink::encode_request`]).
#[must_use = "the pass must wait before it reads the experts"]
pub(crate) struct EncodedRequest {
    seq: u64,
    /// Answered in the [`DirectLane`] rather than through `ready`.
    direct: bool,
}

impl ExpertCacheLink {
    /// The passes encoded from now on are decode or verify passes whose
    /// first row is at `pos` (`None`: prefill): their requests carry it, so
    /// a prefetch from a prediction file (`expert_prefetch`) knows which
    /// row to read. Each pass's encoder sets it before its first layer.
    pub fn set_position(&self, pos: Option<usize>) {
        self.position.set(pos);
    }

    /// Registers the routing of `layer` held in `ids` (`count` `U32`s) and
    /// returns the sequence number the pass must signal `routed` and wait
    /// `ready` with. Sequence numbers rise in encode order, which is the
    /// queue's execution order.
    pub fn enqueue(&self, layer: usize, ids: &Tensor, count: usize) -> u64 {
        self.push(layer, (ids, count), 0, false, None)
    }

    /// [`Self::enqueue`] with the experts `(layer, ids, count)` a later layer
    /// is predicted to route to, which the pass writes before it signals
    /// `routed`. They are read in the background once this request is
    /// resolved. A wrong prediction costs a slot and a read, never the output.
    pub(crate) fn enqueue_ahead(
        &self,
        layer: usize,
        ids: &Tensor,
        count: usize,
        ahead: Option<(usize, &Tensor, usize)>,
    ) -> u64 {
        let ahead = ahead.map(|(layer, ids, count)| Ahead {
            layer,
            ids: ids.contents_ptr() as usize,
            count,
        });
        self.push(layer, (ids, count), 0, false, ahead)
    }

    /// [`Self::enqueue`] for a pass that goes on in the same command buffer:
    /// encodes the request, whose ids (and optional `ahead` predictions, when
    /// both fit in [`LANE_IDS`]) an earlier level wrote, and returns its
    /// sequence number for [`Self::encode_direct_wait`]. `None` when this
    /// cache answers only through the events.
    pub(crate) fn encode_direct_request(
        &self,
        pass: &ComputePass<'_>,
        layer: usize,
        ids: &Tensor,
        count: usize,
        ahead: Option<(usize, &Tensor, usize)>,
    ) -> Result<Option<u64>> {
        let open = self.service.lane_open(self.next_seq.get(), count);
        let Some(lane) = self.lane.as_ref().filter(|_| open) else {
            return Ok(None);
        };
        let ahead = ahead.filter(|&(_, _, ac)| count + ac <= LANE_IDS);
        let req_ahead = ahead.map(|(al, at, ac)| Ahead {
            layer: al,
            ids: at.contents_ptr() as usize,
            count: ac,
        });
        let post_ahead = ahead.map(|(_, at, ac)| (at, ac));
        let seq = self.push(layer, (ids, count), 0, true, req_ahead);
        pass.on_abandon(self.canceller(seq));
        lane.encode_post(pass, seq, (ids, count), post_ahead)?;
        Ok(Some(seq))
    }

    /// Holds the pass until request `seq` is answered; a level barrier must
    /// follow before anything reads the experts.
    pub(crate) fn encode_direct_wait(
        &self,
        pass: &ComputePass<'_>,
        seq: u64,
    ) -> Result<()> {
        let lane = self.lane.as_ref().context("the expert cache has no direct lane")?;
        lane.encode_wait(pass, seq)
    }

    /// Encodes the request for the `count` experts of `layer` in `ids`, which
    /// an earlier level wrote. A short pass goes on in the same command buffer
    /// ([`Self::encode_direct_request`]); any other, and one the lane does not
    /// take, ends it with a signal of `routed`. Independent work can follow
    /// before [`Self::encode_request_wait`].
    pub(crate) fn encode_request(
        &self,
        pass: &ComputePass<'_>,
        layer: usize,
        ids: &Tensor,
        count: usize,
    ) -> Result<EncodedRequest> {
        if pass.is_short()
            && let Some(seq) =
                self.encode_direct_request(pass, layer, ids, count, None)?
        {
            return Ok(EncodedRequest { seq, direct: true });
        }
        let seq = self.enqueue(layer, ids, count);
        pass.on_abandon(self.canceller(seq));
        pass.signal_event(&self.routed, seq)?;
        Ok(EncodedRequest { seq, direct: false })
    }

    /// Holds everything encoded after this point until `request` is answered.
    pub(crate) fn encode_request_wait(
        &self,
        pass: &ComputePass<'_>,
        request: EncodedRequest,
    ) -> Result<()> {
        let EncodedRequest { seq, direct } = request;
        if direct {
            self.encode_direct_wait(pass, seq)?;
            pass.memory_barrier()?;
        } else {
            pass.wait_event(&self.ready, seq)?;
        }
        pass.set_milestone(&self.ready, seq);
        Ok(())
    }

    /// Delays the signal by `later` visits in this pass. The caller must
    /// keep these IDs separate until that wait and defer only fully pinned
    /// GGUF buckets. Each visit still registers its own cancellation hook.
    pub(crate) fn enqueue_after(
        &self,
        layer: usize,
        ids: &Tensor,
        count: usize,
        later: usize,
    ) -> u64 {
        self.push(layer, (ids, count), later, false, None)
    }

    fn push(
        &self,
        layer: usize,
        (ids, count): (&Tensor, usize),
        later: usize,
        direct: bool,
        ahead: Option<Ahead>,
    ) -> u64 {
        let seq = self.next_seq.get() + 1;
        self.next_seq.set(seq);
        let request = Request {
            seq,
            signal_seq: seq + later as u64,
            hits_seq: None,
            layer,
            ids: ids.contents_ptr() as usize,
            count,
            pos: self.position.get(),
            direct,
            ahead,
        };
        self.push_request(request);
        seq
    }

    /// Like [`Self::enqueue`], but `ready` rises twice, so the pass can run
    /// the resident experts while the missing ones are read. The slot table
    /// keeps [`NONE`] for the missing ones until the layer has finished: a
    /// pass still reading the table must not find a slot whose bytes the
    /// host wrote after the pass was submitted. `None` when this cache's
    /// service thread does not split requests.
    pub fn enqueue_split(
        &self,
        layer: usize,
        ids: &Tensor,
        count: usize,
    ) -> Option<SplitRequest<'_>> {
        let late_slots = self.late_slots.as_ref()?;
        let hits_seq = self.next_seq.get() + 1;
        let seq = hits_seq + 1;
        self.next_seq.set(seq);
        self.push_request(Request {
            seq,
            signal_seq: seq,
            hits_seq: Some(hits_seq),
            layer,
            ids: ids.contents_ptr() as usize,
            count,
            pos: self.position.get(),
            direct: false,
            ahead: None,
        });
        Some(SplitRequest { hits_seq, seq, late_slots })
    }

    fn push_request(&self, request: Request) {
        self.service
            .requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(request);
        self.service.wake.notify_one();
    }

    /// Returns a callback that cancels `seq` if its pass is abandoned before
    /// submission, preventing the worker from dereferencing scratch pointers
    /// belonging to an uncommitted pass.
    pub fn canceller(&self, seq: u64) -> impl FnOnce() + Send + 'static {
        let service = self.service.clone();
        move || service.cancel(seq, seq)
    }

    /// Cancels every request the service thread has not served. For a GPU at
    /// rest: they are of passes that were encoded and not committed.
    fn cancel_unserved(&self) {
        self.service.cancel(0, self.next_seq.get());
    }

    /// The sequence number of the last request enqueued (0 before any).
    pub fn last_seq(&self) -> u64 {
        self.next_seq.get()
    }

    /// A handle on the requests enqueued since `first` (the value
    /// [`Self::last_seq`] returned plus one before the pass was encoded):
    /// `None` when the pass enqueued nothing.
    pub fn queued_since(&self, first: u64) -> Option<QueuedRequests> {
        let to = self.next_seq.get();
        (to >= first).then(|| QueuedRequests {
            service: self.service.clone(),
            from: first,
            to,
            armed: true,
        })
    }

    /// The counters so far.
    pub fn stats(&self) -> ExpertCacheStats {
        let s = &self.service;
        ExpertCacheStats {
            lookups: s.lookups.load(Ordering::Relaxed),
            misses: s.misses.load(Ordering::Relaxed),
            decode_lookups: s.decode_lookups.load(Ordering::Relaxed),
            decode_misses: s.decode_misses.load(Ordering::Relaxed),
            promotions: s.promotions.load(Ordering::Relaxed),
            skipped: s.skipped.load(Ordering::Relaxed),
            prefetch: *s.prefetch.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }
}

/// The slab's host addresses, for the service thread (safetensors affine).
#[derive(Clone, Copy)]
struct SlabPointers {
    regions: [usize; REGIONS],
    lens: [usize; REGIONS],
}

/// One GGUF quant-type bucket's slab host addresses, for the service thread.
#[derive(Clone, Copy)]
struct GgufSlabPointers {
    regions: [usize; GGUF_REGIONS],
    lens: [usize; GGUF_REGIONS],
}

/// One GGUF quant-type bucket's GPU slab (shared by every trunk MoE layer in
/// `layers`, all of which share the same `(gate_ty, up_ty, down_ty, cols)`).
/// When `up` is `None` (`region_lens[1] == 0`), `gate` holds fused
/// `ffn_gate_up_exps` (`n_slots * 2 * inter` rows).
struct GgufBucketSlab {
    gate: QWeight,
    up: Option<QWeight>,
    down: QWeight,
    n_slots: usize,
    layers: Vec<usize>,
    region_lens: [usize; GGUF_REGIONS],
}

impl GgufBucketSlab {
    fn pointers(&self) -> GgufSlabPointers {
        GgufSlabPointers {
            regions: [
                self.gate.t.contents_ptr() as usize,
                self.up.as_ref().map_or(0, |u| u.t.contents_ptr() as usize),
                self.down.t.contents_ptr() as usize,
            ],
            lens: self.region_lens,
        }
    }
}

struct AffineSlab {
    gate: QuantWeights,
    up: QuantWeights,
    down: QuantWeights,
    quant: QuantizationConfig,
}

enum CacheSlab {
    Affine(Box<AffineSlab>),
    Gguf { buckets: Vec<GgufBucketSlab>, layer_bucket: Vec<(usize, usize)> },
}

pub struct ExpertCache {
    slab: CacheSlab,
    /// Per layer, `U32 [E]`.
    slot_of: Vec<Tensor>,
    n_slots: usize,
    experts: usize,
    inter: usize,
    hidden: usize,
    link: Rc<ExpertCacheLink>,
    worker: Option<JoinHandle<UsageRanking>>,
    /// Where the live usage is persisted (`None`: not persisted).
    usage_out: Option<PathBuf>,
    /// Optional dynamic KV/vision borrow configuration consumed when the
    /// service thread starts.
    pending_borrow: Option<BorrowInit>,
    /// True while a live [`ExpertBorrowManager`] is active in the worker.
    borrow_active: bool,
    /// Layers in the order they are worth a block of idle KV memory.
    lend_order: Vec<usize>,
    /// Its blocks outlive the service thread, which `drop` joins first.
    lender: Option<Rc<ExpertLender>>,
}

/// GGUF placement and startup are independent of the projection layout.
/// Ranking dimensions come from the store, so a looped model counts each
/// physical layer once even when the graph visits it several times.
pub(crate) struct ExpertCacheBuilder<'a> {
    checkpoint: &'a Path,
    usage: Option<PathBuf>,
    usage_out: Option<PathBuf>,
    borrow_budget: Option<BorrowBudget>,
}

impl<'a> ExpertCacheBuilder<'a> {
    /// Qwen resolves the input override before choosing the checkpoint format.
    pub(crate) fn new(
        checkpoint: &'a Path,
        usage: Option<PathBuf>,
        usage_out: Option<PathBuf>,
    ) -> Self {
        let usage_out =
            std::env::var_os("LILY_EXPERT_USAGE_OUT").map(PathBuf::from).or(usage_out);
        Self { checkpoint, usage, usage_out, borrow_budget: None }
    }

    pub(crate) fn from_options(path: &'a Path, options: &LoadOptions) -> Self {
        let usage = std::env::var_os("LILY_EXPERT_USAGE")
            .map(PathBuf::from)
            .or_else(|| options.expert_usage.clone());
        Self::new(path, usage, options.expert_usage_out.clone())
    }

    /// Enables dynamic idle KV/vision borrowing on the built [`ExpertCache`]
    /// when sufficient slot headroom exists within the allocated slab.
    pub(crate) fn with_borrow_budget(mut self, budget: BorrowBudget) -> Self {
        self.borrow_budget = Some(budget);
        self
    }

    /// A saved ranking takes precedence over the shipped file. An explicit
    /// mismatch is an error, while automatic discovery can find a different
    /// model's counts in a shared directory.
    fn ranking(&self, layers: usize, experts: usize) -> Result<UsageRanking> {
        let path = self.usage.clone().or_else(|| {
            self.usage_out.clone().filter(|p| p.exists()).or_else(|| {
                let beside = self.checkpoint.parent()?.join("expert-usage.json");
                beside.exists().then_some(beside)
            })
        });
        let Some(path) = path else {
            return Ok(UsageRanking::uniform(layers, experts));
        };
        let loaded = UsageRanking::load(&path)
            .with_context(|| format!("expert usage {}", path.display()))?;
        if loaded.layers == layers && loaded.experts == experts {
            return Ok(loaded);
        }
        ensure!(
            self.usage.is_none(),
            "expert usage {} ({} layers, {} experts) does not match model ({layers} layers, {experts} experts)",
            path.display(),
            loaded.layers,
            loaded.experts,
        );
        eprintln!(
            "expert cache (GGUF): ignoring {} ({} layers, {} experts; model has {layers} layers, {experts} experts)",
            path.display(),
            loaded.layers,
            loaded.experts,
        );
        Ok(UsageRanking::uniform(layers, experts))
    }

    /// Allocate after validating the ranking, or take ownership of a slab
    /// already allocated by a loader that probes the device's memory ceiling.
    pub(crate) fn build(
        self,
        store: GgufExpertStore,
        memory_limit: Option<u64>,
        top_k: usize,
        allocate: impl FnOnce(&GgufExpertStore) -> Result<ExpertCache>,
    ) -> Result<ExpertCache> {
        if GgufExpertStore::resolve_nocache(memory_limit) {
            store.set_nocache(true)?;
        }
        let ranking = self.ranking(store.layers(), store.experts())?;
        let adapt = std::env::var("LILY_EXPERT_ADAPT").map_or(true, |v| v != "0");
        let half_life = std::env::var("LILY_EXPERT_HALF_LIFE")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(LiveUsage::HALF_LIFE_TOKENS);
        let lru_share = std::env::var("LILY_EXPERT_LRU_SHARE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok());
        let mut cache = allocate(&store)?;
        if let Some(budget) = self.borrow_budget
            && let Some(init) = cache.plan_gguf_borrow(budget)
        {
            cache = cache.with_borrow_init(init)?;
        }
        cache.fill_and_serve_gguf(
            store,
            &ranking,
            top_k,
            lru_share,
            half_life,
            adapt,
            self.usage_out,
        )?;
        Ok(cache)
    }

    /// Gemma and Inkling use the same fused gate/up layout and can allocate
    /// directly from the planned split. Keep their placement logs comparable.
    pub(crate) fn build_fused(
        self,
        ctx: &MetalContext,
        store: GgufExpertStore,
        memory_limit: Option<u64>,
        top_k: usize,
        slots: &[usize],
        name: &str,
    ) -> Result<ExpertCache> {
        let slab_bytes = store.slab_bytes(slots);
        let total = store.layers() * store.experts();
        let cache = self.build(store, memory_limit, top_k, |store| {
            ExpertCache::new_gguf(ctx, store, slots)
        })?;
        let chosen = cache.n_slots();
        eprintln!(
            "{name} expert cache: {chosen}/{total} slots ({:.1}% resident, {:.2} GiB slab)",
            100.0 * chosen as f64 / total.max(1) as f64,
            slab_bytes as f64 / (1u64 << 30) as f64,
        );
        Ok(cache)
    }
}

/// `direct` for a cache whose service thread answers in the [`DirectLane`].
/// `split_experts` is the expert count of a cache whose service thread
/// answers split requests.
fn new_link(
    ctx: &MetalContext,
    direct: bool,
    split_experts: Option<usize>,
) -> Result<Rc<ExpertCacheLink>> {
    let lane = if direct { DirectLane::new(ctx)? } else { None };
    let late_slots = split_experts
        .map(|experts| {
            let none = vec![NONE; experts];
            Tensor::from_bytes(ctx, bytemuck::cast_slice(&none), &[experts], DType::U32)
        })
        .transpose()?;
    Ok(Rc::new(ExpertCacheLink {
        lane,
        late_slots,
        routed: ctx.new_shared_event()?,
        ready: ctx.new_watched_event()?,
        next_seq: Cell::new(0),
        position: Cell::new(None),
        service: Arc::new(Service {
            requests: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
            control: Mutex::new(None),
            has_control: AtomicBool::new(false),
            kv_states: Mutex::new(HashMap::new()),
            live_kv_bytes: AtomicU64::new(0),
            last_registered_state: AtomicU64::new(0),
            next_state_id: AtomicU64::new(1),
            cancelled: Mutex::new(Vec::new()),
            stop: AtomicBool::new(false),
            lookups: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            decode_lookups: AtomicU64::new(0),
            decode_misses: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            released: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            lane_rests_to: AtomicU64::new(0),
            prefetch: Mutex::new(PrefetchCounts::default()),
        }),
    }))
}

fn alloc_slot_tables(
    ctx: &MetalContext,
    layers: usize,
    experts: usize,
) -> Result<Vec<Tensor>> {
    let none = vec![NONE; experts];
    (0..layers)
        .map(|_| {
            Tensor::from_bytes(ctx, bytemuck::cast_slice(&none), &[experts], DType::U32)
        })
        .collect()
}

impl ExpertCache {
    /// A slab of `n_slots` empty slots for `layers` MoE layers of `experts`
    /// experts with intermediate size `inter` over hidden size `hidden`,
    /// every slot table set to [`NONE`], with the protocol's events.
    pub fn new(
        ctx: &MetalContext,
        n_slots: usize,
        layers: usize,
        experts: usize,
        inter: usize,
        hidden: usize,
        quant: QuantizationConfig,
    ) -> Result<Self> {
        ensure!(n_slots > 0, "an expert cache needs at least one slot");
        ensure!(quant.bits == 4, "the expert cache is written for Q4 experts");
        let stack = |rows: usize, k: usize| -> Result<QuantWeights> {
            let words = k * quant.bits / 32;
            let groups = k / quant.group_size;
            Ok(QuantWeights {
                codes: Tensor::zeros(ctx, &[rows, words], DType::U32)?,
                scales: Tensor::zeros(ctx, &[rows, groups], DType::BF16)?,
                biases: Tensor::zeros(ctx, &[rows, groups], DType::BF16)?,
                group_size: quant.group_size,
                bits: quant.bits,
                lora: None,
            })
        };
        let slot_of = alloc_slot_tables(ctx, layers, experts)?;
        let link = new_link(ctx, false, None)?;
        Ok(Self {
            slab: CacheSlab::Affine(Box::new(AffineSlab {
                gate: stack(n_slots * inter, hidden)?,
                up: stack(n_slots * inter, hidden)?,
                down: stack(n_slots * hidden, inter)?,
                quant,
            })),
            slot_of,
            n_slots,
            experts,
            inter,
            hidden,
            link,
            worker: None,
            usage_out: None,
            pending_borrow: None,
            borrow_active: false,
            lend_order: Vec::new(),
            lender: None,
        })
    }

    /// Per-quant-type GPU slabs for a GGUF checkpoint's trunk MoE layers,
    /// sized to `bucket_slots[b]` slots per bucket in `store.buckets()`.
    pub fn new_gguf(
        ctx: &MetalContext,
        store: &GgufExpertStore,
        bucket_slots: &[usize],
    ) -> Result<Self> {
        ensure!(
            bucket_slots.len() == store.buckets().len(),
            "bucket slot count {} != {} GGUF buckets",
            bucket_slots.len(),
            store.buckets().len()
        );
        let (inter, hidden) = (store.inter(), store.hidden());
        let mut buckets = Vec::with_capacity(bucket_slots.len());
        let mut total_slots = 0usize;
        for (spec, &n_slots) in store.buckets().iter().zip(bucket_slots) {
            ensure!(n_slots > 0, "every GGUF expert bucket needs at least one slot");
            let fused_gate_up = spec.region_lens[1] == 0;
            let gate_rows =
                if fused_gate_up { n_slots * 2 * inter } else { n_slots * inter };
            let gate_buf =
                Tensor::zeros(ctx, &[n_slots * spec.region_lens[0]], DType::I8)?;
            let up = if fused_gate_up {
                None
            } else {
                let up_buf =
                    Tensor::zeros(ctx, &[n_slots * spec.region_lens[1]], DType::I8)?;
                Some(QWeight::new(up_buf, spec.up_ty, spec.gate_cols, n_slots * inter)?)
            };
            let down_buf =
                Tensor::zeros(ctx, &[n_slots * spec.region_lens[2]], DType::I8)?;
            let gate = QWeight::new(gate_buf, spec.gate_ty, spec.gate_cols, gate_rows)?;
            let down =
                QWeight::new(down_buf, spec.down_ty, spec.down_cols, n_slots * hidden)?;
            buckets.push(GgufBucketSlab {
                gate,
                up,
                down,
                n_slots,
                layers: spec.layers.clone(),
                region_lens: spec.region_lens,
            });
            total_slots += n_slots;
        }
        let slot_of = alloc_slot_tables(ctx, store.layers(), store.experts())?;
        let link = new_link(ctx, true, Some(store.experts()))?;
        Ok(Self {
            slab: CacheSlab::Gguf {
                buckets,
                layer_bucket: store.layer_bucket().to_vec(),
            },
            slot_of,
            n_slots: total_slots,
            experts: store.experts(),
            inter,
            hidden,
            link,
            worker: None,
            usage_out: None,
            pending_borrow: None,
            borrow_active: false,
            lend_order: Vec::new(),
            lender: None,
        })
    }

    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// Initial fill pins a whole quantization bucket permanently when
    /// every expert fits. Borrowed slots can be reclaimed after fill, so
    /// slab capacity alone cannot prove residency with borrowing active.
    pub(crate) fn fixed_gguf_layer(&self, layer: usize) -> bool {
        let CacheSlab::Gguf { buckets, layer_bucket } = &self.slab else {
            return false;
        };
        let bucket = &buckets[layer_bucket[layer].0];
        self.worker.is_some()
            && !self.borrow_active
            && bucket.n_slots == bucket.layers.len() * self.experts
    }

    pub fn layers(&self) -> usize {
        self.slot_of.len()
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Computes a safe [`BorrowInit`] for an affine [`ExpertCache`], strictly
    /// bounded by the allocated GPU slab capacity (`max_total_slots <= n_slots`)
    /// so borrowed slot indices can never exceed the backing GPU buffer.
    pub(crate) fn plan_affine_borrow(
        &self,
        budget: BorrowBudget,
    ) -> Option<BorrowInit> {
        let CacheSlab::Affine(_) = &self.slab else {
            return None;
        };
        let slot_bytes: u64 = self.region_lens().iter().map(|&n| n as u64).sum();
        let min_base = (2 * self.experts).max(1);
        plan_single_slab_borrow(0, self.n_slots, min_base, slot_bytes, 0, budget)
    }

    /// Computes a safe [`BorrowInit`] for the primary (largest) bucket of a
    /// GGUF [`ExpertCache`], strictly bounded by that bucket's allocated GPU
    /// slab capacity so borrowed slot indices can never exceed the GPU buffer.
    pub(crate) fn plan_gguf_borrow(&self, budget: BorrowBudget) -> Option<BorrowInit> {
        let CacheSlab::Gguf { buckets, .. } = &self.slab else {
            return None;
        };
        let (b_idx, primary) = buckets.iter().enumerate().max_by_key(|(_, b)| {
            let sb: usize = b.region_lens.iter().sum();
            b.n_slots.saturating_mul(sb)
        })?;
        let slot_bytes: u64 = primary.region_lens.iter().map(|&n| n as u64).sum();
        let other_buckets_bytes: u64 = buckets
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != b_idx)
            .map(|(_, b)| {
                let sb: u64 = b.region_lens.iter().map(|&n| n as u64).sum();
                (b.n_slots as u64).saturating_mul(sb)
            })
            .sum();
        // Keep at least one full layer's worth + 1 slot as the permanent base
        // floor so a full prefill layer never hits `Lookup::Full`.
        let min_base = self.experts.saturating_add(1).max(1);
        plan_single_slab_borrow(
            b_idx,
            primary.n_slots,
            min_base,
            slot_bytes,
            other_buckets_bytes,
            budget,
        )
    }

    /// Attaches a validated dynamic [`BorrowInit`] before starting the cache's
    /// service thread. Fails if `plan.max_total_slots` exceeds the allocated
    /// GPU slab capacity.
    pub(crate) fn with_borrow_init(mut self, init: BorrowInit) -> Result<Self> {
        ensure!(
            self.worker.is_none(),
            "cannot attach ExpertBorrowManager after the expert cache started"
        );
        let slab_slots = match &self.slab {
            CacheSlab::Affine(_) => {
                ensure!(init.bucket == 0, "affine cache has only bucket 0");
                self.n_slots
            }
            CacheSlab::Gguf { buckets, .. } => {
                ensure!(
                    init.bucket < buckets.len(),
                    "borrow bucket {} out of range ({})",
                    init.bucket,
                    buckets.len()
                );
                buckets[init.bucket].n_slots
            }
        };
        ensure!(
            init.plan.base_slots >= 1 && init.plan.base_slots <= slab_slots,
            "borrow base_slots {} out of range 1..={slab_slots}",
            init.plan.base_slots
        );
        ensure!(
            init.plan.max_total_slots <= slab_slots,
            "borrow max_total_slots {} exceeds allocated GPU slab capacity {slab_slots}",
            init.plan.max_total_slots
        );
        self.pending_borrow = Some(init);
        Ok(self)
    }

    /// Expands borrowed slots into any currently idle KV/vision headroom.
    /// Returns a zero delta when borrowing is not active on this cache.
    pub fn expand_into_idle(&self) -> Result<BorrowDelta> {
        if !self.borrow_active {
            return Ok(BorrowDelta::default());
        }
        match self.link.service.send_control(BorrowControl::Expand)? {
            BorrowReply::Delta(delta) => Ok(delta),
            _ => Ok(BorrowDelta::default()),
        }
    }

    /// Allocates a unique borrow-accounting state ID on this cache's service.
    pub(crate) fn next_borrow_state_id(&self) -> u64 {
        self.link.service.next_borrow_state_id()
    }

    /// Updates `state_id`'s accounted KV footprint (`0` removes the state on
    /// drop) and reconciles the aggregate live KV bytes across all active
    /// states with the borrow worker.
    pub(crate) fn set_state_kv_bytes(
        &self,
        state_id: u64,
        bytes: u64,
    ) -> Result<BorrowDelta> {
        if !self.borrow_active {
            return Ok(BorrowDelta::default());
        }
        self.link.service.set_state_kv_bytes(state_id, bytes)
    }

    /// Deterministically reclaims conflicting borrowed expert slots (clearing
    /// their GPU slot-table entries to [`NONE`]) BEFORE committing a KV cache
    /// resize to `new_kv_active`, or re-expands when KV shrinks.
    pub fn prepare_kv_bytes(&self, new_kv_active: u64) -> Result<BorrowDelta> {
        if !self.borrow_active {
            return Ok(BorrowDelta::default());
        }
        match self
            .link
            .service
            .send_control(BorrowControl::PrepareKv { new_kv_active, busy_from: None })?
        {
            BorrowReply::Delta(delta) => Ok(delta),
            _ => Ok(BorrowDelta::default()),
        }
    }

    /// Deterministically reclaims conflicting borrowed expert slots BEFORE a
    /// vision pass needing `new_vision_active` bytes, or re-expands when
    /// `new_vision_active` drops back to `0`.
    pub fn prepare_vision_bytes(&self, new_vision_active: u64) -> Result<BorrowDelta> {
        if !self.borrow_active {
            return Ok(BorrowDelta::default());
        }
        match self.link.service.send_control(BorrowControl::PrepareVision {
            new_vision_active,
            busy_from: None,
        })? {
            BorrowReply::Delta(delta) => Ok(delta),
            _ => Ok(BorrowDelta::default()),
        }
    }

    /// Live snapshot of [`ExpertBorrowManager`] accounting, or `None` when
    /// dynamic borrowing is inactive.
    pub fn borrow_stats(&self) -> Option<ExpertBorrowStats> {
        if !self.borrow_active {
            return None;
        }
        match self.link.service.send_control(BorrowControl::Stats).ok()? {
            BorrowReply::Stats(stats) => stats,
            _ => None,
        }
    }

    /// The GPU addresses of the buffers the cache allocated (the slab
    /// stacks and the slot tables), so the model load can tell them from
    /// its own weights: `--pin-weights` never pins the slab.
    pub fn buffer_addresses(&self) -> Vec<u64> {
        let mut addrs: Vec<u64> = match &self.slab {
            CacheSlab::Affine(a) => [&a.gate, &a.up, &a.down]
                .into_iter()
                .flat_map(|q| [&q.codes, &q.scales, &q.biases])
                .map(|t| t.binding().0.address())
                .collect(),
            CacheSlab::Gguf { buckets, .. } => buckets
                .iter()
                .flat_map(|b| {
                    [Some(&b.gate.t), b.up.as_ref().map(|u| &u.t), Some(&b.down.t)]
                        .into_iter()
                        .flatten()
                })
                .map(|t| t.binding().0.address())
                .collect(),
        };
        addrs.extend(self.slot_of.iter().map(|t| t.binding().0.address()));
        addrs
    }

    /// The protocol handle the cached layers' `MoeWeights` share.
    pub fn link(&self) -> Rc<ExpertCacheLink> {
        self.link.clone()
    }

    /// Bytes of each of a slot's nine regions (the order of
    /// `ExpertStore::read_into`), for an affine expert cache.
    pub fn region_lens(&self) -> [usize; REGIONS] {
        let CacheSlab::Affine(a) = &self.slab else {
            return [0; REGIONS];
        };
        let quant = a.quant;
        let (i, h, gs, bits) = (self.inter, self.hidden, quant.group_size, quant.bits);
        let gu_codes = i * (h * bits / 32) * 4;
        let gu_sb = i * (h / gs) * 2;
        let dn_codes = h * (i * bits / 32) * 4;
        let dn_sb = h * (i / gs) * 2;
        [gu_codes, gu_sb, gu_sb, gu_codes, gu_sb, gu_sb, dn_codes, dn_sb, dn_sb]
    }

    /// Layer `layer`'s view of an affine slab: its expert stacks (the whole
    /// slab) and its slot table.
    pub fn layer_weights(
        &self,
        layer: usize,
    ) -> Result<(QuantWeights, QuantWeights, QuantWeights, Tensor)> {
        ensure!(layer < self.slot_of.len(), "layer {layer} has no slot table");
        let CacheSlab::Affine(a) = &self.slab else {
            anyhow::bail!("layer_weights requires an affine expert cache");
        };
        Ok((
            a.gate.view_rows(0, self.n_slots * self.inter)?,
            a.up.view_rows(0, self.n_slots * self.inter)?,
            a.down.view_rows(0, self.n_slots * self.hidden)?,
            self.slot_of[layer].view(0, &[self.experts])?,
        ))
    }

    /// Layer `layer`'s view of its GGUF bucket slab: its `(gate, up, down)`
    /// stacks and its slot table.
    pub fn gguf_layer_weights(
        &self,
        layer: usize,
    ) -> Result<(QWeight, QWeight, QWeight, Tensor)> {
        ensure!(layer < self.slot_of.len(), "layer {layer} has no slot table");
        let CacheSlab::Gguf { buckets, layer_bucket } = &self.slab else {
            anyhow::bail!("gguf_layer_weights requires a GGUF expert cache");
        };
        let (b, _) = layer_bucket[layer];
        let bucket = &buckets[b];
        let view_q = |q: &QWeight| -> Result<QWeight> {
            QWeight::new(q.t.view(0, q.t.shape())?, q.ty, q.cols, q.rows)
        };
        let up = bucket
            .up
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("layer {layer} uses fused gate_up slab"))?;
        Ok((
            view_q(&bucket.gate)?,
            view_q(up)?,
            view_q(&bucket.down)?,
            self.slot_of[layer].view(0, &[self.experts])?,
        ))
    }

    /// Layer `layer`'s view of a fused 2-tensor (`gate_up`, `down`) GGUF
    /// bucket slab: `(gate_up, down, slot_of, n_slots)`.
    pub fn gguf_fused_layer_weights(
        &self,
        layer: usize,
    ) -> Result<(
        crate::kernels::glm53::QWeight,
        crate::kernels::glm53::QWeight,
        Tensor,
        usize,
    )> {
        ensure!(layer < self.slot_of.len(), "layer {layer} has no slot table");
        let CacheSlab::Gguf { buckets, layer_bucket } = &self.slab else {
            anyhow::bail!("gguf_fused_layer_weights requires a GGUF expert cache");
        };
        let (b, _) = layer_bucket[layer];
        let bucket = &buckets[b];
        ensure!(
            bucket.up.is_none(),
            "layer {layer} uses split gate/up slab, not fused gate_up"
        );
        let view_glm = |q: &QWeight| -> Result<crate::kernels::glm53::QWeight> {
            crate::kernels::glm53::QWeight::new(
                q.t.view(0, q.t.shape())?,
                q.ty,
                q.cols,
                q.rows,
            )
        };
        Ok((
            view_glm(&bucket.gate)?,
            view_glm(&bucket.down)?,
            self.slot_of[layer].view(0, &[self.experts])?,
            bucket.n_slots,
        ))
    }

    fn pointers(&self) -> Result<SlabPointers> {
        let CacheSlab::Affine(a) = &self.slab else {
            anyhow::bail!("affine slab pointers requested on GGUF expert cache");
        };
        let tensors = [
            &a.gate.codes,
            &a.gate.scales,
            &a.gate.biases,
            &a.up.codes,
            &a.up.scales,
            &a.up.biases,
            &a.down.codes,
            &a.down.scales,
            &a.down.biases,
        ];
        let mut regions = [0usize; REGIONS];
        for (r, t) in regions.iter_mut().zip(tensors) {
            *r = t.contents_ptr() as usize;
        }
        Ok(SlabPointers { regions, lens: self.region_lens() })
    }

    /// Fills the slab per `policy` from `store` (every pinned slice and
    /// the LRU region's prefill), points the tables at the slots, and
    /// starts the service thread that resolves misses, counts `usage`,
    /// promotes when `adapt`, persists to `usage_out` and, with `prefetch`,
    /// prefetches decode passes' experts from its predictions
    /// (`expert_prefetch`). Must run before any pass reads the slab.
    pub fn fill_and_serve(
        &mut self,
        store: ExpertStore,
        mut policy: SlotPolicy,
        mut usage: LiveUsage,
        adapt: bool,
        usage_out: Option<PathBuf>,
        prefetch: Option<PrefetchSetup>,
    ) -> Result<()> {
        ensure!(self.worker.is_none(), "the expert cache is already being served");
        let pending_borrow = self.pending_borrow.take();
        let expected_policy_slots =
            pending_borrow.as_ref().map_or(self.n_slots, |b| b.plan.base_slots);
        ensure!(
            policy.n_slots() == expected_policy_slots
                && store.layers() == self.slot_of.len()
                && store.experts() == self.experts
                && store.region_lens() == self.region_lens(),
            "expert store, policy and slab disagree on the layout"
        );
        let borrow_mgr = match pending_borrow {
            Some(init) => {
                let mut mgr = ExpertBorrowManager::new(init.pool, init.plan);
                let delta = mgr.expand_into_idle(&mut policy, &mut usage)?;
                eprintln!(
                    "expert cache borrow: {} base + {} borrowed = {} active slots ({:.1} MiB from idle KV/vision)",
                    init.plan.base_slots,
                    delta.slots_delta,
                    policy.n_slots(),
                    delta.bytes_delta as f64 / (1u64 << 20) as f64,
                );
                Some(mgr)
            }
            None => None,
        };
        if borrow_mgr.is_some() {
            register_active_borrow(&self.link.service);
            self.borrow_active = true;
        }
        let slab = self.pointers()?;
        let tables: Vec<usize> =
            self.slot_of.iter().map(|t| t.contents_ptr() as usize).collect();
        let started = std::time::Instant::now();
        let fill: Vec<(u32, usize, usize)> = policy.initial_fill().collect();
        let filled = fill.len();
        let pool = read_pool()?;
        // SAFETY: nothing reads the slab before this function returns, and
        // every entry names a distinct slot and expert.
        unsafe {
            load_slots(&pool, &store, &slab, &tables, self.experts, &fill, None)?
        };
        eprintln!(
            "expert cache: {filled} of {} slots filled ({} pinned) in {:.1}s",
            self.n_slots,
            policy.pinned(),
            started.elapsed().as_secs_f64()
        );
        let store = Arc::new(store);
        let experts = self.experts;
        let prefetcher = match prefetch {
            Some(setup) => {
                // Each read in flight reads an expert's regions at once, on
                // a pool of its own (one per lane), so demand reads keep the
                // whole read pool and no prefetch's job waits behind
                // another's.
                let lanes = (0..setup.depth)
                    .map(|lane| {
                        Ok(Arc::new(
                            rayon::ThreadPoolBuilder::new()
                                .num_threads(REGIONS)
                                .thread_name(move |i| {
                                    format!("expert-prefetch-{lane}-{i}")
                                })
                                .build()?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let launch = prefetch_launch(lanes, store.clone(), slab);
                Some(Prefetcher::new(setup, self.slot_of.len(), experts, launch))
            }
            None => None,
        };
        let service = self.link.service.clone();
        let (routed, ready) = (self.link.routed.clone(), self.link.ready.clone());
        self.usage_out = usage_out.clone();
        self.worker =
            Some(std::thread::Builder::new().name("expert-cache".into()).spawn(
                move || {
                    serve(
                        pool,
                        &store,
                        prefetcher,
                        &mut policy,
                        &mut usage,
                        borrow_mgr,
                        adapt,
                        usage_out.as_deref(),
                        slab,
                        tables,
                        experts,
                        routed,
                        ready,
                        service,
                    );
                    usage.merged()
                },
            )?);
        Ok(())
    }

    /// Fills every GGUF bucket slab per `ranking` from `store`, updates the
    /// per-layer GPU slot tables, and spawns the service thread.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_and_serve_gguf(
        &mut self,
        store: GgufExpertStore,
        ranking: &UsageRanking,
        top_k: usize,
        lru_share_req: Option<f64>,
        half_life: u64,
        adapt: bool,
        usage_out: Option<PathBuf>,
    ) -> Result<()> {
        ensure!(self.worker.is_none(), "the expert cache is already being served");
        let CacheSlab::Gguf { buckets, layer_bucket } = &self.slab else {
            anyhow::bail!("fill_and_serve_gguf requires a GGUF expert cache");
        };
        ensure!(
            store.layers() == self.slot_of.len()
                && store.experts() == self.experts
                && store.buckets().len() == buckets.len(),
            "GGUF expert store and slab disagree on the layout"
        );
        let experts = self.experts;
        let total_layers = self.slot_of.len();
        ensure!(
            ranking.layers == total_layers && ranking.experts == experts,
            "usage ranking ({} layers, {} experts) does not match the GGUF cache ({total_layers} layers, {experts} experts)",
            ranking.layers,
            ranking.experts
        );
        let tables: Vec<usize> =
            self.slot_of.iter().map(|t| t.contents_ptr() as usize).collect();

        let mut pending_borrow = self.pending_borrow.take();
        let mut borrow_mgr: Option<(usize, ExpertBorrowManager)> = None;
        let mut runtimes = Vec::with_capacity(buckets.len());
        let mut initial_entries: Vec<(usize, u32, usize, usize)> = Vec::new();
        let mut total_pinned = 0usize;
        let mut cold: Vec<(usize, usize, u64)> = Vec::new();
        for (b_idx, bucket) in buckets.iter().enumerate() {
            let sub_counts: Vec<Vec<u64>> =
                bucket.layers.iter().map(|&l| ranking.counts[l].clone()).collect();
            let sub_ranking = UsageRanking {
                layers: bucket.layers.len(),
                experts,
                counts: sub_counts,
            };
            let bucket_borrow = pending_borrow.take_if(|b| b.bucket == b_idx);
            let init_slots =
                bucket_borrow.as_ref().map_or(bucket.n_slots, |b| b.plan.base_slots);
            let lru_share = gguf_bucket_lru_share(
                lru_share_req,
                experts,
                init_slots,
                bucket.layers.len(),
                sub_ranking.is_uniform(),
            );
            let mut policy = SlotPolicy::new(
                init_slots,
                bucket.layers.len(),
                experts,
                &sub_ranking,
                lru_share,
            )?;
            total_pinned += policy.pinned();
            let mut usage = LiveUsage::new(&sub_ranking, init_slots, top_k)
                .with_half_life(Some(half_life));
            if let Some(init) = bucket_borrow {
                let mut mgr = ExpertBorrowManager::new(init.pool, init.plan);
                let delta = mgr.expand_into_idle(&mut policy, &mut usage)?;
                eprintln!(
                    "expert cache borrow (GGUF bucket {b_idx}): {} base + {} borrowed = {} active slots ({:.1} MiB from idle KV/vision)",
                    init.plan.base_slots,
                    delta.slots_delta,
                    policy.n_slots(),
                    delta.bytes_delta as f64 / (1u64 << 20) as f64,
                );
                borrow_mgr = Some((b_idx, mgr));
            }
            for (slot, local_l, expert) in policy.initial_fill() {
                initial_entries.push((b_idx, slot, bucket.layers[local_l], expert));
            }
            for (local_l, &layer) in bucket.layers.iter().enumerate() {
                let uses = (0..experts)
                    .filter(|&e| policy.slot_of(local_l, e).is_none())
                    .map(|e| ranking.counts[layer][e])
                    .fold(0, u64::saturating_add);
                cold.push((b_idx, layer, uses));
            }
            runtimes.push(GgufBucketRuntime {
                prefetcher: None,
                policy,
                usage,
                slab: bucket.pointers(),
                layers: bucket.layers.clone(),
                lent: bucket.layers.iter().map(|_| None).collect(),
            });
        }
        let sizes: Vec<(usize, usize)> =
            buckets.iter().map(|b| (b.n_slots, b.layers.len())).collect();
        self.lend_order = lend::lend_order(cold, &sizes, experts);
        if borrow_mgr.is_some() {
            register_active_borrow(&self.link.service);
            self.borrow_active = true;
        }
        let slab_ptrs: Vec<GgufSlabPointers> =
            runtimes.iter().map(|r| r.slab).collect();
        let pool = read_pool()?;
        let started = std::time::Instant::now();
        let filled = initial_entries.len();
        // SAFETY: nothing reads the slabs before this function returns, and
        // every entry names a distinct (bucket, slot) and (layer, expert).
        unsafe {
            load_gguf_initial(
                &pool,
                &store,
                &slab_ptrs,
                &tables,
                experts,
                &initial_entries,
            )?;
        }
        eprintln!(
            "expert cache (GGUF): {filled} of {} slots filled ({total_pinned} pinned, {} bucket{}) in {:.1}s",
            self.n_slots,
            buckets.len(),
            if buckets.len() == 1 { "" } else { "s" },
            started.elapsed().as_secs_f64()
        );
        let layer_bucket = layer_bucket.clone();
        let store = Arc::new(store);
        if lookahead_picks(top_k, experts) > 0 {
            let can_miss = |b_idx: usize, rt: &GgufBucketRuntime| {
                rt.policy.n_slots() < rt.layers.len() * experts
                    || borrow_mgr.as_ref().is_some_and(|(b, _)| *b == b_idx)
            };
            if runtimes.iter().enumerate().any(|(i, rt)| can_miss(i, rt)) {
                // One pool per read in flight, as for the affine cache, so a
                // demand miss never queues behind a prediction.
                let lanes = (0..LOOKAHEAD_DEPTH)
                    .map(|lane| {
                        Ok(Arc::new(
                            rayon::ThreadPoolBuilder::new()
                                .num_threads(GGUF_REGIONS)
                                .thread_name(move |i| {
                                    format!("expert-ahead-{lane}-{i}")
                                })
                                .build()?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (b_idx, rt) in runtimes.iter_mut().enumerate() {
                    if !can_miss(b_idx, rt) {
                        continue;
                    }
                    let launch = gguf_prefetch_launch(
                        lanes.clone(),
                        store.clone(),
                        rt.slab,
                        rt.layers.clone(),
                    );
                    rt.prefetcher = Some(Prefetcher::routed(
                        LOOKAHEAD_DEPTH,
                        rt.layers.len(),
                        experts,
                        launch,
                    ));
                }
            }
        }
        let service = self.link.service.clone();
        let late_table = self
            .link
            .late_slots
            .as_ref()
            .map(|t| t.contents_ptr() as usize)
            .context("a GGUF expert cache has a late slot table")?;
        let (routed, ready) = (self.link.routed.clone(), self.link.ready.clone());
        let lane = self.link.lane.as_ref().map(DirectLane::host);
        self.usage_out = usage_out.clone();
        self.worker =
            Some(std::thread::Builder::new().name("expert-cache".into()).spawn(
                move || {
                    serve_gguf(
                        pool,
                        &store,
                        &mut runtimes,
                        borrow_mgr,
                        &layer_bucket,
                        total_layers,
                        adapt,
                        usage_out.as_deref(),
                        tables,
                        experts,
                        routed,
                        ready,
                        service,
                        lane,
                        late_table,
                    );
                    merge_gguf_usage(&runtimes, total_layers, experts)
                },
            )?);
        Ok(())
    }
}

/// Computes a single-slab [`BorrowInit`] strictly bounded by `slab_slots`
/// (the allocated GPU slab capacity) and keeping at least `min_base` permanent
/// slots so prefill sweeps never exhaust the LRU region.
fn plan_single_slab_borrow(
    bucket: usize,
    slab_slots: usize,
    min_base: usize,
    slot_bytes: u64,
    other_buckets_bytes: u64,
    budget: BorrowBudget,
) -> Option<BorrowInit> {
    if slot_bytes == 0 || slab_slots <= min_base {
        return None;
    }
    let idle_reserve =
        budget.kv_reserved_bytes.saturating_add(budget.vision_reserved_bytes);
    if idle_reserve < slot_bytes {
        return None;
    }
    let max_borrow_slots = (idle_reserve / slot_bytes) as usize;
    let borrow_slots = max_borrow_slots.min(slab_slots.saturating_sub(min_base));
    if borrow_slots == 0 {
        return None;
    }
    let base_slots = slab_slots - borrow_slots;
    let plan = BorrowPlan::new(base_slots, slab_slots, slot_bytes).ok()?;
    let base_slab_bytes = plan.bytes_for_slots(base_slots);
    let fixed = budget.fixed_resident_bytes.saturating_add(other_buckets_bytes);
    let min_total = fixed
        .saturating_add(base_slab_bytes)
        .saturating_add(budget.kv_reserved_bytes)
        .saturating_add(budget.vision_reserved_bytes)
        .saturating_add(budget.safety_margin_bytes);
    let pool = IdleMemoryPool::new(
        budget.total_budget_bytes.max(min_total),
        fixed,
        base_slab_bytes,
        budget.kv_reserved_bytes,
        budget.vision_reserved_bytes,
        budget.safety_margin_bytes,
    )
    .ok()?;
    Some(BorrowInit { bucket, pool, plan })
}

fn execute_borrow_control(
    op: BorrowControl,
    borrow_mgr: Option<&mut ExpertBorrowManager>,
    policy: &mut SlotPolicy,
    usage: &mut LiveUsage,
    mut clear_table: impl FnMut(usize, usize),
) -> Result<BorrowReply> {
    let Some(mgr) = borrow_mgr else {
        return Ok(match op {
            BorrowControl::Stats => BorrowReply::Stats(None),
            _ => BorrowReply::Delta(BorrowDelta::default()),
        });
    };
    match op {
        BorrowControl::Expand => {
            Ok(BorrowReply::Delta(mgr.expand_into_idle(policy, usage)?))
        }
        BorrowControl::PrepareKv { new_kv_active, busy_from } => {
            // Live `ExpertCache` borrowing is logical-only inside an already
            // allocated GPU slab (`kv_reserved_bytes` is the KV headroom that
            // funded borrowed slots). Clamp `new_kv_active` to
            // `kv_reserved_bytes` so legitimate KV growth beyond the initial
            // reservation reclaims all KV-borrowed slots cleanly rather than
            // failing valid long-context or multi-session requests.
            let clamped = new_kv_active.min(mgr.kv_reserved_bytes());
            Ok(BorrowReply::Delta(mgr.prepare_kv_bytes(
                clamped,
                policy,
                usage,
                busy_from,
                &mut clear_table,
            )?))
        }
        BorrowControl::PrepareVision { new_vision_active, busy_from } => {
            let clamped = new_vision_active.min(mgr.vision_reserved_bytes());
            Ok(BorrowReply::Delta(mgr.prepare_vision_bytes(
                clamped,
                policy,
                usage,
                busy_from,
                &mut clear_table,
            )?))
        }
        BorrowControl::Lend(..) | BorrowControl::Reclaim(_) => {
            anyhow::bail!("only a GGUF expert cache moves layers to blocks")
        }
        BorrowControl::Stats => Ok(BorrowReply::Stats(Some(mgr.stats(policy)))),
    }
}

/// Quiesces an active [`Prefetcher`] before a borrow-shrink operation in
/// `serve()`: cancels all queued prefetch reads (forgetting their reserved
/// slots), waits for any in-flight background reads to finish landing in the
/// slab, updates slot tables for completed reads, and drains all landed reads
/// so `SlotPolicy::shrink_borrowed` can never race with background slab writes
/// or leave stale unpublished reads targeting evicted slots `>= new_n`.
fn drain_prefetcher_for_borrow(
    pf: &mut Prefetcher,
    layers: usize,
    experts: usize,
    policy: &mut SlotPolicy,
    set_table: &mut impl FnMut(usize, usize, u32),
) {
    if layers == 0 {
        return;
    }
    // Clear any active token prefetch cursor and cancel queued reads across
    // every layer (calling `after_lookups` per layer cancels queued reads even
    // if `pf.pos` was already `None`).
    pf.taken(0, None, 0, policy, 0, 0, set_table);
    let mut dummy_misses = Vec::new();
    let mut dummy_awaited = Vec::new();
    for layer in 0..layers {
        pf.after_lookups(
            layer,
            &[],
            &mut dummy_misses,
            &[],
            policy,
            &mut dummy_awaited,
        );
    }
    // Publish anything that already landed before waiting on in-flight reads.
    pf.publish(policy, &mut *set_table);
    // Any remaining `is_outstanding(l, e)` entry is either in flight on a
    // background lane or just landed. Wait for every one via `after_lookups`
    // (`release`), then publish its table entry if it still holds a slot
    // (evicted tail slots will be cleared back to `NONE` by `shrink_borrowed`).
    let mut in_flight = Vec::new();
    for layer in 0..layers {
        for expert in 0..experts {
            if pf.is_outstanding(layer, expert) {
                in_flight.push((layer, expert));
            }
        }
    }
    if !in_flight.is_empty() {
        pf.after_lookups(
            0,
            &[],
            &mut dummy_misses,
            &in_flight,
            policy,
            &mut dummy_awaited,
        );
        for (layer, expert) in in_flight {
            if let Some(slot) = policy.slot_of(layer, expert) {
                set_table(layer, expert, slot);
            }
        }
    }
    // Final drain clears any `landed` entries pushed while waiting above.
    pf.publish(policy, &mut *set_table);
}

/// Safe LRU share for one GGUF quant-type bucket: `0.0` when every expert in
/// the bucket fits resident; `1.0` when no explicit `requested` share is set
/// and the usage ranking is uniform (no prior data, so pinning arbitrary expert
/// IDs would waste slab capacity and starve decode LRU); otherwise at least
/// `experts` LRU slots (so a full prefill layer routing all `experts` never
/// returns `Lookup::Full`), preferring `SlotPolicy::lru_share_for` when larger.
fn gguf_bucket_lru_share(
    requested: Option<f64>,
    experts: usize,
    n_slots: usize,
    bucket_layers: usize,
    uniform: bool,
) -> f64 {
    if n_slots >= bucket_layers * experts {
        return 0.0;
    }
    if requested.is_none() && uniform {
        return 1.0;
    }
    let base = SlotPolicy::lru_share_for(requested.unwrap_or(0.1), experts, n_slots);
    let safe_min = ((experts as f64 + 0.5) / n_slots as f64).min(1.0);
    base.max(safe_min)
}

/// The kernel [`Warmer`] runs while the GPU waits for a resolution: one
/// SIMD group polling a host-written word until it reaches the resolution's
/// generation, or `cap` polls pass.
const WARM_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void expert_cache_warm(device atomic_uint* flag [[buffer(0)]],
                              constant uint& gen [[buffer(1)]],
                              constant uint& cap [[buffer(2)]]) {
    for (uint i = 0; i < cap; i++) {
        if (int(atomic_load_explicit(flag, memory_order_relaxed) - gen) >= 0) {
            break;
        }
    }
}
"#;

/// Keeps the GPU busy while it waits for misses to be read. A GPU that
/// idles at the handshake for half a millisecond or more at a time drops
/// its clock, and every layer after runs slower, hits included; one SIMD
/// group polling on a second queue for the length of the wait keeps the
/// clock up. The service thread calls [`Self::start`] before a resolution's
/// reads and [`Self::release`] before it signals `ready`; a thread of its
/// own (with its own Metal context, so its submissions never wait behind
/// the model's) commits the polling pass. The thread builds its context
/// while the service thread goes on: until it is ready, and for good once a
/// warm pass failed, [`Self::start`] asks for nothing.
struct Warmer {
    shared: Arc<WarmShared>,
    thread: std::thread::Thread,
    /// The generation of the last pass asked for (0: none yet).
    generation: u32,
    handle: Option<JoinHandle<()>>,
}

/// What the service thread and the warm thread share.
struct WarmShared {
    /// The generation the GPU-side poll ends at, written by the host.
    flag: AtomicPtr<AtomicU32>,
    /// The generation a pass was asked for (0: none yet).
    want: AtomicU64,
    stop: AtomicBool,
    /// [`WARM_STARTING`], [`WARM_ON`] or [`WARM_OFF`].
    state: AtomicU8,
}

const WARM_STARTING: u8 = 0;
const WARM_ON: u8 = 1;
const WARM_OFF: u8 = 2;

impl Warmer {
    /// A lost release must not occupy a GPU core indefinitely. At 65,536
    /// acquire polls the Ultra reached a 21 ms median, over our 20 ms
    /// budget. Give Vulkan a quarter less work, and G13 a third of that:
    /// the cap counts polls, not time, and 24,576 polls took a 13.5 ms
    /// median on an M1 whose GPU had been busy but 20.4 ms after it had
    /// idled. Still check every iteration.
    fn poll_cap(_ctx: &MetalContext) -> u32 {
        #[cfg(target_os = "linux")]
        {
            if _ctx.g13() { 16 * 1024 } else { 48 * 1024 }
        }
        #[cfg(not(target_os = "linux"))]
        {
            1 << 16
        }
    }

    /// Starts the warm thread without waiting for it.
    fn spawn() -> Result<Self> {
        Self::spawn_with(None)
    }

    /// Like [`Self::spawn`]; tests have every warm pass run `inject` first,
    /// to make it fail.
    fn spawn_with(inject: Option<fn() -> Result<()>>) -> Result<Self> {
        let shared = Arc::new(WarmShared {
            flag: AtomicPtr::new(std::ptr::null_mut()),
            want: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            state: AtomicU8::new(WARM_STARTING),
        });
        let s = shared.clone();
        let handle = std::thread::Builder::new()
            .name("expert-warm".into())
            .spawn(move || Self::run(&s, inject))?;
        Ok(Self {
            shared,
            thread: handle.thread().clone(),
            generation: 0,
            handle: Some(handle),
        })
    }

    /// The warm thread: passes as asked until stopped. When one fails (or
    /// the setup does, or anything panics) warming is off, and the thread
    /// stays parked until stopped.
    fn run(shared: &WarmShared, inject: Option<fn() -> Result<()>>) {
        // Keep the GPU allocation on its owning thread, outside the unwind
        // boundary. Even after a failed pass the service may still release
        // its generation before asking the thread to stop.
        struct WarmFlag<'a> {
            shared: &'a WarmShared,
            tensor: Option<Tensor>,
        }

        impl Drop for WarmFlag<'_> {
            fn drop(&mut self) {
                // Even a panic while reporting a failed pass must not
                // invalidate a pointer still held by the service thread.
                self.shared.state.store(WARM_OFF, Ordering::Release);
                while !self.shared.stop.load(Ordering::Acquire) {
                    std::thread::park();
                }
            }
        }

        let mut flag = WarmFlag { shared, tensor: None };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ctx = MetalContext::new_with_profile(false)?;
            // A writable host import can be forbidden when the driver only
            // accepts read-only weight mappings. Allocate directly instead.
            let word = flag.tensor.insert(Tensor::zeros(&ctx, &[1], DType::U32)?);
            shared.flag.store(word.contents_ptr().cast(), Ordering::Release);
            Self::passes(&ctx, word, shared, inject)
        }));
        let failure = match outcome {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(format!("{e:#}")),
            Err(_) => Some("the warm thread panicked".to_owned()),
        };
        if let Some(why) = failure {
            eprintln!("expert cache: GPU warming off: {why}");
        }
    }

    fn passes(
        ctx: &MetalContext,
        flag: &Tensor,
        shared: &WarmShared,
        inject: Option<fn() -> Result<()>>,
    ) -> Result<()> {
        let kernel = ctx.pipeline(
            "expert_cache_warm",
            WARM_SRC,
            crate::metal::MslVersion::V3_1,
        )?;
        let cap = Self::poll_cap(ctx).to_ne_bytes();
        shared.state.store(WARM_ON, Ordering::Release);
        let mut done = 0u64;
        let mut stats = WarmStats::default();
        while !shared.stop.load(Ordering::Acquire) {
            let generation = shared.want.load(Ordering::Acquire);
            if generation == done {
                std::thread::park();
                continue;
            }
            done = generation;
            if let Some(inject) = inject {
                inject()?;
            }
            let pass = ctx.begin()?;
            pass.dispatch_at(
                &kernel,
                &[flag.binding()],
                &[&(generation as u32).to_ne_bytes(), &cap],
                crate::metal::Grid::Threads {
                    grid: (32, 1, 1),
                    threadgroup: (32, 1, 1),
                },
            )?;
            let pass = pass.commit()?.wait_retain()?;
            stats.record(pass.timing().ok());
        }
        if stats.passes > 0 && std::env::var_os("LILY_EXPERT_TRACE").is_some() {
            eprintln!(
                "expert cache: {} warm passes, GPU {:.3} ms each on average",
                stats.passes,
                stats.gpu_secs * 1e3 / stats.passes as f64
            );
        }
        Ok(())
    }

    /// Asks for a warm pass for the resolution about to read, once the warm
    /// thread is ready and while warming is on.
    fn start(&mut self) {
        if self.shared.state.load(Ordering::Acquire) != WARM_ON {
            return;
        }
        self.generation = self.generation.wrapping_add(1).max(1);
        self.shared.want.store(u64::from(self.generation), Ordering::Release);
        self.thread.unpark();
    }

    fn flag(&self) -> Option<&AtomicU32> {
        let ptr = self.shared.flag.load(Ordering::Acquire);
        // SAFETY: null until the worker publishes its aligned, zeroed U32.
        // Only atomic accesses follow. The worker retains the tensor until
        // Drop sets stop, after the last release through this handle.
        unsafe { ptr.as_ref() }
    }

    /// Ends the current warm pass's poll.
    fn release(&self) {
        if let Some(flag) = self.flag() {
            flag.store(self.generation, Ordering::Release);
        }
    }
}

impl Drop for Warmer {
    fn drop(&mut self) {
        self.release();
        self.shared.stop.store(true, Ordering::Release);
        self.thread.unpark();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Spawns the GPU warmer thread when opted in via `LILY_EXPERT_WARM=1`
/// (off by default to avoid a second Vulkan device on tight 16 GB laptops).
fn spawn_warmer_if_enabled() -> Option<Warmer> {
    if std::env::var("LILY_EXPERT_WARM").as_deref() != Ok("1") {
        return None;
    }
    match Warmer::spawn() {
        Ok(w) => Some(w),
        Err(e) => {
            eprintln!("expert cache: no GPU warming: {e:#}");
            None
        }
    }
}

#[derive(Default)]
struct WarmStats {
    passes: u64,
    gpu_secs: f64,
}

impl WarmStats {
    fn record(&mut self, timing: Option<crate::metal::PassTiming>) {
        self.passes += 1;
        if let Some(t) = timing {
            self.gpu_secs += t.gpu_end_secs - t.gpu_start_secs;
        }
    }
}

/// Writes the merged usage to `path`, logging rather than failing.
fn persist_ranking(ranking: &UsageRanking, path: &std::path::Path) {
    match ranking.save(path, "lily expert cache, live usage over the loaded ranking") {
        Ok(()) => {}
        Err(e) => eprintln!("expert cache: writing usage to {}: {e:#}", path.display()),
    }
}

fn persist(usage: &LiveUsage, path: &std::path::Path) {
    persist_ranking(&usage.merged(), path);
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        if self.borrow_active {
            unregister_active_borrow(&self.link.service);
            self.borrow_active = false;
        }
        let stats = self.link.stats();
        if stats.lookups > 0 {
            eprintln!(
                "expert cache: {}, {} stale reads, {} timed-out waits",
                stats.describe(),
                self.link.service.stale.load(Ordering::Relaxed),
                self.link.service.released.load(Ordering::Relaxed)
            );
        }
        // Hold the request queue lock while setting `stop` so the worker cannot
        // observe `stop == false` and enter `wake.wait()` after `notify_all()`.
        {
            let _queue =
                self.link.service.requests.lock().unwrap_or_else(|e| e.into_inner());
            self.link.service.stop.store(true, Ordering::Release);
            let _ = self
                .link
                .service
                .control
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            self.link.service.has_control.store(false, Ordering::Release);
        }
        self.link.service.wake.notify_all();
        if let Some(worker) = self.worker.take()
            && let Ok(ranking) = worker.join()
            && let Some(path) = &self.usage_out
            && stats.lookups > 0
        {
            persist_ranking(&ranking, path);
        }
    }
}

/// Loads every `(slot, layer, expert)` of `entries`: the reads (nine
/// regions per expert) are spread over `pool`'s threads ([`LOAD_THREADS`],
/// started once with the cache), so a resolution with a few misses pays
/// about one region's read latency, then the tables are pointed at the
/// slots.
///
/// # Safety
///
/// As [`load_slot`], for every entry; the entries name distinct slots and
/// distinct experts.
unsafe fn load_slots(
    pool: &rayon::ThreadPool,
    store: &ExpertStore,
    slab: &SlabPointers,
    tables: &[usize],
    experts: usize,
    entries: &[(u32, usize, usize)],
    trace: Option<(&MissTrace, u64)>,
) -> Result<()> {
    // SAFETY: as documented.
    unsafe { read_slots(pool, store, slab, entries, trace)? };
    for &(slot, layer, expert) in entries {
        // SAFETY: the table is a shared-storage U32 [E] buffer.
        unsafe { set_entry(tables, experts, layer, expert, slot) };
    }
    Ok(())
}

/// The reads of [`load_slots`], without pointing the tables at the slots.
///
/// # Safety
///
/// As [`load_slots`].
unsafe fn read_slots(
    pool: &rayon::ThreadPool,
    store: &ExpertStore,
    slab: &SlabPointers,
    entries: &[(u32, usize, usize)],
    trace: Option<(&MissTrace, u64)>,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let read = |k: usize| -> Result<()> {
        let start = trace.map(|(t, _)| t.now());
        let (i, r) = claimed_read(k, entries.len());
        let (slot, layer, expert) = entries[i];
        // SAFETY: shared-storage slab region of n_slots * len bytes; the
        // caller guarantees no reader and distinct slots per entry, and
        // each (entry, region) pair is read by one thread.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                (slab.regions[r] as *mut u8).add(slot as usize * slab.lens[r]),
                slab.lens[r],
            )
        };
        store.read_region(layer, expert, r, dst)?;
        if let (Some((t, seq)), Some(start)) = (trace, start) {
            t.read(seq, k, start);
        }
        Ok(())
    };
    run_claimed(pool, entries.len() * REGIONS, read)
}

/// How the prefetch reads ([`Prefetcher`]): each one a job on its lane's
/// pool, which reads the expert's regions as a demand miss's are read, from
/// that job's thread and the pool's others ([`run_claimed`]), straight into
/// its slot. A failed read ends the process, as a failed demand read does.
fn prefetch_launch(
    lanes: Vec<Arc<rayon::ThreadPool>>,
    store: Arc<ExpertStore>,
    slab: SlabPointers,
) -> Launch {
    Box::new(move |reads: &Arc<Reads>, read: Read, lane: usize| {
        let pool = &lanes[lane];
        let (inner, store, reads) = (pool.clone(), store.clone(), reads.clone());
        pool.spawn(move || {
            let started = std::time::Instant::now();
            let entry = [(read.slot, read.layer, read.expert as usize)];
            // SAFETY: the slot was taken for this read from one no pass in
            // flight reads (`SlotPolicy::reserve`), its table entry stays
            // `NONE` until the service thread sets it after the read landed,
            // and no other read writes the slot before this one has landed:
            // a lookup that takes it waits for it (`Prefetcher::release`).
            // The service thread waits for every read in flight before it
            // ends, so the slab outlives the read.
            if let Err(e) = unsafe { read_slots(&inner, &store, &slab, &entry, None) } {
                eprintln!(
                    "expert cache: prefetching layer {} expert {}: {e:#}",
                    read.layer, read.expert
                );
                std::process::abort();
            }
            reads.landed(read, started.elapsed());
        });
    })
}

/// [`prefetch_launch`] over a GGUF bucket, whose reads name its layers by
/// their index in `layers`. Lanes may be shared between buckets.
fn gguf_prefetch_launch(
    lanes: Vec<Arc<rayon::ThreadPool>>,
    store: Arc<GgufExpertStore>,
    slab: GgufSlabPointers,
    layers: Vec<usize>,
) -> Launch {
    let layers: Arc<[usize]> = layers.into();
    Box::new(move |reads: &Arc<Reads>, read: Read, lane: usize| {
        let pool = &lanes[lane];
        let (inner, store) = (pool.clone(), store.clone());
        let (layers, reads) = (layers.clone(), reads.clone());
        pool.spawn(move || {
            let started = std::time::Instant::now();
            let entry = [(read.slot, read.layer, read.expert as usize)];
            // SAFETY: as in `prefetch_launch`.
            if let Err(e) =
                unsafe { read_gguf_slots(&inner, &store, &slab, &layers, &entry, None) }
            {
                eprintln!(
                    "expert cache: reading layer {} expert {} ahead: {e:#}",
                    layers[read.layer], read.expert
                );
                std::process::abort();
            }
            reads.landed(read, started.elapsed());
        });
    })
}

/// Reads each `(layer, expert)` of `experts` into its buffer in `dst`
/// ([`ExpertStore::slice_bytes`] long, the nine regions back to back in
/// `REGION_NAMES` order) the way [`load_slots`] reads a resolution's misses:
/// one task per region over `pool` and the calling thread
/// ([`run_claimed`]). The server reads into the slab; this serves
/// `lily-ssd-probe`, which times that path without a model.
// TODO: this mirrors `load_slots`' region split; share one helper with it
// when the server's read path is next touched.
pub fn read_experts(
    pool: &rayon::ThreadPool,
    store: &ExpertStore,
    experts: &[(usize, usize)],
    dst: &mut [Vec<u8>],
) -> Result<()> {
    let bytes = store.slice_bytes();
    ensure!(
        dst.len() >= experts.len()
            && dst[..experts.len()].iter().all(|b| b.len() == bytes),
        "{} destinations of {bytes} bytes needed",
        experts.len()
    );
    let lens = store.region_lens();
    let mut starts = [0usize; REGIONS];
    for r in 1..REGIONS {
        starts[r] = starts[r - 1] + lens[r - 1];
    }
    let bases: Vec<usize> =
        dst.iter_mut().take(experts.len()).map(|b| b.as_mut_ptr() as usize).collect();
    let read = |k: usize| -> Result<()> {
        let (i, r) = claimed_read(k, experts.len());
        let (layer, expert) = experts[i];
        // SAFETY: `dst[i]` is `bytes` long and borrowed mutably for the
        // call; each (expert, region) range is written by one task only.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                (bases[i] as *mut u8).add(starts[r]),
                lens[r],
            )
        };
        store.read_region(layer, expert, r, dst)
    };
    run_claimed(pool, experts.len() * REGIONS, read)
}

/// The order a resolution's reads are claimed in, as (expert, region) for
/// task `k` of `REGIONS * n`. Up to [`BIG_FIRST_MAX`] experts, every
/// expert's large code regions go first: claims start a few microseconds
/// apart as pool threads wake, and the read that starts last ends the
/// resolution; with regions in file order, an expert's third code region
/// (the down projection's) started some 60 microseconds after the first and
/// finished last in four single misses of five. Larger batches keep each
/// expert's regions together, which `lily-ssd-probe` measured faster from
/// 16 experts on (and the initial fill 10% faster), as a queue of small
/// reads at the end draws less from the drive.
fn claimed_read(k: usize, n: usize) -> (usize, usize) {
    if n <= BIG_FIRST_MAX {
        (k % n, REGIONS_BY_SIZE[k / n])
    } else {
        (k / REGIONS, k % REGIONS)
    }
}

/// The most experts a resolution reads code regions first for
/// ([`claimed_read`]).
const BIG_FIRST_MAX: usize = 8;

/// The regions largest first: the three code tensors, then the scales and
/// biases.
const REGIONS_BY_SIZE: [usize; REGIONS] = [0, 3, 6, 1, 2, 4, 5, 7, 8];

/// Threads in the read pool; the service thread reads alongside them.
pub const LOAD_THREADS: usize = 16;

/// The read pool the cache's service thread loads slots with:
/// [`LOAD_THREADS`] threads, started once.
pub fn read_pool() -> Result<rayon::ThreadPool> {
    Ok(rayon::ThreadPoolBuilder::new()
        .num_threads(LOAD_THREADS)
        .thread_name(|i| format!("expert-read-{i}"))
        .build()?)
}

/// Runs `task(0)` to `task(tasks - 1)`, each once, on the calling thread and
/// up to `pool`'s thread count of pool jobs, every one claiming the next task
/// from a shared counter until none is left, and returns when all have
/// finished: the first error, or an error for a panicking task. The caller
/// starts on the first task at once instead of waiting for pool threads to
/// wake; a parallel iterator's work stealing, or a broadcast that blocks the
/// caller, measured no faster on a few blocking reads than the threads this
/// pool replaced ("The read threads" in `docs/low-ram-experts.md`).
pub fn run_claimed(
    pool: &rayon::ThreadPool,
    tasks: usize,
    task: impl Fn(usize) -> Result<()> + Sync,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let claim = || {
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= tasks {
                return;
            }
            if let Err(e) = task(k) {
                failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
                return;
            }
        }
    };
    // One pool job is spawned, and it spawns the others, so the calling
    // thread starts its first read after one wake-up call rather than after
    // all of them (about 18 microseconds for eight).
    let helpers = tasks.min(pool.current_num_threads() + 1).saturating_sub(1);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            if helpers > 0 {
                scope.spawn(|scope| {
                    for _ in 1..helpers {
                        scope.spawn(|_| claim());
                    }
                    claim();
                });
            }
            claim();
        })
    }))
    .map_err(|_| anyhow::anyhow!("an expert read panicked"))?;
    match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Moves a finished split request's misses into their layers' slot tables and
/// clears their `late_table` entries so no stale slot remains across splits.
///
/// # Safety
///
/// As [`set_entry`], and no pass in flight reads the entries.
unsafe fn publish(
    tables: &[usize],
    late_table: usize,
    experts: usize,
    unpublished: &mut Vec<(usize, usize, u32)>,
) {
    for (layer, expert, slot) in unpublished.drain(..) {
        // SAFETY: as documented.
        unsafe {
            set_entry(tables, experts, layer, expert, slot);
            set_entry(&[late_table], experts, 0, expert, NONE);
        }
    }
}

/// # Safety
///
/// `tables[layer]` is a live `U32 [experts]` shared buffer.
unsafe fn set_entry(
    tables: &[usize],
    experts: usize,
    layer: usize,
    expert: usize,
    slot: u32,
) {
    debug_assert!(expert < experts);
    // SAFETY: as documented.
    unsafe { (tables[layer] as *mut u32).add(expert).write_volatile(slot) };
}

/// Timing of the service thread's resolutions, a diagnostic
/// (`LILY_EXPERT_TRACE=<path>`): per resolution when the thread took the
/// request, saw the GPU's signal, had looked every id up, had read the
/// misses (and had the routed experts' prefetches, `late`) and had
/// signalled `ready`; per region read of a resolution its start, end and
/// reading thread (a prefetch still queued at its layer is read and traced
/// with the misses; prefetch reads in the background are not traced).
/// Written as `<path>.layers.csv` and `<path>.reads.csv` when the service
/// stops; nanoseconds since the service started. Off, the thread pays one
/// branch per resolution and per read. On, it perturbs what
/// it measures a little: a clock read per mark, a lock per region read, and
/// now and then a vector growing. The first [`MissTrace::MAX_LAYERS`]
/// resolutions and [`MissTrace::MAX_READS`] reads are kept (about 40 MB
/// each at most), the rest counted.
struct MissTrace {
    path: PathBuf,
    base: std::time::Instant,
    layers: Vec<LayerTiming>,
    reads: Mutex<Vec<ReadTiming>>,
    /// Resolutions and reads past the caps.
    dropped_layers: u64,
    dropped_reads: AtomicU64,
}

struct LayerTiming {
    seq: u64,
    layer: usize,
    count: usize,
    ids: usize,
    /// The policy's misses.
    misses: usize,
    /// Routed experts whose prefetch was still queued (read with the misses,
    /// and traced among their reads) or in flight (waited for).
    late: usize,
    popped: u64,
    seen: u64,
    resolved: u64,
    loaded: u64,
    ready: u64,
}

struct ReadTiming {
    seq: u64,
    task: usize,
    /// The pool thread's index, -1 for the service thread.
    thread: i64,
    start: u64,
    end: u64,
}

impl MissTrace {
    /// Resolutions kept: about 10 000 decoded tokens of 48 layers.
    const MAX_LAYERS: usize = 1 << 19;
    /// Region reads kept: about 116 000 misses of nine regions.
    const MAX_READS: usize = 1 << 20;

    fn from_env() -> Option<Self> {
        let path = std::env::var_os("LILY_EXPERT_TRACE")?;
        Some(Self {
            path: PathBuf::from(path),
            base: std::time::Instant::now(),
            layers: Vec::with_capacity(1 << 14),
            reads: Mutex::new(Vec::with_capacity(1 << 14)),
            dropped_layers: 0,
            dropped_reads: AtomicU64::new(0),
        })
    }

    /// Records a resolution, unless the cap is reached.
    fn layer(&mut self, timing: LayerTiming) {
        if self.layers.len() < Self::MAX_LAYERS {
            self.layers.push(timing);
        } else {
            self.dropped_layers += 1;
        }
    }

    fn now(&self) -> u64 {
        self.base.elapsed().as_nanos() as u64
    }

    /// Records a region read of resolution `seq` that began at `start`.
    fn read(&self, seq: u64, task: usize, start: u64) {
        let end = self.now();
        let thread = rayon::current_thread_index().map_or(-1, |i| i as i64);
        let mut reads = self.reads.lock().unwrap_or_else(|e| e.into_inner());
        if reads.len() < Self::MAX_READS {
            reads.push(ReadTiming { seq, task, thread, start, end });
        } else {
            self.dropped_reads.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn write(&self) -> std::io::Result<()> {
        use std::io::Write as _;
        let with = |suffix: &str| {
            let mut p = self.path.clone().into_os_string();
            p.push(suffix);
            PathBuf::from(p)
        };
        let mut out =
            std::io::BufWriter::new(std::fs::File::create(with(".layers.csv"))?);
        writeln!(
            out,
            "seq,layer,count,ids,misses,popped,seen,resolved,loaded,ready,late"
        )?;
        for t in &self.layers {
            writeln!(
                out,
                "{},{},{},{},{},{},{},{},{},{},{}",
                t.seq,
                t.layer,
                t.count,
                t.ids,
                t.misses,
                t.popped,
                t.seen,
                t.resolved,
                t.loaded,
                t.ready,
                t.late
            )?;
        }
        out.flush()?;
        let mut out =
            std::io::BufWriter::new(std::fs::File::create(with(".reads.csv"))?);
        writeln!(out, "seq,task,thread,start,end")?;
        for r in self.reads.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            writeln!(out, "{},{},{},{},{}", r.seq, r.task, r.thread, r.start, r.end)?;
        }
        out.flush()
    }
}

impl Drop for MissTrace {
    fn drop(&mut self) {
        match self.write() {
            Ok(()) => eprintln!(
                "expert cache: {} resolutions traced to {}.*.csv ({} resolutions and {} reads past the caps not traced)",
                self.layers.len(),
                self.path.display(),
                self.dropped_layers,
                self.dropped_reads.load(Ordering::Relaxed)
            ),
            Err(e) => eprintln!("expert cache: writing the trace: {e}"),
        }
    }
}

/// What a request's lookups leave to read and to wait for ([`look_up`]).
#[derive(Default)]
pub(crate) struct Resolution {
    /// `(slot, layer, expert)` to read: the policy's misses, then the routed
    /// experts whose prefetch was still queued.
    pub misses: Vec<(u32, usize, usize)>,
    /// The experts whose slots the misses took.
    pub evicted: Vec<(usize, usize)>,
    /// The prefetches in flight the layer waits for.
    pub awaited: Vec<Read>,
}

/// One request's lookups as the service thread makes them, the reads
/// aside: `layer`'s routed `ids` (sorted, distinct, in range) at `seq`, a
/// decode-class pass or not. Counts them in `usage`, takes a slot for each
/// miss (an evicted expert's table entry cleared through `set`), and with a
/// prefetcher settles the layer's prefetches, into `out`. Returns the
/// policy's misses, `Err(expert)` when no slot was free for `expert`.
pub(crate) fn look_up(
    policy: &mut SlotPolicy,
    usage: &mut LiveUsage,
    mut prefetcher: Option<&mut Prefetcher>,
    (layer, seq, decode): (usize, u64, bool),
    ids: &[u32],
    out: &mut Resolution,
    set: &mut impl FnMut(usize, usize, u32),
) -> Result<usize, usize> {
    let Resolution { misses, evicted, awaited } = out;
    misses.clear();
    evicted.clear();
    awaited.clear();
    if let Some(pf) = prefetcher.as_deref_mut() {
        pf.before_lookups(layer, ids, policy);
        pf.cancel_unrouted_queued(layer, ids, policy);
    }
    // Stamp all hits in `ids` first so a miss earlier in the same layer can
    // never evict another resident expert routed by this same layer (essential
    // under prefill MRU eviction).
    for &e in ids {
        let expert = e as usize;
        usage.record(layer, expert, decode);
        policy.touch_hit(layer, expert, seq, decode);
    }
    for &e in ids {
        let expert = e as usize;
        if policy.slot_of(layer, expert).is_some() {
            continue;
        }
        let mut result = policy.lookup_for(layer, expert, seq, decode);
        if matches!(result, Lookup::Full) {
            // A lookahead reservation for `seq` may hold empty cancelled slots
            // or unrouted in-flight/landed slots stamped `seq` when a larger
            // pass arrives; reclaim one so `ids` can never starve.
            if policy.clear_empty_stamps(seq) {
                result = policy.lookup_for(layer, expert, seq, decode);
            }
            if matches!(result, Lookup::Full)
                && let Some((vl, ve)) = policy.stamped_victim(seq, |l, x| {
                    l == layer && ids.binary_search(&(x as u32)).is_ok()
                })
            {
                if let Some(pf) = prefetcher.as_deref_mut() {
                    pf.release(vl, ve);
                }
                set(vl, ve, NONE);
                policy.release_for_reuse(vl, ve);
                result = policy.lookup_for(layer, expert, seq, decode);
            }
        }
        match result {
            Lookup::Hit(_) => {}
            Lookup::Miss { slot, evicted: taken } => {
                if let Some((l, x)) = taken {
                    // The GPU waits at this layer; the evicted expert's
                    // readers have completed.
                    set(l, x, NONE);
                    evicted.push((l, x));
                }
                misses.push((slot, layer, expert));
            }
            Lookup::Full => return Err(expert),
        }
    }
    let missed = misses.len();
    if let Some(pf) = prefetcher {
        pf.after_lookups(layer, ids, misses, evicted, policy, awaited);
    }
    Ok(missed)
}

#[allow(clippy::too_many_arguments)]
fn serve(
    pool: rayon::ThreadPool,
    store: &ExpertStore,
    mut prefetcher: Option<Prefetcher>,
    policy: &mut SlotPolicy,
    usage: &mut LiveUsage,
    mut borrow_mgr: Option<ExpertBorrowManager>,
    adapt: bool,
    usage_out: Option<&std::path::Path>,
    slab: SlabPointers,
    tables: Vec<usize>,
    experts: usize,
    routed: SharedEvent,
    ready: SharedEvent,
    service: Arc<Service>,
) {
    let mut ids: Vec<u32> = Vec::new();
    let mut res = Resolution::default();
    // The last request signalled: a pass may still read its slots.
    let mut last_ready = 0u64;
    // SAFETY: the tables are shared-storage `U32 [E]` buffers, and every
    // entry written through this is one no pass in flight reads: a routed
    // expert's while the GPU waits at its layer, an evicted one's whose
    // slot no pass in flight uses, a prefetched one's before the `ready`
    // of any layer that could route to it.
    let mut set_table = |layer: usize, expert: usize, slot: u32| unsafe {
        set_entry(&tables, experts, layer, expert, slot)
    };
    let debug = std::env::var_os("LILY_EXPERT_CACHE_DEBUG").is_some();
    let mut trace = MissTrace::from_env();
    // `LILY_EXPERT_WARM=0` leaves the GPU idle while misses are read.
    let mut warmer = spawn_warmer_if_enabled();
    let mut served = 0u64;
    let mut persisted = std::time::Instant::now();
    loop {
        let request = {
            let mut queue = service.requests.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if service.stop.load(Ordering::Acquire) {
                    return;
                }
                if let Some(r) = queue.pop_front() {
                    break r;
                }
                if service.has_control.load(Ordering::Acquire) {
                    let ctrl = service
                        .control
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    service.has_control.store(false, Ordering::Release);
                    if let Some(ctrl) = ctrl {
                        drop(queue);
                        if borrow_mgr.is_some()
                            && matches!(
                                ctrl.op,
                                BorrowControl::PrepareKv { .. }
                                    | BorrowControl::PrepareVision { .. }
                            )
                            && let Some(pf) = prefetcher.as_mut()
                        {
                            drain_prefetcher_for_borrow(
                                pf,
                                tables.len(),
                                experts,
                                policy,
                                &mut set_table,
                            );
                        }
                        let reply = execute_borrow_control(
                            ctrl.op,
                            borrow_mgr.as_mut(),
                            policy,
                            usage,
                            |l, e| set_table(l, e, NONE),
                        );
                        let _ = ctrl.reply.send(reply);
                        queue =
                            service.requests.lock().unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                }
                queue = service.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        let popped = trace.as_ref().map_or(0, MissTrace::now);
        // A pass encoded ahead that was dropped instead of committed: its
        // layers never signal, and the ids at its buffer belong to whatever
        // pass runs next.
        if service.is_cancelled(request.seq) {
            service.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let decode = request.count <= DECODE_IDS;
        if let Some(pf) = prefetcher.as_mut() {
            // Before the GPU signals: a decode pass's first layer is its
            // token's start.
            pf.taken(
                request.layer,
                request.pos.filter(|_| decode),
                request.count,
                policy,
                request.seq,
                last_ready,
                &mut set_table,
            );
        }
        // The GPU is stalled behind this request from the moment it
        // signals, so the wait spins: a blocking wait wakes tens of
        // microseconds late and there are 48 of these per token.
        let mut spins = 0u32;
        let mut cancelled = false;
        while routed.signaled_value() < request.seq {
            spins += 1;
            if spins.is_multiple_of(4096) {
                if service.stop.load(Ordering::Acquire) {
                    return;
                }
                if service.is_cancelled(request.seq) {
                    cancelled = true;
                    break;
                }
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        // The signal that ended the spin may have come from the pass that
        // cancelled this request (its first layer runs ahead of its parked
        // wait), so check once more.
        if cancelled || service.is_cancelled(request.seq) {
            service.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let seen = trace.as_ref().map_or(0, MissTrace::now);
        let seen_at = std::time::Instant::now();
        // SAFETY: the pass wrote `count` ids at `ids` before signalling.
        let routed_ids = unsafe {
            core::slice::from_raw_parts(request.ids as *const u32, request.count)
        };
        ids.clear();
        ids.extend_from_slice(routed_ids);
        if debug {
            // Visibility check: the ids must not change once the signal
            // was seen.
            let first: Vec<u32> = ids.clone();
            let until =
                std::time::Instant::now() + std::time::Duration::from_micros(300);
            while std::time::Instant::now() < until {
                std::hint::spin_loop();
            }
            std::sync::atomic::fence(Ordering::SeqCst);
            let again: Vec<u32> = routed_ids
                .iter()
                .map(|p| unsafe { std::ptr::read_volatile(p) })
                .collect();
            if first != again {
                let changed = first.iter().zip(&again).filter(|(a, b)| a != b).count();
                service.stale.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "expert cache: seq {} layer {}: {changed} of {} ids changed after the signal",
                    request.seq,
                    request.layer,
                    again.len()
                );
                ids.clear();
                ids.extend_from_slice(&again);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        service.lookups.fetch_add(ids.len() as u64, Ordering::Relaxed);
        if decode {
            service.decode_lookups.fetch_add(ids.len() as u64, Ordering::Relaxed);
        }
        if let Some(&e) = ids.last()
            && e as usize >= experts
        {
            eprintln!("expert cache: routed id {e} out of range; the pass is corrupt");
            std::process::abort();
        }
        let missed = match look_up(
            policy,
            usage,
            prefetcher.as_mut(),
            (request.layer, request.seq, decode),
            &ids,
            &mut res,
            &mut set_table,
        ) {
            Ok(missed) => missed,
            Err(expert) => {
                eprintln!(
                    "expert cache: no slot free for layer {} expert {expert} (LRU region too small)",
                    request.layer
                );
                std::process::abort();
            }
        };
        let waits = !res.misses.is_empty() || !res.awaited.is_empty();
        if waits && let Some(w) = warmer.as_mut() {
            w.start();
        }
        let resolved = trace.as_ref().map_or(0, MissTrace::now);
        // SAFETY: the GPU waits at this layer; the slots were just taken
        // from experts whose readers have completed, and are distinct.
        let traced = trace.as_ref().map(|t| (t, request.seq));
        if let Err(e) = unsafe {
            load_slots(&pool, store, &slab, &tables, experts, &res.misses, traced)
        } {
            eprintln!("expert cache: loading layer {}: {e:#}", request.layer);
            std::process::abort();
        }
        service.misses.fetch_add(missed as u64, Ordering::Relaxed);
        if decode {
            service.decode_misses.fetch_add(missed as u64, Ordering::Relaxed);
        }
        if let Some(pf) = prefetcher.as_mut() {
            pf.wait(&res.awaited);
            // The GPU waits at this layer, and the slots of landed reads are
            // no longer written.
            pf.publish(policy, &mut set_table);
        }
        // The GPU waits at this layer for `ready` (or, in a gated pass, has
        // not been handed what follows it), so it cannot have signalled a
        // later layer yet; if it has, a queue-level wait timed out (Metal 4
        // then releases the queue silently) and the pass ran on with experts
        // that were not loaded. The pass's commit feedback faults the context
        // for it (`metal::Watch`); this counts and names the layer.
        if routed.signaled_value() > request.seq
            && service.released.fetch_add(1, Ordering::Relaxed) == 0
        {
            eprintln!(
                "expert cache: layer {} of a {}-id pass ran on before its experts were loaded (a GPU wait timed out after {:.0} ms); that pass computed with missing experts",
                request.layer,
                request.count,
                (std::time::Instant::now() - seen_at).as_secs_f64() * 1e3
            );
        }
        let loaded = trace.as_ref().map_or(0, MissTrace::now);
        if waits && let Some(w) = warmer.as_ref() {
            w.release();
        }
        ready.signal(request.seq);
        last_ready = request.seq;
        if let Some(t) = trace.as_mut() {
            let ready = t.now();
            t.layer(LayerTiming {
                seq: request.seq,
                layer: request.layer,
                count: request.count,
                ids: ids.len(),
                misses: missed,
                late: res.misses.len() - missed + res.awaited.len(),
                popped,
                seen,
                resolved,
                loaded,
                ready,
            });
        }
        // Off the GPU's critical path: the pass has its slots.
        served += 1;
        if adapt && served.is_multiple_of(PROMOTE_EVERY) {
            // Never a reservation still being read: a cancellation would
            // empty a pinned slot.
            let pending = |l: usize, e: usize| {
                prefetcher.as_ref().is_some_and(|pf| pf.is_outstanding(l, e))
            };
            let swaps = usage.promote_except(policy, request.seq, pending);
            if swaps > 0 {
                service.promotions.fetch_add(swaps as u64, Ordering::Relaxed);
            }
        }
        if let Some(pf) = prefetcher.as_mut() {
            // After a cut its plane (after the promotion, as in the replay),
            // stamped as the next request will be.
            pf.resolved(
                request.layer,
                request.count,
                policy,
                (request.seq + 1, request.seq),
                &mut set_table,
            );
            *service.prefetch.lock().unwrap_or_else(|e| e.into_inner()) = pf.counts();
        }
        if let Some(path) = usage_out
            && persisted.elapsed().as_secs() >= PERSIST_SECS
        {
            persist(usage, path);
            persisted = std::time::Instant::now();
        }
    }
}

struct GgufBucketRuntime {
    /// Reads predicted experts of the bucket's layers, by local index.
    prefetcher: Option<Prefetcher>,
    /// Slots of the slab. A layer in `lent` has none.
    policy: SlotPolicy,
    usage: LiveUsage,
    slab: GgufSlabPointers,
    layers: Vec<usize>,
    /// By local index, the layers that have a block of their own.
    lent: Vec<Option<LentLayer>>,
}

fn merge_gguf_usage(
    runtimes: &[GgufBucketRuntime],
    total_layers: usize,
    experts: usize,
) -> UsageRanking {
    let mut counts = vec![vec![0u64; experts]; total_layers];
    for bucket in runtimes {
        for (local_l, &global_l) in bucket.layers.iter().enumerate() {
            for (e, slot) in counts[global_l].iter_mut().enumerate().take(experts) {
                *slot = bucket.usage.score(local_l, e);
            }
        }
    }
    UsageRanking { layers: total_layers, experts, counts }
}

/// Initial parallel fill of all GGUF buckets: `entries` holds
/// `(bucket_idx, slot, global_layer, expert)`.
///
/// # Safety
///
/// Nothing reads the slabs while this runs; every entry names a distinct
/// `(bucket_idx, slot)` and `(global_layer, expert)`.
unsafe fn load_gguf_initial(
    pool: &rayon::ThreadPool,
    store: &GgufExpertStore,
    slabs: &[GgufSlabPointers],
    tables: &[usize],
    experts: usize,
    entries: &[(usize, u32, usize, usize)],
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let read = |k: usize| -> Result<()> {
        let i = k / GGUF_REGIONS;
        let r = k % GGUF_REGIONS;
        let (b, slot, layer, expert) = entries[i];
        let slab = &slabs[b];
        if slab.lens[r] == 0 {
            return Ok(());
        }
        // SAFETY: distinct (bucket, slot, region) per task, no GPU reader.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                (slab.regions[r] as *mut u8).add(slot as usize * slab.lens[r]),
                slab.lens[r],
            )
        };
        store.read_region(layer, expert, r, dst)
    };
    run_claimed(pool, entries.len() * GGUF_REGIONS, read)?;
    for &(_, slot, layer, expert) in entries {
        // SAFETY: shared-storage U32 [E] table.
        unsafe { set_entry(tables, experts, layer, expert, slot) };
    }
    Ok(())
}

/// Loads one bucket's missed `(slot, local_layer, expert)` entries from the
/// GGUF store. The caller publishes their slots.
///
/// # Safety
///
/// The GPU waits at this layer; `entries` name distinct slots in `slab` and
/// distinct experts.
#[allow(clippy::too_many_arguments)]
unsafe fn load_gguf_slots(
    pool: &rayon::ThreadPool,
    store: &GgufExpertStore,
    slab: &GgufSlabPointers,
    bucket_layers: &[usize],
    entries: &[(u32, usize, usize)],
    trace: Option<(&MissTrace, u64)>,
) -> Result<()> {
    // SAFETY: as documented.
    unsafe { read_gguf_slots(pool, store, slab, bucket_layers, entries, trace) }
}

/// The reads of [`load_gguf_slots`], without publishing the slots.
///
/// # Safety
///
/// No pass reads the slots `entries` name, which are distinct.
unsafe fn read_gguf_slots(
    pool: &rayon::ThreadPool,
    store: &GgufExpertStore,
    slab: &GgufSlabPointers,
    bucket_layers: &[usize],
    entries: &[(u32, usize, usize)],
    trace: Option<(&MissTrace, u64)>,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let n = entries.len();
    let read = |k: usize| -> Result<()> {
        let start = trace.map(|(t, _)| t.now());
        let (i, r) = if n <= BIG_FIRST_MAX {
            (k % n, k / n)
        } else {
            (k / GGUF_REGIONS, k % GGUF_REGIONS)
        };
        let (slot, local_l, expert) = entries[i];
        if slab.lens[r] == 0 {
            return Ok(());
        }
        let global_l = bucket_layers[local_l];
        // SAFETY: distinct (slot, region) per task, GPU stalled at wait_event.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                (slab.regions[r] as *mut u8).add(slot as usize * slab.lens[r]),
                slab.lens[r],
            )
        };
        store.read_region(global_l, expert, r, dst)?;
        if let (Some((t, seq)), Some(start)) = (trace, start) {
            t.read(seq, k, start);
        }
        Ok(())
    };
    run_claimed(pool, n * GGUF_REGIONS, read)
}

fn update_prefetch_counts(service: &Service, runtimes: &[GgufBucketRuntime]) {
    let counts = runtimes
        .iter()
        .filter_map(|b| b.prefetcher.as_ref())
        .fold(PrefetchCounts::default(), |sum, pf| sum.plus(pf.counts()));
    *service.prefetch.lock().unwrap_or_else(|e| e.into_inner()) = counts;
}

#[allow(clippy::too_many_arguments)]
fn serve_gguf(
    pool: rayon::ThreadPool,
    store: &GgufExpertStore,
    runtimes: &mut [GgufBucketRuntime],
    mut borrow_mgr: Option<(usize, ExpertBorrowManager)>,
    layer_bucket: &[(usize, usize)],
    total_layers: usize,
    adapt: bool,
    usage_out: Option<&std::path::Path>,
    tables: Vec<usize>,
    experts: usize,
    routed: SharedEvent,
    ready: SharedEvent,
    service: Arc<Service>,
    lane: Option<LaneHost>,
    late_table: usize,
) {
    let mut ids: Vec<u32> = Vec::new();
    let mut ahead_ids: Vec<u32> = Vec::new();
    let mut res = Resolution::default();
    // `(layer, expert, slot)` of the last split request's misses, not yet in
    // the layer's table because its pass may still be reading it.
    let mut unpublished: Vec<(usize, usize, u32)> = Vec::new();
    // Bucket holding queued routed lookahead picks from the previous request.
    let mut predicted_bucket: Option<usize> = None;
    let mut last_seq = 0u64;
    let mut trace = MissTrace::from_env();
    let mut warmer = spawn_warmer_if_enabled();
    let mut served = 0u64;
    let mut persisted = std::time::Instant::now();
    loop {
        let request = {
            let mut queue = service.requests.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if service.stop.load(Ordering::Acquire) {
                    update_prefetch_counts(&service, runtimes);
                    return;
                }
                if let Some(r) = queue.pop_front() {
                    break r;
                }
                if service.has_control.load(Ordering::Acquire) {
                    let ctrl = service
                        .control
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    service.has_control.store(false, Ordering::Release);
                    if let Some(ctrl) = ctrl {
                        drop(queue);
                        // The GPU is at rest, and the operation may evict.
                        // SAFETY: shared-storage `U32 [E]` tables.
                        unsafe {
                            publish(&tables, late_table, experts, &mut unpublished)
                        };
                        let reply = match borrow_mgr.as_mut() {
                            _ if matches!(
                                ctrl.op,
                                BorrowControl::Lend(..) | BorrowControl::Reclaim(_)
                            ) =>
                            {
                                // SAFETY: the lender waited for the GPU, and
                                // keeps the block until it is reclaimed.
                                unsafe {
                                    lend::execute_loan(
                                        ctrl.op,
                                        runtimes,
                                        layer_bucket,
                                        &pool,
                                        &tables,
                                        experts,
                                        last_seq,
                                    )
                                }
                            }
                            Some((b_idx, mgr)) => {
                                let bucket = &mut runtimes[*b_idx];
                                let bucket_layers = &bucket.layers;
                                if matches!(
                                    ctrl.op,
                                    BorrowControl::PrepareKv { .. }
                                        | BorrowControl::PrepareVision { .. }
                                ) && let Some(pf) = bucket.prefetcher.as_mut()
                                {
                                    // SAFETY: shared-storage tables; the GPU
                                    // is at rest.
                                    drain_prefetcher_for_borrow(
                                        pf,
                                        bucket_layers.len(),
                                        experts,
                                        &mut bucket.policy,
                                        &mut |ll, expert, slot| unsafe {
                                            set_entry(
                                                &tables,
                                                experts,
                                                bucket_layers[ll],
                                                expert,
                                                slot,
                                            )
                                        },
                                    );
                                }
                                execute_borrow_control(
                                    ctrl.op,
                                    Some(mgr),
                                    &mut bucket.policy,
                                    &mut bucket.usage,
                                    |ll, expert| unsafe {
                                        set_entry(
                                            &tables,
                                            experts,
                                            bucket_layers[ll],
                                            expert,
                                            NONE,
                                        )
                                    },
                                )
                            }
                            None => Ok(match ctrl.op {
                                BorrowControl::Stats => BorrowReply::Stats(None),
                                _ => BorrowReply::Delta(BorrowDelta::default()),
                            }),
                        };
                        let _ = ctrl.reply.send(reply);
                        queue =
                            service.requests.lock().unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                }
                queue = service.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        let popped = trace.as_ref().map_or(0, MissTrace::now);
        if service.is_cancelled(request.seq) {
            service.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let decode = request.count <= DECODE_IDS;
        let mut spins = 0u32;
        let mut cancelled = false;
        let direct = lane.as_ref().filter(|_| request.direct);
        let direct_ahead = request.ahead.filter(|_| decode).map_or(0, |a| a.count);
        let mut reached = || match direct {
            Some(lane) => lane.take_with_ahead(
                request.seq,
                &mut ids,
                request.count,
                &mut ahead_ids,
                direct_ahead,
                experts,
            ),
            None => routed.signaled_value() >= request.signal_seq,
        };
        while !reached() {
            spins += 1;
            if spins.is_multiple_of(4096) {
                if service.stop.load(Ordering::Acquire) {
                    update_prefetch_counts(&service, runtimes);
                    return;
                }
                // A pass that gave up overwrote its ids and never posts these
                // again; its results are refused ([`DirectLane`]).
                if service.is_cancelled(request.seq)
                    || direct.is_some_and(LaneHost::gave_up)
                {
                    cancelled = true;
                    break;
                }
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        if cancelled || service.is_cancelled(request.seq) {
            service.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        // This pass reached a later layer, so the split one has finished.
        // SAFETY: shared-storage `U32 [E]` tables.
        unsafe { publish(&tables, late_table, experts, &mut unpublished) };
        let seen = trace.as_ref().map_or(0, MissTrace::now);
        let seen_at = std::time::Instant::now();
        if direct.is_none() {
            ahead_ids.clear();
            // SAFETY: the pass wrote `count` ids at `ids` before signalling.
            let routed_ids = unsafe {
                core::slice::from_raw_parts(request.ids as *const u32, request.count)
            };
            ids.clear();
            ids.extend_from_slice(routed_ids);
            // Copied before `ready`: the next layer overwrites both.
            if let Some(a) = request.ahead.filter(|_| decode) {
                // SAFETY: the pass wrote them before signalling, as `ids`.
                let ahead = unsafe {
                    core::slice::from_raw_parts(a.ids as *const u32, a.count)
                };
                // A router over a NaN writes ids past the experts.
                ahead_ids.extend(ahead.iter().filter(|&&e| (e as usize) < experts));
            }
        }
        ids.sort_unstable();
        ids.dedup();
        service.lookups.fetch_add(ids.len() as u64, Ordering::Relaxed);
        if decode {
            service.decode_lookups.fetch_add(ids.len() as u64, Ordering::Relaxed);
        }
        if let Some(&e) = ids.last()
            && e as usize >= experts
        {
            eprintln!("expert cache: routed id {e} out of range; the pass is corrupt");
            std::process::abort();
        }
        let (b_idx, local_l) = layer_bucket[request.layer];
        if let Some(prev_b) = predicted_bucket.take()
            && prev_b != b_idx
        {
            let prev = &mut runtimes[prev_b];
            if let Some(pf) = prev.prefetcher.as_mut() {
                pf.cancel_all_queued(&mut prev.policy);
            }
        }
        let bucket = &mut runtimes[b_idx];
        let bucket_layers = &bucket.layers;
        let mut set_bucket_table = |ll: usize, expert: usize, slot: u32| unsafe {
            set_entry(&tables, experts, bucket_layers[ll], expert, slot)
        };
        if let Some(pf) = bucket.prefetcher.as_mut() {
            pf.begin_routed(local_l, decode, request.layer == 0, &mut bucket.policy);
        }
        last_seq = request.seq;
        let mut slab = bucket.slab;
        let looked_up = match bucket.lent[local_l].as_mut() {
            Some(lent) => {
                slab = lent.block;
                Ok(lent.look_up(&mut bucket.usage, (local_l, decode), &ids, &mut res))
            }
            None => look_up(
                &mut bucket.policy,
                &mut bucket.usage,
                bucket.prefetcher.as_mut(),
                (local_l, request.seq, decode),
                &ids,
                &mut res,
                &mut set_bucket_table,
            ),
        };
        let missed = match looked_up {
            Ok(missed) => missed,
            Err(expert) => {
                eprintln!(
                    "expert cache: no slot free for layer {} expert {expert} (LRU region too small)",
                    request.layer
                );
                std::process::abort();
            }
        };
        if let Some(pf) = bucket.prefetcher.as_mut() {
            // Publish already-landed prefetches before signalling `hits_seq`
            // so pass 1 of a split request sees every resident hit in `tables`
            // (reads still in flight are in `res.awaited` and published after).
            pf.publish(&bucket.policy, |ll, expert, slot| unsafe {
                set_entry(&tables, experts, bucket.layers[ll], expert, slot)
            });
        }
        let waits = !res.misses.is_empty() || !res.awaited.is_empty();
        if let Some(hits_seq) = request.hits_seq
            && waits
        {
            // Evicted entries already read `NONE`, landed prefetches are
            // published, and this layer's hits are stamped, so nothing the
            // pass now reads is overwritten below.
            ready.signal(hits_seq);
        }
        if waits && let Some(w) = warmer.as_mut() {
            w.start();
        }
        let resolved = trace.as_ref().map_or(0, MissTrace::now);
        let traced = trace.as_ref().map(|t| (t, request.seq));
        // SAFETY: the slots were just assigned by the policy, and the GPU
        // either waits at this layer or, for a split request, reads only the
        // slots of its hits.
        if let Err(e) = unsafe {
            load_gguf_slots(&pool, store, &slab, &bucket.layers, &res.misses, traced)
        } {
            eprintln!("expert cache: loading layer {}: {e:#}", request.layer);
            std::process::abort();
        }
        for &(slot, local_l, expert) in &res.misses {
            let layer = bucket.layers[local_l];
            // SAFETY: shared-storage `U32 [E]` tables; no pass reads a late
            // entry before `ready` reaches `request.seq`.
            unsafe {
                if request.hits_seq.is_some() {
                    set_entry(&[late_table], experts, 0, expert, slot);
                    unpublished.push((layer, expert, slot));
                } else {
                    set_entry(&tables, experts, layer, expert, slot);
                }
            }
        }
        if let Some(pf) = bucket.prefetcher.as_mut() {
            pf.wait(&res.awaited);
            // For a split request that already released pass 1, pass 1 read
            // `tables[request.layer]` before `hits_seq`: route any read of
            // this layer that landed afterwards into `late_table` so pass 2
            // computes it and the next request moves it into `tables`.
            pf.publish(&bucket.policy, |ll, expert, slot| unsafe {
                let layer = bucket.layers[ll];
                if request.hits_seq.is_some() && waits && ll == local_l {
                    set_entry(&[late_table], experts, 0, expert, slot);
                    unpublished.push((layer, expert, slot));
                } else {
                    set_entry(&tables, experts, layer, expert, slot);
                }
            });
        }
        service.misses.fetch_add(missed as u64, Ordering::Relaxed);
        if decode {
            service.decode_misses.fetch_add(missed as u64, Ordering::Relaxed);
        }
        if routed.signaled_value() > request.signal_seq
            && service.released.fetch_add(1, Ordering::Relaxed) == 0
        {
            eprintln!(
                "expert cache: layer {} of a {}-id pass ran on before its experts were loaded (a GPU wait timed out after {:.0} ms); that pass computed with missing experts",
                request.layer,
                request.count,
                (std::time::Instant::now() - seen_at).as_secs_f64() * 1e3
            );
        }
        let loaded = trace.as_ref().map_or(0, MissTrace::now);
        if waits && let Some(w) = warmer.as_ref() {
            w.release();
        }
        if let Some(lane) = direct {
            lane.signal(request.seq);
            service.lane_answered(request.seq, seen_at.elapsed());
        }
        if request.seq == request.signal_seq {
            ready.signal(request.seq);
        }
        if let Some(t) = trace.as_mut() {
            let ready_ns = t.now();
            t.layer(LayerTiming {
                seq: request.seq,
                layer: request.layer,
                count: request.count,
                ids: ids.len(),
                misses: missed,
                late: res.misses.len() - missed + res.awaited.len(),
                popped,
                seen,
                resolved,
                loaded,
                ready: ready_ns,
            });
        }
        if let Some(a) = request.ahead.filter(|_| !ahead_ids.is_empty()) {
            let (b, local) = layer_bucket[a.layer];
            let GgufBucketRuntime { prefetcher, policy, layers, lent, .. } =
                &mut runtimes[b];
            if let Some(pf) = prefetcher.as_mut().filter(|_| lent[local].is_none()) {
                pf.issue_routed(
                    local,
                    &ahead_ids,
                    request.count,
                    policy,
                    (request.seq + 1, request.seq),
                    // SAFETY: shared-storage tables; the entries cleared are
                    // of slots no pass in flight reads (`SlotPolicy::reserve`).
                    &mut |ll, expert, slot| unsafe {
                        set_entry(&tables, experts, layers[ll], expert, slot)
                    },
                );
                predicted_bucket = Some(b);
            }
        }
        update_prefetch_counts(&service, runtimes);
        served += 1;
        if adapt && served.is_multiple_of(PROMOTE_EVERY) {
            let mut swaps = 0usize;
            for b in runtimes.iter_mut() {
                let pf = b.prefetcher.as_ref();
                let pending =
                    |l: usize, e: usize| pf.is_some_and(|pf| pf.is_outstanding(l, e));
                swaps += b.usage.promote_except(&mut b.policy, request.seq, pending);
            }
            if swaps > 0 {
                service.promotions.fetch_add(swaps as u64, Ordering::Relaxed);
            }
        }
        if let Some(path) = usage_out
            && persisted.elapsed().as_secs() >= PERSIST_SECS
        {
            let merged = merge_gguf_usage(runtimes, total_layers, experts);
            persist_ranking(&merged, path);
            persisted = std::time::Instant::now();
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/experts/expert_cache.rs"]
mod tests;
