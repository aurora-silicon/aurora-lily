//! Host-side tests of the expert cache's request queue: cancellation of the
//! requests a never-committed pass enqueued (`QueuedRequests`); of the
//! read pool's dispatch (`run_claimed`); and of the GPU warmer (`Warmer`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::{
    QueuedRequests, REGIONS, Request, Service, WARM_OFF, WARM_ON, WARM_STARTING, Warmer,
};

fn service() -> Arc<Service> {
    Arc::new(Service {
        requests: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
        control: Mutex::new(None),
        has_control: AtomicBool::new(false),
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
        prefetch: Mutex::new(Default::default()),
    })
}

fn enqueue(service: &Service, seqs: impl IntoIterator<Item = u64>) {
    let mut queue = service.requests.lock().unwrap();
    for seq in seqs {
        queue.push_back(Request { seq, layer: 0, ids: 0, count: 10, pos: None });
    }
}

fn queued(service: &Service) -> Vec<u64> {
    service.requests.lock().unwrap().iter().map(|r| r.seq).collect()
}

#[test]
fn cancel_drops_queued_requests_and_marks_the_range() {
    let service = service();
    // Three variants of 4 layers each (seqs 1..=12), the second one committed.
    enqueue(&service, 1..=12);
    service.cancel(1, 4);
    service.cancel(9, 12);
    assert_eq!(queued(&service), vec![5, 6, 7, 8]);
    // The thread may already hold a request of a cancelled range.
    assert!(service.is_cancelled(1));
    assert!(service.is_cancelled(4));
    assert!(!service.is_cancelled(5));
    assert!(service.is_cancelled(12));
    assert!(!service.is_cancelled(13));
}

#[test]
fn ranges_below_the_served_sequence_are_pruned() {
    let service = service();
    service.cancel(1, 4);
    service.cancel(9, 12);
    assert_eq!(service.cancelled.lock().unwrap().len(), 2);
    // Serving seq 5 prunes the range below it, not the one ahead.
    assert!(!service.is_cancelled(5));
    assert_eq!(*service.cancelled.lock().unwrap(), vec![(9, 12)]);
    assert!(service.is_cancelled(10));
    // Served past it: pruned too.
    assert!(!service.is_cancelled(13));
    assert!(service.cancelled.lock().unwrap().is_empty());
}

#[test]
fn dropping_the_handle_cancels_and_keeping_it_does_not() {
    let service = service();
    enqueue(&service, 1..=8);
    let dropped =
        QueuedRequests { service: service.clone(), from: 1, to: 4, armed: true };
    let kept = QueuedRequests { service: service.clone(), from: 5, to: 8, armed: true };
    drop(dropped);
    kept.keep();
    assert_eq!(queued(&service), vec![5, 6, 7, 8]);
    assert!(service.is_cancelled(2));
    assert!(!service.is_cancelled(6));
}

#[test]
fn an_empty_range_is_never_cancelled() {
    let service = service();
    enqueue(&service, 1..=3);
    // A pass without cached layers enqueues nothing: `queued_since` would
    // return `None`; a handle with `armed == false` cancels nothing either.
    let handle =
        QueuedRequests { service: service.clone(), from: 4, to: 3, armed: false };
    drop(handle);
    assert_eq!(queued(&service), vec![1, 2, 3]);
    assert!(service.cancelled.lock().unwrap().is_empty());
}

/// The read pool's dispatch runs every task once across the caller and the
/// pool, batch after batch, and fails a batch on an error or a panic without
/// losing the other tasks or the pool.
#[test]
fn run_claimed_runs_every_task_once_and_reports_failures() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().expect("pool");
    for tasks in [0, 1, 2, 9, 37, 144] {
        let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
        let threads = Mutex::new(std::collections::HashSet::new());
        super::run_claimed(&pool, tasks, |k| {
            hits[k].fetch_add(1, Ordering::Relaxed);
            threads.lock().expect("set").insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_micros(200));
            Ok(())
        })
        .expect("batch");
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "{tasks} tasks");
        if tasks >= 37 {
            assert!(
                threads.lock().expect("set").len() > 1,
                "{tasks} tasks on one thread"
            );
        }
    }
    let err = super::run_claimed(&pool, 20, |k| {
        if k == 7 { Err(anyhow::anyhow!("region {k} unreadable")) } else { Ok(()) }
    })
    .expect_err("task 7 fails");
    assert!(err.to_string().contains("region 7"), "{err}");
    let err =
        super::run_claimed(
            &pool,
            20,
            |k| if k == 3 { panic!("bad read") } else { Ok(()) },
        )
        .expect_err("task 3 panics");
    assert!(err.to_string().contains("panicked"), "{err}");
    let after = AtomicUsize::new(0);
    super::run_claimed(&pool, 10, |_| {
        after.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })
    .expect("the pool still runs batches");
    assert_eq!(after.load(Ordering::Relaxed), 10);
}

/// `read_experts` lays each expert's nine regions out back to back, the
/// bytes `ExpertStore::read_into` reads, with and without `F_NOCACHE`, on the
/// four-layer checkpoint (`LILY_MODEL_DIR_FLASH`).
#[test]
fn read_experts_match_the_store() {
    use crate::experts::expert_store::ExpertStore;
    use crate::qwen4exp::config::Qwen4ExpConfig;
    use crate::safetensors::Checkpoint;

    let Ok(dir) = std::env::var("LILY_MODEL_DIR_FLASH") else {
        eprintln!("LILY_MODEL_DIR_FLASH unset; skipping read_experts_match_the_store");
        return;
    };
    let ckpt = Checkpoint::open(&dir).expect("checkpoint");
    let config = Qwen4ExpConfig::from_model_dir(&dir).expect("config");
    let store = ExpertStore::open(&ckpt, &config).expect("store");
    let pool = super::read_pool().expect("pool");
    let experts = [(1usize, 7usize), (0, config.num_experts - 1), (2, 300)];
    let bytes = store.slice_bytes();
    for nocache in [true, false] {
        store.set_nocache(nocache).expect("F_NOCACHE");
        let mut dst = vec![vec![0u8; bytes]; experts.len() + 1];
        super::read_experts(&pool, &store, &experts, &mut dst).expect("read_experts");
        for (&(layer, expert), got) in experts.iter().zip(&dst) {
            let mut regions: Vec<Vec<u8>> =
                store.region_lens().iter().map(|&n| vec![0u8; n]).collect();
            let want: [&mut [u8]; super::REGIONS] = regions
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>()
                .try_into()
                .expect("nine buffers");
            store.read_into(layer, expert, want).expect("read_into");
            assert!(*got == regions.concat(), "layer {layer} expert {expert}");
        }
        assert!(dst[experts.len()].iter().all(|&b| b == 0), "spare buffer written");
    }
    let mut short = vec![vec![0u8; bytes - 1]];
    assert!(super::read_experts(&pool, &store, &experts[..1], &mut short).is_err());
}

/// Every (expert, region) pair of a resolution is claimed exactly once; up
/// to `BIG_FIRST_MAX` experts, the code regions of all of them before any
/// scales or biases, and beyond it each expert's regions together.
#[test]
fn claim_order_covers_every_read_once_large_regions_first() {
    for n in [9usize, 20] {
        let order: Vec<(usize, usize)> =
            (0..n * REGIONS).map(|k| super::claimed_read(k, n)).collect();
        let expected: Vec<(usize, usize)> =
            (0..n).flat_map(|i| (0..REGIONS).map(move |r| (i, r))).collect();
        assert_eq!(order, expected, "n {n}");
    }
    for n in [1usize, 2, 5, 8] {
        let order: Vec<(usize, usize)> =
            (0..n * REGIONS).map(|k| super::claimed_read(k, n)).collect();
        let mut seen = order.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), n * REGIONS, "n {n}");
        assert!(seen.iter().all(|&(i, r)| i < n && r < REGIONS));
        let codes = [0usize, 3, 6];
        assert!(
            order[..3 * n].iter().all(|(_, r)| codes.contains(r)),
            "n {n}: {order:?}"
        );
    }
}

/// Waits up to 10 s for the warm thread to leave `from`; returns the state.
fn warm_state_after(warmer: &Warmer, from: u8) -> u8 {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let state = warmer.shared.state.load(Ordering::Acquire);
        if state != from || std::time::Instant::now() > until {
            return state;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A warm pass that fails, or panics, turns warming off; the thread stays
/// parked, and the service thread's releases and the drop still write the
/// flag the Warmer owns.
#[test]
fn a_failed_warm_pass_turns_warming_off_and_releases_stay_safe() {
    fn fails() -> anyhow::Result<()> {
        anyhow::bail!("injected for the test")
    }
    fn panics() -> anyhow::Result<()> {
        panic!("injected for the test")
    }
    for inject in [fails as fn() -> anyhow::Result<()>, panics] {
        let mut warmer = Warmer::spawn_with(Some(inject)).expect("spawn");
        assert_eq!(warm_state_after(&warmer, WARM_STARTING), WARM_ON);
        warmer.start();
        assert_eq!(warmer.generation, 1);
        assert_eq!(warm_state_after(&warmer, WARM_ON), WARM_OFF);
        warmer.release();
        assert_eq!(warmer.flag().expect("published flag").load(Ordering::Acquire), 1);
        // Off: no more passes are asked for.
        warmer.start();
        assert_eq!(warmer.generation, 1);
        warmer.release();
        assert!(warmer.handle.as_ref().is_some_and(|h| !h.is_finished()));
        drop(warmer);
    }
}

/// Warm passes run while asked for and end at the release; the thread
/// stops at the drop.
#[test]
fn warm_passes_end_at_their_release() {
    let mut warmer = Warmer::spawn().expect("spawn");
    // Asked for before the thread is ready: nothing is.
    warmer.start();
    assert!(warmer.generation <= 1);
    assert_eq!(warm_state_after(&warmer, WARM_STARTING), WARM_ON);
    for _ in 0..20 {
        warmer.start();
        std::thread::sleep(std::time::Duration::from_micros(300));
        warmer.release();
    }
    assert_eq!(warmer.shared.state.load(Ordering::Acquire), WARM_ON);
    drop(warmer);
}

/// A warm pass nobody releases ends at `Warmer::CAP` polls; prints how long
/// that takes on the GPU.
#[test]
fn a_warm_pass_nobody_releases_ends_at_its_cap() {
    use crate::metal::{Grid, MetalContext, MslVersion};
    use crate::tensor::{DType, Tensor};
    let ctx = MetalContext::new_with_profile(false).expect("metal context");
    let kernel = ctx
        .pipeline("expert_cache_warm", super::WARM_SRC, MslVersion::V3_1)
        .expect("kernel");
    let flag = Tensor::zeros(&ctx, &[1], DType::U32).expect("flag");
    let mut times = Vec::new();
    for _ in 0..10 {
        let pass = ctx.begin().expect("pass");
        pass.dispatch_at(
            &kernel,
            &[flag.binding()],
            &[&1u32.to_ne_bytes(), &Warmer::CAP.to_ne_bytes()],
            Grid::Threads { grid: (32, 1, 1), threadgroup: (32, 1, 1) },
        )
        .expect("dispatch");
        let t = pass.commit().expect("commit").wait_retain().expect("wait");
        let t = t.timing().expect("timing");
        times.push((t.gpu_end_secs - t.gpu_start_secs) * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "a warm pass of {} polls: {:.3} to {:.3} ms on the GPU (median {:.3})",
        Warmer::CAP,
        times[0],
        times[times.len() - 1],
        times[times.len() / 2]
    );
    assert!(times[times.len() / 2] < 20.0, "{times:?}");
}

#[test]
fn uniform_ranking_uses_full_lru_and_ranked_keeps_pinned() {
    use super::{UsageRanking, gguf_bucket_lru_share};

    let uniform = UsageRanking::uniform(4, 128);
    assert!(uniform.is_uniform());
    let mut ranked = UsageRanking::uniform(4, 128);
    ranked.counts[0][0] = 100;
    assert!(!ranked.is_uniform());

    // Fully resident bucket pins everything regardless of ranking.
    assert_eq!(gguf_bucket_lru_share(None, 128, 512, 4, true), 0.0);
    assert_eq!(gguf_bucket_lru_share(None, 128, 512, 4, false), 0.0);
    assert_eq!(gguf_bucket_lru_share(Some(0.25), 128, 512, 4, true), 0.0);

    // Partial bucket with no usage prior keeps all slots in LRU unless overridden.
    assert_eq!(gguf_bucket_lru_share(None, 128, 256, 4, true), 1.0);
    assert!(
        (gguf_bucket_lru_share(Some(0.25), 128, 2048, 29, true) - 0.25).abs() < 1e-6
    );
    // Partial bucket with a real usage ranking preserves pinned slots.
    let ranked_share = gguf_bucket_lru_share(None, 128, 2048, 29, false);
    assert!((ranked_share - 0.1).abs() < 1e-6, "got {ranked_share}");
}

#[test]
fn gguf_ranking_prefers_explicit_then_persisted_then_shipped() {
    use super::{ExpertCacheBuilder, UsageRanking};

    let dir =
        std::env::temp_dir().join(format!("lily-gguf-usage-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let checkpoint = dir.join("model.gguf");
    let saved = dir.join("live.json");
    let explicit = dir.join("override.json");
    let mut builder = ExpertCacheBuilder {
        checkpoint: &checkpoint,
        usage: None,
        usage_out: Some(saved.clone()),
        borrow_budget: None,
    };
    let ranking = |n| UsageRanking { layers: 1, experts: 2, counts: vec![vec![n, 0]] };
    assert!(builder.ranking(1, 2).unwrap().is_uniform());
    ranking(1).save(dir.join("expert-usage.json"), "shipped").unwrap();
    assert_eq!(builder.ranking(1, 2).unwrap().counts, ranking(1).counts);
    ranking(2).save(&saved, "saved").unwrap();
    assert_eq!(builder.ranking(1, 2).unwrap().counts, ranking(2).counts);
    // An automatic mismatch falls back to uniform even if the shipped
    // ranking would have matched. Corrupt input is always an error.
    UsageRanking::uniform(2, 2).save(&saved, "other model").unwrap();
    assert!(builder.ranking(1, 2).unwrap().is_uniform());
    std::fs::write(&saved, b"{").unwrap();
    assert!(builder.ranking(1, 2).is_err());
    builder.usage = Some(explicit.clone());
    assert!(builder.ranking(1, 2).is_err());
    ranking(3).save(&explicit, "explicit").unwrap();
    assert_eq!(builder.ranking(1, 2).unwrap().counts, ranking(3).counts);
    assert!(builder.ranking(2, 2).unwrap_err().to_string().contains("does not match"));
    assert!(builder.ranking(1, 3).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn gguf_slab_prefers_width_then_halves_rows_then_reduces_context() {
    use super::plan::SlabPlan;

    // Costs include 1,000 resident bytes, 2 bytes per row of scratch
    // and a per-session reserve of 512 bytes plus one byte per token.
    let budget = |limit, max_seq, full_rows| {
        let plan = SlabPlan {
            explicit_slots: None,
            limit: Some(limit),
            resident: 1000,
            full_rows,
            max_seq,
        };
        let mut probes = Vec::new();
        let bytes = plan
            .budget(
                1000,
                &mut probes,
                |probes, rows| {
                    probes.push(rows);
                    Ok(2 * rows as u64)
                },
                |_, tokens| 512 + tokens as u64,
            )
            .unwrap();
        (bytes, probes)
    };
    let full = 1000 + 2048 + 512 + 8192 + 1000;
    assert_eq!(budget(full, None, 1024), (1000, vec![1024, 512]));
    assert_eq!(budget(full - 1, None, 1024).0, 2023);
    assert_eq!(budget(full - 1024, None, 1024).0, 1000);
    assert_eq!(budget(full - 1025, None, 1024).0, 5095);
    assert_eq!(budget(full, Some(1), 1024).0, 5096);
    assert_eq!(budget(full + 8192, Some(32768), 1024).0, 1000);
    assert_eq!(budget(100, None, 256), (0, vec![256]));
}

#[test]
fn gguf_first_fit_stops_at_target_or_keeps_last_success() {
    use super::plan::{PrefillFit, PrefillPolicy};

    let select = |target| {
        let mut tried = Vec::new();
        let fit = PrefillPolicy::FirstFit(target)
            .select([1024, 512, 256, 128], |rows| {
                tried.push(rows);
                Ok(match rows {
                    1024 => Some((2000, 4096)),
                    512 => Some((1500, 8192)),
                    256 => Some((1200, 8192)),
                    _ => None,
                })
            })
            .unwrap()
            .unwrap();
        (fit, tried)
    };
    assert_eq!(
        select(8192),
        (PrefillFit { rows: 512, allocated: 1500, context: 8192 }, vec![1024, 512])
    );
    assert_eq!(
        select(16384),
        (
            PrefillFit { rows: 256, allocated: 1200, context: 8192 },
            vec![1024, 512, 256, 128]
        )
    );
}

#[test]
fn expert_borrow_manager_expands_into_idle_kv_vision_and_reclaims_under_pressure() {
    use super::plan::BorrowPlan;
    use super::{ExpertBorrowManager, LiveUsage, SlotPolicy, UsageRanking};
    use crate::engine::memory::IdleMemoryPool;

    const MIB: u64 = 1 << 20;
    let slot_bytes = 100 * MIB;
    // 4 layers x 8 experts = 32 total experts; base slab holds 12 slots (1200 MiB).
    // Worst-case KV reserve = 1000 MiB, vision reserve = 600 MiB, total = 4000 MiB,
    // fixed = 1000 MiB, safety margin = 200 MiB -> idle KV + vision = 1600 MiB = 16 slots.
    let pool = IdleMemoryPool::new(
        4000 * MIB,
        1000 * MIB,
        12 * slot_bytes,
        1000 * MIB,
        600 * MIB,
        200 * MIB,
    )
    .expect("pool");
    let plan = BorrowPlan::new(12, 32, slot_bytes).expect("plan");
    let mut mgr = ExpertBorrowManager::new(pool, plan);

    let ranking = UsageRanking::uniform(4, 8);
    let mut policy = SlotPolicy::new(12, 4, 8, &ranking, 0.5).expect("policy");
    let mut usage = LiveUsage::new(&ranking, 12, 2);

    // 1. Expand into idle KV (1000 MiB) + idle vision (600 MiB) -> +16 borrowed slots (total 28).
    let d1 = mgr.expand_into_idle(&mut policy, &mut usage).expect("expand");
    assert_eq!((d1.slots_delta, d1.bytes_delta), (16, (16 * slot_bytes) as i64));
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (28, 16));
    assert!(mgr.pool().invariant_holds());

    // Populate a borrowed slot with a hot expert (slot 27 -> layer 3, expert 7).
    policy.assign_borrowed(27, 3, 7, true).expect("assign borrowed");
    assert_eq!(policy.slot_of(3, 7), Some(27));

    // 2. Large KV growth to 450 MiB MUST deterministically reclaim ceil(450/100) = 5 slots BEFORE committing.
    let mut cleared = Vec::new();
    let d2 = mgr
        .prepare_kv_bytes(450 * MIB, &mut policy, &mut usage, None, |l, e| {
            cleared.push((l, e));
        })
        .expect("reclaim for kv");
    assert_eq!(d2.slots_delta, -5);
    assert_eq!(d2.bytes_delta, -((5 * slot_bytes) as i64));
    assert_eq!(policy.n_slots(), 23);
    assert_eq!(policy.slot_of(3, 7), None);
    assert_eq!(cleared, vec![(3, 7)]);
    assert_eq!(mgr.pool().kv_active_bytes(), 450 * MIB);
    assert!(mgr.pool().invariant_holds());

    // 3. Vision pass needing 600 MiB reclaims 6 more borrowed slots (550 MiB idle KV left -> 5 borrowed slots = 500 MiB).
    let d3 = mgr
        .prepare_vision_bytes(600 * MIB, &mut policy, &mut usage, None, |_, _| {})
        .expect("reclaim for vision");
    assert_eq!(d3.slots_delta, -6);
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (17, 5));
    assert_eq!(mgr.pool().vision_active_bytes(), 600 * MIB);
    assert!(mgr.pool().invariant_holds());

    // 4. Vision finishes (0 B active) -> ExpertCache re-expands by 6 slots automatically.
    let d4 = mgr
        .prepare_vision_bytes(0, &mut policy, &mut usage, None, |_, _| {})
        .expect("re-expand after vision");
    assert_eq!(d4.slots_delta, 6);
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (23, 11));

    let stats = mgr.stats(&policy);
    assert_eq!(stats.base_slots, 12);
    assert_eq!(stats.active_slots, 23);
    assert_eq!(stats.borrowed_slots, 11);
    assert_eq!(stats.reclaims, 2);
    assert_eq!(stats.evicted_experts, 1);
}

#[test]
fn expand_into_idle_rolls_back_pool_on_grow_error() {
    use super::plan::BorrowPlan;
    use super::{ExpertBorrowManager, LiveUsage, SlotPolicy, UsageRanking};
    use crate::engine::memory::IdleMemoryPool;

    // Engineer a BorrowPlan whose byte-aligned slot addition overflows `u32::MAX`
    // inside `SlotPolicy::grow_borrowed` so we verify rollback of `borrowed_bytes`.
    let slot_bytes = 1u64;
    let huge_slots = u32::MAX as usize;
    let pool =
        IdleMemoryPool::new((huge_slots as u64) + 100, 10, 6, huge_slots as u64, 0, 10)
            .expect("pool");
    let plan = BorrowPlan::new(6, huge_slots + 10, slot_bytes).expect("plan");
    let mut mgr = ExpertBorrowManager::new(pool, plan);

    let ranking = UsageRanking::uniform(2, 4);
    let mut policy = SlotPolicy::new(6, 2, 4, &ranking, 0.5).expect("policy");
    let mut usage = LiveUsage::new(&ranking, 6, 2);

    assert!(mgr.expand_into_idle(&mut policy, &mut usage).is_err());
    assert_eq!(
        mgr.pool().borrowed_bytes(),
        0,
        "pool borrowed_bytes must roll back on grow_borrowed error"
    );
    assert_eq!(policy.n_slots(), 6);
}

#[test]
fn prepare_kv_and_vision_over_budget_fail_without_evicting_borrowed_slots() {
    use super::plan::BorrowPlan;
    use super::{ExpertBorrowManager, LiveUsage, SlotPolicy, UsageRanking};
    use crate::engine::memory::IdleMemoryPool;

    const MIB: u64 = 1 << 20;
    let slot_bytes = 100 * MIB;
    let pool = IdleMemoryPool::new(
        4000 * MIB,
        1000 * MIB,
        12 * slot_bytes,
        1000 * MIB,
        600 * MIB,
        200 * MIB,
    )
    .expect("pool");
    let plan = BorrowPlan::new(12, 32, slot_bytes).expect("plan");
    let mut mgr = ExpertBorrowManager::new(pool, plan);

    let ranking = UsageRanking::uniform(4, 8);
    let mut policy = SlotPolicy::new(12, 4, 8, &ranking, 0.5).expect("policy");
    let mut usage = LiveUsage::new(&ranking, 12, 2);

    mgr.expand_into_idle(&mut policy, &mut usage).expect("expand");
    policy.assign_borrowed(27, 3, 7, false).expect("assign borrowed");
    let slots_before = policy.n_slots();
    let borrowed_before = mgr.pool().borrowed_bytes();

    // Non-borrowed footprint = 1000 + 1200 + 200 = 2400 MiB, leaving only 1600 MiB max.
    // Requesting 2000 MiB KV or 2000 MiB vision MUST fail BEFORE evicting any borrowed slot.
    let mut cleared = Vec::new();
    assert!(
        mgr.prepare_kv_bytes(2000 * MIB, &mut policy, &mut usage, None, |l, e| {
            cleared.push((l, e));
        })
        .is_err()
    );
    assert!(
        mgr.prepare_vision_bytes(2000 * MIB, &mut policy, &mut usage, None, |l, e| {
            cleared.push((l, e));
        })
        .is_err()
    );
    assert!(cleared.is_empty(), "over-budget request must not clear borrowed slots");
    assert_eq!(policy.n_slots(), slots_before);
    assert_eq!(policy.slot_of(3, 7), Some(27));
    assert_eq!(mgr.pool().borrowed_bytes(), borrowed_before);
}

#[test]
fn plan_single_slab_borrow_and_full_lifecycle_respect_slab_bounds() {
    use super::{
        BorrowBudget, BorrowControl, BorrowReply, ExpertBorrowManager, LiveUsage, NONE,
        SlotPolicy, UsageRanking, execute_borrow_control, plan_single_slab_borrow,
    };

    const MIB: u64 = 1 << 20;
    let slot_bytes = 2 * MIB;
    // 4 layers x 8 experts = 32 slices; allocated GPU slab holds 24 slots,
    // permanent floor min_base = 9 slots, KV reserve = 16 MiB (8 slots),
    // vision reserve = 6 MiB (3 slots).
    let budget = BorrowBudget {
        total_budget_bytes: 128 * MIB,
        fixed_resident_bytes: 40 * MIB,
        kv_reserved_bytes: 16 * MIB,
        vision_reserved_bytes: 6 * MIB,
        safety_margin_bytes: 4 * MIB,
    };
    let init =
        plan_single_slab_borrow(0, 24, 9, slot_bytes, 0, budget).expect("borrow init");
    // Borrowable = (16 + 6) / 2 = 11 slots; base_slots = 24 - 11 = 13 >= 9.
    assert_eq!(init.plan.base_slots, 13);
    assert_eq!(init.plan.max_total_slots, 24);
    assert!(init.plan.max_total_slots <= 24, "never exceeds GPU slab capacity");

    let ranking = UsageRanking::uniform(4, 8);
    let mut policy =
        SlotPolicy::new(init.plan.base_slots, 4, 8, &ranking, 1.0).expect("policy");
    let mut usage = LiveUsage::new(&ranking, init.plan.base_slots, 2);
    let mut mgr = Some(ExpertBorrowManager::new(init.pool, init.plan));
    let mut table = vec![vec![NONE; 8]; 4];

    // 1. Grow into idle KV + vision headroom -> all 24 slab slots active.
    let BorrowReply::Delta(d_grow) = execute_borrow_control(
        BorrowControl::Expand,
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("expand") else {
        panic!("expected delta");
    };
    assert_eq!(d_grow.slots_delta, 11);
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (24, 11));

    // 2. Simulate decode populating a high borrowed slot (slot 23 -> layer 2, expert 5).
    policy.assign_borrowed(23, 2, 5, false).expect("assign");
    table[2][5] = 23;

    // 3. KV growth to 10 MiB reclaims 5 borrowed slots and clears slot 23 in `table`.
    let BorrowReply::Delta(d_kv) = execute_borrow_control(
        BorrowControl::PrepareKv { new_kv_active: 10 * MIB, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("kv reclaim") else {
        panic!("expected delta");
    };
    assert_eq!(d_kv.slots_delta, -5);
    assert_eq!(table[2][5], NONE, "reclaimed slot must be cleared in slot table");
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (19, 6));

    // 4. Vision pass (6 MiB) reclaims 3 more slots.
    let BorrowReply::Delta(d_vis) = execute_borrow_control(
        BorrowControl::PrepareVision { new_vision_active: 6 * MIB, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("vision reclaim") else {
        panic!("expected delta");
    };
    assert_eq!(d_vis.slots_delta, -3);
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (16, 3));

    // 5. Vision finishes (0 B) + KV drops (0 B) -> re-expands all the way back to 24.
    let BorrowReply::Delta(d_vis_done) = execute_borrow_control(
        BorrowControl::PrepareVision { new_vision_active: 0, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("vision release") else {
        panic!("expected delta");
    };
    assert_eq!(d_vis_done.slots_delta, 3);
    let BorrowReply::Delta(d_kv_done) = execute_borrow_control(
        BorrowControl::PrepareKv { new_kv_active: 0, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("kv release") else {
        panic!("expected delta");
    };
    assert_eq!(d_kv_done.slots_delta, 5);
    assert_eq!((policy.n_slots(), policy.borrowed_slots()), (24, 11));

    let BorrowReply::Stats(Some(stats)) = execute_borrow_control(
        BorrowControl::Stats,
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |_, _| {},
    )
    .expect("stats") else {
        panic!("expected stats");
    };
    assert_eq!(stats.base_slots, 13);
    assert_eq!(stats.active_slots, 24);
    assert_eq!(stats.reclaims, 2);
    assert_eq!(stats.evicted_experts, 1);

    // Slab smaller than or equal to min_base disables borrowing safely.
    assert!(plan_single_slab_borrow(0, 9, 9, slot_bytes, 0, budget).is_none());
}
