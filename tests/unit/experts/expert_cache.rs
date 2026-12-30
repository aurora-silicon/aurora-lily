//! Host-side tests of the expert cache's request queue: cancellation of the
//! requests a never-committed pass enqueued (`QueuedRequests`); of the
//! read pool's dispatch (`run_claimed`); and of the GPU warmer (`Warmer`).

use crate::kernels::elementwise::copy_words;
use crate::metal::MetalContext;
use crate::tensor::{DType, Tensor};
use std::collections::{HashMap, VecDeque};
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
        prefetch: Mutex::new(Default::default()),
    })
}

fn enqueue(service: &Service, seqs: impl IntoIterator<Item = u64>) {
    let mut queue = service.requests.lock().unwrap();
    for seq in seqs {
        queue.push_back(Request {
            seq,
            signal_seq: seq,
            hits_seq: None,
            layer: 0,
            ids: 0,
            count: 10,
            pos: None,
            direct: false,
            ahead: None,
        });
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

/// A warm pass nobody releases ends at the device poll cap; prints how long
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
    let cap = Warmer::poll_cap(&ctx);
    let mut times = Vec::new();
    for _ in 0..10 {
        let pass = ctx.begin().expect("pass");
        pass.dispatch_at(
            &kernel,
            &[flag.binding()],
            &[&1u32.to_ne_bytes(), &cap.to_ne_bytes()],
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
        cap,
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

/// A growth that fails partway keeps the slots it already replaced. The
/// budget must count them at their larger size from then on: also while a
/// retry asks for fewer rows than they hold, and once it has succeeded.
#[test]
fn kv_growth_accounting_survives_partial_failure_and_smaller_retry() {
    use crate::graph_ir::state::{LayerStatePlan, UnifiedState};

    const ROWS: u64 = 262_144;
    const NARROW_ROW: u64 = 64;
    // 4 MiB of K: `ROWS` of them are 1 TiB, more than any device's heap, so
    // the driver refuses the buffer without touching memory.
    const WIDE_ROW: u64 = (1 << 22) + 4;
    // An 8-slot ring of 16 f16 K and V, and 8 f32: counted once, not per row.
    const FIXED: u64 = 512 + 32;

    let ctx = MetalContext::new().expect("metal context");
    let plans = [
        LayerStatePlan::RowMajorKv { k_dim: 16, v_dim: 16, dtype: DType::F16 },
        LayerStatePlan::RowMajorKv { k_dim: 1 << 22, v_dim: 4, dtype: DType::I8 },
        LayerStatePlan::RowMajorRingKv {
            kv_dim: 16,
            dtype: DType::F16,
            window: 4,
            ring_slots: 8,
        },
        LayerStatePlan::AuxTensor { elems: 8, dtype: DType::F32, snapshot: true },
    ];
    let mut state =
        UnifiedState::new(&ctx, &plans, 4, ROWS as usize, false).expect("state");

    let svc = service();
    // No worker runs here. A stopped service still keeps the per-state ledger.
    svc.stop.store(true, Ordering::Release);
    let id = svc.next_borrow_state_id();
    let mut accounted = state.bytes() as u64;
    svc.set_state_kv_bytes(id, accounted).expect("register");
    let grow = |state: &mut UnifiedState, accounted: &mut u64, tokens: usize| {
        let mut reports = Vec::new();
        let grown = state.ensure_capacity_accounted(&ctx, tokens, accounted, |bytes| {
            reports.push(bytes);
            svc.set_state_kv_bytes(id, bytes).map(drop)
        });
        (grown, reports)
    };

    // The narrow layer grows to `ROWS`, then the wide one fails.
    let (grown, reports) = grow(&mut state, &mut accounted, ROWS as usize);
    grown.expect_err("a 1 TiB buffer cannot be allocated");
    let kept = FIXED + ROWS * NARROW_ROW + 4 * WIDE_ROW;
    assert_eq!(reports, [FIXED + ROWS * (NARROW_ROW + WIDE_ROW), kept]);
    assert_eq!(state.capacity(), 4);
    assert_eq!(state.bytes() as u64, kept);
    assert_eq!((accounted, svc.live_kv_bytes()), (kept, kept));

    // The retry needs 8 rows. What it reserves up front is what it ends with.
    let (grown, reports) = grow(&mut state, &mut accounted, 6);
    grown.expect("8 rows fit");
    let held = FIXED + ROWS * NARROW_ROW + 8 * WIDE_ROW;
    assert_eq!(reports, [held]);
    assert_eq!(state.capacity(), 8);
    assert_eq!(state.bytes() as u64, held);
    assert_eq!((accounted, svc.live_kv_bytes()), (held, held));

    // An account that is too high is not cut before the allocation, and is
    // settled to the real size after it.
    accounted = 1 << 40;
    svc.set_state_kv_bytes(id, accounted).expect("over-account");
    let (grown, reports) = grow(&mut state, &mut accounted, 9);
    grown.expect("16 rows fit");
    let held = FIXED + ROWS * NARROW_ROW + 16 * WIDE_ROW;
    assert_eq!(reports, [1 << 40, held]);
    assert_eq!((accounted, svc.live_kv_bytes()), (held, held));
}

#[test]
fn execute_borrow_control_clamps_kv_growth_past_reserved_without_aborting() {
    use super::{
        BorrowBudget, BorrowControl, BorrowReply, ExpertBorrowManager, LiveUsage, NONE,
        SlotPolicy, UsageRanking, execute_borrow_control, plan_single_slab_borrow,
    };

    const MIB: u64 = 1 << 20;
    let slot_bytes = 2 * MIB;
    let budget = BorrowBudget {
        total_budget_bytes: 128 * MIB,
        fixed_resident_bytes: 20 * MIB,
        kv_reserved_bytes: 16 * MIB,
        vision_reserved_bytes: 6 * MIB,
        safety_margin_bytes: 0,
    };
    let init = plan_single_slab_borrow(0, 24, 8, slot_bytes, 0, budget).expect("init");
    let ranking = UsageRanking::uniform(4, 8);
    let mut policy =
        SlotPolicy::new(init.plan.base_slots, 4, 8, &ranking, 0.5).expect("policy");
    let mut usage = LiveUsage::new(&ranking, init.plan.base_slots, 2);
    let mut mgr = Some(ExpertBorrowManager::new(init.pool, init.plan));
    let mut table = vec![vec![NONE; 8]; 4];

    // Expand all 11 borrowable slots (8 from KV + 3 from vision).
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
    assert_eq!(policy.borrowed_slots(), 11);

    // Populate a high borrowed slot to verify eviction clears its table entry.
    policy.assign_borrowed(23, 1, 6, false).expect("assign");
    table[1][6] = 23;

    // KV grows well past `kv_reserved_bytes` (64 MiB > 16 MiB, e.g. long >16K
    // context or multiple concurrent sessions): must reclaim all 8 KV-borrowed
    // slots cleanly WITHOUT returning Err!
    let BorrowReply::Delta(d_over) = execute_borrow_control(
        BorrowControl::PrepareKv { new_kv_active: 64 * MIB, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("over-reserved KV growth must reclaim cleanly, not abort") else {
        panic!("expected delta");
    };
    assert_eq!(d_over.slots_delta, -8);
    assert_eq!(table[1][6], NONE);
    // Vision's 3 idle slots remain borrowed; KV's 8 slots are all reclaimed.
    assert_eq!(policy.borrowed_slots(), 3);
    assert_eq!(mgr.as_ref().expect("mgr").pool().idle_kv_bytes(), 0);

    // Dropping KV back to 0 re-expands all 8 KV-borrowed slots.
    let BorrowReply::Delta(d_back) = execute_borrow_control(
        BorrowControl::PrepareKv { new_kv_active: 0, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("re-expand") else {
        panic!("expected delta");
    };
    assert_eq!(d_back.slots_delta, 8);
    assert_eq!(policy.borrowed_slots(), 11);
}

#[test]
fn drain_prefetcher_for_borrow_quiesces_queued_inflight_and_landed_reads() {
    use super::super::cache_replay::{NO_PREDICTION, PrefetchReplay};
    use super::super::expert_prefetch::{
        Launch, PredictionFile, PrefetchSetup, Prefetcher,
    };
    use super::{
        BorrowBudget, BorrowControl, BorrowReply, ExpertBorrowManager, LiveUsage, NONE,
        SlotPolicy, UsageRanking, drain_prefetcher_for_borrow, execute_borrow_control,
        plan_single_slab_borrow,
    };
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    const LAYERS: usize = 4;
    const EXPERTS: usize = 8;
    const MIB: u64 = 1 << 20;

    // Prediction file predicting cold experts 4, 5, 6, 7 across layers 0..4 at pos 0.
    let width = 4;
    let mut ids = vec![NO_PREDICTION; LAYERS * width];
    for l in 0..LAYERS {
        let base = l * width;
        ids[base..base + 4].copy_from_slice(&[4, 5, 6, 7]);
    }
    let file = PredictionFile::new(ids, 1, LAYERS, width).expect("file");
    let plan = PrefetchReplay::parse("0:4").expect("parse").expect("plan");
    // Depth 2: 2 reads launch concurrently; the rest stay queued.
    let setup = PrefetchSetup::new(plan, 2, file, LAYERS, EXPERTS).expect("setup");

    let launched = Arc::new(AtomicUsize::new(0));
    let inflight_finished = Arc::new(AtomicBool::new(false));
    let launched_c = launched.clone();
    let inflight_finished_c = inflight_finished.clone();
    let launch: Launch = Box::new(move |reads, read, _lane| {
        let idx = launched_c.fetch_add(1, Ordering::Relaxed);
        if idx == 0 {
            // Read 0 lands immediately (creates an unpublished landed read).
            reads.landed(read, Duration::ZERO);
        } else if idx == 1 {
            // Read 1 stays in flight briefly on a background thread so
            // `drain_prefetcher_for_borrow` must wait for it before shrink.
            let done = inflight_finished_c.clone();
            let reads = reads.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                done.store(true, Ordering::Release);
                reads.landed(read, Duration::from_millis(15));
            });
        } else {
            // Any subsequent read launched once lane 0 finishes lands immediately.
            reads.landed(read, Duration::ZERO);
        }
    });

    let slot_bytes = 2 * MIB;
    let budget = BorrowBudget {
        total_budget_bytes: 128 * MIB,
        fixed_resident_bytes: 20 * MIB,
        kv_reserved_bytes: 16 * MIB,
        vision_reserved_bytes: 0,
        safety_margin_bytes: 0,
    };
    let init = plan_single_slab_borrow(0, 24, 16, slot_bytes, 0, budget).expect("init");
    let ranking = UsageRanking {
        layers: LAYERS,
        experts: EXPERTS,
        counts: vec![(0..EXPERTS as u64).rev().map(|c| c + 1).collect(); LAYERS],
    };
    let mut policy =
        SlotPolicy::new(init.plan.base_slots, LAYERS, EXPERTS, &ranking, 0.5)
            .expect("policy");
    let mut usage = LiveUsage::new(&ranking, init.plan.base_slots, 2);
    let mut mgr = Some(ExpertBorrowManager::new(init.pool, init.plan));

    // Expand to all 24 slots (16 base + 8 borrowed).
    let BorrowReply::Delta(d_grow) = execute_borrow_control(
        BorrowControl::Expand,
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |_, _| {},
    )
    .expect("expand") else {
        panic!("expected delta");
    };
    assert_eq!(d_grow.slots_delta, 8);
    assert_eq!(policy.n_slots(), 24);

    let mut table = vec![vec![NONE; EXPERTS]; LAYERS];
    for (slot, l, e) in policy.initial_fill() {
        table[l][e] = slot;
    }

    let mut pf = Prefetcher::new(setup, LAYERS, EXPERTS, launch);
    // Issue prefetches for token pos 0: populates landed (read 0), in-flight
    // (read 1), and queued reads across the expanded 24-slot policy.
    pf.taken(0, Some(0), 2, &mut policy, 1, 0, &mut |l, e, s| table[l][e] = s);

    let outstanding_before = (0..LAYERS)
        .flat_map(|l| (0..EXPERTS).map(move |e| (l, e)))
        .filter(|&(l, e)| pf.is_outstanding(l, e))
        .count();
    assert!(
        outstanding_before >= 2,
        "expected queued/in-flight/landed prefetches before drain, got {outstanding_before}"
    );

    // Drain prefetcher BEFORE shrink_borrowed.
    drain_prefetcher_for_borrow(
        &mut pf,
        LAYERS,
        EXPERTS,
        &mut policy,
        &mut |l, e, s| table[l][e] = s,
    );
    assert!(
        inflight_finished.load(Ordering::Acquire),
        "in-flight background prefetch read must finish before shrink"
    );
    for l in 0..LAYERS {
        for e in 0..EXPERTS {
            assert!(
                !pf.is_outstanding(l, e),
                "layer {l} expert {e} still outstanding after drain"
            );
        }
    }

    // Reclaim all 8 borrowed slots (24 -> 16).
    let BorrowReply::Delta(d_shrink) = execute_borrow_control(
        BorrowControl::PrepareKv { new_kv_active: 16 * MIB, busy_from: None },
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |l, e| table[l][e] = NONE,
    )
    .expect("shrink after drain") else {
        panic!("expected delta");
    };
    assert_eq!(d_shrink.slots_delta, -8);
    assert_eq!(policy.n_slots(), 16);

    // No table entry may point to an evicted slot >= 16, and every resident
    // table entry must match `policy.slot_of`.
    for (l, row) in table.iter().enumerate() {
        for (e, &s) in row.iter().enumerate() {
            if s != NONE {
                assert!(
                    (s as usize) < policy.n_slots(),
                    "stale table entry layer {l} expert {e} -> slot {s} >= {}",
                    policy.n_slots()
                );
                assert_eq!(policy.slot_of(l, e), Some(s));
            }
        }
    }
}

#[test]
fn overlapping_states_kv_accounting_preserves_surviving_state_on_drop() {
    use super::{
        BorrowBudget, BorrowControl, BorrowReply, ExpertBorrowManager, LiveUsage,
        SlotPolicy, UsageRanking, execute_borrow_control, plan_single_slab_borrow,
    };

    const MIB: u64 = 1 << 20;
    let slot_bytes = 2 * MIB;
    let budget = BorrowBudget {
        total_budget_bytes: 128 * MIB,
        fixed_resident_bytes: 20 * MIB,
        kv_reserved_bytes: 16 * MIB,
        vision_reserved_bytes: 0,
        safety_margin_bytes: 0,
    };
    let init = plan_single_slab_borrow(0, 24, 16, slot_bytes, 0, budget).expect("init");
    let ranking = UsageRanking::uniform(4, 8);
    let mut policy =
        SlotPolicy::new(init.plan.base_slots, 4, 8, &ranking, 0.5).expect("policy");
    let mut usage = LiveUsage::new(&ranking, init.plan.base_slots, 2);
    let mut mgr = Some(ExpertBorrowManager::new(init.pool, init.plan));

    // Start with all 8 borrowable slots expanded.
    let _ = execute_borrow_control(
        BorrowControl::Expand,
        mgr.as_mut(),
        &mut policy,
        &mut usage,
        |_, _| {},
    )
    .expect("expand");

    let svc = service();
    let svc_worker = svc.clone();
    let worker = std::thread::spawn(move || {
        loop {
            let queue = svc_worker.requests.lock().unwrap();
            if svc_worker.stop.load(Ordering::Acquire) {
                return;
            }
            if svc_worker.has_control.load(Ordering::Acquire) {
                let ctrl = svc_worker.control.lock().unwrap().take();
                svc_worker.has_control.store(false, Ordering::Release);
                if let Some(ctrl) = ctrl {
                    drop(queue);
                    let reply = execute_borrow_control(
                        ctrl.op,
                        mgr.as_mut(),
                        &mut policy,
                        &mut usage,
                        |_, _| {},
                    );
                    let _ = ctrl.reply.send(reply);
                    continue;
                }
            }
            drop(svc_worker.wake.wait(queue).unwrap());
        }
    });

    let stats_of = |svc: &Service| -> super::ExpertBorrowStats {
        let BorrowReply::Stats(Some(st)) =
            svc.send_control(BorrowControl::Stats).expect("stats")
        else {
            panic!("expected stats");
        };
        st
    };

    // State 1 allocates 4 MiB KV (2 borrowed slots reclaimed: 8 -> 6).
    let s1 = svc.next_borrow_state_id();
    let s2 = svc.next_borrow_state_id();
    assert_ne!(s1, s2);
    let d1 = svc.set_state_kv_bytes(s1, 4 * MIB).expect("s1 create");
    assert_eq!(d1.slots_delta, -2);
    assert_eq!(svc.live_kv_bytes(), 4 * MIB);
    assert_eq!(stats_of(&svc).borrowed_slots, 6);

    // State 2 overlaps with 6 MiB KV (aggregate = 10 MiB -> 3 more reclaimed: 6 -> 3).
    let d2 = svc
        .ensure_state_kv_registered(s2, 6 * MIB)
        .expect("s2 register")
        .expect("delta");
    assert_eq!(d2.slots_delta, -3);
    assert_eq!(svc.live_kv_bytes(), 10 * MIB);
    assert_eq!(stats_of(&svc).borrowed_slots, 3);
    // Repeated steady-state check for s2 is a no-op.
    assert!(svc.ensure_state_kv_registered(s2, 6 * MIB).expect("noop").is_none());

    // Dropping State 1 (`0` bytes) MUST preserve State 2's 6 MiB KV accounting
    // (re-expanding ONLY the 2 slots freed by State 1: 3 -> 5, NOT 3 -> 8!).
    let d_drop1 = svc.set_state_kv_bytes(s1, 0).expect("s1 drop");
    assert_eq!(d_drop1.slots_delta, 2);
    assert_eq!(svc.live_kv_bytes(), 6 * MIB);
    assert_eq!(stats_of(&svc).borrowed_slots, 5);
    assert_eq!(stats_of(&svc).idle_kv_bytes, 10 * MIB);

    // Dropping State 2 releases the remaining 6 MiB and re-expands all 8 slots.
    let d_drop2 = svc.set_state_kv_bytes(s2, 0).expect("s2 drop");
    assert_eq!(d_drop2.slots_delta, 3);
    assert_eq!(svc.live_kv_bytes(), 0);
    assert_eq!(stats_of(&svc).borrowed_slots, 8);

    svc.stop.store(true, Ordering::Release);
    svc.wake.notify_all();
    worker.join().expect("worker join");
}

/// Layers of one command buffer that each hand ids to the host and wait for
/// its answer: the host gets the ids of that layer, and plain loads after the
/// wait see the bytes it wrote just before answering, over ones the GPU had
/// read a layer earlier.
#[test]
fn direct_lane_orders_host_writes_inside_a_command_buffer() {
    const ROUNDS: usize = 40;
    const N: usize = 4096;
    let ctx = MetalContext::new().expect("context");
    let Some(lane) = super::DirectLane::new(&ctx).expect("lane") else { return };
    let host = lane.host();
    let ids = Tensor::zeros(&ctx, &[8], DType::U32).expect("ids");
    let data = Tensor::zeros(&ctx, &[N], DType::U32).expect("data");
    let out = Tensor::zeros(&ctx, &[ROUNDS, N], DType::U32).expect("out");
    let sources: Vec<Tensor> = (0..ROUNDS as u32)
        .map(|r| {
            let ids: Vec<u32> = (0..8).map(|i| r * 8 + i).collect();
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[8], DType::U32)
                .expect("source")
        })
        .collect();
    // Answers that come at once, within the first looks, and after many.
    for (trip, delay_us) in [0u64, 20, 400].into_iter().enumerate() {
        let first = (trip * ROUNDS) as u64 + 1;
        let pass = ctx.begin_concurrent().expect("pass");
        pass.set_short();
        for (r, source) in sources.iter().enumerate() {
            let seq = first + r as u64;
            copy_words(&ctx, &pass, source, &ids).expect("ids");
            pass.level_barrier(&[&ids]).expect("barrier");
            lane.encode_post(&pass, seq, (&ids, 5), None).expect("post");
            lane.encode_wait(&pass, seq).expect("wait");
            pass.level_barrier(&[]).expect("barrier");
            copy_words(&ctx, &pass, &data, &out.view(r * N, &[N]).expect("row"))
                .expect("read");
            pass.level_barrier(&[&out]).expect("barrier");
        }
        let (host, bytes) = (host.clone(), data.contents_ptr() as usize);
        let served = std::thread::spawn(move || {
            let began = std::time::Instant::now();
            let mut ids = Vec::new();
            for r in 0..ROUNDS as u32 {
                let seq = first + u64::from(r);
                while !host.take(seq, &mut ids, 5) {
                    if host.gave_up() {
                        return;
                    }
                    assert!(began.elapsed().as_secs() < 5, "request {seq} not posted");
                    std::hint::spin_loop();
                }
                assert_eq!(ids, (r * 8..r * 8 + 5).collect::<Vec<_>>());
                std::thread::sleep(std::time::Duration::from_micros(delay_us));
                for i in 0..N {
                    // SAFETY: `data` outlives the thread, joined below, and
                    // the GPU waits.
                    unsafe { (bytes as *mut u32).add(i).write_volatile(seq as u32) };
                }
                host.signal(seq);
            }
        });
        let pass_res = pass.commit_wait();
        let host_res = served.join();
        pass_res.expect("pass");
        host_res.expect("host");
        assert!(!lane.host().gave_up(), "the pass gave up waiting");
        for (r, row) in out.to_u32().expect("out").chunks(N).enumerate() {
            let want = first as u32 + r as u32;
            assert!(row.iter().all(|&v| v == want), "stale bytes in round {r}");
        }
    }
}

/// Calling `publish` on a pass with no open command buffer is a no-op and
/// leaves the pass clean to commit.
#[test]
fn direct_lane_publish_without_open_segment_is_a_noop() {
    let ctx = MetalContext::new().expect("context");
    let pass = ctx.begin_concurrent().expect("pass");
    pass.publish().expect("publish on empty pass");
    pass.commit_wait().expect("commit empty pass");
}

/// A request nobody answers ends the wait and lets every later wait of the
/// pass through, and the pass reports an error instead of results.
#[test]
fn direct_lane_wait_is_bounded() {
    let ctx = MetalContext::new().expect("context");
    let Some(lane) = super::DirectLane::new(&ctx).expect("lane") else { return };
    let (buffer, base) = lane.words.binding();
    let pass = ctx.begin_concurrent().expect("pass");
    for seq in 1..=40u64 {
        // A few looks, not the second or so of a real wait.
        pass.dispatch_at(
            &lane.wait,
            &[
                (buffer, base + super::LaneHost::answer(seq)),
                (buffer, base + super::LANE_FAILED),
            ],
            &[&(seq as u32).to_ne_bytes(), &24u32.to_ne_bytes()],
            super::DirectLane::ONE,
        )
        .expect("wait");
        pass.level_barrier(&[]).expect("barrier");
    }
    let Err(error) = pass.commit_wait() else {
        panic!("the pass ran without its experts")
    };
    assert!(format!("{error:#}").contains("expert read"), "{error:#}");
    assert!(lane.host().gave_up());
}

/// Ids left from an earlier request never pass for a later one's, and a word
/// never written passes for none.
#[test]
fn direct_lane_takes_each_post_once() {
    let ctx = MetalContext::new().expect("context");
    let Some(lane) = super::DirectLane::new(&ctx).expect("lane") else { return };
    let host = lane.host();
    let mut got = Vec::new();
    for seq in [0u64, 0xffff, 0x1_0000] {
        assert!(!host.take(seq, &mut got, 4), "unwritten words taken for {seq}");
    }
    let ids = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[3u32, 0, 9, 7]),
        &[4],
        DType::U32,
    )
    .expect("ids");
    let pass = ctx.begin_concurrent().expect("pass");
    lane.encode_post(&pass, 5, (&ids, 4), None).expect("post");
    pass.commit_wait().expect("pass");
    assert!(!host.take(6, &mut got, 4));
    assert!(host.take(5, &mut got, 4));
    assert_eq!(got, [3, 0, 9, 7]);
    // The same tag, a full round later.
    assert!(!host.take(5 + 0xffff, &mut got, 4));
}

/// Lookahead ids posted alongside routed ids arrive under the same tagged
/// release/acquire handshake and out-of-range ids are filtered out.
#[test]
fn direct_lane_posts_ahead_ids_with_routed_ids() {
    let ctx = MetalContext::new().expect("context");
    let Some(lane) = super::DirectLane::new(&ctx).expect("lane") else { return };
    let host = lane.host();
    let ids = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[3u32, 0, 9, 7]),
        &[4],
        DType::U32,
    )
    .expect("ids");
    let ahead = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[2u32, 15, u32::MAX, 4]),
        &[4],
        DType::U32,
    )
    .expect("ahead");
    let pass = ctx.begin_concurrent().expect("pass");
    lane.encode_post(&pass, 9, (&ids, 4), Some((&ahead, 4))).expect("post");
    pass.commit_wait().expect("pass");
    let (mut got, mut got_ahead) = (Vec::new(), Vec::new());
    assert!(host.take_with_ahead(9, &mut got, 4, &mut got_ahead, 4, 16));
    assert_eq!(got, [3, 0, 9, 7]);
    assert_eq!(got_ahead, [2, 15, 4]);
    assert!(!host.take_with_ahead(9, &mut got, 4, &mut got_ahead, 4, 16));
}

/// The lane takes requests that fit, rests after a slow answer and opens again
/// by itself.
#[test]
fn direct_lane_rests_after_a_slow_answer_and_opens_again() {
    use super::{LANE_IDS, LANE_REST, LANE_SLOW};
    let service = service();
    assert!(service.lane_open(0, LANE_IDS));
    assert!(!service.lane_open(0, LANE_IDS + 1), "ids past the lane's room");

    service.lane_answered(10, LANE_SLOW);
    assert!(service.lane_open(10, 8), "an answer in time keeps it open");
    service.lane_answered(10, LANE_SLOW + std::time::Duration::from_nanos(1));
    assert!(!service.lane_open(10, 8));
    assert!(!service.lane_open(10 + LANE_REST - 1, 8), "the last one to rest");
    assert!(service.lane_open(10 + LANE_REST, 8));
    assert!(!service.lane_open(10 + LANE_REST, LANE_IDS + 1));
}

/// Each reason to end the command buffer picks the events, and a pass dropped
/// between a request and its wait leaves nothing for the service thread.
#[test]
fn requests_fall_back_to_the_events_and_die_with_their_pass() {
    let ctx = MetalContext::new().expect("context");
    let link = super::new_link(&ctx, true, None).expect("link");
    if link.lane.is_none() {
        return;
    }
    let ids = Tensor::zeros(&ctx, &[super::LANE_IDS + 1], DType::U32).expect("ids");
    let encode = |link: &super::ExpertCacheLink, short: bool, count: usize| {
        let pass = ctx.begin_concurrent().expect("pass");
        if short {
            pass.set_short();
        }
        let request = link.encode_request(&pass, 0, &ids, count).expect("request");
        let queue = link.service.requests.lock().unwrap();
        let last = queue.back().expect("queued");
        assert_eq!((last.seq, last.count), (request.seq, count));
        assert_eq!(last.direct, request.direct);
        drop(queue);
        drop(pass);
        assert!(queued(&link.service).is_empty(), "an abandoned request stayed queued");
        assert!(link.service.is_cancelled(request.seq));
        request.direct
    };
    assert!(encode(&link, true, 8));
    assert!(encode(&link, true, super::LANE_IDS));
    assert!(!encode(&link, false, 8), "a prefill pass");
    assert!(!encode(&link, true, super::LANE_IDS + 1), "too many ids");

    let rests_to = link.last_seq() + 2;
    link.service.lane_rests_to.store(rests_to, Ordering::Relaxed);
    assert!(!encode(&link, true, 8), "resting");
    assert!(!encode(&link, true, 8), "still resting");
    assert!(encode(&link, true, 8), "rested");

    let events_only = super::new_link(&ctx, false, None).expect("link");
    assert!(!encode(&events_only, true, 8), "no lane");
}

/// One pass whose layers go through the lane, then the events while it rests,
/// then the lane again: at every layer the host gets that layer's ids, and the
/// GPU reads what the host wrote for it. Other work runs before each wait.
#[test]
fn a_pass_mixes_direct_and_event_requests() {
    const LAYERS: usize = 12;
    const N: usize = 1024;
    let ctx = MetalContext::new().expect("context");
    let link = super::new_link(&ctx, true, None).expect("link");
    let Some(lane) = link.lane.as_ref().map(super::DirectLane::host) else { return };
    let ids = Tensor::zeros(&ctx, &[8], DType::U32).expect("ids");
    let data = Tensor::zeros(&ctx, &[N], DType::U32).expect("data");
    let out = Tensor::zeros(&ctx, &[LAYERS, N], DType::U32).expect("out");
    let side = Tensor::zeros(&ctx, &[8], DType::U32).expect("side");
    let sources: Vec<Tensor> = (0..LAYERS as u32)
        .map(|l| {
            let ids: Vec<u32> = (0..8).map(|i| l * 8 + i).collect();
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[8], DType::U32)
                .expect("source")
        })
        .collect();

    let pass = ctx.begin_concurrent().expect("pass");
    pass.set_short();
    let mut direct = Vec::new();
    for (l, source) in sources.iter().enumerate() {
        if l == 4 {
            let rests_to = link.last_seq() + 4;
            link.service.lane_rests_to.store(rests_to, Ordering::Relaxed);
        }
        copy_words(&ctx, &pass, source, &ids).expect("ids");
        pass.memory_barrier().expect("barrier");
        let request = link.encode_request(&pass, l, &ids, 8).expect("request");
        direct.push(request.direct);
        copy_words(&ctx, &pass, source, &side).expect("side work");
        link.encode_request_wait(&pass, request).expect("wait");
        let row = out.view(l * N, &[N]).expect("row");
        copy_words(&ctx, &pass, &data, &row).expect("read");
        pass.memory_barrier().expect("barrier");
    }
    let want: Vec<bool> = (0..LAYERS).map(|l| !(4..8).contains(&l)).collect();
    assert_eq!(direct, want);

    let service = link.service.clone();
    let (routed, ready) = (link.routed.clone(), link.ready.clone());
    let bytes = data.contents_ptr() as usize;
    let served = std::thread::spawn(move || {
        let began = std::time::Instant::now();
        let mut ids = Vec::new();
        for l in 0..LAYERS as u32 {
            let request = service.requests.lock().unwrap().pop_front().expect("queued");
            loop {
                let reached = if request.direct {
                    lane.take(request.seq, &mut ids, request.count)
                } else {
                    routed.signaled_value() >= request.signal_seq
                };
                if reached {
                    break;
                }
                assert!(!lane.gave_up(), "the pass gave up at layer {l}");
                assert!(began.elapsed().as_secs() < 5, "layer {l} not posted");
                std::hint::spin_loop();
            }
            if !request.direct {
                // SAFETY: the pass wrote them before signalling, and the
                // tensor outlives the thread, joined below.
                ids = unsafe {
                    core::slice::from_raw_parts(
                        request.ids as *const u32,
                        request.count,
                    )
                }
                .to_vec();
            }
            assert_eq!(ids, (l * 8..l * 8 + 8).collect::<Vec<_>>());
            for i in 0..N {
                // SAFETY: `data` outlives the thread, and the GPU waits.
                unsafe { (bytes as *mut u32).add(i).write_volatile(l + 1) };
            }
            if request.direct {
                lane.signal(request.seq);
            }
            ready.signal(request.seq);
        }
    });
    let pass_res = pass.commit_wait();
    let host_res = served.join();
    pass_res.expect("pass");
    host_res.expect("host");
    for (l, row) in out.to_u32().expect("out").chunks(N).enumerate() {
        assert!(row.iter().all(|&v| v == l as u32 + 1), "stale bytes in layer {l}");
    }
}

/// If a decode pass (`m = 1`) reserves lookahead slots stamped `seq + 1` and
/// the next pass (`seq + 1`) routes more distinct experts than `keep_free`,
/// `look_up` reclaims unrouted reservations instead of returning `Err` (`Lookup::Full`).
#[test]
fn look_up_reclaims_lookahead_reservation_when_pass_grows() {
    use crate::experts::expert_prefetch::{Prefetcher, Read, Reads};
    use crate::experts::expert_store::{LiveUsage, SlotPolicy, UsageRanking};

    let (layers, experts, n_slots) = (2usize, 16usize, 6usize);
    let ranking = UsageRanking::uniform(layers, experts);
    let mut policy =
        SlotPolicy::new(n_slots, layers, experts, &ranking, 1.0).expect("policy");
    let mut usage = LiveUsage::new(&ranking, n_slots, 2);
    let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
    let gate_rx = std::sync::Arc::new(std::sync::Mutex::new(gate_rx));
    let launch: crate::experts::expert_prefetch::Launch =
        Box::new(move |reads: &std::sync::Arc<Reads>, read: Read, _lane: usize| {
            let reads = reads.clone();
            let gate_rx = gate_rx.clone();
            std::thread::spawn(move || {
                let _ = gate_rx.lock().unwrap().recv();
                reads.landed(read, std::time::Duration::ZERO);
            });
        });
    let mut pf = Prefetcher::routed(1, layers, experts, launch);
    let mut set = |_l: usize, _e: usize, _s: u32| {};

    // Request seq=10 (`m=1`, 2 routed experts) reserves 4 lookahead experts
    // for layer 1 stamped seq=11, leaving 2 free slots. One launches in flight
    // (blocked on `gate_tx`) and three stay queued.
    let mut res = super::Resolution::default();
    super::look_up(
        &mut policy,
        &mut usage,
        Some(&mut pf),
        (0, 10, true),
        &[0, 1],
        &mut res,
        &mut set,
    )
    .expect("layer 0");
    pf.issue_routed(1, &[10, 11, 12, 13], 2, &mut policy, (11, 10), &mut set);

    // Unblock the single in-flight read as soon as `release` waits for it.
    let _ = gate_tx.send(());

    // Next request seq=11 grows to 6 distinct experts on layer 1 (all 6 slots),
    // none of which match the 4 predictions. Reclaiming both cancelled-empty
    // and in-flight/landed reservations stamped 11 must succeed without Lookup::Full.
    let missed = super::look_up(
        &mut policy,
        &mut usage,
        Some(&mut pf),
        (1, 11, true),
        &[0, 1, 2, 3, 4, 5],
        &mut res,
        &mut set,
    )
    .expect("larger pass must reclaim lookahead reservations");
    assert_eq!(missed, 6);
}

#[test]
fn layers_with_the_most_use_on_disk_get_blocks_first() {
    use super::lend::lend_order;
    let cold = [(0, 0, 5), (1, 1, 90), (0, 2, 40), (0, 3, 40), (1, 4, 7)];

    // Bucket 0 has 3 layers, bucket 1 has 2, of 8 experts each.
    let tight = lend_order(cold.to_vec(), &[(8, 3), (8, 2)], 8);
    assert_eq!(tight, [1, 2, 3], "one layer's worth of slots serves the last layer");
    let roomy = lend_order(cold.to_vec(), &[(17, 3), (15, 2)], 8);
    assert_eq!(roomy, [1, 2], "17 slots hold the two layers that stay");
    let resident = lend_order(cold.to_vec(), &[(24, 3), (16, 2)], 8);
    assert_eq!(resident, [0usize; 0], "nothing is on disk");
}

/// Layers of eight experts over a slab of eight slots, and a block for each, in
/// host memory. An expert's bytes name it, so a slot table that points at the
/// wrong place shows.
struct LoanBench {
    pool: rayon::ThreadPool,
    runtime: super::GgufBucketRuntime,
    /// Regions of the slab, and of the blocks by layer.
    slab: [Vec<u8>; 3],
    blocks: Vec<[Vec<u8>; 3]>,
    table: Vec<[u32; 8]>,
}

impl LoanBench {
    const LENS: [usize; 3] = [5, 3, 2];

    /// Layer 0 is used most: with half of the slots pinned it holds six of the
    /// eight, layer 1 the other two.
    fn new() -> Self {
        let counts =
            vec![vec![100, 90, 80, 70, 60, 50, 1, 0], vec![95, 85, 2, 2, 2, 2, 2, 2]];
        Self::with(counts, 0.5)
    }

    fn with(counts: Vec<Vec<u64>>, lru_share: f64) -> Self {
        use crate::experts::expert_store::{LiveUsage, SlotPolicy, UsageRanking};
        let layers = counts.len();
        let ranking = UsageRanking { layers, experts: 8, counts };
        let policy = SlotPolicy::new(8, layers, 8, &ranking, lru_share).unwrap();
        let mut slab = Self::LENS.map(|len| vec![0u8; 8 * len]);
        let mut bench = Self {
            pool: rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap(),
            runtime: super::GgufBucketRuntime {
                prefetcher: None,
                usage: LiveUsage::new(&ranking, 8, 2),
                slab: Self::pointers(&mut slab),
                layers: (0..layers).collect(),
                lent: (0..layers).map(|_| None).collect(),
                policy,
            },
            slab,
            blocks: vec![Self::LENS.map(|len| vec![0u8; 8 * len]); layers],
            table: vec![[super::NONE; 8]; layers],
        };
        let fill: Vec<_> = bench.runtime.policy.initial_fill().collect();
        for (slot, layer, expert) in fill {
            Self::write(&mut bench.slab, slot, layer, expert);
            bench.table[layer][expert] = slot;
        }
        bench
    }

    fn pointers(regions: &mut [Vec<u8>; 3]) -> super::GgufSlabPointers {
        super::GgufSlabPointers {
            regions: regions.each_mut().map(|region| region.as_mut_ptr() as usize),
            lens: Self::LENS,
        }
    }

    fn write(to: &mut [Vec<u8>; 3], slot: u32, layer: usize, expert: usize) {
        for (r, len) in Self::LENS.into_iter().enumerate() {
            let name = (64 * r + 8 * layer + expert + 1) as u8;
            to[r][slot as usize * len..][..len].fill(name);
        }
    }

    fn lend(&mut self, layer: usize) {
        let Self { pool, runtime, blocks, table, .. } = self;
        let mut set = |l: usize, e: usize, slot| table[l][e] = slot;
        let block = Self::pointers(&mut blocks[layer]);
        // SAFETY: host memory of this test, which nothing else touches.
        unsafe { runtime.lend(pool, layer, block, 8, &mut set) }.unwrap();
    }

    fn try_reclaim(&mut self, layer: usize, tick: u64) -> anyhow::Result<()> {
        let Self { pool, runtime, table, .. } = self;
        let mut set = |l: usize, e: usize, slot| table[l][e] = slot;
        // SAFETY: as in `lend`.
        unsafe { runtime.reclaim(pool, layer, tick, &mut set) }
    }

    fn reclaim(&mut self, layer: usize, tick: u64) {
        self.try_reclaim(layer, tick).unwrap();
        // Freed: whatever still reads it reads garbage.
        self.blocks[layer].iter_mut().for_each(|region| region.fill(0xff));
    }

    /// Serves a decode step's request as the service thread does.
    fn route(&mut self, layer: usize, ids: &[u32], tick: u64) -> usize {
        self.route_as(layer, ids, tick, true)
    }

    fn route_as(
        &mut self,
        layer: usize,
        ids: &[u32],
        tick: u64,
        decode: bool,
    ) -> usize {
        let mut res = super::Resolution::default();
        let Self { runtime, slab, blocks, table, .. } = self;
        let mut set = |l: usize, e: usize, slot| table[l][e] = slot;
        let (missed, to) = match runtime.lent[layer].as_mut() {
            Some(lent) => {
                let usage = &mut runtime.usage;
                let missed = lent.look_up(usage, (layer, decode), ids, &mut res);
                (missed, &mut blocks[layer])
            }
            None => {
                let (policy, usage) = (&mut runtime.policy, &mut runtime.usage);
                let at = (layer, tick, decode);
                let missed =
                    super::look_up(policy, usage, None, at, ids, &mut res, &mut set);
                (missed.unwrap(), slab)
            }
        };
        for &(slot, layer, expert) in &res.misses {
            Self::write(to, slot, layer, expert);
            table[layer][expert] = slot;
        }
        missed
    }

    /// The experts of `layer` a pass finds resident, their bytes checked.
    fn resident(&self, layer: usize) -> Vec<usize> {
        let lent = self.runtime.lent[layer].is_some();
        let from = if lent { &self.blocks[layer] } else { &self.slab };
        let found = (0..8).filter(|&e| self.table[layer][e] != super::NONE);
        found
            .inspect(|&e| {
                for (r, len) in Self::LENS.into_iter().enumerate() {
                    let slot = self.table[layer][e] as usize;
                    let want = vec![(64 * r + 8 * layer + e + 1) as u8; len];
                    assert_eq!(
                        from[r][slot * len..][..len],
                        want,
                        "({layer}, {e}) {r}"
                    );
                }
            })
            .collect()
    }
}

#[test]
fn a_lent_layer_keeps_its_experts_and_leaves_its_slots_to_the_others() {
    let mut b = LoanBench::new();
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 5]);
    assert_eq!(b.resident(1), [0, 1]);

    b.lend(0);
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 5], "nothing is read again");
    assert_eq!(b.resident(1), [0, 1]);

    // The six free slots take the rest of layer 1 without an eviction.
    assert_eq!(b.route(1, &[0, 2, 3, 4], 1), 3);
    assert_eq!(b.route(1, &[1, 5, 6, 7], 2), 3);
    assert_eq!(b.resident(1), [0, 1, 2, 3, 4, 5, 6, 7]);
    // The block has a slot for each expert of layer 0.
    assert_eq!(b.route(0, &[0, 6, 7], 3), 2);
    assert_eq!(b.route(0, &[0, 6, 7], 4), 0);
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn a_reclaimed_layer_returns_with_its_most_used_experts() {
    let mut b = LoanBench::new();
    let pinned = b.runtime.policy.pinned();
    b.lend(0);
    b.route(1, &[2, 3, 4, 5, 6, 7], 1);
    // Expert 7 of layer 0, of no use before the loan, becomes its most used.
    for tick in 2..2000 {
        b.route(0, &[7], tick);
    }

    b.reclaim(0, 2000);
    // Six slots again, for the five most used before and the new one.
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 7]);
    // Six of layer 1's eight made place, and two stay.
    assert_eq!(b.resident(1).len(), 2);
    assert_eq!(b.runtime.policy.pinned(), pinned);

    // The cache goes on as before: every id is served, each from the slab.
    for tick in 2001..2050 {
        let layer = tick as usize % 2;
        let ids = [0, 1, 2].map(|i| (tick as u32 + 3 * i) % 8);
        let ids = std::collections::BTreeSet::from(ids);
        let ids: Vec<u32> = ids.into_iter().collect();
        b.route(layer, &ids, tick);
        let resident = b.resident(layer);
        assert!(ids.iter().all(|&e| resident.contains(&(e as usize))));
        assert!(b.resident(0).len() + b.resident(1).len() <= 8);
    }
}

#[test]
fn a_layer_reclaimed_right_after_a_pass_leaves_that_pass_its_experts() {
    let mut b = LoanBench::new();
    let pinned = b.runtime.policy.pinned();
    b.lend(0);
    b.route(1, &[2, 3, 4, 5], 7);
    b.reclaim(0, 7);
    // Layer 1's last pass, tick 7, used four slots and two more are pinned.
    assert_eq!(b.resident(1), [0, 1, 2, 3, 4, 5]);
    assert_eq!(b.resident(0), [0, 1]);
    assert_eq!(b.runtime.policy.pinned(), pinned);

    // An older step's experts make place before those of the last pass, also
    // when that was a prefill, whose experts are the first to go otherwise.
    let mut b = LoanBench::new();
    b.lend(0);
    b.route(1, &[2, 3, 4], 5);
    b.route_as(1, &[5, 6, 7], 7, false);
    b.reclaim(0, 7);
    assert_eq!(b.resident(1), [0, 1, 5, 6, 7]);
    assert_eq!(b.resident(0), [0, 1, 2]);
    assert_eq!(b.runtime.policy.pinned(), pinned);
}

/// The last pass used every slot that is not pinned. The layer's pinned experts
/// return all the same, loan after loan.
#[test]
fn a_reclaimed_layer_gets_all_its_pinned_slots_back() {
    let mut b = LoanBench::new();
    let pinned = b.runtime.policy.pinned();
    for tick in 1..5 {
        b.lend(0);
        b.route(1, &[2, 3, 4, 5, 6, 7], tick);
        assert_eq!(b.resident(1), [0, 1, 2, 3, 4, 5, 6, 7]);
        b.reclaim(0, tick);
        assert_eq!(b.runtime.policy.pinned(), pinned, "loan {tick}");
        assert_eq!(b.resident(0), [0, 1], "loan {tick}");
        assert_eq!(b.resident(1).len(), 6, "only two make place");
    }

    // With no request in between, the slots the layer left are its own again,
    // though its last pass has just used them.
    let mut b = LoanBench::new();
    b.route(0, &[0, 1, 2, 3, 4, 5], 7);
    b.lend(0);
    b.reclaim(0, 7);
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 5]);
    assert_eq!(b.resident(1), [0, 1]);
    assert_eq!(b.runtime.policy.pinned(), pinned);
}

#[test]
fn layers_reclaimed_one_after_another_all_get_their_pinned_slots_back() {
    let counts = vec![
        vec![100, 90, 60, 0, 0, 0, 0, 0],
        vec![95, 85, 55, 0, 0, 0, 0, 0],
        vec![80, 70, 1, 1, 1, 1, 1, 1],
    ];
    // Two pinned slots for each layer, and two that are not.
    let mut b = LoanBench::with(counts, 0.25);
    assert_eq!(b.runtime.policy.pinned(), 6);
    b.lend(0);
    b.lend(1);
    assert_eq!(b.route(2, &[2, 3, 4, 5, 6, 7], 7), 6, "into every slot they left");

    b.reclaim(1, 7);
    b.reclaim(0, 7);
    assert_eq!(b.runtime.policy.pinned(), 6);
    assert_eq!(b.resident(0), [0, 1]);
    assert_eq!(b.resident(1), [0, 1]);
    assert_eq!(b.resident(2).len(), 4);
    // The next request finds the two that are not pinned free to take.
    assert_eq!(b.route(0, &[0, 2, 3], 8), 2);
    assert_eq!(b.resident(0), [0, 1, 2, 3]);
    assert_eq!(b.resident(1), [0, 1]);
}

#[test]
fn a_block_of_another_layout_is_refused_before_anything_moves() {
    let mut b = LoanBench::new();
    let pinned = b.runtime.policy.pinned();
    b.lend(0);
    let (table, left) = (b.table.clone(), b.runtime.policy.pinned());
    let lens = std::mem::replace(&mut b.runtime.slab.lens, [5, 3, 1]);
    assert!(b.try_reclaim(0, 1).is_err());
    assert_eq!(b.table, table);
    assert_eq!(b.runtime.policy.pinned(), left);
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 5], "still in the block");

    b.runtime.slab.lens = lens;
    b.reclaim(0, 1);
    assert_eq!(b.resident(0), [0, 1, 2, 3, 4, 5]);
    assert_eq!(b.runtime.policy.pinned(), pinned);
}

/// Calls `f` with a served cache of six layers over 16 slots, the layers'
/// weights and the bytes of a block.
fn with_lending_cache(
    name: &str,
    f: impl FnOnce(
        &MetalContext,
        &mut super::ExpertCache,
        &[super::lend::LendableMoe],
        usize,
    ) -> anyhow::Result<()>,
) {
    use crate::experts::expert_store::{GgufExpertStore, UsageRanking};
    use crate::gguf::GgmlType::Q8_0;
    use crate::kernels::qwen_gguf::QWeight;
    use crate::weights::{GgufLinear, LinearWeights, MlpWeights, MoeWeights};

    let (layers, experts, n) = (6usize, 8usize, 256usize);
    let tensors: Vec<_> = (0..layers)
        .flat_map(|l| ["gate", "up", "down"].map(|part| (l, part)))
        .map(|(l, part)| {
            (format!("blk.{l}.ffn_{part}_exps.weight"), vec![256, 256, 8], Q8_0)
        })
        .collect();
    crate::fixtures::with_gguf_table(name, &tensors, |g, _| {
        let ctx = MetalContext::new()?;
        let store = GgufExpertStore::open_split_gate_up(&g, layers, experts, n, n)?;
        let block = experts * store.buckets()[0].slice_bytes();
        let mut cache = super::ExpertCache::new_gguf(&ctx, &store, &[16])?;
        let ranking = UsageRanking::uniform(layers, experts);
        cache.fill_and_serve_gguf(store, &ranking, 2, None, 500, true, None)?;
        let linear = |q: QWeight| LinearWeights::Gguf(GgufLinear { parts: vec![q] });
        let moe = (0..layers)
            .map(|layer| {
                let (gate, up, down, table) = cache.gguf_layer_weights(layer)?;
                let other = || linear(gate.clone());
                Ok(super::lend::LendableMoe::new(Box::new(MoeWeights {
                    gate: other(),
                    expert_gate: linear(gate.clone()),
                    expert_up: linear(up),
                    expert_down: linear(down),
                    slot_of: Some(table),
                    cache: None,
                    ahead: None,
                    shared: MlpWeights {
                        gate_up_proj: other(),
                        gate_proj: other(),
                        up_proj: other(),
                        down_proj: other(),
                    },
                    shared_gate: other(),
                })))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        f(&ctx, &mut cache, &moe, block)
    })
    .unwrap();
}

/// A session that grows to the end of the plan and is dropped. In units of one
/// block the plan has room for four, and the KV caches grow by one at a time.
#[test]
fn blocks_go_back_before_the_kv_caches_pass_the_plan() {
    use crate::weights::{GgufLinear, LinearWeights};

    const MARGIN: usize = 1 << 14;
    with_lending_cache("lender", |ctx, cache, moe, block| {
        let ceiling = ctx.current_allocated() + 4 * block + MARGIN;
        // Weights that cannot move to a block fail before the service thread has
        // its address: it would refuse to lend the same layer again below.
        let broken: Vec<_> = moe
            .iter()
            .map(|m| {
                let mut w = m.home().clone();
                w.expert_down = LinearWeights::Gguf(GgufLinear { parts: Vec::new() });
                super::lend::LendableMoe::new(Box::new(w))
            })
            .collect();
        cache.enable_lending(ceiling as u64, MARGIN as u64, |layer| &broken[layer])?;
        let before = ctx.current_allocated();
        assert!(cache.lender().expect("a lender").lend(ctx, 0).is_err());
        assert_eq!(ctx.current_allocated(), before, "the block is freed");
        cache.enable_lending(ceiling as u64, MARGIN as u64, |layer| &moe[layer])?;
        let lender = cache.lender().expect("a lender").clone();
        let lent = || {
            assert!(ctx.current_allocated() <= ceiling, "past the plan");
            lender.lent_bytes() as f64 / block as f64
        };
        let mut kv = Vec::new();
        let mut grow = |bytes: usize| -> anyhow::Result<f64> {
            lender.make_room(ctx, bytes as u64)?;
            kv.push(Tensor::uninit(ctx, &[bytes], DType::I8)?);
            Ok(lent())
        };

        assert_eq!(grow(block / 2)?, 0.0);
        lender.lend(ctx, block as u64)?;
        assert_eq!(lent(), 2.0, "half a block used, one kept free, half too small");
        lender.lend(ctx, block as u64)?;
        assert_eq!(lent(), 2.0, "nothing changed");
        assert_eq!(grow(block)?, 2.0, "into what was kept free");
        assert_eq!(grow(block)?, 1.0);
        lender.lend(ctx, block as u64)?;
        assert_eq!(lent(), 1.0, "a block does not go back and forth");
        assert_eq!(grow(block)?, 0.0);
        assert_eq!(grow(block / 2)?, 0.0, "to the last byte of the plan");
        assert_eq!(ctx.current_allocated(), ceiling - MARGIN);
        lender.make_room(ctx, block as u64)?;
        assert_eq!(lent(), 0.0, "with nothing lent there is nothing to do");

        kv.clear();
        lender.lend(ctx, block as u64)?;
        assert_eq!(lent(), 3.0, "the next session starts small");
        lender.lend(ctx, 0)?;
        assert_eq!(lent(), 4.0);
        lender.make_room(ctx, 1)?;
        assert_eq!(lent(), 3.0, "one byte takes a block");
        Ok(())
    });
}

/// Checkpoints use what the plan keeps free for them. A session more than it
/// planned for takes blocks back, and the plan holds all the way.
#[test]
fn checkpoints_take_a_block_back_only_past_the_margin() {
    const CHECKPOINT: usize = 1 << 20;
    // Two of them, and what their buffers may round up to.
    const MARGIN: usize = 4 * CHECKPOINT;
    with_lending_cache("checkpoints", |ctx, cache, moe, block| {
        let ceiling = ctx.current_allocated() + 2 * block + MARGIN;
        cache.enable_lending(ceiling as u64, MARGIN as u64, |layer| &moe[layer])?;
        let lender = cache.lender().expect("a lender").clone();
        lender.lend(ctx, 0)?;
        assert_eq!(lender.lent_bytes(), 2 * block);

        let mut kept = Vec::new();
        let mut blocks = Vec::new();
        for _ in 0..6 {
            lender.make_room_beside(ctx, CHECKPOINT as u64)?;
            kept.push(Tensor::uninit(ctx, &[CHECKPOINT], DType::I8)?);
            assert!(ctx.current_allocated() <= ceiling, "past the plan");
            blocks.push(lender.lent_bytes() / block);
        }
        assert_eq!(blocks, [2, 2, 2, 1, 0, 0]);

        kept.clear();
        lender.lend(ctx, 0)?;
        assert_eq!(lender.lent_bytes(), 2 * block);
        lender.make_room_beside(ctx, u64::MAX)?;
        assert_eq!(lender.lent_bytes(), 0, "for something of unknown size");
        Ok(())
    });
}

/// A new lender would forget the blocks of the old one while the service thread
/// still reads them.
#[test]
fn a_lender_is_not_replaced_while_a_layer_has_a_block() {
    with_lending_cache("replaced", |ctx, cache, moe, block| {
        let ceiling = (ctx.current_allocated() + block) as u64;
        cache.enable_lending(ceiling, 0, |layer| &moe[layer])?;
        let lender = cache.lender().expect("a lender").clone();
        lender.lend(ctx, 0)?;
        assert!(cache.enable_lending(ceiling, 0, |layer| &moe[layer]).is_err());
        assert!(std::rc::Rc::ptr_eq(&lender, cache.lender().expect("a lender")));
        assert_eq!(lender.lent_bytes(), block);

        lender.make_room(ctx, u64::MAX)?;
        cache.enable_lending(ceiling, 0, |layer| &moe[layer])?;
        let next = cache.lender().expect("a lender");
        assert!(!std::rc::Rc::ptr_eq(&lender, next));
        next.lend(ctx, 0)?;
        assert_eq!(next.lent_bytes(), block, "every layer is back in the slab");
        Ok(())
    });
}

/// A verify pass encoded ahead has queued its requests, and may never run. A
/// loan does not wait for it, makes it invalid, and the passes after it are
/// served.
#[test]
fn a_pass_encoded_ahead_does_not_hold_up_a_loan() {
    with_lending_cache("ahead", |ctx, cache, moe, block| {
        let ids = Tensor::zeros(ctx, &[2], DType::U32)?;
        let ceiling = (ctx.current_allocated() + block) as u64;
        cache.enable_lending(ceiling, 0, |layer| &moe[layer])?;
        let lender = cache.lender().expect("a lender").clone();
        let link = cache.link();
        // The thread would wait for these ids for good. Should a loan wait with
        // it, this lets both go, and the test fails instead of hanging.
        let hung = |seq: u64| {
            let cancel = link.canceller(seq);
            let (done, finished) = std::sync::mpsc::channel::<()>();
            let guard = std::thread::spawn(move || {
                let limit = std::time::Duration::from_secs(60);
                let hung = finished.recv_timeout(limit).is_err();
                if hung {
                    cancel();
                }
                hung
            });
            move || {
                let _ = done.send(());
                guard.join().expect("the guard")
            }
        };
        for lent in [block, 0] {
            let hung = hung(link.enqueue(0, &ids, 2));
            let begun = ctx.passes_begun();
            if lent > 0 {
                lender.lend(ctx, 0)?;
            } else {
                lender.make_room(ctx, u64::MAX)?;
            }
            assert!(!hung(), "the loan waited for a pass that does not run");
            assert_eq!(lender.lent_bytes(), lent);
            assert_ne!(ctx.passes_begun(), begun, "the pass is still valid");
        }
        let seq = link.enqueue(0, &ids, 2);
        link.routed.signal(seq);
        assert!(link.ready.wait_until(seq, 60_000), "the next pass is not served");
        Ok(())
    });
}
