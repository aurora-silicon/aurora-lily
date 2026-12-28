use super::*;

const GB: usize = 1 << 30;
fn fixture() -> (Limits, ExecutionRequest) {
    let limits = Limits {
        working_set: 32 * GB,
        paged: 2 * GB,
        floor: 5 * GB,
        limit: None,
        reserved: None,
        gpu_rows: 0,
        session_bytes: 3 * GB,
        rotation_bytes: Some(4 * GB),
    };
    let req = ExecutionRequest {
        max_seq: 8192,
        checkpoints: 3,
        requested_batch: 4,
        before_scratch: 8 * GB,
        cache_bytes: None,
        rotate: true,
    };
    (limits, req)
}

#[test]
fn kv_override_applies_to_the_live_cache_and_expert_reserve() {
    use crate::engine::LoadOptions;
    use crate::kernels::attention::KvFormat::{Q4, Q8};

    for (cli, env) in [(Q4, Q8), (Q8, Q4)] {
        let sc = SessionContext { max_seq: 16_384, checkpoints: 3, kv_format: cli };
        let mut opts = LoadOptions {
            kv_format: cli,
            session_context: Some(sc),
            ..Default::default()
        };
        assert_eq!(opts.resolve_session_kv(None), (cli, Some(sc)));
        assert_eq!(
            opts.resolve_session_kv(Some(env)),
            (env, Some(SessionContext { kv_format: env, ..sc }))
        );
        assert_eq!(opts.resolve_gguf_session(None), (cli, Some(sc)));
        for count in [1, 5] {
            opts.session_checkpoints = Some(count);
            let gguf = SessionContext { checkpoints: count, kv_format: env, ..sc };
            assert_eq!(opts.resolve_gguf_session(Some(env)), (env, Some(gguf)));
            assert_eq!(
                opts.resolve_gguf_session(None),
                (cli, Some(SessionContext { checkpoints: count, ..sc }))
            );
            assert_eq!(
                opts.resolve_session_kv(Some(env)),
                (env, Some(SessionContext { kv_format: env, ..sc }))
            );
        }
        opts.session_context = None;
        assert_eq!(opts.resolve_session_kv(Some(env)), (env, None));
        assert_eq!(opts.resolve_gguf_session(Some(env)), (env, None));
    }
}

#[test]
fn measure_scratch_and_non_vulkan_storage_once() {
    let (limits, req) = fixture();
    let plan = limits.plan(&req, 12 * GB, 2 * GB);
    assert_eq!((plan.scratch, plan.resident), (4 * GB, 14 * GB));
    assert_eq!((plan.cache_bytes, plan.schedule.max_active), (8 * GB, 2));
    let plan = limits.plan(&req, 12 * GB + 1, 2 * GB);
    assert_eq!(plan.schedule.rr_reserve, None);
}

#[test]
fn explicit_cache_overrides_reserve_and_honors_limit() {
    let (mut limits, mut req) = fixture();
    limits.rotation_bytes = None;
    limits.reserved = Some(3 * GB as u64);
    limits.limit = Some(15 * GB as u64);
    let reserved = limits.plan(&req, 12 * GB, 0);
    assert_eq!(reserved.source, BudgetSource::Reserved);
    assert_eq!(reserved.cache_bytes, 3 * GB);
    req.cache_bytes = Some(12 * GB);
    let p = limits.plan(&req, 12 * GB, 0);
    assert!(p.limited);
    assert_eq!((p.cache_bytes, p.source), (3 * GB, BudgetSource::Explicit));
}

#[test]
fn floors_and_explicit_budgets_do_not_create_room_for_active_sessions() {
    let (mut limits, mut req) = fixture();
    limits.floor = 12 * GB;
    for explicit in [None, Some(16 * GB)] {
        req.cache_bytes = explicit;
        let p = limits.plan(&req, 25 * GB, 0);
        assert_eq!(p.floored, explicit.is_none());
        assert_eq!(p.schedule.max_active, 1);
    }
}

#[test]
fn gpu_batch_admission_respects_both_the_cache_and_physical_headroom() {
    let (mut limits, mut req) = fixture();
    limits.gpu_rows = 4;
    limits.rotation_bytes = None;
    limits.floor = 12 * GB;
    for explicit in [None, Some(16 * GB), Some(2 * GB)] {
        req.cache_bytes = explicit;
        let plan = limits.plan(&req, 25 * GB, 0);
        assert_eq!(plan.schedule.max_active, 4);
        assert_eq!(plan.admission_bytes, explicit.unwrap_or(limits.floor).min(7 * GB));
        assert_eq!(limits.plan(&req, 33 * GB, 0).admission_bytes, 0);
    }
}

#[test]
fn shrinking_releases_slots_without_reallocating() {
    let mut slots = vec![1, 2, 3, 4];
    for count in [2, 0] {
        crate::engine::scheduling::resize_slots(&mut slots, count, || panic!())
            .unwrap();
        assert_eq!(slots.len(), count);
    }
}

#[test]
fn compressed_session_fit_reserves_lookahead_and_rounds_capacity() {
    let fit = SessionFit::fit(10000, 7011, 8192, 15, |c| Some(c as u64 * 10)).unwrap();
    assert_eq!((fit.context, fit.capacity, fit.reserve), (685, 700, 7000));
    let fit = SessionFit::fit(10000, 9000, 777, 16, |c| Some(c as u64 * 10)).unwrap();
    assert_eq!((fit.context, fit.capacity, fit.reserve), (777, 796, 7960));
    assert!(SessionFit::fit(10000, 5279, 8192, 15, |c| Some(c as u64 * 10)).is_err());
    assert!(SessionFit::fit(10000, 9000, 8192, usize::MAX, |_| Some(1)).is_err());
}

#[test]
fn idle_memory_pool_borrows_and_enforces_pre_reclaim_before_kv_or_vision_growth() {
    const MIB: u64 = 1 << 20;
    // Simulate a 16 GiB constrained Mac:
    // total=14 GiB, fixed=6 GiB, base_slab=4 GiB, kv_reserved=2.5 GiB,
    // vision_reserved=1 GiB, safety_margin=0.5 GiB.
    let mut pool = IdleMemoryPool::new(
        14 * 1024 * MIB,
        6 * 1024 * MIB,
        4 * 1024 * MIB,
        2560 * MIB,
        1024 * MIB,
        512 * MIB,
    )
    .expect("pool");

    // Idle KV + idle Vision = 3584 MiB available to borrow.
    assert_eq!(pool.idle_kv_bytes(), 2560 * MIB);
    assert_eq!(pool.idle_vision_bytes(), 1024 * MIB);
    assert_eq!(pool.available_to_borrow(), 3584 * MIB);

    // Borrow 3000 MiB for extra hot experts.
    assert_eq!(pool.borrow(3000 * MIB), 3000 * MIB);
    assert_eq!(pool.borrowed_bytes(), 3000 * MIB);
    assert_eq!(pool.available_to_borrow(), 584 * MIB);
    assert!(pool.invariant_holds());

    // Attempting to grow KV to 1000 MiB WITHOUT reclaiming first MUST fail.
    let need_kv = pool.reclaim_needed_for_kv(1000 * MIB);
    assert_eq!(need_kv, 416 * MIB);
    assert!(pool.set_kv_active(1000 * MIB).is_err());

    // Reclaim the exact required bytes, then KV growth succeeds.
    assert_eq!(pool.return_borrowed(need_kv), need_kv);
    pool.set_kv_active(1000 * MIB).expect("kv grow after reclaim");
    assert_eq!(pool.kv_active_bytes(), 1000 * MIB);
    assert!(pool.invariant_holds());

    // Activating a 1024 MiB vision pass requires reclaiming 1024 MiB first.
    let need_vis = pool.reclaim_needed_for_vision(1024 * MIB);
    assert_eq!(need_vis, 1024 * MIB);
    assert!(pool.set_vision_active(1024 * MIB).is_err());
    assert_eq!(pool.return_borrowed(need_vis), need_vis);
    pool.set_vision_active(1024 * MIB).expect("vision after reclaim");
    assert_eq!(pool.borrowed_bytes(), 1560 * MIB);
    assert!(pool.invariant_holds());

    // Releasing vision immediately restores 1024 MiB to borrowable headroom.
    pool.set_vision_active(0).expect("vision release");
    assert_eq!(pool.available_to_borrow(), 1024 * MIB);

    // Checked arithmetic must reject overflowing KV / vision requests cleanly.
    assert!(pool.can_fit_kv(u64::MAX).is_err());
    assert!(pool.can_fit_vision(u64::MAX).is_err());
    assert!(pool.set_kv_active(u64::MAX).is_err());
    assert!(pool.set_vision_active(u64::MAX).is_err());
}

#[test]
fn dense_ane_keeps_a_ceiling_when_gguf_needs_no_global_limit() {
    let host = Some(32 << 30);
    let available = Some(17 << 30);
    assert_eq!(
        auto_gguf_memory_limit(6 << 30, host, available, 24 << 30, None, false),
        None
    );
    assert_eq!(
        gguf_memory_ceiling(host, available, 24 << 30, None, false),
        Some((17 << 30) - 1_500_000_000)
    );
}

#[test]
fn snapshot_estimates_saturate_and_overflow_cannot_pass_admission() {
    assert_eq!(with_snapshots(10, 3, 2), 16);
    assert_eq!(with_snapshots(u64::MAX - 2, 1, 1), u64::MAX - 1);
    assert_eq!(with_snapshots(1, u64::MAX, 0), 1);
    for bytes in [with_snapshots(u64::MAX - 1, 2, 1), with_snapshots(0, 1 << 63, 2)] {
        assert_eq!(bytes, u64::MAX);
        assert!(admission_size(Some(bytes), || panic!("known size")).is_err());
    }
}

#[test]
fn admission_uses_the_fallback_only_for_an_unknown_estimate() {
    assert_eq!(admission_size(Some(0), || panic!("stateless")).unwrap(), 0);
    assert_eq!(admission_size(None, || 123).unwrap(), 123);
    assert!(admission_size(None, || usize::MAX).is_err());
}
