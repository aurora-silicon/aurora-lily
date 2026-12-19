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
