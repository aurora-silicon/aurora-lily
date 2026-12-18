//! Memory admission tests for dense ANE projections.

use super::{
    AneQuant, LazySharedPool, LoadBudget, ProgramShape, h16_load_transient_hwx_bytes,
};

#[test]
fn load_peak_includes_transient_replay_and_pending_pool_only_once() {
    let mut budget = LoadBudget { cap: Some(128 << 20), ..Default::default() };
    let pool = LazySharedPool::new(true, 2 << 20, 12 << 20);
    let transient = h16_load_transient_hwx_bytes((16 << 20) - 1, false);
    assert_eq!(transient, 16 << 20);
    assert!(budget.fits_load(98 << 20, pool.pending_bytes(), transient));
    assert!(!budget.fits_load((98 << 20) + 1, pool.pending_bytes(), transient));
    assert!(budget.charge(16 << 20, 14 << 20, 98 << 20, 112 << 20));
    // A second program reuses the pool. With a retained snapshot the
    // resident estimate already includes the replay copy.
    let retained = h16_load_transient_hwx_bytes(8 << 20, true);
    assert!(budget.fits_load(16 << 20, 0, retained));
    assert!(!budget.fits_load(16 << 20, pool.pending_bytes(), retained));
    assert!(!budget.fits_load(16 << 20, 0, transient));
}

#[test]
fn over_budget_actual_reservation_does_not_charge_a_partial_program() {
    let mut budget = LoadBudget { cap: Some(100), ..Default::default() };
    assert!(budget.charge(10, 20, 30, 55));
    assert!(budget.fits_load(45, 0, 0));
    assert!(!budget.charge(9, 15, 30, 46));
    assert_eq!(budget.resident_bytes, 55);
    assert_eq!(budget.hwx_bytes, 10);
    assert_eq!(budget.surface_bytes, 20);
    assert_eq!(budget.non_vulkan_bytes, 30);
    assert!(!budget.fits_load(u64::MAX, 10, 10));
    assert!(budget.charge(9, 15, 30, 45));
    assert_eq!(budget.resident_bytes, 100);
    assert!(!budget.fits(1));
}

#[test]
fn per_program_surface_fallback_rechecks_linear_and_gated_costs() {
    for shape in
        [ProgramShape::linear(512, 2048, 10240), ProgramShape::gated(1024, 2048, 512)]
    {
        let shared = shape.estimate(AneQuant::Int8, false, false);
        let owned = shape.estimate(AneQuant::Int8, false, true);
        let budget = LoadBudget { cap: Some(owned - 1), ..Default::default() };
        assert!(budget.fits_load(shared, 0, 0));
        assert!(!budget.fits_load(owned, 0, 0));
        assert!(shape.estimate(AneQuant::Int8, true, true) > owned);
    }
}

#[test]
fn compile_batches_under_a_cap_check_each_layer_against_actual_usage() {
    let uncapped = LoadBudget::default();
    assert_eq!(uncapped.compile_batch_size(4), 4);
    assert_eq!(uncapped.compile_batch_size(2), 2);
    let mut capped = LoadBudget { cap: Some(100), ..Default::default() };
    assert_eq!(capped.compile_batch_size(4), 1);
    assert_eq!(capped.compile_batch_size(2), 1);
    assert!(capped.charge(16, 12, 44, 56));
    assert!(capped.fits(44));
    assert!(!capped.fits(45));
}
