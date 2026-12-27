//! Dense ANE admission must preserve the server's actual scratch and session policy.

use super::GraphLoadOptions;

#[test]
fn dense_ane_explicit_limit_only_lowers_the_live_ceiling() {
    let mut options = GraphLoadOptions::default();
    assert_eq!(options.dense_ane_ceiling(None), None);
    assert_eq!(options.dense_ane_ceiling(Some(9 << 30)), Some(9 << 30));
    options.memory_limit = Some(10 << 30);
    assert_eq!(options.dense_ane_ceiling(None), Some(10 << 30));
    assert_eq!(options.dense_ane_ceiling(Some(9 << 30)), Some(9 << 30));
    assert_eq!(options.dense_ane_ceiling(Some(11 << 30)), Some(10 << 30));
    assert_eq!(options.dense_ane_ceiling(Some(0)), Some(0));
}

#[test]
fn dense_ane_probe_uses_server_scratch_capacity_except_during_context_fit() {
    let mut options = GraphLoadOptions::default();
    assert_eq!(options.dense_ane_scratch_capacity(262144), 262144);
    options.session_max_seq = Some(17408);
    assert_eq!(options.dense_ane_scratch_capacity(262144), 17408);
    assert_eq!(options.dense_ane_scratch_capacity(8192), 8192);
    options.memory_limit = Some(10 << 30);
    assert_eq!(options.dense_ane_scratch_capacity(262144), 262144);
}

#[test]
fn dense_ane_keeps_growth_and_snapshots_when_the_requested_session_fits() {
    // BF16 KV for Qwen3.5-4B with MTP, plus representative checkpoint costs.
    let bytes = |tokens: usize, snapshots: usize| {
        (tokens as u64 * 2 * 36_864) + ((snapshots as u64) << 24)
    };
    let mut options = GraphLoadOptions {
        session_max_seq: Some(131072),
        session_checkpoints: Some(7),
        ..Default::default()
    };
    let reserve = |o: &GraphLoadOptions, room| o.dense_ane_session(262144, room, bytes);
    assert_eq!(reserve(&options, 5 << 30), (4096, bytes(4096, 7)));
    assert_eq!(reserve(&options, 10 << 30), (131072, bytes(131072, 7)));
    options.session_max_seq = Some(17408);
    options.session_checkpoints = Some(1);
    let needed = bytes(17408, 1);
    assert_eq!(reserve(&options, needed), (17408, needed));
    assert_eq!(reserve(&options, needed - 1), (4096, bytes(4096, 1)));

    // Explicit limits leave shortfalls to fit_context. ANE must yield.
    options.memory_limit = Some(8 << 30);
    assert_eq!(reserve(&options, needed - 1), (17408, needed));
}

#[test]
fn dense_ane_reserves_warmup_and_never_exceeds_the_model_window() {
    let options =
        GraphLoadOptions { session_checkpoints: Some(0), ..Default::default() };
    let snapshots = |_: usize, n: usize| n as u64;
    assert_eq!(options.dense_ane_session(2048, 0, snapshots), (2048, 1));
    assert_eq!(options.dense_ane_session(8192, 0, snapshots), (4096, 1));
}
