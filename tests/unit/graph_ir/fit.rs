use anyhow::{anyhow, bail};

use super::*;

#[test]
fn select_prefill_rows_steps_down_until_context_fits() {
    let mut probed = Vec::new();
    let limit = 16u64 << 30;
    let (rows, allocated, context) = select_prefill_rows_for_limit(
        1024,
        limit,
        |r| {
            probed.push(r);
            if r == 1024 {
                bail!("vkAllocateMemory failed: ERROR_OUT_OF_DEVICE_MEMORY");
            }
            Ok((r as u64) * 100)
        },
        |bytes| {
            if bytes <= 25_600 { Ok(16_384) } else { bail!("context too small") }
        },
    )
    .expect("256 rows should fit");

    assert_eq!(probed, vec![1024, 512, 256]);
    assert_eq!(rows, 256);
    assert_eq!(allocated, 25_600);
    assert_eq!(context, 16_384);
}

#[test]
fn select_prefill_rows_honors_start_rows_cap() {
    let mut probed = Vec::new();
    let (rows, allocated, context) = select_prefill_rows_for_limit(
        128,
        8u64 << 30,
        |r| {
            probed.push(r);
            Ok((r as u64) * 10)
        },
        |_| Ok(8_192),
    )
    .expect("128 rows should fit");

    assert_eq!(probed, vec![128]);
    assert_eq!(rows, 128);
    assert_eq!(allocated, 1_280);
    assert_eq!(context, 8_192);
}

#[test]
fn select_prefill_rows_errors_when_minimum_does_not_fit() {
    let mut probed = Vec::new();
    let err = select_prefill_rows_for_limit(
        256,
        12u64 << 30,
        |r| {
            probed.push(r);
            Ok((r as u64) * 100)
        },
        |_| bail!("context below minimum"),
    )
    .expect_err("no width should fit");

    assert_eq!(probed, vec![256, 128, 64, 32]);
    assert!(
        err.to_string().contains("--memory-limit-gb 12.0"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn select_prefill_rows_propagates_non_oom_and_preserves_last_oom() {
    let mut probed = Vec::new();
    let err = select_prefill_rows_for_limit(
        256,
        10u64 << 30,
        |r| {
            probed.push(r);
            if r == 128 {
                bail!("corrupt shader pipeline");
            }
            Ok(100)
        },
        |_| bail!("context below minimum"),
    )
    .expect_err("non-OOM error must stop stepping down");

    assert_eq!(probed, vec![256, 128]);
    assert!(err.to_string().contains("corrupt shader pipeline"));

    let mut oom_probed = Vec::new();
    let err = select_prefill_rows_for_limit(
        64,
        10u64 << 30,
        |r| {
            oom_probed.push(r);
            Err(anyhow!("failed to allocate scratch for {r} rows"))
        },
        |_| Ok(16_384),
    )
    .expect_err("all OOM probes must fail");

    assert_eq!(oom_probed, vec![64, 32]);
    assert!(format!("{err:#}").contains("--memory-limit-gb 10.0"));
    assert!(format!("{err:#}").contains("failed to allocate scratch for 32 rows"));
}

#[test]
fn fit_with_ane_fallback_succeeds_without_dropping_ane() {
    struct FakeModel {
        auto_ane: bool,
    }
    let mut model = FakeModel { auto_ane: true };
    let mut drop_calls = 0usize;
    let out = fit_with_ane_fallback(
        &mut model,
        "test ane",
        |m| {
            assert!(m.auto_ane);
            Ok(42usize)
        },
        |m, _| {
            drop_calls += 1;
            m.auto_ane = false;
            true
        },
    )
    .expect("first try should succeed");

    assert_eq!(out, 42);
    assert!(model.auto_ane);
    assert_eq!(drop_calls, 0);
}

#[test]
fn fit_with_ane_fallback_drops_auto_ane_and_retries_once() {
    struct FakeModel {
        auto_ane: bool,
    }
    let mut model = FakeModel { auto_ane: true };
    let mut attempts = 0usize;
    let mut seen_err = None;
    let out = fit_with_ane_fallback(
        &mut model,
        "test ane",
        |m| {
            attempts += 1;
            if m.auto_ane {
                bail!("initial fit OOM");
            }
            Ok(8192usize)
        },
        |m, err| {
            seen_err = Some(err.to_string());
            if m.auto_ane {
                m.auto_ane = false;
                true
            } else {
                false
            }
        },
    )
    .expect("retry after dropping auto ANE should succeed");

    assert_eq!(out, 8192);
    assert_eq!(attempts, 2);
    assert!(!model.auto_ane);
    assert_eq!(seen_err.as_deref(), Some("initial fit OOM"));
}

#[test]
fn fit_with_ane_fallback_returns_original_error_when_no_auto_ane() {
    struct FakeModel {
        auto_ane: bool,
    }
    let mut model = FakeModel { auto_ane: false };
    let mut attempts = 0usize;
    let err = fit_with_ane_fallback(
        &mut model,
        "test ane",
        |_| -> Result<()> {
            attempts += 1;
            bail!("hard memory limit error")
        },
        |m, _| {
            if m.auto_ane {
                m.auto_ane = false;
                true
            } else {
                false
            }
        },
    )
    .expect_err("should return original error when no auto ANE is active");

    assert_eq!(attempts, 1);
    assert_eq!(err.to_string(), "hard memory limit error");
}
