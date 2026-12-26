//! Prompt traversal, decode-aware prefill cost estimation, and fairness tests.

use super::*;
use std::cell::Cell;

#[test]
fn only_committed_rows_count() -> Result<()> {
    for n in 0..=13 {
        let tokens: Vec<_> = (0..n).collect();
        for limit in 0..=5 {
            let polls = Cell::new(0);
            let mut seen = Vec::new();
            let mut draws = 0;
            let fed = chunks(
                &tokens,
                3,
                &|| polls.replace(polls.get() + 1) == limit,
                |part, last| {
                    seen.extend_from_slice(part);
                    draws += usize::from(last);
                    Ok(())
                },
            )?;
            assert_eq!(fed, (3 * limit).min(tokens.len()));
            assert_eq!(seen, tokens[..fed]);
            assert_eq!(draws, usize::from(fed != 0 && fed == tokens.len()));
            assert_eq!(polls.get(), tokens.len().div_ceil(3).min(limit + 1));
        }
    }
    Ok(())
}

#[test]
fn lookahead_does_not_commit_the_next_chunk() {
    let mut visited = Vec::new();
    let result = with_lookahead(&[0, 1, 2, 3, 4], 2, &|| false, |i, part, next| {
        visited.push(i);
        assert_eq!(part[0], 2 * i as u32);
        if i == 1 {
            assert_eq!(next, Some([4].as_slice()));
            anyhow::bail!("submission failed");
        }
        assert_eq!(next, Some([2, 3].as_slice()));
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(visited, [0, 1]);
}

#[test]
fn constraints_sanitize_align_and_handle_tails() {
    let c = PrefillChunkConstraints::new(4096, 128, 64);
    assert_eq!(c.max_chunk, 4096);
    assert_eq!(c.min_chunk, 128);
    assert_eq!(c.alignment, 64);

    assert_eq!(c.align_down(0), 128);
    assert_eq!(c.align_down(127), 128);
    assert_eq!(c.align_down(128), 128);
    assert_eq!(c.align_down(191), 128);
    assert_eq!(c.align_down(192), 192);
    assert_eq!(c.align_down(1000), 960);
    assert_eq!(c.align_down(5000), 4096);

    // Non-final slices stay aligned to 64 tokens.
    assert_eq!(c.slice_len(500, 4096), 448);
    // Remaining shorter than aligned finishes in one pass.
    assert_eq!(c.slice_len(512, 300), 300);
    // Tail shorter than min_chunk and <= 25% of aligned folds into the final slice.
    assert_eq!(c.slice_len(512, 512 + 40), 552);
    assert_eq!(c.slice_len(512, 512 + 120), 632);
    // Sparse MoE (min_chunk = 1024): folds sub-min_chunk tail <= 25% of aligned.
    let moe = PrefillChunkConstraints::new(4096, 1024, 64);
    assert_eq!(moe.slice_len(1536, 1536 + 384), 1920);
    // Larger tail (> 25% of aligned or >= min_chunk) splits cleanly at alignment.
    assert_eq!(c.slice_len(128, 128 + 48), 128);
    assert_eq!(c.slice_len(512, 512 + 128), 512);
    assert_eq!(moe.slice_len(1536, 1536 + 448), 1536);
    // Zero remaining yields zero.
    assert_eq!(c.slice_len(512, 0), 0);

    // Edge cases: alignment > max_chunk, min_chunk unaligned, max_chunk not
    // divisible by alignment (must snap down so min_chunk stays aligned).
    let small = PrefillChunkConstraints::new(32, 10, 64);
    assert_eq!(small.max_chunk, 32);
    assert_eq!(small.alignment, 32);
    assert_eq!(small.min_chunk, 32);

    let unaligned_min = PrefillChunkConstraints::new(512, 70, 64);
    assert_eq!(unaligned_min.min_chunk, 128);

    let non_multiple_max = PrefillChunkConstraints::new(100, 80, 64);
    assert_eq!(non_multiple_max.max_chunk, 100);
    assert_eq!(non_multiple_max.alignment, 64);
    assert_eq!(non_multiple_max.min_chunk, 64);
    assert!(non_multiple_max.align_down(90).is_multiple_of(64));
}

#[test]
fn bound_media_slice_never_splits_non_causal_spans() {
    let spans = [
        MediaSpan { start: 100, len: 256, non_causal: true },
        MediaSpan { start: 400, len: 128, non_causal: false },
    ];
    // Stops right before the non-causal span rather than splitting inside it.
    assert_eq!(bound_media_slice(0, 1000, 256, spans), 100);
    // When starting exactly at the non-causal span, ingests the entire span.
    assert_eq!(bound_media_slice(100, 900, 128, spans), 256);
    // Past the non-causal span, causal spans do not restrict slicing.
    assert_eq!(bound_media_slice(356, 644, 128, spans), 128);
    // Non-causal span strictly beyond the requested slice does not affect it.
    assert_eq!(bound_media_slice(0, 1000, 64, spans), 64);
    // Unsorted media spans still stop at the earliest non-causal span.
    let unsorted = [
        MediaSpan { start: 300, len: 64, non_causal: true },
        MediaSpan { start: 120, len: 64, non_causal: true },
    ];
    assert_eq!(bound_media_slice(0, 1000, 512, unsorted), 120);
}

#[test]
fn uncontended_scheduler_always_uses_full_chunk_size() {
    let mut sched = PrefillBudgetScheduler::default();
    let c = PrefillChunkConstraints::new(4096, 128, 64);
    // Even after observing very slow prefill, uncontended stays at full chunk.
    sched.observe_prefill(0, 512, 4400.0);
    assert_eq!(sched.plan_slice(c, 0, 0, 16384), 4096);
    assert_eq!(sched.plan_slice(c, 0, 8192, 4096), 4096);
    assert_eq!(sched.plan_slice(c, 0, 12288, 1234), 1234);
    assert_eq!(sched.plan_slice(c, 0, 0, 0), 0);
}

#[test]
fn contended_estimator_shrinks_by_measured_speed_and_context_length() {
    let c = PrefillChunkConstraints::new(4096, 128, 64);
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 100.0,
        ..PrefillBudgetConfig::default()
    });

    // Cold start uses conservative probe scaled to max_chunk/8 (<= 512, aligned).
    let cold = sched.plan_slice(c, 1, 0, 8192);
    assert!(cold <= 512 && cold >= c.min_chunk && cold.is_multiple_of(c.alignment));

    // Simulate M5 Ultra-like model: row_ms = 0.09 ms/row, pair_ms = 4.0e-6 ms/pair.
    let true_ms = |ctx: usize, rows: usize| -> f64 {
        let r = rows as f64;
        0.09 * r + 4.0e-6 * r * (ctx as f64 + 0.5 * r)
    };
    // Observe across increasing contexts at comparable width so both linear
    // and quadratic terms fit cleanly.
    for &(ctx, rows) in &[(0, 1024), (2048, 1024), (8192, 1024), (16384, 1024)] {
        sched.observe_prefill(ctx, rows, true_ms(ctx, rows));
    }

    let slice_ctx0 = sched.plan_slice(c, 1, 0, 16384);
    let slice_ctx16k = sched.plan_slice(c, 1, 16384, 16384);
    let slice_ctx64k = sched.plan_slice(c, 1, 65536, 16384);

    assert!(slice_ctx0.is_multiple_of(64));
    assert!(slice_ctx16k.is_multiple_of(64));
    assert!(slice_ctx64k.is_multiple_of(64));
    // Longer context raises attention-pair cost, so slice size strictly shrinks.
    assert!(
        slice_ctx0 > slice_ctx16k && slice_ctx16k > slice_ctx64k,
        "expected monotonic shrink with context: ctx0={slice_ctx0}, ctx16k={slice_ctx16k}, ctx64k={slice_ctx64k}"
    );
    // Predicted duration of each non-floor slice stays within the 100 ms budget.
    for &(ctx, slice) in
        &[(0, slice_ctx0), (16384, slice_ctx16k), (65536, slice_ctx64k)]
    {
        if slice > c.min_chunk {
            let pred = sched.cost().predict_ms(ctx, slice).unwrap_or(f64::INFINITY);
            assert!(
                pred <= 100.0 + 1e-6,
                "ctx={ctx}, slice={slice} predicted {pred:.2} ms > 100 ms"
            );
        }
    }

    // Slow machine (M1-like: 512 rows in 4400 ms) clamps cleanly to min_chunk.
    let m1_c = PrefillChunkConstraints::new(512, 64, 64);
    let mut m1_sched = PrefillBudgetScheduler::default();
    m1_sched.observe_prefill(0, 512, 4400.0);
    assert_eq!(m1_sched.plan_slice(m1_c, 1, 0, 4096), 64);
}

#[test]
fn fixed_moe_weight_floor_is_not_misattributed_to_quadratic_pair_cost() {
    // Pure linear + fixed MoE weight-read floor (`F = 50 ms`, `row_ms = 0.11`,
    // `pair_ms = 0.0`). Moving from an uncontended 4096-row pass at ctx=0 to a
    // smaller 1024-row contended slice at ctx=4096 must infer `fixed_ms` rather
    // than attributing `F / rows` to `pair_ms`.
    let mut est = PrefillCostEstimator::default();
    let true_ms = |rows: usize| 50.0 + 0.11 * rows as f64;
    est.observe(0, 4096, true_ms(4096));
    est.observe(4096, 1024, true_ms(1024));

    let (row_ms, pair_ms) = est.coeffs().unwrap_or((0.0, f64::INFINITY));
    assert!(
        pair_ms < 1e-9,
        "fixed weight floor leaked into quadratic pair_ms: {pair_ms}"
    );
    assert!(
        (est.fixed_ms() - 50.0).abs() < 2.0,
        "expected fixed_ms ~50 ms, got {:.2}",
        est.fixed_ms()
    );
    assert!((row_ms - 0.11).abs() < 0.01, "expected row_ms ~0.11, got {row_ms:.4}");
    // At 32K context, predicted cost should stay close to true ~162.6 ms.
    let pred_32k = est.predict_ms(32768, 1024).unwrap_or(0.0);
    assert!(
        (pred_32k - true_ms(1024)).abs() < 5.0,
        "32K prediction drifted: {pred_32k:.1} ms vs {:.1} ms",
        true_ms(1024)
    );
}

#[test]
fn decode_step_ewma_clamps_outliers_skips_dirty_samples_and_handles_inf() {
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 210.0,
        decode_share: 0.15,
        max_debt_ms: 315.0,
        max_decode_steps: 8,
    });

    // Establish baseline 10 ms/step.
    sched.accrue_prefill_debt(200.0);
    sched.repay_decode(2, 20.0);
    assert_eq!(sched.decode_step_ms(), Some(10.0));

    // A burst where a row finished (`update_step_ewma = false`) still repays
    // debt but does not pollute `decode_step_ms`.
    sched.accrue_prefill_debt(200.0);
    sched.repay_decode_with_sample(1, 250.0, false);
    assert_eq!(sched.decode_step_ms(), Some(10.0));
    assert!(!sched.owes_decode());

    // Even when `update_step_ewma = true`, a 50x spike is clamped to 3x prev.
    sched.accrue_prefill_debt(200.0);
    sched.repay_decode(1, 500.0);
    let step_ms = sched.decode_step_ms().unwrap_or(0.0);
    assert!(step_ms <= 17.5, "expected 3x-clamped EWMA <= 17.0 ms, got {step_ms:.2}");

    // Subnormal/tiny step_ms causing `debt / step_ms == +Inf` maps to max_steps.
    let mut inf_sched = PrefillBudgetScheduler::default();
    inf_sched.repay_decode(1, f64::MIN_POSITIVE);
    inf_sched.accrue_prefill_debt(200.0);
    assert_eq!(inf_sched.decode_steps_for_debt(), MAX_INTERLEAVED_DECODE_STEPS);
}

#[test]
fn outlier_clamping_and_tiny_sample_filtering() {
    let mut est = PrefillCostEstimator::default();
    let c = PrefillChunkConstraints::new(4096, 128, 64);

    // Tiny tails (< MIN_COST_SAMPLE_ROWS) and invalid durations are ignored.
    est.observe(0, 8, 50.0);
    est.observe(0, 256, 0.0);
    est.observe(0, 256, f64::NAN);
    est.observe(0, 256, f64::INFINITY);
    assert!(!est.has_samples());

    // Warm up at steady 0.10 ms/row (~10k tok/s).
    for _ in 0..5 {
        est.observe(0, 512, 51.2);
    }
    let steady = est.target_rows(c, 0, 8192, 80.0);
    assert_eq!(steady, 768);

    // One 10x OS hiccup spike should be dampened and not collapse to min_chunk.
    est.observe(0, 512, 512.0);
    let after_spike = est.target_rows(c, 0, 8192, 80.0);
    assert!(
        after_spike >= 512,
        "isolated spike collapsed slice too aggressively: {after_spike}"
    );
}

#[test]
fn decode_debt_bounds_interleaving_and_prevents_newcomer_starvation() {
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 80.0,
        decode_share: 0.25,
        max_debt_ms: 120.0,
        max_decode_steps: 8,
    });

    assert!(!sched.owes_decode());
    assert_eq!(sched.decode_steps_for_debt(), COLD_START_DECODE_STEPS);

    // Slow cold slice accrues debt but caps at max_debt_ms.
    sched.accrue_prefill_debt(2000.0);
    assert!(sched.owes_decode());
    assert!((sched.decode_debt_ms() - 120.0).abs() < 1e-9);

    // First repayment measures 10 ms/step (2 steps = 20 ms).
    sched.repay_decode(2, 20.0);
    assert!((sched.decode_debt_ms() - 100.0).abs() < 1e-9);
    // 100 ms / 10 ms = 10 steps -> capped at max_decode_steps (8).
    assert_eq!(sched.decode_steps_for_debt(), 8);

    // Normal 80 ms slice with 25% share -> 20 ms debt -> 2 steps at 10 ms/step.
    sched.clear_debt();
    sched.accrue_prefill_debt(80.0);
    assert!((sched.decode_debt_ms() - 20.0).abs() < 1e-9);
    assert_eq!(sched.decode_steps_for_debt(), 2);
    sched.repay_decode(2, 20.0);
    assert!(!sched.owes_decode());

    // Even when decode is slower than debt (e.g. 50 ms/step), active decoders
    // still get at least 1 guaranteed step between slices.
    let mut slow_decode = PrefillBudgetScheduler::default();
    slow_decode.accrue_prefill_debt(80.0);
    slow_decode.repay_decode(1, 50.0);
    slow_decode.accrue_prefill_debt(80.0);
    assert_eq!(slow_decode.decode_steps_for_debt(), 1);
}

#[test]
fn simulated_contended_prefill_makes_bounded_progress_and_respects_cancel() {
    let c = PrefillChunkConstraints::new(2048, 128, 64);
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 80.0,
        decode_share: 0.25,
        max_debt_ms: 120.0,
        max_decode_steps: 8,
    });
    // Warm up from an active stream's uncontended prefill (2048 tokens in 220 ms).
    sched.observe_prefill(0, 2048, 220.0);

    // Incoming 4095-token prompt (n - 1 before final draw) under 1 active decoder.
    let prompt_prefix = 4095usize;
    let mut fed = 0usize;
    let mut slices = Vec::new();
    let mut total_decode_steps = 0usize;
    while fed < prompt_prefix {
        let slice = sched.plan_slice(c, 1, fed, prompt_prefix - fed);
        assert!(slice > 0);
        if fed + slice < prompt_prefix {
            assert!(
                slice.is_multiple_of(c.alignment),
                "non-final slice {slice} not aligned to {}",
                c.alignment
            );
        }
        let slice_ms = slice as f64 * (220.0 / 2048.0);
        sched.observe_prefill(fed, slice, slice_ms);
        sched.accrue_prefill_debt(slice_ms);
        slices.push(slice);
        fed += slice;
        if fed < prompt_prefix {
            let steps = sched.decode_steps_for_debt();
            assert!((1..=8).contains(&steps));
            sched.repay_decode(steps, steps as f64 * 12.0);
            total_decode_steps += steps;
        }
    }
    assert_eq!(fed, prompt_prefix);
    assert!(slices.len() >= 5, "4K prompt should be sliced: {slices:?}");
    assert!(
        slices.iter().all(|&s| s <= 768),
        "each slice should respect the 80 ms gap budget: {slices:?}"
    );
    assert!(total_decode_steps > 0 && total_decode_steps <= slices.len() * 8);

    // Cancellation mid-prefill stops immediately at an aligned boundary.
    let mut cancelled_fed = 0usize;
    let cancel_after_slices = 2usize;
    for step_idx in 0..10 {
        if step_idx == cancel_after_slices {
            break;
        }
        let slice =
            sched.plan_slice(c, 1, cancelled_fed, prompt_prefix - cancelled_fed);
        cancelled_fed += slice;
    }
    assert!(cancelled_fed < prompt_prefix);
    assert!(
        cancelled_fed.is_multiple_of(64),
        "cancelled partial prefix {cancelled_fed} should sit on a 64-token checkpoint block"
    );
}
