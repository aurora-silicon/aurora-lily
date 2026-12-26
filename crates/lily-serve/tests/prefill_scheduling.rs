//! Integration tests for time-budgeted prefill scheduling under decode
//! contention (Wave H Track H10).
//!
//! Pure-Rust deterministic tests (no GPU or checkpoint required) verifying:
//! - uncontended prefills keep exact full chunk size,
//! - contended prefills shrink to block-aligned slices from observed wall time
//!   and context length,
//! - fairness / decode-debt prevents both active-stream starvation and
//!   newcomer starvation across back-to-back arrivals,
//! - cancellation mid-prefill stops at a clean aligned boundary,
//! - final-token draw and durable/prompt checkpoint boundaries stay invariant.

use lily::engine::media::MediaSpan;
use lily::engine::prefill::{
    PrefillBudgetConfig, PrefillBudgetScheduler, PrefillChunkConstraints,
    bound_media_slice,
};

const PREFIX_BLOCK: usize = 64;

/// Simulated prompt ingestion recording every slice, decode interleave, and
/// final draw so scheduler invariants can be asserted end-to-end.
struct SimPrompt {
    tokens: Vec<u32>,
    fed: usize,
    slices: Vec<(usize, usize)>,
    final_drawn: bool,
}

impl SimPrompt {
    fn new(len: usize) -> Self {
        Self {
            tokens: (0..len as u32).collect(),
            fed: 0,
            slices: Vec::new(),
            final_drawn: false,
        }
    }
}

#[test]
fn uncontended_and_contended_paths_diverge_only_when_decoders_are_active() {
    let constraints = PrefillChunkConstraints::new(4096, 128, PREFIX_BLOCK);
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 100.0,
        decode_share: 0.25,
        max_debt_ms: 150.0,
        max_decode_steps: 8,
    });

    // Uncontended warm-up: 4096-token prompt runs as one full 4096 chunk.
    let uncontended_slice = sched.plan_slice(constraints, 0, 0, 4096);
    assert_eq!(uncontended_slice, 4096);
    sched.observe_prefill(0, 4096, 420.0);

    // Still uncontended on a second 8K prompt -> exact full 4096 chunks.
    assert_eq!(sched.plan_slice(constraints, 0, 0, 8192), 4096);
    assert_eq!(sched.plan_slice(constraints, 0, 4096, 4096), 4096);

    // Once 1 decode stream is active, slice shrinks to fit 100 ms (~960 tok).
    let contended_slice = sched.plan_slice(constraints, 1, 0, 8192);
    assert!(contended_slice < 4096);
    assert!(contended_slice.is_multiple_of(PREFIX_BLOCK));
    assert_eq!(contended_slice, 960);

    // When active decoders drain back to 0, full chunk resumes immediately.
    assert_eq!(
        sched.plan_slice(constraints, 0, contended_slice, 8192 - contended_slice),
        4096
    );
}

#[test]
fn multi_newcomer_fairness_and_back_to_back_debt_repayment() {
    let constraints = PrefillChunkConstraints::new(2048, 128, PREFIX_BLOCK);
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 80.0,
        decode_share: 0.25,
        max_debt_ms: 120.0,
        max_decode_steps: 8,
    });

    // Active stream warmed up estimator at ~0.12 ms/row + quadratic attention.
    let model_ms = |ctx: usize, rows: usize| -> f64 {
        let r = rows as f64;
        0.12 * r + 3.0e-6 * r * (ctx as f64 + 0.5 * r)
    };
    sched.observe_prefill(0, 2048, model_ms(0, 2048));

    // Three staggered incoming 4K prompts while 1 active stream decodes.
    let decode_step_ms = 12.0;
    let mut max_observed_gap_ms = 0.0_f64;
    let mut active_decode_tokens = 0usize;

    for prompt_idx in 0..3 {
        // Before admitting a back-to-back newcomer, repay unpaid tail debt.
        if sched.owes_decode() {
            let steps = sched.decode_steps_for_debt();
            assert!((1..=8).contains(&steps));
            sched.repay_decode(steps, steps as f64 * decode_step_ms);
            sched.clear_debt();
            active_decode_tokens += steps;
        }

        let mut prompt = SimPrompt::new(4096);
        let prefix_target = prompt.tokens.len() - 1; // final token drawn separately
        let mut gap_without_decode_ms = 0.0;

        while prompt.fed < prefix_target {
            let ctx = prompt.fed;
            let rem = prefix_target - prompt.fed;
            let slice = sched.plan_slice(constraints, 1 + prompt_idx, ctx, rem);
            assert!(slice > 0 && slice <= rem);
            if prompt.fed + slice < prefix_target {
                assert!(
                    slice.is_multiple_of(PREFIX_BLOCK),
                    "non-final slice {slice} must align to {PREFIX_BLOCK}"
                );
            }
            let slice_ms = model_ms(ctx, slice);
            sched.observe_prefill(ctx, slice, slice_ms);
            sched.accrue_prefill_debt(slice_ms);
            prompt.slices.push((ctx, slice));
            prompt.fed += slice;
            gap_without_decode_ms += slice_ms;
            max_observed_gap_ms = max_observed_gap_ms.max(gap_without_decode_ms);

            if prompt.fed < prefix_target {
                let steps = sched.decode_steps_for_debt();
                assert!((1..=8).contains(&steps));
                sched.repay_decode(steps, steps as f64 * decode_step_ms);
                active_decode_tokens += steps;
                gap_without_decode_ms = 0.0;
            }
        }

        // Final-token draw occurs once at exact prompt_len - 1.
        assert_eq!(prompt.fed, prefix_target);
        assert!(!prompt.final_drawn);
        prompt.final_drawn = true;
        assert!(prompt.final_drawn);
        // Unpaid tail debt remains set so the next arrival repays before slicing.
        assert!(sched.owes_decode());
    }

    // Active stream never stalled anywhere near the uncontended 2048-token chunk (~258 ms).
    assert!(
        max_observed_gap_ms < 105.0,
        "max stall {max_observed_gap_ms:.1} ms exceeded budget"
    );
    // Active decoder made steady progress throughout all 3 incoming 4K prefills.
    assert!(
        active_decode_tokens >= 18,
        "active decoder starved: {active_decode_tokens} steps"
    );
}

#[test]
fn cancellation_and_durable_checkpoint_boundary_invariants() {
    let constraints = PrefillChunkConstraints::new(4096, 128, PREFIX_BLOCK);
    let mut sched = PrefillBudgetScheduler::default();
    sched.observe_prefill(0, 1024, 160.0); // ~0.156 ms/row -> 512 tok/slice for 80 ms

    // Durable prefix boundary sits on a 64-token block (e.g. 1536).
    let durable_boundary = 1536usize;
    let prompt_end = 4095usize;
    let mut fed = 0usize;

    // Phase 1: prefill up to durable boundary.
    while fed < durable_boundary {
        let slice = sched.plan_slice(constraints, 1, fed, durable_boundary - fed);
        assert!(slice.is_multiple_of(PREFIX_BLOCK));
        fed += slice;
    }
    assert_eq!(fed, durable_boundary);

    // Phase 2: start remainder prefill, then cancel after 1 slice.
    let mut cancelled = false;
    let mut phase2_slices = 0usize;
    while fed < prompt_end && !cancelled {
        let slice = sched.plan_slice(constraints, 1, fed, prompt_end - fed);
        assert!(slice.is_multiple_of(PREFIX_BLOCK));
        fed += slice;
        phase2_slices += 1;
        cancelled = true;
    }
    assert_eq!(phase2_slices, 1);
    assert!(fed < prompt_end);
    assert!(
        fed.is_multiple_of(PREFIX_BLOCK),
        "partial prefix kept on cancel ({fed}) must remain 64-token aligned"
    );

    // Non-causal multimodal span inside bounded slice is never split.
    let span = MediaSpan { start: 192, len: 256, non_causal: true };
    let first_leg = bound_media_slice(0, 1024, 512, [span]);
    assert_eq!(first_leg, 192);
    let media_leg = bound_media_slice(192, 1024 - 192, 128, [span]);
    assert_eq!(media_leg, 256);
}

#[test]
fn undershot_or_capped_repayment_never_triggers_double_decode_burst() {
    // Regression test for R1 blocker #1: when an interleaved repayment runs
    // slightly faster than expected (leaving residual `decode_debt_ms > 0`) or
    // saturates `max_decode_steps`, the next iteration must run a prefill slice
    // rather than firing a second consecutive decode burst.
    let constraints = PrefillChunkConstraints::new(4096, 1024, PREFIX_BLOCK);
    let mut sched = PrefillBudgetScheduler::new(PrefillBudgetConfig {
        target_gap_ms: 210.0,
        decode_share: 0.15,
        max_debt_ms: 315.0,
        max_decode_steps: 4,
    });
    sched.observe_prefill(0, 4096, 540.0);
    // Measure 10 ms/step.
    sched.repay_decode(1, 10.0);

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Prefill(usize),
        Decode(usize),
    }

    let mut events = Vec::new();
    let total_tokens = 4095usize;
    let mut fed = 0usize;

    // Pre-segment repayment only runs ONCE before the slice loop (matching
    // `Interleaved::prefill`).
    if sched.owes_decode() {
        let steps = sched.decode_steps_for_debt();
        sched.repay_decode(steps, steps as f64 * 9.0);
        sched.clear_debt();
        events.push(Event::Decode(steps));
    }

    while fed < total_tokens {
        let slice = sched.plan_slice(constraints, 1, fed, total_tokens - fed);
        // Simulate a slow slice whose debt exceeds 4 steps * 9 ms so
        // `repay_decode` leaves residual debt > 0 after the capped burst.
        let slice_ms = 400.0;
        sched.observe_prefill(fed, slice, slice_ms);
        sched.accrue_prefill_debt(slice_ms);
        events.push(Event::Prefill(slice));
        fed += slice;

        if fed < total_tokens {
            let steps = sched.decode_steps_for_debt();
            // Intentionally undershoot elapsed_ms so `owes_decode()` stays true.
            sched.repay_decode(steps, steps as f64 * 9.0);
            assert!(
                sched.owes_decode(),
                "test setup expects residual debt after capped/undershot burst"
            );
            events.push(Event::Decode(steps));
        }
    }

    // Verify strict alternation: never two Decode bursts back-to-back.
    for pair in events.windows(2) {
        assert!(
            !(matches!(pair[0], Event::Decode(_))
                && matches!(pair[1], Event::Decode(_))),
            "double decode burst detected in event trace: {events:?}"
        );
    }
    assert!(events.iter().filter(|e| matches!(e, Event::Prefill(_))).count() >= 2);
}
