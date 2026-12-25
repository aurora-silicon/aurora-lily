use super::*;

#[test]
fn verified_prefix_excludes_the_fresh_draw_even_when_the_context_clips_a_match() {
    let drafts = [4, 5, 6, 7];
    for verified in 0..drafts.len() {
        let prefix = verified_prefix(&drafts, &drafts[..=verified]).unwrap();
        assert_eq!(prefix.verified, verified);
        assert_eq!(prefix.confirmed, verified);
    }
    let full = verified_prefix(&drafts, &[4, 5, 6, 7, 8]).unwrap();
    assert_eq!((full.verified, full.confirmed), (4, 4));
    let plain = verified_prefix(&[], &[9]).unwrap();
    assert_eq!((plain.verified, plain.confirmed), (0, 0));
}

#[test]
fn verified_prefix_stops_at_the_first_miss_and_can_be_cut_short() {
    let draws = [4, 5, 9, 7, 8];
    let prefix = verified_prefix(&[4, 5, 6, 7], &draws).unwrap();
    assert_eq!((prefix.verified, prefix.confirmed), (4, 2));
    assert_eq!(kept_rows(prefix.confirmed, draws.len()).unwrap(), 3);
    // A callback ending at 5 keeps the pending input and draft 4 fed.
    assert_eq!(kept_rows(1, draws.len()).unwrap(), 2);
    assert_eq!(kept_rows(0, 1).unwrap(), 1);
    assert!(kept_rows(1, 1).is_err());
    assert!(kept_rows(usize::MAX, 0).is_err());
    assert!(verified_prefix(&[4], &[]).is_err());
    assert!(verified_prefix(&[4], &[4, 5, 6]).is_err());
}

#[test]
fn fully_clipped_copies_do_not_count_as_misses() {
    let mut copy = ContextCopy::new(true);
    let initial = copy.copy_alpha;
    for _ in 0..2 {
        copy.note_outcome_with_mtp(true, 0, 0, 0.8);
    }
    assert_eq!(copy.copy_alpha, initial);
    assert_eq!(copy.copy_steps, 0);
    assert_eq!(copy.cooldown, 0);
}

#[test]
fn adaptive_depth_ramps_up_on_high_acceptance_and_down_on_misses() {
    let mut ctrl = AdaptiveDepth::new(6, true);
    assert_eq!(ctrl.depth(), 3);

    // Saturated full-chain acceptances with modest marginal cost should climb up.
    for _ in 0..12 {
        let k = ctrl.depth();
        let ms = 10.0 * (1.0 + 0.08 * (k - 1) as f64);
        ctrl.observe(k, k, ms);
    }
    assert!(
        ctrl.depth() >= 5,
        "expected adaptive depth to climb >= 5 on sustained 100% acceptance, got {}",
        ctrl.depth()
    );

    // Sudden high-entropy collapse (0 accepted) should drop back to depth 1 quickly.
    for _ in 0..4 {
        let k = ctrl.depth();
        let ms = 10.0 * (1.0 + 0.08 * (k - 1) as f64);
        ctrl.observe(k, 0, ms);
    }
    assert_eq!(ctrl.depth(), 1, "expected fast drop to depth 1 on repeated misses");
}

#[test]
fn wide_mtp_restarts_conservatively_after_a_hybrid_switch() {
    let mut ctrl = AdaptiveDepth::new(7, true);
    assert_eq!(ctrl.depth(), 3);
    for _ in 0..12 {
        let k = ctrl.depth();
        ctrl.observe(k, k, 12.0 + 1.7 * k as f64);
    }
    assert_eq!(ctrl.depth(), 7);
    for _ in 0..4 {
        let k = ctrl.depth();
        ctrl.observe(k, 0, 12.0 + 1.7 * k as f64);
    }
    assert_eq!(ctrl.depth(), 1);

    // DFlash2 manages its own width. Returning to native MTP should
    // discard both the cold streak and the previous chain timings.
    ctrl.observe_alpha_only(7, 0, false);
    ctrl.reset_for_drafter_switch();
    assert_eq!(ctrl.depth(), 3);
    assert_eq!(ctrl.estimated_ms(7), AdaptiveDepth::new(7, true).estimated_ms(7));
}

#[test]
fn adaptive_depth_respects_steep_hardware_cost_slope() {
    let mut ctrl = AdaptiveDepth::new(5, true);
    // Simulate a bandwidth/compute-tight device where each extra draft costs +45%.
    // At alpha ~ 0.65:
    //   k=1: E=1.65 / 1.00 = 1.65
    //   k=2: E=2.07 / 1.45 = 1.43
    //   k=3: E=2.35 / 1.90 = 1.24
    // Controller should settle at k=1 or k=2 rather than wasting time at k=5.
    ctrl.observe(3, 1, 19.0);
    ctrl.observe(1, 1, 10.0);
    for step in 0..10 {
        let k = ctrl.depth();
        let ms = 10.0 * (1.0 + 0.45 * (k - 1) as f64);
        let acc = if step % 3 == 0 { 0 } else { k.min(1) };
        ctrl.observe(k, acc, ms);
    }
    assert!(
        ctrl.depth() <= 2,
        "expected steep cost slope + 65% acceptance to keep depth <= 2, got {}",
        ctrl.depth()
    );
}

#[test]
fn adaptive_depth_disabled_stays_pinned() {
    let mut ctrl = AdaptiveDepth::new(5, false);
    assert_eq!(ctrl.depth(), 5);
    for _ in 0..5 {
        assert_eq!(ctrl.observe(5, 0, 20.0), 5);
    }
}

#[test]
fn batched_dflash2_budget_favors_confident_request_and_stops_when_unprofitable() {
    let sure: &[f32] = &[0.98, 0.96, 0.94, 0.92];
    let unsure: &[f32] = &[0.10, 0.05, 0.05, 0.05];
    let alloc =
        allocate_batched_dflash2_budget(&[sure, unsure], &[4, 4], 4, 1.16, 0.16);
    // At CAL=0.85 with two requests (base exp=2.0), the 4th draft on `sure`
    // adds 0.4247 expected tokens while raising cost from 1.48 to 1.64,
    // lowering E/cost (2.7404 -> 2.7320), so stopping at [3, 0] is optimal.
    assert_eq!(alloc, vec![3, 0], "confident request should get optimal rows only");

    // Empty / zero-budget edge cases.
    assert_eq!(
        allocate_batched_dflash2_budget(&[], &[], 4, 1.16, 0.16),
        Vec::<usize>::new()
    );
    assert_eq!(
        allocate_batched_dflash2_budget(&[sure, unsure], &[4, 4], 0, 1.16, 0.16),
        vec![0, 0]
    );
    // Caps are strictly respected.
    let capped = allocate_batched_dflash2_budget(
        &[sure, &[0.95, 0.90, 0.85, 0.80]],
        &[2, 1],
        6,
        0.0,
        0.0,
    );
    assert_eq!(capped, vec![2, 1]);

    // Non-finite and zero probabilities must never steal budget, even when
    // early stopping is disabled (`first_step_cost <= 0.0` or `marginal_slope < 0.0`).
    let bad: &[f32] = &[f32::NAN, f32::INFINITY, 0.99];
    let zero: &[f32] = &[0.0, 0.95];
    assert_eq!(
        allocate_batched_dflash2_budget(&[bad, zero, &[0.8]], &[3, 2, 1], 6, 0.0, -0.1),
        vec![0, 0, 1]
    );
}

#[test]
fn suffix_only_matches_full_index_through_a_history_rebuild() {
    let mut full = ContextCopy::new(true);
    let mut suffix = ContextCopy::suffix_only();
    assert!(suffix.is_enabled());
    assert_eq!(suffix.table3.capacity() + suffix.table4.capacity(), 0);

    // Fill the window, then force a rebuild with a nonempty retained prefix.
    let prompt: Vec<_> = (0..MAX_HISTORY).map(|i| (i % 32) as u32).collect();
    for chunk in [&prompt[..], &prompt[..], &prompt[..3], &prompt[3..19]] {
        full.ingest(chunk);
        suffix.ingest(chunk);
        assert_eq!(suffix.buckets3, full.buckets3);
        for limit in [1, 2, NARROW_COPY, MAX_COPY] {
            assert_eq!(suffix.propose_suffix(limit), full.propose_suffix(limit));
        }
        assert!(full.propose(2, true).is_some());
        assert_eq!(suffix.propose(2, true), None);
    }
    assert_eq!(suffix.history.len(), MAX_HISTORY + 16);
    assert_eq!(suffix.propose_suffix(2), Some((vec![19, 20], SUFFIX_DEEP_MATCH)));
}

#[test]
fn context_copy_matches_fourgram_and_never_self_matches() {
    let mut cc = ContextCopy::new(true);
    let prompt = [10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40];
    cc.ingest(&prompt);
    let (span, order) = cc.propose(4, true).expect("4-gram should match earlier copy");
    assert_eq!(order, 4);
    assert_eq!(span, vec![50, 60, 70, 80]);

    // Unique suffix with no earlier occurrence must return None (no self-match).
    cc.ingest(&[101, 102, 103, 104]);
    assert!(cc.propose(4, true).is_none());
}

#[test]
fn context_copy_merge_and_cooldown() {
    let mut cc = ContextCopy::new(true);
    cc.ingest(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]);
    // MTP proposes [5, 99] (length 2), while 4-gram copy agrees on 5 and extends to 4 tokens.
    let (merged, used) = cc.merge_greedy(&[5, 99], 4);
    assert!(used);
    assert_eq!(merged, vec![5, 6, 7, 8]);

    // Two consecutive zero-accept copy outcomes trigger cooldown.
    cc.note_outcome(true, 0);
    cc.note_outcome(true, 0);
    let (fallback, used_after) = cc.merge_greedy(&[5, 99], 4);
    assert!(!used_after);
    assert_eq!(fallback, vec![5, 99]);

    // After 4 non-copy steps, cooldown clears.
    for _ in 0..4 {
        cc.note_outcome(false, 1);
    }
    let (_, used_again) = cc.merge_greedy(&[5], 4);
    assert!(used_again);

    // Strong MTP head (alpha = 0.85) is NOT overwritten when copy diverges at slot 1,
    // but IS extended when copy matches the entire MTP prefix.
    let (kept_mtp, used_div) = cc.merge_greedy_with_alpha(&[5, 99], 4, 0.85);
    assert!(!used_div);
    assert_eq!(kept_mtp, vec![5, 99]);

    let (extended, used_ext) = cc.merge_greedy_with_alpha(&[5, 6], 4, 0.85);
    assert!(used_ext);
    assert_eq!(extended, vec![5, 6, 7, 8]);
}

#[test]
fn adaptive_depth_copy_steps_scale_depth_without_polluting_mtp_alpha() {
    let mut ctrl = AdaptiveDepth::new(5, true);
    assert_eq!(ctrl.depth(), 3);
    // Drive MTP acceptance down first.
    for _ in 0..4 {
        ctrl.observe_step(3, 0, 12.0, false);
    }
    let low_mtp = ctrl.mtp_alpha();
    assert!(low_mtp < 0.50, "expected low mtp_alpha, got {low_mtp}");

    // Sustained 100% context-copy hits should climb depth back up to max_drafts
    // while leaving mtp_alpha untouched.
    for _ in 0..8 {
        let k = ctrl.depth();
        let ms = 10.0 * (1.0 + 0.08 * (k - 1) as f64);
        ctrl.observe_step(k, k, ms, true);
    }
    assert_eq!(ctrl.depth(), 5, "expected copy hits to climb to max_drafts");
    assert!(
        (ctrl.mtp_alpha() - low_mtp).abs() < 1e-12,
        "copy steps must not alter mtp_alpha"
    );
}

#[test]
fn context_copy_longest_suffix_and_wide_verbatim_window() {
    let mut cc = ContextCopy::with_wide_window(true, true);
    // Build a 100-token unique block followed by a separator, a short 6-token
    // distractor ending with the same 3-gram, and then a full 64-token match
    // of the beginning of the block.
    let block: Vec<u32> = (1000..1100).collect();
    let mut history = Vec::new();
    history.extend_from_slice(&block);
    history.push(9999);
    // Distractor matching only the last 6 tokens of block[..64], followed by wrong tokens.
    history.extend_from_slice(&block[58..64]);
    history.extend_from_slice(&[8001, 8002, 8003, 8004, 8005, 8006, 8007]);
    history.push(9998);
    // Now repeat the first 64 tokens of `block`.
    history.extend_from_slice(&block[..64]);
    cc.ingest(&history);

    // Must choose the 64-token match (continuing at 1064..) over the more recent 6-token distractor.
    // First hit uses narrow copy (7 tokens) even on a wide window.
    let (narrow, used) = cc.merge_with_alpha(&[777, 778], 5, MAX_COPY, 0.90, false);
    assert!(used, "12+-token suffix match must activate even for sampled mode");
    assert_eq!(narrow, (1064..1071).collect::<Vec<u32>>());
    assert!(!cc.in_verbatim_streak());

    // After accepting all 7 narrow copy tokens, the next 64-token match widens to 15 tokens.
    cc.ingest(&narrow);
    cc.note_outcome_with_mtp(true, narrow.len(), narrow.len(), 0.90);
    assert!(cc.in_verbatim_streak());
    let (wide, used_wide) = cc.merge_with_alpha(&[], 5, MAX_COPY, 0.90, false);
    assert!(used_wide);
    assert_eq!(wide, (1071..1086).collect::<Vec<u32>>());

    // Partial accept drops back out of verbatim streak cleanly.
    cc.note_outcome_with_mtp(true, wide.len(), 3, 0.90);
    assert!(!cc.in_verbatim_streak());
}

#[test]
fn context_copy_sampled_ignores_short_fourgram() {
    let mut cc = ContextCopy::with_wide_window(true, true);
    cc.ingest(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]);
    // Only a 4-token match (< 12): sampled mode (`allow_short_greedy = false`) keeps MTP.
    let (kept, used) = cc.merge_with_alpha(&[5, 99], 4, MAX_COPY, 0.50, false);
    assert!(!used);
    assert_eq!(kept, vec![5, 99]);
}

/// A fixed-seed xorshift draw in `[0, 1)` for the depth simulations.
fn next_unit(x: &mut u64) -> f64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    (*x >> 11) as f64 / (1u64 << 53) as f64
}

/// Seeds for the simulations, spread over the state space (the first draws
/// from a small seed are all near zero).
fn seeds(n: u64) -> impl Iterator<Item = u64> {
    (1..=n).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The depth, tokens and milliseconds of every simulated step.
struct Run {
    depths: Vec<usize>,
    tokens: Vec<f64>,
    ms: Vec<f64>,
}

impl Run {
    /// Tokens per millisecond over `steps`.
    fn rate(&self, steps: std::ops::Range<usize>) -> f64 {
        self.tokens[steps.clone()].iter().sum::<f64>()
            / self.ms[steps].iter().sum::<f64>()
    }

    /// The share of `steps` that were plain.
    fn plain_share(&self, steps: std::ops::Range<usize>) -> f64 {
        let n = steps.len() as f64;
        self.depths[steps].iter().filter(|&&k| k == 0).count() as f64 / n
    }
}

/// Runs `steps` steps of `ctrl`: each draft is accepted with probability
/// `p(step)` until the first miss, and a step at depth `k` takes `ms(k)`.
fn simulate(
    ctrl: &mut AdaptiveDepth,
    steps: usize,
    seed: u64,
    p: impl Fn(usize) -> f64,
    mut ms: impl FnMut(usize) -> f64,
) -> Run {
    let mut x = seed;
    let mut run = Run { depths: vec![], tokens: vec![], ms: vec![] };
    for step in 0..steps {
        let k = ctrl.depth();
        let mut accepted = 0;
        while accepted < k && next_unit(&mut x) < p(step) {
            accepted += 1;
        }
        let t = ms(k);
        run.depths.push(k);
        run.tokens.push((accepted + 1) as f64);
        run.ms.push(t);
        ctrl.observe(k, accepted, t);
    }
    run
}

/// Step times `ms(k)` with uniform noise of up to `spread` (a fraction) either
/// way, from a stream of their own so the acceptance draws stay `seed`'s.
fn noisy(
    ms: impl Fn(usize) -> f64,
    seed: u64,
    spread: f64,
) -> impl FnMut(usize) -> f64 {
    let mut x = seed ^ 0xD1B5_4A32_D192_ED03;
    move |k| ms(k) * (1.0 + spread * (2.0 * next_unit(&mut x) - 1.0))
}

/// For each of `n` seeds, sorted: tokens per millisecond with plain steps
/// allowed over tokens per millisecond without, at ceiling `max`.
fn plain_gains(
    n: u64,
    max: usize,
    steps: usize,
    p: impl Fn(usize) -> f64 + Copy,
    ms: impl Fn(usize) -> f64 + Copy,
    spread: f64,
) -> Vec<f64> {
    let mut gains: Vec<f64> = seeds(n)
        .map(|seed| {
            let mut without = AdaptiveDepth::new(max, true);
            let mut with = AdaptiveDepth::new(max, true).with_plain_steps(true);
            let a = simulate(&mut without, steps, seed, p, noisy(ms, seed, spread));
            let b = simulate(&mut with, steps, seed, p, noisy(ms, seed, spread));
            b.rate(0..steps) / a.rate(0..steps)
        })
        .collect();
    gains.sort_by(f64::total_cmp);
    gains
}

fn median(sorted: &[f64]) -> f64 {
    sorted[sorted.len() / 2]
}

/// Step times on a GPU where an extra verify row costs 5% of a step (plain
/// steps one row cheaper still).
fn cheap_rows_ms(k: usize) -> f64 {
    10.0 * (0.95 + 0.05 * k as f64)
}

/// Step times at depths 0 to 3 on a base M5 (G17G) with Inkling 2 Mini
/// UD-Q2_K_XL and its mainline DSpark drafter: served, with the depth pinned
/// by an experiment-only build and context copies off, decode time over steps,
/// the median over seven requests (2026-12-14).
fn base_m5_ms(k: usize) -> f64 {
    [32.4, 47.5, 57.7, 72.8][k.min(3)]
}

#[test]
fn plain_steps_change_nothing_where_extra_rows_are_cheap() {
    // Stretches of 200 steps alternate between predictable text and text the
    // drafts almost never match, so the acceptance estimate reaches its floor.
    let p = |step: usize| if (step / 200).is_multiple_of(2) { 0.8 } else { 0.01 };
    for max in [2, 3, 7] {
        for seed in seeds(20) {
            let mut without = AdaptiveDepth::new(max, true);
            let mut with = AdaptiveDepth::new(max, true).with_plain_steps(true);
            let a = simulate(&mut without, 2000, seed, p, cheap_rows_ms);
            let b = simulate(&mut with, 2000, seed, p, cheap_rows_ms);
            assert_eq!(
                a.depths, b.depths,
                "max {max}: allowing plain steps changed the depths"
            );
        }
    }
    // With noisy step times a plain step can win a near-tie, at no real cost.
    let gains = plain_gains(20, 3, 2000, p, cheap_rows_ms, 0.03);
    eprintln!(
        "cheap rows, 3% noise: gain min {:.4} median {:.4}",
        gains[0],
        median(&gains)
    );
    assert!(median(&gains) > 0.995 && gains[0] > 0.97, "{gains:?}");
}

#[test]
fn plain_steps_win_low_acceptance_where_verify_rows_are_expensive() {
    // Acceptance 0.19, as on low-acceptance prose with DSpark.
    for (max, spread) in [(2, 0.0), (3, 0.0), (2, 0.04)] {
        let gains = plain_gains(20, max, 3000, |_| 0.19, base_m5_ms, spread);
        eprintln!(
            "max {max}, noise {spread}: gain min {:.3} median {:.3}",
            gains[0],
            median(&gains)
        );
        assert!(gains[0] > 1.15, "max {max}, noise {spread}: {gains:?}");
    }
    // Probes are bounded: 4 drafting steps per 16 to 64 plain ones.
    for seed in seeds(20) {
        let mut ctrl = AdaptiveDepth::new(2, true).with_plain_steps(true);
        let run = simulate(&mut ctrl, 3000, seed, |_| 0.19, base_m5_ms);
        assert!(run.plain_share(0..3000) > 0.85, "{}", run.plain_share(0..3000));
    }
}

#[test]
fn plain_steps_cost_nothing_at_middle_acceptance() {
    // Where drafting wins, chance dips of the acceptance estimate must not
    // start plain stretches (the slow estimate has to agree).
    for p in [0.4, 0.6, 0.85] {
        let gains = plain_gains(20, 2, 2000, move |_| p, base_m5_ms, 0.04);
        eprintln!(
            "acceptance {p}: gain min {:.4} median {:.4}",
            gains[0],
            median(&gains)
        );
        assert!(gains[0] > 0.98, "acceptance {p}: {gains:?}");
    }
}

#[test]
fn plain_steps_return_to_drafting_when_the_text_turns_predictable() {
    // 600 steps at acceptance 0.15, then predictable text at 0.85.
    let p = |step: usize| if step < 600 { 0.15 } else { 0.85 };
    let mut tail_ratios = vec![];
    for seed in seeds(50) {
        let mut with = AdaptiveDepth::new(3, true).with_plain_steps(true);
        let mut without = AdaptiveDepth::new(3, true);
        let b = simulate(&mut with, 900, seed, p, base_m5_ms);
        let a = simulate(&mut without, 900, seed, p, base_m5_ms);
        assert!(b.plain_share(0..600) > 0.5, "too few plain steps at 0.15");
        // The next probe comes within the longest interval.
        let back =
            b.depths[600..].iter().position(|&k| k >= 1).expect("drafting resumed");
        assert!(
            back <= PLAIN_INTERVAL_MAX,
            "drafting resumed {back} steps into predictable text"
        );
        tail_ratios.push(b.rate(600..900) / a.rate(600..900));
    }
    // Plain steps there cost only the wait for the probe and the probes that
    // fail by chance.
    tail_ratios.sort_by(f64::total_cmp);
    eprintln!(
        "after the turn: tokens/ms ratio min {:.3} median {:.3}",
        tail_ratios[0],
        median(&tail_ratios)
    );
    assert!(median(&tail_ratios) > 0.97 && tail_ratios[0] > 0.8, "{tail_ratios:?}");
}

#[test]
fn a_slow_first_plain_step_does_not_end_plain_steps() {
    for seed in seeds(20) {
        let mut first = true;
        let ms = |k: usize| {
            if k == 0 && first {
                first = false;
                2.0 * base_m5_ms(0)
            } else {
                base_m5_ms(k)
            }
        };
        let mut ctrl = AdaptiveDepth::new(2, true).with_plain_steps(true);
        let run = simulate(&mut ctrl, 2000, seed, |_| 0.19, ms);
        assert!(run.plain_share(0..2000) > 0.8, "{}", run.plain_share(0..2000));
    }
}

#[test]
fn plain_steps_need_an_enabled_controller_and_survive_a_drafter_switch() {
    let p = |_: usize| 0.05;
    let mut disabled = AdaptiveDepth::new(3, false).with_plain_steps(true);
    let run = simulate(&mut disabled, 300, 5, p, base_m5_ms);
    assert!(run.depths.iter().all(|&k| k == 3));

    let mut ctrl = AdaptiveDepth::new(3, true).with_plain_steps(true);
    ctrl.reset_for_drafter_switch();
    let run = simulate(&mut ctrl, 300, 5, p, base_m5_ms);
    assert!(run.depths.contains(&0), "the reset dropped plain steps");
}

#[test]
fn a_probe_lets_its_own_steps_decide() {
    // Plain steps at a low acceptance, until the controller probes.
    let mut ctrl = AdaptiveDepth::new(2, true).with_plain_steps(true);
    let mut x = seeds(1).next().expect("a seed");
    let mut steps = 0;
    while ctrl.depth() != 0 || steps < 40 {
        let k = ctrl.depth();
        let mut accepted = 0;
        while accepted < k && next_unit(&mut x) < 0.15 {
            accepted += 1;
        }
        ctrl.observe(k, accepted, base_m5_ms(k));
        steps += 1;
        assert!(steps < 1000, "never took a plain step");
    }
    let frozen = ctrl.alpha();
    while ctrl.depth() == 0 {
        ctrl.observe(0, 0, base_m5_ms(0));
    }
    // Four drafting steps that keep every draft: at the frozen estimate's full
    // weight (about six trials) the estimate would end near 0.6.
    for _ in 0..4 {
        let k = ctrl.depth();
        ctrl.observe(k, k, base_m5_ms(k));
    }
    assert!(ctrl.alpha() > 0.7, "estimate {:.3} from {frozen:.3}", ctrl.alpha());
}

#[test]
fn the_plain_estimate_extends_the_two_lowest_depths_above_a_floor() {
    let mut ctrl = AdaptiveDepth::new(3, true).with_plain_steps(true);
    assert!(ctrl.estimated_ms(0).is_infinite(), "an estimate from nothing");
    ctrl.observe(1, 0, 47.5);
    ctrl.observe(2, 0, 57.7);
    assert!((ctrl.estimated_ms(0) - 37.3).abs() < 1e-9, "{}", ctrl.estimated_ms(0));
    // A slow first step at depth 3 tilts the line below zero; the estimate
    // keeps the cost of one of depth 1's two rows.
    let mut ctrl = AdaptiveDepth::new(3, true).with_plain_steps(true);
    ctrl.observe(1, 0, 47.5);
    ctrl.observe(3, 0, 200.0);
    assert!(
        (ctrl.estimated_ms(0) - 47.5 / 2.0).abs() < 1e-9,
        "{}",
        ctrl.estimated_ms(0)
    );
}

#[test]
fn serial_ramp_requires_full_acceptance_beyond_two() {
    let mut ctrl = AdaptiveDepth::new(7, true).with_serial_ramp(true);
    assert_eq!(ctrl.depth(), 2);
    for _ in 0..8 {
        ctrl.observe(2, 1, 10.0);
        assert!(ctrl.depth() <= 2);
    }
    for _ in 0..24 {
        let k = ctrl.depth();
        ctrl.observe(k, k, 10.0 + k as f64 * 0.25);
    }
    assert_eq!(ctrl.depth(), 7);
    // An in-flight two-draft chain was launched before the increase.
    assert!(ctrl.observe(2, 2, 10.5) > 2);
    assert_eq!(ctrl.observe(3, 1, 12.0), 2);
    ctrl.reset_for_drafter_switch();
    assert_eq!(ctrl.depth(), 2);
    let fixed = AdaptiveDepth::new(7, false).with_serial_ramp(true);
    assert_eq!(fixed.depth(), 7);
}

#[test]
fn context_copy_cursor_locks_and_deep_tie_breaks() {
    let mut copy = ContextCopy::with_wide_window(true, true);
    // Two blocks share an identical 80-token boilerplate prefix (> SUFFIX_MAX_MATCH),
    // followed by distinct continuations (5000.. vs 9000..).
    let mut prompt = Vec::new();
    let prefix: Vec<u32> = (100..180).collect();
    prompt.push(11);
    prompt.extend_from_slice(&prefix);
    prompt.extend(5000..5030);
    prompt.push(22);
    prompt.extend_from_slice(&prefix);
    prompt.extend(9000..9030);
    // Now the output repeats the FIRST block (unique marker 11 + prefix).
    prompt.push(11);
    prompt.extend_from_slice(&prefix);
    copy.ingest(&prompt);

    let (draft, matched) = copy.propose_suffix(63).expect("suffix match");
    assert!(matched > SUFFIX_MAX_MATCH, "expected deep match, got {matched}");
    assert_eq!(
        draft,
        (5000..5007).collect::<Vec<u32>>(),
        "deep tie-break must pick the unique earlier block"
    );

    // Full accept advances the continuation cursor and escalates the wide ladder.
    let mut committed = draft.clone();
    committed.push(5007);
    copy.ingest(&committed);
    copy.note_outcome_clamped(true, draft.len(), draft.len(), 0.7, false);
    assert!(copy.cursor_end.is_some());
    assert!(copy.whole_copies >= 1);

    let (draft2, _) = copy.propose_suffix(63).expect("cursor continuation");
    assert_eq!(draft2[0], 5008);
    assert_eq!(draft2.len(), 15);
    assert!(copy.in_verbatim_streak());
}

#[test]
fn context_copy_ladder_escalates_and_respects_cap() {
    let mut copy = ContextCopy::with_wide_window(true, true);
    copy.max_copy_cap = 128;
    let src: Vec<u32> = (1..=1200).collect();
    let mut hist = src.clone();
    hist.extend_from_slice(&src[..80]);
    copy.ingest(&hist);

    // Step 0: conservative NARROW_COPY (7).
    let (d0, _) = copy.propose_suffix(511).expect("d0");
    assert_eq!(d0.len(), NARROW_COPY);
    let mut c0 = d0.clone();
    c0.push(src[80 + d0.len()]);
    copy.ingest(&c0);
    copy.note_outcome_clamped(true, d0.len(), d0.len(), 0.8, false);

    // Step 1: 15.
    let (d1, _) = copy.propose_suffix(511).expect("d1");
    assert_eq!(d1.len(), MAX_COPY);
    let mut c1 = d1.clone();
    let next1 = d1.last().unwrap() + 1;
    c1.push(next1);
    copy.ingest(&c1);
    copy.note_outcome_clamped(true, d1.len(), d1.len(), 0.8, false);

    // Step 2: 63.
    let (d2, _) = copy.propose_suffix(511).expect("d2");
    assert_eq!(d2.len(), 63);
    let mut c2 = d2.clone();
    c2.push(d2.last().unwrap() + 1);
    copy.ingest(&c2);
    copy.note_outcome_clamped(true, d2.len(), d2.len(), 0.8, false);

    // Step 3: ladder asks for 255, capped by max_copy_cap = 128.
    let (d3, _) = copy.propose_suffix(511).expect("d3");
    assert_eq!(d3.len(), 128);
}

#[test]
fn context_copy_clamped_preserves_streak_and_mismatch_clears_cursor() {
    let mut copy = ContextCopy::with_wide_window(true, true);
    let src: Vec<u32> = (1..=300).collect();
    let mut hist = src.clone();
    hist.extend_from_slice(&src[..40]);
    copy.ingest(&hist);

    // Enter verbatim wide streak.
    let (d0, _) = copy.propose_suffix(63).expect("d0");
    let mut c0 = d0.clone();
    c0.push(src[40 + d0.len()]);
    copy.ingest(&c0);
    copy.note_outcome_clamped(true, d0.len(), d0.len(), 0.8, false);
    assert!(copy.in_verbatim_streak());
    let prev_whole = copy.whole_copies;

    // Clamped short full-accept preserves streak and cursor.
    let (d1, _) = copy.propose_suffix(4).expect("clamped");
    let mut c1 = d1.clone();
    c1.push(d1.last().unwrap() + 1);
    copy.ingest(&c1);
    copy.note_outcome_clamped(true, d1.len(), d1.len(), 0.8, true);
    assert!(copy.in_verbatim_streak());
    assert_eq!(copy.whole_copies, prev_whole);
    assert!(copy.cursor_end.is_some());

    // Mismatch clears cursor and active streak, but proven_wide lets a new match re-enter.
    let (d2, _) = copy.propose_suffix(63).expect("d2");
    copy.ingest(&[99999]);
    copy.note_outcome_clamped(true, d2.len(), 0, 0.8, false);
    assert!(!copy.in_verbatim_streak());
    assert!(copy.cursor_end.is_none());
    assert!(copy.proven_wide);

    // Matching a fresh 20-token verbatim span re-enters wide mode immediately.
    copy.ingest(&src[..20]);
    let (d3, _) = copy.propose_suffix(63).expect("re-entry");
    assert_eq!(d3.len(), MAX_COPY);
}

#[test]
fn context_copy_poor_copy_backoff_escalates_cooldown() {
    let mut copy = ContextCopy::with_wide_window(true, true);
    for _ in 0..3 {
        copy.note_outcome_clamped(true, 7, 1, 0.9, false);
    }
    assert_eq!(copy.cooldown, 8);
    assert!(!copy.proven_wide);
    for _ in 0..8 {
        copy.note_outcome_clamped(false, 0, 0, 0.9, false);
    }
    assert_eq!(copy.cooldown, 0);
    for _ in 0..3 {
        copy.note_outcome_clamped(true, 7, 1, 0.9, false);
    }
    assert_eq!(copy.cooldown, 16);
}

#[test]
fn context_copy_reaches_255_and_reenters_after_mid_block_edit() {
    let mut copy = ContextCopy::with_wide_window(true, true);
    let src: Vec<u32> = (1000..1700).collect();
    let mut hist = src.clone();
    hist.extend_from_slice(&src[..80]);
    copy.ingest(&hist);

    // Escalate 7 -> 15 -> 63 -> 255 under Qwen4's wide copy limit (255).
    let expected = [NARROW_COPY, MAX_COPY, 63, 255];
    let mut pos = 80usize;
    for &want in &expected {
        let (draft, _) = copy.propose_suffix(255).expect("burst proposal");
        assert_eq!(draft.len(), want, "expected burst width {want}");
        assert_eq!(draft, src[pos..pos + want]);
        let mut committed = draft;
        committed.push(src[pos + want]);
        copy.ingest(&committed);
        copy.note_outcome_clamped(true, want, want, 0.75, false);
        assert!(copy.in_verbatim_streak());
        pos += want + 1;
    }

    // Mid-block edit triggers a partial acceptance at token 10 of a 255 burst.
    let (draft, _) = copy.propose_suffix(255).expect("pre-edit burst");
    assert_eq!(draft.len(), 255);
    let mut partial = draft[..10].to_vec();
    partial.push(99_001); // edit token
    copy.ingest(&partial);
    copy.note_outcome_clamped(true, draft.len(), 10, 0.75, false);
    assert!(!copy.in_verbatim_streak());
    assert!(copy.proven_wide);

    // After a 2-token edit, matching 15 tokens resumes straight at 15 -> 63.
    let resume = pos + 13;
    copy.ingest(&src[resume..resume + 20]);
    let (reenter, _) = copy.propose_suffix(255).expect("post-edit re-entry");
    assert_eq!(reenter.len(), MAX_COPY);
}

#[test]
fn spec_controller_seamless_context_copy_to_dflash2_handoff_without_wasted_verify() {
    // Test across BOTH pure DFlash2 (e.g. Glimmer / Gemma4 / wired GraphModel)
    // and Hybrid DFlash2+MTP (e.g. Qwen4 / GLM-5.3 / Inkling 2): model-agnostic!
    for policy in [
        DraftPolicy::DFlash2 { max_drafts: 7, gated: true, tree_enabled: false },
        DraftPolicy::Hybrid {
            max_drafts: 7,
            mtp_max_drafts: 3,
            gated: true,
            narrow_head: true,
            window: 2048,
        },
    ] {
        let mut ctrl = SpecController::new(policy, true, true, true, false);
        assert_eq!(ctrl.active_neural_drafter(), Some(DrafterKind::DFlash2));

        // Build prompt containing a 60-token verbatim block PLUS an incidental
        // 4-gram [9001, 9002, 9003, 9004] -> [9005, 9006] so we prove exit does
        // NOT get hijacked by a spurious 4-gram fallback!
        let block: Vec<u32> = (1000..1060).collect();
        let mut hist = vec![9001, 9002, 9003, 9004, 9005, 9006, 9999];
        hist.extend_from_slice(&block);
        hist.push(8888);
        hist.extend_from_slice(&block[..20]); // triggers ContextCopy entry
        ctrl.ingest(&hist);

        // 1. Copy-entry: overrides neural DFlash2 proposals with 7-token suffix copy.
        let entry = ctrl.plan_next_proposals(&[55, 56, 57], false, 128, 63, true);
        let HandoffAction::UseProposals { proposals: p1, source: s1 } = entry else {
            panic!("expected ContextCopy entry, got {entry:?}");
        };
        assert_eq!(s1, ProposalSource::ContextCopy);
        assert_eq!(p1, (1020..1027).collect::<Vec<u32>>());

        // Full accept enters wide verbatim streak -> next_verify_draft_budget drops to 0!
        let mut commit1 = p1.clone();
        commit1.push(1027);
        ctrl.ingest(&commit1);
        let tr1 = ctrl.observe_verify(120, s1, p1.len(), p1.len(), 10.0, false);
        assert_eq!(tr1, HandoffTransition::EnteredCopy);
        assert!(ctrl.copy().in_verbatim_streak());
        assert_eq!(ctrl.next_verify_draft_budget(128, true), 0);

        // 2. Wide copy step runs while DFlash2 drafting was skipped (next_k = 0).
        let wide = ctrl.plan_next_proposals(&[], true, 128, 63, true);
        let HandoffAction::UseProposals { proposals: p2, source: s2 } = wide else {
            panic!("expected wide ContextCopy continuation, got {wide:?}");
        };
        assert_eq!(s2, ProposalSource::ContextCopy);
        assert_eq!(p2.len(), MAX_COPY);

        // 3. Copy-exit onto an incidental 4-gram [9001, 9002, 9003, 9004]:
        //    only 2 tokens matched, then model diverged into that 4-gram.
        ctrl.ingest(&[p2[0], p2[1], 9001, 9002, 9003, 9004]);
        let tr2 = ctrl.observe_verify(140, s2, p2.len(), 2, 12.0, false);
        assert_eq!(tr2, HandoffTransition::ExitedCopyToNeural(DrafterKind::DFlash2));
        assert!(!ctrl.copy().in_verbatim_streak());
        assert!(ctrl.copy().exited_verbatim_streak());

        // Crucial check (oMLX #6876): with neural_was_skipped = true and empty
        // neural_proposals, plan_next_proposals MUST NOT hijack with the
        // incidental 4-gram [9005, 9006]; it MUST immediately request a fresh
        // DFlash2 draft so zero verify steps are wasted!
        let exit_action = ctrl.plan_next_proposals(&[], true, 128, 63, true);
        assert_eq!(
            exit_action,
            HandoffAction::DraftFresh { drafter: DrafterKind::DFlash2, budget: 7 }
        );

        // 4. Fresh DFlash2 proposals are accepted immediately for the very next verify step.
        let after = ctrl.plan_next_proposals(&[401, 402, 403], false, 128, 63, true);
        assert_eq!(
            after,
            HandoffAction::UseProposals {
                proposals: vec![401, 402, 403],
                source: ProposalSource::Neural(DrafterKind::DFlash2),
            }
        );
        // Verify next_verify_draft_budget is restored immediately for DFlash2.
        assert_eq!(ctrl.next_verify_draft_budget(128, false), 7);
    }
}

#[test]
fn spec_controller_context_copy_does_not_corrupt_hybrid_drafter_or_mtp_alpha() {
    let policy = DraftPolicy::Hybrid {
        max_drafts: 7,
        mtp_max_drafts: 3,
        gated: true,
        narrow_head: true,
        window: 64,
    };
    let mut ctrl = SpecController::new(policy, true, true, true, false);
    let initial_mtp_alpha = ctrl.adaptive().mtp_alpha();

    // Even past DFlash2's sliding window (pos = 500 > 64), failed ContextCopy
    // steps must NEVER pollute mtp_alpha or trigger a spurious DFlash2 -> MTP switch.
    for step in 0..20 {
        let _ = ctrl.observe_verify(
            500 + step,
            ProposalSource::ContextCopy,
            7,
            0,
            15.0,
            false,
        );
    }
    assert_eq!(ctrl.active_neural_drafter(), Some(DrafterKind::DFlash2));
    assert!((ctrl.adaptive().mtp_alpha() - initial_mtp_alpha).abs() < 1e-12);
}

#[test]
fn spec_controller_plain_policy_reports_plain_step_without_fabricating_drafter() {
    let mut ctrl = SpecController::new(DraftPolicy::None, false, false, false, false);
    assert_eq!(ctrl.active_neural_drafter(), None);
    assert_eq!(
        ctrl.plan_next_proposals(&[], false, 64, 0, true),
        HandoffAction::PlainStep
    );
    assert_eq!(
        ctrl.observe_verify(10, ProposalSource::None, 0, 0, 8.0, false),
        HandoffTransition::PlainStep
    );
    assert_eq!(ctrl.active_source(), ProposalSource::None);
}

#[test]
fn spec_controller_plan_into_reuses_buffer_and_handles_plain_step_and_gating_sync() {
    let policy =
        DraftPolicy::DFlash2 { max_drafts: 7, gated: true, tree_enabled: false };
    let mut ctrl = SpecController::new(policy, true, true, true, false);
    let block: Vec<u32> = (2000..2064).collect();
    let mut hist = block.clone();
    hist.push(7777);
    hist.extend_from_slice(&block[..20]);
    ctrl.ingest(&hist);

    // Pre-size proposal buffer; every step must reuse the same allocation.
    let mut buf = Vec::with_capacity(64);
    let ptr_before = buf.as_ptr();
    let cap_before = buf.capacity();

    let p1 =
        ctrl.plan_next_proposals_into(&[1, 2, 3], false, 128, 63, true, true, &mut buf);
    assert_eq!(p1, PlannedProposals::UseProposals(ProposalSource::ContextCopy));
    assert_eq!(buf.as_ptr(), ptr_before);
    assert_eq!(buf.capacity(), cap_before);

    // Sync self_gating -> adaptive (simulating DFlash2 -> MTP hybrid switch).
    ctrl.sync_self_gating(true, false, 7, false);
    assert_eq!(ctrl.active_neural_drafter(), Some(DrafterKind::Mtp));
    assert!(!ctrl.is_self_gating());
    assert_eq!(ctrl.adaptive().depth(), 3);

    // Hybrid DFlash2 -> MTP switch with `serial_ramp = true` must preserve
    // the initial depth-2 serial ramp and roll back to 2 on partial acceptance.
    let mut ramp_ctrl = SpecController::new(policy, true, true, true, false);
    ramp_ctrl.sync_self_gating(true, false, 7, true);
    assert_eq!(ramp_ctrl.active_neural_drafter(), Some(DrafterKind::Mtp));
    assert!(!ramp_ctrl.is_self_gating());
    assert_eq!(
        ramp_ctrl.adaptive().depth(),
        2,
        "sync_self_gating(..., serial_ramp=true) must start MTP at depth 2"
    );
    // Partial accept at depth 2 must not ramp beyond 2.
    for s in 0..6 {
        let _ = ramp_ctrl.observe_verify(
            50 + s,
            ProposalSource::Neural(DrafterKind::Mtp),
            2,
            1,
            10.0,
            false,
        );
        assert!(ramp_ctrl.adaptive().depth() <= 2);
    }
    // Sustained full accepts ramp past 2, and a partial accept rolls back to 2.
    for s in 0..24 {
        let k = ramp_ctrl.adaptive().depth();
        let _ = ramp_ctrl.observe_verify(
            100 + s,
            ProposalSource::Neural(DrafterKind::Mtp),
            k,
            k,
            10.0 + k as f64 * 0.25,
            false,
        );
    }
    assert!(ramp_ctrl.adaptive().depth() > 2);
    let _ = ramp_ctrl.observe_verify(
        200,
        ProposalSource::Neural(DrafterKind::Mtp),
        3,
        1,
        12.0,
        false,
    );
    assert_eq!(
        ramp_ctrl.adaptive().depth(),
        2,
        "serial-ramp partial acceptance above depth 2 must roll back to 2"
    );

    let p2 = ctrl.plan_next_proposals_into(
        &[10, 20, 30],
        false,
        128,
        0,
        true,
        false,
        &mut buf,
    );
    assert_eq!(
        p2,
        PlannedProposals::UseProposals(ProposalSource::Neural(DrafterKind::Mtp))
    );
    assert_eq!(buf, [10, 20, 30]);
    assert_eq!(buf.as_ptr(), ptr_before);
    assert_eq!(buf.capacity(), cap_before);

    // Plain-step probing (proposed == 0) must advance observe_plain cleanly.
    let plain_policy = DraftPolicy::Mtp {
        max_drafts: 2,
        gated: false,
        narrow_head: false,
        serial_ramp: false,
    };
    let mut plain_ctrl = SpecController::new(plain_policy, false, false, true, true);
    // Drive adaptive depth down to 0 via slow, zero-acceptance drafting steps.
    for s in 0..40 {
        let k = plain_ctrl.next_verify_draft_budget(128, false);
        let ms = match k {
            0 => 10.0,
            1 => 25.0,
            _ => 40.0,
        };
        let src = if k == 0 {
            ProposalSource::None
        } else {
            ProposalSource::Neural(DrafterKind::Mtp)
        };
        let _ = plain_ctrl.observe_verify(100 + s, src, k, 0, ms, false);
    }
    // Verify we reached depth 0 and that observing plain steps eventually triggers a probe.
    let mut saw_zero = plain_ctrl.adaptive().depth() == 0;
    let mut probed_back = false;
    for s in 0..80 {
        let k = plain_ctrl.next_verify_draft_budget(128, false);
        if k == 0 {
            saw_zero = true;
            let _ = plain_ctrl.observe_verify(
                200 + s,
                ProposalSource::None,
                0,
                0,
                10.0,
                false,
            );
        } else if saw_zero {
            probed_back = true;
            break;
        }
    }
    assert!(saw_zero, "expected adaptive controller to enter plain-step mode");
    assert!(
        probed_back,
        "expected observe_verify(proposed=0) to drive plain-step probe"
    );
}
