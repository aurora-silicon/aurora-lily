use super::*;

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
