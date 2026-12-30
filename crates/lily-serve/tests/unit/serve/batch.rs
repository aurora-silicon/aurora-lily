use super::{
    BatchMode, BatchSpecScheduler, BatchStats, Next, RowAhead, Schedule, ScheduleExt,
    Slots, SoloStop, admits, park_next,
};

#[test]
fn slots_hand_out_the_lowest_free_one_and_take_them_back() {
    let mut slots = Slots::new(3);
    assert_eq!((slots.take(), slots.take()), (Some(0), Some(1)));
    slots.give(0);
    assert_eq!(slots.in_use(), 1);
    // The freed slot comes back first, then the untouched one.
    assert_eq!((slots.take(), slots.take()), (Some(0), Some(2)));
    assert_eq!(slots.take(), None, "three slots, three rows");
    assert_eq!(slots.in_use(), 3);
    // Out of range is ignored rather than growing the table.
    slots.give(7);
    assert_eq!(slots.in_use(), 3);
}

#[test]
fn a_request_starts_alone_whatever_its_size() {
    // Nothing running: admitted even when it alone exceeds the budget, as
    // without batching (the store then evicts everything else).
    assert!(admits(0, 2, 0, 50, 10));
}

#[test]
fn a_second_request_needs_a_free_row_and_room_beside_the_one_in_flight() {
    assert!(admits(1, 2, 4, 6, 10), "4 + 6 fits a budget of 10");
    assert!(!admits(1, 2, 4, 7, 10), "4 + 7 does not");
    assert!(!admits(2, 2, 0, 0, 10), "both rows taken");
    assert!(admits(2, 3, 3, 3, 10));
    // No overflow on absurd estimates.
    assert!(!admits(1, 2, usize::MAX, 1, usize::MAX - 1));
}

#[test]
fn one_row_decodes_alone_and_is_preempted_only_for_a_job_that_could_start() {
    let schedule = Schedule::new(4, 4, None, 100);
    let next_action = |rows, held| schedule.next(rows, held, false);
    assert_eq!(next_action(0, false), Next::Done);
    assert_eq!(next_action(1, false), Next::Solo { preempt: true });
    // A job held back for the budget cannot start until this row is done:
    // stopping the row for it would only spin.
    assert_eq!(next_action(1, true), Next::Solo { preempt: false });
    assert_eq!(next_action(2, false), Next::Step);
    assert_eq!(next_action(4, true), Next::Step);
}

#[test]
fn session_turns_require_exact_opt_in_and_an_unfitted_load() {
    for opt in [None, Some("0"), Some("true"), Some("")] {
        assert_eq!(Schedule::rr_slots(4, 0, opt, false), None);
    }
    assert_eq!(Schedule::rr_slots(4, 0, Some("1"), true), None);
    assert_eq!(Schedule::rr_slots(4, 4, Some("1"), false), None);
    assert_eq!(Schedule::rr_slots(1, 0, Some("1"), false), None);
    assert_eq!(Schedule::rr_slots(2, 0, Some("1"), false), Some(2));
    assert_eq!(Schedule::rr_slots(8, 0, Some("1"), false), Some(4));
}

#[test]
fn session_turns_need_a_known_reserve_and_two_full_sessions() {
    let solo = Schedule { max_active: 1, rr_reserve: None };
    assert_eq!(Schedule::new(4, 0, None, 100), solo);
    assert_eq!(Schedule::new(4, 0, Some(0), 100), solo);
    assert_eq!(Schedule::new(4, 0, Some(10), 19), solo);
    assert_eq!(Schedule::new(1, 0, Some(10), 100), solo);
    assert_eq!(Schedule::new(4, 0, Some(usize::MAX), usize::MAX), solo);
    let two = Schedule { max_active: 2, rr_reserve: Some(10) };
    assert_eq!(Schedule::new(4, 0, Some(10), 20), two);
    assert_eq!(Schedule::new(2, 0, Some(10), 100), two);
    assert_eq!(Schedule::new(100, 0, Some(10), 100).max_active, 4);
}

#[test]
fn session_turns_never_probe_gpu_rows_even_between_prefill_chunks() {
    let rr = Schedule::new(4, 0, Some(10), 40);
    assert_eq!(rr.next(0, false, true), Next::Done);
    assert_eq!(rr.next(1, false, true), Next::Turn);
    assert_eq!(rr.next(1, false, false), Next::Solo { preempt: true });
    assert_eq!(rr.next(1, true, false), Next::Solo { preempt: false });
    for rows in 2..=rr.max_active {
        for held in [false, true] {
            assert_eq!(rr.next(rows, held, false), Next::Turn);
            assert_eq!(rr.next(rows, held, true), Next::Turn);
        }
    }
    // Models with shared passes keep their existing adaptive scheduler.
    let gpu = Schedule::new(4, 3, Some(10), 20);
    assert_eq!(gpu, Schedule { max_active: 3, rr_reserve: None });
    assert_eq!(gpu.next(2, false, false), Next::Step);
    assert_eq!(gpu.next(1, false, true), Next::Step);
}

#[test]
fn qwen36_sampler_turns_isolate_counts_across_resets_and_slot_reuse() {
    use lily::engine::CountsSlot::{Batch, Engine};
    use lily::engine::scheduling::swap_session_sampler;

    let mut engine = [2, 0];
    let mut slots = [[0, 0]; 2];
    swap_session_sampler(&mut engine, &mut slots, Engine, Batch(0)).unwrap();
    engine = [0, 3];
    swap_session_sampler(&mut engine, &mut slots, Engine, Batch(1)).unwrap();
    swap_session_sampler(&mut engine, &mut slots, Batch(0), Engine).unwrap();
    assert_eq!(engine, [2, 0]);
    engine[1] += 1;
    swap_session_sampler(&mut engine, &mut slots, Engine, Batch(0)).unwrap();
    swap_session_sampler(&mut engine, &mut slots, Batch(1), Engine).unwrap();
    assert_eq!(engine, [0, 3]);
    // The second session ends. The next request resets its sampler.
    engine.fill(0);
    engine[0] += 1;
    swap_session_sampler(&mut engine, &mut slots, Engine, Batch(1)).unwrap();
    swap_session_sampler(&mut engine, &mut slots, Batch(0), Engine).unwrap();
    assert_eq!(engine, [2, 1]);
    assert_eq!(slots[1], [1, 0]);
    swap_session_sampler(&mut engine, &mut slots, Batch(1), Batch(0)).unwrap();
    assert_eq!(slots[0], [1, 0]);
    assert!(swap_session_sampler(&mut engine, &mut slots, Batch(0), Batch(2)).is_err());
    assert_eq!(slots[0], [1, 0]);
    assert!(swap_session_sampler(&mut engine, &mut slots, Engine, Batch(2)).is_err());
    assert_eq!(engine, [2, 1]);
}

#[test]
fn sharing_statistics_count_steps_rows_and_distinct_peers() {
    let mut stats = BatchStats::default();
    assert_eq!(stats.mean_rows(), None, "no batched step yet");
    stats.record_step(1, &[1, 2]);
    stats.record_step(1, &[1, 2, 3]);
    stats.record_step(1, &[2, 1]);
    assert_eq!(stats.batched_tokens, 3);
    assert_eq!(stats.rows_sum, 7);
    assert_eq!(stats.max_rows, 3);
    assert_eq!(stats.peers, vec![2, 3], "each peer once, never itself");
    assert_eq!(stats.mean_rows(), Some(7.0 / 3.0));
}

#[test]
fn the_log_group_says_what_was_shared_and_nothing_for_a_lone_request() {
    assert_eq!(BatchStats::default().describe(40), "");
    let mut stats =
        BatchStats { solo_tokens: 10, preemptions: 1, ..Default::default() };
    stats.record_step(1, &[1, 2]);
    stats.record_step(1, &[1, 2]);
    stats.interleaved_steps = 8;
    stats.interleaved_secs = 0.5;
    assert_eq!(
        stats.describe(12),
        ", batched: 2/12 tokens in steps of up to 2 rows (mean 2.00) shared with 1 other request, \
         lone decode stopped 1 time for a new request, prefill shared with 8 decode steps (0.50s)"
    );
}

/// A row well inside its caches, nothing due, not ending: the next step
/// may park behind the current one as far as this row is concerned.
fn going_on(pos: usize) -> RowAhead {
    RowAhead {
        pos,
        capacity: 8192,
        checkpoint_due: false,
        ending: false,
        may_insert: false,
        constrained: false,
    }
}

#[test]
fn the_next_step_parks_between_two_steps_of_rows_that_go_on() {
    let rows = [going_on(100), going_on(4000)];
    assert!(park_next(&rows, true, false, false));
    // One row is as good as several (an admission's interleaved steps).
    assert!(park_next(&rows[..1], true, false, false));
}

#[test]
fn the_next_step_does_not_park_past_the_stretch() {
    let rows = [going_on(100), going_on(200)];
    // The step budget is spent (the steps between two prefill chunks).
    assert!(!park_next(&rows, false, false, false), "no step after this one");
    // A job waiting for a free row gets the GPU after this step.
    assert!(!park_next(&rows, true, true, false), "admission next");
    // The shutdown grace is over: every row ends on this step's draw.
    assert!(!park_next(&rows, true, false, true), "cancelled");
}

#[test]
fn any_row_that_needs_the_rest_position_keeps_the_next_step_unparked() {
    let due = RowAhead { checkpoint_due: true, ..going_on(512) };
    assert!(!park_next(&[going_on(100), due], true, false, false), "checkpoint due");
    let ending = RowAhead { ending: true, ..going_on(100) };
    assert!(!park_next(&[ending, going_on(200)], true, false, false), "row ends");
    let inserting = RowAhead { may_insert: true, ..going_on(300) };
    let constrained = RowAhead { constrained: true, ..going_on(300) };
    assert!(
        !park_next(&[going_on(100), inserting], true, false, false),
        "a thinking control may insert after or before this draw"
    );
    assert!(
        !park_next(&[going_on(100), constrained], true, false, false),
        "the next token mask waits for this draw"
    );
}

#[test]
fn the_next_step_parks_only_with_room_for_it_and_the_step_after_it() {
    // The committed step leaves the row at `pos`; the parked one writes
    // there, and the one after it must not need the caches grown while a
    // pass is in flight: `pos + 1 < capacity`, as the decode loop checks.
    let at = |pos: usize| RowAhead { capacity: 1024, ..going_on(pos) };
    assert!(park_next(&[at(1022)], true, false, false));
    assert!(!park_next(&[at(1023)], true, false, false), "the step after needs room");
    assert!(!park_next(&[at(1024)], true, false, false), "no room for the parked step");
    assert!(!park_next(&[going_on(10), at(1023)], true, false, false), "any row");
}

/// A preemption seen on the first token of an inserted group, then a stop
/// string on a later one: the row ends; it is not left runnable as if it
/// had only yielded.
#[test]
fn a_terminal_stop_later_in_an_inserted_group_wins_over_a_yield() {
    use lily::generate::{FinishReason, push_group};
    let mut stop = SoloStop::default();
    // Token 7: a job waits. Token 8: the parser matched a stop string.
    let mut on_token = |t: u32| Ok(stop.observe(t == 8, true));
    let mut tokens = Vec::new();
    let end = push_group(&mut tokens, &[7, 8, 9], 100, &mut on_token).unwrap();
    assert_eq!(end, Some(FinishReason::Callback));
    assert!(!stop.yielded_only(), "the stop string ends the row");

    // Only a yield: the row goes on later.
    let mut stop = SoloStop::default();
    let mut on_token = |_| Ok(stop.observe(false, true));
    push_group(&mut Vec::new(), &[7, 8], 100, &mut on_token).unwrap();
    assert!(stop.yielded_only());

    // Nothing stopped it.
    let mut stop = SoloStop::default();
    assert!(stop.observe(false, false));
    assert!(!stop.yielded_only());
}

#[test]
fn batch_spec_scheduler_picks_faster_mode_and_reprobes_on_batch_change() {
    let mut s = BatchSpecScheduler::new(true);
    // Concurrency 2: plain measures 128 tok/s, spec measures 185 tok/s -> Spec wins.
    assert_eq!(s.next_mode(2, 2), BatchMode::ProbePlain);
    s.observe_plain(16, 16.0 / 128.0);
    assert_eq!(s.next_mode(2, 2), BatchMode::ProbeSpec);
    s.observe_spec(24, 24.0 / 185.0);
    assert_eq!(s.next_mode(2, 2), BatchMode::Spec);

    // Concurrency grows to 4: resets to probe. Plain 160 vs Spec 115 -> Plain wins.
    assert_eq!(s.next_mode(4, 4), BatchMode::ProbePlain);
    s.observe_plain(32, 32.0 / 160.0);
    assert_eq!(s.next_mode(4, 4), BatchMode::ProbeSpec);
    s.observe_spec(48, 48.0 / 115.0);
    assert_eq!(s.next_mode(4, 4), BatchMode::Plain);
    // A departure changes the group even without a new admission.
    assert_eq!(s.next_mode(3, 4), BatchMode::ProbePlain);

    // Disabled scheduler always returns Plain.
    let mut off = BatchSpecScheduler::new(false);
    assert_eq!(off.next_mode(2, 2), BatchMode::Plain);
    assert_eq!(off.plain_steps(), usize::MAX);
}

#[test]
fn replacing_a_row_resets_both_throughput_estimates_at_the_same_width() {
    let mut s = BatchSpecScheduler::new(true);
    assert_eq!(s.next_mode(2, 2), BatchMode::ProbePlain);
    s.observe_plain(16, 0.32);
    s.observe_spec(24, 0.12);
    assert_eq!(s.next_mode(2, 2), BatchMode::Spec);

    // One row finished and another was admitted before the next decision.
    assert_eq!(s.next_mode(2, 3), BatchMode::ProbePlain);
    s.observe_plain(16, 0.16);
    // Speculation needs more than a 3% advantage over shared steps.
    s.observe_spec(103, 1.0);
    assert_eq!(s.next_mode(2, 3), BatchMode::Plain);
}

#[test]
fn three_rows_reprobe_after_the_remaining_tokens_and_can_switch_both_ways() {
    let mut s = BatchSpecScheduler::new(true);
    assert_eq!(s.next_mode(3, 3), BatchMode::ProbePlain);
    assert_eq!(s.plain_steps(), 8);
    s.observe_plain(24, 0.24);
    s.observe_spec(36, 0.36);
    assert_eq!(s.next_mode(3, 3), BatchMode::Plain);
    assert_eq!(s.plain_steps(), 86);
    // The first stretch ended early. One more step crosses 256 tokens.
    s.observe_plain(255, 2.55);
    assert_eq!(s.plain_steps(), 1);
    s.observe_plain(3, 0.03);
    assert_eq!(s.next_mode(3, 3), BatchMode::ProbeSpec);
    s.observe_spec(36, 0.18);
    assert_eq!(s.next_mode(3, 3), BatchMode::Spec);
    s.observe_spec(260, 1.30);
    assert_eq!(s.next_mode(3, 3), BatchMode::ProbePlain);
    s.observe_plain(24, 0.06);
    assert_eq!(s.next_mode(3, 3), BatchMode::ProbeSpec);
    s.observe_spec(36, 0.36);
    assert_eq!(s.next_mode(3, 3), BatchMode::Plain);
}

#[test]
fn packed_verification_leaves_room_for_every_pending_input() {
    use super::verify::allowance;
    for width in 2..=4 {
        for total in width..=16 {
            let mut spare = total - width;
            let drafts: Vec<_> = (0..width)
                .map(|i| {
                    let n = allowance(spare, width - i, usize::MAX);
                    spare -= n;
                    n
                })
                .collect();
            assert_eq!(spare, 0);
            assert!(drafts[0] <= drafts[width - 1] + 1);
        }
    }
    assert_eq!(allowance(14, 2, 1), 0);
    assert_eq!(allowance(14, 2, 3), 2);
    assert_eq!(allowance(14, 2, 0), 0);
    // The first request could not use the spare row. A peer can.
    assert_eq!(allowance(1, 3, 1), 0);
    assert_eq!(allowance(1, 2, 3), 1);
}

#[test]
fn packed_copy_follows_one_history_across_ordinary_and_speculative_steps() {
    use super::verify::History;
    let ids: Vec<u32> = (0..64).collect();
    let mut h = History::new(&ids);
    assert!(h.predict(&ids[..11], 3).is_empty());
    assert_eq!(h.predict(&ids[..12], 1), [12]);
    assert_eq!(h.predict(&ids[..12], 3), [12, 13, 14]);
    h.plain_step();
    assert_eq!(h.predict(&ids[..23], 2), [23, 24]);
    let mut other = History::new(&[9, 8, 7]);
    assert!(other.predict(&ids[..23], 2).is_empty());
}

#[test]
fn explicit_base_load_requires_copy_opt_in() {
    use super::verify::Policy;
    assert!(!Policy::select(Some(0), "", true, true).enabled);
    assert!(!Policy::select(Some(0), "neural", true, true).enabled);
    let policy = Policy::select(Some(0), "copy", true, true);
    assert!(policy.enabled && !policy.neural);
    assert!(!Policy::select(Some(0), "copy", true, false).enabled);
    assert!(!Policy::select(None, "copy", false, true).enabled);
    assert!(Policy::select(None, "", true, true).enabled);
    assert!(!Policy::select(Some(2), "0", true, true).enabled);
}

#[test]
fn short_groups_do_not_pay_for_a_round_of_solo_probes() {
    let mut s = BatchSpecScheduler::new(true);
    assert_eq!(s.mode_for_budget(4, 4, 49), BatchMode::Plain);
    assert_eq!(s.mode_for_budget(4, 5, 64), BatchMode::ProbePlain);
    s.observe_plain(32, 0.25);
    assert_eq!(s.mode_for_budget(4, 5, 56), BatchMode::Plain);
    assert_eq!(s.mode_for_budget(4, 6, 256), BatchMode::ProbePlain);
    s.observe_plain(32, 0.25);
    assert_eq!(s.mode_for_budget(4, 6, 248), BatchMode::ProbeSpec);
    s.observe_spec(48, 0.25);
    assert_eq!(s.mode_for_budget(4, 6, 236), BatchMode::Spec);
    s.observe_spec(768, 4.0);
    assert_eq!(s.mode_for_budget(4, 6, 44), BatchMode::Spec);
    assert_eq!(s.mode_for_budget(2, 6, 44), BatchMode::Plain);
}

#[test]
fn saved_proposals_and_intermittent_matches_still_allow_backoff() {
    let mut pace = super::verify::Pace::default();
    pace.packed(5, false, 0.1);
    assert!(pace.needs_reference());
    pace.plain(2, 4, 0.08);
    assert!(pace.needs_reference());
    pace.plain(2, 4, 0.08);
    assert!(!pace.needs_reference());
    for _ in 0..3 {
        pace.packed(5, false, 0.07);
        pace.plain(4, 4, 0.16);
    }
    pace.packed(5, false, 0.07);
    assert_eq!(pace.cooldown, 16);
}

#[test]
fn packed_windows_compare_delivered_tokens_and_retry_after_a_loss() {
    let mut pace = super::verify::Pace::default();
    // Four clients deliver 16 tokens in 160 ms. Deep verification
    // delivers 32 in 400 ms, so first limit the depth of each run.
    pace.plain(4, 4, 0.16);
    for _ in 0..4 {
        pace.packed(8, true, 0.10);
    }
    assert_eq!(pace.depth(3), 1);
    assert_eq!(pace.cooldown, 0);
    for _ in 0..4 {
        pace.packed(4, false, 0.06);
    }
    assert_eq!(pace.cooldown, 16);
    pace.plain(16, 4, 0.64);
    assert_eq!(pace.cooldown, 0);
    assert_eq!(pace.depth(3), 3);
    for _ in 0..4 {
        pace.packed(4, false, 0.06);
    }
    assert_eq!(pace.cooldown, 32);
    pace.plain(32, 4, 1.28);
    // The same pass cost now buys twice as much useful work.
    for _ in 0..4 {
        pace.packed(8, false, 0.06);
    }
    assert_eq!(pace.cooldown, 0);
    for _ in 0..4 {
        pace.packed(4, false, 0.06);
    }
    assert_eq!(pace.cooldown, 16);
}

#[test]
fn a_join_can_split_a_draft_across_turns_but_a_rejection_ends_it() {
    use super::verify::{PendingDraft, allowance};

    for from_copy in [false, true] {
        let mut pending =
            PendingDraft::new(100, 9, vec![10, 11, 12, 13, 14, 15], from_copy);
        // A peer joins. Each row gets two drafts and one input.
        let cap = allowance(6 - 2, 2, 20);
        let (first, full, source) =
            PendingDraft::take_matching(&mut pending, 100, 9, cap).unwrap();
        assert_eq!(first, [10, 11]);
        assert_eq!(source, from_copy);
        pending = PendingDraft::remainder_after_accept(
            &full,
            first.len(),
            3,
            103,
            12,
            source,
        );
        // More peers consume all the spare rows, then one leaves.
        assert!(
            PendingDraft::take_matching(&mut pending, 103, 12, allowance(0, 4, 17))
                .is_none()
        );
        let (second, full, source) =
            PendingDraft::take_matching(&mut pending, 103, 12, allowance(3, 3, 17))
                .unwrap();
        assert_eq!(second, [13]);
        assert_eq!(full, [13, 14, 15]);
        assert_eq!(source, from_copy);
        // The correction happens to equal the proposed bonus. The rejected
        // prefix still invalidates the rest of this request's proposals.
        assert!(
            PendingDraft::remainder_after_accept(
                &full,
                second.len(),
                1,
                104,
                14,
                source
            )
            .is_none()
        );
        assert!(pending.is_none());
    }
}

#[test]
fn join_preserves_drafts_validates_anchor_and_preserves_on_cap_zero() {
    use super::verify::PendingDraft;

    assert!(PendingDraft::new(10, 42, Vec::new(), false).is_none());
    let mut slot = PendingDraft::new(10, 42, vec![100, 101, 102, 103], false);
    assert!(slot.as_ref().is_some_and(|d| d.matches(10, 42)));
    assert!(slot.as_ref().is_some_and(|d| !d.matches(11, 42)));
    assert!(slot.as_ref().is_some_and(|d| !d.matches(10, 43)));

    // Receiving 0 spare rows for this turn preserves a valid draft intact.
    assert!(PendingDraft::take_matching(&mut slot, 10, 42, 0).is_none());
    assert!(slot.is_some(), "valid draft must survive cap == 0");

    // Stale draft at cap == 0 is cleared automatically.
    let mut stale = PendingDraft::new(10, 42, vec![100], true);
    assert!(PendingDraft::take_matching(&mut stale, 11, 42, 0).is_none());
    assert!(stale.is_none());

    // Matching anchor returns trimmed + full proposals and consumes the slot.
    let (trimmed, full, from_copy) =
        PendingDraft::take_matching(&mut slot, 10, 42, 2).expect("matching draft");
    assert_eq!(trimmed, vec![100, 101]);
    assert_eq!(full, vec![100, 101, 102, 103]);
    assert!(!from_copy);
    assert!(slot.is_none());

    // Wrong anchor token discards the stale draft instead of leaking it.
    let mut wrong_tok = PendingDraft::new(20, 7, vec![8, 9], true);
    assert!(PendingDraft::take_matching(&mut wrong_tok, 20, 99, 4).is_none());
    assert!(wrong_tok.is_none());
}

#[test]
fn join_preserves_drafts_keeps_unverified_suffix_after_full_greedy_accept() {
    use super::verify::PendingDraft;

    let full = vec![10, 20, 30, 40, 50, 60];
    // Verified first 3 drafts ([10, 20, 30]); target accepted all 3 and drew
    // bonus token 40 (matching full[3]), so [50, 60] stay valid at (pos+4, 40).
    let rem = PendingDraft::remainder_after_accept(&full, 3, 4, 104, 40, false)
        .expect("unverified suffix preserved");
    assert!(rem.matches(104, 40));
    let mut slot = Some(rem);
    let (trimmed, kept_full, from_copy) =
        PendingDraft::take_matching(&mut slot, 104, 40, 8).expect("consume remainder");
    assert_eq!(trimmed, vec![50, 60]);
    assert_eq!(kept_full, vec![50, 60]);
    assert!(!from_copy);

    // Partial accept (kept < verified_len + 1) invalidates the suffix.
    assert!(
        PendingDraft::remainder_after_accept(&full, 3, 3, 103, 99, false).is_none()
    );
    // Bonus draw mismatch invalidates the suffix.
    assert!(
        PendingDraft::remainder_after_accept(&full, 3, 4, 104, 41, false).is_none()
    );
    // No unverified suffix left past the bonus draw -> None.
    assert!(
        PendingDraft::remainder_after_accept(&full, 5, 6, 106, 60, false).is_none()
    );
    // Zero verified drafts -> None.
    assert!(
        PendingDraft::remainder_after_accept(&full, 0, 1, 101, 10, false).is_none()
    );
}

#[test]
fn join_preserves_drafts_isolates_per_request_state_with_zero_cross_leakage() {
    use super::verify::{PendingDraft, trim_batch_proposals_to_spare};

    // Simulate Request A decoding at (pos=50, tok=500) with 6 in-flight drafts
    // when Request B joins at (pos=12, tok=900) and Request C joins at (pos=8, tok=700).
    let mut draft_a =
        PendingDraft::new(50, 500, vec![501, 502, 503, 504, 505, 506], false);
    let mut draft_b: Option<PendingDraft> = None;
    let draft_c: Option<PendingDraft> = None;

    // A keeps its preserved draft while B and C have none (zero leakage).
    assert!(draft_b.is_none() && draft_c.is_none());
    let (a_trimmed, a_full, _) =
        PendingDraft::take_matching(&mut draft_a, 50, 500, 3).expect("A draft intact");
    assert_eq!(a_trimmed, vec![501, 502, 503]);

    // B and C receive fresh batched neural drafts; trimming to spare never
    // mixes tokens between B and C.
    let mut new_batch = vec![vec![901, 902, 903, 904], vec![701, 702, 703, 704]];
    trim_batch_proposals_to_spare(&mut new_batch, &[4, 4], 5);
    assert_eq!(new_batch[0].len() + new_batch[1].len(), 5);
    assert!(new_batch[0].iter().all(|&t| (901..=904).contains(&t)));
    assert!(new_batch[1].iter().all(|&t| (701..=704).contains(&t)));

    // A accepts all 3 verified drafts + bonus 504 -> preserves [505, 506] for
    // the next step; B rejects at step 1 -> keeps nothing.
    draft_a = PendingDraft::remainder_after_accept(&a_full, 3, 4, 54, 504, false);
    draft_b = PendingDraft::remainder_after_accept(
        &[901, 902, 903, 904],
        3,
        2,
        14,
        999,
        false,
    );
    assert!(draft_a.as_ref().is_some_and(|d| d.matches(54, 504)));
    assert!(draft_b.is_none());
    assert!(draft_c.is_none());
}
