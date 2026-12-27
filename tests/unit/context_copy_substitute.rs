//! A verified copy can resume after a short edit without waiting for another
//! twelve-token match. The bridge must never depend on a pending neural draw.

use super::*;

fn edited(
    source: &[u32],
    accepted: usize,
    correction: u32,
    enabled: bool,
) -> ContextCopy {
    let mut copy = ContextCopy::with_wide_window(true, true);
    copy.substitute = enabled;
    copy.max_copy_cap = MAX_COPY;
    // The first edit precedes the copy streak. All intervening tokens match.
    let mut original = source.to_vec();
    original[2] = source[32 + accepted];
    copy.ingest(&original);
    copy.ingest(&source[..2]);
    copy.ingest(&[correction]);
    copy.ingest(&source[3..24]);
    let (first, _) = copy.propose_suffix(MAX_COPY).unwrap();
    assert_eq!(first, source[24..31]);
    copy.ingest(&source[24..32]);
    copy.note_outcome_clamped(true, 7, 7, 0.8, false);
    let (second, _) = copy.propose_suffix(MAX_COPY).unwrap();
    assert_eq!(second, source[32..47]);
    copy.ingest(&second[..accepted]);
    copy.ingest(&[correction]);
    copy.note_outcome_clamped(true, MAX_COPY, accepted, 0.8, false);
    copy
}

#[test]
fn substitution_respects_limits_and_waits_for_committed_text() {
    let source: Vec<u32> = (1000..1200).collect();
    let mut copy = edited(&source, MAX_COPY, 55_000, true);
    copy.ingest(&source[48..51]);
    assert!(!copy.merge_with_alpha(&[1], 7, MAX_COPY, 0.8, false).1);
    copy.ingest(&source[51..52]);
    copy.max_copy_cap = 5;
    assert_eq!(
        copy.merge_with_alpha(&[1], 7, MAX_COPY, 0.8, false),
        (source[52..57].to_vec(), true)
    );
    assert_eq!(
        copy.merge_with_alpha(&[1], 7, 3, 0.8, false),
        (source[52..55].to_vec(), true)
    );
    assert!(!copy.merge_with_alpha(&[1], 7, 1, 0.8, false).1);

    let mut disabled = edited(&source, 3, 55_000, false);
    disabled.ingest(&source[36..40]);
    assert!(!disabled.merge_with_alpha(&[1], 7, MAX_COPY, 0.8, false).1);
}

#[test]
fn substitution_repeats_across_bursts_until_the_target_disagrees() {
    let mut source: Vec<u32> = (1000..1200).collect();
    for i in [43, 58, 73] {
        source[i] = source[35];
    }
    let mut copy = edited(&source, 3, 55_000, true);
    copy.ingest(&source[36..40]);
    copy.note_outcome(false, 0);
    let mut expected = source[40..55].to_vec();
    expected[3] = 55_000;
    for greedy in [false, true] {
        assert_eq!(
            copy.merge_with_alpha(&[1], 7, MAX_COPY, 0.8, greedy),
            (expected.clone(), true)
        );
    }
    copy.ingest(&expected);
    copy.ingest(&[source[55]]);
    copy.note_outcome_clamped(true, MAX_COPY, MAX_COPY, 0.8, false);
    let (next, used) = copy.merge_with_alpha(&[], 7, MAX_COPY, 0.8, false);
    assert!(used);
    assert_eq!(&next[..3], &[source[56], source[57], 55_000]);
    // A one-off correction should not teach the opposite mapping.
    copy.ingest(&source[56..=58]);
    copy.note_outcome_clamped(true, MAX_COPY, 2, 0.8, false);
    assert!(copy.edit.is_none());
    // Advance the existing poor-copy cooldown on ordinary decode steps.
    for token in &source[59..73] {
        copy.ingest(std::slice::from_ref(token));
        copy.note_outcome(false, 0);
    }
    assert_eq!(copy.merge_with_alpha(&[1], 7, MAX_COPY, 0.8, false).0[0], source[73]);
}

#[test]
fn substitution_requires_unique_alignment_and_live_history() {
    let mut source: Vec<u32> = (1000..1200).collect();
    source[36..41].fill(7);
    let mut copy = edited(&source, 3, 55_000, true);
    copy.ingest(&[7; REJOIN_MATCH]);
    assert!(!copy.merge_with_alpha(&[1], 7, MAX_COPY, 0.8, false).1);
    copy.ingest(&vec![1; MAX_HISTORY]);
    copy.ingest(&vec![2; MAX_HISTORY]);
    assert!(copy.edit.is_none());
}

#[test]
fn clamped_bonus_mismatch_clears_the_mapping() {
    let source: Vec<u32> = (1000..1200).collect();
    let mut copy = edited(&source, 3, 55_000, true);
    copy.ingest(&source[36..40]);
    copy.note_outcome(false, 0);
    let (next, used) = copy.merge_with_alpha(&[1], 7, 3, 0.8, false);
    assert!(used);
    copy.ingest(&next);
    copy.ingest(&[55_001]);
    copy.note_outcome_clamped(true, 3, 3, 0.8, true);
    assert!(copy.edit.is_none());
}

#[test]
fn isolated_and_unrelated_corrections_do_not_repeat() {
    let mut copy = ContextCopy::with_wide_window(true, true);
    copy.ingest(&[9, 1, 2, 9, 9, 1, 2, 8]);
    assert!(!copy.repeated_edit(3, 7));
    copy.ingest(&[7, 1, 2, 8]);
    assert!(!copy.repeated_edit(3, 11));
    copy.ingest(&[8, 1, 2, 8]);
    assert!(copy.repeated_edit(3, 15));
}
