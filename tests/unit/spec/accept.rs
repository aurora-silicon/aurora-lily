use super::*;
use crate::spec::control::{AcceptanceTracker, DraftPolicy, DrafterKind};

#[test]
fn rollback_state_computes_positions_replay_and_bonus() {
    let draws = [10, 20, 30, 40];
    let rb = RollbackState::from_step(100, 4, 5, &draws, 2).unwrap();
    assert_eq!(rb.kept, 3);
    assert_eq!(rb.new_pos, 103);
    assert!(rb.rollback);
    assert!(rb.need_replay);
    assert_eq!(rb.bonus_token, 30);
    assert_eq!(rb.next_step, 8);

    // Zero accepted drafts still keeps row 0, no replay needed.
    let rb0 = RollbackState::from_step(100, 4, 5, &draws, 0).unwrap();
    assert_eq!(rb0.kept, 1);
    assert!(rb0.rollback);
    assert!(!rb0.need_replay);
    assert_eq!(rb0.bonus_token, 10);

    // Full accept needs neither rollback nor replay.
    let rbf = RollbackState::from_step(100, 4, 5, &draws, 3).unwrap();
    assert_eq!(rbf.kept, 4);
    assert!(!rbf.rollback);
    assert!(!rbf.need_replay);
    assert_eq!(rbf.bonus_token, 40);

    assert!(RollbackState::from_step(100, 4, 5, &draws, 4).is_err());
}

#[test]
fn truncate_prefix_at_stop_respects_stop_and_length() {
    let draws = [1, 2, 99, 4];
    assert_eq!(truncate_prefix_at_stop(&draws, 3, None, |t| t == 99), (2, true));
    assert_eq!(truncate_prefix_at_stop(&draws, 3, Some(2), |t| t == 99), (1, false));
    assert_eq!(truncate_prefix_at_stop(&draws, 3, None, |_| false), (3, false));
}

#[test]
fn use_spec_sampling_matches_prefix_of_model_or_copy_drafts() {
    assert!(!use_spec_sampling(false, &[1, 2], &[1, 2], &[]));
    assert!(!use_spec_sampling(true, &[], &[1, 2], &[]));
    assert!(use_spec_sampling(true, &[1, 2], &[1, 2, 3], &[]));
    assert!(use_spec_sampling(true, &[5, 6], &[1, 2], &[5, 6, 7]));
    assert!(!use_spec_sampling(true, &[1, 9], &[1, 2], &[5, 6]));
}

#[test]
fn validate_copy_drafts_checks_limit_and_vocab() {
    assert!(validate_copy_drafts(&[0, 1, 2], 3, 10).is_ok());
    assert!(validate_copy_drafts(&[0, 1, 2, 3], 3, 10).is_err());
    assert!(validate_copy_drafts(&[0, 10], 3, 10).is_err());
}

#[test]
fn draft_policy_and_acceptance_tracker_behave_consistently() {
    let hybrid = DraftPolicy::Hybrid {
        max_drafts: 7,
        mtp_max_drafts: 3,
        gated: true,
        narrow_head: true,
        window: 2048,
    };
    assert!(hybrid.uses_dflash2());
    assert!(hybrid.uses_mtp());
    assert!(hybrid.is_gated());
    assert_eq!(hybrid.effective_draft_cap(DrafterKind::DFlash2), 7);
    assert_eq!(hybrid.effective_draft_cap(DrafterKind::Mtp), 3);

    let mut tracker = AcceptanceTracker::default();
    let initial_mtp = tracker.mtp_alpha();
    tracker.update(4, 4, 7, true);
    assert!((tracker.mtp_alpha() - initial_mtp).abs() < 1e-12);
    assert!(tracker.alpha() > initial_mtp);
    tracker.update(4, 0, 7, false);
    assert!(tracker.mtp_alpha() < initial_mtp);
}
