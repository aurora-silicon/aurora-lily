//! Unit tests for Qwen4 wide prefill-path `ContextCopy` burst verification
//! policy (`copy_verify_max` decoupling, clamping, and sampled/budget guards).

use super::load::resolve_copy_verify_max_with;
use super::{COPY_VERIFY_MAX, MAX_DRAFTS};
use crate::generate::copy_limit_for_budget;
use crate::spec::control::MAX_COPY;

#[test]
fn copy_verify_max_defaults_to_255_when_wide_and_gdn_deferred() {
    let cap = resolve_copy_verify_max_with(
        None,
        true,
        true,
        true,
        MAX_DRAFTS,
        4096,
        256,
        Some(256),
    );
    assert_eq!(cap, COPY_VERIFY_MAX);
    assert_eq!(cap, 255);
}

#[test]
fn copy_verify_max_respects_env_override_and_hard_clamps() {
    // Explicit override below ceiling is honored (supports A/B sweeps).
    assert_eq!(
        resolve_copy_verify_max_with(
            Some("63"),
            true,
            true,
            true,
            MAX_DRAFTS,
            4096,
            256,
            Some(256),
        ),
        63
    );
    assert_eq!(
        resolve_copy_verify_max_with(
            Some("15"),
            true,
            true,
            true,
            MAX_DRAFTS,
            4096,
            256,
            Some(256),
        ),
        15
    );
    assert_eq!(
        resolve_copy_verify_max_with(
            Some("0"),
            true,
            true,
            true,
            MAX_DRAFTS,
            4096,
            256,
            Some(256),
        ),
        0
    );
    // Values above the hardware/kernel ceiling clamp cleanly to 255.
    assert_eq!(
        resolve_copy_verify_max_with(
            Some("511"),
            true,
            true,
            true,
            MAX_DRAFTS,
            4096,
            256,
            Some(256),
        ),
        255
    );
    // Invalid env falls back to default ceiling.
    assert_eq!(
        resolve_copy_verify_max_with(
            Some("not-a-number"),
            true,
            true,
            true,
            MAX_DRAFTS,
            4096,
            256,
            Some(256),
        ),
        255
    );
}

#[test]
fn copy_verify_max_clamps_to_prefill_chunk_dflash2_and_fallbacks() {
    // Without a drafter, copy verify is disabled.
    assert_eq!(
        resolve_copy_verify_max_with(None, false, true, true, 0, 4096, 256, None),
        0
    );
    // Without wide_verify_ok or deferred GDN, falls back to neural verify_max_drafts.
    assert_eq!(
        resolve_copy_verify_max_with(None, true, false, true, 7, 4096, 256, None),
        7
    );
    assert_eq!(
        resolve_copy_verify_max_with(
            None, true, true, false, MAX_DRAFTS, 4096, 256, None
        ),
        MAX_DRAFTS
    );
    // Clamped to prefill_chunk - 1 when chunk is smaller than 256.
    assert_eq!(
        resolve_copy_verify_max_with(
            None, true, true, true, MAX_DRAFTS, 128, 256, None
        ),
        127
    );
    // Clamped to DFlash2 mat_cap - 1 when smaller than 256.
    assert_eq!(
        resolve_copy_verify_max_with(
            None,
            true,
            true,
            true,
            MAX_DRAFTS,
            4096,
            256,
            Some(64),
        ),
        63
    );
}

#[test]
fn copy_limit_for_budget_protects_sampled_mode_and_trims_tail() {
    // Sampled mode never exceeds MAX_COPY (15), protecting neural-sized DraftDists.
    assert_eq!(copy_limit_for_budget(255, 3, false, true, 1000), MAX_COPY);
    assert_eq!(copy_limit_for_budget(255, 7, false, false, 10), MAX_COPY);
    assert_eq!(copy_limit_for_budget(7, 3, false, true, 1000), 7);

    // Greedy mode with can_trim trims right down to remaining tokens.
    assert_eq!(copy_limit_for_budget(255, 3, true, true, 500), 255);
    assert_eq!(copy_limit_for_budget(255, 3, true, true, 40), 40);
    assert_eq!(copy_limit_for_budget(255, 3, true, true, 0), 0);

    // Greedy mode without can_trim trims wide bursts above MAX_COPY without
    // changing narrow neural widths <= MAX_COPY.
    assert_eq!(copy_limit_for_budget(255, 3, true, false, 500), 255);
    assert_eq!(copy_limit_for_budget(255, 3, true, false, 40), 40);
    assert_eq!(copy_limit_for_budget(255, 3, true, false, 5), MAX_COPY);
}
