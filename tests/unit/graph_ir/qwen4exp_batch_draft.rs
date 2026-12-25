//! Host unit tests for Qwen4 wide batched DFlash2 verify budget selection.

use super::*;

#[test]
fn wide_verify_two_regime_budget_guards_cliff_and_allows_high_confidence() {
    let caps = [7usize; 4];
    let gate = Some(VerifyCost::M5_ULTRA);

    // Medium/low-confidence tail (open-ended B=4): crossing n=16->17 cannot
    // repay the measured step cliff, so allocation stays at n <= 16.
    let low_props: Vec<DFlash2BatchProposal> = (0..4)
        .map(|i| DFlash2BatchProposal {
            tokens: (0..7).map(|j| (i * 10 + j) as u32).collect(),
            probs: vec![0.92, 0.84, 0.72, 0.56, 0.48, 0.42, 0.35],
        })
        .collect();
    let (_, low_alloc) = select_wide_verify_budget(
        &low_props,
        &caps,
        28,
        4,
        gate,
        DEFAULT_WIDE_VERIFY_CLIFF,
    );
    let low_total: usize = low_alloc.iter().sum();
    assert!(
        low_total <= 12,
        "low-confidence tail should stay within narrow n<=16 (got total={low_total}, alloc={low_alloc:?})"
    );

    // High-confidence chains (structured code / repetitive B=4): wide
    // sublinear regime strictly beats n<=16 and unlocks total_rows > 16.
    let high_props: Vec<DFlash2BatchProposal> = (0..4)
        .map(|i| DFlash2BatchProposal {
            tokens: (0..7).map(|j| (i * 10 + j) as u32).collect(),
            probs: vec![0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93],
        })
        .collect();
    let (high_toks, high_alloc) = select_wide_verify_budget(
        &high_props,
        &caps,
        28,
        4,
        gate,
        DEFAULT_WIDE_VERIFY_CLIFF,
    );
    let high_total: usize = high_alloc.iter().sum();
    assert!(
        high_total > 12 && high_total <= 28,
        "high-confidence batch should enter wide n>16 (got total={high_total}, alloc={high_alloc:?})"
    );
    for (toks, &k) in high_toks.iter().zip(&high_alloc) {
        assert_eq!(toks.len(), k);
    }

    // Ungated (`gate = None`) allocates up to caps/total_spare without cliff pruning.
    let (_, ungated_alloc) = select_wide_verify_budget(
        &low_props,
        &caps,
        28,
        4,
        None,
        DEFAULT_WIDE_VERIFY_CLIFF,
    );
    assert_eq!(ungated_alloc.iter().sum::<usize>(), 28);
}
