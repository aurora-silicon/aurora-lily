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

#[test]
fn configure_draft_depth_handles_resident_gguf_dflash2_and_preserves_guards() {
    use super::super::load::{DraftDepthConfig, resolve_default_draft_depth};

    let base_gguf_df2 = DraftDepthConfig {
        has_loop_sidecar: false,
        matrix_units: true,
        has_mtp: true,
        dflash2_max_drafts: Some(7),
        expert_cache: false,
        has_memory_limit: false,
        kv_format: KvFormat::Q8,
        verify_max_drafts: MAX_DRAFTS,
        spec_max_drafts: 2,
        current_default_drafts: 2,
        affine: false,
        resident_q8: false,
        wide_row_invariant: true,
        draft_gate: true,
        adaptive_depth: true,
    };

    // Resident UD-Q4_K_M / Q4_K / Q5_K / Q6_K / IQ4_XS GGUF with DFlash2
    // selects 7 default drafts and lifts spec_max_drafts.
    let out = resolve_default_draft_depth(base_gguf_df2);
    assert_eq!(out.default_drafts, 7);
    assert_eq!(out.spec_max_drafts, 7);
    assert!(out.set_mtp_wide_row_invariant);

    // DFlash2-only checkpoint (no MTP head loaded) still selects 7 drafts.
    let df2_only = resolve_default_draft_depth(DraftDepthConfig {
        has_mtp: false,
        ..base_gguf_df2
    });
    assert_eq!(df2_only.default_drafts, 7);
    assert_eq!(df2_only.spec_max_drafts, 7);
    assert!(df2_only.set_mtp_wide_row_invariant);

    // DFlash2 block smaller than 7 clamps cleanly to dflash2_max_drafts.
    let small_df2 = resolve_default_draft_depth(DraftDepthConfig {
        dflash2_max_drafts: Some(5),
        ..base_gguf_df2
    });
    assert_eq!(small_df2.default_drafts, 5);
    assert_eq!(small_df2.spec_max_drafts, 5);

    // Explicit `--mtp-drafts 0` (`spec_max_drafts == 0`) must not be resurrected.
    let disabled = resolve_default_draft_depth(DraftDepthConfig {
        spec_max_drafts: 0,
        current_default_drafts: 0,
        ..base_gguf_df2
    });
    assert_eq!(disabled.default_drafts, 0);
    assert_eq!(disabled.spec_max_drafts, 0);

    // MTP-only non-Q8 GGUF stays at default 2 (do not change non-DFlash2 GGUF).
    let mtp_only_q4 = resolve_default_draft_depth(DraftDepthConfig {
        dflash2_max_drafts: None,
        ..base_gguf_df2
    });
    assert_eq!(mtp_only_q4.default_drafts, 2);
    assert_eq!(mtp_only_q4.spec_max_drafts, 2);

    // Resident Q8_0 GGUF without DFlash2 preserves 3 (without wide) / 7 (with wide).
    let q8_no_wide = resolve_default_draft_depth(DraftDepthConfig {
        dflash2_max_drafts: None,
        resident_q8: true,
        wide_row_invariant: false,
        ..base_gguf_df2
    });
    assert_eq!(q8_no_wide.default_drafts, 3);
    assert!(!q8_no_wide.set_mtp_wide_row_invariant);

    let q8_wide = resolve_default_draft_depth(DraftDepthConfig {
        dflash2_max_drafts: None,
        resident_q8: true,
        wide_row_invariant: true,
        ..base_gguf_df2
    });
    assert_eq!(q8_wide.default_drafts, 7);
    assert!(q8_wide.set_mtp_wide_row_invariant);

    // Loop sidecar, expert cache, memory limit, non-NAX, and draft_gate=false
    // guards remain intact.
    assert_eq!(
        resolve_default_draft_depth(DraftDepthConfig {
            has_loop_sidecar: true,
            ..base_gguf_df2
        })
        .default_drafts,
        0
    );
    assert_eq!(
        resolve_default_draft_depth(DraftDepthConfig {
            expert_cache: true,
            ..base_gguf_df2
        })
        .default_drafts,
        2
    );
    assert_eq!(
        resolve_default_draft_depth(DraftDepthConfig {
            has_memory_limit: true,
            ..base_gguf_df2
        })
        .default_drafts,
        2
    );
    assert_eq!(
        resolve_default_draft_depth(DraftDepthConfig {
            matrix_units: false,
            ..base_gguf_df2
        })
        .default_drafts,
        2
    );
    assert_eq!(
        resolve_default_draft_depth(DraftDepthConfig {
            draft_gate: false,
            ..base_gguf_df2
        })
        .default_drafts,
        2
    );

    // Affine models keep selecting 7 drafts.
    let affine_out = resolve_default_draft_depth(DraftDepthConfig {
        affine: true,
        wide_row_invariant: false,
        ..base_gguf_df2
    });
    assert_eq!(affine_out.default_drafts, 7);
    assert!(affine_out.set_mtp_wide_row_invariant);
}

#[test]
fn gguf_moe_routing_eliminates_m9_to_m23_cliff_and_preserves_solo_m8() {
    use crate::gguf::GgmlType;
    use crate::moe_ffn::{
        GGUF_GROUPED_MIN_ROWS, GgufMoeRoute, gguf_ungrouped_down_chunk_rows,
        select_gguf_moe_route,
    };

    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 512, true), Some(8));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 512, false), Some(4));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q6K, 512, true), Some(4));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 640, true), None);

    // Solo verify (m = 1..=8) on NAX stays on UngroupedDirect for exact parity.
    for m in 1..=8 {
        assert_eq!(
            select_gguf_moe_route(
                m,
                false,
                false,
                true,
                false,
                true,
                false,
                GgmlType::Q5K,
                512
            ),
            GgufMoeRoute::UngroupedDirect,
            "m={m}"
        );
    }

    // m = 9..24 uses chunked down2 instead of scalar qg_moe_down_* or
    // underfilled grouped NAX.
    for m in 9..GGUF_GROUPED_MIN_ROWS {
        assert_eq!(
            select_gguf_moe_route(
                m,
                false,
                false,
                true,
                false,
                true,
                false,
                GgmlType::Q5K,
                512
            ),
            GgufMoeRoute::UngroupedChunkedDown,
            "m={m}"
        );
        assert_eq!(
            select_gguf_moe_route(
                m,
                false,
                false,
                false,
                false,
                true,
                false,
                GgmlType::Q6K,
                512
            ),
            GgufMoeRoute::UngroupedChunkedDown,
            "m={m} Q6K"
        );
    }

    // m >= GGUF_GROUPED_MIN_ROWS (24) routes to grouped NAX (I8 first, else BF16).
    for m in [GGUF_GROUPED_MIN_ROWS, 28, 32, 64, 1024] {
        assert_eq!(
            select_gguf_moe_route(
                m,
                false,
                false,
                true,
                false,
                true,
                false,
                GgmlType::Q5K,
                512
            ),
            GgufMoeRoute::GroupedI8,
            "m={m} i8"
        );
        assert_eq!(
            select_gguf_moe_route(
                m,
                false,
                false,
                false,
                false,
                true,
                false,
                GgmlType::Q6K,
                512
            ),
            GgufMoeRoute::GroupedBf16,
            "m={m} bf16"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gguf_cmat_chunk_plan_keeps_even_offsets_and_balanced_cmat_halves() {
    use crate::moe_ffn::{GGUF_CMAT_CHUNK_MAX_ROWS, gguf_cmat_chunk_plan};

    for m in 17..=GGUF_CMAT_CHUNK_MAX_ROWS {
        let (chunks, n) = gguf_cmat_chunk_plan(m);
        assert!((2..=4).contains(&n), "m={m} n={n}");
        let active = &chunks[..n];
        assert_eq!(active.iter().sum::<usize>(), m, "m={m} chunks={active:?}");
        let mut off = 0usize;
        for &c in active {
            assert!(off.is_multiple_of(2), "m={m} odd offset {off} in {active:?}");
            assert!((1..=16).contains(&c), "m={m} bad chunk {c} in {active:?}");
            off += c;
        }
        if (20..=32).contains(&m) {
            assert_eq!(n, 2, "m={m}");
            assert!(
                active.iter().all(|&c| (9..=16).contains(&c)),
                "m={m} should split into two 9..=16 CMAT chunks, got {active:?}"
            );
        }
    }
}

#[test]
fn gguf_batch_draft_plan_and_verify_cost_keep_c4_in_single_cmat_pass() {
    // c=4: 16 total rows -> 12 spare, 3 drafts/req (12 lm_head rows vs 28).
    assert_eq!(gguf_batch_draft_plan(60, 4, 4), (12, 3));
    // c=2: 16 total rows -> 14 spare, full 7 drafts/req preserved.
    assert_eq!(gguf_batch_draft_plan(62, 2, 2), (14, 7));
    // c=3: 16 total rows -> 13 spare, 5 drafts/req cap.
    assert_eq!(gguf_batch_draft_plan(61, 3, 3), (13, 5));
    // Mixed copy+neural batch (c=4, 1 request has 5 copy rows -> committed=9,
    // 3 neural requests): leaves 7 neural rows so total stays <= 16.
    assert_eq!(gguf_batch_draft_plan(55, 9, 3), (7, 3));
    // Copy/preserved rows already fill >= 16 rows -> 0 neural drafts allowed.
    assert_eq!(gguf_batch_draft_plan(48, 16, 3), (0, 0));
    assert_eq!(gguf_batch_draft_plan(44, 20, 3), (0, 0));

    // Verify chunk size respects g16_moe toggle.
    use crate::gguf::GgmlType;
    use crate::moe_ffn::gguf_ungrouped_down_chunk_rows;
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 512, true), Some(8));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 512, false), Some(4));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q6K, 512, true), Some(4));

    // Under GGUF_BATCH_VERIFY_COST, high-confidence c=4 coding batches fill
    // the full 12-draft (16-row) single-pass budget rather than over-pruning.
    let caps = [3usize; 4];
    let props: Vec<DFlash2BatchProposal> = (0..4)
        .map(|i| DFlash2BatchProposal {
            tokens: (0..3).map(|j| (i * 10 + j) as u32).collect(),
            probs: vec![0.93, 0.86, 0.78],
        })
        .collect();
    let (_, alloc) = select_wide_verify_budget(
        &props,
        &caps,
        12,
        4,
        Some(GGUF_BATCH_VERIFY_COST),
        DEFAULT_WIDE_VERIFY_CLIFF,
    );
    assert_eq!(
        alloc.iter().sum::<usize>(),
        12,
        "high-confidence c=4 batch should use full 12 spare rows (got {alloc:?})"
    );
}
