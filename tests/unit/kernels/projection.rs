//! Unit tests for large-row INT8 partitioning and BF16 fallback policy
//! without requiring a GPU.

use super::{Bf16FallbackPolicy, I8Split, merge_rejected_i8, split_i8_sets};
use crate::gguf::GgmlType;

fn ids(items: &[(u8, GgmlType)]) -> Vec<u8> {
    items.iter().map(|&(id, _)| id).collect()
}

#[test]
fn split_i8_sets_skips_empty_single_bucket_and_non_i8_batches() {
    assert_eq!(split_i8_sets(&[], |(_, ty): (u8, GgmlType)| ty), None);
    assert_eq!(split_i8_sets(&[(0, GgmlType::Q8_0)], |(_, ty)| ty), None);
    assert_eq!(
        split_i8_sets(&[(0, GgmlType::Q8_0), (1, GgmlType::Q8_0)], |(_, ty)| ty),
        None
    );
    assert_eq!(
        split_i8_sets(
            &[(0, GgmlType::Q4K), (1, GgmlType::Q5K), (2, GgmlType::Q6K)],
            |(_, ty)| ty,
        ),
        None
    );
    assert_eq!(
        split_i8_sets(
            &[(0, GgmlType::F16), (1, GgmlType::F32), (2, GgmlType::Bf16)],
            |(_, ty)| ty,
        ),
        None
    );
}

#[test]
fn split_i8_sets_partitions_mixed_batches_preserving_bucket_order() {
    let mixed = [
        (0, GgmlType::F16),
        (1, GgmlType::Q8_0),
        (2, GgmlType::Q5K),
        (3, GgmlType::Bf16),
        (4, GgmlType::Q8_0),
        (5, GgmlType::Q4K),
        (6, GgmlType::Q6K),
        (7, GgmlType::Iq2Xxs),
    ];
    let split = split_i8_sets(&mixed, |(_, ty)| ty).expect("mixed batch splits");
    assert_eq!(ids(&split.q8), vec![1, 4]);
    assert_eq!(ids(&split.kq), vec![2, 5, 6]);
    assert_eq!(ids(&split.rest), vec![0, 3, 7]);

    assert!(
        split_i8_sets(&[(0, GgmlType::Q8_0), (1, GgmlType::Q4K)], |(_, ty)| ty)
            .is_some()
    );
    assert!(
        split_i8_sets(&[(0, GgmlType::Q8_0), (1, GgmlType::F16)], |(_, ty)| ty)
            .is_some()
    );
    assert!(
        split_i8_sets(&[(0, GgmlType::Q5K), (1, GgmlType::Iq2Xxs)], |(_, ty)| ty)
            .is_some()
    );
}

#[test]
fn merge_rejected_i8_appends_q8_before_kq_after_other() {
    let make = || I8Split { q8: vec![1u8, 4], kq: vec![2u8, 5], rest: vec![0u8, 3] };

    let mut both_ok = make();
    merge_rejected_i8(&mut both_ok, true, true);
    assert_eq!(both_ok.q8, vec![1, 4]);
    assert_eq!(both_ok.kq, vec![2, 5]);
    assert_eq!(both_ok.rest, vec![0, 3]);

    let mut kq_only = make();
    merge_rejected_i8(&mut kq_only, false, true);
    assert!(kq_only.q8.is_empty());
    assert_eq!(kq_only.kq, vec![2, 5]);
    assert_eq!(kq_only.rest, vec![0, 3, 1, 4]);

    let mut q8_only = make();
    merge_rejected_i8(&mut q8_only, true, false);
    assert_eq!(q8_only.q8, vec![1, 4]);
    assert!(q8_only.kq.is_empty());
    assert_eq!(q8_only.rest, vec![0, 3, 2, 5]);

    let mut neither_ok = make();
    merge_rejected_i8(&mut neither_ok, false, false);
    assert!(neither_ok.q8.is_empty());
    assert!(neither_ok.kq.is_empty());
    assert_eq!(neither_ok.rest, vec![0, 3, 1, 4, 2, 5]);
}

#[test]
fn bf16_all_fallback_policy_matches_executors() {
    assert!(!Bf16FallbackPolicy::MatrixUnitsGemmBx.needs_bf16_all(false));
    assert!(Bf16FallbackPolicy::MatrixUnitsGemmBx.needs_bf16_all(true));
    assert!(Bf16FallbackPolicy::AlwaysGemmBxWith.needs_bf16_all(false));
    assert!(Bf16FallbackPolicy::AlwaysGemmBxWith.needs_bf16_all(true));
}
