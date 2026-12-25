//! Exact launch and overlap schedules, independent of ANE hardware.

use super::{
    ProjectionPlan, attention_ane_rows, attention_ane_rows_with_policy,
    validate_token_split_range,
};
use crate::ane_ffn::calibration::SplitPolicy;
use std::ops::Range;

fn assignments(plan: ProjectionPlan) -> Vec<(Range<usize>, Range<usize>)> {
    let chunks: Vec<_> = plan.chunks().collect();
    for (i, sub) in chunks.iter().enumerate() {
        assert_eq!((sub.index, sub.count), (i, chunks.len()));
    }
    chunks.into_iter().map(|sub| (sub.ane, sub.gpu)).collect()
}

#[test]
fn attention_output_rebalances_remaining_rows_after_each_32_row_rounding() {
    let plan = |width| {
        let end = attention_ane_rows(true, width, 2053);
        ProjectionPlan::split(0..end, 2053, width, 32)
    };
    assert_eq!(
        assignments(plan(384)),
        [
            (0..384, 1536..1696),
            (384..768, 1696..1824),
            (768..1152, 1824..1952),
            (1152..1536, 1952..2053),
        ]
    );
    assert_eq!(assignments(plan(768)), [(0..768, 1536..1824), (768..1536, 1824..2053)]);
}

#[test]
fn mixer_after_an_earlier_kick_uses_absolute_offsets_and_64_row_tiles() {
    assert_eq!(
        assignments(ProjectionPlan::split(512..2048, 2560, 512, 64)),
        [(512..1024, 2048..2240), (1024..1536, 2240..2432), (1536..2048, 2432..2560),]
    );
    assert_eq!(
        assignments(ProjectionPlan::split(0..1025, 1089, 512, 64)),
        [(0..512, 1025..1089), (512..1024, 1089..1089), (1024..1025, 1089..1089)]
    );
}

#[test]
fn full_projection_and_dense_tail_keep_partial_launch_without_gpu_work() {
    assert_eq!(
        assignments(ProjectionPlan::all(0..513, 512)),
        [(0..512, 513..513), (512..513, 513..513)]
    );
    assert_eq!(
        assignments(ProjectionPlan::all(512..1025, 512)),
        [(512..1024, 1025..1025), (1024..1025, 1025..1025)]
    );
    assert!(assignments(ProjectionPlan::all(512..512, 512)).is_empty());
}

#[test]
fn attention_ane_rows_with_policy_honors_explicit_and_fallback_modes() {
    assert_eq!(
        attention_ane_rows_with_policy(true, SplitPolicy::GpuOnly, 0.75, 384, 1024),
        0
    );
    assert_eq!(
        attention_ane_rows_with_policy(true, SplitPolicy::FullAne, 0.75, 384, 1024),
        1024
    );
    assert_eq!(
        attention_ane_rows_with_policy(
            true,
            SplitPolicy::Explicit(0.5),
            0.75,
            384,
            512
        ),
        256
    );
    assert_eq!(
        attention_ane_rows_with_policy(false, SplitPolicy::Auto, 0.75, 384, 1024),
        1024
    );
}

#[test]
fn validate_token_split_range_rejects_out_of_bounds_and_inverted_ranges() {
    assert!(validate_token_split_range(&(0..0), 512).is_ok());
    assert!(validate_token_split_range(&(0..384), 512).is_ok());
    assert!(validate_token_split_range(&(128..512), 512).is_ok());
    assert!(validate_token_split_range(&(0..513), 512).is_err());
    assert!(validate_token_split_range(&(600..700), 512).is_err());
    #[allow(clippy::reversed_empty_ranges)]
    let inverted = 256..128;
    assert!(validate_token_split_range(&inverted, 512).is_err());
}
