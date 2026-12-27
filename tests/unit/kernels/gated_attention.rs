//! Reduction boundaries matter both for scratch indexing and for replaying
//! a verified row with the same accumulation order during single-row decode.

use super::*;

#[test]
fn aligned_grids_count_only_live_partials() {
    for keys in
        [1, 16, 17, 127, 128, 129, 511, 512, 513, 2048, 2049, 4096, 4097, 1 << 20]
    {
        for groups in [1, 8, 31, 32, 128] {
            let (chunks, span) = split_grid(keys, groups);
            assert!(span.is_multiple_of(16));
            assert!((1..=ATTN_SPLIT_MAX_CHUNKS).contains(&chunks));
            assert!((chunks - 1) * span < keys && keys <= chunks * span);
        }
    }
    assert_eq!(split_grid(128, 31), (8, 16));
    assert_eq!(split_grid(128, 32), (1, 128));
    assert_eq!(aligned_split_grid::<64>(129, 4), (3, 64));
}

#[test]
fn a_verify_run_cannot_cross_a_decode_reduction_boundary() {
    // Four packed rows would select one workgroup per query at 128 keys,
    // but the individual queries need eight chunks each.
    assert_eq!(glimmer::run_width(124, 4, 0, false), 1);
    assert_eq!(glimmer::run_width(511, 2, 0, false), 1);
    assert_eq!(glimmer::run_width(511, 2, 512, false), 2);
    assert_eq!(attn_mu_split_global_key(16383, true), (512, true));
    assert_eq!(attn_mu_split_global_key(16384, true), (512, false));
}
