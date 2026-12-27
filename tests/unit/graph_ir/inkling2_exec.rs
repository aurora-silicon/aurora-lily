use super::*;

/// Rows on both sides of each edge of the expert routes.
const EDGE_ROWS: [usize; 4] = [1, 2, 8, 9];

#[test]
fn streamed_layers_never_fuse_the_router() {
    let fused = |streamed| EDGE_ROWS.map(|rows| moe_rows_fuse_router(rows, streamed));
    assert_eq!(fused(false), [false, true, true, false], "resident");
    assert_eq!(fused(true), [false; 4], "streamed");
}

#[test]
fn streamed_layers_with_scales_skip_the_matrix_unit_route() {
    let mu = |matrix_units, slotted_with_scales| {
        EDGE_ROWS.map(|rows| moe_rows_use_mu(rows, matrix_units, slotted_with_scales))
    };
    assert_eq!(mu(true, false), [false, false, false, true], "resident or no scales");
    assert_eq!(mu(true, true), [false; 4], "streamed with scales");
    assert_eq!(mu(false, false), [false; 4], "no matrix units");
    assert_eq!(mu(false, true), [false; 4], "no matrix units, streamed with scales");
}

/// The SGEMM and scalar routes write one `situ_out` row per routed row, with no
/// bounds check on the GPU.
#[test]
fn situ_out_holds_every_run_off_the_matrix_unit_route() {
    for max_rows in [1, 2, 8, 9, PREFILL_CHUNK] {
        for matrix_units in [false, true] {
            for scaled in [false, true] {
                let held = situ_out_rows(max_rows, matrix_units, scaled);
                let widest = (1..=max_rows)
                    .rev()
                    .find(|&rows| !moe_rows_use_mu(rows, matrix_units, scaled));
                assert!(
                    Some(held) >= widest,
                    "situ_out holds {held} rows, a run needs {widest:?} \
                     (max_rows={max_rows}, matrix_units={matrix_units}, scaled={scaled})"
                );
            }
        }
    }
    // The usual matrix-unit load keeps the small buffer.
    assert_eq!(situ_out_rows(PREFILL_CHUNK, true, false), ATTN_SPLIT_MAX_ROWS);
}

#[test]
fn route_views_must_match_the_active_expert_count() -> Result<()> {
    let ctx = MetalContext::new()?;
    let ids = Tensor::zeros(&ctx, &[8], DType::U32)?;
    let views = [ids.view(0, &[4])?, ids.view(4, &[4])?];
    assert!(route_views_match(&views, 2, 4));
    assert!(!route_views_match(&views, 2, 8));
    assert!(!route_views_match(&views, 2, 2));
    assert!(!route_views_match(&views, 3, 4));
    assert!(!route_views_match(&[], 0, 4));
    Ok(())
}

#[test]
fn resident_visits_share_only_the_next_wait_in_this_pass() {
    let schedule = [(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 1, 1), (4, 2, 1), (5, 3, 0)];
    assert_eq!(route_delays(&schedule, |ip| ip != 2), [2, 1, 0, 1, 0, 0]);
    assert_eq!(route_delays(&schedule, |_| true), [5, 4, 3, 2, 1, 0]);
    assert_eq!(route_delays(&schedule, |_| false), [0; 6]);
    assert_eq!(route_delays(&schedule[..1], |_| true), [0]);
}

#[test]
fn tiered_expert_placement_respects_bytes_visits_and_minimum_residency() {
    use crate::experts::expert_store::GgufBucketSpec;
    let bucket = |layers, bytes| GgufBucketSpec {
        gate_ty: GgmlType::Q8_0,
        up_ty: GgmlType::Q8_0,
        down_ty: GgmlType::Q8_0,
        gate_cols: 32,
        down_cols: 32,
        region_lens: [bytes, 0, 1],
        layers,
    };
    let buckets = [bucket(vec![0, 1], 4), bucket(vec![2, 3], 2), bucket(vec![4], 31)];
    let schedule =
        [(0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 1, 1), (4, 2, 0), (5, 3, 0), (6, 4, 0)];
    let place = |mut slots: [usize; 3]| {
        load::pack_expert_slots(&buckets, 16, &schedule, &mut slots);
        slots
    };
    // Eight bytes need three slots in the less frequently visited bucket.
    assert_eq!(place([31, 31, 16]), [32, 29, 16]);
    // Thirteen bytes would remove more than one eighth of that bucket.
    assert_eq!(place([30, 31, 16]), [29, 32, 16]);
    assert_eq!(place([26, 26, 16]), [26, 26, 16]);
    assert_eq!(place([32, 32, 16]), [32, 32, 16]);
}
