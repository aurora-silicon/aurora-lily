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
