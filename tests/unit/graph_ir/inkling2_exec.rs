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

/// The visit that closes a deferred group keeps the event, or the service
/// thread would wait for a `routed` value that no pass signals.
#[test]
fn only_visits_without_deferred_ones_are_answered_in_the_pass() {
    let schedule = [(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 2, 1), (4, 1, 1), (5, 3, 0)];
    let alone = |fixed: fn(usize) -> bool| -> Vec<bool> {
        let delays = route_delays(&schedule, fixed);
        (0..delays.len()).map(|visit| waits_alone(&delays, visit)).collect()
    };
    assert_eq!(alone(|ip| ip == 1), [true, false, false, true, false, false]);
    assert_eq!(alone(|_| true), [false; 6]);
    assert_eq!(alone(|_| false), [true; 6]);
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

#[test]
fn requested_prefill_rows_takes_powers_of_two_from_32_to_1024() {
    for (raw, rows) in [
        ("32", 32),
        ("64", 64),
        ("128", 128),
        ("256", 256),
        ("512", 512),
        ("1024", 1024),
        (" 512\n", 512),
    ] {
        assert_eq!(load::requested_prefill_rows(Some(raw)), Some(rows), "{raw:?}");
    }
    for raw in [
        "0", "1", "16", "31", "33", "48", "500", "1000", "1025", "2048", "-256",
        "256.0", "0x100", "256 rows", "all", " ", "",
    ] {
        assert_eq!(load::requested_prefill_rows(Some(raw)), None, "{raw:?}");
    }
    assert_eq!(load::requested_prefill_rows(None), None);
}

/// A fit of 256 rows with 1 000 bytes, against a wider chunk of 2 000.
#[test]
fn resident_prefill_widens_to_512_rows_only_at_the_same_usable_context() {
    let widen = |context: usize, max_seq: usize, wide: usize| {
        load::widen_prefill_rows((256, 1_000, context), 256, max_seq, |rows| {
            assert_eq!(rows, 512);
            Ok((2_000, wide))
        })
    };
    assert_eq!(widen(8_192, 32_768, 8_192), (512, 2_000, 8_192), "same context");
    assert_eq!(widen(8_192, 32_768, 8_191), (256, 1_000, 8_192), "one token less");
    // Context past `max_seq` is of no use to a session.
    assert_eq!(widen(8_192, 4_096, 4_096), (512, 2_000, 4_096), "all of max_seq");
    assert_eq!(widen(8_192, 4_096, 4_095), (256, 1_000, 8_192), "below max_seq");
}

#[test]
fn resident_prefill_keeps_the_fit_without_a_wider_probe() {
    let failed = load::widen_prefill_rows((256, 1_000, 8_192), 256, 8_192, |_| {
        bail!("ERROR_OUT_OF_DEVICE_MEMORY")
    });
    assert_eq!(failed, (256, 1_000, 8_192), "failed probe");
    for (fit, start_rows) in [
        // The limit already narrowed the chunk.
        ((128, 1_000, 8_192), 256),
        // Nothing to widen.
        ((512, 1_000, 8_192), 512),
        ((1024, 1_000, 8_192), 1024),
    ] {
        let kept = load::widen_prefill_rows(fit, start_rows, 8_192, |rows| {
            panic!("probed {rows} rows for a fit of {fit:?}")
        });
        assert_eq!(kept, fit);
    }
}

/// The attention projections change kernel between 16 and 17 rows, alone and
/// beside a weight of another type. A wrong route gives other bits: `sgemm.comp`
/// sums in FP16, `inkling2_sgemm_m8.comp` in FP32.
#[test]
fn iq4_xs_projections_change_kernel_past_16_rows() -> Result<()> {
    let ctx = MetalContext::new()?;
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return Ok(());
    }
    let (cols, n) = (256usize, 130usize);
    // Arbitrary codes under a block scale of 0.001.
    let weight = |ty: GgmlType| -> Result<QWeight> {
        let mut raw: Vec<u8> =
            (0..n * ty.row_bytes(cols)?).map(|i| (i * i / 7 + i) as u8).collect();
        for block in raw.chunks_exact_mut(ty.block_bytes()) {
            block[..2].copy_from_slice(&f16::from_f32(0.001).to_bits().to_le_bytes());
        }
        QWeight::from_bytes(&ctx, &raw, ty, cols, n)
    };
    let (iq4, q8) = (weight(GgmlType::Iq4Xs)?, weight(GgmlType::Q8_0)?);
    let x: Vec<f32> = (0..17 * cols).map(|i| (i as f32 * 0.37).sin()).collect();
    let x = Tensor::from_f32(&ctx, &x, &[17, cols])?;
    let bits = |rows: usize,
                encode: &dyn Fn(&ComputePass<'_>, &Tensor) -> Result<()>|
     -> Result<Vec<u32>> {
        let y = Tensor::zeros(&ctx, &[rows, n], DType::F32)?;
        let pass = ctx.begin()?;
        encode(&pass, &y)?;
        pass.commit_wait()?;
        Ok(y.to_f32()?.iter().map(|v| v.to_bits()).collect())
    };
    for rows in [16usize, 17] {
        let old = bits(rows, &|p, y| linear_bx(&ctx, p, &iq4, &x, None, y, rows))?;
        let want = if rows == 16 {
            old
        } else {
            let new =
                bits(rows, &|p, y| ik::gemm_iq4_xs_m8(&ctx, p, &iq4, &x, y, rows))?;
            assert!(
                new != old,
                "both kernels give the same bits, the test sees no route"
            );
            new
        };
        let one =
            bits(rows, &|p, y| forward::project_bx(&ctx, p, &iq4, &x, None, y, rows))?;
        assert!(one == want, "project_bx, {rows} rows");

        let other = Tensor::zeros(&ctx, &[rows, n], DType::F32)?;
        let beside = bits(rows, &|p, y| {
            let sets = [(&q8, &other), (&iq4, y)];
            forward::project_multi_bx(&ctx, p, &x, None, &sets, rows)
        })?;
        assert!(beside == want, "project_multi_bx, {rows} rows");
        let q8_want = bits(rows, &|p, y| linear_bx(&ctx, p, &q8, &x, None, y, rows))?;
        let q8_got: Vec<u32> = other.to_f32()?.iter().map(|v| v.to_bits()).collect();
        assert!(q8_got == q8_want, "the Q8_0 weight beside it, {rows} rows");
    }
    Ok(())
}
