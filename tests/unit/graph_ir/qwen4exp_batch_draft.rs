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

    // Row-parallel g16 down2 handles Q5_K/Q6_K/Q4_K/IQ4_XS/Q8_0/BF16 in a
    // single dispatch (None chunking needed), while fallback down2 (g16=false)
    // and non-g16 F=512 types chunk at 4 rows.
    for ty in [
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q4K,
        GgmlType::Iq4Xs,
        GgmlType::Q8_0,
        GgmlType::Bf16,
    ] {
        assert_eq!(gguf_ungrouped_down_chunk_rows(ty, 512, true), None, "{ty:?}");
        assert_eq!(
            gguf_ungrouped_down_chunk_rows(ty, 512, false),
            Some(4),
            "{ty:?} fallback"
        );
    }
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q2K, 512, true), Some(4));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 640, true), None);

    // Unified row-parallel down2 takes a single UngroupedDirect dispatch
    // across m = 1..=23 (covering m = 4, 5, 7, 8, 9, 12, 16, 23).
    for m in [1usize, 4, 5, 7, 8, 9, 12, 16, 23] {
        for ty in [GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q4K, GgmlType::Iq4Xs] {
            assert_eq!(
                select_gguf_moe_route(
                    m, false, false, true, false, true, false, ty, 512, true
                ),
                GgufMoeRoute::UngroupedDirect,
                "unified m={m} {ty:?}"
            );
        }
    }

    // Fallback (g16_down2_unified = false): m <= 4 stays direct, m = 5..=23
    // chunks into <= 4-row down2 slices (eliminating the m = 5..=8 scalar cliff).
    for m in [1usize, 4] {
        for ty in [GgmlType::Q5K, GgmlType::Q6K] {
            assert_eq!(
                select_gguf_moe_route(
                    m, false, false, true, false, true, false, ty, 512, false
                ),
                GgufMoeRoute::UngroupedDirect,
                "fallback direct m={m} {ty:?}"
            );
        }
    }
    for m in [5usize, 7, 8, 9, 12, 16, 23] {
        for ty in [GgmlType::Q5K, GgmlType::Q6K] {
            assert_eq!(
                select_gguf_moe_route(
                    m, false, false, true, false, true, false, ty, 512, false
                ),
                GgufMoeRoute::UngroupedChunkedDown,
                "fallback chunked m={m} {ty:?}"
            );
        }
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
                512,
                true,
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
                512,
                true,
            ),
            GgufMoeRoute::GroupedBf16,
            "m={m} bf16"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gguf_moe_down2_row_parallel_matches_m1_and_cpu_across_verify_boundaries() {
    use half::{bf16, f16};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use crate::cpu_ref::assert_close;
    use crate::gguf::{GgmlType, dequantize};
    use crate::kernels::qwen_gguf::{
        HcInjectTarget, QWeight, SharedAdd, moe_down, moe_down_hc_inject,
        moe_down_hc_inject_supported,
    };
    use crate::metal::MetalContext;
    use crate::tensor::{DType, Tensor};

    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    if !crate::kernels::qwen_gguf::g16_verify_enabled()
        || !crate::kernels::qwen_gguf::i8_decode_enabled()
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x2026_1226);
    let (experts, ff, h, used, g) = (8usize, 512usize, 130usize, 7usize, 4usize);
    let max_m = 24usize;
    let boundary_ms = [4usize, 5, 7, 8, 9, 12, 16, 23, 24];

    let make_blocks = |rng: &mut StdRng, ty: GgmlType, values: usize| -> Vec<u8> {
        let nb = values / ty.block_values();
        let bb = ty.block_bytes();
        let mut b: Vec<u8> = (0..nb * bb).map(|_| rng.r#gen()).collect();
        for blk in b.chunks_exact_mut(bb) {
            match ty {
                GgmlType::Q6K => {
                    let v = f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                    blk[208..210].copy_from_slice(&v.to_le_bytes());
                }
                GgmlType::Q5K | GgmlType::Q4K => {
                    let d = f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                    let dm = f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&dm.to_le_bytes());
                }
                GgmlType::Iq4Xs => {
                    let d = f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                }
                _ => {}
            }
        }
        b
    };
    let bf16_vec = |rng: &mut StdRng, n: usize| -> (Vec<f32>, Tensor) {
        let vals: Vec<f32> =
            (0..n).map(|_| bf16::from_f32(rng.gen_range(-0.5..0.5)).to_f32()).collect();
        let t = Tensor::from_f32_as_bf16(&ctx, &vals, &[n]).unwrap();
        (vals, t)
    };
    let round_bf16 = |x: f32| bf16::from_f32(x).to_f32();
    let dot = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum::<f32>()
    };

    let (act_all, tact_all) = bf16_vec(&mut rng, max_m * used * ff);
    let (sh_all, tsh_all) = bf16_vec(&mut rng, max_m * h);
    let (sg_bf16_vals, tsg_bf16_all) = bf16_vec(&mut rng, max_m);
    let sg_f32_vals: Vec<f32> = (0..max_m).map(|_| rng.gen_range(-1.5..1.5)).collect();
    let tsg_f32_all = Tensor::from_f32(&ctx, &sg_f32_vals, &[max_m]).unwrap();
    let (_, tinj_all) = bf16_vec(&mut rng, max_m * g);
    let (hyper_vals, _) = bf16_vec(&mut rng, max_m * g * h);
    let sel_all: Vec<u32> =
        (0..max_m * used).map(|s| ((s * 5 + 1) % experts) as u32).collect();
    let scores_all: Vec<f32> =
        (0..max_m * used).map(|_| rng.gen_range(0.05..0.35)).collect();
    let tsel_all = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sel_all),
        &[max_m * used],
        DType::U32,
    )
    .unwrap();
    let tsc_all = Tensor::from_f32(&ctx, &scores_all, &[max_m * used]).unwrap();

    for ty in [GgmlType::Q6K, GgmlType::Q5K, GgmlType::Q4K, GgmlType::Iq4Xs] {
        let raw_d = make_blocks(&mut rng, ty, experts * h * ff);
        let wd = QWeight::from_bytes(&ctx, &raw_d, ty, ff, experts * h).unwrap();
        let mut cd = vec![0.0f32; experts * h * ff];
        dequantize(ty, &raw_d, &mut cd).unwrap();

        // Build m=1 bit-exact reference rows and CPU reference rows.
        let mut ref_m1_bytes = Vec::with_capacity(max_m * h * 2);
        let mut ref_cpu = vec![0.0f32; max_m * h];
        for row in 0..max_m {
            let ta = tact_all.view(row * used * ff, &[used * ff]).unwrap();
            let ts = tsel_all.view(row * used, &[used]).unwrap();
            let tc = tsc_all.view(row * used, &[used]).unwrap();
            let sh_o = tsh_all.view(row * h, &[h]).unwrap();
            let sh_g =
                Tensor::from_f32_as_bf16(&ctx, &[sg_bf16_vals[row]], &[1]).unwrap();
            let out = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            moe_down(
                &ctx,
                &pass,
                &wd,
                ff,
                h,
                &ta,
                &ts,
                &tc,
                Some(SharedAdd { out: &sh_o, gate: &sh_g }),
                &out,
                1,
                used,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            ref_m1_bytes.extend_from_slice(out.raw_bytes());

            let gate = 1.0 / (1.0 + (-sg_bf16_vals[row]).exp());
            for r in 0..h {
                let mut acc = 0.0f32;
                for s in 0..used {
                    let slot = row * used + s;
                    let e = sel_all[slot] as usize;
                    let off = (e * h + r) * ff;
                    let a_off = slot * ff;
                    acc += scores_all[slot]
                        * round_bf16(dot(
                            &cd[off..off + ff],
                            &act_all[a_off..a_off + ff],
                        ));
                }
                ref_cpu[row * h + r] = round_bf16(acc + gate * sh_all[row * h + r]);
            }
        }

        // Verify bit-exact parity against m=1 and CPU tolerance across all
        // verify boundary row counts.
        for &m in &boundary_ms {
            let ta = tact_all.view(0, &[m * used * ff]).unwrap();
            let ts = tsel_all.view(0, &[m * used]).unwrap();
            let tc = tsc_all.view(0, &[m * used]).unwrap();
            let sh_o = tsh_all.view(0, &[m * h]).unwrap();
            let sh_g = tsg_bf16_all.view(0, &[m]).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            moe_down(
                &ctx,
                &pass,
                &wd,
                ff,
                h,
                &ta,
                &ts,
                &tc,
                Some(SharedAdd { out: &sh_o, gate: &sh_g }),
                &out,
                m,
                used,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            assert_eq!(
                out.raw_bytes(),
                &ref_m1_bytes[..m * h * 2],
                "{ty:?} moe_down m={m} differs from m=1"
            );
            assert_close(&out.to_f32().unwrap(), &ref_cpu[..m * h], 2e-2, 4e-2);

            // Q6_K fused HC inject must also match unfused moe_down + hc_inject_bf16
            // bit-for-bit across m = 4, 5, 7, 8, 9, 12, 16, 23 (both F32 & BF16 gate).
            if ty == GgmlType::Q6K && moe_down_hc_inject_supported(&wd, ff, &ta, m, g) {
                for use_f32_gate in [false, true] {
                    let sg = if use_f32_gate {
                        tsg_f32_all.view(0, &[m]).unwrap()
                    } else {
                        tsg_bf16_all.view(0, &[m]).unwrap()
                    };
                    let tinj = tinj_all.view(0, &[m * g]).unwrap();
                    let t_hyper_ref = Tensor::from_f32_as_bf16(
                        &ctx,
                        &hyper_vals[..m * g * h],
                        &[m, g * h],
                    )
                    .unwrap();
                    let t_hyper_fused = Tensor::from_f32_as_bf16(
                        &ctx,
                        &hyper_vals[..m * g * h],
                        &[m, g * h],
                    )
                    .unwrap();
                    let t_branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
                    let pass = ctx.begin().unwrap();
                    moe_down(
                        &ctx,
                        &pass,
                        &wd,
                        ff,
                        h,
                        &ta,
                        &ts,
                        &tc,
                        Some(SharedAdd { out: &sh_o, gate: &sg }),
                        &t_branch,
                        m,
                        used,
                    )
                    .unwrap();
                    pass.memory_barrier().unwrap();
                    crate::kernels::hc::hc_inject_bf16(
                        &ctx,
                        &pass,
                        &t_hyper_ref,
                        &t_branch,
                        &tinj,
                        h,
                        g,
                    )
                    .unwrap();
                    moe_down_hc_inject(
                        &ctx,
                        &pass,
                        &wd,
                        ff,
                        h,
                        &ta,
                        &ts,
                        &tc,
                        Some(SharedAdd { out: &sh_o, gate: &sg }),
                        HcInjectTarget { hyper: &t_hyper_fused, inj: &tinj, g },
                        m,
                        used,
                    )
                    .unwrap();
                    pass.commit_wait().unwrap();
                    assert_eq!(
                        t_hyper_fused.raw_bytes(),
                        t_hyper_ref.raw_bytes(),
                        "Q6K moe_down_hc_inject m={m} f32_gate={use_f32_gate} differs from unfused"
                    );
                }
            }
        }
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

    // Verify chunk size respects g16_down2_unified toggle.
    use crate::gguf::GgmlType;
    use crate::moe_ffn::gguf_ungrouped_down_chunk_rows;
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 512, true), None);
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q5K, 512, false), Some(4));
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q6K, 512, true), None);
    assert_eq!(gguf_ungrouped_down_chunk_rows(GgmlType::Q6K, 512, false), Some(4));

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

/// The batched drafter sizes its two `[rows, 248320]` F32 logit buffers by
/// this bound, so no mix of requests may ever ask for more.
#[test]
fn batch_pred_rows_cover_every_gguf_plan_and_keep_the_full_batch_elsewhere() {
    // Rows of a 16-token drafter (15 drafts) and an 8-token one (7 drafts).
    assert_eq!(max_batch_pred_rows(true, 4, 15), 16);
    assert_eq!(max_batch_pred_rows(true, 4, 7), 16);
    assert_eq!(max_batch_pred_rows(true, 2, 7), 14);
    assert_eq!(max_batch_pred_rows(false, 4, 15), 60);
    assert_eq!(max_batch_pred_rows(false, 4, 7), 28);
    // Drafting turned off still allocates a valid scratch.
    assert_eq!(max_batch_pred_rows(true, 4, 0), 1);
    assert_eq!(max_batch_pred_rows(false, 4, 0), 1);

    for max_batch in 2..=8 {
        for max_drafts in 1..=15 {
            let bound = max_batch_pred_rows(true, max_batch, max_drafts);
            for active in 1..=max_batch {
                for committed in active..=64 {
                    for spare in 0..=64 {
                        let (_, cap) = gguf_batch_draft_plan(spare, committed, active);
                        let rows = active * cap.min(max_drafts);
                        assert!(
                            rows <= bound,
                            "{active} of {max_batch} requests, {committed} rows taken, \
                             {spare} spare, {max_drafts} drafts: {rows} > {bound}"
                        );
                    }
                }
            }
        }
    }
}
