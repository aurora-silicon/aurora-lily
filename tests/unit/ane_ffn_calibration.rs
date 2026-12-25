use super::*;
use crate::ane::{DRM_ANE_CHIP_H16, build_sections_from_hwx};
use crate::ane_ffn::{AneQuant, compile_swiglu_ffn_weights};

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn swiglu_ffn_f32(
    x: &[f32],
    m: usize,
    hidden: usize,
    ff: usize,
    gate: &[f32],
    up: &[f32],
    down: &[f32],
) -> Vec<f32> {
    let mut mid = vec![0.0f32; m * ff];
    for r in 0..m {
        for c in 0..ff {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for k in 0..hidden {
                let xv = x[r * hidden + k];
                g += xv * gate[c * hidden + k];
                u += xv * up[c * hidden + k];
            }
            mid[r * ff + c] = silu(g) * u;
        }
    }
    let mut out = vec![0.0f32; m * hidden];
    for r in 0..m {
        for o in 0..hidden {
            let mut acc = 0.0f32;
            for c in 0..ff {
                acc += mid[r * ff + c] * down[o * ff + c];
            }
            out[r * hidden + o] = acc;
        }
    }
    out
}

#[test]
fn parse_split_env_variants() {
    assert_eq!(parse_split_env(None).unwrap(), SplitPolicy::Auto);
    assert_eq!(parse_split_env(Some("")).unwrap(), SplitPolicy::Auto);
    assert_eq!(parse_split_env(Some("  off ")).unwrap(), SplitPolicy::FullAne);
    assert_eq!(parse_split_env(Some("1")).unwrap(), SplitPolicy::FullAne);
    assert_eq!(parse_split_env(Some("1.0")).unwrap(), SplitPolicy::FullAne);
    assert_eq!(parse_split_env(Some("full")).unwrap(), SplitPolicy::FullAne);
    assert_eq!(parse_split_env(Some("ane")).unwrap(), SplitPolicy::FullAne);
    assert_eq!(parse_split_env(Some("0")).unwrap(), SplitPolicy::GpuOnly);
    assert_eq!(parse_split_env(Some("0.0")).unwrap(), SplitPolicy::GpuOnly);
    assert_eq!(parse_split_env(Some("gpu")).unwrap(), SplitPolicy::GpuOnly);
    assert_eq!(parse_split_env(Some("auto")).unwrap(), SplitPolicy::Auto);
    assert_eq!(parse_split_env(Some("calibrate")).unwrap(), SplitPolicy::Auto);
    assert_eq!(parse_split_env(Some("0.625")).unwrap(), SplitPolicy::Explicit(0.625));
    assert!(parse_split_env(Some("-0.1")).is_err());
    assert!(parse_split_env(Some("1.01")).is_err());
    assert!(parse_split_env(Some("NaN")).is_err());
    assert!(parse_split_env(Some("inf")).is_err());
    assert!(parse_split_env(Some("bogus")).is_err());
}

#[test]
fn split_unit_and_channels_alignment() {
    // Qwen3.5/3.6 27B (ff=17408, Q4_K block=256) and 9B (ff=12288, Q8_0 block=32).
    assert_eq!(ane_split_unit(17408, 256), 512);
    assert_eq!(ane_split_unit(12288, 32), 512);
    assert_eq!(ane_split_unit(768, 256), 256);
    assert_eq!(ane_split_unit(128, 32), 32);

    assert_eq!(
        split_channels(17408, SplitPolicy::FullAne, 512, None, None),
        (17408, 0)
    );
    assert_eq!(
        split_channels(17408, SplitPolicy::GpuOnly, 512, None, None),
        (0, 17408)
    );
    assert_eq!(
        split_channels(17408, SplitPolicy::Explicit(0.5), 512, None, None),
        (17 * 512, 17 * 512)
    );
    assert_eq!(
        split_channels(17408, SplitPolicy::Explicit(0.4), 512, None, None),
        (14 * 512, 20 * 512)
    );
    assert_eq!(
        split_channels(17408, SplitPolicy::Auto, 512, None, None),
        (29 * 512, 5 * 512)
    );
    // Tiny un-splittable ff falls back cleanly to full ANE.
    assert_eq!(
        split_channels(256, SplitPolicy::Explicit(0.5), 512, None, None),
        (256, 0)
    );
}

#[test]
fn parse_gpu_split_env_and_chip_defaults_and_token_split() {
    use crate::ane::{DRM_ANE_CHIP_H15, DRM_ANE_CHIP_H16, DRM_ANE_CHIP_H17};

    // LILY_ANE_GPU_SPLIT takes precedence over LILY_ANE_FFN_SPLIT.
    assert_eq!(
        parse_gpu_split_env(Some("0.6"), Some("0.8")).unwrap(),
        SplitPolicy::Explicit(0.6)
    );
    assert_eq!(
        parse_gpu_split_env(Some("  "), Some("0.8")).unwrap(),
        SplitPolicy::Explicit(0.8)
    );
    assert_eq!(parse_gpu_split_env(None, Some("off")).unwrap(), SplitPolicy::FullAne);
    assert_eq!(
        parse_gpu_split_env(Some("gpu"), Some("1.0")).unwrap(),
        SplitPolicy::GpuOnly
    );
    assert_eq!(parse_gpu_split_env(None, None).unwrap(), SplitPolicy::Auto);
    assert!(parse_gpu_split_env(Some("invalid"), None).is_err());

    // Per-chip defaults differentiate H15, H16, and matrix-unit GPUs.
    assert!((default_auto_ane_share(DRM_ANE_CHIP_H16, false) - 0.84).abs() < 1e-9);
    assert!((default_auto_ane_share(DRM_ANE_CHIP_H15, false) - 0.78).abs() < 1e-9);
    assert!((default_auto_ane_share(DRM_ANE_CHIP_H17, true) - 0.50).abs() < 1e-9);
    assert!(
        (default_token_split_ane_share(DRM_ANE_CHIP_H16, false) - 0.75).abs() < 1e-9
    );
    assert!(
        (default_token_split_ane_share(DRM_ANE_CHIP_H17, true) - 0.55).abs() < 1e-9
    );

    // Chip-aware split_channels_for_share respects custom share.
    assert_eq!(
        split_channels_for_share(17408, SplitPolicy::Auto, 512, 0.50, None, None),
        (17 * 512, 17 * 512)
    );

    // Simultaneous token-row split: [0..split) on ANE, [split..m) on GPU.
    assert_eq!(
        token_split_ane_rows(true, SplitPolicy::GpuOnly, 0.75, 512, 64, 128, 1024),
        0
    );
    assert_eq!(
        token_split_ane_rows(true, SplitPolicy::FullAne, 0.75, 512, 64, 128, 1024),
        1024
    );
    // Without dma-buf or below min_split_rows -> safe full-ANE fallback.
    assert_eq!(
        token_split_ane_rows(false, SplitPolicy::Auto, 0.75, 512, 64, 128, 1024),
        1024
    );
    assert_eq!(
        token_split_ane_rows(true, SplitPolicy::Auto, 0.75, 512, 64, 128, 96),
        96
    );
    // Single-launch and multi-launch splits align cleanly.
    assert_eq!(
        token_split_ane_rows(true, SplitPolicy::Auto, 0.75, 384, 64, 128, 512),
        384
    );
    assert_eq!(
        token_split_ane_rows(true, SplitPolicy::Explicit(0.5), 0.75, 512, 64, 128, 512),
        256
    );
    assert_eq!(
        token_split_ane_rows(
            true,
            SplitPolicy::Explicit(0.5),
            0.75,
            512,
            64,
            128,
            2048
        ),
        1024
    );
    // Edge cases: chunk_m < gpu_tile (no clamp panic) and chunk_m == usize::MAX
    // (no 2 * chunk_m overflow).
    assert_eq!(
        token_split_ane_rows(true, SplitPolicy::Explicit(0.5), 0.75, 32, 64, 16, 48),
        32
    );
    assert_eq!(
        token_split_ane_rows(
            true,
            SplitPolicy::Explicit(0.5),
            0.75,
            usize::MAX,
            64,
            128,
            512
        ),
        256
    );
}

#[test]
fn usable_and_nearest_units_validation() {
    assert_eq!(usable(1.25).unwrap(), 1.25);
    assert!(usable(0.0).is_err());
    assert!(usable(-3.0).is_err());
    assert!(usable(f64::NAN).is_err());
    assert!(usable(f64::INFINITY).is_err());

    assert_eq!(nearest_units(0.4, 34).unwrap(), 14);
    assert_eq!(nearest_units(0.8, 34).unwrap(), 27);
    assert_eq!(nearest_units(0.001, 10).unwrap(), 1);
    assert_eq!(nearest_units(0.999, 10).unwrap(), 9);
    assert!(nearest_units(0.0, 10).is_err());
    assert!(nearest_units(1.0, 10).is_err());
    assert!(nearest_units(0.5, 1).is_err());
}

#[test]
fn model_fit_refit_choose_and_nan_propagation() {
    // Synthetic device where:
    //   G(s) = 20 - 19 * s  (GPU alone ~20 ms, tiny fixed launch overhead 1 ms)
    //   A(s) = 32 * s       (ANE takes 32 ms for full FFN)
    //   u = 0.25            (ANE bandwidth contention slows GPU slice by 0.25 * A(s))
    let low_s = 0.25;
    let high_s = 0.80;
    let g_true = |s: f64| 20.0 - 19.0 * s;
    let a_true = |s: f64| 32.0 * s;
    let u_true = 0.25;
    let t_true = |s: f64| a_true(s).max(g_true(s) + u_true * a_true(s));

    let low =
        Timing { share: low_s, gpu: g_true(low_s), split: t_true(low_s), alone: 20.0 };
    let high = Timing {
        share: high_s,
        gpu: g_true(high_s),
        split: t_true(high_s),
        alone: 20.0,
    };
    let model = fit(&low, &high).unwrap();
    assert!((model.gpu.at0 - 20.0).abs() < 1e-9);
    assert!((model.gpu.slope + 19.0).abs() < 1e-9);
    assert!((model.ane.slope - 32.0).abs() < 1e-9);
    assert!((model.u - u_true).abs() < 1e-9);
    assert!((model.eval(0.5) - t_true(0.5)).abs() < 1e-9);

    // Crossover is at 20 - 19*s + 8*s = 32*s => s = 20 / 43 ≈ 0.465.
    let chosen = choose(&model, 20.0, 34, 33).unwrap().unwrap();
    assert!((14..=17).contains(&chosen), "unexpected optimal unit {chosen}");

    // When ANE is so slow that no split beats GPU by >= MINIMUM_GAIN (5%), choose returns None.
    let slow_ane = Model {
        gpu: Line { at0: 10.0, slope: -9.0 },
        ane: Line { at0: 0.0, slope: 400.0 },
        halves: Line::default(),
        u: 0.2,
        mixer: 0.0,
    };
    assert_eq!(choose(&slow_ane, 10.0, 16, 15).unwrap(), None);

    // NaN propagates cleanly on either branch.
    let nan_model = Model {
        gpu: Line { at0: f64::NAN, slope: -1.0 },
        ane: Line { at0: 0.0, slope: 10.0 },
        halves: Line::default(),
        u: 0.0,
        mixer: 0.0,
    };
    assert!(nan_model.eval(0.5).is_nan());

    // Two-step model switches active ANE line to `halves` and adds `mixer`.
    let timings = Timings { low, high, gpu_alone: 20.0, high_half: 14.0, mixer: 5.0 };
    let two = two_steps(model, &timings).unwrap();
    assert!((two.halves.slope - 2.0 * 14.0 / high_s).abs() < 1e-9);
    assert!((two.mixer - 5.0).abs() < 1e-9);
    assert!(two.eval(0.4) > model.eval(0.4));

    // Invalid ordering rejected.
    assert!(fit(&high, &low).is_err());
    assert!(two_steps(model, &Timings { mixer: -1.0, ..timings }).is_err());
    assert!(choose(&model, 20.0, 16, 16).is_err());
}

#[test]
fn minimum_rows_and_slower_nowhere_rules() {
    let gpu = [
        ChunkGpuTiming { rows: 512, milliseconds: 10.0 },
        ChunkGpuTiming { rows: 1024, milliseconds: 20.0 },
    ];
    let incumbent = ChunkTimings {
        gpu,
        functions: vec![
            ChunkFunctionTiming { least: 769, rows: 1024, split: 15.0 },
            ChunkFunctionTiming { least: 512, rows: 768, split: 13.0 },
        ],
    };
    // Function 0 (15.0 ms) covers all of 769..=1024 (15.0 <= 1.02 * 15.02).
    // Function 1: 13.0 <= 1.02 * (rows / 1024 * 20) => rows >= 652.54 => 653.
    let min_inc = minimum_rows(&incumbent).unwrap().unwrap();
    assert_eq!(min_inc, 653);

    // Stopping inside the top function returns its own threshold (804).
    let top_stop = ChunkTimings {
        gpu,
        functions: vec![
            ChunkFunctionTiming { least: 769, rows: 1024, split: 16.0 },
            ChunkFunctionTiming { least: 512, rows: 768, split: 13.0 },
        ],
    };
    assert_eq!(minimum_rows(&top_stop).unwrap().unwrap(), 804);

    // Faster candidate that covers the same or wider range passes.
    let better = ChunkTimings {
        gpu,
        functions: vec![
            ChunkFunctionTiming { least: 769, rows: 1024, split: 14.5 },
            ChunkFunctionTiming { least: 512, rows: 768, split: 12.5 },
        ],
    };
    assert!(slower_nowhere(&better, &incumbent).unwrap());

    // Candidate faster at top chunk (14.0) but slower at 653..768 fails.
    let worse_low = ChunkTimings {
        gpu,
        functions: vec![
            ChunkFunctionTiming { least: 769, rows: 1024, split: 14.0 },
            ChunkFunctionTiming { least: 512, rows: 768, split: 14.5 },
        ],
    };
    assert!(!slower_nowhere(&worse_low, &incumbent).unwrap());

    // Disordered ranges are rejected.
    let bad = ChunkTimings {
        gpu,
        functions: vec![
            ChunkFunctionTiming { least: 512, rows: 768, split: 10.0 },
            ChunkFunctionTiming { least: 769, rows: 1024, split: 15.0 },
        ],
    };
    assert!(minimum_rows(&bad).is_err());
}

#[test]
fn breaker_pause_late_and_shared_helpers() {
    let gpu = [
        ChunkGpuTiming { rows: 512, milliseconds: 10.0 },
        ChunkGpuTiming { rows: 1024, milliseconds: 20.0 },
    ];
    let breaker = Breaker::new(&gpu, 6.0).unwrap();
    assert!((breaker.alone(1024, 2, false).unwrap() - 40.0).abs() < 1e-9);
    assert!((breaker.alone(1024, 2, true).unwrap() - 52.0).abs() < 1e-9);
    assert!(breaker.judge(1024, 2, false, 39.9).is_none());
    assert!(breaker.judge(1024, 2, false, 40.0).is_some());
    assert!(Breaker::disabled().alone(1024, 1, false).is_none());

    let mut pause = Pause::new(300.0);
    assert_eq!(pause.finished(10.0, true, false), PauseVerdict::Kept);
    assert_eq!(pause.finished(20.0, true, true), PauseVerdict::Paused);
    assert!(pause.paused());
    // While paused, non-split commands do not stop.
    assert_eq!(pause.finished(100.0, false, true), PauseVerdict::Kept);
    // Past pause, probe succeeds -> clears probing so a later loss pauses again.
    assert_eq!(pause.finished(321.0, true, false), PauseVerdict::Kept);
    assert_eq!(pause.finished(400.0, true, true), PauseVerdict::Paused);
    // Past second pause, probe fails -> Stopped.
    assert_eq!(pause.finished(701.0, true, true), PauseVerdict::Stopped);

    assert_eq!(late(0.9, 0.05, 0.8), None);
    assert_eq!(late(1.5, 0.2, 0.8), None);
    assert_eq!(late(2.0, 0.1, 1.0), Some(Late::NeuralEngine));
    assert_eq!(late(2.0, 0.1, 0.2), Some(Late::Gpu));

    assert!(shared(100.0, 10.0, 30.0));
    assert!(!shared(99.0, 10.0, 30.0));
}

#[test]
fn channel_slice_swiglu_sum_matches_full_f32_reference() {
    let m = 5;
    let hidden = 16;
    let ff = 96;
    let x: Vec<f32> =
        (0..m * hidden).map(|i| ((i as f32) * 0.11 - 0.7).sin()).collect();
    let gate: Vec<f32> =
        (0..ff * hidden).map(|i| ((i as f32) * 0.07 + 0.2).cos() * 0.3).collect();
    let up: Vec<f32> =
        (0..ff * hidden).map(|i| ((i as f32) * 0.13 - 0.5).sin() * 0.3).collect();
    let down: Vec<f32> =
        (0..hidden * ff).map(|i| ((i as f32) * 0.09 + 0.4).sin() * 0.25).collect();

    let y_full = swiglu_ffn_f32(&x, m, hidden, ff, &gate, &up, &down);
    for i_ane in [32usize, 64] {
        let i_gpu = ff - i_ane;
        let (ga, ua, da) =
            slice_f32_channel_range(&gate, &up, &down, hidden, ff, 0, i_ane).unwrap();
        let (gg, ug, dg) =
            slice_f32_channel_range(&gate, &up, &down, hidden, ff, i_ane, i_gpu)
                .unwrap();
        let y_ane = swiglu_ffn_f32(&x, m, hidden, i_ane, &ga, &ua, &da);
        let y_gpu = swiglu_ffn_f32(&x, m, hidden, i_gpu, &gg, &ug, &dg);
        for (idx, (&full, (&a, &g))) in
            y_full.iter().zip(y_ane.iter().zip(&y_gpu)).enumerate()
        {
            let sum = a + g;
            assert!(
                (full - sum).abs() < 1e-5,
                "split {i_ane}/{i_gpu} mismatch at {idx}: full={full} ane+gpu={sum}"
            );
        }
    }
}

#[test]
fn slice_quant_cols_preserves_exact_blocks() {
    let rows = 6;
    for &(ty, total_cols, col_start, col_len) in &[
        (GgmlType::F32, 16usize, 4usize, 12usize),
        (GgmlType::Q4_0, 128, 32, 96),
        (GgmlType::Q8_0, 128, 64, 64),
        (GgmlType::Q4K, 512, 256, 256),
    ] {
        let full_rb = ty.row_bytes(total_cols).unwrap();
        let src: Vec<u8> =
            (0..rows * full_rb).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let left = slice_quant_cols(&src, ty, rows, total_cols, 0, col_start).unwrap();
        let right =
            slice_quant_cols(&src, ty, rows, total_cols, col_start, col_len).unwrap();
        assert_eq!(left.len(), rows * ty.row_bytes(col_start).unwrap());
        assert_eq!(right.len(), rows * ty.row_bytes(col_len).unwrap());
        let l_rb = ty.row_bytes(col_start).unwrap();
        let r_rb = ty.row_bytes(col_len).unwrap();
        for r in 0..rows {
            let mut stitched = Vec::with_capacity(full_rb);
            stitched.extend_from_slice(&left[r * l_rb..(r + 1) * l_rb]);
            stitched.extend_from_slice(&right[r * r_rb..(r + 1) * r_rb]);
            assert_eq!(&stitched[..], &src[r * full_rb..(r + 1) * full_rb]);
        }
    }

    // Unaligned column slice rejected cleanly.
    let raw = vec![0u8; 4 * GgmlType::Q4K.row_bytes(512).unwrap()];
    assert!(slice_quant_cols(&raw, GgmlType::Q4K, 4, 512, 128, 384).is_err());
}

#[test]
fn partial_channel_swiglu_compiles_valid_hwx() {
    let m = 32;
    let hidden = 64;
    let ff = 128;
    let gate: Vec<f32> =
        (0..ff * hidden).map(|i| ((i as f32) * 0.03).sin() * 0.1).collect();
    let up: Vec<f32> =
        (0..ff * hidden).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();
    let down: Vec<f32> =
        (0..hidden * ff).map(|i| ((i as f32) * 0.07).sin() * 0.1).collect();

    for i_ane in [64usize, 96] {
        let (ga, ua, da) =
            slice_f32_channel_range(&gate, &up, &down, hidden, ff, 0, i_ane).unwrap();
        for quant in [AneQuant::Int4, AneQuant::Int8, AneQuant::Fp16] {
            let hwx = compile_swiglu_ffn_weights(
                DRM_ANE_CHIP_H16,
                quant,
                m,
                hidden,
                i_ane,
                &ga,
                &ua,
                &da,
            )
            .unwrap_or_else(|e| {
                panic!("partial compile failed (i_ane={i_ane}, quant={quant:?}): {e:#}")
            });
            let sections = build_sections_from_hwx(&hwx).unwrap();
            assert!(
                !sections.procedure.is_empty() && !sections.operation.is_empty(),
                "empty HWX sections for i_ane={i_ane} quant={quant:?}"
            );
        }
    }
}
