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

fn sample_key() -> AneChannelCacheKey {
    AneChannelCacheKey {
        vk_fingerprint: "vk-test-m4-v1".to_owned(),
        ane_driver_name: "ane".to_owned(),
        ane_driver_desc: "Apple Neural Engine".to_owned(),
        ane_drm_major: 1,
        ane_drm_minor: 3,
        ane_abi_version: 3,
        ane_chip_family: DRM_ANE_CHIP_H16,
        ane_cap_flags: 0x3,
        dmabuf_sync: true,
        no_subgraph: false,
        chunk_m: 512,
        ane_quant: "int4".to_owned(),
        hidden: 2560,
        ff: 9216,
        split_unit: 512,
        gate_ty: "Q4K".to_owned(),
        up_ty: "Q4K".to_owned(),
        down_ty: "Q4K".to_owned(),
        env_tuning: Vec::new(),
    }
}

fn ms_samples(ms: f64) -> [u64; PROBE_SAMPLES] {
    let ns = (ms * 1e6).round() as u64;
    [ns; PROBE_SAMPLES]
}

fn synthetic_samples(
    units: u32,
    gpu_alone_ms: f64,
    g_fn: impl Fn(f64) -> f64,
    a_fn: impl Fn(f64) -> f64,
    u_true: f64,
) -> ChannelCalibrationSamples {
    let (low_u, high_u) = probe_unit_pair(units).unwrap();
    let make_pt = |ane_units: u32| {
        let s = f64::from(ane_units) / f64::from(units);
        let g = g_fn(s);
        let a = a_fn(s);
        let split = a.max(g + u_true * a);
        ChannelPointSamples {
            ane_units,
            gpu_ns: ms_samples(g),
            ane_ns: ms_samples(a),
            split_ns: ms_samples(split),
        }
    };
    ChannelCalibrationSamples {
        version: CHANNEL_CALIBRATION_VERSION,
        key: sample_key(),
        units,
        gpu_alone_ns: ms_samples(gpu_alone_ms),
        low: make_pt(low_u),
        high: make_pt(high_u),
        refine: Vec::new(),
    }
}

#[test]
fn measured_two_point_fit_gpu_bound_ane_bound_and_contention_heavy() {
    // 1. GPU-bound device (M4 Air profile: fast ANE, slower 10-core GPU, so
    //    even at high_share=0.78 GPU still dominates). Measuring isolated ANE
    //    times recovers exact A(s), G(s), and contention u without misattributing
    //    high.split to ANE.
    let gpu_bound =
        synthetic_samples(18, 6.0, |s| 6.0 - 5.7 * s, |s| 0.20 + 1.10 * s, 0.20);
    let fit_gb = fit_measured(&gpu_bound).unwrap();
    assert!((fit_gb.model.gpu.at0 - 6.0).abs() < 1e-3);
    assert!((fit_gb.model.gpu.slope + 5.7).abs() < 1e-3);
    assert!((fit_gb.model.ane.at0 - 0.20).abs() < 1e-3);
    assert!((fit_gb.model.ane.slope - 1.10).abs() < 1e-3);
    assert!((fit_gb.model.u - 0.20).abs() < 1e-3);
    let (i_ane_gb, i_gpu_gb) = split_channels_for_share(
        9216,
        SplitPolicy::Auto,
        512,
        DEFAULT_AUTO_ANE_SHARE,
        Some(&fit_gb.model),
        Some(fit_gb.gpu_alone_ms),
    );
    assert_eq!(i_ane_gb + i_gpu_gb, 9216);
    assert_eq!(i_ane_gb % 512, 0);
    // Crossover is near s = 0.888 (~16/18 units = 8192).
    assert!(
        (15 * 512..=17 * 512).contains(&i_ane_gb),
        "expected high ANE allocation on GPU-bound device, got {i_ane_gb}/9216"
    );

    // 2. ANE-bound device (fast GPU, slower ANE): crossover lies below 0.5 and
    //    calibrated split shifts most channels back onto the GPU.
    let ane_bound =
        synthetic_samples(24, 2.0, |s| 2.0 - 1.8 * s, |s| 0.15 + 3.6 * s, 0.10);
    let fit_ab = fit_measured(&ane_bound).unwrap();
    let (i_ane_ab, i_gpu_ab) = split_channels_for_share(
        12288,
        SplitPolicy::Auto,
        512,
        DEFAULT_AUTO_ANE_SHARE,
        Some(&fit_ab.model),
        Some(fit_ab.gpu_alone_ms),
    );
    assert_eq!(i_ane_ab + i_gpu_ab, 12288);
    assert_eq!(i_ane_ab % 512, 0);
    assert!(
        i_ane_ab > 0 && i_ane_ab < 12288 / 2,
        "expected <50% ANE share on ANE-bound device, got {i_ane_ab}/12288"
    );

    // 3. Extremely slow ANE (neither split nor full ANE beats GPU by >=5%):
    //    calibration selects GPU-only (0, ff).
    let ane_too_slow =
        synthetic_samples(18, 2.0, |s| 2.0 - 1.5 * s, |s| 0.5 + 30.0 * s, 0.2);
    let fit_slow = fit_measured(&ane_too_slow).unwrap();
    assert_eq!(
        split_channels_for_share(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit_slow.model),
            Some(fit_slow.gpu_alone_ms),
        ),
        (0, 9216)
    );

    // 4. Contention-heavy device: strong bandwidth contention u=0.80 pushes
    //    the split higher than the contention-free optimum; if GPU launch
    //    overhead + contention makes every split slower than full ANE while
    //    full ANE still beats GPU-alone, full ANE (ff, 0) wins cleanly.
    let low_u_s =
        synthetic_samples(24, 10.0, |s| 10.0 - 9.5 * s, |s| 0.2 + 10.0 * s, 0.05);
    let high_u_s =
        synthetic_samples(24, 10.0, |s| 10.0 - 9.5 * s, |s| 0.2 + 10.0 * s, 0.75);
    let fit_low_u = fit_measured(&low_u_s).unwrap();
    let fit_high_u = fit_measured(&high_u_s).unwrap();
    assert!((fit_low_u.model.u - 0.05).abs() < 1e-3);
    assert!((fit_high_u.model.u - 0.75).abs() < 1e-3);
    let (ane_low_u, _) = split_channels_for_share(
        12288,
        SplitPolicy::Auto,
        512,
        DEFAULT_AUTO_ANE_SHARE,
        Some(&fit_low_u.model),
        Some(fit_low_u.gpu_alone_ms),
    );
    let (ane_high_u, _) = split_channels_for_share(
        12288,
        SplitPolicy::Auto,
        512,
        DEFAULT_AUTO_ANE_SHARE,
        Some(&fit_high_u.model),
        Some(fit_high_u.gpu_alone_ms),
    );
    assert!(
        ane_high_u > ane_low_u,
        "higher bandwidth contention should shift share higher ({ane_high_u} vs {ane_low_u})"
    );

    // Full ANE beats every partial split when fixed GPU slice overhead +
    // contention exceeds A(1.0) = 1.3 ms while GPU-alone is 6.0 ms.
    let full_ane_wins = synthetic_samples(
        18,
        6.0,
        |s| 6.0 - 4.8 * s, // G(1.0) = 1.2 ms fixed overhead + u*A > 1.3 ms
        |s| 0.2 + 1.1 * s, // A(1.0) = 1.3 ms
        0.80,
    );
    let fit_full = fit_measured(&full_ane_wins).unwrap();
    assert_eq!(
        split_channels_for_share(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit_full.model),
            Some(fit_full.gpu_alone_ms),
        ),
        (9216, 0)
    );
}

#[test]
fn measured_fit_rejects_noisy_inverted_and_corrupt_samples() {
    let base = synthetic_samples(18, 6.0, |s| 6.0 - 5.5 * s, |s| 0.2 + 1.2 * s, 0.2);
    assert!(fit_measured(&base).is_ok());

    // Single extreme outlier in 5 samples is tolerated (trimmed inner 3 tight).
    let mut one_spike = base.clone();
    one_spike.low.gpu_ns[4] = one_spike.low.gpu_ns[0] * 3;
    assert!(fit_measured(&one_spike).is_ok());

    // Sustained jitter (inner spread > MAX_SAMPLE_SPREAD) is rejected.
    let mut noisy = base.clone();
    noisy.low.split_ns = [1_000_000, 1_100_000, 2_000_000, 2_800_000, 3_000_000];
    assert!(fit_measured(&noisy).is_err());

    // Zero or absurdly huge sample rejected.
    let mut zero_s = base.clone();
    zero_s.gpu_alone_ns[2] = 0;
    assert!(fit_measured(&zero_s).is_err());

    // Inverted GPU scaling (higher ANE share -> slower GPU) rejected.
    let mut inv_gpu = base.clone();
    inv_gpu.high.gpu_ns = ms_samples(4.5);
    inv_gpu.low.gpu_ns = ms_samples(3.0);
    assert!(fit_measured(&inv_gpu).is_err());

    // Inverted ANE scaling (higher ANE share -> faster ANE) rejected.
    let mut inv_ane = base.clone();
    inv_ane.low.ane_ns = ms_samples(1.5);
    inv_ane.high.ane_ns = ms_samples(1.0);
    assert!(fit_measured(&inv_ane).is_err());

    // Low GPU slice far slower than GPU-alone rejected.
    let mut bad_alone = base.clone();
    bad_alone.gpu_alone_ns = ms_samples(1.0);
    assert!(fit_measured(&bad_alone).is_err());

    // Impossible concurrent split (much faster than max(gpu, ane)) rejected.
    let mut bad_split = base.clone();
    bad_split.low.split_ns = ms_samples(0.5);
    assert!(fit_measured(&bad_split).is_err());

    // Wrong schema version rejected.
    let mut bad_ver = base.clone();
    bad_ver.version = CHANNEL_CALIBRATION_VERSION + 1;
    assert!(fit_measured(&bad_ver).is_err());

    // Invalid unit ordering rejected.
    let mut bad_units = base;
    bad_units.low.ane_units = bad_units.high.ane_units;
    assert!(fit_measured(&bad_units).is_err());
}

#[test]
fn cache_key_invalidates_on_shape_quant_device_and_driver_changes() {
    let base = sample_key();
    let base_stem = base.cache_filename_stem();
    assert_eq!(base_stem, base.clone().cache_filename_stem());
    assert!(base_stem.starts_with("ane-ffn-channel-v1-"));

    let mut variants: Vec<(&str, AneChannelCacheKey)> = Vec::new();
    let mut add = |label: &'static str, f: fn(&mut AneChannelCacheKey)| {
        let mut k = base.clone();
        f(&mut k);
        variants.push((label, k));
    };

    add("hidden", |k| k.hidden = 4096);
    add("ff", |k| k.ff = 12288);
    add("split_unit", |k| k.split_unit = 256);
    add("chunk_m", |k| k.chunk_m = 256);
    add("ane_quant", |k| k.ane_quant = "int8".to_owned());
    add("gate_ty", |k| k.gate_ty = "Q8_0".to_owned());
    add("up_ty", |k| k.up_ty = "Q6K".to_owned());
    add("down_ty", |k| k.down_ty = "Q6K".to_owned());
    add("vk_fingerprint", |k| k.vk_fingerprint = "vk-test-m4-v2".to_owned());
    add("ane_drm_minor", |k| k.ane_drm_minor = 4);
    add("ane_chip_family", |k| k.ane_chip_family = DRM_ANE_CHIP_H17);
    add("ane_cap_flags", |k| k.ane_cap_flags = 0x7);
    add("env_tuning_qg_m8_f16", |k| {
        k.env_tuning = vec![("LILY_QG_M8_F16".to_owned(), "1".to_owned())]
    });
    add("env_tuning_m8_pingpong", |k| {
        k.env_tuning = vec![("LILY_M8_PINGPONG".to_owned(), "0".to_owned())]
    });
    add("env_tuning_bf16_gemm", |k| {
        k.env_tuning = vec![("LILY_BF16_GEMM".to_owned(), "1".to_owned())]
    });

    for (label, k) in variants {
        assert_ne!(
            k.cache_filename_stem(),
            base_stem,
            "cache key failed to invalidate on {label} change"
        );
    }

    // Raw JSON persistence round-trip yields identical fit & channel split.
    let samples =
        synthetic_samples(18, 6.0, |s| 6.0 - 5.7 * s, |s| 0.2 + 1.1 * s, 0.20);
    let json = serde_json::to_vec(&samples).unwrap();
    let restored: ChannelCalibrationSamples = serde_json::from_slice(&json).unwrap();
    assert_eq!(restored, samples);
    assert_eq!(fit_measured(&restored).unwrap(), fit_measured(&samples).unwrap());
}

#[test]
fn explicit_user_policies_bypass_calibration_and_override_model() {
    assert!(policy_allows_calibration(SplitPolicy::Auto));
    assert!(!policy_allows_calibration(SplitPolicy::FullAne));
    assert!(!policy_allows_calibration(SplitPolicy::GpuOnly));
    assert!(!policy_allows_calibration(SplitPolicy::Explicit(0.5)));

    assert!(is_explicit_calibrate_env(Some("calibrate"), None));
    assert!(is_explicit_calibrate_env(None, Some("CALIBRATE")));
    assert!(!is_explicit_calibrate_env(Some("0.5"), Some("calibrate")));
    assert!(!is_explicit_calibrate_env(Some("auto"), None));
    assert!(!is_explicit_calibrate_env(None, None));

    // Even when a measured model is supplied, explicit user policies ignore it.
    let samples =
        synthetic_samples(18, 6.0, |s| 6.0 - 5.7 * s, |s| 0.2 + 1.1 * s, 0.20);
    let fit = fit_measured(&samples).unwrap();
    assert_eq!(
        split_channels_for_share(
            9216,
            SplitPolicy::Explicit(0.5),
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit.model),
            Some(fit.gpu_alone_ms),
        ),
        (9 * 512, 9 * 512)
    );
    assert_eq!(
        split_channels_for_share(
            9216,
            SplitPolicy::FullAne,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit.model),
            Some(fit.gpu_alone_ms),
        ),
        (9216, 0)
    );
    assert_eq!(
        split_channels_for_share(
            9216,
            SplitPolicy::GpuOnly,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit.model),
            Some(fit.gpu_alone_ms),
        ),
        (0, 9216)
    );
}

#[test]
fn probe_unit_pair_and_channel_alignment_bounds() {
    assert_eq!(probe_unit_pair(0), None);
    assert_eq!(probe_unit_pair(1), None);
    assert_eq!(probe_unit_pair(2), None);
    for units in 3u32..=64 {
        let (low, high) = probe_unit_pair(units).unwrap();
        assert!(
            low >= 1 && low < high && high < units,
            "units={units}: ({low}, {high})"
        );
        assert!(low <= high.div_ceil(2), "units={units}: low={low} > ceil({high}/2)");
    }
    // Concrete Qwen3.5 dense shapes: 4B (18 units), 9B (24 units), 27B (34 units).
    assert_eq!(probe_unit_pair(18), Some((7, 14)));
    assert_eq!(probe_unit_pair(24), Some((10, 19)));
    assert_eq!(probe_unit_pair(34), Some((14, 27)));

    // Staged handoff consumes only matching key, tracks attempted keys to avoid
    // redundant re-probing, and clears on mismatch.
    let key_a = sample_key();
    let mut key_b = sample_key();
    key_b.ff = 12288;
    let samples =
        synthetic_samples(18, 6.0, |s| 6.0 - 5.7 * s, |s| 0.2 + 1.1 * s, 0.20);
    stage_channel_calibration(samples.clone());
    assert_eq!(take_staged_channel_calibration(&key_b), StagedChannelCalibration::None);
    // Mismatch also cleared the slot so a later lookup returns None.
    assert_eq!(take_staged_channel_calibration(&key_a), StagedChannelCalibration::None);
    stage_channel_calibration(samples.clone());
    assert_eq!(
        take_staged_channel_calibration(&key_a),
        StagedChannelCalibration::Ready(Box::new(samples))
    );
    assert_eq!(take_staged_channel_calibration(&key_a), StagedChannelCalibration::None);
    mark_channel_calibration_attempted(key_a.clone());
    assert_eq!(
        take_staged_channel_calibration(&key_a),
        StagedChannelCalibration::AlreadyAttempted
    );
    assert_eq!(take_staged_channel_calibration(&key_a), StagedChannelCalibration::None);
    mark_channel_calibration_attempted(key_a.clone());
    assert_eq!(take_staged_channel_calibration(&key_b), StagedChannelCalibration::None);
}

#[test]
fn refinement_catches_ane_tiling_cliff_and_breaks_ties_toward_smaller_share() {
    // Reproduce M4 Air Qwen3.5-4B (2560x9216, units=18, unit=512) two-point
    // observations: linear extrapolation predicts 16/18 (8192), while direct
    // refinement reveals an ANE tiling cliff at 16/18 vs 15/18 (7680).
    let mut samples = ChannelCalibrationSamples {
        version: CHANNEL_CALIBRATION_VERSION,
        key: sample_key(),
        units: 18,
        gpu_alone_ns: ms_samples(32.82),
        low: ChannelPointSamples {
            ane_units: 7,
            gpu_ns: ms_samples(19.66),
            ane_ns: ms_samples(3.11),
            split_ns: ms_samples(20.05),
        },
        high: ChannelPointSamples {
            ane_units: 14,
            gpu_ns: ms_samples(7.36),
            ane_ns: ms_samples(5.37),
            split_ns: ms_samples(7.62),
        },
        refine: Vec::new(),
    };
    let initial = fit_measured(&samples).unwrap();
    let cands = refinement_units(&initial, 18, 7, 14);
    assert_eq!(cands, vec![16, 15]);

    // Case 1: ANE hits a tiling cliff at 16/18 (6.65 ms vs 5.95 ms at 15/18).
    samples.refine = vec![
        ChannelPointSamples {
            ane_units: 16,
            gpu_ns: ms_samples(4.10),
            ane_ns: ms_samples(6.60),
            split_ns: ms_samples(6.65),
        },
        ChannelPointSamples {
            ane_units: 15,
            gpu_ns: ms_samples(5.55),
            ane_ns: ms_samples(5.68),
            split_ns: ms_samples(5.95),
        },
    ];
    let refined = fit_measured(&samples).unwrap();
    assert_eq!(refined.verified, VerifiedSplit::Split { units: 15, split_ms: 5.95 });
    assert_eq!(
        choose_measured_channels(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&refined),
        ),
        (15 * 512, 3 * 512)
    );
    // Explicit user policy still overrides refined calibration.
    assert_eq!(
        choose_measured_channels(
            9216,
            SplitPolicy::Explicit(0.5),
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&refined),
        ),
        (9 * 512, 9 * 512)
    );

    // Case 2: Within CHUNK_NOISE (2%) tie, prefer smaller ANE share (15 over 16).
    samples.refine[0].ane_ns = ms_samples(5.85);
    samples.refine[0].split_ns = ms_samples(5.90);
    samples.refine[1].split_ns = ms_samples(5.95);
    let tied = fit_measured(&samples).unwrap();
    assert_eq!(tied.verified, VerifiedSplit::Split { units: 15, split_ms: 5.95 });

    // Case 3: When 16/18 is decisively faster (> CHUNK_NOISE) than 15/18, pick 16.
    samples.refine[0].split_ns = ms_samples(5.40);
    samples.refine[1].split_ns = ms_samples(6.10);
    let faster16 = fit_measured(&samples).unwrap();
    assert_eq!(faster16.verified, VerifiedSplit::Split { units: 16, split_ms: 5.40 });
    assert_eq!(
        choose_measured_channels(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&faster16),
        ),
        (16 * 512, 2 * 512)
    );

    // Raw JSON round-trip preserves `refine` and produces identical selection.
    let json = serde_json::to_vec(&samples).unwrap();
    let roundtrip: ChannelCalibrationSamples = serde_json::from_slice(&json).unwrap();
    assert_eq!(fit_measured(&roundtrip).unwrap(), faster16);

    // Bracket check: when two-point extrapolation overshoots a cliff (17/18
    // slower than 16/18, and 15/18 is unprobed), `next_bracket_unit` steps down
    // to 15/18; once 15/18 is bracketed by 14/18 and 16/18, returns None.
    let mut unbracketed = ChannelCalibrationSamples {
        version: CHANNEL_CALIBRATION_VERSION,
        key: sample_key(),
        units: 18,
        gpu_alone_ns: ms_samples(32.80),
        low: ChannelPointSamples {
            ane_units: 7,
            gpu_ns: ms_samples(19.66),
            ane_ns: ms_samples(3.15),
            split_ns: ms_samples(20.06),
        },
        high: ChannelPointSamples {
            ane_units: 14,
            gpu_ns: ms_samples(7.36),
            ane_ns: ms_samples(4.61),
            split_ns: ms_samples(7.62),
        },
        refine: vec![
            ChannelPointSamples {
                ane_units: 17,
                gpu_ns: ms_samples(2.13),
                ane_ns: ms_samples(6.98),
                split_ns: ms_samples(6.89),
            },
            ChannelPointSamples {
                ane_units: 16,
                gpu_ns: ms_samples(3.87),
                ane_ns: ms_samples(6.34),
                split_ns: ms_samples(6.51),
            },
        ],
    };
    assert_eq!(next_bracket_unit(&unbracketed), Some(15));
    unbracketed.refine.push(ChannelPointSamples {
        ane_units: 15,
        gpu_ns: ms_samples(5.55),
        ane_ns: ms_samples(4.95),
        split_ns: ms_samples(5.85),
    });
    assert_eq!(next_bracket_unit(&unbracketed), None);
    let bracketed_fit = fit_measured(&unbracketed).unwrap();
    assert_eq!(
        bracketed_fit.verified,
        VerifiedSplit::Split { units: 15, split_ms: 5.85 }
    );
    assert_eq!(
        choose_measured_channels(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&bracketed_fit),
        ),
        (15 * 512, 3 * 512)
    );
}

#[test]
fn verified_no_split_beats_gpu_refutes_linear_model_and_point_validation_works() {
    // Two-point linear model predicts a winning split near 12/18 (~8.2 ms < 9.5 ms),
    // but direct refinement shows actual splits are all >= 9.8 ms (> 0.95 * 10.0 ms).
    // `NoSplitBeatsGpu` must NOT fall back to the refuted linear model!
    let mut refuted = ChannelCalibrationSamples {
        version: CHANNEL_CALIBRATION_VERSION,
        key: sample_key(),
        units: 18,
        gpu_alone_ns: ms_samples(10.0),
        low: ChannelPointSamples {
            ane_units: 7,
            gpu_ns: ms_samples(6.8),
            ane_ns: ms_samples(5.2),
            split_ns: ms_samples(9.9),
        },
        high: ChannelPointSamples {
            ane_units: 14,
            gpu_ns: ms_samples(2.5),
            ane_ns: ms_samples(9.8),
            split_ns: ms_samples(9.9),
        },
        refine: vec![ChannelPointSamples {
            ane_units: 11,
            gpu_ns: ms_samples(4.4),
            ane_ns: ms_samples(10.5),
            split_ns: ms_samples(10.5),
        }],
    };
    let fit_gpu = fit_measured(&refuted).unwrap();
    assert_eq!(fit_gpu.verified, VerifiedSplit::NoSplitBeatsGpu);
    // Neither any split nor full ANE beats GPU-alone (10.0 ms) -> GPU-only (0, ff).
    assert_eq!(
        choose_measured_channels(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit_gpu),
        ),
        (0, 9216)
    );

    // When direct refinement shows splits lose due to contention, yet full ANE
    // (A(1.0) <= 0.95 * gpu_alone and >= max_measured_ane_ms) beats GPU-alone,
    // `NoSplitBeatsGpu` selects full ANE (ff, 0).
    refuted.low.ane_ns = ms_samples(3.0);
    refuted.high.ane_ns = ms_samples(5.5);
    refuted.refine = vec![ChannelPointSamples {
        ane_units: 15,
        gpu_ns: ms_samples(2.0),
        ane_ns: ms_samples(6.0),
        split_ns: ms_samples(9.8),
    }];
    let fit_full = fit_measured(&refuted).unwrap();
    assert_eq!(fit_full.verified, VerifiedSplit::NoSplitBeatsGpu);
    assert_eq!(
        choose_measured_channels(
            9216,
            SplitPolicy::Auto,
            512,
            DEFAULT_AUTO_ANE_SHARE,
            Some(&fit_full),
        ),
        (9216, 0)
    );

    // `validate_channel_point` rejects noisy / out-of-range optional refinement
    // points so probe_point can drop a noisy optional point without invalidating
    // the valid two-point fit, while `fit_measured` still rejects corrupt disk data.
    let noisy_pt = ChannelPointSamples {
        ane_units: 15,
        gpu_ns: ms_samples(5.0),
        ane_ns: ms_samples(5.0),
        split_ns: [1_000_000, 2_000_000, 5_000_000, 9_000_000, 10_000_000],
    };
    assert!(validate_channel_point(&noisy_pt, 18).is_err());
    let oob_pt = ChannelPointSamples {
        ane_units: 18,
        gpu_ns: ms_samples(5.0),
        ane_ns: ms_samples(5.0),
        split_ns: ms_samples(5.0),
    };
    assert!(validate_channel_point(&oob_pt, 18).is_err());
    let mut corrupt = refuted.clone();
    corrupt.refine = vec![noisy_pt];
    assert!(fit_measured(&corrupt).is_err());
    // Dropping the noisy optional point preserves the valid two-point fit.
    corrupt.refine.clear();
    let fallback_fit = fit_measured(&corrupt).unwrap();
    assert_eq!(fallback_fit.verified, VerifiedSplit::Unverified);
}
