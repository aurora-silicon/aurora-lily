use super::*;
use crate::ane_ffn::calibration::{SplitPolicy, token_split_ane_rows};

#[test]
fn plan_dense_ffn_ane_dispatch_routes_channel_token_and_fallbacks() {
    // Channel-split wins whenever i_gpu > 0 and its GPU slice/scratch are ready.
    assert_eq!(
        plan_dense_ffn_ane_dispatch(1536, true, 512, 384, true),
        DenseFfnAneDispatch::ChannelSplit
    );

    // Non-channel-split (i_gpu == 0) with 0 < split < m and supported GPU tail
    // routes through simultaneous ANE+GPU token-split.
    let split = token_split_ane_rows(true, SplitPolicy::Auto, 0.75, 512, 32, 128, 512);
    assert_eq!(split, 384);
    assert_eq!(
        plan_dense_ffn_ane_dispatch(0, false, 512, split, true),
        DenseFfnAneDispatch::TokenSplit { ane_rows: 384 }
    );

    // Explicit split share (e.g. LILY_ANE_GPU_SPLIT=0.84) routes through token-split.
    let split_84 = token_split_ane_rows(
        true,
        SplitPolicy::Explicit(0.84),
        0.75,
        512,
        32,
        128,
        512,
    );
    assert_eq!(split_84, 416);
    assert_eq!(
        plan_dense_ffn_ane_dispatch(0, false, 512, split_84, true),
        DenseFfnAneDispatch::TokenSplit { ane_rows: 416 }
    );

    // GPU-only policy (split == 0) routes through TokenSplit { ane_rows: 0 }.
    let split_gpu =
        token_split_ane_rows(true, SplitPolicy::GpuOnly, 0.75, 512, 32, 128, 512);
    assert_eq!(split_gpu, 0);
    assert_eq!(
        plan_dense_ffn_ane_dispatch(0, false, 512, split_gpu, true),
        DenseFfnAneDispatch::TokenSplit { ane_rows: 0 }
    );

    // Small m (< 128), FullAne (1.0), and !dmabuf_sync all return split == m -> FullAne.
    for (dmabuf, policy, m) in [
        (true, SplitPolicy::Auto, 64),
        (true, SplitPolicy::FullAne, 512),
        (false, SplitPolicy::Auto, 512),
    ] {
        let s = token_split_ane_rows(dmabuf, policy, 0.75, 512, 32, 128, m);
        assert_eq!(s, m);
        assert_eq!(
            plan_dense_ffn_ane_dispatch(0, false, m, s, true),
            DenseFfnAneDispatch::FullAne
        );
    }

    // Unsafe/unsupported GPU tail falls back cleanly to FullAne.
    assert_eq!(
        plan_dense_ffn_ane_dispatch(0, false, 512, 384, false),
        DenseFfnAneDispatch::FullAne
    );
}

#[test]
fn match_dense_ffn_at_extracts_fused_and_unfused_weights_and_names() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let make_qw = |rows: usize, cols: usize| -> QWeight {
        let raw = vec![0u8; rows * cols * 2];
        QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, cols, rows).unwrap()
    };

    // 1. 3-op fused form with swapped (up, gate) order.
    let fused_ops = vec![
        LoadedOp::FusedLinear {
            input: "norm_x".to_string(),
            outputs: vec![("up_act".to_string(), 64), ("gate_act".to_string(), 64)],
            weight: LinearWeights::Gguf(GgufLinear {
                parts: vec![make_qw(64, 32), make_qw(64, 32)],
            }),
            total_out: 128,
        },
        LoadedOp::SiluMul {
            gate: "gate_act".to_string(),
            up: "up_act".to_string(),
            output: "swiglu_out".to_string(),
        },
        LoadedOp::Linear {
            input: "swiglu_out".to_string(),
            output: "ffn_out".to_string(),
            weight: LinearWeights::Gguf(GgufLinear { parts: vec![make_qw(32, 64)] }),
            bias: None,
        },
    ];
    let m3 = match_dense_ffn_at(&fused_ops, 0).expect("3-op dense FFN must match");
    assert_eq!(m3.inp_name, "norm_x");
    assert_eq!(m3.gate_name, "gate_act");
    assert_eq!(m3.up_name, "up_act");
    assert_eq!(m3.act_name, "swiglu_out");
    assert_eq!(m3.out_name, "ffn_out");
    assert_eq!(m3.ops_consumed, 3);
    assert!(find_dense_ffn_qweights(&fused_ops).is_some());

    let inp_bf = Tensor::zeros(&ctx, &[128, 32], DType::BF16).unwrap();
    assert!(dense_ffn_token_split_gpu_ok(&ctx, &m3, &inp_bf, 128, 1 << 20, 1 << 16));
    assert!(!dense_ffn_token_split_gpu_ok(&ctx, &m3, &inp_bf, 0, 1 << 20, 1 << 16));

    // 2. 4-op unfused form.
    let unfused_ops = vec![
        LoadedOp::Linear {
            input: "h_in".to_string(),
            output: "g_buf".to_string(),
            weight: LinearWeights::Gguf(GgufLinear { parts: vec![make_qw(64, 32)] }),
            bias: None,
        },
        LoadedOp::Linear {
            input: "h_in".to_string(),
            output: "u_buf".to_string(),
            weight: LinearWeights::Gguf(GgufLinear { parts: vec![make_qw(64, 32)] }),
            bias: None,
        },
        LoadedOp::SiluMul {
            gate: "g_buf".to_string(),
            up: "u_buf".to_string(),
            output: "act_buf".to_string(),
        },
        LoadedOp::Linear {
            input: "act_buf".to_string(),
            output: "h_out".to_string(),
            weight: LinearWeights::Gguf(GgufLinear { parts: vec![make_qw(32, 64)] }),
            bias: None,
        },
    ];
    let m4 = match_dense_ffn_at(&unfused_ops, 0).expect("4-op dense FFN must match");
    assert_eq!(m4.inp_name, "h_in");
    assert_eq!(m4.gate_name, "g_buf");
    assert_eq!(m4.up_name, "u_buf");
    assert_eq!(m4.act_name, "act_buf");
    assert_eq!(m4.out_name, "h_out");
    assert_eq!(m4.ops_consumed, 4);
    assert!(find_dense_ffn_qweights(&unfused_ops).is_some());
}

#[test]
fn runner_ane_token_split_silicon_parity() {
    use crate::ane::{DRM_ANE_ABI_V3, probe_devices};
    use crate::ane_ffn::projection::ProjectionOutput;
    use crate::ane_ffn::{
        AneLinear, AneQuant, DEFAULT_PENDING_RING, PendingRing,
        compile_swiglu_ffn_weights,
    };

    let Ok(devs) = probe_devices() else {
        return;
    };
    let Some(dev) = devs.into_iter().find(|d| {
        d.abi_version == DRM_ANE_ABI_V3
            && d.supports_h16_dmabuf_sync()
            && d.wedged != Some(true)
    }) else {
        return;
    };
    let Ok(ctx) = MetalContext::new() else {
        return;
    };

    let (m, h, ff, split) = (256usize, 64usize, 128usize, 192usize);
    let x_f32: Vec<f32> = (0..m * h)
        .map(|i| (((i.wrapping_mul(17) ^ (i >> 3)) % 200) as f32 - 100.0) * 0.015)
        .collect();
    let gate_f32: Vec<f32> = (0..ff * h)
        .map(|i| (((i.wrapping_mul(29) ^ (i >> 4)) % 200) as f32 - 100.0) * 0.008)
        .collect();
    let up_f32: Vec<f32> = (0..ff * h)
        .map(|i| (((i.wrapping_mul(37) ^ (i >> 5)) % 200) as f32 - 100.0) * 0.008)
        .collect();
    let down_f32: Vec<f32> = (0..h * ff)
        .map(|i| (((i.wrapping_mul(13) ^ (i >> 4)) % 200) as f32 - 100.0) * 0.008)
        .collect();

    let to_bf16_bytes = |v: &[f32]| -> Vec<u8> {
        let bf: Vec<bf16> = v.iter().copied().map(bf16::from_f32).collect();
        bytemuck::cast_slice(&bf).to_vec()
    };
    let inp_bf =
        Tensor::from_bytes(&ctx, &to_bf16_bytes(&x_f32), &[m, h], DType::BF16).unwrap();
    let gate_qw =
        QWeight::from_bytes(&ctx, &to_bf16_bytes(&gate_f32), GgmlType::Bf16, h, ff)
            .unwrap();
    let up_qw =
        QWeight::from_bytes(&ctx, &to_bf16_bytes(&up_f32), GgmlType::Bf16, h, ff)
            .unwrap();
    let down_qw =
        QWeight::from_bytes(&ctx, &to_bf16_bytes(&down_f32), GgmlType::Bf16, ff, h)
            .unwrap();

    // CPU FP32 reference SwiGLU FFN on BF16-rounded inputs/weights.
    let x_r: Vec<f32> = x_f32.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let g_r: Vec<f32> = gate_f32.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let u_r: Vec<f32> = up_f32.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let d_r: Vec<f32> = down_f32.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let mut cpu_ref = vec![0.0f32; m * h];
    for r in 0..m {
        let mut act = vec![0.0f32; ff];
        for c in 0..ff {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for k in 0..h {
                g_acc += x_r[r * h + k] * g_r[c * h + k];
                u_acc += x_r[r * h + k] * u_r[c * h + k];
            }
            act[c] = (g_acc / (1.0 + (-g_acc).exp())) * u_acc;
        }
        for o in 0..h {
            let mut acc = 0.0f32;
            for c in 0..ff {
                acc += act[c] * d_r[o * ff + c];
            }
            cpu_ref[r * h + o] = acc;
        }
    }

    let hwx = compile_swiglu_ffn_weights(
        dev.chip_family,
        AneQuant::Fp16,
        m,
        h,
        ff,
        &g_r,
        &u_r,
        &d_r,
    )
    .unwrap();
    let mut prog = AneLinear::load_hwx(&ctx, &dev.path, &hwx, m, h, h, true).unwrap();

    let xn_f32 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
    let sout_f32 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
    let gate_buf = Tensor::zeros(&ctx, &[m, ff], DType::BF16).unwrap();
    let up_buf = Tensor::zeros(&ctx, &[m, ff], DType::BF16).unwrap();
    let act_buf = Tensor::zeros(&ctx, &[m, ff], DType::BF16).unwrap();
    let out_bf = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let dequant_scratch = Tensor::zeros(&ctx, &[1 << 18], DType::BF16).unwrap();
    let f32_gemm_scratch = Tensor::zeros(&ctx, &[1 << 16], DType::F32).unwrap();

    let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
    let pass = ctx.begin_concurrent().unwrap();
    {
        let inp_ane = inp_bf.view(0, &[split, h]).unwrap();
        let xn_ane = xn_f32.view(0, &[split, h]).unwrap();
        crate::kernels::dflash2::cast_bf16_to_f32(
            &ctx,
            &pass,
            &inp_ane,
            &xn_ane,
            split * h,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
    }
    let next_pass = prog
        .run_projection_token_split(
            &ctx,
            pass,
            &mut ring,
            |c| c.begin_concurrent(),
            &xn_f32,
            ProjectionOutput::F32(&sout_f32, h),
            0..split,
            m,
            m,
            32,
            |p, row_start, row_count| {
                assert_eq!((row_start, row_count), (split, m - split));
                let x_sl = inp_bf.view(row_start * h, &[row_count, h])?;
                let g_sl = gate_buf.view(row_start * ff, &[row_count, ff])?;
                let u_sl = up_buf.view(row_start * ff, &[row_count, ff])?;
                let a_sl = act_buf.view(row_start * ff, &[row_count, ff])?;
                let o_sl = out_bf.view(row_start * h, &[row_count, h])?;
                let g_route = dispatch_qweight(
                    &ctx,
                    p,
                    &gate_qw,
                    &x_sl,
                    &g_sl,
                    row_count,
                    &dequant_scratch,
                    &f32_gemm_scratch,
                )?;
                if route_uses_dequant_scratch(g_route)
                    || route_uses_f32_scratch(g_route)
                {
                    p.level_barrier(&[&g_sl, &f32_gemm_scratch])?;
                }
                dispatch_qweight(
                    &ctx,
                    p,
                    &up_qw,
                    &x_sl,
                    &u_sl,
                    row_count,
                    &dequant_scratch,
                    &f32_gemm_scratch,
                )?;
                p.memory_barrier()?;
                elementwise::silu_mul_bf16(&ctx, p, &g_sl, &u_sl, &a_sl)?;
                p.memory_barrier()?;
                dispatch_qweight(
                    &ctx,
                    p,
                    &down_qw,
                    &a_sl,
                    &o_sl,
                    row_count,
                    &dequant_scratch,
                    &f32_gemm_scratch,
                )?;
                p.memory_barrier()
            },
        )
        .unwrap();
    let sout_ane = sout_f32.view(0, &[split, h]).unwrap();
    let out_ane = out_bf.view(0, &[split, h]).unwrap();
    elementwise::cast_f32_to_bf16(&ctx, &next_pass, &sout_ane, &out_ane).unwrap();
    next_pass.memory_barrier().unwrap();
    next_pass.commit_wait().unwrap();
    ring.wait_all().unwrap();

    let got = out_bf.to_f32().unwrap();
    let check_slice = |label: &str, row_start: usize, row_end: usize| {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        for r in row_start..row_end {
            for o in 0..h {
                let a = got[r * h + o];
                let b = cpu_ref[r * h + o];
                assert!(a.is_finite(), "{label}: non-finite output at [{r},{o}]");
                let d = a - b;
                max_abs = max_abs.max(d.abs());
                max_ref = max_ref.max(b.abs());
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
                err_sq += f64::from(d) * f64::from(d);
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let rel_l2 = (err_sq / nb.max(1e-12)).sqrt();
        eprintln!(
            "runner_ane_token_split_silicon_parity {label} [{row_start}..{row_end}): \
             cos={cos:.6} rel_l2={rel_l2:.5} max_abs={max_abs:.4} max_ref={max_ref:.4}"
        );
        assert!(
            cos > 0.9995,
            "{label}: cosine {cos:.6} < 0.9995 (rel_l2={rel_l2:.5}, max_abs={max_abs:.4})"
        );
        assert!(
            rel_l2 < 0.02,
            "{label}: rel_l2 {rel_l2:.5} >= 0.02 (cos={cos:.6}, max_abs={max_abs:.4})"
        );
    };
    check_slice("ANE prefix", 0, split);
    check_slice("GPU tail", split, m);
}
