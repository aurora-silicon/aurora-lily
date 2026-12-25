use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;

fn random(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

#[test]
fn gather_q4_group32_matches_dequant() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(31);
    let (rows, k, gs, heads, m) = (64usize, 160usize, 32usize, 16usize, 3usize);
    let groups = k / gs;
    let codes: Vec<u32> = (0..rows * k / 8).map(|_| rng.r#gen()).collect();
    let scales = cpu_ref::round_bf16(&random(&mut rng, rows * groups, 0.001, 0.02));
    let biases = cpu_ref::round_bf16(&random(&mut rng, rows * groups, -0.1, 0.1));
    let table = QuantWeights {
        codes: Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&codes),
            &[rows, k / 8],
            DType::U32,
        )
        .expect("codes"),
        scales: Tensor::from_f32_as_bf16(&ctx, &scales, &[rows, groups])
            .expect("scales"),
        biases: Tensor::from_f32_as_bf16(&ctx, &biases, &[rows, groups])
            .expect("biases"),
        group_size: gs,
        bits: 4,
        lora: None,
    };
    let ids: Vec<u32> = (0..m * heads).map(|_| rng.gen_range(0..rows as u32)).collect();
    let t_ids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[m, heads], DType::U32)
            .expect("ids");
    let out = Tensor::zeros(&ctx, &[m, heads * k], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");
    ple_gather_q4(&ctx, &pass, &table, &t_ids, heads, &out).expect("gather");
    pass.commit_wait().expect("commit");

    let dequant = cpu_ref::dequant_q4(&codes, &scales, &biases, rows, k, gs);
    let mut expected = Vec::with_capacity(m * heads * k);
    for &id in &ids {
        expected.extend_from_slice(&dequant[id as usize * k..(id as usize + 1) * k]);
    }
    cpu_ref::assert_close(
        &out.to_f32().expect("out"),
        &cpu_ref::round_bf16(&expected),
        1e-3,
        1e-2,
    );
}

#[test]
fn gate_value_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(32);
    let (rows, g, h) = (2usize, 4usize, 512usize);
    let key = cpu_ref::round_bf16(&random(&mut rng, rows * g * h, -1.0, 1.0));
    let query = cpu_ref::round_bf16(&random(&mut rng, rows * g * h, -1.0, 1.0));
    let value = cpu_ref::round_bf16(&random(&mut rng, rows * h, -2.0, 2.0));
    let t_key = Tensor::from_f32_as_bf16(&ctx, &key, &[rows, g * h]).expect("key");
    let t_query =
        Tensor::from_f32_as_bf16(&ctx, &query, &[rows, g * h]).expect("query");
    let t_value = Tensor::from_f32_as_bf16(&ctx, &value, &[rows, h]).expect("value");
    let gated = Tensor::zeros(&ctx, &[rows, g * h], DType::BF16).expect("gated");
    let pass = ctx.begin().expect("pass");
    ple_gate_value_bf16(&ctx, &pass, &t_key, &t_query, &t_value, &gated, h, g)
        .expect("gate");
    pass.commit_wait().expect("commit");

    let mut expected = vec![0.0f32; rows * g * h];
    for r in 0..rows {
        for s in 0..g {
            let base = (r * g + s) * h;
            let dot: f32 = (0..h).map(|i| key[base + i] * query[base + i]).sum();
            let gate = dot / (h as f32).sqrt();
            let signed = gate.abs().max(1e-6).sqrt() * gate.signum();
            let sig = 1.0 / (1.0 + (-signed).exp());
            for i in 0..h {
                expected[base + i] = sig * value[r * h + i];
            }
        }
    }
    cpu_ref::assert_close(&gated.to_f32().expect("gated"), &expected, 2e-2, 2e-2);
}

/// Dilated causal conv reference over a whole sequence with an initial window.
fn cpu_dilated_conv(
    window: &[f32],
    x: &[f32],
    w: &[f32],
    c: usize,
    kd: usize,
    dil: usize,
) -> (Vec<f32>, Vec<f32>) {
    let s = (kd - 1) * dil;
    let m = x.len() / c;
    let mut out = vec![0.0f32; m * c];
    let mut window_out = vec![0.0f32; c * s];
    for ch in 0..c {
        // Full timeline for this channel: the window then the chunk.
        let mut line: Vec<f32> = (0..s).map(|i| window[ch * s + i]).collect();
        line.extend((0..m).map(|t| x[t * c + ch]));
        for t in 0..m {
            let now = s + t;
            let mut acc = 0.0f32;
            for tap in 0..kd {
                acc += w[tap * c + ch] * line[now - (kd - 1 - tap) * dil];
            }
            out[t * c + ch] = cpu_ref::silu(acc);
        }
        for i in 0..s {
            window_out[ch * s + i] = line[line.len() - s + i];
        }
    }
    (out, window_out)
}

#[test]
fn dilated_conv_prefill_matches_steps_and_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(33);
    // Cover both small M (direct kernel) and M > 64 (M-tiled kernel with a ragged last tile).
    for m in [7usize, 135usize] {
        let (c, kd, dil) = (96usize, 4usize, 3usize);
        let s = (kd - 1) * dil;
        let window = cpu_ref::round_bf16(&random(&mut rng, c * s, -1.0, 1.0));
        let x = cpu_ref::round_bf16(&random(&mut rng, m * c, -1.0, 1.0));
        let w = cpu_ref::round_bf16(&random(&mut rng, kd * c, -0.5, 0.5));
        let base = cpu_ref::round_bf16(&random(&mut rng, m * c, -1.0, 1.0));
        let hyper0 = cpu_ref::round_bf16(&random(&mut rng, m * c, -1.0, 1.0));
        let t_w = Tensor::from_f32_as_bf16(&ctx, &w, &[kd, c]).expect("w");

        // Batched prefill.
        let win_in = Tensor::from_f32_as_bf16(&ctx, &window, &[c, s]).expect("win_in");
        let win_out = Tensor::zeros(&ctx, &[c, s], DType::BF16).expect("win_out");
        let t_x = Tensor::from_f32_as_bf16(&ctx, &x, &[m, c]).expect("x");
        let t_base = Tensor::from_f32_as_bf16(&ctx, &base, &[m, c]).expect("base");
        let t_hyper = Tensor::from_f32_as_bf16(&ctx, &hyper0, &[m, c]).expect("hyper");
        let pass = ctx.begin().expect("pass");
        ple_conv1d_prefill(
            &ctx, &pass, &win_in, &win_out, &t_x, &t_w, &t_base, &t_hyper, dil,
        )
        .expect("prefill");
        pass.commit_wait().expect("commit");

        let (conv, expected_window) = cpu_dilated_conv(&window, &x, &w, c, kd, dil);
        let expected: Vec<f32> =
            (0..m * c).map(|i| hyper0[i] + base[i] + conv[i]).collect();
        cpu_ref::assert_close(&t_hyper.to_f32().expect("hyper"), &expected, 2e-2, 2e-2);
        cpu_ref::assert_close(
            &win_out.to_f32().expect("win"),
            &expected_window,
            0.0,
            0.0,
        );

        // Token-by-token steps reproduce the batched result bit for bit.
        let step_window =
            Tensor::from_f32_as_bf16(&ctx, &window, &[c, s]).expect("step window");
        let mut stepped = Vec::with_capacity(m * c);
        for t in 0..m {
            let xt = Tensor::from_f32_as_bf16(&ctx, &x[t * c..(t + 1) * c], &[c])
                .expect("xt");
            let bt = Tensor::from_f32_as_bf16(&ctx, &base[t * c..(t + 1) * c], &[c])
                .expect("bt");
            let ht = Tensor::from_f32_as_bf16(&ctx, &hyper0[t * c..(t + 1) * c], &[c])
                .expect("ht");
            let pass = ctx.begin().expect("pass");
            ple_conv1d_step(&ctx, &pass, &step_window, &xt, &t_w, &bt, &ht, dil)
                .expect("step");
            pass.commit_wait().expect("commit");
            stepped.extend(ht.to_f32().expect("ht"));
        }
        assert_eq!(stepped, t_hyper.to_f32().expect("hyper"));
        assert_eq!(
            step_window.to_f32().expect("step window"),
            win_out.to_f32().expect("win")
        );
    }

    // In-place `x == hyper` with M > 64 must fall back to the rolling kernel
    // instead of clobbering earlier rows read by later taps/tiles.
    {
        let (m, c, kd, dil) = (65usize, 32usize, 2usize, 1usize);
        let s = (kd - 1) * dil;
        let window = cpu_ref::round_bf16(&random(&mut rng, c * s, -1.0, 1.0));
        let x = cpu_ref::round_bf16(&random(&mut rng, m * c, -1.0, 1.0));
        let w = cpu_ref::round_bf16(&random(&mut rng, kd * c, -0.5, 0.5));
        let base = cpu_ref::round_bf16(&random(&mut rng, m * c, -1.0, 1.0));
        let t_w = Tensor::from_f32_as_bf16(&ctx, &w, &[kd, c]).expect("w");
        let win_in = Tensor::from_f32_as_bf16(&ctx, &window, &[c, s]).expect("win_in");
        let win_out = Tensor::zeros(&ctx, &[c, s], DType::BF16).expect("win_out");
        let t_base = Tensor::from_f32_as_bf16(&ctx, &base, &[m, c]).expect("base");
        let t_inplace = Tensor::from_f32_as_bf16(&ctx, &x, &[m, c]).expect("inplace");
        let pass = ctx.begin().expect("pass");
        ple_conv1d_prefill(
            &ctx, &pass, &win_in, &win_out, &t_inplace, &t_w, &t_base, &t_inplace, dil,
        )
        .expect("in-place prefill");
        pass.commit_wait().expect("commit");
        let (conv, expected_window) = cpu_dilated_conv(&window, &x, &w, c, kd, dil);
        let expected: Vec<f32> = (0..m * c).map(|i| x[i] + base[i] + conv[i]).collect();
        cpu_ref::assert_close(
            &t_inplace.to_f32().expect("inplace"),
            &expected,
            2e-2,
            2e-2,
        );
        cpu_ref::assert_close(
            &win_out.to_f32().expect("win"),
            &expected_window,
            0.0,
            0.0,
        );
    }
}

#[test]
fn ple_decode_fused_step_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(4242);
    let (h, g, kd, dil) = (2048usize, 4usize, 4usize, 2usize);
    let c = g * h;
    let s = (kd - 1) * dil;
    let eps = 1e-6f32;
    let w_bias = 1.0f32;

    let key = cpu_ref::round_bf16(&random(&mut rng, c, -1.0, 1.0));
    let norm_key = cpu_ref::round_bf16(&random(&mut rng, c, -0.5, 0.5));
    let query_n = cpu_ref::round_bf16(&random(&mut rng, c, -1.0, 1.0));
    let value = cpu_ref::round_bf16(&random(&mut rng, h, -1.0, 1.0));
    let norm_conv = cpu_ref::round_bf16(&random(&mut rng, c, -0.5, 0.5));
    let window = cpu_ref::round_bf16(&random(&mut rng, c * s, -1.0, 1.0));
    let conv_w = cpu_ref::round_bf16(&random(&mut rng, kd * c, -0.5, 0.5));
    let hyper = cpu_ref::round_bf16(&random(&mut rng, c, -1.0, 1.0));

    let t_key = Tensor::from_f32_as_bf16(&ctx, &key, &[g, h]).unwrap();
    let t_nk = Tensor::from_f32_as_bf16(&ctx, &norm_key, &[g, h]).unwrap();
    let t_qn = Tensor::from_f32_as_bf16(&ctx, &query_n, &[g, h]).unwrap();
    let t_val = Tensor::from_f32_as_bf16(&ctx, &value, &[h]).unwrap();
    let t_nc = Tensor::from_f32_as_bf16(&ctx, &norm_conv, &[g, h]).unwrap();
    let t_cw = Tensor::from_f32_as_bf16(&ctx, &conv_w, &[kd, c]).unwrap();

    // Unfused 4-dispatch reference.
    let ref_key_n = Tensor::zeros(&ctx, &[g, h], DType::BF16).unwrap();
    let ref_gated = Tensor::zeros(&ctx, &[g, h], DType::BF16).unwrap();
    let ref_gated_n = Tensor::zeros(&ctx, &[g, h], DType::BF16).unwrap();
    let ref_win = Tensor::from_f32_as_bf16(&ctx, &window, &[c, s]).unwrap();
    let ref_hyper = Tensor::from_f32_as_bf16(&ctx, &hyper, &[g, h]).unwrap();
    let pass = ctx.begin().unwrap();
    crate::kernels::hc::rmsnorm_grouped_bf16(
        &ctx, &pass, &t_key, &t_nk, &ref_key_n, h, g, eps, w_bias,
    )
    .unwrap();
    pass.level_barrier(&[&ref_key_n]).unwrap();
    ple_gate_value_bf16(&ctx, &pass, &ref_key_n, &t_qn, &t_val, &ref_gated, h, g)
        .unwrap();
    pass.level_barrier(&[&ref_gated]).unwrap();
    crate::kernels::hc::rmsnorm_grouped_bf16(
        &ctx,
        &pass,
        &ref_gated,
        &t_nc,
        &ref_gated_n,
        h,
        g,
        eps,
        w_bias,
    )
    .unwrap();
    pass.level_barrier(&[&ref_gated_n]).unwrap();
    ple_conv1d_step(
        &ctx,
        &pass,
        &ref_win,
        &ref_gated_n,
        &t_cw,
        &ref_gated,
        &ref_hyper,
        dil,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    // Fused 1-dispatch kernel.
    let fused_win = Tensor::from_f32_as_bf16(&ctx, &window, &[c, s]).unwrap();
    let fused_hyper = Tensor::from_f32_as_bf16(&ctx, &hyper, &[g, h]).unwrap();
    let pass = ctx.begin().unwrap();
    let ran = ple_decode_fused_step(
        &ctx,
        &pass,
        &t_key,
        &t_nk,
        &t_qn,
        &t_val,
        &t_nc,
        &fused_win,
        &t_cw,
        &fused_hyper,
        h,
        g,
        dil,
        eps,
        w_bias,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    #[cfg(target_os = "linux")]
    assert!(ran, "expected fused PLE decode path on Linux");
    if ran {
        assert_eq!(
            fused_hyper.raw_bytes(),
            ref_hyper.raw_bytes(),
            "fused PLE hyper must be bit-identical to 4-dispatch chain"
        );
        assert_eq!(
            fused_win.raw_bytes(),
            ref_win.raw_bytes(),
            "fused PLE window must be bit-identical to 4-dispatch chain"
        );
    }

    // Cancellation case (`H = 512`, `kn = 1`, `query = [2^24, -0.25, ..., -2^24]`):
    // verifies step 2 preserves `ple_gate_value_bf16`'s exact stride-256 reduction order.
    {
        let (ch, cg) = (512usize, 1usize);
        let cc = ch * cg;
        let key_c = vec![1.0f32; cc];
        let nk_c = vec![0.0f32; cc];
        let mut qn_c = vec![0.0f32; cc];
        qn_c[0] = (1u32 << 24) as f32;
        qn_c[1] = -0.25;
        qn_c[256] = -((1u32 << 24) as f32);
        let val_c = vec![1.0f32; ch];
        let nc_c = vec![0.0f32; cc];
        let win_c = vec![0.25f32; cc * s];
        let cw_c = vec![0.5f32; kd * cc];
        let hyp_c = vec![0.125f32; cc];

        let t_kc = Tensor::from_f32_as_bf16(&ctx, &key_c, &[cg, ch]).unwrap();
        let t_nkc = Tensor::from_f32_as_bf16(&ctx, &nk_c, &[cg, ch]).unwrap();
        let t_qnc = Tensor::from_f32_as_bf16(&ctx, &qn_c, &[cg, ch]).unwrap();
        let t_vc = Tensor::from_f32_as_bf16(&ctx, &val_c, &[ch]).unwrap();
        let t_ncc = Tensor::from_f32_as_bf16(&ctx, &nc_c, &[cg, ch]).unwrap();
        let t_cwc = Tensor::from_f32_as_bf16(&ctx, &cw_c, &[kd, cc]).unwrap();

        let ref_kn = Tensor::zeros(&ctx, &[cg, ch], DType::BF16).unwrap();
        let ref_g = Tensor::zeros(&ctx, &[cg, ch], DType::BF16).unwrap();
        let ref_gn = Tensor::zeros(&ctx, &[cg, ch], DType::BF16).unwrap();
        let ref_wc = Tensor::from_f32_as_bf16(&ctx, &win_c, &[cc, s]).unwrap();
        let ref_hc = Tensor::from_f32_as_bf16(&ctx, &hyp_c, &[cg, ch]).unwrap();
        let pass = ctx.begin().unwrap();
        crate::kernels::hc::rmsnorm_grouped_bf16(
            &ctx, &pass, &t_kc, &t_nkc, &ref_kn, ch, cg, eps, w_bias,
        )
        .unwrap();
        pass.level_barrier(&[&ref_kn]).unwrap();
        ple_gate_value_bf16(&ctx, &pass, &ref_kn, &t_qnc, &t_vc, &ref_g, ch, cg)
            .unwrap();
        pass.level_barrier(&[&ref_g]).unwrap();
        crate::kernels::hc::rmsnorm_grouped_bf16(
            &ctx, &pass, &ref_g, &t_ncc, &ref_gn, ch, cg, eps, w_bias,
        )
        .unwrap();
        pass.level_barrier(&[&ref_gn]).unwrap();
        ple_conv1d_step(&ctx, &pass, &ref_wc, &ref_gn, &t_cwc, &ref_g, &ref_hc, dil)
            .unwrap();
        pass.commit_wait().unwrap();

        let fus_wc = Tensor::from_f32_as_bf16(&ctx, &win_c, &[cc, s]).unwrap();
        let fus_hc = Tensor::from_f32_as_bf16(&ctx, &hyp_c, &[cg, ch]).unwrap();
        let pass = ctx.begin().unwrap();
        let ran_c = ple_decode_fused_step(
            &ctx, &pass, &t_kc, &t_nkc, &t_qnc, &t_vc, &t_ncc, &fus_wc, &t_cwc,
            &fus_hc, ch, cg, dil, eps, w_bias,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        if ran_c {
            assert_eq!(
                fus_hc.raw_bytes(),
                ref_hc.raw_bytes(),
                "cancellation case hyper diverged from 4-dispatch chain"
            );
            assert_eq!(
                fus_wc.raw_bytes(),
                ref_wc.raw_bytes(),
                "cancellation case window diverged from 4-dispatch chain"
            );
        }
    }

    // Overlapping `key == hyper` must decline the fused path cleanly.
    let pass = ctx.begin().unwrap();
    let overlap_ran = ple_decode_fused_step(
        &ctx,
        &pass,
        &fused_hyper,
        &t_nk,
        &t_qn,
        &t_val,
        &t_nc,
        &fused_win,
        &t_cw,
        &fused_hyper,
        h,
        g,
        dil,
        eps,
        w_bias,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    assert!(!overlap_ran, "must reject overlapping key/hyper buffers");
}

#[test]
fn gather_q8_matches_dequant() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(37);
    for gs in [32usize, 64usize, 128usize] {
        let (rows, k, heads, m) = (48usize, 128usize, 16usize, 3usize);
        let groups = k / gs;
        let codes: Vec<u32> = (0..rows * k / 4).map(|_| rng.r#gen()).collect();
        let scales = cpu_ref::round_bf16(&random(&mut rng, rows * groups, 0.001, 0.02));
        let biases = cpu_ref::round_bf16(&random(&mut rng, rows * groups, -0.1, 0.1));
        let table = QuantWeights {
            codes: Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&codes),
                &[rows, k / 4],
                DType::U32,
            )
            .expect("codes"),
            scales: Tensor::from_f32_as_bf16(&ctx, &scales, &[rows, groups])
                .expect("scales"),
            biases: Tensor::from_f32_as_bf16(&ctx, &biases, &[rows, groups])
                .expect("biases"),
            group_size: gs,
            bits: 8,
            lora: None,
        };
        let ids: Vec<u32> =
            (0..m * heads).map(|_| rng.gen_range(0..rows as u32)).collect();
        let t_ids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids),
            &[m, heads],
            DType::U32,
        )
        .expect("ids");
        let out = Tensor::zeros(&ctx, &[m, heads * k], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        assert!(
            ple_gather_q4(&ctx, &pass, &table, &t_ids, heads, &out).is_err(),
            "ple_gather_q4 must reject 8-bit tables"
        );
        ple_gather_quant(&ctx, &pass, &table, &t_ids, heads, &out).expect("gather q8");
        pass.commit_wait().expect("commit");

        let dequant = cpu_ref::dequant_affine(&codes, &scales, &biases, rows, k, gs, 8);
        let mut expected = Vec::with_capacity(m * heads * k);
        for &id in &ids {
            expected
                .extend_from_slice(&dequant[id as usize * k..(id as usize + 1) * k]);
        }
        cpu_ref::assert_close(
            &out.to_f32().expect("out"),
            &cpu_ref::round_bf16(&expected),
            1e-3,
            1e-2,
        );
    }
}

#[test]
fn gather_qbits_matches_cpu_reference_all_widths() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(39);
    for k in [128usize, 160usize] {
        let gs = 32usize;
        let (rows, heads, m) = (32usize, 16usize, 3usize);
        let groups = k / gs;
        for bits in [2usize, 3, 4, 5, 6, 8] {
            let words = (k * bits) / 32;
            let codes: Vec<u32> = (0..rows * words).map(|_| rng.r#gen()).collect();
            let scales =
                cpu_ref::round_bf16(&random(&mut rng, rows * groups, 0.001, 0.02));
            let biases =
                cpu_ref::round_bf16(&random(&mut rng, rows * groups, -0.1, 0.1));
            let table = QuantWeights {
                codes: Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&codes),
                    &[rows, words],
                    DType::U32,
                )
                .expect("codes"),
                scales: Tensor::from_f32_as_bf16(&ctx, &scales, &[rows, groups])
                    .expect("scales"),
                biases: Tensor::from_f32_as_bf16(&ctx, &biases, &[rows, groups])
                    .expect("biases"),
                group_size: gs,
                bits,
                lora: None,
            };
            assert_eq!(table.in_features(), k);
            let ids: Vec<u32> =
                (0..m * heads).map(|_| rng.gen_range(0..rows as u32)).collect();
            let t_ids = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&ids),
                &[m, heads],
                DType::U32,
            )
            .expect("ids");
            let out = Tensor::zeros(&ctx, &[m, heads * k], DType::BF16).expect("out");
            let pass = ctx.begin().expect("pass");
            ple_gather_quant(&ctx, &pass, &table, &t_ids, heads, &out)
                .expect("gather qbits");
            pass.commit_wait().expect("commit");

            let mask = (1u32 << bits) - 1;
            let mut expected = Vec::with_capacity(m * heads * k);
            for &id in &ids {
                let r = id as usize;
                let row_codes = &codes[r * words..(r + 1) * words];
                for i in 0..k {
                    let bit_pos = i * bits;
                    let w_idx = bit_pos / 32;
                    let bit_off = bit_pos % 32;
                    let mut q = (row_codes[w_idx] >> bit_off) & mask;
                    if bit_off + bits > 32 {
                        q |= (row_codes[w_idx + 1] << (32 - bit_off)) & mask;
                    }
                    let g = i / gs;
                    expected.push(
                        q as f32 * scales[r * groups + g] + biases[r * groups + g],
                    );
                }
            }
            cpu_ref::assert_close(
                &out.to_f32().expect("out"),
                &cpu_ref::round_bf16(&expected),
                1e-3,
                1e-2,
            );
        }
    }
}
