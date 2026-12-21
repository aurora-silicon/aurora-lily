use super::*;
use crate::cpu_ref::assert_close;
use crate::gguf::{GgmlType, ue4m3_to_f32};
use crate::inkling2::reference as cref;
use crate::kernels::glm53::QWeight;
use crate::kernels::inkling2 as ik;
use crate::kernels::sample::{
    SamplerScratch, SamplingParams, sample_f32, sample_f32_dyn,
};
use crate::metal::{MetalContext, Param};
use crate::tensor::{DType, Tensor};
use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn try_ctx() -> Option<MetalContext> {
    MetalContext::new().ok()
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn bf16_qw(ctx: &MetalContext, data: &[f32], rows: usize, cols: usize) -> QWeight {
    let bits: Vec<u16> = data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let t = Tensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&bits),
        &[rows, cols],
        DType::BF16,
    )
    .unwrap();
    QWeight::new(t, GgmlType::Bf16, cols, rows).unwrap()
}

fn f32_qw(ctx: &MetalContext, data: &[f32], rows: usize, cols: usize) -> QWeight {
    let t = Tensor::from_f32(ctx, data, &[rows, cols]).unwrap();
    QWeight::new(t, GgmlType::F32, cols, rows).unwrap()
}

fn bf16_tensor_to_f32(t: &Tensor) -> Vec<f32> {
    let words: &[u16] = bytemuck::cast_slice(t.contents());
    words[..t.numel()].iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().unwrap();
    f(&pass);
    pass.commit_wait().unwrap();
}

/// CPU mirror of `i2_gm_e2m1_pair` in `inkling2_gemm.comp`.
fn swar_e2m1_pair(p: u32) -> (f32, f32) {
    let h2 = ((p & 0x0007_0007) << 9) | ((p & 0x0008_0008) << 12);
    let lo = f16::from_bits((h2 & 0xffff) as u16).to_f32();
    let hi = f16::from_bits((h2 >> 16) as u16).to_f32();
    (lo, hi)
}

/// CPU mirror of `i2_gm_ue4m3_x32k` in `inkling2_gemm.comp`.
fn swar_ue4m3_x32k(x: u32) -> f32 {
    let x = x & 0xff;
    let b = x & 0x7f;
    let norm = f32::from_bits((b + (134 << 3)) << 20);
    let sub = (b as f32) * 32.0;
    if x == 0x7f {
        0.0
    } else if b < 8 {
        sub
    } else {
        norm
    }
}

#[test]
fn verify_sample_key_matches_and_distinguishes_params() {
    let g0 = SamplingParams::greedy();
    let g1 = SamplingParams { temperature: 0.0, top_k: 20, seed: 999, ..g0 };
    assert_eq!(VerifySampleKey::from_params(&g0), VerifySampleKey::from_params(&g1));

    let s0 = SamplingParams {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 42,
    };
    assert_ne!(VerifySampleKey::from_params(&g0), VerifySampleKey::from_params(&s0));
    assert_eq!(VerifySampleKey::from_params(&s0), VerifySampleKey::from_params(&s0));

    let s_temp = SamplingParams { temperature: 0.8, ..s0 };
    let s_topk = SamplingParams { top_k: 40, ..s0 };
    let s_topp = SamplingParams { top_p: 0.9, ..s0 };
    let s_minp = SamplingParams { min_p: 0.05, ..s0 };
    let s_seed = SamplingParams { seed: 43, ..s0 };
    for other in [s_temp, s_topk, s_topp, s_minp, s_seed] {
        assert_ne!(
            VerifySampleKey::from_params(&s0),
            VerifySampleKey::from_params(&other)
        );
    }
}

#[test]
fn nvfp4_swar_matches_gguf_reference_exact() {
    const KVALUES_FP4: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0,
        -8.0, -12.0,
    ];
    for scale_byte in 0u8..=255 {
        let ref_d = ue4m3_to_f32(scale_byte);
        let swar_d = swar_ue4m3_x32k(u32::from(scale_byte));
        for nib_lo in 0u32..16 {
            for nib_hi in 0u32..16 {
                let (e_lo, e_hi) = swar_e2m1_pair(nib_lo | (nib_hi << 16));
                let got_lo = e_lo * swar_d;
                let got_hi = e_hi * swar_d;
                let exp_lo = KVALUES_FP4[nib_lo as usize] * ref_d;
                let exp_hi = KVALUES_FP4[nib_hi as usize] * ref_d;
                assert_eq!(
                    got_lo, exp_lo,
                    "NVFP4 SWAR mismatch at scale={scale_byte:#04x} nib={nib_lo}"
                );
                assert_eq!(
                    got_hi, exp_hi,
                    "NVFP4 SWAR mismatch at scale={scale_byte:#04x} nib={nib_hi}"
                );
            }
        }
    }
}

#[test]
fn mxfp4_swar_matches_e2m1_reference_exact() {
    const KVALUES_FP4: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0,
        -8.0, -12.0,
    ];
    for nib in 0u32..16 {
        let (v, _) = swar_e2m1_pair(nib);
        let got = v * 32768.0;
        assert_eq!(got, KVALUES_FP4[nib as usize], "MXFP4 SWAR mismatch at nib={nib}");
    }
}

#[test]
fn ctrl_full_norm_matches_unfused_and_cpu() {
    let Some(ctx) = try_ctx() else { return };
    let (h, rank) = (256, 64);
    if ik::ctrl_full_norm_supported(&ctx, h, rank, 4).is_none() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(701);

    for rows in [1usize, 4] {
        // Test fused mix (n_states = 3) + copy_dst + ctrl_down + ctrl_blend + rms_norm (BF16 weights).
        let n_states = 3usize;
        let states_cpu: Vec<Vec<f32>> =
            (0..n_states).map(|_| f32s(&mut rng, rows * h, -1.5, 1.5)).collect();
        let states_gpu: Vec<Tensor> = states_cpu
            .iter()
            .map(|s| Tensor::from_f32(&ctx, s, &[rows, h]).unwrap())
            .collect();
        let mut ptrs_u64 = [0u64; 16];
        for (i, t) in states_gpu.iter().enumerate() {
            ptrs_u64[i] = t.buffer().address() + t.binding().1 as u64;
        }
        let ptrs_t = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ptrs_u64),
            &[32],
            DType::U32,
        )
        .unwrap();
        let mix_q = f32s(&mut rng, h, -1.0, 1.0);
        let msg = f32s(&mut rng, rows * h, -1.5, 1.5);
        let w_down = f32s(&mut rng, rank * 2 * h, -0.1, 0.1);
        let w_gain = f32s(&mut rng, h * rank, -0.1, 0.1);
        let w_forget = f32s(&mut rng, h * rank, -0.1, 0.1);
        let norm_w = f32s(&mut rng, h, 0.5, 1.5);

        let t_mix_q = Tensor::from_f32(&ctx, &mix_q, &[1, h]).unwrap();
        let t_msg = Tensor::from_f32(&ctx, &msg, &[rows, h]).unwrap();
        let qw_down = bf16_qw(&ctx, &w_down, rank, 2 * h);
        let qw_gain = bf16_qw(&ctx, &w_gain, h, rank);
        let qw_forget = bf16_qw(&ctx, &w_forget, h, rank);
        let t_norm = Tensor::from_f32(&ctx, &norm_w, &[h]).unwrap();

        // Unfused reference: attn_res_mix_fused -> ctrl_down -> ctrl_blend -> rms_norm.
        let u_mid = Tensor::zeros(&ctx, &[rows, rank], DType::F32).unwrap();
        let u_copy = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        let u_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        run(&ctx, |p| {
            ik::attn_res_mix_fused(
                &ctx,
                p,
                &ptrs_t,
                &t_mix_q,
                &u_out,
                Some(&u_copy),
                None,
                rows,
                h,
                n_states,
                1,
                1e-6,
                1e-6,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            ik::ctrl_down_f32(
                &ctx,
                p,
                &u_out,
                &t_msg,
                &qw_down,
                &u_mid,
                rows,
                h,
                rank,
                1e-6,
                ik::CtrlOrder::Native,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            ik::ctrl_blend_f32(
                &ctx,
                p,
                &u_out,
                &t_msg,
                &u_mid,
                &qw_gain,
                &qw_forget,
                &u_out,
                rows,
                h,
                rank,
                ik::CtrlOrder::Native,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            ik::rms_norm(&ctx, p, &u_out, Some(&t_norm), &u_out, rows, h, 1e-6)
                .unwrap();
        });

        // Fused 5-way single dispatch.
        let f_copy = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        let f_out = Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap();
        run(&ctx, |p| {
            ik::ctrl_full_norm(
                &ctx,
                p,
                &f_out,
                &t_msg,
                &qw_down,
                &qw_gain,
                &qw_forget,
                Some(&t_norm),
                &f_out,
                Some((&ptrs_t, &t_mix_q, Some(&f_copy), n_states)),
                rows,
                h,
                rank,
                1e-6,
                1e-6,
            )
            .unwrap();
        });

        assert_eq!(f_copy.to_f32().unwrap(), u_copy.to_f32().unwrap());
        assert_close(&f_out.to_f32().unwrap(), &u_out.to_f32().unwrap(), 1e-5, 1e-5);

        // Also test plain (mix = None) in-place F32 weights path.
        let cur_in = f32s(&mut rng, rows * h, -1.5, 1.5);
        let qw_down_f = f32_qw(&ctx, &w_down, rank, 2 * h);
        let qw_gain_f = f32_qw(&ctx, &w_gain, h, rank);
        let qw_forget_f = f32_qw(&ctx, &w_forget, h, rank);
        let u2 = Tensor::from_f32(&ctx, &cur_in, &[rows, h]).unwrap();
        let f2 = Tensor::from_f32(&ctx, &cur_in, &[rows, h]).unwrap();
        run(&ctx, |p| {
            ik::ctrl_down_f32(
                &ctx,
                p,
                &u2,
                &t_msg,
                &qw_down_f,
                &u_mid,
                rows,
                h,
                rank,
                1e-6,
                ik::CtrlOrder::Native,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            ik::ctrl_blend_f32(
                &ctx,
                p,
                &u2,
                &t_msg,
                &u_mid,
                &qw_gain_f,
                &qw_forget_f,
                &u2,
                rows,
                h,
                rank,
                ik::CtrlOrder::Native,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            ik::rms_norm(&ctx, p, &u2, Some(&t_norm), &u2, rows, h, 1e-6).unwrap();
        });
        run(&ctx, |p| {
            ik::ctrl_full_norm(
                &ctx,
                p,
                &f2,
                &t_msg,
                &qw_down_f,
                &qw_gain_f,
                &qw_forget_f,
                Some(&t_norm),
                &f2,
                None,
                rows,
                h,
                rank,
                1e-6,
                1e-6,
            )
            .unwrap();
        });
        assert_close(&f2.to_f32().unwrap(), &u2.to_f32().unwrap(), 1e-5, 1e-5);
    }
}

#[test]
fn ctrl_full3_norm_matches_unfused() {
    let Some(ctx) = try_ctx() else { return };
    let (h, rank) = (256, 64);
    if ik::ctrl_full3_norm_supported(&ctx, h, rank).is_none() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(702);
    let rows = 4usize;
    let cur_t: [Tensor; 3] = std::array::from_fn(|_| {
        Tensor::from_f32(&ctx, &f32s(&mut rng, rows * h, -1.5, 1.5), &[rows, h])
            .unwrap()
    });
    let msg_t =
        Tensor::from_f32(&ctx, &f32s(&mut rng, 3 * rows * h, -1.5, 1.5), &[3, rows, h])
            .unwrap();
    let wd: [QWeight; 3] = std::array::from_fn(|_| {
        bf16_qw(&ctx, &f32s(&mut rng, rank * 2 * h, -0.1, 0.1), rank, 2 * h)
    });
    let wg: [QWeight; 3] = std::array::from_fn(|_| {
        bf16_qw(&ctx, &f32s(&mut rng, h * rank, -0.1, 0.1), h, rank)
    });
    let wf: [QWeight; 3] = std::array::from_fn(|_| {
        bf16_qw(&ctx, &f32s(&mut rng, h * rank, -0.1, 0.1), h, rank)
    });
    let nw: [Tensor; 3] = std::array::from_fn(|_| {
        Tensor::from_f32(&ctx, &f32s(&mut rng, h, 0.5, 1.5), &[h]).unwrap()
    });

    let u_mid = Tensor::zeros(&ctx, &[3, rows, rank], DType::F32).unwrap();
    let u_tmp: [Tensor; 3] =
        std::array::from_fn(|_| Tensor::zeros(&ctx, &[rows, h], DType::F32).unwrap());
    let u_out: [Tensor; 3] =
        std::array::from_fn(|_| Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap());
    run(&ctx, |p| {
        ik::ctrl_down3_f32(
            &ctx,
            p,
            [&cur_t[0], &cur_t[1], &cur_t[2]],
            &msg_t,
            [&wd[0], &wd[1], &wd[2]],
            &u_mid,
            rows,
            h,
            rank,
            1e-6,
            ik::CtrlOrder::Native,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        ik::ctrl_blend3_f32(
            &ctx,
            p,
            [&cur_t[0], &cur_t[1], &cur_t[2]],
            &msg_t,
            &u_mid,
            [&wg[0], &wg[1], &wg[2]],
            [&wf[0], &wf[1], &wf[2]],
            [&u_tmp[0], &u_tmp[1], &u_tmp[2]],
            rows,
            h,
            rank,
            ik::CtrlOrder::Native,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        ik::rms_norm3(
            &ctx,
            p,
            [&u_tmp[0], &u_tmp[1], &u_tmp[2]],
            [&nw[0], &nw[1], &nw[2]],
            [&u_out[0], &u_out[1], &u_out[2]],
            rows,
            h,
            1e-6,
        )
        .unwrap();
    });

    let f_out: [Tensor; 3] =
        std::array::from_fn(|_| Tensor::zeros(&ctx, &[rows, h], DType::BF16).unwrap());
    run(&ctx, |p| {
        ik::ctrl_full3_norm(
            &ctx,
            p,
            [&cur_t[0], &cur_t[1], &cur_t[2]],
            &msg_t,
            [&wd[0], &wd[1], &wd[2]],
            [&wg[0], &wg[1], &wg[2]],
            [&wf[0], &wf[1], &wf[2]],
            Some([&nw[0], &nw[1], &nw[2]]),
            [&f_out[0], &f_out[1], &f_out[2]],
            rows,
            h,
            rank,
            1e-6,
            1e-6,
        )
        .unwrap();
    });

    for j in 0..3 {
        assert_close(
            &bf16_tensor_to_f32(&f_out[j]),
            &bf16_tensor_to_f32(&u_out[j]),
            2e-2,
            2e-2,
        );
    }
}

#[test]
fn router_bf16_and_bucket_bf16_match_unfused_and_each_other() {
    let Some(ctx) = try_ctx() else { return };
    let (rows, h, e, k_exp) = (4usize, 768usize, 128usize, 8usize);
    let mut rng = StdRng::seed_from_u64(703);
    let x = f32s(&mut rng, rows * h, -1.0, 1.0);
    let w_raw = f32s(&mut rng, e * h, -0.2, 0.2);
    let bias = f32s(&mut rng, e, -0.05, 0.05);
    let route_scale = 8.0f32;

    let tx = Tensor::from_f32(&ctx, &x, &[rows, h]).unwrap();
    let qw = bf16_qw(&ctx, &w_raw, e, h);
    let tbias = Tensor::from_f32(&ctx, &bias, &[e]).unwrap();
    if ik::router_bf16_supported(&ctx, &qw, h, e, k_exp).is_none()
        || ik::router_bucket_bf16_supported(&ctx, &qw, rows, h, e, k_exp).is_none()
    {
        return;
    }

    // CPU reference logits (from exact BF16-rounded weights).
    let w_bf16: Vec<f32> = w_raw.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let mut cpu_logits = vec![0.0f32; rows * e];
    for r in 0..rows {
        for exp in 0..e {
            let mut acc = 0.0f32;
            for c in 0..h {
                acc += w_bf16[exp * h + c] * x[r * h + c];
            }
            cpu_logits[r * e + exp] = acc;
        }
    }
    let t_logits = Tensor::from_f32(&ctx, &cpu_logits, &[rows, e]).unwrap();

    // Unfused router_bucket_ex.
    let u_ids = Tensor::zeros(&ctx, &[rows * k_exp], DType::U32).unwrap();
    let u_w = Tensor::zeros(&ctx, &[rows * k_exp], DType::F32).unwrap();
    let u_rk = Tensor::zeros(&ctx, &[rows * k_exp], DType::U32).unwrap();
    let u_tiles = Tensor::zeros(&ctx, &[rows * k_exp * 4], DType::U32).unwrap();
    let u_nt = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
    run(&ctx, |p| {
        ik::router_bucket_ex(
            &ctx,
            p,
            &t_logits,
            Some(&tbias),
            &u_ids,
            &u_w,
            &u_rk,
            &u_tiles,
            &u_nt,
            rows,
            e,
            k_exp,
            route_scale,
            Some((36, 72)),
        )
        .unwrap();
    });

    // Fused multi-row router_bucket_bf16_ex.
    let f_ids = Tensor::zeros(&ctx, &[rows * k_exp], DType::U32).unwrap();
    let f_w = Tensor::zeros(&ctx, &[rows * k_exp], DType::F32).unwrap();
    let f_rk = Tensor::zeros(&ctx, &[rows * k_exp], DType::U32).unwrap();
    let f_tiles = Tensor::zeros(&ctx, &[rows * k_exp * 4], DType::U32).unwrap();
    let f_nt = Tensor::zeros(&ctx, &[12], DType::U32).unwrap();
    run(&ctx, |p| {
        ik::router_bucket_bf16_ex(
            &ctx,
            p,
            &tx,
            &qw,
            Some(&tbias),
            &f_ids,
            &f_w,
            &f_rk,
            &f_tiles,
            &f_nt,
            rows,
            h,
            e,
            k_exp,
            route_scale,
            Some((36, 72)),
        )
        .unwrap();
    });

    assert_eq!(f_ids.to_u32().unwrap(), u_ids.to_u32().unwrap());
    assert_close(&f_w.to_f32().unwrap(), &u_w.to_f32().unwrap(), 1e-5, 1e-5);
    assert_eq!(f_nt.to_u32().unwrap(), u_nt.to_u32().unwrap());

    // Fused single-row router_bf16 must be BIT-EXACT vs row 0 of router_bucket_bf16_ex!
    let tx0 = tx.view(0, &[1, h]).unwrap();
    let s_ids = Tensor::zeros(&ctx, &[k_exp], DType::U32).unwrap();
    let s_w = Tensor::zeros(&ctx, &[k_exp], DType::F32).unwrap();
    run(&ctx, |p| {
        ik::router_bf16(
            &ctx,
            p,
            &tx0,
            &qw,
            Some(&tbias),
            &s_ids,
            &s_w,
            h,
            e,
            k_exp,
            route_scale,
        )
        .unwrap();
    });
    assert_eq!(s_ids.to_u32().unwrap(), f_ids.to_u32().unwrap()[..k_exp]);
    assert_eq!(
        s_w.to_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f_w.to_f32().unwrap()[..k_exp].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

/// `router_bucket_bf16` places each expert's entries in entry order on every
/// run, as the CPU stable counting sort [`cref::moe_bucket`] does and as
/// `router_bucket` does. The bias puts a few experts in every row.
#[test]
fn router_bucket_bf16_places_entries_in_entry_order() {
    const REPEATS: usize = 32;
    let Some(ctx) = try_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(705);
    let h = 768usize;
    let (mut report, mut total) = (String::new(), 0);
    for (e, k_exp) in [(128usize, 8usize), (256, 16)] {
        let qw = bf16_qw(&ctx, &f32s(&mut rng, e * h, -0.2, 0.2), e, h);
        let mut bias = f32s(&mut rng, e, -0.05, 0.05);
        for b in &mut bias[..k_exp / 2] {
            *b += 2.0;
        }
        let tbias = Tensor::from_f32(&ctx, &bias, &[e]).unwrap();
        for rows in [2usize, 5, 8] {
            if ik::router_bucket_bf16_supported(&ctx, &qw, rows, h, e, k_exp).is_none()
            {
                eprintln!("skipping: this GPU does not run router_bucket_bf16");
                return;
            }
            let rows_k = rows * k_exp;
            let tx = Tensor::from_f32(
                &ctx,
                &f32s(&mut rng, rows * h, -1.0, 1.0),
                &[rows, h],
            )
            .unwrap();
            let (mut out_of_order, mut other_entries) = (0, 0);
            for _ in 0..REPEATS {
                let ids = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
                let w = Tensor::zeros(&ctx, &[rows_k], DType::F32).unwrap();
                let rk = Tensor::zeros(&ctx, &[rows_k], DType::U32).unwrap();
                let tiles = Tensor::zeros(&ctx, &[rows_k * 4], DType::U32).unwrap();
                let nt = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
                run(&ctx, |p| {
                    ik::router_bucket_bf16_ex(
                        &ctx,
                        p,
                        &tx,
                        &qw,
                        Some(&tbias),
                        &ids,
                        &w,
                        &rk,
                        &tiles,
                        &nt,
                        rows,
                        h,
                        e,
                        k_exp,
                        8.0,
                        None,
                    )
                    .unwrap();
                });
                let (want_rk, want_tiles) =
                    cref::moe_bucket(&ids.to_u32().unwrap(), e, 8);
                let n_tiles = nt.to_u32().unwrap()[0] as usize;
                assert_eq!(n_tiles, want_tiles.len(), "E={e} K={k_exp} rows={rows}");
                assert_eq!(
                    tiles.to_u32().unwrap()[..n_tiles * 4],
                    want_tiles.concat(),
                    "E={e} K={k_exp} rows={rows}"
                );
                let got_rk = rk.to_u32().unwrap();
                if got_rk != want_rk {
                    // Each tile with the reference's entries in another order,
                    // or a tile with an entry missing or doubled.
                    let same_entries = want_tiles.iter().all(|t| {
                        let span = t[1] as usize..(t[1] + t[2]) as usize;
                        let mut got = got_rk[span.clone()].to_vec();
                        got.sort_unstable();
                        got == want_rk[span]
                    });
                    if same_entries {
                        out_of_order += 1;
                    } else {
                        other_entries += 1;
                    }
                }
            }
            total += out_of_order + other_entries;
            report += &format!(
                " E={e} K={k_exp} rows={rows}: {out_of_order} reordered, {other_entries} other entries of {REPEATS};"
            );
        }
    }
    println!("router_bucket_bf16 runs out of entry order:{report}");
    assert_eq!(total, 0, "runs out of entry order:{report}");
}

#[test]
fn moe_down_sum_sconv4_matches_unfused_exact() {
    let Some(ctx) = try_ctx() else { return };
    let (h, ff, n_exp, k_exp) = (128usize, 128usize, 16usize, 8usize);
    let mut rng = StdRng::seed_from_u64(704);
    let situ = f32s(&mut rng, k_exp * ff, -1.0, 1.0);
    let exp_ids: Vec<u32> = (0..k_exp as u32).map(|i| (i * 2) % n_exp as u32).collect();
    let exp_w = f32s(&mut rng, k_exp, 0.05, 0.25);
    let w_raw = f32s(&mut rng, n_exp * h * ff, -0.2, 0.2);
    let conv_w = f32s(&mut rng, h * 4, -0.5, 0.5);
    let hist0 = f32s(&mut rng, 3 * h, -1.0, 1.0);
    let res = f32s(&mut rng, h, -1.0, 1.0);

    let t_situ = Tensor::from_f32(&ctx, &situ, &[k_exp, ff]).unwrap();
    let qw = f32_qw(&ctx, &w_raw, n_exp * h, ff);
    let t_ids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&exp_ids), &[k_exp], DType::U32)
            .unwrap();
    let t_w = Tensor::from_f32(&ctx, &exp_w, &[k_exp]).unwrap();
    let t_cw = Tensor::from_f32(&ctx, &conv_w, &[h, 4]).unwrap();
    let t_res = Tensor::from_f32(&ctx, &res, &[1, h]).unwrap();

    // Unfused: moe_down_sum -> short_conv_fused(n_conv=4, residual=Some).
    let u_moe = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    let u_hist = Tensor::from_f32(&ctx, &hist0, &[3, h]).unwrap();
    let u_cur = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    run(&ctx, |p| {
        ik::moe_down_sum(
            &ctx, p, &t_situ, &qw, &t_ids, &t_w, None, &u_moe, 1, k_exp, h,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        ik::short_conv_fused(
            &ctx,
            p,
            &u_moe,
            &t_cw,
            None,
            &u_hist,
            &u_cur,
            None,
            Some(&t_res),
            1,
            h,
            4,
            0,
        )
        .unwrap();
    });

    // Fused: moe_down_sum_sconv4.
    let f_hist = Tensor::from_f32(&ctx, &hist0, &[3, h]).unwrap();
    let f_cur = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    run(&ctx, |p| {
        ik::moe_down_sum_sconv4(
            &ctx,
            p,
            &t_situ,
            &qw,
            &t_ids,
            &t_w,
            None,
            &f_cur,
            Some((&t_cw, &f_hist, &t_res)),
            1,
            k_exp,
            h,
        )
        .unwrap();
    });

    // Verify output (within 1-2 ULP FMA contraction) and bit-exact history update + CPU short_conv check.
    assert_close(&f_cur.to_f32().unwrap(), &u_cur.to_f32().unwrap(), 1e-6, 1e-6);
    assert_eq!(f_hist.to_f32().unwrap(), u_hist.to_f32().unwrap());
    let mut cpu_hist = hist0.clone();
    let cpu_sconv = cref::short_conv(
        &u_moe.to_f32().unwrap(),
        &conv_w,
        None,
        &mut cpu_hist,
        1,
        h,
        4,
        0,
    );
    let cpu_cur: Vec<f32> = cpu_sconv.iter().zip(&res).map(|(a, b)| a + b).collect();
    assert_close(&f_cur.to_f32().unwrap(), &cpu_cur, 1e-5, 1e-5);

    // Also test the 2-rows/subgroup NVFP4 path (`KERNEL_inkling2_moe_down_sum_nvfp4`).
    let row_bytes_nvfp4 = GgmlType::Nvfp4.row_bytes(ff).unwrap();
    let mut nvfp4_bytes = vec![0u8; n_exp * h * row_bytes_nvfp4];
    for chunk in nvfp4_bytes.chunks_exact_mut(36) {
        for b in &mut chunk[..4] {
            *b = rng.gen_range(0x20u8..0x50u8);
        }
        for b in &mut chunk[4..] {
            *b = rng.gen_range(0u8..=255u8);
        }
    }
    let t_nv = Tensor::from_bytes(&ctx, &nvfp4_bytes, &[nvfp4_bytes.len()], DType::I8)
        .unwrap();
    let qw_nv = QWeight::new(t_nv, GgmlType::Nvfp4, ff, n_exp * h).unwrap();
    let u_moe_nv = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    let u_hist_nv = Tensor::from_f32(&ctx, &hist0, &[3, h]).unwrap();
    let u_cur_nv = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    run(&ctx, |p| {
        ik::moe_down_sum(
            &ctx, p, &t_situ, &qw_nv, &t_ids, &t_w, None, &u_moe_nv, 1, k_exp, h,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        ik::short_conv_fused(
            &ctx,
            p,
            &u_moe_nv,
            &t_cw,
            None,
            &u_hist_nv,
            &u_cur_nv,
            None,
            Some(&t_res),
            1,
            h,
            4,
            0,
        )
        .unwrap();
    });
    let f_hist_nv = Tensor::from_f32(&ctx, &hist0, &[3, h]).unwrap();
    let f_cur_nv = Tensor::zeros(&ctx, &[1, h], DType::F32).unwrap();
    run(&ctx, |p| {
        ik::moe_down_sum_sconv4(
            &ctx,
            p,
            &t_situ,
            &qw_nv,
            &t_ids,
            &t_w,
            None,
            &f_cur_nv,
            Some((&t_cw, &f_hist_nv, &t_res)),
            1,
            k_exp,
            h,
        )
        .unwrap();
    });
    assert_close(&f_cur_nv.to_f32().unwrap(), &u_cur_nv.to_f32().unwrap(), 1e-5, 1e-5);
    assert_eq!(f_hist_nv.to_f32().unwrap(), u_hist_nv.to_f32().unwrap());
}

#[test]
fn sample_f32_dyn_matches_static_step_exact() {
    let Some(ctx) = try_ctx() else { return };
    let vocab = 1024usize;
    let rows = 4usize;
    let mut rng = StdRng::seed_from_u64(705);
    let logits = f32s(&mut rng, rows * vocab, -4.0, 4.0);
    let t_logits = Tensor::from_f32(&ctx, &logits, &[rows, vocab]).unwrap();
    let scratch = SamplerScratch::new(&ctx, vocab).unwrap();
    let params = SamplingParams {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: 0x1234_5678_9abc_def0,
    };

    let step_gpu = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let out_static = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();
    let out_dyn = Tensor::zeros(&ctx, &[rows], DType::U32).unwrap();

    for step0 in [0usize, 7, 1024] {
        let steps: Vec<u32> = (0..rows).map(|r| (step0 + r) as u32).collect();
        step_gpu.write_bytes(bytemuck::cast_slice(&steps)).unwrap();
        run(&ctx, |p| {
            for r in 0..rows {
                let lv = t_logits.view(r * vocab, &[vocab]).unwrap();
                let ov = out_static.view(r, &[1]).unwrap();
                sample_f32(&ctx, p, &lv, &scratch, &params, step0 + r, &ov).unwrap();
                if r + 1 < rows {
                    p.memory_barrier().unwrap();
                }
            }
        });
        run(&ctx, |p| {
            for r in 0..rows {
                let lv = t_logits.view(r * vocab, &[vocab]).unwrap();
                let ov = out_dyn.view(r, &[1]).unwrap();
                let sv = step_gpu.view(r, &[1]).unwrap();
                let (sb, so) = sv.binding();
                sample_f32_dyn(
                    &ctx,
                    p,
                    &lv,
                    &scratch,
                    &params,
                    Param::Gpu(sb, so),
                    &ov,
                )
                .unwrap();
                if r + 1 < rows {
                    p.memory_barrier().unwrap();
                }
            }
        });
        assert_eq!(
            out_dyn.to_u32().unwrap(),
            out_static.to_u32().unwrap(),
            "sample_f32_dyn diverged from sample_f32 at step0={step0}"
        );
    }
}
