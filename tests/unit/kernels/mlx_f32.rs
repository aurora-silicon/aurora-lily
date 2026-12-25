use super::*;
use crate::kernels::glm53::{GemmLayout, GemvLayout, QWeight};
use crate::kernels::{deepseek4, gemma4, glm53, inkling2, qwen36};
use half::bf16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn tensor_from_u32(ctx: &MetalContext, data: &[u32], shape: &[usize]) -> Tensor {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    Tensor::from_bytes(ctx, &bytes, shape, DType::U32).unwrap()
}

fn tensor_from_bf16(ctx: &MetalContext, data: &[bf16], shape: &[usize]) -> Tensor {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    Tensor::from_bytes(ctx, &bytes, shape, DType::BF16).unwrap()
}

fn pack_mlx_affine_row(q: &[u32], bits: usize) -> Vec<u32> {
    assert!(q.len().is_multiple_of(32));
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity((q.len() / 32) * bits);
    for chunk in q.chunks_exact(32) {
        let mut words = vec![0u32; bits];
        for (j, &v) in chunk.iter().enumerate() {
            let bit = j * bits;
            let wi = bit / 32;
            let bo = bit % 32;
            let val = v & mask;
            words[wi] |= val << bo;
            if bo + bits > 32 {
                words[wi + 1] |= val >> (32 - bo);
            }
        }
        out.extend_from_slice(&words);
    }
    out
}

fn fp8_e4m3fn_to_f64(b: u8) -> f64 {
    let sign = if (b & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0x0F && man == 0x07 {
        f64::NAN
    } else if exp == 0 {
        sign * (man as f64) * 2.0f64.powi(-9)
    } else {
        sign * (1.0 + (man as f64) / 8.0) * 2.0f64.powi(exp as i32 - 7)
    }
}

fn ue8m0_to_f64(e: u8) -> f64 {
    if e == 255 { f64::NAN } else { 2.0f64.powi(e as i32 - 127) }
}

fn make_affine_quant(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    cols: usize,
    bits: usize,
    gs: usize,
) -> (QuantWeights, Vec<f64>) {
    let mask = (1u32 << bits) - 1;
    let words_per_row = (cols / 32) * bits;
    let groups = cols / gs;
    let mut codes = Vec::with_capacity(rows * words_per_row);
    let mut scales = Vec::with_capacity(rows * groups);
    let mut biases = Vec::with_capacity(rows * groups);
    let mut ref_w = vec![0.0f64; rows * cols];

    let q_scale = 1.0f32 / (mask.max(1) as f32);
    for r in 0..rows {
        let mut row_q = Vec::with_capacity(cols);
        for g in 0..groups {
            let s = bf16::from_f32(rng.gen_range(0.05f32..0.35f32) * q_scale);
            let b = bf16::from_f32(rng.gen_range(-0.15f32..0.15f32));
            scales.push(s);
            biases.push(b);
            let sf = s.to_f32() as f64;
            let bf = b.to_f32() as f64;
            for j in 0..gs {
                let q = rng.gen_range(0..=mask);
                row_q.push(q);
                ref_w[r * cols + g * gs + j] = sf * (q as f64) + bf;
            }
        }
        codes.extend_from_slice(&pack_mlx_affine_row(&row_q, bits));
    }

    let codes_t = tensor_from_u32(ctx, &codes, &[rows, words_per_row]);
    let scales_t = tensor_from_bf16(ctx, &scales, &[rows, groups]);
    let biases_t = tensor_from_bf16(ctx, &biases, &[rows, groups]);
    (
        QuantWeights {
            codes: codes_t,
            scales: scales_t,
            biases: biases_t,
            group_size: gs,
            bits,
            lora: None,
        },
        ref_w,
    )
}

fn make_mxfp8_quant(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    cols: usize,
    i8_codes: bool,
) -> (QuantWeights, Vec<f64>) {
    assert!(cols.is_multiple_of(32));
    let groups = cols / 32;
    let mut code_bytes = Vec::with_capacity(rows * cols);
    let mut scale_bytes = Vec::with_capacity(rows * groups);
    let mut ref_w = vec![0.0f64; rows * cols];

    for r in 0..rows {
        for g in 0..groups {
            // Avoid NaN codes/scales in general dot-product tests (tested separately)
            // and keep exponents in realistic neural-net weight scale (2^-12..=2^-7,
            // |w| <= 3.5) so F32 vs F64 cancellation stays well below 1e-4.
            let e = rng.gen_range(115u8..=120u8);
            scale_bytes.push(e);
            let sf = ue8m0_to_f64(e);
            for j in 0..32 {
                let mut b: u8 = rng.r#gen();
                while (b & 0x7F) == 0x7F {
                    b = rng.r#gen();
                }
                code_bytes.push(b);
                ref_w[r * cols + g * 32 + j] = fp8_e4m3fn_to_f64(b) * sf;
            }
        }
    }

    let codes_t = if i8_codes {
        Tensor::from_bytes(ctx, &code_bytes, &[rows, cols], DType::I8).unwrap()
    } else {
        let words: Vec<u32> = code_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        tensor_from_u32(ctx, &words, &[rows, cols / 4])
    };
    let scales_t =
        Tensor::from_bytes(ctx, &scale_bytes, &[rows, groups], DType::I8).unwrap();
    let empty_biases = Tensor::zeros(ctx, &[0], DType::BF16).unwrap();
    (
        QuantWeights {
            codes: codes_t,
            scales: scales_t,
            biases: empty_biases,
            group_size: 32,
            bits: 8,
            lora: None,
        },
        ref_w,
    )
}

fn run_pass(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>) -> Result<()>) {
    let pass = ctx.begin_concurrent().unwrap();
    f(&pass).unwrap();
    pass.commit().unwrap().wait().unwrap();
}

fn assert_close_f64(got: &[f32], want: &[f64], atol: f64, rtol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_err = 0.0f64;
    let mut max_rel = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let gf = g as f64;
        if w.is_nan() {
            assert!(gf.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            continue;
        }
        let err = (gf - w).abs();
        let lim = atol + rtol * w.abs();
        max_err = max_err.max(err);
        if w.abs() > 0.0 {
            max_rel = max_rel.max(err / w.abs());
        }
        assert!(
            err <= lim,
            "{label}[{i}]: got={g} want={w} err={err} lim={lim} (max_err={max_err}, max_rel={max_rel})"
        );
    }
}

fn f64_silu_act(g: f64, u: f64, limit: f64, we: f64) -> f64 {
    let (g, u) =
        if limit > 1e-6 { (g.min(limit), u.clamp(-limit, limit)) } else { (g, u) };
    we * (g * u / (1.0 + (-g).exp()))
}

fn f64_geglu_act(g: f64, u: f64, we: f64) -> f64 {
    let c = 0.797_884_560_802_865_4_f64;
    let gelu = 0.5 * g * (1.0 + (c * g * (1.0 + 0.044_715 * g * g)).tanh());
    we * gelu * u
}

fn all_formats(
    ctx: &MetalContext,
    rng: &mut StdRng,
    rows: usize,
    cols: usize,
) -> Vec<(String, QuantWeights, Vec<f64>)> {
    let mut out = Vec::new();
    for bits in [2, 3, 4, 5, 6, 8] {
        for gs in [32, 64, 128] {
            if cols.is_multiple_of(gs) {
                let (qw, ref_w) = make_affine_quant(ctx, rng, rows, cols, bits, gs);
                out.push((format!("q{bits}_gs{gs}"), qw, ref_w));
            }
        }
    }
    let (mx_u32, mx_ref) = make_mxfp8_quant(ctx, rng, rows, cols, false);
    out.push(("mxfp8_u32".into(), mx_u32, mx_ref));
    let (mx_i8, mx_i8_ref) = make_mxfp8_quant(ctx, rng, rows, cols, true);
    out.push(("mxfp8_i8".into(), mx_i8, mx_i8_ref));
    out
}

#[test]
fn mlx_f32_gemv_all_formats_row_invariant_and_glm53_dispatch() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x5A17_0001);
    let n = 19;
    let k = 256;
    let max_m = 17;

    let x_vec: Vec<f32> =
        (0..max_m * k).map(|_| rng.gen_range(-1.5f32..1.5f32)).collect();
    let x_full = Tensor::from_f32(&ctx, &x_vec, &[max_m, k]).unwrap();

    for (tag, qw, ref_w) in all_formats(&ctx, &mut rng, n, k) {
        let w = QWeight::from_mlx(qw.clone()).unwrap();
        assert!(!glm53::gemm_bx_takes(&w), "{tag}: gemm_bx_takes must be false");
        assert!(
            !glm53::gemm_bx_with_takes(&w),
            "{tag}: gemm_bx_with_takes must be false"
        );
        assert!(
            !qwen36::gemv_q8_0_k4096_takes(&w),
            "{tag}: qwen36 k4096 takes must be false"
        );
        assert!(
            !qwen36::gemv_k2048_takes(&w),
            "{tag}: qwen36 k2048 takes must be false"
        );

        let mut row0_ref_bits: Option<Vec<u32>> = None;
        for m in [1usize, 4, 8, 17] {
            let x_m = x_full.view(0, &[m, k]).unwrap();
            let y_m = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            if m == 17 {
                run_pass(&ctx, |p| glm53::gemm(&ctx, p, &w, &x_m, &y_m, m));
            } else {
                run_pass(&ctx, |p| glm53::gemv(&ctx, p, &w, &x_m, &y_m, m));
            }
            let got = y_m.to_f32().unwrap();
            let mut want = vec![0.0f64; m * n];
            for i in 0..m {
                for r in 0..n {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += ref_w[r * k + c] * (x_vec[i * k + c] as f64);
                    }
                    want[i * n + r] = acc;
                }
            }
            assert_close_f64(&got, &want, 1e-4, 1e-4, &format!("gemv/{tag}/m={m}"));

            let bits0: Vec<u32> = got[..n].iter().map(|v| v.to_bits()).collect();
            if let Some(ref prev) = row0_ref_bits {
                assert_eq!(
                    &bits0, prev,
                    "{tag}: row 0 not bit-exact across m=1 vs m={m}"
                );
            } else {
                row0_ref_bits = Some(bits0);
            }
        }

        // Strided gemv_with (x_group < n, padded ldx/ldy), gemm_with batches,
        // and gemv_sets/gemv_sets_r2.
        if tag == "q4_gs64" || tag == "mxfp8_u32" {
            let x_group = 6;
            let xg_cnt = n.div_ceil(x_group);
            let ldx = xg_cnt * k + 16;
            let ldy = n + 7;
            let m = 5;
            let x_pad_data: Vec<f32> =
                (0..m * ldx).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
            let x_pad = Tensor::from_f32(&ctx, &x_pad_data, &[m, ldx]).unwrap();
            let y_pad = Tensor::zeros(&ctx, &[m, ldy], DType::F32).unwrap();
            let layout = GemvLayout { x_group, x_row_stride: ldx, y_row_stride: ldy };
            run_pass(&ctx, |p| {
                glm53::gemv_with(&ctx, p, &w, &x_pad, &y_pad, m, layout)
            });
            let got_pad = y_pad.to_f32().unwrap();
            for i in 0..m {
                for r in 0..n {
                    let g = r / x_group;
                    let mut want = 0.0f64;
                    for c in 0..k {
                        want +=
                            ref_w[r * k + c] * (x_pad_data[i * ldx + g * k + c] as f64);
                    }
                    let got_v = got_pad[i * ldy + r] as f64;
                    assert!(
                        (got_v - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                        "gemv_with/{tag}[{i},{r}]: got={got_v} want={want}"
                    );
                }
            }

            // Batched gemm_with (2 batches splitting n rows into 8+8).
            let batch_n = 8;
            let batches = 2;
            let y_b =
                Tensor::zeros(&ctx, &[batches * m * batch_n], DType::F32).unwrap();
            let gl = GemmLayout {
                ldx: k,
                ldy: batch_n,
                batches,
                x_batch: 0,
                w_batch: batch_n,
                y_batch: m * batch_n,
            };
            run_pass(&ctx, |p| {
                glm53::gemm_with(&ctx, p, &w, &x_full, &y_b, m, batch_n, gl)
            });
            let got_b = y_b.to_f32().unwrap();
            for b in 0..batches {
                for i in 0..m {
                    for r in 0..batch_n {
                        let wr = b * batch_n + r;
                        let mut want = 0.0f64;
                        for c in 0..k {
                            want += ref_w[wr * k + c] * (x_vec[i * k + c] as f64);
                        }
                        let got_v = got_b[b * m * batch_n + i * batch_n + r] as f64;
                        assert!(
                            (got_v - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                            "gemm_with/{tag}[b={b},{i},{r}]: got={got_v} want={want}"
                        );
                    }
                }
            }

            // gemv_sets and gemv_sets_r2 with two views sharing x.
            let w0 = QWeight::from_mlx(qw.view_rows(0, 7).unwrap()).unwrap();
            let w1 = QWeight::from_mlx(qw.view_rows(7, 9).unwrap()).unwrap();
            let y0 = Tensor::zeros(&ctx, &[3, 7], DType::F32).unwrap();
            let y1 = Tensor::zeros(&ctx, &[3, 9], DType::F32).unwrap();
            run_pass(&ctx, |p| {
                glm53::gemv_sets(&ctx, p, &[(&w0, &y0), (&w1, &y1)], &x_full, 3)
            });
            let got0 = y0.to_f32().unwrap();
            let got1 = y1.to_f32().unwrap();
            let y0_r2 = Tensor::zeros(&ctx, &[3, 7], DType::F32).unwrap();
            let y1_r2 = Tensor::zeros(&ctx, &[3, 9], DType::F32).unwrap();
            run_pass(&ctx, |p| {
                glm53::gemv_sets_r2(
                    &ctx,
                    p,
                    &[(&w0, &y0_r2), (&w1, &y1_r2)],
                    &x_full,
                    3,
                )
            });
            assert_eq!(got0, y0_r2.to_f32().unwrap(), "{tag}: gemv_sets vs r2");
            assert_eq!(got1, y1_r2.to_f32().unwrap(), "{tag}: gemv_sets vs r2");
        }
    }
}

#[test]
fn mlx_f32_embed_all_formats_and_backends() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x5A17_0002);
    let vocab = 12;
    let h = 128;
    let ids_vec = [0u32, 5, 11, 2];
    let m = ids_vec.len();
    let ids_t = tensor_from_u32(&ctx, &ids_vec, &[m]);
    let gemma_scale = (h as f32).sqrt();

    for (tag, qw, ref_w) in all_formats(&ctx, &mut rng, vocab, h) {
        let w = QWeight::from_mlx(qw).unwrap();

        let want_1: Vec<f64> = ids_vec
            .iter()
            .flat_map(|&id| {
                ref_w[(id as usize) * h..(id as usize + 1) * h].iter().copied()
            })
            .collect();
        let want_s: Vec<f64> =
            want_1.iter().map(|v| v * (gemma_scale as f64)).collect();
        let want_4: Vec<f64> = ids_vec
            .iter()
            .flat_map(|&id| {
                let row = &ref_w[(id as usize) * h..(id as usize + 1) * h];
                std::iter::repeat_n(row, 4).flatten().copied()
            })
            .collect();

        let o_g4 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
        run_pass(&ctx, |p| gemma4::embed(&ctx, p, &w, &ids_t, &o_g4, m, gemma_scale));
        assert_close_f64(
            &o_g4.to_f32().unwrap(),
            &want_s,
            1e-5,
            1e-5,
            &format!("g4_embed/{tag}"),
        );

        let o_q36 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
        run_pass(&ctx, |p| qwen36::embed(&ctx, p, &w, &ids_t, &o_q36, m));
        assert_close_f64(
            &o_q36.to_f32().unwrap(),
            &want_1,
            1e-5,
            1e-5,
            &format!("q36_embed/{tag}"),
        );

        let o_ink = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
        run_pass(&ctx, |p| inkling2::embed(&ctx, p, &ids_t, &w, &o_ink, m));
        assert_close_f64(
            &o_ink.to_f32().unwrap(),
            &want_1,
            1e-5,
            1e-5,
            &format!("ink_embed/{tag}"),
        );

        let o_glm = Tensor::zeros(&ctx, &[m, 4, h], DType::F32).unwrap();
        run_pass(&ctx, |p| glm53::embed(&ctx, p, &w, &ids_t, &o_glm, m));
        assert_close_f64(
            &o_glm.to_f32().unwrap(),
            &want_4,
            1e-5,
            1e-5,
            &format!("glm_embed/{tag}"),
        );

        let o_ds4 = Tensor::zeros(&ctx, &[m, 4, h], DType::F32).unwrap();
        run_pass(&ctx, |p| deepseek4::embed(&ctx, p, &w, &ids_t, &o_ds4, m));
        assert_close_f64(
            &o_ds4.to_f32().unwrap(),
            &want_4,
            1e-5,
            1e-5,
            &format!("ds4_embed/{tag}"),
        );
    }
}

#[test]
fn mlx_f32_mxfp8_edge_exponents() {
    let ctx = MetalContext::new().unwrap();
    let k = 64;
    let n = 2;
    let mut codes = vec![0x7Eu8; n * k]; // max finite E4M3FN = +448.0
    // Row 0 blk 0: e = 0 -> 2^-127 (448 * 2^-127 = 2.63e-36, must NOT flush to 0)
    // Row 0 blk 1: e = 255 -> NaN
    // Row 1 blk 0: e = 127 -> 1.0, code 0x7F -> NaN at index 0
    codes[k] = 0x7F;
    let scales = vec![0u8, 255u8, 127u8, 127u8];
    let code_words: Vec<u32> = codes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let qw = QuantWeights {
        codes: tensor_from_u32(&ctx, &code_words, &[n, k / 4]),
        scales: Tensor::from_bytes(&ctx, &scales, &[n, k / 32], DType::I8).unwrap(),
        biases: Tensor::zeros(&ctx, &[0], DType::BF16).unwrap(),
        group_size: 32,
        bits: 8,
        lora: None,
    };

    let ids = tensor_from_u32(&ctx, &[0u32, 1u32], &[2]);
    let out = Tensor::zeros(&ctx, &[2, k], DType::F32).unwrap();
    run_pass(&ctx, |p| embed(&ctx, p, &qw, &ids, &out, 2, 1.0, 1));
    let got = out.to_f32().unwrap();
    let expected_sub = (448.0f64 * 2.0f64.powi(-127)) as f32;
    assert_eq!(got[0], expected_sub, "e=0 normal product must not FTZ");
    assert!(got[32].is_nan(), "e=255 must produce NaN");
    assert!(got[k].is_nan(), "E4M3FN 0x7F must produce NaN");

    // GEMV check on the same tensor: row 0 blk 1 has e = 255 (NaN), so even
    // with x[32..64] == 0.0, 0.0 * NaN propagates NaN; row 1 has code 0x7F -> NaN.
    let mut x_data = vec![0.0f32; k];
    for v in &mut x_data[..32] {
        *v = 1.0;
    }
    let x = Tensor::from_f32(&ctx, &x_data, &[1, k]).unwrap();
    let y = Tensor::zeros(&ctx, &[1, n], DType::F32).unwrap();
    let w = QWeight::from_mlx(qw).unwrap();
    run_pass(&ctx, |p| glm53::gemv(&ctx, p, &w, &x, &y, 1));
    let y_got = y.to_f32().unwrap();
    assert!(y_got[0].is_nan(), "MXFP8 GEMV with e=255 scale must yield NaN");
    assert!(y_got[1].is_nan(), "MXFP8 GEMV with 0x7F NaN code must yield NaN");

    // Separate finite GEMV tensor: row 0 blk 0 has e = 0 (2^-127), blk 1 has
    // finite e = 127 (1.0) with x = 0.0 so the dot is purely the e = 0 block
    // and must not FTZ.
    let finite_codes = vec![0x7Eu8; k];
    let finite_words: Vec<u32> = finite_codes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let qw_finite = QuantWeights {
        codes: tensor_from_u32(&ctx, &finite_words, &[1, k / 4]),
        scales: Tensor::from_bytes(&ctx, &[0u8, 127u8], &[1, k / 32], DType::I8)
            .unwrap(),
        biases: Tensor::zeros(&ctx, &[0], DType::BF16).unwrap(),
        group_size: 32,
        bits: 8,
        lora: None,
    };
    let w_finite = QWeight::from_mlx(qw_finite).unwrap();
    let y_finite = Tensor::zeros(&ctx, &[1, 1], DType::F32).unwrap();
    run_pass(&ctx, |p| glm53::gemv(&ctx, p, &w_finite, &x, &y_finite, 1));
    let expected_dot = (32.0f64 * 448.0 * 2.0f64.powi(-127)) as f32;
    assert_eq!(
        y_finite.to_f32().unwrap()[0],
        expected_dot,
        "MXFP8 GEMV e=0 product must not FTZ"
    );
}

#[test]
fn mlx_f32_moe_all_formats_and_backends() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x5A17_0003);
    let experts = 4;
    let h = 128;
    let ff = 128;
    let m = 3;
    let used = 2;

    let x_vec: Vec<f32> = (0..m * h).map(|_| rng.gen_range(-0.8f32..0.8f32)).collect();
    let add_vec: Vec<f32> =
        (0..m * h).map(|_| rng.gen_range(-0.5f32..0.5f32)).collect();
    let sel_vec: Vec<u32> = vec![0, 2, 1, 3, 2, 0];
    let wt_vec: Vec<f32> = vec![0.6, 0.4, 0.3, 0.7, 0.55, 0.45];

    let x_t = Tensor::from_f32(&ctx, &x_vec, &[m, h]).unwrap();
    let sel_t = tensor_from_u32(&ctx, &sel_vec, &[m, used]);
    let wt_t = Tensor::from_f32(&ctx, &wt_vec, &[m, used]).unwrap();

    for (tag, g_qw, g_ref) in all_formats(&ctx, &mut rng, experts * ff, h) {
        let bits = g_qw.bits;
        let gs = g_qw.group_size;
        let is_mxfp8 = g_qw.mode() == QuantMode::Mxfp8;
        let (u_qw, u_ref) = if is_mxfp8 {
            make_mxfp8_quant(&ctx, &mut rng, experts * ff, h, false)
        } else {
            make_affine_quant(&ctx, &mut rng, experts * ff, h, bits, gs)
        };
        let (d_qw, d_ref) = if is_mxfp8 {
            make_mxfp8_quant(&ctx, &mut rng, experts * h, ff, false)
        } else {
            make_affine_quant(&ctx, &mut rng, experts * h, ff, bits, gs)
        };
        let (gu_qw, gu_ref) = if is_mxfp8 {
            make_mxfp8_quant(&ctx, &mut rng, experts * 2 * ff, h, false)
        } else {
            make_affine_quant(&ctx, &mut rng, experts * 2 * ff, h, bits, gs)
        };

        let gw = QWeight::from_mlx(g_qw).unwrap();
        let uw = QWeight::from_mlx(u_qw).unwrap();
        let dw = QWeight::from_mlx(d_qw).unwrap();
        let guw = QWeight::from_mlx(gu_qw).unwrap();

        // Reject F16 paired xh entry points cleanly for MLX weights.
        let dummy_f16 = Tensor::zeros(&ctx, &[m * h], DType::F16).unwrap();
        let dummy_mid = Tensor::zeros(&ctx, &[m * used * ff], DType::F32).unwrap();
        let dummy_mid_h = Tensor::zeros(&ctx, &[m * used * ff], DType::F16).unwrap();
        let dummy_out = Tensor::zeros(&ctx, &[m * h], DType::F32).unwrap();
        run_pass(&ctx, |p| {
            assert!(
                glm53::moe_gate_up_xh(
                    &ctx, p, &gw, &uw, ff, &dummy_f16, &sel_t, &wt_t, &dummy_mid, m,
                    used, 0.0,
                )
                .is_err()
            );
            assert!(
                gemma4::moe_gate_up_xh(
                    &ctx,
                    p,
                    &guw,
                    ff,
                    &dummy_f16,
                    &sel_t,
                    &dummy_mid,
                    &dummy_mid_h,
                    m,
                    used,
                )
                .is_err()
            );
            assert!(
                gemma4::moe_down_xh(
                    &ctx,
                    p,
                    &dw,
                    h,
                    &dummy_mid_h,
                    &sel_t,
                    &wt_t,
                    &dummy_out,
                    m,
                    used,
                )
                .is_err()
            );
            Ok(())
        });

        // 1) GLM 5.3 SwiGLU (with clamp limit=0.25) + moe_down with in-place add.
        let limit = 0.25f32;
        let mid_glm = Tensor::zeros(&ctx, &[m * used, ff], DType::F32).unwrap();
        run_pass(&ctx, |p| {
            glm53::moe_gate_up(
                &ctx, p, &gw, &uw, ff, &x_t, &sel_t, &wt_t, &mid_glm, m, used, limit,
            )
        });
        let mut want_mid_glm = vec![0.0f64; m * used * ff];
        for i in 0..m {
            for s in 0..used {
                let pair = i * used + s;
                let e = sel_vec[pair] as usize;
                let we = wt_vec[pair] as f64;
                for r in 0..ff {
                    let mut gv = 0.0f64;
                    let mut uv = 0.0f64;
                    for c in 0..h {
                        let xv = x_vec[i * h + c] as f64;
                        gv += g_ref[(e * ff + r) * h + c] * xv;
                        uv += u_ref[(e * ff + r) * h + c] * xv;
                    }
                    want_mid_glm[pair * ff + r] =
                        f64_silu_act(gv, uv, limit as f64, we);
                }
            }
        }
        assert_close_f64(
            &mid_glm.to_f32().unwrap(),
            &want_mid_glm,
            1e-4,
            1e-4,
            &format!("glm_moe_gu/{tag}"),
        );

        let out_glm = Tensor::from_f32(&ctx, &add_vec, &[m, h]).unwrap();
        run_pass(&ctx, |p| {
            glm53::moe_down(
                &ctx,
                p,
                &dw,
                h,
                &mid_glm,
                &sel_t,
                Some(&out_glm),
                &out_glm,
                m,
                used,
            )
        });
        let mut want_out_glm = vec![0.0f64; m * h];
        for i in 0..m {
            for r in 0..h {
                let mut acc = 0.0f64;
                for s in 0..used {
                    let pair = i * used + s;
                    let e = sel_vec[pair] as usize;
                    for c in 0..ff {
                        acc +=
                            d_ref[(e * h + r) * ff + c] * want_mid_glm[pair * ff + c];
                    }
                }
                want_out_glm[i * h + r] = acc + add_vec[i * h + r] as f64;
            }
        }
        assert_close_f64(
            &out_glm.to_f32().unwrap(),
            &want_out_glm,
            1e-4,
            1e-4,
            &format!("glm_moe_dn/{tag}"),
        );

        // 2) Gemma 4 fused gate_up GeGLU + weighted moe_down.
        let mid_g4 = Tensor::zeros(&ctx, &[m * used, ff], DType::F32).unwrap();
        run_pass(&ctx, |p| {
            gemma4::moe_gate_up(&ctx, p, &guw, ff, &x_t, &sel_t, &mid_g4, m, used)
        });
        let mut want_mid_g4 = vec![0.0f64; m * used * ff];
        for i in 0..m {
            for s in 0..used {
                let pair = i * used + s;
                let e = sel_vec[pair] as usize;
                for r in 0..ff {
                    let mut gv = 0.0f64;
                    let mut uv = 0.0f64;
                    for c in 0..h {
                        let xv = x_vec[i * h + c] as f64;
                        gv += gu_ref[(e * 2 * ff + r) * h + c] * xv;
                        uv += gu_ref[(e * 2 * ff + ff + r) * h + c] * xv;
                    }
                    want_mid_g4[pair * ff + r] = f64_geglu_act(gv, uv, 1.0);
                }
            }
        }
        assert_close_f64(
            &mid_g4.to_f32().unwrap(),
            &want_mid_g4,
            1e-4,
            1e-4,
            &format!("g4_moe_gu/{tag}"),
        );

        let out_g4 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
        run_pass(&ctx, |p| {
            gemma4::moe_down(&ctx, p, &dw, h, &mid_g4, &sel_t, &wt_t, &out_g4, m, used)
        });
        let mut want_out_g4 = vec![0.0f64; m * h];
        for i in 0..m {
            for r in 0..h {
                let mut acc = 0.0f64;
                for s in 0..used {
                    let pair = i * used + s;
                    let e = sel_vec[pair] as usize;
                    let sc = wt_vec[pair] as f64;
                    let mut dot = 0.0f64;
                    for c in 0..ff {
                        dot += d_ref[(e * h + r) * ff + c] * want_mid_g4[pair * ff + c];
                    }
                    acc += sc * dot;
                }
                want_out_g4[i * h + r] = acc;
            }
        }
        assert_close_f64(
            &out_g4.to_f32().unwrap(),
            &want_out_g4,
            1e-4,
            1e-4,
            &format!("g4_moe_dn/{tag}"),
        );

        // 3) Qwen 3.6 SwiGLU (no clamp) + unweighted moe_down.
        let mid_q36 = Tensor::zeros(&ctx, &[m * used, ff], DType::F32).unwrap();
        run_pass(&ctx, |p| {
            qwen36::moe_gate_up(
                &ctx, p, &gw, &uw, ff, &x_t, &sel_t, &wt_t, &mid_q36, m, used,
            )
        });
        let mut want_mid_q36 = vec![0.0f64; m * used * ff];
        for i in 0..m {
            for s in 0..used {
                let pair = i * used + s;
                let e = sel_vec[pair] as usize;
                let we = wt_vec[pair] as f64;
                for r in 0..ff {
                    let mut gv = 0.0f64;
                    let mut uv = 0.0f64;
                    for c in 0..h {
                        let xv = x_vec[i * h + c] as f64;
                        gv += g_ref[(e * ff + r) * h + c] * xv;
                        uv += u_ref[(e * ff + r) * h + c] * xv;
                    }
                    want_mid_q36[pair * ff + r] = f64_silu_act(gv, uv, 0.0, we);
                }
            }
        }
        assert_close_f64(
            &mid_q36.to_f32().unwrap(),
            &want_mid_q36,
            1e-4,
            1e-4,
            &format!("q36_moe_gu/{tag}"),
        );

        let out_q36 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
        run_pass(&ctx, |p| {
            qwen36::moe_down(&ctx, p, &dw, h, &mid_q36, &sel_t, &out_q36, m, used)
        });
        let mut want_out_q36 = vec![0.0f64; m * h];
        for i in 0..m {
            for r in 0..h {
                let mut acc = 0.0f64;
                for s in 0..used {
                    let pair = i * used + s;
                    let e = sel_vec[pair] as usize;
                    for c in 0..ff {
                        acc +=
                            d_ref[(e * h + r) * ff + c] * want_mid_q36[pair * ff + c];
                    }
                }
                want_out_q36[i * h + r] = acc;
            }
        }
        assert_close_f64(
            &out_q36.to_f32().unwrap(),
            &want_out_q36,
            1e-4,
            1e-4,
            &format!("q36_moe_dn/{tag}"),
        );
    }
}
