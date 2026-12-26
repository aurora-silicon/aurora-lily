use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::{
    assert_close, eg2_attention, eg2_gelu_tanh, eg2_mean_pool, eg2_rmsnorm_row,
    eg2_rope_neox,
};
use crate::gguf::dequantize;

fn ctx() -> MetalContext {
    MetalContext::new().expect("Vulkan MetalContext")
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn put_f16(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
}

fn random_blocks(rng: &mut StdRng, ty: GgmlType, values: usize) -> Vec<u8> {
    let nb = values / ty.block_values();
    let bb = ty.block_bytes();
    let mut b: Vec<u8> = (0..nb * bb).map(|_| rng.r#gen()).collect();
    for blk in b.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q8_0 => put_f16(blk, 0, rng.gen_range(0.002..0.02)),
            GgmlType::Q4K | GgmlType::Q5K => {
                put_f16(blk, 0, rng.gen_range(0.002..0.01));
                put_f16(blk, 2, rng.gen_range(0.002..0.01));
            }
            GgmlType::Q6K => put_f16(blk, 208, rng.gen_range(0.001..0.01)),
            GgmlType::Q4_0 => put_f16(blk, 0, rng.gen_range(0.002..0.02)),
            GgmlType::Bf16 => {
                blk.copy_from_slice(
                    &bf16::from_f32(rng.gen_range(-0.2..0.2)).to_bits().to_le_bytes(),
                );
            }
            GgmlType::F16 => {
                blk.copy_from_slice(
                    &f16::from_f32(rng.gen_range(-0.2..0.2)).to_bits().to_le_bytes(),
                );
            }
            GgmlType::F32 => {
                blk.copy_from_slice(&rng.gen_range(-0.2f32..0.2).to_le_bytes());
            }
            other => panic!("unexpected test type {other:?}"),
        }
    }
    b
}

fn matmul_f32(w: &[f32], x: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0f32;
            for l in 0..k {
                sum += x[r * k + l] * w[c * k + l];
            }
            y[r * n + c] = sum;
        }
    }
    y
}

fn u32_tensor(ctx: &MetalContext, data: &[u32]) -> Tensor {
    Tensor::from_bytes(ctx, bytemuck::cast_slice(data), &[data.len()], DType::U32)
        .unwrap()
}

fn f16_tensor(ctx: &MetalContext, data: &[f32], shape: &[usize]) -> Tensor {
    let halfs: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&halfs), shape, DType::F16).unwrap()
}

fn bf16_round_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect()
}

fn gm_round_vec(v: &[f32]) -> Vec<f32> {
    bf16_round_vec(v)
}

fn f16_round_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| f16::from_f32(x).to_f32()).collect()
}

fn deq(raw: &[u8], ty: GgmlType, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    dequantize(ty, raw, &mut out).unwrap();
    out
}

fn bf16_tensor(ctx: &MetalContext, data: &[f32], shape: &[usize]) -> Tensor {
    let b: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&b), shape, DType::BF16).unwrap()
}

#[test]
fn embed_and_scale_matches_cpu_across_types() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(1);
    let vocab = 128;
    let h = 512;
    let tokens = [0u32, 7, 63, 127];
    let scale = (h as f32).sqrt();
    for ty in [
        GgmlType::Bf16,
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ] {
        let raw = random_blocks(&mut rng, ty, vocab * h);
        let qw = glm53::QWeight::from_bytes(&ctx, &raw, ty, h, vocab).unwrap();
        let cpu_table = deq(&raw, ty, vocab * h);
        let expected: Vec<f32> = tokens
            .iter()
            .flat_map(|&tok| {
                let row = &cpu_table[tok as usize * h..(tok as usize + 1) * h];
                row.iter().map(|&v| v * scale)
            })
            .collect();

        let tok_t = u32_tensor(&ctx, &tokens);
        let out_f32 = Tensor::zeros(&ctx, &[tokens.len(), h], DType::F32).unwrap();
        let out_bf16 = Tensor::zeros(&ctx, &[tokens.len(), h], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        embed(&ctx, &pass, &qw, &tok_t, &out_f32, &out_bf16, tokens.len(), scale)
            .unwrap();
        pass.commit_wait().unwrap();

        assert_close(&out_f32.to_f32().unwrap(), &expected, 1e-4, 1e-4);
        assert_close(
            &out_bf16.to_f32().unwrap(),
            &bf16_round_vec(&expected),
            2e-2,
            2e-2,
        );
    }
}

#[test]
fn ple_norm_transpose_and_mean_pool_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(2);
    let m = 7;
    let n_layer = 6;
    let ple_dim = 512;
    let hidden = 512;
    let eps = 1e-6;
    let inv_sqrt_h = 1.0 / (hidden as f32).sqrt();

    let raw = f32s(&mut rng, m * n_layer * ple_dim, -2.0, 2.0);
    let nw = f32s(&mut rng, ple_dim, 0.5, 10.0);
    let mut exp_ple = vec![0.0f32; n_layer * m * ple_dim];
    for r in 0..m {
        for il in 0..n_layer {
            let src =
                &raw[(r * n_layer + il) * ple_dim..(r * n_layer + il + 1) * ple_dim];
            let scaled: Vec<f32> = src.iter().map(|&v| v * inv_sqrt_h).collect();
            let normed = eg2_rmsnorm_row(&scaled, Some(&nw), eps);
            exp_ple[(il * m + r) * ple_dim..(il * m + r + 1) * ple_dim]
                .copy_from_slice(&normed);
        }
    }

    let raw_t = Tensor::from_f32(&ctx, &raw, &[m, n_layer, ple_dim]).unwrap();
    let nw_t = Tensor::from_f32(&ctx, &nw, &[ple_dim]).unwrap();
    let out_t = Tensor::zeros(&ctx, &[n_layer, m, ple_dim], DType::F32).unwrap();

    let seq_starts = [0u32, 1, 4, 7];
    let b = seq_starts.len() - 1;
    let h_in = f32s(&mut rng, m * hidden, -2.0, 2.0);
    let exp_pool = eg2_mean_pool(&h_in, &seq_starts, hidden);

    let h_t = Tensor::from_f32(&ctx, &h_in, &[m, hidden]).unwrap();
    let starts_t = u32_tensor(&ctx, &seq_starts);
    let pool_f32 = Tensor::zeros(&ctx, &[b, hidden], DType::F32).unwrap();
    let pool_bf16 = Tensor::zeros(&ctx, &[b, hidden], DType::BF16).unwrap();

    let pass = ctx.begin().unwrap();
    ple_norm_transpose(
        &ctx, &pass, &raw_t, &nw_t, &out_t, n_layer, ple_dim, m, inv_sqrt_h, eps,
    )
    .unwrap();
    mean_pool(&ctx, &pass, &h_t, &starts_t, &pool_f32, &pool_bf16, hidden, b).unwrap();
    pass.commit_wait().unwrap();

    assert_close(&out_t.to_f32().unwrap(), &exp_ple, 1e-4, 1e-4);
    assert_close(&pool_f32.to_f32().unwrap(), &exp_pool, 1e-5, 1e-5);
    assert_close(&pool_bf16.to_f32().unwrap(), &bf16_round_vec(&exp_pool), 2e-2, 1e-2);
}

#[test]
fn qkv_rope_and_fused_residuals_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(3);
    let m = 5;
    let eps = 1e-6;
    let positions = [0u32, 3, 17, 0, 513];

    for (n_head, kvh, head_dim, rope_base) in [
        (4usize, 2usize, 256usize, 10000.0f32),
        (4usize, 1usize, 512usize, 1_000_000.0f32),
    ] {
        let q = f32s(&mut rng, m * n_head * head_dim, -2.0, 2.0);
        let k = f32s(&mut rng, m * kvh * head_dim, -2.0, 2.0);
        let v = f32s(&mut rng, m * kvh * head_dim, -2.0, 2.0);
        let qn = f32s(&mut rng, head_dim, 0.5, 2.5);
        let kn = f32s(&mut rng, head_dim, 0.5, 2.5);
        let inv_freq: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / rope_base.powf((2 * i) as f32 / head_dim as f32))
            .collect();

        let mut exp_q = vec![0.0f32; q.len()];
        let mut exp_k = vec![0.0f32; k.len()];
        let mut exp_v = vec![0.0f32; v.len()];
        for (r, &pos) in positions.iter().enumerate().take(m) {
            for h in 0..n_head {
                let s = (r * n_head + h) * head_dim;
                let mut hq = eg2_rmsnorm_row(&q[s..s + head_dim], Some(&qn), eps);
                eg2_rope_neox(&mut hq, pos, rope_base);
                exp_q[s..s + head_dim].copy_from_slice(&hq);
            }
            for kh in 0..kvh {
                let s = (r * kvh + kh) * head_dim;
                let mut hk = eg2_rmsnorm_row(&k[s..s + head_dim], Some(&kn), eps);
                eg2_rope_neox(&mut hk, pos, rope_base);
                exp_k[s..s + head_dim].copy_from_slice(&hk);
                let hv = eg2_rmsnorm_row(&v[s..s + head_dim], None, eps);
                exp_v[s..s + head_dim].copy_from_slice(&hv);
            }
        }

        let qt = Tensor::from_f32(&ctx, &q, &[m, n_head, head_dim]).unwrap();
        let kt = Tensor::from_f32(&ctx, &k, &[m, kvh, head_dim]).unwrap();
        let vt = Tensor::from_f32(&ctx, &v, &[m, kvh, head_dim]).unwrap();
        let qnt = Tensor::from_f32(&ctx, &qn, &[head_dim]).unwrap();
        let knt = Tensor::from_f32(&ctx, &kn, &[head_dim]).unwrap();
        let ift = Tensor::from_f32(&ctx, &inv_freq, &[head_dim / 2]).unwrap();
        let pt = u32_tensor(&ctx, &positions);
        let q16 = Tensor::zeros(&ctx, &[m, n_head, head_dim], DType::F16).unwrap();
        let k16 = Tensor::zeros(&ctx, &[m, kvh, head_dim], DType::F16).unwrap();
        let v16 = Tensor::zeros(&ctx, &[m, kvh, head_dim], DType::F16).unwrap();

        let pass = ctx.begin().unwrap();
        qkv_rope(
            &ctx, &pass, &qt, &kt, &vt, &qnt, &knt, &ift, &pt, &q16, &k16, &v16,
            n_head, kvh, head_dim, m, eps,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_close(&q16.to_f32().unwrap(), &f16_round_vec(&exp_q), 5e-3, 5e-3);
        assert_close(&k16.to_f32().unwrap(), &f16_round_vec(&exp_k), 5e-3, 5e-3);
        assert_close(&v16.to_f32().unwrap(), &f16_round_vec(&exp_v), 5e-3, 5e-3);
    }

    // Fused residuals: post_attn, post_ffn, layer_out (intermediate & final).
    let h = 512;
    let ao = f32s(&mut rng, m * h, -1.5, 1.5);
    let fo = f32s(&mut rng, m * h, -1.5, 1.5);
    let po = f32s(&mut rng, m * h, -1.5, 1.5);
    let x0 = f32s(&mut rng, m * h, -1.5, 1.5);
    let paw = f32s(&mut rng, h, 0.5, 5.0);
    let fw = f32s(&mut rng, h, 0.5, 5.0);
    let pfw = f32s(&mut rng, h, 0.5, 5.0);
    let pw = f32s(&mut rng, h, 0.5, 5.0);
    let nw = f32s(&mut rng, h, 0.5, 8.0);
    let scale = [0.73f32];

    let mut exp_x = x0.clone();
    let mut exp_ffn_in = vec![0.0f32; m * h];
    let mut exp_pe_in = vec![0.0f32; m * h];
    let mut exp_next = vec![0.0f32; m * h];
    for r in 0..m {
        let s = r * h..(r + 1) * h;
        let a_n = eg2_rmsnorm_row(&ao[s.clone()], Some(&paw), eps);
        for (i, d) in (s.clone()).enumerate() {
            exp_x[d] += a_n[i];
        }
        exp_ffn_in[s.clone()].copy_from_slice(&eg2_rmsnorm_row(
            &exp_x[s.clone()],
            Some(&fw),
            eps,
        ));

        let f_n = eg2_rmsnorm_row(&fo[s.clone()], Some(&pfw), eps);
        for (i, d) in (s.clone()).enumerate() {
            exp_x[d] += f_n[i];
            exp_pe_in[d] = exp_x[d];
        }

        let p_n = eg2_rmsnorm_row(&po[s.clone()], Some(&pw), eps);
        for (i, d) in (s.clone()).enumerate() {
            exp_x[d] = (exp_x[d] + p_n[i]) * scale[0];
        }
        exp_next[s.clone()].copy_from_slice(&eg2_rmsnorm_row(
            &exp_x[s.clone()],
            Some(&nw),
            eps,
        ));
    }

    let aot = Tensor::from_f32(&ctx, &ao, &[m, h]).unwrap();
    let fot = Tensor::from_f32(&ctx, &fo, &[m, h]).unwrap();
    let pot = Tensor::from_f32(&ctx, &po, &[m, h]).unwrap();
    let xt = Tensor::from_f32(&ctx, &x0, &[m, h]).unwrap();
    let pawt = Tensor::from_f32(&ctx, &paw, &[h]).unwrap();
    let fwt = Tensor::from_f32(&ctx, &fw, &[h]).unwrap();
    let pfwt = Tensor::from_f32(&ctx, &pfw, &[h]).unwrap();
    let pwt = Tensor::from_f32(&ctx, &pw, &[h]).unwrap();
    let nwt = Tensor::from_f32(&ctx, &nw, &[h]).unwrap();
    let sct = Tensor::from_f32(&ctx, &scale, &[1]).unwrap();
    let b1 = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let f1 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
    let b2 = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let b3 = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let f3 = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    post_attn(&ctx, &pass, &aot, &pawt, &xt, &fwt, &b1, Some(&f1), h, m, eps).unwrap();
    pass.memory_barrier().unwrap();
    post_ffn(&ctx, &pass, &fot, &pfwt, &xt, &b2, h, m, eps).unwrap();
    pass.memory_barrier().unwrap();
    layer_out(
        &ctx,
        &pass,
        &pot,
        &pwt,
        &xt,
        &sct,
        &nwt,
        &b3,
        Some(&f3),
        h,
        m,
        eps,
        false,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    assert_close(&f1.to_f32().unwrap(), &exp_ffn_in, 1e-4, 1e-4);
    assert_close(&b2.to_f32().unwrap(), &bf16_round_vec(&exp_pe_in), 2e-2, 1e-2);
    assert_close(&xt.to_f32().unwrap(), &exp_x, 1e-4, 1e-4);
    assert_close(&f3.to_f32().unwrap(), &exp_next, 1e-4, 1e-4);
    assert_close(&b3.to_f32().unwrap(), &bf16_round_vec(&exp_next), 2e-2, 1e-2);

    // Final-layer mode also writes f32 next_norm output.
    let xt2 = Tensor::from_f32(&ctx, &x0, &[m, h]).unwrap();
    let pass = ctx.begin().unwrap();
    post_attn(&ctx, &pass, &aot, &pawt, &xt2, &fwt, &b1, None, h, m, eps).unwrap();
    pass.memory_barrier().unwrap();
    post_ffn(&ctx, &pass, &fot, &pfwt, &xt2, &b2, h, m, eps).unwrap();
    pass.memory_barrier().unwrap();
    let final_f = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
    layer_out(
        &ctx,
        &pass,
        &pot,
        &pwt,
        &xt2,
        &sct,
        &nwt,
        &b3,
        Some(&final_f),
        h,
        m,
        eps,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    assert_close(&final_f.to_f32().unwrap(), &exp_next, 1e-4, 1e-4);
}

#[test]
fn bidirectional_packed_and_swa_attention_matches_cpu_and_scalar() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4);

    // 1. Packed multi-sequence test across BQ = 16 boundary for both SWA (D=256) and Full (D=512).
    // Sequences: len 1 (pos 0), len 9 (1..10), len 17 (10..27), len 11 (27..38) => total M = 38.
    let spans: &[(u32, u32)] = &[(0, 1), (1, 10), (10, 27), (27, 38)];
    let m = 38usize;
    let mut bounds = Vec::with_capacity(2 * m);
    for row in 0..m {
        let &(s, e) = spans
            .iter()
            .find(|&&(s, e)| row >= s as usize && row < e as usize)
            .unwrap();
        bounds.push(s);
        bounds.push(e);
    }
    let bounds_t = u32_tensor(&ctx, &bounds);

    for (n_head, kvh, d, hw) in [(4usize, 2usize, 256usize, 8usize), (4, 1, 512, 0)] {
        let q = f32s(&mut rng, m * n_head * d, -0.4, 0.4);
        let k = f32s(&mut rng, m * kvh * d, -0.4, 0.4);
        let v = f32s(&mut rng, m * kvh * d, -0.4, 0.4);
        let qt = f16_tensor(&ctx, &q, &[m, n_head, d]);
        let kt = f16_tensor(&ctx, &k, &[m, kvh, d]);
        let vt = f16_tensor(&ctx, &v, &[m, kvh, d]);
        let cpu = eg2_attention(
            &f16_round_vec(&q),
            &f16_round_vec(&k),
            &f16_round_vec(&v),
            &bounds,
            n_head,
            kvh,
            d,
            hw,
        );

        let ob = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        let of = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let os = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        attention(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            &ob,
            Some(&of),
            n_head,
            kvh,
            d,
            hw,
            m,
            false,
        )
        .unwrap();
        attention(
            &ctx, &pass, &qt, &kt, &vt, &bounds_t, &ob, None, n_head, kvh, d, hw, m,
            false,
        )
        .unwrap();
        attention(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            &ob,
            Some(&os),
            n_head,
            kvh,
            d,
            hw,
            m,
            true,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_close(&os.to_f32().unwrap(), &cpu, 2e-3, 2e-3);
        if ctx.matrix_units() {
            assert_close(&of.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
            assert_close(&ob.to_f32().unwrap(), &bf16_round_vec(&cpu), 1.5e-2, 1.5e-2);
        }
    }

    // 2. Long SWA sequence (M = 1200, half_window = 512) crossing multiple BK = 64 tiles.
    let m_long = 1200usize;
    let hw_long = 512usize;
    let mut bounds_long = Vec::with_capacity(2 * m_long);
    for _ in 0..m_long {
        bounds_long.push(0);
        bounds_long.push(m_long as u32);
    }
    let bounds_long_t = u32_tensor(&ctx, &bounds_long);
    let q = f32s(&mut rng, m_long * 4 * 256, -0.35, 0.35);
    let k = f32s(&mut rng, m_long * 2 * 256, -0.35, 0.35);
    let v = f32s(&mut rng, m_long * 2 * 256, -0.35, 0.35);
    let qt = f16_tensor(&ctx, &q, &[m_long, 4, 256]);
    let kt = f16_tensor(&ctx, &k, &[m_long, 2, 256]);
    let vt = f16_tensor(&ctx, &v, &[m_long, 2, 256]);
    let cpu = eg2_attention(
        &f16_round_vec(&q),
        &f16_round_vec(&k),
        &f16_round_vec(&v),
        &bounds_long,
        4,
        2,
        256,
        hw_long,
    );
    let ob = Tensor::zeros(&ctx, &[m_long, 4, 256], DType::BF16).unwrap();
    let of = Tensor::zeros(&ctx, &[m_long, 4, 256], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    attention(
        &ctx,
        &pass,
        &qt,
        &kt,
        &vt,
        &bounds_long_t,
        &ob,
        Some(&of),
        4,
        2,
        256,
        hw_long,
        m_long,
        false,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    assert_close(&of.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
}

/// `y` against `w @ x`. Without matrix units a GEMM multiplies in f16, so its
/// error follows the size of the terms, not of their sum: the bound of
/// `gemms_without_matrix_units_match_cpu` (gemma4.rs).
fn assert_gemm(
    ctx: &MetalContext,
    y: &Tensor,
    w: &[f32],
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let (got, want) = (y.to_f32().unwrap(), matmul_f32(w, x, m, k, n));
    if ctx.matrix_units() || m <= glm53::GEMV_MAX_ROWS {
        assert_close(&got, &want, 2e-3, 2e-3);
        return;
    }
    let abs = |v: &[f32]| v.iter().map(|a| a.abs()).collect::<Vec<_>>();
    let bound = matmul_f32(&abs(w), &abs(x), m, k, n);
    for ((g, e), b) in got.iter().zip(&want).zip(&bound) {
        assert!((g - e).abs() <= b * 2f32.powi(-8) + 1e-6, "{g} vs {e}, terms {b}");
    }
}

fn assert_rms_close(got: &[f32], want: &[f32], rel: f64, label: &str) {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite output");
    let rms =
        (got.iter().zip(want).map(|(&a, &b)| f64::from(a - b).powi(2)).sum::<f64>()
            / got.len().max(1) as f64)
            .sqrt();
    let out_rms = (want.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>()
        / want.len().max(1) as f64)
        .sqrt();
    assert!(
        rms <= rel * out_rms.max(1e-6),
        "{label}: rms {rms:.6e} > {rel} * out_rms {out_rms:.6e}"
    );
}

/// What a fused gate kernel multiplied. With matrix units the projection is
/// inside it, so the reference's; without them it went through `scratch`, which
/// is checked as a GEMM and then taken as the elementwise kernel's input.
fn projected(
    ctx: &MetalContext,
    scratch: &Tensor,
    w: &[f32],
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    if ctx.matrix_units() {
        return matmul_f32(w, x, m, k, n);
    }
    assert_gemm(ctx, scratch, w, x, m, k, n);
    scratch.to_f32().unwrap()
}

#[test]
fn gemm_sets_geglu_and_ple_match_cpu_at_route_boundaries() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(5);
    let k = 512usize;
    let n0 = 1024usize;
    let n1 = 512usize;
    let n2 = 512usize;
    let ff = 512usize;
    let ple = 512usize;

    for ty in [GgmlType::Bf16, GgmlType::Q8_0, GgmlType::Q4K] {
        let w0_raw = random_blocks(&mut rng, ty, n0 * k);
        let w1_raw = random_blocks(&mut rng, ty, n1 * k);
        let w2_raw = random_blocks(&mut rng, ty, n2 * k);
        let wg_raw = random_blocks(&mut rng, ty, ff * k);
        let wu_raw = random_blocks(&mut rng, ty, ff * k);
        let wp_raw = random_blocks(&mut rng, ty, ple * k);

        let w0 = glm53::QWeight::from_bytes(&ctx, &w0_raw, ty, k, n0).unwrap();
        let w1 = glm53::QWeight::from_bytes(&ctx, &w1_raw, ty, k, n1).unwrap();
        let w2 = glm53::QWeight::from_bytes(&ctx, &w2_raw, ty, k, n2).unwrap();
        let wg = glm53::QWeight::from_bytes(&ctx, &wg_raw, ty, k, ff).unwrap();
        let wu = glm53::QWeight::from_bytes(&ctx, &wu_raw, ty, k, ff).unwrap();
        let wp = glm53::QWeight::from_bytes(&ctx, &wp_raw, ty, k, ple).unwrap();

        let cw0 = deq(&w0_raw, ty, n0 * k);
        let cw1 = deq(&w1_raw, ty, n1 * k);
        let cw2 = deq(&w2_raw, ty, n2 * k);
        let cwg = deq(&wg_raw, ty, ff * k);
        let cwu = deq(&wu_raw, ty, ff * k);
        let cwp = deq(&wp_raw, ty, ple * k);

        let bw0 = bf16_round_vec(&cw0);
        let bw1 = bf16_round_vec(&cw1);
        let bw2 = bf16_round_vec(&cw2);
        let bwg = bf16_round_vec(&cwg);
        let bwu = bf16_round_vec(&cwu);
        let bwp = bf16_round_vec(&cwp);

        // Hit every route threshold: <=4 (GEMV fallback), <=16 (Split-K), 17..=32 (SK4 narrow),
        // 33..=64 (m16/m64), 65..=1024 (m64/m128), and >1024 (tested below on small shapes for m256).
        let ms: &[usize] = &[1, 4, 5, 16, 17, 32, 64, 65, 128, 129];
        for &m in ms {
            let x_f32 = f32s(&mut rng, m * k, -1.0, 1.0);
            let x_q = bf16_round_vec(&x_f32);
            let x_t = Tensor::from_f32(&ctx, &x_q, &[m, k]).unwrap();
            let xb_t = bf16_tensor(&ctx, &x_q, &[m, k]);
            let inp_ple = f32s(&mut rng, m * ple, -1.5, 1.5);
            let inp_ple_t = Tensor::from_f32(&ctx, &inp_ple, &[m, ple]).unwrap();

            let y0 = Tensor::zeros(&ctx, &[m, n0], DType::F32).unwrap();
            let y1 = Tensor::zeros(&ctx, &[m, n1], DType::F32).unwrap();
            let y2 = Tensor::zeros(&ctx, &[m, n2], DType::F32).unwrap();
            let gg_out = Tensor::zeros(&ctx, &[m, ff], DType::BF16).unwrap();
            let gg_s1 = Tensor::zeros(&ctx, &[m, ff], DType::F32).unwrap();
            let gg_s2 = Tensor::zeros(&ctx, &[m, ff], DType::F32).unwrap();
            let ple_out = Tensor::zeros(&ctx, &[m, ple], DType::BF16).unwrap();
            let ple_s = Tensor::zeros(&ctx, &[m, ple], DType::F32).unwrap();

            let pass = ctx.begin().unwrap();
            proj_sets(
                &ctx,
                &pass,
                &x_t,
                &xb_t,
                &[(&w0, &y0), (&w1, &y1), (&w2, &y2)],
                m,
            )
            .unwrap();
            geglu_proj(
                &ctx, &pass, &wg, &wu, &x_t, &xb_t, &gg_out, None, &gg_s1, &gg_s2, m,
            )
            .unwrap();
            ple_proj(
                &ctx, &pass, &wp, &x_t, &xb_t, &inp_ple_t, &ple_out, None, &ple_s, m,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            let ref_w = |cw: &[f32], bw: &[f32]| -> Vec<f32> {
                if !ctx.matrix_units() {
                    cw.to_vec()
                } else if ty == GgmlType::Bf16 {
                    bw.to_vec()
                } else {
                    gm_round_vec(cw)
                }
            };

            assert_gemm(&ctx, &y0, &ref_w(&cw0, &bw0), &x_q, m, k, n0);
            assert_gemm(&ctx, &y1, &ref_w(&cw1, &bw1), &x_q, m, k, n1);
            assert_gemm(&ctx, &y2, &ref_w(&cw2, &bw2), &x_q, m, k, n2);

            let cg = projected(&ctx, &gg_s1, &ref_w(&cwg, &bwg), &x_q, m, k, ff);
            let cu = projected(&ctx, &gg_s2, &ref_w(&cwu, &bwu), &x_q, m, k, ff);
            let exp_gg: Vec<f32> =
                cg.iter().zip(&cu).map(|(&g, &u)| eg2_gelu_tanh(g) * u).collect();
            assert_close(
                &gg_out.to_f32().unwrap(),
                &bf16_round_vec(&exp_gg),
                2e-2,
                2e-2,
            );

            let cp = projected(&ctx, &ple_s, &ref_w(&cwp, &bwp), &x_q, m, k, ple);
            let exp_ple: Vec<f32> =
                cp.iter().zip(&inp_ple).map(|(&g, &p)| eg2_gelu_tanh(g) * p).collect();
            assert_close(
                &ple_out.to_f32().unwrap(),
                &bf16_round_vec(&exp_ple),
                2e-2,
                2e-2,
            );
        }

        // Verify narrow multi-M-block Split-K (17..=32, total_n <= 1024) and M > 1024 routing.
        if matches!(ty, GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q4K) {
            let m = 19usize;
            let x_f32 = f32s(&mut rng, m * k, -1.0, 1.0);
            let x_q = bf16_round_vec(&x_f32);
            let x_t = Tensor::from_f32(&ctx, &x_q, &[m, k]).unwrap();
            let xb_t = bf16_tensor(&ctx, &x_q, &[m, k]);
            let y1 = Tensor::zeros(&ctx, &[m, n1], DType::F32).unwrap();
            let pass = ctx.begin().unwrap();
            proj_sets(&ctx, &pass, &x_t, &xb_t, &[(&w1, &y1)], m).unwrap();
            pass.commit_wait().unwrap();
            let rw1 = if !ctx.matrix_units() {
                cw1.clone()
            } else if ty == GgmlType::Bf16 {
                bw1.clone()
            } else {
                gm_round_vec(&cw1)
            };
            assert_gemm(&ctx, &y1, &rw1, &x_q, m, k, n1);
        }

        if matches!(ty, GgmlType::Q8_0 | GgmlType::Q4K) {
            let mk = 256usize;
            let mn = 64usize;
            let m_big = 1025usize;
            let mw_raw = random_blocks(&mut rng, ty, mn * mk);
            let mg_raw = random_blocks(&mut rng, ty, mn * mk);
            let mu_raw = random_blocks(&mut rng, ty, mn * mk);
            let mp_raw = random_blocks(&mut rng, ty, mn * mk);
            let mw = glm53::QWeight::from_bytes(&ctx, &mw_raw, ty, mk, mn).unwrap();
            let mg = glm53::QWeight::from_bytes(&ctx, &mg_raw, ty, mk, mn).unwrap();
            let mu = glm53::QWeight::from_bytes(&ctx, &mu_raw, ty, mk, mn).unwrap();
            let mp = glm53::QWeight::from_bytes(&ctx, &mp_raw, ty, mk, mn).unwrap();
            let big = |w: &[f32]| {
                if ctx.matrix_units() { gm_round_vec(w) } else { w.to_vec() }
            };
            let rmw = big(&deq(&mw_raw, ty, mn * mk));
            let rmg = big(&deq(&mg_raw, ty, mn * mk));
            let rmu = big(&deq(&mu_raw, ty, mn * mk));
            let rmp = big(&deq(&mp_raw, ty, mn * mk));

            let x_q = bf16_round_vec(&f32s(&mut rng, m_big * mk, -1.0, 1.0));
            let x_t = Tensor::from_f32(&ctx, &x_q, &[m_big, mk]).unwrap();
            let xb_t = bf16_tensor(&ctx, &x_q, &[m_big, mk]);
            let inp_ple = f32s(&mut rng, m_big * mn, -1.5, 1.5);
            let inp_ple_t = Tensor::from_f32(&ctx, &inp_ple, &[m_big, mn]).unwrap();
            let y = Tensor::zeros(&ctx, &[m_big, mn], DType::F32).unwrap();
            let gg_out = Tensor::zeros(&ctx, &[m_big, mn], DType::BF16).unwrap();
            let gg_s1 = Tensor::zeros(&ctx, &[m_big, mn], DType::F32).unwrap();
            let gg_s2 = Tensor::zeros(&ctx, &[m_big, mn], DType::F32).unwrap();
            let ple_out = Tensor::zeros(&ctx, &[m_big, mn], DType::BF16).unwrap();
            let ple_s = Tensor::zeros(&ctx, &[m_big, mn], DType::F32).unwrap();

            let pass = ctx.begin().unwrap();
            proj_sets(&ctx, &pass, &x_t, &xb_t, &[(&mw, &y)], m_big).unwrap();
            geglu_proj(
                &ctx, &pass, &mg, &mu, &x_t, &xb_t, &gg_out, None, &gg_s1, &gg_s2,
                m_big,
            )
            .unwrap();
            ple_proj(
                &ctx, &pass, &mp, &x_t, &xb_t, &inp_ple_t, &ple_out, None, &ple_s,
                m_big,
            )
            .unwrap();
            pass.commit_wait().unwrap();

            assert_gemm(&ctx, &y, &rmw, &x_q, m_big, mk, mn);
            let exp_gg: Vec<f32> = projected(&ctx, &gg_s1, &rmg, &x_q, m_big, mk, mn)
                .into_iter()
                .zip(projected(&ctx, &gg_s2, &rmu, &x_q, m_big, mk, mn))
                .map(|(g, u)| eg2_gelu_tanh(g) * u)
                .collect();
            assert_close(
                &gg_out.to_f32().unwrap(),
                &bf16_round_vec(&exp_gg),
                2e-2,
                2e-2,
            );
            let exp_ple: Vec<f32> = projected(&ctx, &ple_s, &rmp, &x_q, m_big, mk, mn)
                .into_iter()
                .zip(inp_ple)
                .map(|(g, p)| eg2_gelu_tanh(g) * p)
                .collect();
            assert_close(
                &ple_out.to_f32().unwrap(),
                &bf16_round_vec(&exp_ple),
                2e-2,
                2e-2,
            );
        }
    }
}

#[test]
fn a_mixed_projection_group_reads_only_the_inputs_it_asked_for() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(11);
    let (k, n, m) = (512usize, 512usize, 4usize);
    let x = bf16_round_vec(&f32s(&mut rng, m * k, -1.0, 1.0));
    let xb = bf16_tensor(&ctx, &x, &[m, k]);
    // `needs_f32` is false for both weights, so the F32 input is never written.
    let unwritten = Tensor::zeros(&ctx, &[m, k], DType::F32).unwrap();
    let raw = [GgmlType::Bf16, GgmlType::Q8_0]
        .map(|ty| (ty, random_blocks(&mut rng, ty, n * k)));
    let w = raw
        .each_ref()
        .map(|(ty, r)| glm53::QWeight::from_bytes(&ctx, r, *ty, k, n).unwrap());
    let y = [(); 2].map(|()| Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap());
    let pass = ctx.begin().unwrap();
    proj_sets(&ctx, &pass, &unwritten, &xb, &[(&w[0], &y[0]), (&w[1], &y[1])], m)
        .unwrap();
    pass.commit_wait().unwrap();
    if ctx.matrix_units() {
        for y in &y {
            assert!(y.to_f32().unwrap().iter().any(|&v| v != 0.0));
        }
    }
}

#[test]
fn rows_a_gemv_refuses_take_the_gemm_on_both_sides_of_the_gemv_limit() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(13);
    // 768 is 24 tasks of 32: the vision tower's width. With matrix units this
    // covers the GEMV's refusal; the scalar GEMM runs only on a GPU without.
    let (k, n, ty) = (768usize, 256usize, GgmlType::Q4K);
    let raw = random_blocks(&mut rng, ty, n * k);
    let w = glm53::QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
    let cpu = deq(&raw, ty, n * k);
    let abs = |v: &[f32]| v.iter().map(|a| a.abs()).collect::<Vec<_>>();
    for m in [1, glm53::GEMV_MAX_ROWS, glm53::GEMV_MAX_ROWS + 1] {
        assert!(!needs_f32(&w, m, true));
        assert!(needs_f32(&w, m, false));
        let x = bf16_round_vec(&f32s(&mut rng, m * k, -1.0, 1.0));
        let xf = if needs_f32(&w, m, ctx.matrix_units()) {
            Tensor::from_f32(&ctx, &x, &[m, k]).unwrap()
        } else {
            Tensor::zeros(&ctx, &[m, k], DType::F32).unwrap()
        };
        let xb = bf16_tensor(&ctx, &x, &[m, k]);
        let y = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        proj_sets(&ctx, &pass, &xf, &xb, &[(&w, &y)], m).unwrap();
        pass.commit_wait().unwrap();
        // The GEMM's operands are rounded, so its error follows the terms.
        let (got, want) = (y.to_f32().unwrap(), matmul_f32(&cpu, &x, m, k, n));
        let bound = matmul_f32(&abs(&cpu), &abs(&x), m, k, n);
        for ((g, e), b) in got.iter().zip(&want).zip(&bound) {
            assert!((g - e).abs() <= b * 2f32.powi(-8) + 1e-6, "{g} vs {e}, terms {b}");
        }
    }
}

#[test]
fn rmsnorm_to_bf16_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(17);
    let (m, d, eps) = (9usize, 512usize, 1e-6f32);
    let x = f32s(&mut rng, m * d, -2.0, 2.0);
    let w = f32s(&mut rng, d, 0.5, 1.5);
    let x_t = Tensor::from_f32(&ctx, &x, &[m, d]).unwrap();
    let w_t = Tensor::from_f32(&ctx, &w, &[d]).unwrap();
    let out_bf16 = Tensor::uninit(&ctx, &[m, d], DType::BF16).unwrap();
    let out_f32 = Tensor::uninit(&ctx, &[m, d], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    rmsnorm_to_bf16(&ctx, &pass, &x_t, &w_t, &out_bf16, Some(&out_f32), d, m, eps)
        .unwrap();
    pass.commit_wait().unwrap();

    let mut want = Vec::with_capacity(m * d);
    for r in 0..m {
        want.extend(eg2_rmsnorm_row(&x[r * d..(r + 1) * d], Some(&w), eps));
    }
    assert_close(&out_f32.to_f32().unwrap(), &want, 1e-5, 1e-5);
    assert_close(&out_bf16.to_f32().unwrap(), &bf16_round_vec(&want), 1e-2, 1e-2);

    // Also check `out_f32 = None` writes only the BF16 output.
    let out_bf16_only = Tensor::zeros(&ctx, &[m, d], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    rmsnorm_to_bf16(&ctx, &pass, &x_t, &w_t, &out_bf16_only, None, d, m, eps).unwrap();
    pass.commit_wait().unwrap();
    assert_eq!(out_bf16_only.to_f32().unwrap(), out_bf16.to_f32().unwrap());
}

/// Scalar attention split into row ranges, as `attention_jobs` sends it to a
/// GPU without matrix units, writes the same bits as one dispatch over all
/// rows: a row reads only its own keys. Covers ranges that end inside a
/// sequence and a last range shorter than the rest, for SWA, global and
/// vision head widths.
#[test]
fn scalar_attention_split_by_rows_is_bit_identical_to_one_dispatch() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(29);
    let spans: &[(u32, u32)] = &[(0, 13), (13, 70), (70, 101)];
    let m = 101usize;
    let mut bounds = Vec::with_capacity(2 * m);
    for row in 0..m {
        let &(s, e) = spans
            .iter()
            .find(|&&(s, e)| row >= s as usize && row < e as usize)
            .unwrap();
        bounds.push(s);
        bounds.push(e);
    }
    let bounds_t = u32_tensor(&ctx, &bounds);
    for (n_head, kvh, d, hw) in
        [(4usize, 2usize, 256usize, 8usize), (4, 1, 512, 0), (12, 12, 64, 0)]
    {
        let q = f32s(&mut rng, m * n_head * d, -0.4, 0.4);
        let k = f32s(&mut rng, m * kvh * d, -0.4, 0.4);
        let v = f32s(&mut rng, m * kvh * d, -0.4, 0.4);
        let qt = f16_tensor(&ctx, &q, &[m, n_head, d]);
        let kt = f16_tensor(&ctx, &k, &[m, kvh, d]);
        let vt = f16_tensor(&ctx, &v, &[m, kvh, d]);
        let whole = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let split = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let split_b = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        let whole_b = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        attention_rows(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            &whole_b,
            Some(&whole),
            n_head,
            kvh,
            d,
            hw,
            m,
            0..m,
        )
        .unwrap();
        attention_rows(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            &whole_b,
            None,
            n_head,
            kvh,
            d,
            hw,
            m,
            0..m,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        for (lo, hi) in [(0, 24), (24, 64), (64, 96), (96, m)] {
            let job = ctx.begin().unwrap();
            attention_rows(
                &ctx,
                &job,
                &qt,
                &kt,
                &vt,
                &bounds_t,
                &split_b,
                Some(&split),
                n_head,
                kvh,
                d,
                hw,
                m,
                lo..hi,
            )
            .unwrap();
            attention_rows(
                &ctx,
                &job,
                &qt,
                &kt,
                &vt,
                &bounds_t,
                &split_b,
                None,
                n_head,
                kvh,
                d,
                hw,
                m,
                lo..hi,
            )
            .unwrap();
            job.commit_wait().unwrap();
        }
        let (a, b) = (whole.to_f32().unwrap(), split.to_f32().unwrap());
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "f32 heads differ (d {d})"
        );
        let (a, b) = (whole_b.to_f32().unwrap(), split_b.to_f32().unwrap());
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "bf16 heads differ (d {d})"
        );
    }
    // Ranges that would make a workgroup write past its end are refused.
    let out = Tensor::zeros(&ctx, &[m, 4, 512], DType::BF16).unwrap();
    let q = f16_tensor(&ctx, &vec![0.0; m * 4 * 512], &[m, 4, 512]);
    let kv = f16_tensor(&ctx, &vec![0.0; m * 512], &[m, 1, 512]);
    let pass = ctx.begin().unwrap();
    assert!(
        attention_rows(
            &ctx,
            &pass,
            &q,
            &kv,
            &kv,
            &bounds_t,
            &out,
            None,
            4,
            1,
            512,
            0,
            m,
            0..20
        )
        .is_err()
    );
    assert!(
        attention_rows(
            &ctx,
            &pass,
            &q,
            &kv,
            &kv,
            &bounds_t,
            &out,
            None,
            4,
            1,
            512,
            0,
            m,
            8..m + 1
        )
        .is_err()
    );
    pass.commit_wait().unwrap();
}

/// The rows a job takes shrink with the keys a row reads and stay a
/// multiple of 8, at least 8; `attention_jobs` splits a global text layer at
/// 4,096 tokens and a 560-token image into several jobs.
#[test]
fn scalar_attention_job_rows_follow_the_budget() {
    let b = SCALAR_ATTN_JOB_UNITS;
    let text = scalar_attention_job_rows(4096, 4, 512, b);
    assert!(text.is_multiple_of(8) && (8..4096).contains(&text), "{text}");
    let image = scalar_attention_job_rows(5040, 12, 64, b);
    assert!(image.is_multiple_of(8) && image < 5040, "{image}");
    // A short sequence fits one job.
    assert!(scalar_attention_job_rows(256, 4, 512, b) >= 256);
    assert_eq!(scalar_attention_job_rows(usize::MAX / 2, 64, 512, b), 8);
    assert_eq!(scalar_attention_job_rows(0, 0, 0, 0), 8);
}

/// `attention_jobs` with a budget small enough to split 101 rows into jobs
/// of 16 runs every chunk as its own job and returns a pass the next
/// dispatch can use; the heads, F32 and BF16, match one scalar dispatch bit
/// for bit.
#[test]
fn attention_jobs_split_matches_one_scalar_dispatch() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(31);
    let m = 101usize;
    let (n_head, kvh, d) = (4usize, 1usize, 512usize);
    let mut bounds = Vec::with_capacity(2 * m);
    for row in 0..m {
        let (s, e) = if row < 40 { (0, 40) } else { (40, m as u32) };
        bounds.push(s);
        bounds.push(e);
    }
    let bounds_t = u32_tensor(&ctx, &bounds);
    let q = f32s(&mut rng, m * n_head * d, -0.4, 0.4);
    let k = f32s(&mut rng, m * kvh * d, -0.4, 0.4);
    let v = f32s(&mut rng, m * kvh * d, -0.4, 0.4);
    let qt = f16_tensor(&ctx, &q, &[m, n_head, d]);
    let kt = f16_tensor(&ctx, &k, &[m, kvh, d]);
    let vt = f16_tensor(&ctx, &v, &[m, kvh, d]);
    let whole = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
    let wb = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
    let pass = ctx.begin_concurrent().unwrap();
    attention(
        &ctx,
        &pass,
        &qt,
        &kt,
        &vt,
        &bounds_t,
        &wb,
        Some(&whole),
        n_head,
        kvh,
        d,
        0,
        m,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let split = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
    let sb = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
    // 16 rows a job: 16 * 101 keys * 4 heads * 512.
    let budget = 16 * 101 * 4 * 512;
    assert_eq!(scalar_attention_job_rows(m, n_head, d, budget), 16);
    let pass = ctx.begin_concurrent().unwrap();
    let pass = attention_jobs_within(
        &ctx,
        pass,
        &qt,
        &kt,
        &vt,
        &bounds_t,
        &sb,
        Some(&split),
        n_head,
        kvh,
        d,
        0,
        m,
        budget,
        true,
    )
    .unwrap();
    // The returned pass takes the next dispatch: the BF16 heads, split too.
    let pass = attention_jobs_within(
        &ctx, pass, &qt, &kt, &vt, &bounds_t, &sb, None, n_head, kvh, d, 0, m, budget,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let pass = ctx.begin_concurrent().unwrap();
    attention(
        &ctx, &pass, &qt, &kt, &vt, &bounds_t, &wb, None, n_head, kvh, d, 0, m, true,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let (a, b) = (whole.to_f32().unwrap(), split.to_f32().unwrap());
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    let (a, b) = (wb.to_f32().unwrap(), sb.to_f32().unwrap());
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn build_attention_tiles_isolates_sequences_and_covers_all_tokens() {
    let starts = [0u32, 1, 10, 27, 38, 107];
    for tile_tokens in [1usize, 4, 8, 16, 32, 64] {
        let tiles = build_attention_tiles(&starts, tile_tokens);
        assert_eq!(tiles.len() % 4, 0);
        let n_tiles = tiles.len() / 4;
        assert!(n_tiles <= 107);
        let mut covered = vec![0usize; 107];
        for t in tiles.chunks_exact(4) {
            let (qs, qe, ss, se) =
                (t[0] as usize, t[1] as usize, t[2] as usize, t[3] as usize);
            assert!(qs < qe && qe - qs <= tile_tokens);
            assert!(ss <= qs && qe <= se);
            assert!(
                starts.windows(2).any(|w| w[0] as usize == ss && w[1] as usize == se)
            );
            for c in &mut covered[qs..qe] {
                *c += 1;
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
    }
}

#[test]
fn attention_mu_all_variants_and_tiled_mode_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(42);

    // Packed multi-sequence layout with both short ragged sequences and an interior
    // sequence spanning multiple BK=64 and BK=128 tiles (lengths 1, 19, 273, 69 -> M=362).
    let starts = [0u32, 1, 20, 293, 362];
    let m = *starts.last().unwrap() as usize;
    let mut bounds = Vec::with_capacity(2 * m);
    for w in starts.windows(2) {
        for _ in w[0]..w[1] {
            bounds.push(w[0]);
            bounds.push(w[1]);
        }
    }
    let bounds_t = u32_tensor(&ctx, &bounds);

    let cases: &[(usize, usize, usize, usize, &str, usize)] = &[
        (4, 4, 64, 0, "eg2_attn_mu_64", 32),
        (4, 4, 72, 0, "eg2_attn_mu_72", 32),
        (4, 2, 256, 96, "eg2_attn_mu_256", 16),
        (4, 1, 512, 0, "eg2_attn_mu_512", 16),
    ];

    for &(n_head, kvh, d, hw, kernel, bq) in cases {
        let q = f32s(&mut rng, m * n_head * d, -0.35, 0.35);
        let k = f32s(&mut rng, m * kvh * d, -0.35, 0.35);
        let v = f32s(&mut rng, m * kvh * d, -0.35, 0.35);
        let qt = f16_tensor(&ctx, &q, &[m, n_head, d]);
        let kt = f16_tensor(&ctx, &k, &[m, kvh, d]);
        let vt = f16_tensor(&ctx, &v, &[m, kvh, d]);
        let cpu = eg2_attention(
            &f16_round_vec(&q),
            &f16_round_vec(&k),
            &f16_round_vec(&v),
            &bounds,
            n_head,
            kvh,
            d,
            hw,
        );

        let g = n_head / kvh;
        let tiles = build_attention_tiles(&starts, bq / g);
        let n_tiles = tiles.len() / 4;
        let tiles_t = u32_tensor(&ctx, &tiles);

        let ob_bounds = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        let of_bounds = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let ob_tiles = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        let of_tiles = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();

        let pass = ctx.begin().unwrap();
        attention_mu_dispatch(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            None,
            &ob_bounds,
            Some(&of_bounds),
            n_head,
            kvh,
            d,
            hw,
            m,
            Some((kernel, bq)),
        )
        .unwrap();
        attention_mu_dispatch(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            None,
            &ob_bounds,
            None,
            n_head,
            kvh,
            d,
            hw,
            m,
            Some((kernel, bq)),
        )
        .unwrap();
        attention_mu_dispatch(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &tiles_t,
            Some(n_tiles),
            &ob_tiles,
            Some(&of_tiles),
            n_head,
            kvh,
            d,
            hw,
            m,
            Some((kernel, bq)),
        )
        .unwrap();
        attention_mu_dispatch(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &tiles_t,
            Some(n_tiles),
            &ob_tiles,
            None,
            n_head,
            kvh,
            d,
            hw,
            m,
            Some((kernel, bq)),
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_close(&of_bounds.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
        assert_close(&of_tiles.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
        assert_close(
            &ob_bounds.to_f32().unwrap(),
            &bf16_round_vec(&cpu),
            1.5e-2,
            1.5e-2,
        );
        assert_close(
            &ob_tiles.to_f32().unwrap(),
            &bf16_round_vec(&cpu),
            1.5e-2,
            1.5e-2,
        );
    }
}

#[test]
fn ple_model_proj_matches_cpu_across_bf16_q8_0() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(41);
    let (n_layer, ple_dim, k) = (3usize, 512usize, 512usize);
    let inv_sqrt_h = 1.0 / (k as f32).sqrt();
    let eps = 1e-6f32;
    let norm_w = f32s(&mut rng, ple_dim, 0.5, 1.5);
    let norm_w_t = Tensor::from_f32(&ctx, &norm_w, &[ple_dim]).unwrap();

    for (ty, ms) in [
        (GgmlType::Bf16, &[1usize, 17, 65][..]),
        (GgmlType::Q8_0, &[1usize, 17, 64][..]),
    ] {
        let rows = n_layer * ple_dim;
        let raw = random_blocks(&mut rng, ty, rows * k);
        let w = glm53::QWeight::from_bytes(&ctx, &raw, ty, k, rows).unwrap();
        let cw = deq(&raw, ty, rows * k);
        let rw =
            if ty == GgmlType::Bf16 { bf16_round_vec(&cw) } else { gm_round_vec(&cw) };

        for &m in ms {
            let x_q = bf16_round_vec(&f32s(&mut rng, m * k, -1.0, 1.0));
            let xb_t = bf16_tensor(&ctx, &x_q, &[m, k]);
            let ple_out =
                Tensor::zeros(&ctx, &[n_layer, m, ple_dim], DType::F32).unwrap();

            let pass = ctx.begin().unwrap();
            let ran = ple_model_proj(
                &ctx, &pass, &w, &xb_t, &norm_w_t, &ple_out, n_layer, ple_dim, m,
                inv_sqrt_h, eps,
            )
            .unwrap();
            assert!(ran, "expected fused ple_model_proj for {ty:?} m={m}");
            pass.commit_wait().unwrap();

            let raw_proj = matmul_f32(&rw, &x_q, m, k, rows);
            let mut want = vec![0.0f32; n_layer * m * ple_dim];
            for il in 0..n_layer {
                for r in 0..m {
                    let src = &raw_proj
                        [r * rows + il * ple_dim..r * rows + (il + 1) * ple_dim];
                    let scaled: Vec<f32> =
                        src.iter().map(|&v| v * inv_sqrt_h).collect();
                    let normed = eg2_rmsnorm_row(&scaled, Some(&norm_w), eps);
                    let dst = (il * m + r) * ple_dim;
                    want[dst..dst + ple_dim].copy_from_slice(&normed);
                }
            }
            assert_close(&ple_out.to_f32().unwrap(), &want, 5e-3, 5e-3);
        }
    }

    // Q5_K falls back cleanly to glm53::gemm_bx + ple_norm_transpose.
    let rows = n_layer * ple_dim;
    let raw_q5k = random_blocks(&mut rng, GgmlType::Q5K, rows * k);
    let w_q5k =
        glm53::QWeight::from_bytes(&ctx, &raw_q5k, GgmlType::Q5K, k, rows).unwrap();
    let xb_t = bf16_tensor(&ctx, &vec![0.0f32; 16 * k], &[16, k]);
    let ple_out = Tensor::zeros(&ctx, &[n_layer, 16, ple_dim], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    let ran = ple_model_proj(
        &ctx, &pass, &w_q5k, &xb_t, &norm_w_t, &ple_out, n_layer, ple_dim, 16,
        inv_sqrt_h, eps,
    )
    .unwrap();
    assert!(!ran, "Q5_K ple_model_proj should fall back to gemm_bx");
    pass.commit_wait().unwrap();
}

#[test]
fn i8_prequant_sets_geglu_ple_and_edge_cases_match_cpu() {
    let ctx = ctx();
    if !i8_enabled(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(43);
    let (m, k, n0, n1, n2) = (67usize, 512usize, 514usize, 256usize, 128usize);
    let need = i8_scratch_bytes(m, k, false).unwrap();
    let i8_sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let i8_sc_ref = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();

    let ty = GgmlType::Q8_0;
    let r0 = random_blocks(&mut rng, ty, n0 * k);
    let r1 = random_blocks(&mut rng, ty, n1 * k);
    let r2 = random_blocks(&mut rng, ty, n2 * k);
    let rg = random_blocks(&mut rng, ty, n1 * k);
    let ru = random_blocks(&mut rng, ty, n1 * k);
    let rp = random_blocks(&mut rng, ty, n1 * k);
    let w0 = glm53::QWeight::from_bytes(&ctx, &r0, ty, k, n0).unwrap();
    let w1 = glm53::QWeight::from_bytes(&ctx, &r1, ty, k, n1).unwrap();
    let w2 = glm53::QWeight::from_bytes(&ctx, &r2, ty, k, n2).unwrap();
    let wg = glm53::QWeight::from_bytes(&ctx, &rg, ty, k, n1).unwrap();
    let wu = glm53::QWeight::from_bytes(&ctx, &ru, ty, k, n1).unwrap();
    let wp = glm53::QWeight::from_bytes(&ctx, &rp, ty, k, n1).unwrap();
    let cw0 = deq(&r0, ty, n0 * k);
    let cw1 = deq(&r1, ty, n1 * k);
    let cw2 = deq(&r2, ty, n2 * k);
    let cwg = deq(&rg, ty, n1 * k);
    let cwu = deq(&ru, ty, n1 * k);
    let cwp = deq(&rp, ty, n1 * k);

    // Mix normal rows, tiny subnormal row (~1e-38), and NaN/Inf lanes.
    let mut x_q = bf16_round_vec(&f32s(&mut rng, m * k, -1.0, 1.0));
    for (c, slot) in x_q.iter_mut().take(k).enumerate() {
        *slot = half::bf16::from_f32(1.0e-38 * ((c % 7) as f32 - 3.0)).to_f32();
    }
    x_q[k] = f32::NAN;
    x_q[k + 1] = f32::INFINITY;
    x_q[k + 2] = f32::NEG_INFINITY;
    let x_clean: Vec<f32> =
        x_q.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect();

    let xf = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();
    let xb = bf16_tensor(&ctx, &x_q, &[m, k]);
    let inp_ple = f32s(&mut rng, m * n1, -1.5, 1.5);
    let inp_ple_t = Tensor::from_f32(&ctx, &inp_ple, &[m, n1]).unwrap();
    let y0 = Tensor::zeros(&ctx, &[m, n0], DType::F32).unwrap();
    let y1 = Tensor::zeros(&ctx, &[m, n1], DType::F32).unwrap();
    let y2 = Tensor::zeros(&ctx, &[m, n2], DType::F32).unwrap();
    let gg_out = Tensor::zeros(&ctx, &[m, n1], DType::BF16).unwrap();
    let ple_out = Tensor::zeros(&ctx, &[m, n1], DType::BF16).unwrap();
    let dummy = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();

    // Verify 0-SMEM `eg2_quant_bf16_to_i8_g32_b` and 16B-load `_m32` are bit-identical.
    let (aq_ref, am_ref, qs_ref) =
        i8_scratch_bindings(&i8_sc_ref, m, k, false).unwrap();
    let q16_pipe = ctx
        .pipeline("eg2_quant_bf16_to_i8_g32_b", SOURCE_GEMM, MslVersion::V3_1)
        .unwrap();
    let pass = ctx.begin().unwrap();
    pass.dispatch_at(
        &q16_pipe,
        &[xb.binding(), aq_ref, am_ref, qs_ref],
        &[&u32_bytes(m), &u32_bytes(k), &u32_bytes(0)],
        Grid::Threadgroups {
            groups: (k / 32, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )
    .unwrap();
    proj_sets_i8(
        &ctx,
        &pass,
        &xf,
        &xb,
        &[(&w0, &y0), (&w1, &y1), (&w2, &y2)],
        m,
        Some(&i8_sc),
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    geglu_proj_i8(
        &ctx,
        &pass,
        &wg,
        &wu,
        &xf,
        &xb,
        &gg_out,
        None,
        &dummy,
        &dummy,
        m,
        Some(&i8_sc),
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    ple_proj_i8(
        &ctx,
        &pass,
        &wp,
        &xf,
        &xb,
        &inp_ple_t,
        &ple_out,
        None,
        &dummy,
        m,
        Some(&i8_sc),
    )
    .unwrap();
    pass.commit_wait().unwrap();

    assert_eq!(
        i8_sc.to_u32().unwrap(),
        i8_sc_ref.to_u32().unwrap(),
        "eg2_quant_bf16_to_i8_g32_b and _m32 diverged"
    );

    let g0 = y0.to_f32().unwrap();
    assert_rms_close(&g0, &matmul_f32(&cw0, &x_clean, m, k, n0), 1.2e-2, "i8 y0");
    // Verify row 0 (subnormal ~1e-38) was preserved by the 2^64 prescale guard.
    assert!(g0[..n0].iter().any(|&v| v != 0.0), "subnormal row zeroed for Q8_0");
    assert_rms_close(
        &y1.to_f32().unwrap(),
        &matmul_f32(&cw1, &x_clean, m, k, n1),
        1.2e-2,
        "i8 y1",
    );
    assert_rms_close(
        &y2.to_f32().unwrap(),
        &matmul_f32(&cw2, &x_clean, m, k, n2),
        1.2e-2,
        "i8 y2",
    );

    let cg = matmul_f32(&cwg, &x_clean, m, k, n1);
    let cu = matmul_f32(&cwu, &x_clean, m, k, n1);
    let exp_gg: Vec<f32> =
        cg.iter().zip(&cu).map(|(&g, &u)| eg2_gelu_tanh(g) * u).collect();
    assert_rms_close(&gg_out.to_f32().unwrap(), &exp_gg, 2e-2, "i8 geglu");

    let cp = matmul_f32(&cwp, &x_clean, m, k, n1);
    let exp_ple: Vec<f32> =
        cp.iter().zip(&inp_ple).map(|(&g, &p)| eg2_gelu_tanh(g) * p).collect();
    assert_rms_close(&ple_out.to_f32().unwrap(), &exp_ple, 2e-2, "i8 ple");
}

/// EmbeddingGemma 2 BF16 `m64` GEMM timing (`sets`, `ple`) at prefill/batch
/// shapes `M = 512, 2048`. Prints median/best ms and output hash for
/// interleaved A/B.
#[test]
#[ignore = "timing only"]
fn eg2_gemm_bf16_m64_ab_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xE620_2026);
    let (k, n_q, n_ple) = (1536usize, 1536usize, 256usize);
    let w_sets = glm53::QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, n_q * k),
        GgmlType::Bf16,
        k,
        n_q,
    )
    .unwrap();
    let w_ple = glm53::QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, n_ple * k),
        GgmlType::Bf16,
        k,
        n_ple,
    )
    .unwrap();
    for m in [512usize, 2048usize] {
        let xv = f32s(&mut rng, m * k, -0.5, 0.5);
        let xf = Tensor::from_f32(&ctx, &xv, &[m, k]).unwrap();
        let xb = bf16_tensor(&ctx, &xv, &[m, k]);
        let y_sets = Tensor::zeros(&ctx, &[m, n_q], DType::F32).unwrap();
        let inp_ple =
            Tensor::from_f32(&ctx, &f32s(&mut rng, m * n_ple, -0.5, 0.5), &[m, n_ple])
                .unwrap();
        let ple_out = Tensor::zeros(&ctx, &[m, n_ple], DType::BF16).unwrap();
        let ple_sc = Tensor::zeros(&ctx, &[m, n_ple], DType::F32).unwrap();
        let calls = 4096 / m;
        for (label, is_ple) in [("sets", false), ("ple", true)] {
            let mut ms = Vec::new();
            for rep in 0..36 {
                let pass = ctx.begin().unwrap();
                for _ in 0..calls {
                    if is_ple {
                        ple_proj(
                            &ctx, &pass, &w_ple, &xf, &xb, &inp_ple, &ple_out, None,
                            &ple_sc, m,
                        )
                        .unwrap();
                    } else {
                        proj_sets(&ctx, &pass, &xf, &xb, &[(&w_sets, &y_sets)], m)
                            .unwrap();
                    }
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                if rep >= 8 {
                    ms.push(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
                }
            }
            ms.sort_by(f64::total_cmp);
            let out_t = if is_ple { &ple_out } else { &y_sets };
            let hash = out_t
                .to_f32()
                .unwrap()
                .iter()
                .fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                    (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3)
                });
            eprintln!(
                "AB eg2_bf16_{label} m={m} median {:.4} best {:.4} ms hash {hash:016x}",
                ms[ms.len() / 2],
                ms[0]
            );
        }
    }
}

/// Non-NAX 8x8x8 FP16->FP32 cooperative-matrix attention (`embed_attn_m8.comp`):
/// verifies D=64, D=72, D=256, and D=512 across packed mixed-length sequences
/// with sequence boundaries inside Q and K tiles, odd lengths, bidirectional
/// and sliding-window masks, GQA, F32 & BF16 outputs, and row-chunked jobs.
#[test]
fn attention_m8_all_dims_packed_swa_and_chunked_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix8_f16()
        || ctx.max_workgroup_invocations() < 128
        || ctx.max_workgroup_shared_memory() < 16384
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xF1_0808);

    // Mixed-length packed sequences with odd lengths and boundaries inside
    // BQ = 8, 16, 32 and BK = 32 tiles: lengths 1, 7, 13, 29, 73, 45 => M = 168.
    let starts: &[u32] = &[0, 1, 8, 21, 50, 123, 168];
    let m = *starts.last().unwrap() as usize;
    let mut bounds = Vec::with_capacity(2 * m);
    for w in starts.windows(2) {
        for _ in w[0]..w[1] {
            bounds.push(w[0]);
            bounds.push(w[1]);
        }
    }
    let bounds_t = u32_tensor(&ctx, &bounds);

    // Covers D=64 (bidirectional + GQA + SWA), D=72 (9x8 fragments directly,
    // bidirectional + SWA), D=256 (SWA + bidirectional, GQA), and D=512 (global
    // bidirectional + SWA, GQA).
    let cases: &[(usize, usize, usize, usize)] = &[
        (4, 4, 64, 0),
        (4, 2, 64, 13),
        (4, 4, 72, 0),
        (4, 4, 72, 19),
        (4, 2, 256, 17),
        (4, 2, 256, 0),
        (4, 1, 512, 0),
        (4, 1, 512, 25),
    ];

    for &(n_head, kvh, d, hw) in cases {
        // Use a wider range ([-0.6, 0.6]) to force frequent online softmax
        // running-max updates and O-accumulator rescales across K tiles.
        let q = f32s(&mut rng, m * n_head * d, -0.6, 0.6);
        let k = f32s(&mut rng, m * kvh * d, -0.6, 0.6);
        let v = f32s(&mut rng, m * kvh * d, -0.6, 0.6);
        let qt = f16_tensor(&ctx, &q, &[m, n_head, d]);
        let kt = f16_tensor(&ctx, &k, &[m, kvh, d]);
        let vt = f16_tensor(&ctx, &v, &[m, kvh, d]);
        let cpu = eg2_attention(
            &f16_round_vec(&q),
            &f16_round_vec(&k),
            &f16_round_vec(&v),
            &bounds,
            n_head,
            kvh,
            d,
            hw,
        );

        let ob = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        let of = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        attention_m8_rows(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            &ob,
            Some(&of),
            n_head,
            kvh,
            d,
            hw,
            m,
            0..m,
        )
        .unwrap();
        attention_m8_rows(
            &ctx,
            &pass,
            &qt,
            &kt,
            &vt,
            &bounds_t,
            &ob,
            None,
            n_head,
            kvh,
            d,
            hw,
            m,
            0..m,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_close(&of.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
        assert_close(&ob.to_f32().unwrap(), &bf16_round_vec(&cpu), 1.5e-2, 1.5e-2);

        // Verify row-chunked dispatches match a single dispatch bit-for-bit
        // (including splits inside packed sequences and odd chunk sizes).
        let split_f = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
        let split_b = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
        for &(lo, hi) in &[(0usize, 19usize), (19, 64), (64, 131), (131, m)] {
            let job = ctx.begin().unwrap();
            attention_m8_rows(
                &ctx,
                &job,
                &qt,
                &kt,
                &vt,
                &bounds_t,
                &split_b,
                Some(&split_f),
                n_head,
                kvh,
                d,
                hw,
                m,
                lo..hi,
            )
            .unwrap();
            attention_m8_rows(
                &ctx,
                &job,
                &qt,
                &kt,
                &vt,
                &bounds_t,
                &split_b,
                None,
                n_head,
                kvh,
                d,
                hw,
                m,
                lo..hi,
            )
            .unwrap();
            job.commit_wait().unwrap();
        }
        assert_close(&split_f.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
        assert_close(&split_b.to_f32().unwrap(), &bf16_round_vec(&cpu), 1.5e-2, 1.5e-2);
    }

    // Verify automatic routing via `attention` and `attention_jobs_within` on
    // non-NAX GPUs (including small-budget chunking across multiple jobs).
    if !ctx.matrix_units() {
        for &(n_head, kvh, d, hw) in
            &[(4usize, 4usize, 72usize, 0usize), (4, 2, 256, 32)]
        {
            assert!(attention_m8_supported(&ctx, d));
            let q = f32s(&mut rng, m * n_head * d, -0.5, 0.5);
            let k = f32s(&mut rng, m * kvh * d, -0.5, 0.5);
            let v = f32s(&mut rng, m * kvh * d, -0.5, 0.5);
            let qt = f16_tensor(&ctx, &q, &[m, n_head, d]);
            let kt = f16_tensor(&ctx, &k, &[m, kvh, d]);
            let vt = f16_tensor(&ctx, &v, &[m, kvh, d]);
            let cpu = eg2_attention(
                &f16_round_vec(&q),
                &f16_round_vec(&k),
                &f16_round_vec(&v),
                &bounds,
                n_head,
                kvh,
                d,
                hw,
            );
            let ob = Tensor::zeros(&ctx, &[m, n_head, d], DType::BF16).unwrap();
            let of = Tensor::zeros(&ctx, &[m, n_head, d], DType::F32).unwrap();
            // Force multiple GPU jobs through `attention_jobs_within`.
            let small_budget = 8 * m as u64 * n_head as u64 * d.max(128) as u64;
            let pass = ctx.begin_concurrent().unwrap();
            let pass = attention_jobs_within(
                &ctx,
                pass,
                &qt,
                &kt,
                &vt,
                &bounds_t,
                &ob,
                Some(&of),
                n_head,
                kvh,
                d,
                hw,
                m,
                small_budget,
                false,
            )
            .unwrap();
            let pass = attention_jobs_within(
                &ctx,
                pass,
                &qt,
                &kt,
                &vt,
                &bounds_t,
                &ob,
                None,
                n_head,
                kvh,
                d,
                hw,
                m,
                small_budget,
                false,
            )
            .unwrap();
            pass.commit_wait().unwrap();
            assert_close(&of.to_f32().unwrap(), &cpu, 3e-3, 3e-3);
            assert_close(&ob.to_f32().unwrap(), &bf16_round_vec(&cpu), 1.5e-2, 1.5e-2);
        }
    }
}
