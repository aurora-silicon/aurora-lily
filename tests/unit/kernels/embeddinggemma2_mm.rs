use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::{
    assert_close, eg2_a_attn_rpe_128, eg2_a_conv_dw5_norm_silu, eg2_a_sscp_conv2d,
    eg2_attention, eg2_rmsnorm_row, eg2_v_pool_norm, eg2_v_rope2d_64,
};
use crate::kernels::embeddinggemma2;

fn ctx() -> MetalContext {
    MetalContext::new().expect("Vulkan MetalContext")
}

fn f32s(rng: &mut StdRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(lo..hi)).collect()
}

fn f16_tensor(ctx: &MetalContext, data: &[f32], shape: &[usize]) -> Tensor {
    let h: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&h), shape, DType::F16).unwrap()
}

fn bf16_tensor(ctx: &MetalContext, data: &[f32], shape: &[usize]) -> Tensor {
    let b: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&b), shape, DType::BF16).unwrap()
}

fn u32_tensor(ctx: &MetalContext, data: &[u32]) -> Tensor {
    Tensor::from_bytes(ctx, bytemuck::cast_slice(data), &[data.len()], DType::U32)
        .unwrap()
}

#[test]
fn scatter_soft_tokens_overwrites_target_rows_without_scaling() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(11);
    let m = 20;
    let h = 512;
    let mut base = f32s(&mut rng, m * h, -2.0, 2.0);
    let soft = f32s(&mut rng, 5 * h, -1.5, 1.5);
    let dst_rows = [1u32, 2, 3, 12, 13];

    let x_f32 = Tensor::from_f32(&ctx, &base, &[m, h]).unwrap();
    let x_bf16 = bf16_tensor(&ctx, &base, &[m, h]);
    let src_t = Tensor::from_f32(&ctx, &soft, &[5, h]).unwrap();
    let rows_t = u32_tensor(&ctx, &dst_rows);

    let pass = ctx.begin().unwrap();
    scatter_soft_tokens(&ctx, &pass, &src_t, &rows_t, &x_f32, &x_bf16, h, 5).unwrap();
    pass.commit_wait().unwrap();

    for (si, &r) in dst_rows.iter().enumerate() {
        let ur = r as usize;
        base[ur * h..(ur + 1) * h].copy_from_slice(&soft[si * h..(si + 1) * h]);
    }
    assert_close(&x_f32.to_f32().unwrap(), &base, 1e-6, 1e-6);
    assert_close(&x_bf16.to_f32().unwrap(), &base, 2e-2, 1e-2);
}

#[test]
fn vision_pos_norm_rope2d_attn64_and_pool_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(22);

    // 1. eg2_v_add_pos_norm on gemma4v width H = 768.
    let h = 768usize;
    let m = 27usize; // e.g., 18 + 9 patches across 2 packed images
    let pos_size = 32usize;
    let x_init = f32s(&mut rng, m * h, -1.5, 1.5);
    let pos_tbl = f32s(&mut rng, 2 * pos_size * h, -0.5, 0.5);
    let ln1_w = f32s(&mut rng, h, 0.7, 1.3);
    let pos_x: Vec<u32> = (0..m)
        .map(|i| if i < 18 { i as u32 % 6 } else { (i - 18) as u32 % 3 })
        .collect();
    let pos_y: Vec<u32> = (0..m)
        .map(|i| if i < 18 { i as u32 / 6 } else { (i - 18) as u32 / 3 })
        .collect();

    let x_t = Tensor::from_f32(&ctx, &x_init, &[m, h]).unwrap();
    let tbl_t = Tensor::from_f32(&ctx, &pos_tbl, &[2 * pos_size, h]).unwrap();
    let px_t = u32_tensor(&ctx, &pos_x);
    let py_t = u32_tensor(&ctx, &pos_y);
    let ln1_t = Tensor::from_f32(&ctx, &ln1_w, &[h]).unwrap();
    let ob_t = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let of_t = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    vision_add_pos_norm(
        &ctx,
        &pass,
        &x_t,
        &tbl_t,
        &px_t,
        &py_t,
        &ln1_t,
        &ob_t,
        Some(&of_t),
        h,
        pos_size,
        m,
        1e-6,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_x = x_init.clone();
    let mut cpu_norm = vec![0.0f32; m * h];
    for r in 0..m {
        let xb = &pos_tbl[pos_x[r] as usize * h..(pos_x[r] as usize + 1) * h];
        let yb = &pos_tbl[(pos_size + pos_y[r] as usize) * h
            ..(pos_size + pos_y[r] as usize + 1) * h];
        for c in 0..h {
            cpu_x[r * h + c] += xb[c] + yb[c];
        }
        let nr = eg2_rmsnorm_row(&cpu_x[r * h..(r + 1) * h], Some(&ln1_w), 1e-6);
        cpu_norm[r * h..(r + 1) * h].copy_from_slice(&nr);
    }
    assert_close(&x_t.to_f32().unwrap(), &cpu_x, 1e-5, 1e-5);
    assert_close(&of_t.to_f32().unwrap(), &cpu_norm, 1e-4, 1e-4);
    assert_close(&ob_t.to_f32().unwrap(), &cpu_norm, 2e-2, 2e-2);

    // 2. eg2_v_qkv_rope2d_64 + eg2::attention head_dim=64 (MU vs scalar vs CPU).
    let n_head = 12usize;
    let d = 64usize;
    let q_in = f32s(&mut rng, m * h, -2.0, 2.0);
    let k_in = f32s(&mut rng, m * h, -2.0, 2.0);
    let v_in = f32s(&mut rng, m * h, -2.0, 2.0);
    let qn = f32s(&mut rng, d, 0.7, 1.3);
    let kn = f32s(&mut rng, d, 0.7, 1.3);
    let inv_freq: Vec<f32> =
        (0..16).map(|i| 1.0 / 100.0f32.powf((2 * i) as f32 / 32.0)).collect();

    let q_f32_t = Tensor::from_f32(&ctx, &q_in, &[m, h]).unwrap();
    let k_f32_t = Tensor::from_f32(&ctx, &k_in, &[m, h]).unwrap();
    let v_f32_t = Tensor::from_f32(&ctx, &v_in, &[m, h]).unwrap();
    let qn_t = Tensor::from_f32(&ctx, &qn, &[d]).unwrap();
    let kn_t = Tensor::from_f32(&ctx, &kn, &[d]).unwrap();
    let invf_t = Tensor::from_f32(&ctx, &inv_freq, &[16]).unwrap();
    let q_f16_t = Tensor::uninit(&ctx, &[m, h], DType::F16).unwrap();
    let k_f16_t = Tensor::uninit(&ctx, &[m, h], DType::F16).unwrap();
    let v_f16_t = Tensor::uninit(&ctx, &[m, h], DType::F16).unwrap();

    let mut bounds = Vec::with_capacity(2 * m);
    for r in 0..m {
        if r < 18 {
            bounds.extend_from_slice(&[0u32, 18]);
        } else {
            bounds.extend_from_slice(&[18u32, m as u32]);
        }
    }
    let bounds_t = u32_tensor(&ctx, &bounds);
    let out_mu_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let out_mu_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();
    let out_sc_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let out_sc_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    vision_qkv_rope2d_64(
        &ctx, &pass, &q_f32_t, &k_f32_t, &v_f32_t, &qn_t, &kn_t, &invf_t, &px_t, &py_t,
        &q_f16_t, &k_f16_t, &v_f16_t, n_head, m, 1e-6,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_mu_bf16,
        None,
        n_head,
        n_head,
        d,
        0,
        m,
        false,
    )
    .unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_mu_bf16,
        Some(&out_mu_f32),
        n_head,
        n_head,
        d,
        0,
        m,
        false,
    )
    .unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_sc_bf16,
        None,
        n_head,
        n_head,
        d,
        0,
        m,
        true,
    )
    .unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_sc_bf16,
        Some(&out_sc_f32),
        n_head,
        n_head,
        d,
        0,
        m,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_q = vec![0.0f32; m * h];
    let mut cpu_k = vec![0.0f32; m * h];
    let mut cpu_v = vec![0.0f32; m * h];
    for r in 0..m {
        for hi in 0..n_head {
            let s = (r * n_head + hi) * d;
            let mut qh = eg2_rmsnorm_row(&q_in[s..s + d], Some(&qn), 1e-6);
            eg2_v_rope2d_64(&mut qh, pos_x[r], pos_y[r], 100.0);
            cpu_q[s..s + d].copy_from_slice(&qh);

            let mut kh = eg2_rmsnorm_row(&k_in[s..s + d], Some(&kn), 1e-6);
            eg2_v_rope2d_64(&mut kh, pos_x[r], pos_y[r], 100.0);
            cpu_k[s..s + d].copy_from_slice(&kh);

            let vh = eg2_rmsnorm_row(&v_in[s..s + d], None, 1e-6);
            cpu_v[s..s + d].copy_from_slice(&vh);
        }
    }
    assert_close(&q_f16_t.to_f32().unwrap(), &cpu_q, 1e-2, 1e-2);
    assert_close(&k_f16_t.to_f32().unwrap(), &cpu_k, 1e-2, 1e-2);
    assert_close(&v_f16_t.to_f32().unwrap(), &cpu_v, 1e-2, 1e-2);

    let cpu_heads =
        eg2_attention(&cpu_q, &cpu_k, &cpu_v, &bounds, n_head, n_head, d, 0);
    assert_close(&out_mu_f32.to_f32().unwrap(), &cpu_heads, 1e-2, 1e-2);
    assert_close(&out_sc_f32.to_f32().unwrap(), &cpu_heads, 1e-2, 1e-2);
    assert_close(&out_mu_bf16.to_f32().unwrap(), &cpu_heads, 3e-2, 2e-2);
    assert_close(&out_sc_bf16.to_f32().unwrap(), &cpu_heads, 3e-2, 2e-2);

    // 3. eg2_v_pool_norm across 2 packed images (soft=2 + soft=1 = 3).
    let pool_meta = [0u32, 6, 0, 0, 0, 6, 1, 0, 18, 3, 0, 0];
    let meta_t = u32_tensor(&ctx, &pool_meta);
    let p_bf16 = Tensor::uninit(&ctx, &[3, h], DType::BF16).unwrap();
    let p_f32 = Tensor::uninit(&ctx, &[3, h], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    vision_pool_norm(&ctx, &pass, &x_t, &meta_t, &p_bf16, Some(&p_f32), h, 3, 3, 1e-6)
        .unwrap();
    pass.commit_wait().unwrap();
    let cpu_pool = eg2_v_pool_norm(&cpu_x, &pool_meta, h, 3, 1e-6);
    assert_close(&p_f32.to_f32().unwrap(), &cpu_pool, 1e-4, 1e-4);
    assert_close(&p_bf16.to_f32().unwrap(), &cpu_pool, 2e-2, 2e-2);
}

#[test]
fn vision_qkv_rope2d_bf16_matches_unfused_and_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(77);
    let n_head = 12usize;
    let d = 64usize;
    let h = n_head * d; // 768 (matches EmbeddingGemma 2 Vision)
    let eps = 1e-6f32;

    let inv_freq: Vec<f32> =
        (0..16).map(|i| 1.0 / 100.0f32.powf((2 * i) as f32 / 32.0)).collect();
    let invf_t = Tensor::from_f32(&ctx, &inv_freq, &[16]).unwrap();

    let w_q_f32 = f32s(&mut rng, h * h, -0.15, 0.15);
    let w_k_f32 = f32s(&mut rng, h * h, -0.15, 0.15);
    let w_v_f32 = f32s(&mut rng, h * h, -0.15, 0.15);
    let qn = f32s(&mut rng, d, 0.5, 1.5);
    let kn = f32s(&mut rng, d, 0.5, 1.5);
    let qn_t = Tensor::from_f32(&ctx, &qn, &[d]).unwrap();
    let kn_t = Tensor::from_f32(&ctx, &kn, &[d]).unwrap();

    let to_bf16_bytes = |v: &[f32]| -> Vec<u8> {
        let b: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
        bytemuck::cast_slice(&b).to_vec()
    };
    let w_q = glm53::QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&w_q_f32),
        GgmlType::Bf16,
        h,
        h,
    )
    .unwrap();
    let w_k = glm53::QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&w_k_f32),
        GgmlType::Bf16,
        h,
        h,
    )
    .unwrap();
    let w_v = glm53::QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&w_v_f32),
        GgmlType::Bf16,
        h,
        h,
    )
    .unwrap();

    // Test both small ragged M (37 -> tests subgroup tail) and multi-tile M (135 -> swizzle).
    for m in [37usize, 135usize] {
        let x_f32 = f32s(&mut rng, m * h, -0.5, 0.5);
        let x_bf16 =
            Tensor::from_bytes(&ctx, &to_bf16_bytes(&x_f32), &[m, h], DType::BF16)
                .unwrap();
        let x_f32_t = Tensor::from_f32(&ctx, &x_f32, &[m, h]).unwrap();
        let pos_x: Vec<u32> = (0..m).map(|i| (i % 15) as u32).collect();
        let pos_y: Vec<u32> = (0..m).map(|i| (i / 15) as u32).collect();
        let px_t = u32_tensor(&ctx, &pos_x);
        let py_t = u32_tensor(&ctx, &pos_y);

        let q_f32 = Tensor::uninit(&ctx, &[m * h], DType::F32).unwrap();
        let k_f32 = Tensor::uninit(&ctx, &[m * h], DType::F32).unwrap();
        let v_f32 = Tensor::uninit(&ctx, &[m * h], DType::F32).unwrap();
        let q_ref = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let k_ref = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let v_ref = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let q_fused = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let k_fused = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let v_fused = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();

        let pass = ctx.begin().unwrap();
        embeddinggemma2::proj_sets(
            &ctx,
            &pass,
            &x_f32_t,
            &x_bf16,
            &[(&w_q, &q_f32), (&w_k, &k_f32), (&w_v, &v_f32)],
            m,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        vision_qkv_rope2d_64(
            &ctx, &pass, &q_f32, &k_f32, &v_f32, &qn_t, &kn_t, &invf_t, &px_t, &py_t,
            &q_ref, &k_ref, &v_ref, n_head, m, eps,
        )
        .unwrap();
        vision_qkv_rope2d_bf16(
            &ctx, &pass, &x_bf16, &w_q, &w_k, &w_v, &qn_t, &kn_t, &invf_t, &px_t,
            &py_t, &q_fused, &k_fused, &v_fused, n_head, m, eps,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_close(&q_fused.to_f32().unwrap(), &q_ref.to_f32().unwrap(), 2e-3, 2e-3);
        assert_close(&k_fused.to_f32().unwrap(), &k_ref.to_f32().unwrap(), 2e-3, 2e-3);
        assert_close(&v_fused.to_f32().unwrap(), &v_ref.to_f32().unwrap(), 2e-3, 2e-3);
    }
}

#[test]
fn vision_qkv_rope2d_q8_0_matches_unfused_and_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(88);
    let n_head = 12usize;
    let d = 64usize;
    let h = n_head * d; // 768 (matches EmbeddingGemma 2 Vision)
    let eps = 1e-6f32;

    let inv_freq: Vec<f32> =
        (0..16).map(|i| 1.0 / 100.0f32.powf((2 * i) as f32 / 32.0)).collect();
    let invf_t = Tensor::from_f32(&ctx, &inv_freq, &[16]).unwrap();

    let random_q8_0 = |rng: &mut StdRng, values: usize| -> Vec<u8> {
        let nb = values / GgmlType::Q8_0.block_values();
        let bb = GgmlType::Q8_0.block_bytes();
        let mut b: Vec<u8> = (0..nb * bb).map(|_| rng.r#gen()).collect();
        for blk in b.chunks_exact_mut(bb) {
            let scale = f16::from_f32(rng.gen_range(0.002..0.02));
            blk[0..2].copy_from_slice(&scale.to_bits().to_le_bytes());
        }
        b
    };
    let r_q = random_q8_0(&mut rng, h * h);
    let r_k = random_q8_0(&mut rng, h * h);
    let r_v = random_q8_0(&mut rng, h * h);
    let w_q = glm53::QWeight::from_bytes(&ctx, &r_q, GgmlType::Q8_0, h, h).unwrap();
    let w_k = glm53::QWeight::from_bytes(&ctx, &r_k, GgmlType::Q8_0, h, h).unwrap();
    let w_v = glm53::QWeight::from_bytes(&ctx, &r_v, GgmlType::Q8_0, h, h).unwrap();

    let qn = f32s(&mut rng, d, 0.5, 1.5);
    let kn = f32s(&mut rng, d, 0.5, 1.5);
    let qn_t = Tensor::from_f32(&ctx, &qn, &[d]).unwrap();
    let kn_t = Tensor::from_f32(&ctx, &kn, &[d]).unwrap();

    // Test ragged tail (37), multi-tile (135), and 8-wide swizzled multi-tile (1037).
    for m in [37usize, 135usize, 1037usize] {
        let x_f32: Vec<f32> = f32s(&mut rng, m * h, -0.5, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let x_bf16 = bf16_tensor(&ctx, &x_f32, &[m, h]);
        let x_f32_t = Tensor::from_f32(&ctx, &x_f32, &[m, h]).unwrap();
        let pos_x: Vec<u32> = (0..m).map(|i| (i % 15) as u32).collect();
        let pos_y: Vec<u32> = (0..m).map(|i| (i / 15) as u32).collect();
        let px_t = u32_tensor(&ctx, &pos_x);
        let py_t = u32_tensor(&ctx, &pos_y);

        let q_f32 = Tensor::uninit(&ctx, &[m * h], DType::F32).unwrap();
        let k_f32 = Tensor::uninit(&ctx, &[m * h], DType::F32).unwrap();
        let v_f32 = Tensor::uninit(&ctx, &[m * h], DType::F32).unwrap();
        let q_ref = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let k_ref = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let v_ref = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let q_fused = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let k_fused = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();
        let v_fused = Tensor::uninit(&ctx, &[m * h], DType::F16).unwrap();

        let pass = ctx.begin().unwrap();
        embeddinggemma2::proj_sets(
            &ctx,
            &pass,
            &x_f32_t,
            &x_bf16,
            &[(&w_q, &q_f32), (&w_k, &k_f32), (&w_v, &v_f32)],
            m,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        vision_qkv_rope2d_64(
            &ctx, &pass, &q_f32, &k_f32, &v_f32, &qn_t, &kn_t, &invf_t, &px_t, &py_t,
            &q_ref, &k_ref, &v_ref, n_head, m, eps,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        vision_qkv_rope2d_q8_0(
            &ctx, &pass, &x_bf16, &w_q, &w_k, &w_v, &qn_t, &kn_t, &invf_t, &px_t,
            &py_t, &q_fused, &k_fused, &v_fused, n_head, m, eps,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        let q_got = q_fused.to_f32().unwrap();
        let k_got = k_fused.to_f32().unwrap();
        let v_got = v_fused.to_f32().unwrap();
        assert_close(&q_got, &q_ref.to_f32().unwrap(), 5e-3, 5e-3);
        assert_close(&k_got, &k_ref.to_f32().unwrap(), 5e-3, 5e-3);
        assert_close(&v_got, &v_ref.to_f32().unwrap(), 5e-3, 5e-3);

        // Also cross-check against CPU reference on the small ragged case.
        if m == 37 {
            let deq_q8 = |raw: &[u8]| -> Vec<f32> {
                let mut out = vec![0.0f32; h * h];
                crate::gguf::dequantize(GgmlType::Q8_0, raw, &mut out).unwrap();
                out
            };
            let matmul = |w: &[f32]| -> Vec<f32> {
                let mut y = vec![0.0f32; m * h];
                for r in 0..m {
                    for c in 0..h {
                        let mut sum = 0.0f32;
                        for l in 0..h {
                            sum += x_f32[r * h + l] * w[c * h + l];
                        }
                        y[r * h + c] = sum;
                    }
                }
                y
            };
            let q_lin = matmul(&deq_q8(&r_q));
            let k_lin = matmul(&deq_q8(&r_k));
            let v_lin = matmul(&deq_q8(&r_v));
            let mut cpu_q = vec![0.0f32; m * h];
            let mut cpu_k = vec![0.0f32; m * h];
            let mut cpu_v = vec![0.0f32; m * h];
            for r in 0..m {
                for hd in 0..n_head {
                    let s = (r * n_head + hd) * d;
                    let mut qh = eg2_rmsnorm_row(&q_lin[s..s + d], Some(&qn), eps);
                    eg2_v_rope2d_64(&mut qh, pos_x[r], pos_y[r], 100.0);
                    cpu_q[s..s + d].copy_from_slice(&qh);
                    let mut kh = eg2_rmsnorm_row(&k_lin[s..s + d], Some(&kn), eps);
                    eg2_v_rope2d_64(&mut kh, pos_x[r], pos_y[r], 100.0);
                    cpu_k[s..s + d].copy_from_slice(&kh);
                    let vh = eg2_rmsnorm_row(&v_lin[s..s + d], None, eps);
                    cpu_v[s..s + d].copy_from_slice(&vh);
                }
            }
            assert_close(&q_got, &cpu_q, 2e-2, 2e-2);
            assert_close(&k_got, &cpu_k, 2e-2, 2e-2);
            assert_close(&v_got, &cpu_v, 2e-2, 2e-2);
        }
    }
}

#[test]
fn audio_sscp_norms_glu_conv_dw_rpe_attn_and_bias_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(33);

    // 1. Two-stage SSCP Conv2D + per-channel LayerNorm + ReLU (including odd T).
    let t_in = 17usize;
    let f_in = 128usize;
    let mel = f32s(&mut rng, t_in * f_in, -7.0, 1.0);
    let w0 = f32s(&mut rng, 3 * 3 * 128, -0.3, 0.3);
    let nw0 = f32s(&mut rng, 128, 0.7, 1.3);
    let w1 = f32s(&mut rng, 3 * 3 * 128 * 32, -0.2, 0.2);
    let nw1 = f32s(&mut rng, 32, 0.7, 1.3);

    let t1 = (t_in - 1) / 2 + 1;
    let f1 = (f_in - 1) / 2 + 1;
    let t2 = (t1 - 1) / 2 + 1;
    let f2 = (f1 - 1) / 2 + 1;
    assert_eq!(f2 * 32, 1024);

    let x_mel = Tensor::from_f32(&ctx, &mel, &[t_in * f_in]).unwrap();
    let w0_t = Tensor::from_f32(&ctx, &w0, &[w0.len()]).unwrap();
    let nw0_t = Tensor::from_f32(&ctx, &nw0, &[128]).unwrap();
    let w1_t = Tensor::from_f32(&ctx, &w1, &[w1.len()]).unwrap();
    let nw1_t = Tensor::from_f32(&ctx, &nw1, &[32]).unwrap();
    let mid_sscp = Tensor::uninit(&ctx, &[t1 * f1 * 128], DType::F32).unwrap();
    let out_sscp_f32 = Tensor::uninit(&ctx, &[t2, 1024], DType::F32).unwrap();
    let out_sscp_bf16 = Tensor::uninit(&ctx, &[t2, 1024], DType::BF16).unwrap();

    let pass = ctx.begin().unwrap();
    audio_sscp_conv2d(
        &ctx, &pass, &x_mel, &w0_t, &nw0_t, &mid_sscp, None, t_in, f_in, 1, 128, 1e-6,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    audio_sscp_conv2d(
        &ctx,
        &pass,
        &mid_sscp,
        &w1_t,
        &nw1_t,
        &out_sscp_f32,
        Some(&out_sscp_bf16),
        t1,
        f1,
        128,
        32,
        1e-6,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let cpu_mid = eg2_a_sscp_conv2d(&mel, &w0, &nw0, t_in, f_in, 1, 128, 1e-6);
    let cpu_sscp = eg2_a_sscp_conv2d(&cpu_mid, &w1, &nw1, t1, f1, 128, 32, 1e-6);
    assert_close(&mid_sscp.to_f32().unwrap(), &cpu_mid, 1e-4, 1e-4);
    assert_close(&out_sscp_f32.to_f32().unwrap(), &cpu_sscp, 1e-4, 1e-4);
    assert_close(&out_sscp_bf16.to_f32().unwrap(), &cpu_sscp, 2e-2, 2e-2);

    // 2. RMSNorm+clamp, clamp+SiLU+clamp, post_res+ln2, clamp_glu, conv_dw5, bias_rmsnorm.
    let h = 1024usize;
    let m = 18usize;
    let x_vec = f32s(&mut rng, m * h, -3.0, 3.0);
    let w_vec = f32s(&mut rng, h, 0.7, 1.3);
    let w2_vec = f32s(&mut rng, h, 0.7, 1.3);
    let x_t = Tensor::from_f32(&ctx, &x_vec, &[m, h]).unwrap();
    let w_t = Tensor::from_f32(&ctx, &w_vec, &[h]).unwrap();
    let w2_t = Tensor::from_f32(&ctx, &w2_vec, &[h]).unwrap();
    let rc_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let rc_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    audio_rmsnorm_clamp(
        &ctx,
        &pass,
        &x_t,
        Some(&w_t),
        &rc_bf16,
        Some(&rc_f32),
        h,
        m,
        1e-6,
        -0.9,
        1.1,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_rc = vec![0.0f32; m * h];
    for r in 0..m {
        let nr = eg2_rmsnorm_row(&x_vec[r * h..(r + 1) * h], Some(&w_vec), 1e-6);
        for c in 0..h {
            cpu_rc[r * h + c] = nr[c].clamp(-0.9, 1.1);
        }
    }
    assert_close(&rc_f32.to_f32().unwrap(), &cpu_rc, 1e-4, 1e-4);
    assert_close(&rc_bf16.to_f32().unwrap(), &cpu_rc, 2e-2, 2e-2);

    // clamp_silu_clamp
    let silu_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let silu_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    audio_clamp_silu_clamp(
        &ctx,
        &pass,
        &x_t,
        &silu_bf16,
        Some(&silu_f32),
        h,
        m,
        -1.2,
        1.4,
        -0.5,
        0.8,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let cpu_silu: Vec<f32> = x_vec
        .iter()
        .map(|&v| {
            let c = v.clamp(-1.2, 1.4);
            (c / (1.0 + (-c).exp())).clamp(-0.5, 0.8)
        })
        .collect();
    assert_close(&silu_f32.to_f32().unwrap(), &cpu_silu, 1e-5, 1e-5);

    // post_res (with sub clamp, post_norm, res_scale=0.5, out_norm, out_bf16)
    let sub_vec = f32s(&mut rng, m * h, -2.5, 2.5);
    let sub_t = Tensor::from_f32(&ctx, &sub_vec, &[m, h]).unwrap();
    let res_t = Tensor::from_f32(&ctx, &x_vec, &[m, h]).unwrap();
    let res_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    audio_post_res(
        &ctx,
        &pass,
        &sub_t,
        Some(&w_t),
        Some(&w2_t),
        &res_t,
        Some(&res_bf16),
        h,
        m,
        1e-6,
        -1.5,
        1.5,
        0.5,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_pr = vec![0.0f32; m * h];
    for r in 0..m {
        let clamped: Vec<f32> =
            sub_vec[r * h..(r + 1) * h].iter().map(|&v| v.clamp(-1.5, 1.5)).collect();
        let pn = eg2_rmsnorm_row(&clamped, Some(&w_vec), 1e-6);
        let added: Vec<f32> = x_vec[r * h..(r + 1) * h]
            .iter()
            .zip(&pn)
            .map(|(&rx, &p)| rx + 0.5 * p)
            .collect();
        let final_r = eg2_rmsnorm_row(&added, Some(&w2_vec), 1e-6);
        cpu_pr[r * h..(r + 1) * h].copy_from_slice(&final_r);
    }
    assert_close(&res_t.to_f32().unwrap(), &cpu_pr, 1e-4, 1e-4);
    assert_close(&res_bf16.to_f32().unwrap(), &cpu_pr, 2e-2, 2e-2);

    // clamp_glu
    let glu_in = f32s(&mut rng, m * 2 * h, -2.5, 2.5);
    let glu_t = Tensor::from_f32(&ctx, &glu_in, &[m, 2 * h]).unwrap();
    let glu_out = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    audio_clamp_glu(&ctx, &pass, &glu_t, &glu_out, h, m, -1.8, 1.7).unwrap();
    pass.commit_wait().unwrap();
    let mut cpu_glu = vec![0.0f32; m * h];
    for r in 0..m {
        for c in 0..h {
            let a = glu_in[r * 2 * h + c].clamp(-1.8, 1.7);
            let b = glu_in[r * 2 * h + h + c].clamp(-1.8, 1.7);
            cpu_glu[r * h + c] = a / (1.0 + (-b).exp());
        }
    }
    assert_close(&glu_out.to_f32().unwrap(), &cpu_glu, 1e-5, 1e-5);

    // conv_dw5_norm_silu (exercises boundary t < 4 AND t >= 4)
    let cw5 = f32s(&mut rng, 5 * h, -0.4, 0.4);
    let cw5_t = Tensor::from_f32(&ctx, &cw5, &[5, h]).unwrap();
    let cdw_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let cdw_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    audio_conv_dw5_norm_silu(
        &ctx,
        &pass,
        &glu_out,
        &cw5_t,
        &w_t,
        &cdw_bf16,
        Some(&cdw_f32),
        h,
        m,
        1e-6,
        -1.2,
        1.2,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let cpu_cdw =
        eg2_a_conv_dw5_norm_silu(&cpu_glu, &cw5, &w_vec, h, m, 1e-6, -1.2, 1.2);
    assert_close(&cdw_f32.to_f32().unwrap(), &cpu_cdw, 1e-4, 1e-4);
    assert_close(&cdw_bf16.to_f32().unwrap(), &cpu_cdw, 2e-2, 2e-2);

    // audio_attn_rpe_128 (exercises t < 12 AND t >= 12 boundary with max_past=12)
    let n_head = 8usize;
    let max_past = 12usize;
    let q_v = f32s(&mut rng, m * h, -2.0, 2.0);
    let k_v = f32s(&mut rng, m * h, -2.0, 2.0);
    let v_v = f32s(&mut rng, m * h, -2.0, 2.0);
    let rpe_v = f32s(&mut rng, (max_past + 1) * h, -1.0, 1.0);
    let pds_v = f32s(&mut rng, 128, 0.05, 1.5);
    let q_scale = (1.0f32 / 128.0f32.sqrt()) / 2.0f32.ln();
    let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();
    let qt = Tensor::from_f32(&ctx, &q_v, &[m, h]).unwrap();
    let kt = Tensor::from_f32(&ctx, &k_v, &[m, h]).unwrap();
    let vt = Tensor::from_f32(&ctx, &v_v, &[m, h]).unwrap();
    let rt = Tensor::from_f32(&ctx, &rpe_v, &[max_past + 1, h]).unwrap();
    let pt = Tensor::from_f32(&ctx, &pds_v, &[128]).unwrap();
    let a_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let a_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    audio_attn_rpe_128(
        &ctx,
        &pass,
        &qt,
        &kt,
        &vt,
        &rt,
        &pt,
        &a_bf16,
        Some(&a_f32),
        n_head,
        m,
        max_past,
        q_scale,
        k_scale,
        50.0,
        (-1.6, 1.6),
        (-1.5, 1.5),
        (-1.4, 1.4),
        (-1.3, 1.3),
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let cpu_attn = eg2_a_attn_rpe_128(
        &q_v,
        &k_v,
        &v_v,
        &rpe_v,
        &pds_v,
        n_head,
        m,
        max_past,
        q_scale,
        k_scale,
        50.0,
        (-1.6, 1.6),
        (-1.5, 1.5),
        (-1.4, 1.4),
        (-1.3, 1.3),
    );
    assert_close(&a_f32.to_f32().unwrap(), &cpu_attn, 1e-4, 1e-4);
    assert_close(&a_bf16.to_f32().unwrap(), &cpu_attn, 2e-2, 2e-2);

    // audio_bias_rmsnorm on D = 1536
    let d1536 = 1536usize;
    let bx = f32s(&mut rng, m * d1536, -2.0, 2.0);
    let bb = f32s(&mut rng, d1536, -0.5, 0.5);
    let bx_t = Tensor::from_f32(&ctx, &bx, &[m, d1536]).unwrap();
    let bb_t = Tensor::from_f32(&ctx, &bb, &[d1536]).unwrap();
    let br_bf16 = Tensor::uninit(&ctx, &[m, d1536], DType::BF16).unwrap();
    let br_f32 = Tensor::uninit(&ctx, &[m, d1536], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    audio_bias_rmsnorm(
        &ctx,
        &pass,
        &bx_t,
        &bb_t,
        &br_bf16,
        Some(&br_f32),
        d1536,
        m,
        1e-6,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let mut cpu_br = Vec::with_capacity(m * d1536);
    for r in 0..m {
        let sum: Vec<f32> = bx[r * d1536..(r + 1) * d1536]
            .iter()
            .zip(&bb)
            .map(|(&a, &b)| a + b)
            .collect();
        cpu_br.extend(eg2_rmsnorm_row(&sum, None, 1e-6));
    }
    assert_close(&br_f32.to_f32().unwrap(), &cpu_br, 1e-4, 1e-4);
    assert_close(&br_bf16.to_f32().unwrap(), &cpu_br, 2e-2, 2e-2);
}

#[test]
fn f16_test_helper_roundtrips_cleanly() {
    let ctx = ctx();
    let data = [1.0f32, -2.5, 0.25, 4.0];
    let t = f16_tensor(&ctx, &data, &[4]);
    assert_close(&t.to_f32().unwrap(), &data, 1e-3, 1e-3);
}

#[test]
fn audio_sscp_conv2d_general_multi_channel_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(31);
    // `c_out != 32` with `1 < c_in <= 128` exercises the multi-channel branch
    // of `eg2_a_sscp_conv2d` rather than `eg2_a_sscp_conv2d_g32`.
    let (t_in, f_in, c_in, c_out) = (9usize, 16usize, 8usize, 16usize);
    let t_out = (t_in - 1) / 2 + 1;
    let f_out = (f_in - 1) / 2 + 1;
    let x = f32s(&mut rng, t_in * f_in * c_in, -2.0, 2.0);
    let w = f32s(&mut rng, 9 * c_in * c_out, -0.3, 0.3);
    let nw = f32s(&mut rng, c_out, 0.7, 1.3);

    let x_t = Tensor::from_f32(&ctx, &x, &[x.len()]).unwrap();
    let w_t = Tensor::from_f32(&ctx, &w, &[w.len()]).unwrap();
    let nw_t = Tensor::from_f32(&ctx, &nw, &[c_out]).unwrap();
    let out_f32 = Tensor::uninit(&ctx, &[t_out * f_out * c_out], DType::F32).unwrap();
    let out_bf16 = Tensor::uninit(&ctx, &[t_out * f_out * c_out], DType::BF16).unwrap();

    let pass = ctx.begin().unwrap();
    audio_sscp_conv2d(
        &ctx,
        &pass,
        &x_t,
        &w_t,
        &nw_t,
        &out_f32,
        Some(&out_bf16),
        t_in,
        f_in,
        c_in,
        c_out,
        1e-6,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let want = eg2_a_sscp_conv2d(&x, &w, &nw, t_in, f_in, c_in, c_out, 1e-6);
    assert_close(&out_f32.to_f32().unwrap(), &want, 1e-4, 1e-4);
    assert_close(&out_bf16.to_f32().unwrap(), &want, 2e-2, 2e-2);
}

fn cpu_rope2d(v: &mut [f32], pos_x: u32, pos_y: u32, theta: f32) {
    let d = v.len();
    let half = d / 2;
    let pairs = d / 4;
    for i in 0..pairs {
        let inv = 1.0 / theta.powf((2 * i) as f32 / half as f32);
        let ax = pos_x as f32 * inv;
        let (sx, cx) = ax.sin_cos();
        let (x0, x1) = (v[i], v[i + pairs]);
        v[i] = x0 * cx - x1 * sx;
        v[i + pairs] = x0 * sx + x1 * cx;

        let ay = pos_y as f32 * inv;
        let (sy, cy) = ay.sin_cos();
        let (y0, y1) = (v[half + i], v[half + pairs + i]);
        v[half + i] = y0 * cy - y1 * sy;
        v[half + pairs + i] = y0 * sy + y1 * cy;
    }
}

#[test]
fn vision_head_dim_72_std_pool_clamp_and_k16_gemm_match_cpu() {
    use crate::gguf::GgmlType;
    use crate::kernels::glm53::QWeight;

    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(72);

    // 1. head_dim = 72, n_head = 16, H = 1152, m = 45 (packed 27 + 18 patches; crosses BQ=32!).
    let n_head = 16usize;
    let d = 72usize;
    let h = n_head * d;
    let m = 45usize;
    let q_in = f32s(&mut rng, m * h, -1.5, 1.5);
    let k_in = f32s(&mut rng, m * h, -1.5, 1.5);
    let v_in = f32s(&mut rng, m * h, -1.5, 1.5);
    let qn = f32s(&mut rng, d, 0.7, 1.3);
    let kn = f32s(&mut rng, d, 0.7, 1.3);
    let inv_freq: Vec<f32> =
        (0..18).map(|i| 1.0 / 100.0f32.powf((2 * i) as f32 / 36.0)).collect();
    let pos_x: Vec<u32> = (0..m)
        .map(|i| if i < 27 { (i % 9) as u32 } else { ((i - 27) % 6) as u32 })
        .collect();
    let pos_y: Vec<u32> = (0..m)
        .map(|i| if i < 27 { (i / 9) as u32 } else { ((i - 27) / 6) as u32 })
        .collect();

    let mut bounds = Vec::with_capacity(2 * m);
    for r in 0..m {
        if r < 27 {
            bounds.extend_from_slice(&[0u32, 27]);
        } else {
            bounds.extend_from_slice(&[27u32, m as u32]);
        }
    }

    let q_f32_t = Tensor::from_f32(&ctx, &q_in, &[m, h]).unwrap();
    let k_f32_t = Tensor::from_f32(&ctx, &k_in, &[m, h]).unwrap();
    let v_f32_t = Tensor::from_f32(&ctx, &v_in, &[m, h]).unwrap();
    let qn_t = Tensor::from_f32(&ctx, &qn, &[d]).unwrap();
    let kn_t = Tensor::from_f32(&ctx, &kn, &[d]).unwrap();
    let invf_t = Tensor::from_f32(&ctx, &inv_freq, &[18]).unwrap();
    let px_t = u32_tensor(&ctx, &pos_x);
    let py_t = u32_tensor(&ctx, &pos_y);
    let bounds_t = u32_tensor(&ctx, &bounds);
    let q_f16_t = Tensor::uninit(&ctx, &[m, h], DType::F16).unwrap();
    let k_f16_t = Tensor::uninit(&ctx, &[m, h], DType::F16).unwrap();
    let v_f16_t = Tensor::uninit(&ctx, &[m, h], DType::F16).unwrap();
    let out_mu_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let out_mu_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();
    let out_sc_bf16 = Tensor::uninit(&ctx, &[m, h], DType::BF16).unwrap();
    let out_sc_f32 = Tensor::uninit(&ctx, &[m, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    vision_qkv_rope2d(
        &ctx, &pass, &q_f32_t, &k_f32_t, &v_f32_t, &qn_t, &kn_t, &invf_t, &px_t, &py_t,
        &q_f16_t, &k_f16_t, &v_f16_t, n_head, d, m, 1e-6,
    )
    .unwrap();
    pass.memory_barrier().unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_mu_bf16,
        None,
        n_head,
        n_head,
        d,
        0,
        m,
        false,
    )
    .unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_mu_bf16,
        Some(&out_mu_f32),
        n_head,
        n_head,
        d,
        0,
        m,
        false,
    )
    .unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_sc_bf16,
        None,
        n_head,
        n_head,
        d,
        0,
        m,
        true,
    )
    .unwrap();
    embeddinggemma2::attention(
        &ctx,
        &pass,
        &q_f16_t,
        &k_f16_t,
        &v_f16_t,
        &bounds_t,
        &out_sc_bf16,
        Some(&out_sc_f32),
        n_head,
        n_head,
        d,
        0,
        m,
        true,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_q = vec![0.0f32; m * h];
    let mut cpu_k = vec![0.0f32; m * h];
    let mut cpu_v = vec![0.0f32; m * h];
    for r in 0..m {
        for hi in 0..n_head {
            let s = (r * n_head + hi) * d;
            let mut qh = eg2_rmsnorm_row(&q_in[s..s + d], Some(&qn), 1e-6);
            cpu_rope2d(&mut qh, pos_x[r], pos_y[r], 100.0);
            cpu_q[s..s + d].copy_from_slice(&qh);
            let mut kh = eg2_rmsnorm_row(&k_in[s..s + d], Some(&kn), 1e-6);
            cpu_rope2d(&mut kh, pos_x[r], pos_y[r], 100.0);
            cpu_k[s..s + d].copy_from_slice(&kh);
            let vh = eg2_rmsnorm_row(&v_in[s..s + d], None, 1e-6);
            cpu_v[s..s + d].copy_from_slice(&vh);
        }
    }
    assert_close(&q_f16_t.to_f32().unwrap(), &cpu_q, 1e-2, 1e-2);
    assert_close(&k_f16_t.to_f32().unwrap(), &cpu_k, 1e-2, 1e-2);
    assert_close(&v_f16_t.to_f32().unwrap(), &cpu_v, 1e-2, 1e-2);

    let cpu_heads =
        eg2_attention(&cpu_q, &cpu_k, &cpu_v, &bounds, n_head, n_head, d, 0);
    assert_close(&out_mu_f32.to_f32().unwrap(), &cpu_heads, 1e-2, 1e-2);
    assert_close(&out_sc_f32.to_f32().unwrap(), &cpu_heads, 1e-2, 1e-2);
    assert_close(&out_mu_bf16.to_f32().unwrap(), &cpu_heads, 3e-2, 2e-2);
    assert_close(&out_sc_bf16.to_f32().unwrap(), &cpu_heads, 3e-2, 2e-2);

    // 2. vision_pool_norm_std with H = 1152 and non-trivial std_bias / std_scale.
    let x_pool = f32s(&mut rng, m * h, -2.0, 2.0);
    let std_b = f32s(&mut rng, h, -0.4, 0.4);
    let std_s = f32s(&mut rng, h, 0.5, 1.5);
    let pool_meta = [
        0u32, 9, 0, 0, // img0 (9x3), ox=0
        0, 9, 1, 0, // ox=1
        0, 9, 2, 0, // ox=2
        27, 6, 0, 0, // img1 (6x3), ox=0
        27, 6, 1, 0, // ox=1
    ];
    let n_soft = 5usize;
    let x_pool_t = Tensor::from_f32(&ctx, &x_pool, &[m, h]).unwrap();
    let sb_t = Tensor::from_f32(&ctx, &std_b, &[h]).unwrap();
    let ss_t = Tensor::from_f32(&ctx, &std_s, &[h]).unwrap();
    let meta_t = u32_tensor(&ctx, &pool_meta);
    let p_bf16 = Tensor::uninit(&ctx, &[n_soft, h], DType::BF16).unwrap();
    let p_f32 = Tensor::uninit(&ctx, &[n_soft, h], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    vision_pool_norm_std(
        &ctx,
        &pass,
        &x_pool_t,
        &meta_t,
        &p_bf16,
        Some(&p_f32),
        Some((&sb_t, &ss_t)),
        h,
        3,
        n_soft,
        1e-6,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let scale = (h as f32).sqrt() / 9.0;
    let mut cpu_pool = vec![0.0f32; n_soft * h];
    for s in 0..n_soft {
        let base = pool_meta[4 * s] as usize;
        let gw = pool_meta[4 * s + 1] as usize;
        let ox = pool_meta[4 * s + 2] as usize;
        let oy = pool_meta[4 * s + 3] as usize;
        let mut row = vec![0.0f32; h];
        for dy in 0..3 {
            for dx in 0..3 {
                let pr = base + (oy * 3 + dy) * gw + (ox * 3 + dx);
                for c in 0..h {
                    row[c] += x_pool[pr * h + c];
                }
            }
        }
        for c in 0..h {
            row[c] = (row[c] * scale - std_b[c]) * std_s[c];
        }
        let nr = eg2_rmsnorm_row(&row, None, 1e-6);
        cpu_pool[s * h..(s + 1) * h].copy_from_slice(&nr);
    }
    assert_close(&p_f32.to_f32().unwrap(), &cpu_pool, 1e-4, 1e-4);
    assert_close(&p_bf16.to_f32().unwrap(), &cpu_pool, 2e-2, 2e-2);

    // 3. clamp_f32_bf16 in-place F32 + BF16.
    let cl_in = f32s(&mut rng, 1029, -5.0, 5.0);
    let cl_f32 = Tensor::from_f32(&ctx, &cl_in, &[cl_in.len()]).unwrap();
    let cl_bf16 = Tensor::uninit(&ctx, &[cl_in.len()], DType::BF16).unwrap();
    let pass = ctx.begin().unwrap();
    clamp_f32_bf16(
        &ctx,
        &pass,
        &cl_f32,
        Some(&cl_f32),
        Some(&cl_bf16),
        cl_in.len(),
        -1.25,
        0.75,
    )
    .unwrap();
    pass.commit_wait().unwrap();
    let cpu_cl: Vec<f32> = cl_in.iter().map(|&v| v.clamp(-1.25, 0.75)).collect();
    assert_close(&cl_f32.to_f32().unwrap(), &cpu_cl, 1e-6, 1e-6);
    assert_close(&cl_bf16.to_f32().unwrap(), &cpu_cl, 2e-2, 1e-2);

    // 4. K % 16 == 0, K % 64 != 0 GEMM (exact MedGemma 2 26B-A4B vision ffn_down: K = 4304, N = 1152).
    let (km, kk, kn) = (37usize, 4304usize, 144usize);
    let x_vec = f32s(&mut rng, km * kk, -0.5, 0.5);
    let w_vec = f32s(&mut rng, kn * kk, -0.05, 0.05);
    let w_f16: Vec<f16> = w_vec.iter().map(|&v| f16::from_f32(v)).collect();
    let qw =
        QWeight::from_bytes(&ctx, bytemuck::cast_slice(&w_f16), GgmlType::F16, kk, kn)
            .unwrap();
    let x_f32_t = Tensor::from_f32(&ctx, &x_vec, &[km, kk]).unwrap();
    let x_bf16_t = bf16_tensor(&ctx, &x_vec, &[km, kk]);
    let y_proj = Tensor::uninit(&ctx, &[km, kn], DType::F32).unwrap();
    let y_scalar = Tensor::uninit(&ctx, &[km, kn], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    embeddinggemma2::proj_sets(&ctx, &pass, &x_f32_t, &x_bf16_t, &[(&qw, &y_proj)], km)
        .unwrap();
    let p_sc = ctx
        .pipeline("eg2_sgemm_k16_f16", embeddinggemma2::SOURCE, MslVersion::V3_1)
        .unwrap();
    pass.dispatch_at(
        &p_sc,
        &[x_f32_t.binding(), qw.t.binding(), y_scalar.binding()],
        &[&u32_bytes(kk), &u32_bytes(kn), &u32_bytes(km)],
        Grid::Threadgroups {
            groups: (kn.div_ceil(16), km.div_ceil(16), 1),
            threadgroup: (256, 1, 1),
        },
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let mut cpu_y = vec![0.0f32; km * kn];
    for r in 0..km {
        for c in 0..kn {
            let mut acc = 0.0f32;
            for k in 0..kk {
                acc += x_vec[r * kk + k] * w_f16[c * kk + k].to_f32();
            }
            cpu_y[r * kn + c] = acc;
        }
    }
    assert_close(&y_scalar.to_f32().unwrap(), &cpu_y, 1e-3, 1e-3);
    assert_close(&y_proj.to_f32().unwrap(), &cpu_y, 5e-2, 2e-2);
}

#[test]
fn audio_fused_ffn_up_silu_and_conv_pw1_glu_bf16_match_unfused() {
    use crate::gguf::GgmlType;
    use crate::kernels::glm53::QWeight;

    let ctx = MetalContext::new().unwrap();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xE62A_F05E);

    for (m, k, n_ff, h_glu) in
        [(37usize, 128usize, 130usize, 66usize), (135, 256, 256, 128)]
    {
        let x_vec = f32s(&mut rng, m * k, -1.5, 1.5);
        let x_bf16 = bf16_tensor(&ctx, &x_vec, &[m, k]);
        let x_f32 = Tensor::from_f32(&ctx, &x_bf16.to_f32().unwrap(), &[m, k]).unwrap();

        // 1. Fused ffn_up + clamp(silu(clamp)) -> BF16 vs unfused proj_sets + audio_clamp_silu_clamp.
        let w_up_f32 = f32s(&mut rng, n_ff * k, -0.12, 0.12);
        let w_up_bf: Vec<bf16> = w_up_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let w_up = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&w_up_bf),
            GgmlType::Bf16,
            k,
            n_ff,
        )
        .unwrap();
        let mid_ref_f32 = Tensor::uninit(&ctx, &[m, n_ff], DType::F32).unwrap();
        let mid_ref_bf16 = Tensor::uninit(&ctx, &[m, n_ff], DType::BF16).unwrap();
        let mid_fused_bf16 = Tensor::uninit(&ctx, &[m, n_ff], DType::BF16).unwrap();
        let (out_min, out_max, inp_min, inp_max) = (-3.5f32, 4.0f32, -0.25f32, 2.5f32);

        let pass = ctx.begin().unwrap();
        embeddinggemma2::proj_sets(
            &ctx,
            &pass,
            &x_f32,
            &x_bf16,
            &[(&w_up, &mid_ref_f32)],
            m,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        audio_clamp_silu_clamp(
            &ctx,
            &pass,
            &mid_ref_f32,
            &mid_ref_bf16,
            None,
            n_ff,
            m,
            out_min,
            out_max,
            inp_min,
            inp_max,
        )
        .unwrap();
        audio_ffn_up_silu_bf16(
            &ctx,
            &pass,
            &x_bf16,
            &w_up,
            &mid_fused_bf16,
            m,
            out_min,
            out_max,
            inp_min,
            inp_max,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert_close(
            &mid_fused_bf16.to_f32().unwrap(),
            &mid_ref_bf16.to_f32().unwrap(),
            2e-2,
            2e-2,
        );

        // 2. Fused conv_pw1 + clamp_glu -> F32 vs unfused proj_sets + audio_clamp_glu.
        let w_pw1_f32 = f32s(&mut rng, 2 * h_glu * k, -0.12, 0.12);
        let w_pw1_bf: Vec<bf16> =
            w_pw1_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let w_pw1 = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&w_pw1_bf),
            GgmlType::Bf16,
            k,
            2 * h_glu,
        )
        .unwrap();
        let glu_in_ref = Tensor::uninit(&ctx, &[m, 2 * h_glu], DType::F32).unwrap();
        let glu_out_ref = Tensor::uninit(&ctx, &[m, h_glu], DType::F32).unwrap();
        let glu_out_fused = Tensor::uninit(&ctx, &[m, h_glu], DType::F32).unwrap();
        let (cmin, cmax) = (-2.75f32, 3.25f32);

        let pass = ctx.begin().unwrap();
        embeddinggemma2::proj_sets(
            &ctx,
            &pass,
            &x_f32,
            &x_bf16,
            &[(&w_pw1, &glu_in_ref)],
            m,
        )
        .unwrap();
        pass.memory_barrier().unwrap();
        audio_clamp_glu(&ctx, &pass, &glu_in_ref, &glu_out_ref, h_glu, m, cmin, cmax)
            .unwrap();
        audio_conv_pw1_glu_bf16(
            &ctx,
            &pass,
            &x_bf16,
            &w_pw1,
            &glu_out_fused,
            m,
            cmin,
            cmax,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert_close(
            &glu_out_fused.to_f32().unwrap(),
            &glu_out_ref.to_f32().unwrap(),
            1e-3,
            1e-3,
        );
    }
}

/// Interleaved A/B timing for the BF16 `_m64` audio FFN-up+SiLU and vision
/// QKV+2D-RoPE kernels. Compare two full binaries (base vs candidate) because
/// the Rust threadgroup size changes from 64 to 128. Prints median/best ms and
/// an FNV-1a output hash for bit-exact verification.
#[test]
#[ignore = "timing only"]
fn eg2_mm_bf16_m64_ab_timing() {
    use crate::gguf::GgmlType;
    use crate::kernels::glm53::QWeight;

    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xE62B_2026);
    let fnv = |v: &[f32]| {
        v.iter().fold(0xcbf2_9ce4_8422_2325u64, |a, x| {
            (a ^ u64::from(x.to_bits())).wrapping_mul(0x100_0000_01b3)
        })
    };

    // 1. Audio fused ffn_up + clamp(silu(clamp)) at Conformer width (K=1024, N=4096).
    {
        let (k, n) = (1024usize, 4096usize);
        let w_f32 = f32s(&mut rng, n * k, -0.1, 0.1);
        let w_bf: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let w_up = QWeight::from_bytes(
            &ctx,
            bytemuck::cast_slice(&w_bf),
            GgmlType::Bf16,
            k,
            n,
        )
        .unwrap();
        for (m, calls) in [(256usize, 16usize), (512, 8)] {
            let x_bf = bf16_tensor(&ctx, &f32s(&mut rng, m * k, -1.0, 1.0), &[m, k]);
            let y_bf = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
            let mut ms = Vec::new();
            for rep in 0..32 {
                let pass = ctx.begin().unwrap();
                for _ in 0..calls {
                    audio_ffn_up_silu_bf16(
                        &ctx, &pass, &x_bf, &w_up, &y_bf, m, -3.5, 4.0, -0.25, 2.5,
                    )
                    .unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                if rep >= 6 {
                    ms.push(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
                }
            }
            ms.sort_by(f64::total_cmp);
            let hash = fnv(&y_bf.to_f32().unwrap());
            eprintln!(
                "AB eg2_aud_ffn_bf16 m={m} median {:.4} best {:.4} ms hash {hash:016x}",
                ms[ms.len() / 2],
                ms[0]
            );
        }
    }

    // 2. Vision fused QKV + RMSNorm + 2D RoPE at EmbeddingGemma 2 Vision width (12x64 = 768).
    {
        let (n_head, d) = (12usize, 64usize);
        let h = n_head * d;
        let inv_freq: Vec<f32> =
            (0..16).map(|i| 1.0 / 100.0f32.powf((2 * i) as f32 / 32.0)).collect();
        let invf_t = Tensor::from_f32(&ctx, &inv_freq, &[16]).unwrap();
        let qn_t = Tensor::from_f32(&ctx, &f32s(&mut rng, d, 0.5, 1.5), &[d]).unwrap();
        let kn_t = Tensor::from_f32(&ctx, &f32s(&mut rng, d, 0.5, 1.5), &[d]).unwrap();
        let mk_w = |rng: &mut StdRng| {
            let v: Vec<bf16> =
                f32s(rng, h * h, -0.15, 0.15).into_iter().map(bf16::from_f32).collect();
            QWeight::from_bytes(&ctx, bytemuck::cast_slice(&v), GgmlType::Bf16, h, h)
                .unwrap()
        };
        let w_q = mk_w(&mut rng);
        let w_k = mk_w(&mut rng);
        let w_v = mk_w(&mut rng);
        for (m, calls) in [(280usize, 16usize), (1120, 4)] {
            let x_bf = bf16_tensor(&ctx, &f32s(&mut rng, m * h, -0.5, 0.5), &[m, h]);
            let pos_x: Vec<u32> = (0..m).map(|i| (i % 28) as u32).collect();
            let pos_y: Vec<u32> = (0..m).map(|i| (i / 28) as u32).collect();
            let px_t = u32_tensor(&ctx, &pos_x);
            let py_t = u32_tensor(&ctx, &pos_y);
            let q_out = Tensor::zeros(&ctx, &[m * h], DType::F16).unwrap();
            let k_out = Tensor::zeros(&ctx, &[m * h], DType::F16).unwrap();
            let v_out = Tensor::zeros(&ctx, &[m * h], DType::F16).unwrap();
            let mut ms = Vec::new();
            for rep in 0..32 {
                let pass = ctx.begin().unwrap();
                for _ in 0..calls {
                    vision_qkv_rope2d_bf16(
                        &ctx, &pass, &x_bf, &w_q, &w_k, &w_v, &qn_t, &kn_t, &invf_t,
                        &px_t, &py_t, &q_out, &k_out, &v_out, n_head, m, 1e-6,
                    )
                    .unwrap();
                }
                let t = std::time::Instant::now();
                pass.commit_wait().unwrap();
                if rep >= 6 {
                    ms.push(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
                }
            }
            ms.sort_by(f64::total_cmp);
            let hash = fnv(&q_out.to_f32().unwrap())
                ^ fnv(&k_out.to_f32().unwrap()).rotate_left(17)
                ^ fnv(&v_out.to_f32().unwrap()).rotate_left(33);
            eprintln!(
                "AB eg2_vis_qkv_bf16 m={m} median {:.4} best {:.4} ms hash {hash:016x}",
                ms[ms.len() / 2],
                ms[0]
            );
        }
    }
}
