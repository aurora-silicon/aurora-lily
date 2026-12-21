use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;

#[test]
fn rmsnorm_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(4);
    // Cover zero-barrier subgroup routes (128, 256) and the general route (1024).
    for (m, h) in [(5, 128), (7, 256), (3, 1024)] {
        let x: Vec<f32> = (0..m * h).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let w: Vec<f32> = (0..h).map(|_| rng.gen_range(0.5f32..1.5)).collect();
        let eps = 1e-6;

        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, h]).expect("x");
        let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[h]).expect("w");
        let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");

        let pass = ctx.begin().expect("pass");
        rmsnorm_bf16(&ctx, &pass, &tx, &tw, &out, eps, 0.0).expect("rmsnorm");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::rmsnorm(
            &cpu_ref::round_bf16(&x),
            &cpu_ref::round_bf16(&w),
            h,
            eps,
        );
        cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

#[test]
fn add_rmsnorm_matches_unfused_pair() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    let (m, h) = (3, RESIDUAL_H);
    let x: Vec<f32> = (0..m * h).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
    let b: Vec<f32> = (0..m * h).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
    let w: Vec<f32> = (0..h).map(|_| rng.gen_range(-0.5f32..0.5)).collect();
    let eps = 1e-6;
    let w_bias = 1.0;

    let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[h]).expect("w");

    // Reference: the unfused pair (standalone add kernel, then rmsnorm).
    let rx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, h]).expect("rx");
    let rb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("rb");
    let r_out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("r_out");
    let pass = ctx.begin().expect("pass");
    crate::kernels::elementwise::add_bf16(&ctx, &pass, &rx, &rb, &rx).expect("add");
    rmsnorm_bf16(&ctx, &pass, &rx, &tw, &r_out, eps, w_bias).expect("rmsnorm");
    pass.commit_wait().expect("commit");

    // Fused kernel over the same inputs.
    let fx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, h]).expect("fx");
    let fb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("fb");
    let f_out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("f_out");
    let pass = ctx.begin().expect("pass");
    add_rmsnorm_bf16(&ctx, &pass, &fx, &fb, &tw, &f_out, eps, w_bias).expect("fused");
    pass.commit_wait().expect("commit");

    // The stored residual must be bit-identical (it feeds the next layer
    // and the host-visible state). The normalized output is bit-identical
    // on g15/g16/g17 but 1 bf16 ulp off on g14, whose compiler keeps the
    // unrounded fp32 sum in the reduction accumulator — assert tight
    // closeness rather than equality.
    assert_eq!(
        fx.to_f32().expect("fx"),
        rx.to_f32().expect("rx"),
        "fused residual sum diverged from the standalone add"
    );
    cpu_ref::assert_close(
        &f_out.to_f32().expect("f_out"),
        &r_out.to_f32().expect("r_out"),
        1e-2,
        1e-2,
    );
}

#[test]
fn add_rmsnorm_bf16_any_h_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(19);
    let eps = 1e-6;
    // Cover add_rmsnorm_bf16 (2048), add_rmsnorm_bf16_h2560 (2560),
    // add_rmsnorm_bf16_vec2 (other even h <= 4096), and add_rmsnorm_bf16_any
    // (odd h and h > 4096).
    for h in [128, 256, 300, 301, 2048, 2560, 3072, 4096, 5120] {
        for m in [1, 5] {
            for w_bias in [0.0f32, 1.0] {
                let x: Vec<f32> =
                    (0..m * h).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let b: Vec<f32> =
                    (0..m * h).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let w: Vec<f32> = (0..h).map(|_| rng.gen_range(-0.5f32..0.5)).collect();

                let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, h]).expect("x");
                let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
                let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[h]).expect("w");
                let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");

                let pass = ctx.begin().expect("pass");
                add_rmsnorm_bf16(&ctx, &pass, &tx, &tb, &tw, &out, eps, w_bias)
                    .expect("add_rmsnorm_bf16");
                pass.commit_wait().expect("commit");

                let rx = cpu_ref::round_bf16(&x);
                let rb = cpu_ref::round_bf16(&b);
                let rw = cpu_ref::round_bf16(&w);
                let expected_x = cpu_ref::round_bf16(
                    &rx.iter().zip(&rb).map(|(a, b)| a + b).collect::<Vec<_>>(),
                );
                assert_eq!(
                    tx.to_f32().expect("tx"),
                    expected_x,
                    "residual update mismatch for h={h} m={m} w_bias={w_bias}"
                );
                let gain: Vec<f32> = rw.iter().map(|&v| w_bias + v).collect();
                let expected_out = cpu_ref::rmsnorm(&expected_x, &gain, h, eps);
                cpu_ref::assert_close(
                    &out.to_f32().expect("out"),
                    &expected_out,
                    2e-2,
                    2e-2,
                );
            }
        }
    }
}

#[test]
fn layernorm_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(5);
    // The tower's width, with rows offset far from zero (pre-merger states
    // reach 1e4 with a std of 1e2), where a one-pass variance would cancel.
    let (m, h) = (4, 1152);
    let x: Vec<f32> = (0..m * h)
        .map(|i| 1000.0 * (i / h) as f32 + rng.gen_range(-100.0f32..100.0))
        .collect();
    let w: Vec<f32> = (0..h).map(|_| rng.gen_range(0.5f32..1.5)).collect();
    let b: Vec<f32> = (0..h).map(|_| rng.gen_range(-0.5f32..0.5)).collect();
    let eps = 1e-6;

    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, h]).expect("x");
    let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[h]).expect("w");
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[h]).expect("b");
    let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("out");

    let pass = ctx.begin().expect("pass");
    layernorm_bf16(&ctx, &pass, &tx, &tw, &tb, &out, eps).expect("layernorm");
    pass.commit_wait().expect("commit");

    let (rx, rw, rb) =
        (cpu_ref::round_bf16(&x), cpu_ref::round_bf16(&w), cpu_ref::round_bf16(&b));
    let mut expected = vec![0.0f32; m * h];
    for row in 0..m {
        let xs = &rx[row * h..(row + 1) * h];
        let mean = xs.iter().sum::<f32>() / h as f32;
        let var = xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..h {
            expected[row * h + i] = (xs[i] - mean) * inv * rw[i] + rb[i];
        }
    }
    // Normalized values of order 1 in bf16: one ulp is 2^-8.
    cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 1e-2, 1e-2);
}
