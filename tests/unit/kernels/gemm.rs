use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;
use crate::tensor::DType;

fn random_vec(rng: &mut StdRng, len: usize) -> Vec<f32> {
    (0..len).map(|_| rng.gen_range(-1.0f32..1.0)).collect()
}

fn check_gemm(seed: u64) {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(seed);
    // Tile-exact and partial-tile shapes around both kernels' tile sizes
    // (32x32xK16 and 64x64xK32): multiples, non-multiples (incl. odd K
    // exercising the scalar-load path), single-row M, the M/N/K tails one
    // past a tile boundary, and the model's real shapes.
    for (m, k, n) in [
        (5, 64, 7),
        (32, 64, 32),
        (128, 1024, 512),
        (129, 100, 33),
        (1, 17, 40),
        (33, 16, 31),
        (63, 24, 65),
        (65, 64, 63),
        (257, 512, 40),
        (64, 1024, 3584),
        (256, 3584, 1024),
        (1, 1024, 6144),
    ] {
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);

        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");

        let bias = random_vec(&mut rng, n);
        let tbias = Tensor::from_f32_as_bf16(&ctx, &bias, &[n]).expect("bias");
        let tcb = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c + bias");

        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt(&ctx, &pass, &ta, &tb, &tc).expect("gemm");
        gemm_bf16_nt_bias(&ctx, &pass, &ta, &tb, &tbias, &tcb).expect("gemm + bias");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::gemm_nt(
            &cpu_ref::round_bf16(&a),
            &cpu_ref::round_bf16(&b),
            m,
            k,
            n,
        );
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        let rb = cpu_ref::round_bf16(&bias);
        let biased: Vec<f32> =
            expected.iter().enumerate().map(|(i, v)| v + rb[i % n]).collect();
        cpu_ref::assert_close(&tcb.to_f32().expect("read"), &biased, 2e-2, 2e-2);
    }
}

#[test]
fn gemm_bf16_nt_matches_cpu() {
    check_gemm(0);
}

/// Portable test for the direct-BF16 `QWeight` wrapper (`gemm_bf16_nt_raw`)
/// and its input validation (rank and backing buffer bounds).
#[test]
fn gemm_bf16_nt_raw_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(7161);
    for (m, k, n) in [(5, 64, 7), (17, 128, 32), (65, 256, 129)] {
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let qw = QWeight::from_bytes(&ctx, tb.raw_bytes(), GgmlType::Bf16, k, n)
            .expect("bf16 qweight");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");

        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt_raw(&ctx, &pass, &ta, &qw, &tc).expect("gemm_bf16_nt_raw");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::gemm_nt(
            &cpu_ref::round_bf16(&a),
            &cpu_ref::round_bf16(&b),
            m,
            k,
            n,
        );
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
    // Malformed rank and truncated QWeight backing buffers must fail cleanly.
    let a1d = Tensor::zeros(&ctx, &[64], DType::BF16).expect("a1d");
    let a2d = Tensor::zeros(&ctx, &[1, 64], DType::BF16).expect("a2d");
    let b_ok =
        QWeight::from_bytes(&ctx, &[0u8; 64 * 2], GgmlType::Bf16, 64, 1).expect("b");
    let mut b_short = QWeight::from_bytes(&ctx, &[0u8; 64 * 2], GgmlType::Bf16, 64, 1)
        .expect("b_short");
    b_short.rows = 4;
    let c1 = Tensor::zeros(&ctx, &[1, 1], DType::BF16).expect("c1");
    let c4 = Tensor::zeros(&ctx, &[1, 4], DType::BF16).expect("c4");
    let pass = ctx.begin().expect("pass");
    assert!(gemm_bf16_nt_raw(&ctx, &pass, &a1d, &b_ok, &c1).is_err());
    assert!(gemm_bf16_nt_raw(&ctx, &pass, &a2d, &b_short, &c4).is_err());
    pass.commit_wait().expect("commit");
}

/// Generic `gemm_bf16_nt` stays strictly position-invariant across `M=1` vs
/// `M=16` (`N=64, K=1024`) even on an adversarial FP32 cancellation vector
/// (`+2^25`, `-2^25`, `1` at K=0, 256, 320) where split-K regrouping would
/// round differently.
#[test]
fn gemm_bf16_nt_cancellation_is_invariant_across_m() {
    let ctx = MetalContext::new().expect("metal context");
    let (k, n) = (1024usize, 64usize);
    let mut a_row = vec![0.0f32; k];
    let mut b = vec![0.0f32; n * k];
    let big = (1u64 << 25) as f32;
    a_row[0] = big;
    a_row[256] = -big;
    a_row[320] = 1.0;
    for col in 0..n {
        b[col * k] = 1.0;
        b[col * k + 256] = 1.0;
        b[col * k + 320] = 1.0;
    }
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
    let run = |m: usize| -> Vec<u32> {
        let mut a = Vec::with_capacity(m * k);
        for _ in 0..m {
            a.extend_from_slice(&a_row);
        }
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt(&ctx, &pass, &ta, &tb, &tc).expect("gemm");
        pass.commit_wait().expect("commit");
        output_bits(&tc)
    };
    let one = run(1);
    let sixteen = run(16);
    assert_eq!(sixteen[..n], one[..], "M=16 row 0 diverged from M=1");
    assert_eq!(
        f32::from_bits(one[0]),
        1.0,
        "expected exact 1.0 after 2^25 - 2^25 cancellation"
    );
}

/// Linux Vulkan matrix-unit prefill variants (`sk16`, `sk32`, `sk64`, `shb4`,
/// `shb`) match the f32 CPU reference and hit their expected dispatch routes.
#[cfg(target_os = "linux")]
#[test]
fn gemm_bf16_nt_prefill_nax_variants_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7165);
    let bf16_override = Bf16GemmOverride::from_env();
    let shb = shb_gemm_env() == Some(true);
    let r16 = use_r16_gemm().then_some("gemm_bf16_nt_nax_r16");
    let expect_for = |m: usize, n: usize, k: usize| {
        select_prefill_nax_kernel_with(
            true,
            ctx.is_m5_ultra(),
            ctx.max_workgroup_invocations(),
            ctx.max_workgroup_shared_memory(),
            0,
            0,
            0,
            m,
            n,
            k,
            bf16_override,
            shb_gemm_env(),
            use_r16_gemm(),
            use_sk_gemm(),
        )
        .map(|(name, _, _, _)| name)
    };
    let _ = (shb, r16);
    // Default dispatch: split-K for narrow N, `shb4` for large saturated
    // M5 Ultra shapes, `r16` for remaining tile-exact shapes, and the generic
    // kernel for ragged N or K.
    for (m, k, n) in [
        // sk16: N <= 16 (hc_inj, shared_gate, ragged M/N)
        (16, 64, 1),
        (17, 256, 4),
        (36, 2048, 4),
        (65, 192, 16),
        // sk32: 17 <= N <= 32 (ssm_a/b, ragged edges)
        (17, 128, 17),
        (36, 2048, 32),
        // sk64: 33 <= N <= 256, K >= 1024, M <= 1024 (hc_down, router, idx_k)
        (17, 1024, 64),
        (36, 1024, 128),
        (65, 2048, 256),
        // Wide tile-exact shapes (r16 below M5U threshold, shb4 on large M5U).
        (128, 128, 512),
        (256, 128, 1024),
        (512, 128, 512),
        (33, 128, 192),
        (64, 64, 64),
        (129, 2048, 2048),
        // Ragged N or K: generic position-invariant kernel (or opt-in shb4).
        (129, 192, 520),
        (520, 128, 520),
        (576, 144, 576),
        // Small-M (`M <= 16`, speculative verify `m = 4..8`) 1-subgroup 16x32
        // NAX kernel, including ragged N = 37 (clamped edge tile).
        (5, 128, 37),
        (6, 128, 1024),
        (8, 256, 2048),
    ] {
        let expect_kernel = expect_for(m, n, k);
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");

        let picked = select_prefill_nax_kernel(
            &ctx,
            ta.binding().1,
            tb.binding().1,
            tc.binding().1,
            m,
            n,
            k,
        )
        .map(|(name, _, _, _)| name);
        assert_eq!(picked, expect_kernel, "route for M={m} K={k} N={n}");

        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt_prefill(&ctx, &pass, &ta, &tb, &tc).expect("gemm_bf16_nt_prefill");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::gemm_nt(
            &cpu_ref::round_bf16(&a),
            &cpu_ref::round_bf16(&b),
            m,
            k,
            n,
        );
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }

    // Exercise the 8-wide N-strip L2 swizzle with a non-multiple-of-8 9x9 grid
    // and bias epilogue (`gemm_bf16_nt_bias_nax`).
    {
        let (m, k, n) = (576usize, 128usize, 576usize);
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let bias = random_vec(&mut rng, n);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let tbias = Tensor::from_f32_as_bf16(&ctx, &bias, &[n]).expect("bias");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt_bias(&ctx, &pass, &ta, &tb, &tbias, &tc)
            .expect("gemm_bf16_nt_bias");
        pass.commit_wait().expect("commit");
        let mut expected = cpu_ref::gemm_nt(
            &cpu_ref::round_bf16(&a),
            &cpu_ref::round_bf16(&b),
            m,
            k,
            n,
        );
        let bias_r = cpu_ref::round_bf16(&bias);
        for row in 0..m {
            for col in 0..n {
                expected[row * n + col] += bias_r[col];
            }
        }
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

/// Dispatches a dense GEMM kernel by name with the shipped kernel's
/// arguments: `tile` is the (rows, columns) of C a threadgroup of `threads`
/// computes.
#[allow(clippy::too_many_arguments)]
fn gemm_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    a: &Tensor,
    b: &Tensor,
    bias: Option<&Tensor>,
    c: &Tensor,
    threads: usize,
    tile: (usize, usize),
) -> Result<()> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[0];
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V4_0)?;
    let mut buffers = vec![a.binding(), b.binding(), c.binding()];
    buffers.extend(bias.map(Tensor::binding));
    pass.dispatch_at(
        &pipeline,
        &buffers,
        &[&u32_bytes(k), &u32_bytes(n), &u32_bytes(m)],
        Grid::Threadgroups {
            groups: (n.div_ceil(tile.1), m.div_ceil(tile.0), 1),
            threadgroup: (threads, 1, 1),
        },
    )
}

fn output_bits(t: &Tensor) -> Vec<u32> {
    t.to_f32().expect("read").iter().map(|v| v.to_bits()).collect()
}

/// The shipped kernels against the first port's (`tests/vulkan/gemm_test.comp`:
/// full aligned blocks loaded directly from device memory, K in order). Where the
/// shipped kernel walks K in order too (K under 64, or not a multiple of 8)
/// the two match bit for bit. Past that its 64-deep groups pair K
/// differently among their multiplies (`matmul.glsl`, MAT_K64): the same
/// products, summed in fp32 in another grouping, so an output may differ by
/// the accumulation's rounding and then by one bfloat ulp, and no more.
/// Shapes on every edge of the 16-block, of the 32-row and 64-column tiles
/// and of the 64-deep group in M, N and K, odd K (rows at odd addresses),
/// and the model's.
#[test]
fn gemm_bf16_nt_matches_first_port() {
    let ctx = MetalContext::new().expect("metal context");
    // The reference reads accumulators with the 16x16 register map. The
    // routed 8x8 and scalar kernels have their own CPU reference checks.
    if !ctx.matrix_units() {
        for name in ["gemm_bf16_nt_nax_ref", "gemm_bf16_nt_bias_nax_ref"] {
            assert!(ctx.pipeline(name, SOURCE, MslVersion::V4_0).is_err());
        }
        return;
    }
    let mut rng = StdRng::seed_from_u64(5);
    for (m, k, n) in [
        (1, 1, 1),
        (5, 64, 7),
        (16, 16, 16),
        (17, 15, 15),
        (31, 17, 33),
        (64, 64, 64),
        (65, 63, 63),
        (63, 65, 65),
        (33, 72, 129),
        (129, 100, 33),
        (1, 17, 40),
        (127, 129, 191),
        (97, 200, 130),
        (128, 1024, 512),
        (257, 513, 40),
        (3, 2560, 2560),
        (200, 2560, 640),
        (64, 1024, 3584),
        (256, 3584, 1024),
        (1, 1024, 6144),
    ] {
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let bias = random_vec(&mut rng, n);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let tbias = Tensor::from_f32_as_bf16(&ctx, &bias, &[n]).expect("bias");
        let out = || Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let (c, cb, rc, rcb) = (out(), out(), out(), out());
        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt(&ctx, &pass, &ta, &tb, &c).expect("gemm");
        gemm_bf16_nt_bias(&ctx, &pass, &ta, &tb, &tbias, &cb).expect("gemm + bias");
        gemm_named(
            &ctx,
            &pass,
            "gemm_bf16_nt_nax_ref",
            &ta,
            &tb,
            None,
            &rc,
            128,
            (64, 64),
        )
        .expect("reference");
        gemm_named(
            &ctx,
            &pass,
            "gemm_bf16_nt_bias_nax_ref",
            &ta,
            &tb,
            Some(&tbias),
            &rcb,
            128,
            (64, 64),
        )
        .expect("reference + bias");
        pass.commit_wait().expect("commit");
        let in_order = k < 64 || k % 8 != 0;
        for (got, want, what) in [(&c, &rc, "gemm"), (&cb, &rcb, "gemm + bias")] {
            let (got, want) =
                (got.to_f32().expect("read"), want.to_f32().expect("read"));
            let mut differ = 0usize;
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                if g.to_bits() == w.to_bits() {
                    continue;
                }
                differ += 1;
                // One bfloat ulp is at most 2^-7 of the value; the fp32 sums
                // of K products under 1 differ by far less than 1e-6 K.
                let bound = w.abs() / 128.0 + 1e-6 * k as f32;
                assert!(
                    !in_order && (g - w).abs() <= bound,
                    "{what} M={m} K={k} N={n}: output {i} is {g}, the first port's {w}"
                );
            }
            assert!(
                differ * 100 <= got.len(),
                "{what} M={m} K={k} N={n}: {differ} of {} outputs differ from the first port",
                got.len()
            );
            assert!(want.iter().any(|&v| v != 0.0), "M={m} K={k} N={n}: empty output");
        }
    }
}

/// A row of C depends on its row of A and on B alone, a column on its row of
/// B: not on M or N, nor on where the row or the column falls in a tile
/// (inside one, on a clamped edge, in another subgroup's rows). Rows computed
/// alone and columns computed from a prefix of B match the full product bit
/// for bit, with and without a K tail.
#[test]
fn gemm_bf16_nt_results_do_not_depend_on_position() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(6);
    for (m, k, n) in [(70usize, 192usize, 150usize), (45, 200, 64), (33, 2560, 129)] {
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let run = |rows: std::ops::Range<usize>, cols: usize| -> Vec<u32> {
            let ta = Tensor::from_f32_as_bf16(
                &ctx,
                &a[rows.start * k..rows.end * k],
                &[rows.len(), k],
            )
            .expect("a");
            let tb =
                Tensor::from_f32_as_bf16(&ctx, &b[..cols * k], &[cols, k]).expect("b");
            let tc = Tensor::zeros(&ctx, &[rows.len(), cols], DType::BF16).expect("c");
            let pass = ctx.begin().expect("pass");
            gemm_bf16_nt(&ctx, &pass, &ta, &tb, &tc).expect("gemm");
            pass.commit_wait().expect("commit");
            output_bits(&tc)
        };
        let full = run(0..m, n);
        for rows in [0..1, 17..18, 31..33, m - 1..m, 5..m - 3] {
            for cols in [1, 63, 64, 65, n - 1, n].into_iter().filter(|&cols| cols <= n)
            {
                let part = run(rows.clone(), cols);
                for (i, row) in rows.clone().enumerate() {
                    assert_eq!(
                        part[i * cols..(i + 1) * cols],
                        full[row * n..row * n + cols],
                        "M={m} K={k} N={n}: row {row} of rows {rows:?}, {cols} columns"
                    );
                }
            }
        }
    }
}

/// The dense GEMM at a prefill shape (`LILY_GEMM_SHAPE=M,K,N`, default
/// 4096,2560,2560: a 4096-token chunk through a square projection),
/// interleaved over the kernels of `LILY_GEMM_ARMS`: comma-separated
/// `name[:threads[:tile rows[:tile columns]]]`, default the first port and
/// the shipped kernel. A name with no built-in shader loads from
/// `LILY_VK_SHADER_DIR`, so a variant under work needs no rebuild. Prints
/// best and median ms and TFLOP/s per arm and how many outputs differ from
/// the first arm's. `cargo test --release --lib -- --ignored --nocapture
/// gemm_nax_timing`.
#[test]
#[ignore = "timing only"]
fn gemm_nax_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(9);
    let shape: Vec<usize> = std::env::var("LILY_GEMM_SHAPE")
        .unwrap_or_else(|_| "4096,2560,2560".into())
        .split(',')
        .map(|v| v.parse().expect("LILY_GEMM_SHAPE=M,K,N"))
        .collect();
    let (m, k, n) = (shape[0], shape[1], shape[2]);
    let arms: Vec<(&'static str, usize, (usize, usize))> =
        std::env::var("LILY_GEMM_ARMS")
            .unwrap_or_else(|_| "gemm_bf16_nt_nax_ref,gemm_bf16_nt_nax".into())
            .split(',')
            .map(|arm| {
                let mut parts = arm.split(':');
                let name: &'static str = parts.next().expect("name").to_string().leak();
                let mut number = |default: usize| {
                    parts.next().map_or(default, |v| v.parse().expect("number"))
                };
                (name, number(128), (number(64), number(64)))
            })
            .collect();
    let ta = Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, m * k), &[m, k])
        .expect("a");
    let tb = Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, n * k), &[n, k])
        .expect("b");
    let outs: Vec<Tensor> = arms
        .iter()
        .map(|_| Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c"))
        .collect();
    let reps: usize =
        std::env::var("LILY_GEMM_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);

    let mut times = vec![Vec::new(); arms.len()];
    let warm = crate::kernels::qsa::tests::chain_warmup();
    let mut round = 0usize;
    loop {
        let timed = warm.elapsed() >= crate::kernels::qsa::tests::chain_warmup_ms();
        for j in 0..arms.len() {
            let which = (round + j) % arms.len();
            let (name, threads, tile) = arms[which];
            let pass = ctx.begin().expect("pass");
            for _ in 0..reps {
                gemm_named(
                    &ctx,
                    &pass,
                    name,
                    &ta,
                    &tb,
                    None,
                    &outs[which],
                    threads,
                    tile,
                )
                .expect("dispatch");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            if timed {
                times[which].push((t.gpu_end_secs - t.gpu_start_secs) / reps as f64);
            }
        }
        if timed {
            round += 1;
            if round == 9 {
                break;
            }
        }
    }
    let flop = 2.0 * (m * k * n) as f64;
    let want = output_bits(&outs[0]);
    for ((arm, t), out) in arms.iter().zip(&mut times).zip(&outs) {
        t.sort_by(f64::total_cmp);
        let (best, med) = (t[0], t[t.len() / 2]);
        let got = output_bits(out);
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        eprintln!(
            "{:28} M={m} K={k} N={n}: best {:.3} ms ({:.1} TFLOP/s), median {:.3} ms ({:.1}); {differ} outputs differ from {}'s",
            arm.0,
            best * 1e3,
            flop / best / 1e12,
            med * 1e3,
            flop / med / 1e12,
            arms[0].0
        );
    }
}

/// ABBA interleaved timing for the prefill BF16 GEMM arms. Env:
/// `LILY_GEMM_SHAPES` (`M,K,N;...`), `LILY_GEMM_ARMS`
/// (`name:threads:tile_rows:tile_cols,...`), `LILY_GEMM_ROUNDS` (default 25),
/// `LILY_GEMM_REPS` (dispatches per timed pass, default 2). Arms alternate
/// order every round so background GPU sharing hits all arms symmetrically;
/// reports min and median GPU ms and TFLOP/s per arm per shape, plus how
/// many outputs differ from the first arm's. Run with
/// `cargo test --release --lib -- gemm_prefill_abba_timing --ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn gemm_prefill_abba_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    let shapes: Vec<(usize, usize, usize)> = std::env::var("LILY_GEMM_SHAPES")
        .unwrap_or_else(|_| "2048,2048,2048;4096,2048,6144;512,2048,6144;512,4096,2048;4096,4096,2048;2048,2048,4096;2048,2048,6144;4096,2048,2048".into())
        .split(';')
        .map(|sh| {
            let v: Vec<usize> = sh.split(',').map(|x| x.parse().expect("shape")).collect();
            (v[0], v[1], v[2])
        })
        .collect();
    let arms: Vec<(&'static str, usize, (usize, usize))> =
        std::env::var("LILY_GEMM_ARMS")
            .unwrap_or_else(|_| "gemm_bf16_nt_nax:64:64:64,gemm_bf16_nt_nax_r16:128:64:64,gemm_bf16_nt_nax_shb:256:256:64,gemm_bf16_nt_nax_shb4:128:128:64".into())
            .split(',')
            .map(|arm| {
                let mut parts = arm.split(':');
                let name: &'static str = parts.next().expect("name").to_string().leak();
                let mut number = |default: usize| {
                    parts.next().map_or(default, |v| v.parse().expect("number"))
                };
                (name, number(64), (number(64), number(64)))
            })
            .collect();
    let rounds: usize = std::env::var("LILY_GEMM_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(25);
    let reps: usize =
        std::env::var("LILY_GEMM_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);

    for (m, k, n) in shapes {
        let ta = Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, m * k), &[m, k])
            .expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, n * k), &[n, k])
            .expect("b");
        let outs: Vec<Tensor> = arms
            .iter()
            .map(|_| Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c"))
            .collect();
        let mut times = vec![Vec::new(); arms.len()];
        let warm = crate::kernels::qsa::tests::chain_warmup();
        let mut round = 0usize;
        loop {
            let timed = warm.elapsed() >= crate::kernels::qsa::tests::chain_warmup_ms();
            // ABBA: alternate arm order each round.
            let order: Vec<usize> = if round.is_multiple_of(2) {
                (0..arms.len()).collect()
            } else {
                (0..arms.len()).rev().collect()
            };
            for &which in &order {
                let (name, threads, tile) = arms[which];
                let pass = ctx.begin().expect("pass");
                for _ in 0..reps {
                    gemm_named(
                        &ctx,
                        &pass,
                        name,
                        &ta,
                        &tb,
                        None,
                        &outs[which],
                        threads,
                        tile,
                    )
                    .expect("dispatch");
                }
                let done = pass.commit().expect("commit").wait_retain().expect("wait");
                let t = done.timing().expect("timing");
                if timed {
                    times[which]
                        .push((t.gpu_end_secs - t.gpu_start_secs) / reps as f64);
                }
            }
            if timed {
                round += 1;
                if round == rounds {
                    break;
                }
            }
        }
        let flop = 2.0 * (m * k * n) as f64;
        let want = output_bits(&outs[0]);
        for ((arm, t), out) in arms.iter().zip(&mut times).zip(&outs) {
            t.sort_by(f64::total_cmp);
            let (best, med) = (t[0], t[t.len() / 2]);
            let differ =
                output_bits(out).iter().zip(&want).filter(|(g, w)| g != w).count();
            eprintln!(
                "{:28} M={m} K={k} N={n}: min {:.3} ms ({:.1} TFLOP/s), median {:.3} ms ({:.1}); {differ} outputs differ from {}'s",
                arm.0,
                best * 1e3,
                flop / best / 1e12,
                med * 1e3,
                flop / med / 1e12,
                arms[0].0
            );
        }
    }
}

/// The 16-row prefill kernel accumulates in the same MAT_K64 grouping as
/// the shipped kernel, so its outputs are bit-identical (not merely close)
/// on tile-exact shapes, including ragged M; a NaN in an A row propagates
/// to every output of that row.
#[cfg(target_os = "linux")]
#[test]
fn gemm_bf16_nt_nax_r16_is_bit_identical_and_propagates_nan() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7166);
    for (m, k, n) in [
        (64usize, 64usize, 64usize),
        (128, 256, 128),
        (65, 128, 192),
        (33, 64, 64),
        // 9x9 grid exercises the 8-wide N-strip L2 swizzle (num_x = 9).
        (576, 128, 576),
    ] {
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
        let tr = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c r16");
        let pass = ctx.begin().expect("pass");
        gemm_bf16_nt(&ctx, &pass, &ta, &tb, &tc).expect("gemm");
        gemm_named(
            &ctx,
            &pass,
            "gemm_bf16_nt_nax_r16",
            &ta,
            &tb,
            None,
            &tr,
            128,
            (64, 64),
        )
        .expect("r16");
        pass.commit_wait().expect("commit");
        assert_eq!(
            output_bits(&tr),
            output_bits(&tc),
            "r16 M={m} K={k} N={n} diverged"
        );
    }
    // NaN propagation through the prefill route (64x64x64 -> r16).
    let (m, k, n) = (64usize, 64usize, 64usize);
    let mut a = random_vec(&mut rng, m * k);
    a[0] = f32::NAN;
    let b = random_vec(&mut rng, n * k);
    let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
    let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
    let pass = ctx.begin().expect("pass");
    gemm_bf16_nt_prefill(&ctx, &pass, &ta, &tb, &tc).expect("gemm_bf16_nt_prefill");
    pass.commit_wait().expect("commit");
    let got = tc.to_f32().expect("read");
    assert!(got[..n].iter().all(|v| v.is_nan()), "row 0 should be NaN");
    assert!(got[n..].iter().all(|v| !v.is_nan()), "other rows should be finite");
}

/// Pure routing tests for `select_prefill_nax_kernel_with`: M5 Ultra `shb4`
/// shape thresholds (non-M5U stays on `r16`), shared-memory / workgroup /
/// alignment / `K % 64` guards, and `LILY_BF16_GEMM` / `LILY_GEMM_SHB`
/// overrides.
#[cfg(target_os = "linux")]
#[test]
fn select_prefill_nax_kernel_m5u_shb4_thresholds_and_overrides() {
    let pick = |is_m5u: bool, m: usize, n: usize, k: usize| {
        select_prefill_nax_kernel_with(
            true,
            is_m5u,
            1024,
            32_768,
            0,
            0,
            0,
            m,
            n,
            k,
            Bf16GemmOverride::Auto,
            None,
            true,
            true,
        )
        .map(|(name, _, _, _)| name)
    };
    // M5 Ultra routes large saturated shapes (>= 256 `128x64` WGs, M>=512,
    // N>=512, K>=512; or `lm_head` M>=256, N>=32768) to `shb4`.
    for (m, n, k) in [
        (512, 6144, 1024),
        (512, 6144, 2048),
        (512, 12288, 2048),
        (768, 6144, 2048),
        (1024, 2048, 2048),
        (1024, 6144, 2048),
        (1024, 12288, 2048),
        (2048, 1024, 2048),
        (2048, 2048, 512),
        (2048, 6144, 2048),
        (4096, 512, 2048),
        (4096, 12288, 2048),
        (256, 248_320, 2048),
        // Odd/tail N in large-M regime still safely routes to `shb4`.
        (1025, 2051, 2048),
    ] {
        assert_eq!(
            pick(true, m, n, k),
            Some("gemm_bf16_nt_nax_shb4"),
            "M5U M={m} N={n} K={k} should pick shb4"
        );
        // Non-M5U (e.g. M5 Max) stays on `r16` (or None for ragged N).
        let expect_non_m5u = n.is_multiple_of(64).then_some("gemm_bf16_nt_nax_r16");
        assert_eq!(
            pick(false, m, n, k),
            expect_non_m5u,
            "non-M5U M={m} N={n} K={k} should stay off shb4"
        );
    }

    // Small/underfilled M5 Ultra shapes stay on `r16` or `sk64` (no regression).
    for (m, n, k, want) in [
        (32, 2048, 2048, Some("gemm_bf16_nt_nax_r16")),
        (64, 6144, 2048, Some("gemm_bf16_nt_nax_r16")),
        (128, 6144, 2048, Some("gemm_bf16_nt_nax_r16")),
        (128, 248_320, 2048, Some("gemm_bf16_nt_nax_r16")),
        (256, 6144, 2048, Some("gemm_bf16_nt_nax_r16")),
        (256, 12288, 2048, Some("gemm_bf16_nt_nax_r16")),
        (512, 2048, 2048, Some("gemm_bf16_nt_nax_r16")),
        (768, 2048, 2048, Some("gemm_bf16_nt_nax_r16")),
        (1024, 1024, 2048, Some("gemm_bf16_nt_nax_r16")),
        (1024, 2048, 256, Some("gemm_bf16_nt_nax_r16")),
        (512, 256, 2048, Some("gemm_bf16_nt_nax_sk64")),
        (4096, 256, 2048, Some("gemm_bf16_nt_nax_r16")),
    ] {
        assert_eq!(pick(true, m, n, k), want, "M5U M={m} N={n} K={k}");
    }

    // Guards: non-matrix-units, K % 64 != 0, unaligned A/B/C, insufficient
    // shared memory (< 16 KiB), and insufficient workgroup invocations (< 128).
    assert_eq!(
        select_prefill_nax_kernel_with(
            false,
            true,
            1024,
            32_768,
            0,
            0,
            0,
            2048,
            6144,
            2048,
            Bf16GemmOverride::Auto,
            None,
            true,
            true,
        ),
        None
    );
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            true,
            1024,
            32_768,
            0,
            0,
            0,
            2048,
            6144,
            2000,
            Bf16GemmOverride::Auto,
            None,
            true,
            true,
        ),
        None
    );
    for (a_off, b_off, c_off) in [(2, 0, 0), (0, 2, 0), (0, 0, 2)] {
        assert_eq!(
            select_prefill_nax_kernel_with(
                true,
                true,
                1024,
                32_768,
                a_off,
                b_off,
                c_off,
                2048,
                6144,
                2048,
                Bf16GemmOverride::Auto,
                None,
                true,
                true,
            ),
            None,
            "unaligned ({a_off},{b_off},{c_off}) must fall back"
        );
    }
    // Shared memory < 16 KiB disables `shb4` and falls back cleanly to `r16`.
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            true,
            1024,
            8_192,
            0,
            0,
            0,
            2048,
            6144,
            2048,
            Bf16GemmOverride::Auto,
            None,
            true,
            true,
        )
        .map(|(n, _, _, _)| n),
        Some("gemm_bf16_nt_nax_r16")
    );
    // Max invocations < 128 disables `shb4` and `r16`, falling back to `None`.
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            true,
            64,
            32_768,
            0,
            0,
            0,
            2048,
            6144,
            2048,
            Bf16GemmOverride::Auto,
            None,
            true,
            true,
        ),
        None
    );

    // Env overrides: `LILY_GEMM_SHB=0` disables M5U `shb4`, `LILY_BF16_GEMM`
    // forces `shb4`, `shb`, `r16`, or `nax`.
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            true,
            1024,
            32_768,
            0,
            0,
            0,
            2048,
            6144,
            2048,
            Bf16GemmOverride::Auto,
            Some(false),
            true,
            true,
        )
        .map(|(n, _, _, _)| n),
        Some("gemm_bf16_nt_nax_r16")
    );
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            false,
            1024,
            32_768,
            0,
            0,
            0,
            64,
            128,
            64,
            Bf16GemmOverride::Shb4,
            None,
            true,
            true,
        )
        .map(|(n, _, _, _)| n),
        Some("gemm_bf16_nt_nax_shb4")
    );
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            false,
            1024,
            32_768,
            0,
            0,
            0,
            64,
            128,
            64,
            Bf16GemmOverride::Shb,
            None,
            true,
            true,
        )
        .map(|(n, _, _, _)| n),
        Some("gemm_bf16_nt_nax_shb")
    );
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            true,
            1024,
            32_768,
            0,
            0,
            0,
            2048,
            6144,
            2048,
            Bf16GemmOverride::R16,
            None,
            true,
            true,
        )
        .map(|(n, _, _, _)| n),
        Some("gemm_bf16_nt_nax_r16")
    );
    assert_eq!(
        select_prefill_nax_kernel_with(
            true,
            true,
            1024,
            32_768,
            0,
            0,
            0,
            2048,
            6144,
            2048,
            Bf16GemmOverride::Nax,
            None,
            true,
            true,
        ),
        None
    );
    assert_eq!(Bf16GemmOverride::parse(Some("shb4")), Bf16GemmOverride::Shb4);
    assert_eq!(Bf16GemmOverride::parse(Some("r16")), Bf16GemmOverride::R16);
    assert_eq!(Bf16GemmOverride::parse(Some("nax")), Bf16GemmOverride::Nax);
    assert_eq!(Bf16GemmOverride::parse(Some("auto")), Bf16GemmOverride::Auto);
}

/// Thorough CPU-reference correctness test for `gemm_bf16_nt_nax_shb4`
/// (`128x64` shared-B cooperative-matrix BF16 GEMM) across aligned tiles,
/// partial subgroups (`M < 32`, `32 < M < 128`), odd/tail `M` and `N`,
/// multi-step `K` (multiples of 64), unaligned `C` views, and NaN propagation.
#[cfg(target_os = "linux")]
#[test]
fn gemm_bf16_nt_nax_shb4_matches_cpu_and_edges() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 128
        || ctx.max_workgroup_shared_memory() < SHB_SHARED_BYTES
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7167);
    for (m, k, n) in [
        // Partial subgroups (1..3 active subgroups out of 4) and tiny odd N.
        (1usize, 64usize, 1usize),
        (5, 64, 7),
        (17, 128, 3),
        (31, 192, 63),
        (33, 64, 65),
        (63, 128, 64),
        (65, 256, 129),
        (127, 192, 127),
        // Aligned and multi-tile + tail M / N / K shapes.
        (128, 64, 64),
        (129, 128, 130),
        (255, 256, 257),
        (256, 512, 192),
        (385, 192, 515),
        (513, 512, 520),
    ] {
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");

        let pass = ctx.begin().expect("pass");
        gemm_named(
            &ctx,
            &pass,
            "gemm_bf16_nt_nax_shb4",
            &ta,
            &tb,
            None,
            &tc,
            128,
            (128, 64),
        )
        .expect("shb4");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::gemm_nt(
            &cpu_ref::round_bf16(&a),
            &cpu_ref::round_bf16(&b),
            m,
            k,
            n,
        );
        cpu_ref::assert_close(&tc.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }

    // Exercise offset views (`c_off = 4` bytes, non-zero base offset) with
    // both `N % 4 == 0` and odd `N` (where odd rows hit `c_tile & 3 == 2` and
    // scalar tail stores) and confirm no overwrite of sentinel elements.
    for n in [64usize, 67] {
        let (m, k) = (131usize, 128usize);
        let a = random_vec(&mut rng, m * k);
        let b = random_vec(&mut rng, n * k);
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
        let backing =
            Tensor::from_f32_as_bf16(&ctx, &vec![42.0f32; m * n + 4], &[m * n + 4])
                .expect("backing");
        let tc = backing.view(2, &[m, n]).expect("offset c view");
        assert_eq!(tc.binding().1, 4);

        let pass = ctx.begin().expect("pass");
        gemm_named(
            &ctx,
            &pass,
            "gemm_bf16_nt_nax_shb4",
            &ta,
            &tb,
            None,
            &tc,
            128,
            (128, 64),
        )
        .expect("shb4 offset c");
        pass.commit_wait().expect("commit");

        let full = backing.to_f32().expect("read backing");
        assert_eq!(&full[..2], &[42.0, 42.0], "leading sentinels clobbered");
        assert_eq!(&full[2 + m * n..], &[42.0, 42.0], "trailing sentinels clobbered");
        let expected = cpu_ref::gemm_nt(
            &cpu_ref::round_bf16(&a),
            &cpu_ref::round_bf16(&b),
            m,
            k,
            n,
        );
        cpu_ref::assert_close(&full[2..2 + m * n], &expected, 2e-2, 2e-2);
    }

    // NaN propagation through `shb4`: NaN in row 0 propagates to all of row 0
    // and leaves all other rows finite (including across subgroup boundaries).
    let (m, k, n) = (130usize, 128usize, 65usize);
    let mut a = random_vec(&mut rng, m * k);
    a[0] = f32::NAN;
    let b = random_vec(&mut rng, n * k);
    let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, k]).expect("a");
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[n, k]).expect("b");
    let tc = Tensor::zeros(&ctx, &[m, n], DType::BF16).expect("c");
    let pass = ctx.begin().expect("pass");
    gemm_named(
        &ctx,
        &pass,
        "gemm_bf16_nt_nax_shb4",
        &ta,
        &tb,
        None,
        &tc,
        128,
        (128, 64),
    )
    .expect("shb4 nan");
    pass.commit_wait().expect("commit");
    let got = tc.to_f32().expect("read");
    assert!(got[..n].iter().all(|v| v.is_nan()), "row 0 should be NaN");
    assert!(got[n..].iter().all(|v| !v.is_nan()), "other rows should be finite");
}
