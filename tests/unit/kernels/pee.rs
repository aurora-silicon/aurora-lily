//! The Nemotron Transcribe encoder kernels against f32 CPU references, on
//! inputs rounded only where the corresponding kernel reads F16.

use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::{self, pee as reference};

fn ctx() -> MetalContext {
    MetalContext::new().expect("vulkan context")
}

fn rand_vec(rng: &mut StdRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(-scale..scale)).collect()
}

fn round16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| f16::from_f32(x).to_f32()).collect()
}

fn up16(ctx: &MetalContext, v: &[f32]) -> Tensor {
    let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    Tensor::from_bytes(ctx, bytemuck::cast_slice(&h), &[v.len()], DType::F16)
        .expect("f16 upload")
}

fn up32(ctx: &MetalContext, v: &[f32]) -> Tensor {
    Tensor::from_f32(ctx, v, &[v.len()]).expect("f32 upload")
}

fn check_gemm(
    ctx: &MetalContext,
    s: GemmShape,
    act: Act,
    bias: bool,
    accumulate: bool,
    precision: (DType, DType),
    seed: u64,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let a_len = (s.batches - 1) * s.a_batch + (s.m - 1) * s.lda + s.k;
    let b_len = (s.batches - 1) * s.b_batch + (s.n - 1) * s.ldb + s.k;
    let c_len = (s.batches - 1) * s.c_batch + (s.m - 1) * s.ldc + s.n;
    let (mixed, out16) = (precision.0 == DType::F32, precision.1 == DType::F16);
    let mut a = rand_vec(&mut rng, a_len, 1.0);
    if !mixed {
        a = round16(&a);
    }
    let b = round16(&rand_vec(&mut rng, b_len, 0.2));
    let bias_v = rand_vec(&mut rng, s.n, 0.5);
    let c0 = rand_vec(&mut rng, c_len, 1.0);
    let alpha = 0.75f32;
    let mut expect = c0.clone();
    reference::gemm(
        &a,
        &b,
        s,
        alpha,
        bias.then_some(&bias_v),
        act,
        accumulate,
        &mut expect,
    );
    let ta = if mixed { up32(ctx, &a) } else { up16(ctx, &a) };
    let tb = up16(ctx, &b);
    let tbias = up32(ctx, &bias_v);
    let tc = if out16 { up16(ctx, &c0) } else { up32(ctx, &c0) };
    let pass = ctx.begin().expect("pass");
    let e = Epilogue { alpha, bias: bias.then_some(&tbias), act, accumulate };
    gemm_f16(ctx, &pass, &ta, &tb, &tc, s, e).expect("gemm");
    pass.commit_wait().expect("commit");
    let got = tc.to_f32().expect("read");
    if out16 {
        // Untouched padding keeps its f16-rounded start value.
        cpu_ref::assert_close(&got, &round16(&expect), 1e-4, 1e-3);
    } else {
        cpu_ref::assert_close(&got, &expect, 1e-5, 2e-6);
    }
}

#[test]
fn pee_gemm_matches_cpu() {
    let ctx = ctx();
    // Edges in M and N, the 16-deep K tail (80 = 64 + 16), K = 16 alone.
    for (i, &(m, n, k)) in [
        (1, 8, 64),
        (70, 130, 80),
        (64, 64, 192),
        (33, 200, 16),
        (129, 72, 576),
        (5, 2688, 128),
    ]
    .iter()
    .enumerate()
    {
        check_gemm(
            &ctx,
            GemmShape::linear(m, n, k),
            Act::None,
            false,
            false,
            (DType::F16, DType::F32),
            10 + i as u64,
        );
    }
    let s = GemmShape::linear(77, 96, 128);
    check_gemm(&ctx, s, Act::Gelu, true, false, (DType::F16, DType::F16), 30);
    check_gemm(&ctx, s, Act::Relu, true, false, (DType::F16, DType::F16), 31);
    check_gemm(&ctx, s, Act::Sigmoid, true, false, (DType::F16, DType::F32), 32);
    check_gemm(&ctx, s, Act::None, true, true, (DType::F16, DType::F32), 33);
    // Batched with strides, as the attention products (heads of 80).
    let s = GemmShape {
        m: 45,
        n: 50,
        k: 80,
        lda: 80,
        ldb: 80,
        ldc: 64,
        batches: 3,
        a_batch: 45 * 80,
        b_batch: 50 * 80,
        c_batch: 45 * 64,
    };
    check_gemm(&ctx, s, Act::None, false, false, (DType::F16, DType::F32), 40);
    // Output into a column slice of a wider row (merged heads).
    let s = GemmShape {
        m: 40,
        n: 64,
        k: 128,
        lda: 128,
        ldb: 128,
        ldc: 192,
        batches: 3,
        a_batch: 40 * 128,
        b_batch: 64 * 128,
        c_batch: 64,
    };
    check_gemm(&ctx, s, Act::None, false, false, (DType::F16, DType::F16), 41);
}

#[test]
fn pee_gemm_dispatch_boundaries_match_cpu() {
    let ctx = ctx();
    // Keep every other stride aligned while crossing a single edge. Two
    // batches ensure the shader actually uses both input batch strides.
    let base = GemmShape {
        m: 3,
        n: 5,
        k: 16,
        lda: 24,
        ldb: 24,
        ldc: 7,
        batches: 2,
        a_batch: 80,
        b_batch: 128,
        c_batch: 24,
    };
    // K=0 still writes the biased epilogue.
    let mut cases = vec![
        (base, true),
        (GemmShape { k: 0, ..base }, false),
        (GemmShape { k: 1, ..base }, false),
        (GemmShape { k: 15, ..base }, false),
        (GemmShape { k: 17, ..base }, false),
        (GemmShape { lda: 23, ..base }, false),
        (GemmShape { lda: 25, ..base }, false),
        (GemmShape { ldb: 23, ..base }, false),
        (GemmShape { ldb: 25, ..base }, false),
        (GemmShape { a_batch: 79, ..base }, false),
        (GemmShape { a_batch: 81, ..base }, false),
        (GemmShape { b_batch: 127, ..base }, false),
        (GemmShape { b_batch: 129, ..base }, false),
    ];
    // Exercise scalar tails on either side of the K64 loop, including
    // a partial final output tile.
    for (k, eligible) in [(48, true), (63, false), (64, true), (65, false), (80, true)]
    {
        for n in [63, 64, 65] {
            cases.push((
                GemmShape { lda: 80, ldb: 80, ..GemmShape::linear(n, n, k) },
                eligible,
            ));
        }
    }
    let enabled = gemm_on_matrix_units(&ctx);
    eprintln!("PEE matrix units: available={}, enabled={enabled}", ctx.matrix_units());
    assert_eq!(
        enabled,
        ctx.matrix_units() && std::env::var_os("LILY_PEE_GEMM_REF").is_none()
    );
    for (i, (shape, eligible)) in cases.into_iter().enumerate() {
        for (input, fast) in
            [(DType::F16, "pee_gemm_f16"), (DType::F32, "pee_gemm_mixed")]
        {
            let mixed = input == DType::F32;
            assert_eq!(gemm_dispatch(shape, mixed, false).0, "pee_gemm_f16_ref");
            assert_eq!(
                gemm_dispatch(shape, mixed, true).0,
                if eligible { fast } else { "pee_gemm_f16_ref" },
                "{shape:?}"
            );
            check_gemm(
                &ctx,
                shape,
                Act::Gelu,
                true,
                true,
                (input, DType::F32),
                i as u64,
            );
            check_gemm(
                &ctx,
                shape,
                Act::Relu,
                true,
                false,
                (input, DType::F16),
                i as u64,
            );
        }
    }
}

#[test]
fn pee_gemm_preserves_the_low_half_of_mixed_inputs() {
    // The leading halves cancel. Only the F32 path can retain the final
    // activation's exactly representable residual, even after an F16 store.
    let ctx = ctx();
    for k in [15, 16, 17] {
        let mut a = vec![0.0; k];
        a[0] = -1.0;
        a[k - 1] = 1.0 + 1.0 / 4096.0;
        let b = vec![1.0; k];
        let ta = up32(&ctx, &a);
        let tb = up16(&ctx, &b);
        let half = up16(&ctx, &a);
        let wide_out = up32(&ctx, &[7.0]);
        let narrow_out = up16(&ctx, &[7.0]);
        let half_out = up32(&ctx, &[7.0]);
        let shape = GemmShape { lda: 24, ldb: 24, ..GemmShape::linear(1, 1, k) };
        let pass = ctx.begin().expect("pass");
        for (src, dst) in [(&ta, &wide_out), (&ta, &narrow_out), (&half, &half_out)] {
            gemm_f16(&ctx, &pass, src, &tb, dst, shape, Epilogue::default())
                .expect("cancellation");
        }
        pass.commit_wait().expect("commit");
        let expected = cpu_ref::gemm_nt(&a, &b, 1, k, 1);
        assert_eq!(wide_out.to_f32().expect("wide"), expected);
        assert_eq!(narrow_out.to_f32().expect("narrow"), expected);
        assert_eq!(half_out.to_f32().expect("half"), [0.0]);
    }
}

#[test]
fn pee_mixed_attention_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(42);
    // Exact lengths of a first, middle and final window. Neither padded
    // columns nor a partial matrix tile should leak into the next head.
    for m in [550usize, 600, 188] {
        let (h, k, ld) = (2, 128, m.next_multiple_of(64));
        let a = rand_vec(&mut rng, h * m * k, 1.0);
        let b = round16(&rand_vec(&mut rng, h * m * k, 1.0));
        let ta = up32(&ctx, &a);
        let tb = up16(&ctx, &b);
        let tc = Tensor::zeros(&ctx, &[h * m * ld], DType::F32).expect("scores");
        let s = GemmShape {
            m,
            n: m,
            k,
            lda: k,
            ldb: k,
            ldc: ld,
            batches: h,
            a_batch: m * k,
            b_batch: m * k,
            c_batch: m * ld,
        };
        let pass = ctx.begin().expect("pass");
        gemm_f16(&ctx, &pass, &ta, &tb, &tc, s, Epilogue::default()).expect("mixed");
        pass.commit_wait().expect("commit");
        let got = tc.to_f32().expect("scores");
        for z in 0..h {
            for i in [0, 63, 64, m - 1] {
                let row = &a[(z * m + i) * k..][..k];
                let expected: Vec<f32> = b[z * m * k..][..m * k]
                    .chunks_exact(k)
                    .map(|key| {
                        row.iter()
                            .zip(key)
                            .map(|(&x, &y)| f64::from(x) * f64::from(y))
                            .sum::<f64>() as f32
                    })
                    .collect();
                let actual = &got[(z * m + i) * ld..][..ld];
                cpu_ref::assert_close(&actual[..m], &expected, 1e-5, 2e-6);
                assert!(actual[m..].iter().all(|&x| x == 0.0));
            }
        }
    }
}

#[test]
fn pee_gemm_reference_kernel_matches_cpu() {
    // The fallback for GPUs without matrix units, dispatched directly.
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(5);
    let a = round16(&rand_vec(&mut rng, 21 * 80, 1.0));
    let b = round16(&rand_vec(&mut rng, 37 * 80, 1.0));
    let ta = up16(&ctx, &a);
    let tb = up16(&ctx, &b);
    let tc = Tensor::zeros(&ctx, &[21 * 37], DType::F32).expect("c");
    let p = ctx.pipeline("pee_gemm_f16_ref", SOURCE, MslVersion::V3_1).expect("kernel");
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &p,
        &[ta.binding(), tb.binding(), tc.binding(), tc.binding()],
        &[
            Param::U32(21),
            Param::U32(37),
            Param::U32(80),
            Param::U32(80),
            Param::U32(80),
            Param::U32(37),
            Param::U32(0),
            Param::U32(0),
            Param::U32(0),
            Param::U32(0),
            Param::F32(1.0),
        ],
        Grid::Threads { grid: (37, 21, 1), threadgroup: (64, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    let expect = cpu_ref::gemm_nt(&a, &b, 21, 80, 37);
    cpu_ref::assert_close(&tc.to_f32().expect("read"), &expect, 1e-3, 1e-4);
}

#[test]
fn pee_layernorm_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7);
    for (n, threads) in [
        (8, 32),
        (127, 32),
        (128, 128),
        (129, 128),
        (511, 128),
        (512, 256),
        (513, 256),
        (1280, 256),
    ] {
        assert_eq!(layernorm_threads(n), threads);
        let (rows, ld) = (5, n + 3);
        let x = rand_vec(&mut rng, rows * ld, 2.0);
        let w = rand_vec(&mut rng, n, 1.5);
        let b = rand_vec(&mut rng, n, 0.5);
        let res = rand_vec(&mut rng, rows * n, 1.0);
        let (tx, tw, tb, tres) =
            (up32(&ctx, &x), up32(&ctx, &w), up32(&ctx, &b), up32(&ctx, &res));
        let o32 = Tensor::zeros(&ctx, &[rows * n], DType::F32).expect("o32");
        let o16 = Tensor::zeros(&ctx, &[rows * n], DType::F16).expect("o16");
        let r16 = Tensor::zeros(&ctx, &[rows * n], DType::F16).expect("r16");
        let r32 = Tensor::zeros(&ctx, &[rows * n], DType::F32).expect("r32");
        let pass = ctx.begin().expect("pass");
        let out = LnOut { f32: Some(&o32), f16: Some(&o16), residual: None, ld: n };
        layernorm(&ctx, &pass, &tx, &tw, &tb, rows, n, ld, 1e-5, out).expect("ln");
        let out =
            LnOut { f32: Some(&r32), f16: None, residual: Some((&tres, 0.1)), ld: n };
        layernorm(&ctx, &pass, &tx, &tw, &tb, rows, n, ld, 1e-5, out).expect("ln res");
        let out =
            LnOut { f32: None, f16: Some(&r16), residual: Some((&tres, 0.1)), ld: n };
        layernorm(&ctx, &pass, &tx, &tw, &tb, rows, n, ld, 1e-5, out)
            .expect("ln res f16");
        pass.commit_wait().expect("commit");
        let mut expect = Vec::new();
        for r in 0..rows {
            expect.extend(reference::layernorm(&x[r * ld..r * ld + n], &w, &b, 1e-5));
        }
        cpu_ref::assert_close(&o32.to_f32().expect("o32"), &expect, 1e-5, 1e-5);
        cpu_ref::assert_close(
            &o16.to_f32().expect("o16"),
            &round16(&expect),
            2e-3,
            1e-3,
        );
        let with_res: Vec<f32> =
            expect.iter().zip(&res).map(|(y, r)| r + 0.1 * y).collect();
        cpu_ref::assert_close(&r32.to_f32().expect("r32"), &with_res, 1e-5, 1e-5);
        cpu_ref::assert_close(
            &r16.to_f32().expect("r16"),
            &round16(&with_res),
            1e-5,
            1e-3,
        );
    }
}

#[test]
fn pee_stack_mel_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(9);
    let (bins, sub) = (128usize, 8usize);
    for len in [7usize, 8, 9, 45] {
        let mel = rand_vec(&mut rng, len * bins, 10.0);
        let mean = rand_vec(&mut rng, bins, 3.0);
        let inv: Vec<f32> = (0..bins).map(|_| rng.gen_range(0.1f32..2.0)).collect();
        let rows = len.div_ceil(sub);
        let (tm, tmean, tinv) = (up32(&ctx, &mel), up32(&ctx, &mean), up32(&ctx, &inv));
        // A nonzero sentinel distinguishes explicitly zeroed padding from unwritten rows.
        let sentinel = vec![5.0; rows * bins * sub];
        let out = up16(&ctx, &sentinel);
        let wide = up32(&ctx, &sentinel);
        let raw = up16(&ctx, &sentinel);
        let raw32 = up32(&ctx, &sentinel);
        let pass = ctx.begin().expect("pass");
        stack_mel(&ctx, &pass, &tm, Some((&tmean, &tinv)), &out, len, bins, sub)
            .expect("stack");
        stack_mel(&ctx, &pass, &tm, Some((&tmean, &tinv)), &wide, len, bins, sub)
            .expect("stack f32");
        stack_mel(&ctx, &pass, &tm, None, &raw, len, bins, sub).expect("stack raw");
        stack_mel(&ctx, &pass, &tm, None, &raw32, len, bins, sub)
            .expect("stack raw f32");
        pass.commit_wait().expect("commit");
        let expect = reference::stack_mel(&mel, bins, sub, Some((&mean, &inv)));
        let expect_raw = reference::stack_mel(&mel, bins, sub, None);
        cpu_ref::assert_close(&wide.to_f32().expect("wide"), &expect, 1e-6, 1e-6);
        cpu_ref::assert_close(
            &out.to_f32().expect("out"),
            &round16(&expect),
            1e-2,
            1e-3,
        );
        assert_eq!(raw.to_f32().expect("raw"), round16(&expect_raw));
        assert_eq!(raw32.to_f32().expect("raw32"), expect_raw);
    }
}

/// (cos, sin) of `pos * theta^i` with ggml's iterated f32 angles.
fn rope_table(positions: usize, rot: usize) -> Vec<f32> {
    let scale = 10000f32.powf(-2.0 / rot as f32);
    let mut out = Vec::new();
    for p in 0..positions {
        let mut theta = p as f32;
        for _ in 0..rot / 2 {
            out.push(theta.cos());
            out.push(theta.sin());
            theta *= scale;
        }
    }
    out
}

#[test]
fn pee_qkv_rope_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(11);
    for &(t, h, dk, rot, norm) in &[
        (37usize, 3usize, 80usize, 40usize, true),
        (20, 2, 64, 64, false),
        (64, 1, 256, 256, true),
        (65, 1, 33, 32, false),
    ] {
        let ldv = t.div_ceil(64) * 64;
        let d = h * dk;
        let qkv = rand_vec(&mut rng, t * 3 * d, 2.0);
        let nw: Vec<Vec<f32>> = (0..4)
            .map(|i| rand_vec(&mut rng, dk, if i % 2 == 0 { 1.5 } else { 0.3 }))
            .collect();
        let cs = rope_table(t, rot);
        let tq = Tensor::zeros(&ctx, &[h * t * dk], DType::F16).expect("q");
        let tq32 = Tensor::zeros(&ctx, &[h * t * dk], DType::F32).expect("q32");
        let tk = Tensor::zeros(&ctx, &[h * t * dk], DType::F16).expect("k");
        // Garbage in the padding: the kernel must zero it.
        let tv = up16(&ctx, &vec![7.0; h * dk * ldv]);
        let tqkv = up32(&ctx, &qkv);
        let tn: Vec<Tensor> = nw.iter().map(|v| up32(&ctx, v)).collect();
        let tcs = up32(&ctx, &cs);
        let tk32 = Tensor::zeros(&ctx, &[h * t * dk], DType::F16).expect("k for q32");
        let tv32 = up16(&ctx, &vec![7.0; h * dk * ldv]);
        let pass = ctx.begin().expect("pass");
        let qn = norm.then_some((&tn[0], &tn[1], &tn[2], &tn[3]));
        qkv_rope(
            &ctx, &pass, &tqkv, qn, &tcs, &tq32, &tk32, &tv32, t, h, dk, rot, ldv, 1e-5,
        )
        .expect("q32");
        qkv_rope(&ctx, &pass, &tqkv, qn, &tcs, &tq, &tk, &tv, t, h, dk, rot, ldv, 1e-5)
            .expect("qkv");
        pass.commit_wait().expect("commit");
        let (eq, ek, ev) = reference::qkv_rope(
            &qkv,
            norm.then_some(&nw),
            &cs,
            t,
            h,
            dk,
            rot,
            ldv,
            1e-5,
        );
        cpu_ref::assert_close(&tq32.to_f32().expect("q32"), &eq, 1e-5, 1e-5);
        cpu_ref::assert_close(&tq.to_f32().expect("q"), &round16(&eq), 3e-3, 2e-3);
        cpu_ref::assert_close(&tk.to_f32().expect("k"), &round16(&ek), 3e-3, 2e-3);
        assert_eq!(tv.to_f32().expect("v"), round16(&ev));
        assert_eq!(tv32.to_f32().expect("v for q32"), round16(&ev));
        assert_eq!(tk32.to_f32().expect("k for q32"), tk.to_f32().expect("k"));
    }
}

#[test]
fn pee_softmax_and_lse_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(13);
    for n in [127usize, 128, 129, 255, 256, 257, 300] {
        let (rows, ld) = (6, n.next_multiple_of(64));
        let s = rand_vec(&mut rng, rows * ld, 8.0);
        let ts = up32(&ctx, &s);
        let tp = up16(&ctx, &vec![5.0; rows * ld]);
        let tp32 = up32(&ctx, &vec![5.0; rows * ld]);
        let tmax = Tensor::zeros(&ctx, &[rows], DType::F32).expect("max");
        let tlse = Tensor::zeros(&ctx, &[rows], DType::F32).expect("lse");
        let pass = ctx.begin().expect("pass");
        softmax(&ctx, &pass, &ts, &tp32, rows, n, ld).expect("softmax f32");
        softmax(&ctx, &pass, &ts, &tp, rows, n, ld).expect("softmax");
        row_lse(&ctx, &pass, &ts, &tmax, &tlse, rows, n, ld).expect("lse");
        pass.commit_wait().expect("commit");
        let (ep, emax, else_) = reference::softmax_lse(&s, n, ld);
        cpu_ref::assert_close(&tp32.to_f32().expect("p32"), &ep, 1e-7, 1e-6);
        cpu_ref::assert_close(&tp.to_f32().expect("p"), &round16(&ep), 1e-4, 2e-3);
        cpu_ref::assert_close(&tmax.to_f32().expect("max"), &emax, 0.0, 0.0);
        cpu_ref::assert_close(&tlse.to_f32().expect("lse"), &else_, 1e-5, 1e-5);
    }
}

#[test]
fn pee_im2col_fuse_gather_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(17);
    let (t, c) = (11usize, 43usize);
    let x = round16(&rand_vec(&mut rng, t * c, 1.0));
    let tx = up16(&ctx, &x);
    let cols = Tensor::zeros(&ctx, &[t * 3 * c], DType::F16).expect("cols");
    let (d, s) = (129usize, 8usize);
    let ln = rand_vec(&mut rng, t * d, 1.0);
    let kern = rand_vec(&mut rng, s * d, 1.0);
    let z = rand_vec(&mut rng, t * s, 1.0);
    let (tln, tk, tz) = (up32(&ctx, &ln), up32(&ctx, &kern), up32(&ctx, &z));
    let f16o = Tensor::zeros(&ctx, &[t * d], DType::F16).expect("f16");
    let half_only = Tensor::zeros(&ctx, &[t * d], DType::F16).expect("half only");
    let f32o = Tensor::zeros(&ctx, &[t * d], DType::F32).expect("f32");
    let src: Vec<f32> = (0..10 * 6).map(|i| i as f32).collect();
    let tsrc = up32(&ctx, &src);
    let idx = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[3u32, 0, 9, 3]),
        &[4],
        DType::U32,
    )
    .expect("idx");
    let gathered = Tensor::zeros(&ctx, &[4 * 6], DType::F32).expect("gathered");
    let pass = ctx.begin().expect("pass");
    im2col3(&ctx, &pass, &tx, &cols, t, c).expect("im2col");
    fuse(&ctx, &pass, &tln, &tk, &tz, &f16o, Some(&f32o), t, d, s).expect("fuse");
    fuse(&ctx, &pass, &tln, &tk, &tz, &half_only, None, t, d, s).expect("half only");
    gather_rows(&ctx, &pass, &tsrc, 10, &idx, &gathered, 4, 6).expect("gather");
    pass.commit_wait().expect("commit");
    let ec = reference::im2col3(&x, t, c);
    cpu_ref::assert_close(&cols.to_f32().expect("cols"), &ec, 0.0, 0.0);
    let ef = reference::fuse(&ln, &kern, &z, t, d, s);
    cpu_ref::assert_close(&f32o.to_f32().expect("fused"), &ef, 1e-5, 1e-5);
    cpu_ref::assert_close(&f16o.to_f32().expect("fused16"), &round16(&ef), 3e-3, 1e-3);
    assert_eq!(half_only.to_f32().expect("half only"), f16o.to_f32().expect("dual"));
    assert_eq!(tln.to_f32().expect("unchanged input"), ln);
    let eg = reference::gather_rows(&src, &[3, 0, 9, 3], 6);
    cpu_ref::assert_close(&gathered.to_f32().expect("gathered"), &eg, 0.0, 0.0);
}

#[test]
fn pee_gather_rows_rejects_out_of_range_indices() {
    let ctx = ctx();
    let src = up32(&ctx, &vec![1.0; 10 * 6]);
    let out = Tensor::zeros(&ctx, &[3 * 6], DType::F32).expect("out");
    for ids in [[0u32, 10, 2], [u32::MAX, 0, 0]] {
        let idx =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[3], DType::U32)
                .expect("idx");
        let pass = ctx.begin().expect("pass");
        let err = gather_rows(&ctx, &pass, &src, 10, &idx, &out, 3, 6)
            .expect_err("out of range");
        assert!(err.to_string().contains("past 10 source rows"), "{err}");
        pass.commit_wait().expect("commit");
    }
    // A source smaller than the declared row count is refused too.
    let idx =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[0u32, 1, 2]), &[3], DType::U32)
            .expect("idx");
    let pass = ctx.begin().expect("pass");
    assert!(gather_rows(&ctx, &pass, &src, 11, &idx, &out, 3, 6).is_err());
    pass.commit_wait().expect("commit");
    assert!(
        out.to_f32().expect("out").iter().all(|&v| v == 0.0),
        "nothing was dispatched"
    );
}

#[test]
fn pee_gather_rows_shader_zeroes_out_of_range_rows() {
    // The shader's own guard, dispatched directly past the host check.
    let ctx = ctx();
    let src = up32(&ctx, &(0..4 * 2).map(|i| i as f32 + 1.0).collect::<Vec<_>>());
    let idx = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[1u32, 4, 1 << 30]),
        &[3],
        DType::U32,
    )
    .expect("idx");
    let out = up32(&ctx, &[9.0; 3 * 2]);
    let k = ctx.pipeline("pee_gather_rows", SOURCE, MslVersion::V3_1).expect("kernel");
    let pass = ctx.begin().expect("pass");
    pass.dispatch_with(
        &k,
        &[src.binding(), idx.binding(), out.binding()],
        &[Param::U32(2), Param::U32(4)],
        Grid::Threads { grid: (2, 3, 1), threadgroup: (64, 1, 1) },
    )
    .expect("dispatch");
    pass.commit_wait().expect("commit");
    assert_eq!(out.to_f32().expect("out"), [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
}
