use half::{bf16, f16};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref::assert_close;
use crate::gguf::dequantize;

fn ctx() -> MetalContext {
    MetalContext::new().expect("metal context")
}

fn put_f16(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
}

/// Random blocks of `ty` with sane scales (dot products well inside f32).
fn random_blocks(rng: &mut StdRng, ty: GgmlType, values: usize) -> Vec<u8> {
    let nb = values / ty.block_values();
    let bb = ty.block_bytes();
    let mut b: Vec<u8> = (0..nb * bb).map(|_| rng.r#gen()).collect();
    for blk in b.chunks_exact_mut(bb) {
        match ty {
            GgmlType::Q8_0 => put_f16(blk, 0, rng.gen_range(0.001..0.02)),
            GgmlType::Q4K => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
                put_f16(blk, 2, rng.gen_range(0.001..0.01));
            }
            GgmlType::Q2K => {
                put_f16(blk, 80, rng.gen_range(0.001..0.02));
                put_f16(blk, 82, rng.gen_range(0.001..0.02));
            }
            GgmlType::Iq2Xxs => put_f16(blk, 0, rng.gen_range(0.001..0.01)),
            // Exponents around 2^-6.
            GgmlType::Mxfp4 => blk[0] = rng.gen_range(118..124),
            GgmlType::Bf16 => {
                let v = bf16::from_f32(rng.gen_range(-0.1..0.1));
                blk.copy_from_slice(&v.to_bits().to_le_bytes());
            }
            GgmlType::F16 => put_f16(blk, 0, rng.gen_range(-0.1..0.1)),
            GgmlType::F32 => {
                blk.copy_from_slice(&rng.gen_range(-0.1f32..0.1).to_le_bytes())
            }
            GgmlType::Q5_0 => put_f16(blk, 0, rng.gen_range(0.001..0.02)),
            GgmlType::Q5_1 => {
                put_f16(blk, 0, rng.gen_range(0.001..0.02));
                put_f16(blk, 2, rng.gen_range(-0.02..0.02));
            }
            GgmlType::Q5K => {
                put_f16(blk, 0, rng.gen_range(0.001..0.01));
                put_f16(blk, 2, rng.gen_range(0.001..0.01));
            }
            GgmlType::Q6K => put_f16(blk, 208, rng.gen_range(0.001..0.01)),
            GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq2S
            | GgmlType::Iq2Xs
            | GgmlType::Iq1S => put_f16(blk, 0, rng.gen_range(0.001..0.01)),
            GgmlType::Iq1M => {
                let d_bits = f16::from_f32(rng.gen_range(0.001..0.01)).to_bits();
                for s in 0..4 {
                    let nib = ((d_bits >> (4 * s)) & 0xf) as u8;
                    blk[48 + 2 * s + 1] = (blk[48 + 2 * s + 1] & 0x0f) | (nib << 4);
                }
            }
            GgmlType::I32
            | GgmlType::Q4_0
            | GgmlType::Nvfp4
            | GgmlType::Q1_0
            | GgmlType::Q2_0 => {
                unreachable!()
            }
        }
    }
    b
}

fn decode(ty: GgmlType, raw: &[u8]) -> Vec<f32> {
    let mut w = vec![0f32; raw.len() / ty.block_bytes() * ty.block_values()];
    dequantize(ty, raw, &mut w).unwrap();
    w
}

/// Bfloat16 activations (as f32 values and as a GPU tensor).
fn bf16_input(ctx: &MetalContext, rng: &mut StdRng, n: usize) -> (Vec<f32>, Tensor) {
    let v: Vec<f32> =
        (0..n).map(|_| bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32()).collect();
    let t = Tensor::from_f32_as_bf16(ctx, &v, &[n]).unwrap();
    (v, t)
}

fn run(ctx: &MetalContext, f: impl FnOnce(&ComputePass<'_>)) {
    let pass = ctx.begin().expect("pass");
    f(&pass);
    pass.commit_wait().expect("commit");
}

fn dot(w: &[f32], x: &[f32]) -> f32 {
    w.iter().zip(x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
}

fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[test]
fn gemv_sets_match_cpu_for_every_type_width_and_row_count() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(38);
    for ty in [
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::Bf16,
        GgmlType::Q4K,
        GgmlType::Iq4Xs,
    ] {
        // The model's widths: hidden 2560, hc up 320, shared down 640, GDN
        // out 6144, eh_proj halves 2560 of 5120.
        for (cols, rows) in
            [(2560usize, 72usize), (320, 40), (640, 24), (6144, 9), (10240, 37)]
        {
            if !cols.is_multiple_of(ty.block_values()) {
                continue;
            }
            let raw_a = random_blocks(&mut rng, ty, rows * cols);
            let raw_b = random_blocks(&mut rng, ty, 3 * cols);
            let wa = QWeight::from_bytes(&ctx, &raw_a, ty, cols, rows).unwrap();
            let wb = QWeight::from_bytes(&ctx, &raw_b, ty, cols, 3).unwrap();
            let (ca, cb) = (decode(ty, &raw_a), decode(ty, &raw_b));
            for m in 1..=GEMV_MAX_ROWS {
                let (x, tx) = bf16_input(&ctx, &mut rng, m * cols);
                let ya = Tensor::zeros(&ctx, &[m * rows], DType::BF16).unwrap();
                let yb = Tensor::zeros(&ctx, &[m * 3], DType::F32).unwrap();
                run(&ctx, |p| {
                    gemv_sets(&ctx, p, &tx, &[(&wa, &ya), (&wb, &yb)], m, cols, None)
                        .unwrap()
                });
                let expect = |c: &[f32], n_rows: usize| -> Vec<f32> {
                    let mut e = Vec::with_capacity(m * n_rows);
                    for i in 0..m {
                        let x = &x[i * cols..(i + 1) * cols];
                        for n in 0..n_rows {
                            e.push(dot(&c[n * cols..(n + 1) * cols], x));
                        }
                    }
                    e
                };
                let (ea, eb) = (expect(&ca, rows), expect(&cb, 3));
                // bfloat16 output: half an ulp of rounding plus f32 sums.
                assert_close(&ya.to_f32().unwrap(), &ea, 1e-3, 8e-3);
                assert_close(&yb.to_f32().unwrap(), &eb, 1e-4, 1e-4);
            }
        }
    }
}

/// Packing proposals must preserve each serial row, including the 32-lane
/// narrow kernel and partial output workgroups.
#[test]
fn dflash2_bf16_batch_matches_serial_bits_and_cpu() {
    let ctx = ctx();
    if !use_g16_kernels(&ctx) || ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(1701);
    for (k, n) in [(128, 37), (512, 640), (512, 641)] {
        let ty = GgmlType::Bf16;
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let weights = decode(ty, &raw);
        let (x, tx) = bf16_input(&ctx, &mut rng, 17 * k);
        for m in 8..=17 {
            let y = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            let serial = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            run(&ctx, |p| {
                let ran = crate::kernels::dflash2::draft_bf16_sets(
                    &ctx,
                    p,
                    &tx,
                    &[(&w, &y)],
                    m,
                )
                .unwrap();
                assert_eq!(ran, (9..=16).contains(&m));
                if ran {
                    for (start, rows) in [(0, 8), (8, m - 8)] {
                        let xi = tx.view(start * k, &[rows, k]).unwrap();
                        let yi = serial.view(start * n, &[rows, n]).unwrap();
                        gemv_sets(&ctx, p, &xi, &[(&w, &yi)], rows, k, None).unwrap();
                    }
                }
            });
            if (9..=16).contains(&m) {
                assert_eq!(y.contents(), serial.contents(), "k={k} n={n} m={m}");
                let expect: Vec<f32> = x
                    .chunks_exact(k)
                    .take(m)
                    .flat_map(|xi| weights.chunks_exact(k).map(move |wi| dot(wi, xi)))
                    .collect();
                assert_close(&y.to_f32().unwrap(), &expect, 1e-4, 1e-4);
            }
        }
    }
}

/// The 32-row cutoff applies to grouped height. Each part is smaller,
/// and the K=512 boundary changes the serial reduction from 8 to 32 lanes.
#[test]
fn dflash2_bf16_grouped_boundaries_match_serial_bits_and_cpu() {
    let ctx = ctx();
    if !use_g16_kernels(&ctx) || ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(1702);
    for k in [480, 512] {
        let (x, tx) = bf16_input(&ctx, &mut rng, 17 * k);
        for n in [31, 32] {
            let [(wa, ca), (wb, cb)] = [15, n - 15].map(|rows| {
                let ty = GgmlType::Bf16;
                let raw = random_blocks(&mut rng, ty, rows * k);
                (
                    QWeight::from_bytes(&ctx, &raw, ty, k, rows).unwrap(),
                    decode(ty, &raw),
                )
            });
            for m in [8, 9, 16, 17] {
                let outputs = || {
                    [
                        Tensor::zeros(&ctx, &[m, wa.rows], DType::BF16).unwrap(),
                        Tensor::zeros(&ctx, &[m, wb.rows], DType::F32).unwrap(),
                    ]
                };
                let [ya, yb] = outputs();
                let [sa, sb] = outputs();
                let eligible = n == 32 && (9..=16).contains(&m);
                run(&ctx, |p| {
                    let ran = crate::kernels::dflash2::draft_bf16_sets(
                        &ctx,
                        p,
                        &tx,
                        &[(&wa, &ya), (&wb, &yb)],
                        m,
                    )
                    .unwrap();
                    assert_eq!(ran, eligible, "k={k} n={n} m={m}");
                    if ran {
                        for (start, rows) in [(0, 8), (8, m - 8)] {
                            let xi = tx.view(start * k, &[rows, k]).unwrap();
                            let a = sa.view(start * wa.rows, &[rows, wa.rows]).unwrap();
                            let b = sb.view(start * wb.rows, &[rows, wb.rows]).unwrap();
                            gemv_sets(
                                &ctx,
                                p,
                                &xi,
                                &[(&wa, &a), (&wb, &b)],
                                rows,
                                k,
                                None,
                            )
                            .unwrap();
                        }
                    }
                });
                if eligible {
                    for (y, serial, weights, atol, rtol) in
                        [(&ya, &sa, &ca, 1e-3, 8e-3), (&yb, &sb, &cb, 1e-4, 1e-4)]
                    {
                        assert_eq!(
                            y.contents(),
                            serial.contents(),
                            "k={k} n={n} m={m}"
                        );
                        let expect: Vec<f32> = x
                            .chunks_exact(k)
                            .take(m)
                            .flat_map(|xi| {
                                weights.chunks_exact(k).map(move |wi| dot(wi, xi))
                            })
                            .collect();
                        assert_close(&y.to_f32().unwrap(), &expect, atol, rtol);
                    }
                }
            }
        }
    }
}

#[test]
fn dflash2_bf16_grouped_rejects_split_k_siblings() {
    let ctx = ctx();
    if !use_g16_kernels(&ctx) || ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let k = 4096;
    let x = Tensor::zeros(&ctx, &[16, k], DType::BF16).unwrap();
    let storage = Tensor::zeros(&ctx, &[4096, k * 2], DType::I8).unwrap();
    let [q, key, value] = [4096, 512, 512]
        .map(|n| QWeight::new(storage.clone(), GgmlType::Bf16, k, n).unwrap());
    let [yq, yk, yv] = [&q, &key, &value]
        .map(|w| Tensor::zeros(&ctx, &[16, w.rows], DType::BF16).unwrap());
    assert!(gemv_supports_wide(&ctx, q.ty, k, q.rows + key.rows + value.rows, 8));
    assert!(gemv_supports_part(&ctx, &q, &x, 8));
    assert!(!gemv_supports_part(&ctx, &key, &x, 8));
    let sets = [(&q, &yq), (&key, &yk), (&value, &yv)];
    run(&ctx, |p| {
        for m in [9, 16] {
            assert!(
                !crate::kernels::dflash2::draft_bf16_sets(&ctx, p, &x, &sets, m)
                    .unwrap()
            );
        }
    });
}

/// A view of every row's second half (eh_proj's `fc_hidden` columns): rows
/// `row_bytes` of the full width apart.
#[test]
fn gemv_reads_a_column_view_of_wider_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(39);
    let (cols, rows) = (512usize, 33usize);
    let raw = random_blocks(&mut rng, GgmlType::Q8_0, rows * 2 * cols);
    let full = decode(GgmlType::Q8_0, &raw);
    let t = Tensor::from_bytes(&ctx, &raw, &[raw.len()], DType::I8).unwrap();
    let half_bytes = GgmlType::Q8_0.row_bytes(cols).unwrap();
    let w = QWeight {
        t: t.view(half_bytes, &[raw.len() - half_bytes]).unwrap(),
        ty: GgmlType::Q8_0,
        cols,
        rows,
        row_bytes: 2 * half_bytes,
        layout: crate::kernels::glm53::QWeightLayout::RowMajor,
        mlx: None,
        lora: None,
        reduction: Default::default(),
    };
    let (x, tx) = bf16_input(&ctx, &mut rng, cols);
    let y = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
    run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, 1).unwrap());
    let e: Vec<f32> = (0..rows)
        .map(|n| dot(&full[n * 2 * cols + cols..(n + 1) * 2 * cols], &x))
        .collect();
    assert_close(&y.to_f32().unwrap(), &e, 1e-4, 1e-4);
}

#[test]
fn dequant_rounds_every_type_to_bf16() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(40);
    for ty in [GgmlType::Q8_0, GgmlType::F16, GgmlType::F32, GgmlType::Bf16] {
        let (cols, rows) = (320usize, 17usize);
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let out = Tensor::zeros(&ctx, &[rows, cols], DType::BF16).unwrap();
        run(&ctx, |p| dequant_bf16(&ctx, p, &w, &out).unwrap());
        let e: Vec<f32> = decode(ty, &raw).into_iter().map(round_bf16).collect();
        assert_eq!(out.to_f32().unwrap(), e, "{ty:?}");
    }
}

#[test]
fn embed_gathers_bf16_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(41);
    let (cols, rows) = (2560usize, 50usize);
    let raw = random_blocks(&mut rng, GgmlType::Bf16, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, cols, rows).unwrap();
    let ids: Vec<u32> = vec![7, 0, 49, 7];
    let tid =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[ids.len()], DType::U32)
            .unwrap();
    let out = Tensor::zeros(&ctx, &[ids.len(), cols], DType::BF16).unwrap();
    run(&ctx, |p| embed_bf16(&ctx, p, &w, &tid, &out, ids.len()).unwrap());
    let table = decode(GgmlType::Bf16, &raw);
    let e: Vec<f32> = ids
        .iter()
        .flat_map(|&i| table[i as usize * cols..(i as usize + 1) * cols].to_vec())
        .collect();
    assert_eq!(out.to_f32().unwrap(), e);
}

/// The CPU routed experts of `m` rows: gate/up/SwiGLU then the combine, in
/// the kernels' rounding (bfloat16 g, u, act, per-slot down sums, output).
#[allow(clippy::too_many_arguments)]
fn cpu_moe(
    g: &[f32],
    u: &[f32],
    d: &[f32],
    d_cols: usize,
    x: &[f32],
    sel: &[u32],
    scores: &[f32],
    shared: Option<(&[f32], &[f32])>,
    (m, used, ff, h): (usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let mut act = vec![0f32; m * used * ff];
    for i in 0..m {
        let xi = &x[i * h..(i + 1) * h];
        for s in 0..used {
            let e = sel[i * used + s] as usize;
            for r in 0..ff {
                let row = (e * ff + r) * h;
                let gv = round_bf16(dot(&g[row..row + h], xi));
                let uv = round_bf16(dot(&u[row..row + h], xi));
                act[(i * used + s) * ff + r] =
                    round_bf16(gv / (1.0 + (-gv).exp()) * uv);
            }
        }
    }
    let mut out = vec![0f32; m * h];
    for i in 0..m {
        for r in 0..h {
            let mut c = 0f32;
            for s in 0..used {
                let slot = i * used + s;
                let e = sel[slot] as usize;
                let row = (e * h + r) * d_cols;
                let v = dot(&d[row..row + ff], &act[slot * ff..(slot + 1) * ff]);
                c += scores[slot] * round_bf16(v);
            }
            if let Some((so, sg)) = shared {
                c += 1.0 / (1.0 + (-sg[i]).exp()) * so[i * h + r];
            }
            out[i * h + r] = round_bf16(c);
        }
    }
    (act, out)
}

#[test]
fn routed_experts_match_cpu_with_padded_down_rows() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(42);
    // Qwen's shapes at fewer experts: hidden 2560, FF 640, down rows padded
    // to 768 (Q2_K) as ds4's file has them; the draft head's Q4_K / MXFP4.
    let (h, ff, experts) = (2560usize, 640usize, 6usize);
    for (gty, dty, d_cols) in [
        (GgmlType::Iq2Xxs, GgmlType::Q2K, 768usize),
        (GgmlType::Q4K, GgmlType::Mxfp4, 640),
        (GgmlType::Q4K, GgmlType::Q8_0, 640),
    ] {
        let raw_g = random_blocks(&mut rng, gty, experts * ff * h);
        let raw_u = random_blocks(&mut rng, gty, experts * ff * h);
        let mut raw_d = random_blocks(&mut rng, dty, experts * h * d_cols);
        if d_cols > ff {
            // The padding of ds4's rows holds zeros; the kernel must not read
            // it either way: garbage there proves it.
            let _ = &mut raw_d;
        }
        let wg = QWeight::from_bytes(&ctx, &raw_g, gty, h, experts * ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, gty, h, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, dty, d_cols, experts * h).unwrap();
        let (cg, cu, cd) =
            (decode(gty, &raw_g), decode(gty, &raw_u), decode(dty, &raw_d));
        // Up to four rows take the packed down kernel (every row's slots in
        // one subgroup), five the one-row-a-threadgroup one.
        for (m, used) in [(1usize, 4usize), (3, 4), (2, 5), (4, 3), (5, 2)] {
            let (x, tx) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> =
                (0..m * used).map(|_| rng.gen_range(0..experts as u32)).collect();
            let scores: Vec<f32> =
                (0..m * used).map(|_| rng.gen_range(0.0..0.5)).collect();
            let (so, tso) = bf16_input(&ctx, &mut rng, m * h);
            let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-2.0..2.0)).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[sel.len()],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
            let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            for with_shared in [false, true] {
                run(&ctx, |p| {
                    moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act, m, used)
                        .unwrap();
                    p.memory_barrier().unwrap();
                    let shared =
                        with_shared.then_some(SharedAdd { out: &tso, gate: &tsg });
                    moe_down(
                        &ctx, p, &wd, ff, h, &act, &tsel, &tsc, shared, &out, m, used,
                    )
                    .unwrap();
                });
                let (eact, eout) = cpu_moe(
                    &cg,
                    &cu,
                    &cd,
                    d_cols,
                    &x,
                    &sel,
                    &scores,
                    with_shared.then_some((so.as_slice(), sg.as_slice())),
                    (m, used, ff, h),
                );
                let gact = act.to_f32().unwrap();
                assert_close(&gact, &eact, 2e-3, 1.6e-2);
                // Each slot's dot is rounded to bfloat at its own magnitude,
                // which can be far above the combined output's: the GPU's f32
                // dot and the CPU's f64 one may round to neighbours there.
                // Per output, one bfloat ulp of every scaled slot term on top.
                let gout = out.to_f32().unwrap();
                for i in 0..m {
                    for r in 0..h {
                        let mut slack = 0f32;
                        for s in 0..used {
                            let slot = i * used + s;
                            let row = (sel[slot] as usize * h + r) * d_cols;
                            let v = dot(
                                &cd[row..row + ff],
                                &gact[slot * ff..(slot + 1) * ff],
                            );
                            slack += scores[slot] * v.abs() / 128.0;
                        }
                        let (g, e) = (gout[i * h + r], eout[i * h + r]);
                        assert!(
                            (g - e).abs() <= 2e-3 + 1.6e-2 * e.abs() + slack,
                            "{gty:?}/{dty:?} m {m} used {used} out[{i}][{r}]: {g} vs {e} (slack {slack})"
                        );
                    }
                }
            }
        }
    }
}

/// The grouped GEMMs give the gathers' output up to their bfloat operands,
/// with the padded down rows (garbage in the padding proves it is unread).
#[test]
fn grouped_experts_match_the_gathers() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(43);
    let (h, ff, d_cols, experts, used) =
        (2560usize, 640usize, 768usize, 12usize, 10usize);
    let raw_g = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * h);
    let raw_u = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * h);
    let raw_d = random_blocks(&mut rng, GgmlType::Q2K, experts * h * d_cols);
    let wg =
        QWeight::from_bytes(&ctx, &raw_g, GgmlType::Iq2Xxs, h, experts * ff).unwrap();
    let wu =
        QWeight::from_bytes(&ctx, &raw_u, GgmlType::Iq2Xxs, h, experts * ff).unwrap();
    let wd =
        QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q2K, d_cols, experts * h).unwrap();
    for m in [5usize, 40, 130] {
        let (_, tx) = bf16_input(&ctx, &mut rng, m * h);
        // Distinct experts per row, as the router picks them.
        let sel: Vec<u32> = (0..m)
            .flat_map(|_| {
                let mut e: Vec<u32> = (0..experts as u32).collect();
                for i in 0..used {
                    let j = rng.gen_range(i..experts);
                    e.swap(i, j);
                }
                e.truncate(used);
                e
            })
            .collect();
        let scores: Vec<f32> = (0..m * used).map(|_| rng.gen_range(0.0..0.2)).collect();
        let (_, tso) = bf16_input(&ctx, &mut rng, m * h);
        let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
        let tsg = Tensor::from_f32_as_bf16(&ctx, &sg, &[m]).unwrap();
        let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
        let want = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let got = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, m * used, experts, d_cols, h).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
            p.memory_barrier().unwrap();
            moe_down(
                &ctx,
                p,
                &wd,
                ff,
                h,
                &act,
                &tsel,
                &tsc,
                Some(SharedAdd { out: &tso, gate: &tsg }),
                &want,
                m,
                used,
            )
            .unwrap();
            let grouped_experts =
                if ctx.matrix_units() { moe_grouped } else { moe_grouped_sgemm };
            grouped_experts(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tso, gate: &tsg },
                &got,
                &sc,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let (w, g) = (want.to_f32().unwrap(), got.to_f32().unwrap());
        let scale = w.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let err = w.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let rms =
            (w.iter().zip(&g).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
                / w.len() as f64)
                .sqrt();
        let out_rms = (w.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / w.len() as f64)
            .sqrt();
        eprintln!(
            "m {m}: max |diff| {err} of max |value| {scale}, rms diff {rms:.3e} of rms {out_rms:.3e}"
        );
        // The paths round the gate/up product to bfloat16 after sums in
        // other orders, so the outputs differ by the rounding of the down
        // projection's terms, not only of its result: per element one
        // bfloat16 ulp of the value plus 6% of the output's RMS (measured
        // worst 4%), 1% of it over all elements (measured 0.55%).
        assert_close(&g, &w, 0.06 * out_rms as f32, 1.0 / 128.0);
        assert!(rms <= 0.01 * out_rms, "m {m}: rms diff {rms} of {out_rms}");
    }
}

/// The fused F16 hyper-connection read against its arithmetic on the CPU, at
/// the model's shape (4 streams of 2560, rank 320, 4 inject rows), one row
/// (decode) and three (a verify pass).
#[test]
fn fused_hc_read_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(44);
    let (h, g, r, ni) = (2560usize, 4usize, 320usize, 4usize);
    let wide = g * h;
    let nw: Vec<f32> =
        (0..wide).map(|_| round_bf16(rng.gen_range(-0.3..0.3))).collect();
    let tn = Tensor::from_f32_as_bf16(&ctx, &nw, &[wide]).unwrap();
    let raw_d = random_blocks(&mut rng, GgmlType::F16, r * wide);
    let raw_i = random_blocks(&mut rng, GgmlType::F16, ni * wide);
    let raw_u = random_blocks(&mut rng, GgmlType::F16, wide * r);
    let wd = QWeight::from_bytes(&ctx, &raw_d, GgmlType::F16, wide, r).unwrap();
    let wi = QWeight::from_bytes(&ctx, &raw_i, GgmlType::F16, wide, ni).unwrap();
    let wu = QWeight::from_bytes(&ctx, &raw_u, GgmlType::F16, r, wide).unwrap();
    let (cd, ci, cu) = (
        decode(GgmlType::F16, &raw_d),
        decode(GgmlType::F16, &raw_i),
        decode(GgmlType::F16, &raw_u),
    );
    let eps = 1e-6f32;
    for m in [1usize, 3] {
        let (x, tx) = bf16_input(&ctx, &mut rng, m * wide);
        let od = Tensor::zeros(&ctx, &[m * r], DType::BF16).unwrap();
        let oi = Tensor::zeros(&ctx, &[m * ni], DType::BF16).unwrap();
        let inv = Tensor::zeros(&ctx, &[m * g], DType::F32).unwrap();
        let mixed = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_read_f16(
                &ctx,
                p,
                &tx,
                &tn,
                &wd,
                Some(&wi),
                &wu,
                &od,
                &oi,
                &inv,
                &mixed,
                h,
                g,
                eps,
                1.0,
                m,
            )
            .unwrap()
        });
        let (mut e_inv, mut e_down, mut e_inj, mut e_mix) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for row in 0..m {
            let x = &x[row * wide..(row + 1) * wide];
            let inv_c: Vec<f32> = (0..g)
                .map(|s| {
                    let ms = x[s * h..(s + 1) * h].iter().map(|v| v * v).sum::<f32>()
                        / h as f32;
                    1.0 / (ms + eps).sqrt()
                })
                .collect();
            let xn: Vec<f32> =
                (0..wide).map(|i| x[i] * inv_c[i / h] * (1.0 + nw[i])).collect();
            let down: Vec<f32> = (0..r)
                .map(|j| round_bf16(dot(&cd[j * wide..(j + 1) * wide], &xn)))
                .collect();
            let act: Vec<f32> = down
                .iter()
                .map(|&d| {
                    let d = d / g as f32;
                    round_bf16(d / (1.0 + (-d).exp()))
                })
                .collect();
            for c in 0..h {
                let mut mm = 0f32;
                for s in 0..g {
                    let at = s * h + c;
                    let up = round_bf16(dot(&cu[at * r..(at + 1) * r], &act));
                    mm += 1.0 / (1.0 + (-up).exp()) * round_bf16(xn[at]);
                }
                e_mix.push(round_bf16(mm / g as f32));
            }
            e_inj.extend(
                (0..ni).map(|j| round_bf16(dot(&ci[j * wide..(j + 1) * wide], &xn))),
            );
            // The down buffer holds the up kernel's input, the activation.
            e_down.extend(act);
            e_inv.extend(inv_c);
        }
        assert_close(&inv.to_f32().unwrap(), &e_inv, 1e-6, 1e-4);
        assert_close(&od.to_f32().unwrap(), &e_down, 1e-3, 1.6e-2);
        assert_close(&oi.to_f32().unwrap(), &e_inj, 1e-3, 1.6e-2);
        assert_close(&mixed.to_f32().unwrap(), &e_mix, 1e-3, 1.6e-2);
    }
}

/// Ids past their tables stay inside them: an embedding id past the
/// vocabulary reads the last row, and the router's sentinel expert id (a
/// row of NaN probabilities) reads the last expert, in the gathers and the
/// grouped GEMMs alike (no out-of-bounds address, no out-of-bounds count).
#[test]
fn out_of_range_ids_stay_inside_their_tables() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(45);
    let (cols, rows) = (2560usize, 8usize);
    let raw = random_blocks(&mut rng, GgmlType::Bf16, rows * cols);
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, cols, rows).unwrap();
    let ids = [u32::MAX, 8, 7];
    let tid =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[3], DType::U32).unwrap();
    let out = Tensor::zeros(&ctx, &[3, cols], DType::BF16).unwrap();
    run(&ctx, |p| embed_bf16(&ctx, p, &w, &tid, &out, 3).unwrap());
    let last = decode(GgmlType::Bf16, &raw)[7 * cols..].to_vec();
    let got = out.to_f32().unwrap();
    for r in 0..3 {
        assert_eq!(got[r * cols..(r + 1) * cols], last[..], "row {r}");
    }

    let (h, ff, d_cols, experts, used) =
        (2560usize, 640usize, 768usize, 4usize, 10usize);
    let raw_g = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * h);
    let raw_u = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * h);
    let raw_d = random_blocks(&mut rng, GgmlType::Q2K, experts * h * d_cols);
    let wg =
        QWeight::from_bytes(&ctx, &raw_g, GgmlType::Iq2Xxs, h, experts * ff).unwrap();
    let wu =
        QWeight::from_bytes(&ctx, &raw_u, GgmlType::Iq2Xxs, h, experts * ff).unwrap();
    let wd =
        QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q2K, d_cols, experts * h).unwrap();
    let m = 20usize;
    let (_, tx) = bf16_input(&ctx, &mut rng, m * h);
    let (_, tso) = bf16_input(&ctx, &mut rng, m * h);
    let tsg = Tensor::from_f32_as_bf16(&ctx, &vec![0.5; m], &[m]).unwrap();
    let scores = vec![0.1f32; m * used];
    let tsc = Tensor::from_f32(&ctx, &scores, &[m * used]).unwrap();
    let outputs = |sel: &[u32]| -> (Vec<f32>, Vec<f32>) {
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
        let gathered = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let grouped = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, m * used, experts, d_cols, h).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
            p.memory_barrier().unwrap();
            let shared = Some(SharedAdd { out: &tso, gate: &tsg });
            moe_down(
                &ctx, p, &wd, ff, h, &act, &tsel, &tsc, shared, &gathered, m, used,
            )
            .unwrap();
            let shared = SharedAdd { out: &tso, gate: &tsg };
            let grouped_experts =
                if ctx.matrix_units() { moe_grouped } else { moe_grouped_sgemm };
            grouped_experts(
                &ctx, p, &wg, &wu, &wd, ff, h, &tx, &tsel, &tsc, shared, &grouped, &sc,
                None, m, used, experts,
            )
            .unwrap();
        });
        (gathered.to_f32().unwrap(), grouped.to_f32().unwrap())
    };
    // Row 0 entirely the sentinel; the others valid.
    let sel: Vec<u32> = (0..m * used)
        .map(|i| if i < used { u32::MAX } else { (i % experts) as u32 })
        .collect();
    let clamped: Vec<u32> = sel.iter().map(|&e| e.min(experts as u32 - 1)).collect();
    let (a, b) = outputs(&sel);
    let (ca, cb) = outputs(&clamped);
    assert_eq!(a, ca, "gathers");
    assert_eq!(b, cb, "grouped");
}

/// MXFP4 against ggml's values: `kvalues_mxfp4` (twice the E2M1 values)
/// times `ggml_e8m0_to_fp32_half(e)` = 2^(e - 128), every code in both
/// nibbles at exponents from subnormal scales to 2^124. The CPU decoder
/// exactly, and the expert down kernel column by column (bfloat16 output,
/// subnormal results flushed).
#[test]
fn mxfp4_matches_ggml_values() {
    // ggml-common.h's kvalues_mxfp4.
    const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    // (e, ggml_e8m0_to_fp32_half(e)).
    let scales: [(u8, f32); 8] = [
        (128, 1.0),
        (125, 0.125),
        (129, 2.0),
        (140, 4096.0),
        (2, 1.175_494_4e-38),
        (1, 5.877_472e-39),
        (0, 2.938_736e-39),
        (252, 2.126_764_8e37),
    ];
    // Byte j holds code j (low nibble, value j) and code 15 - j (high
    // nibble, value j + 16).
    let block = |e: u8| -> Vec<u8> {
        let mut b = vec![e];
        b.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        b
    };
    let golden = |d: f32| -> Vec<f32> {
        (0..32)
            .map(|i| f32::from(KVALUES[if i < 16 { i } else { 31 - i }]) * d)
            .collect()
    };
    for &(e, d) in &scales {
        assert_eq!(decode(GgmlType::Mxfp4, &block(e)), golden(d), "e {e}");
    }
    // 64 rows of two blocks: row r's first is golden block r % 8, its
    // second zeros; one expert, one slot, a one-hot activation per column.
    let ctx = ctx();
    let (h, ff) = (64usize, 64usize);
    let mut raw = Vec::new();
    for r in 0..h {
        raw.extend(block(scales[r % 8].0));
        raw.extend(vec![128u8].into_iter().chain([0u8; 16]));
    }
    let wd = QWeight::from_bytes(&ctx, &raw, GgmlType::Mxfp4, ff, h).unwrap();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[0u32]), &[1], DType::U32)
            .unwrap();
    let tsc = Tensor::from_f32(&ctx, &[1.0], &[1]).unwrap();
    let acts: Vec<Tensor> = (0..32)
        .map(|c| {
            let v: Vec<f32> = (0..ff).map(|i| if i == c { 1.0 } else { 0.0 }).collect();
            Tensor::from_f32_as_bf16(&ctx, &v, &[ff]).unwrap()
        })
        .collect();
    let outs: Vec<Tensor> =
        (0..32).map(|_| Tensor::zeros(&ctx, &[h], DType::BF16).unwrap()).collect();
    run(&ctx, |p| {
        for (act, out) in acts.iter().zip(&outs) {
            moe_down(&ctx, p, &wd, ff, h, act, &tsel, &tsc, None, out, 1, 1).unwrap();
        }
    });
    for (c, out) in outs.iter().enumerate() {
        let got = out.to_f32().unwrap();
        for r in 0..h {
            let (e, d) = scales[r % 8];
            let want = bf16::from_f32(golden(d)[c]).to_f32();
            // The GPU's float arithmetic flushes subnormal results to zero.
            let flushed = want.abs() < f32::MIN_POSITIVE && got[r] == 0.0;
            assert!(
                got[r] == want || flushed,
                "e {e}, column {c}: {} for {want}",
                got[r]
            );
        }
    }
}

/// Best wall time of five passes of `repeat` encodings of `f(pass, r)`.
fn best_pass(
    ctx: &MetalContext,
    repeat: usize,
    f: impl Fn(&ComputePass<'_>, usize),
) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let pass = ctx.begin().unwrap();
        for r in 0..repeat {
            f(&pass, r);
        }
        let t = std::time::Instant::now();
        pass.commit_wait().unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best / repeat as f64
}

fn timing_repeat() -> usize {
    std::env::var("LILY_QG_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

/// The GEMVs of the Qwen3.8 Q2 file at its shapes and the verify pass's row
/// counts: best of five passes of `LILY_QG_REPEAT` dispatches each over four
/// weight copies (one for the LM head).
#[test]
#[ignore = "timing only"]
fn gemv_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(77);
    let repeat = timing_repeat();
    let shapes = [
        ("gdn qkv Q8_0 10240x2560", GgmlType::Q8_0, 2560, 10240),
        ("gdn z Q8_0 6144x2560", GgmlType::Q8_0, 2560, 6144),
        ("gdn out Q8_0 2560x6144", GgmlType::Q8_0, 6144, 2560),
        ("attn q Q8_0 12288x2560", GgmlType::Q8_0, 2560, 12288),
        ("shexp gu Q8_0 1280x2560", GgmlType::Q8_0, 2560, 1280),
        ("shexp down Q8_0 2560x640", GgmlType::Q8_0, 640, 2560),
        ("router BF16 512x2560", GgmlType::Bf16, 2560, 512),
        ("head Q8_0 248320x2560", GgmlType::Q8_0, 2560, 248320),
    ];
    for (label, ty, cols, rows) in shapes {
        let copies = if rows > 100_000 { 1 } else { 4 };
        let ws: Vec<QWeight> = (0..copies)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        for m in 1..=3usize {
            let (_, x) = bf16_input(&ctx, &mut rng, m * cols);
            let y = Tensor::zeros(&ctx, &[m * rows], DType::BF16).unwrap();
            let per = best_pass(&ctx, repeat, |p, r| {
                gemv(&ctx, p, &ws[r % copies], &x, &y, m).unwrap()
            });
            let bytes = ws[0].row_bytes * rows;
            println!(
                "{label:26} m={m} {:8.1} us  {:6.1} GB/s",
                per * 1e6,
                bytes as f64 / per / 1e9
            );
        }
    }
}

/// The routed experts' gathers at the model's shapes (10 of 512 experts,
/// IQ2_XXS gate/up 640 x 2560, Q2_K down 2560 x 768): one row, and three
/// rows sharing `LILY_QG_SHARED` (default 4) experts of each later row with
/// the row before it, as a verify pass's consecutive tokens do. Per layer.
#[test]
#[ignore = "timing only"]
fn moe_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(78);
    let repeat = timing_repeat();
    let shared_n: usize =
        std::env::var("LILY_QG_SHARED").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let (experts, h, ff, d_cols, used) =
        (64usize, 2560usize, 640usize, 768usize, 10usize);
    let mk = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let layers: Vec<(QWeight, QWeight, QWeight)> = (0..4)
        .map(|_| {
            (
                mk(&mut rng, GgmlType::Iq2Xxs, h, experts * ff),
                mk(&mut rng, GgmlType::Iq2Xxs, h, experts * ff),
                mk(&mut rng, GgmlType::Q2K, d_cols, experts * h),
            )
        })
        .collect();
    for m in [1usize, 2, 3] {
        // Row i's experts: shared_n of row i - 1's, the rest new.
        let mut sel: Vec<u32> = Vec::new();
        let mut next = 0u32;
        for i in 0..m {
            for s in 0..used {
                if i > 0 && s < shared_n {
                    sel.push(sel[(i - 1) * used + used - 1 - s]);
                } else {
                    sel.push(next % experts as u32);
                    next += 1;
                }
            }
        }
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let scores: Vec<f32> = (0..m * used).map(|_| rng.gen_range(0.0..0.5)).collect();
        let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
        let (_, x) = bf16_input(&ctx, &mut rng, m * h);
        let (_, so) = bf16_input(&ctx, &mut rng, m * h);
        let tsg = Tensor::from_f32(&ctx, &vec![0.5f32; m], &[m]).unwrap();
        let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let gu = best_pass(&ctx, repeat, |p, r| {
            let (g, u, _) = &layers[r % 4];
            moe_gate_up(&ctx, p, g, u, ff, &x, &tsel, &act, m, used).unwrap();
        });
        let down = best_pass(&ctx, repeat, |p, r| {
            let (_, _, d) = &layers[r % 4];
            let shared = Some(SharedAdd { out: &so, gate: &tsg });
            moe_down(&ctx, p, d, ff, h, &act, &tsel, &tsc, shared, &out, m, used)
                .unwrap();
        });
        println!(
            "m={m} shared {shared_n}: gate/up {:7.1} us  down {:7.1} us",
            gu * 1e6,
            down * 1e6
        );
    }
}

/// The expert kernels' error against the CPU (f64 dots) at the model's
/// shapes: RMS and max of the bfloat activations and outputs, relative to
/// their RMS (`LILY_QG_MOE=old` for the one-row kernels).
#[test]
#[ignore = "accuracy report"]
fn moe_accuracy() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(79);
    let (h, ff, d_cols, experts, used) =
        (2560usize, 640usize, 768usize, 24usize, 10usize);
    let raw_g = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * h);
    let raw_u = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * h);
    let raw_d = random_blocks(&mut rng, GgmlType::Q2K, experts * h * d_cols);
    let wg =
        QWeight::from_bytes(&ctx, &raw_g, GgmlType::Iq2Xxs, h, experts * ff).unwrap();
    let wu =
        QWeight::from_bytes(&ctx, &raw_u, GgmlType::Iq2Xxs, h, experts * ff).unwrap();
    let wd =
        QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q2K, d_cols, experts * h).unwrap();
    let (cg, cu, cd) = (
        decode(GgmlType::Iq2Xxs, &raw_g),
        decode(GgmlType::Iq2Xxs, &raw_u),
        decode(GgmlType::Q2K, &raw_d),
    );
    let rel = |got: &[f32], want: &[f32]| {
        let n = want.len() as f64;
        let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n).sqrt();
        let d: Vec<f64> =
            got.iter().zip(want).map(|(a, b)| f64::from(*a - *b).abs()).collect();
        let e = (d.iter().map(|v| v * v).sum::<f64>() / d.len() as f64).sqrt();
        (e / rms, d.iter().cloned().fold(0.0, f64::max) / rms)
    };
    for m in [1usize, 3] {
        let (x, tx) = bf16_input(&ctx, &mut rng, m * h);
        let sel: Vec<u32> =
            (0..m * used).map(|k| ((k * 7 + k / used) % experts) as u32).collect();
        let scores: Vec<f32> = (0..m * used).map(|_| rng.gen_range(0.0..0.3)).collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
        let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
            p.memory_barrier().unwrap();
            moe_down(&ctx, p, &wd, ff, h, &act, &tsel, &tsc, None, &out, m, used)
                .unwrap();
        });
        // The down stage against the CPU on the GPU's own activations.
        let gact = act.to_f32().unwrap();
        let (eact, _) =
            cpu_moe(&cg, &cu, &cd, d_cols, &x, &sel, &scores, None, (m, used, ff, h));
        let mut eout = vec![0f32; m * h];
        for i in 0..m {
            for r in 0..h {
                let mut c = 0f64;
                for s in 0..used {
                    let slot = i * used + s;
                    let row = (sel[slot] as usize * h + r) * d_cols;
                    let v = dot(&cd[row..row + ff], &gact[slot * ff..(slot + 1) * ff]);
                    c += f64::from(scores[slot]) * f64::from(v);
                }
                eout[i * h + r] = c as f32;
            }
        }
        let (ar, am) = rel(&gact, &eact);
        let (or, om) = rel(&out.to_f32().unwrap(), &eout);
        println!(
            "m={m}: act rms {ar:.3e} max {am:.3e} | out rms {or:.3e} max {om:.3e}"
        );
    }
}

/// A GEMV row is the same bits at every row count: row i of an m-row GEMV
/// equals the one-row GEMV of row i (a verify pass's rows then compute as
/// a decode step's would, whatever the pass's size).
#[test]
fn gemv_rows_equal_the_one_row_gemv() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(83);
    for (ty, k, n) in [
        (GgmlType::Q8_0, 2560usize, 520usize),
        (GgmlType::Q8_0, 6144, 64),
        (GgmlType::Bf16, 2560, 48),
        (GgmlType::F16, 320, 96),
        // One block a row, a hidden-wide projection, and few long rows, whose
        // threadgroup splits each row between its subgroups.
        (GgmlType::Iq4Xs, 256, 96),
        (GgmlType::Iq4Xs, 2048, 520),
        (GgmlType::Iq4Xs, 8192, 37),
    ] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let (_, x) = bf16_input(&ctx, &mut rng, 4 * k);
        for out in [DType::BF16, DType::F32] {
            let one: Vec<Vec<f32>> = (0..4)
                .map(|i| {
                    let xi = x.view(i * k, &[k]).unwrap();
                    let y = Tensor::zeros(&ctx, &[n], out).unwrap();
                    run(&ctx, |p| gemv(&ctx, p, &w, &xi, &y, 1).unwrap());
                    y.to_f32().unwrap()
                })
                .collect();
            for m in 2..=4usize {
                let y = Tensor::zeros(&ctx, &[m * n], out).unwrap();
                run(&ctx, |p| gemv(&ctx, p, &w, &x, &y, m).unwrap());
                let got = y.to_f32().unwrap();
                for i in 0..m {
                    let bad = (0..n)
                        .filter(|&r| got[i * n + r].to_bits() != one[i][r].to_bits())
                        .count();
                    assert_eq!(
                        bad, 0,
                        "{ty:?} {out:?} m {m} row {i}: {bad} of {n} differ"
                    );
                }
            }
        }
    }
}

/// The fused hyper-connection read and the routed experts give each row the
/// same bits at every row count (row i of an m-row call against a one-row
/// call of row i): verify passes of any size compute rows alike.
#[test]
fn hc_read_and_experts_rows_equal_one_row_calls() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(84);
    let bits = |t: &Tensor| {
        t.to_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    // Hyper-connection read.
    let (h, g, r, ni) = (2560usize, 4usize, 320usize, 4usize);
    let wide = g * h;
    let nw: Vec<f32> =
        (0..wide).map(|_| round_bf16(rng.gen_range(-0.3..0.3))).collect();
    let tn = Tensor::from_f32_as_bf16(&ctx, &nw, &[wide]).unwrap();
    let mk = |rng: &mut StdRng, cols, rows| {
        let raw = random_blocks(rng, GgmlType::F16, rows * cols);
        QWeight::from_bytes(&ctx, &raw, GgmlType::F16, cols, rows).unwrap()
    };
    let (wd, wi, wu) =
        (mk(&mut rng, wide, r), mk(&mut rng, wide, ni), mk(&mut rng, r, wide));
    let (_, tx) = bf16_input(&ctx, &mut rng, 4 * wide);
    let hc = |m: usize, x: &Tensor| {
        let od = Tensor::zeros(&ctx, &[m * r], DType::BF16).unwrap();
        let oi = Tensor::zeros(&ctx, &[m * ni], DType::BF16).unwrap();
        let inv = Tensor::zeros(&ctx, &[m * g], DType::F32).unwrap();
        let mixed = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_read_f16(
                &ctx,
                p,
                x,
                &tn,
                &wd,
                Some(&wi),
                &wu,
                &od,
                &oi,
                &inv,
                &mixed,
                h,
                g,
                1e-6,
                1.0,
                m,
            )
            .unwrap()
        });
        (bits(&od), bits(&oi), bits(&mixed), bits(&inv))
    };
    let ones: Vec<_> =
        (0..4).map(|i| hc(1, &tx.view(i * wide, &[wide]).unwrap())).collect();
    for m in 2..=4usize {
        let (od, oi, mixed, inv) = hc(m, &tx);
        for i in 0..m {
            assert_eq!(
                inv[i * g..(i + 1) * g],
                ones[i].3[..],
                "hc inv_rms m {m} row {i}"
            );
            assert_eq!(od[i * r..(i + 1) * r], ones[i].0[..], "hc down m {m} row {i}");
            assert_eq!(
                oi[i * ni..(i + 1) * ni],
                ones[i].1[..],
                "hc inject m {m} row {i}"
            );
            assert_eq!(
                mixed[i * h..(i + 1) * h],
                ones[i].2[..],
                "hc mixed m {m} row {i}"
            );
        }
    }
    // Routed experts: many inputs, each row at every place of a two- to
    // four-row call (a slot's dot is rounded to bfloat before it is combined, which
    // hides most f32 differences: a position-dependent sum shows only now
    // and then, so the test needs volume).
    let (ff, d_cols, experts, used) = (640usize, 768usize, 12usize, 10usize);
    let q = |rng: &mut StdRng, ty, cols, rows| {
        let raw = random_blocks(rng, ty, rows * cols);
        QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
    };
    let wg = q(&mut rng, GgmlType::Iq2Xxs, h, experts * ff);
    let wup = q(&mut rng, GgmlType::Iq2Xxs, h, experts * ff);
    let wdn = q(&mut rng, GgmlType::Q2K, d_cols, experts * h);
    let t_u32 = |v: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
            .unwrap()
    };
    let moe =
        |m: usize, x: &[f32], so: &[f32], sel: &[u32], scores: &[f32], sg: &[f32]| {
            let xv = Tensor::from_f32_as_bf16(&ctx, x, &[m * h]).unwrap();
            let sov = Tensor::from_f32_as_bf16(&ctx, so, &[m * h]).unwrap();
            let (tsel, tsc) =
                (t_u32(sel), Tensor::from_f32(&ctx, scores, &[m * used]).unwrap());
            let tsg = Tensor::from_f32(&ctx, sg, &[m]).unwrap();
            let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &wg, &wup, ff, &xv, &tsel, &act, m, used).unwrap();
                p.memory_barrier().unwrap();
                let shared = Some(SharedAdd { out: &sov, gate: &tsg });
                moe_down(
                    &ctx, p, &wdn, ff, h, &act, &tsel, &tsc, shared, &out, m, used,
                )
                .unwrap();
            });
            (bits(&act), bits(&out))
        };
    let rows = |rng: &mut StdRng, n: usize| -> Vec<f32> {
        (0..n).map(|_| bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32()).collect()
    };
    for trial in 0..16 {
        let (x, so) = (rows(&mut rng, 4 * h), rows(&mut rng, 4 * h));
        let sel: Vec<u32> =
            (0..4 * used).map(|_| rng.gen_range(0..experts as u32)).collect();
        let scores: Vec<f32> = (0..4 * used).map(|_| rng.gen_range(0.0..0.3)).collect();
        let sg: Vec<f32> = (0..4).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let row = |i: usize| {
            (
                &x[i * h..(i + 1) * h],
                &so[i * h..(i + 1) * h],
                &sel[i * used..(i + 1) * used],
                &scores[i * used..(i + 1) * used],
                sg[i],
            )
        };
        let ones: Vec<_> = (0..4)
            .map(|i| {
                let (xi, si, ei, ci, gi) = row(i);
                moe(1, xi, si, ei, ci, &[gi])
            })
            .collect();
        for m in 2..=4usize {
            for shift in 0..m {
                // Row i of the call is input (i + shift) % m.
                let order: Vec<usize> = (0..m).map(|i| (i + shift) % m).collect();
                let cat = |f: &dyn Fn(usize) -> Vec<f32>| {
                    order.iter().flat_map(|&k| f(k)).collect::<Vec<f32>>()
                };
                let xs = cat(&|k| row(k).0.to_vec());
                let sos = cat(&|k| row(k).1.to_vec());
                let sels: Vec<u32> =
                    order.iter().flat_map(|&k| row(k).2.to_vec()).collect();
                let scs = cat(&|k| row(k).3.to_vec());
                let sgs = cat(&|k| vec![row(k).4]);
                let (act, out) = moe(m, &xs, &sos, &sels, &scs, &sgs);
                for (i, &k) in order.iter().enumerate() {
                    assert_eq!(
                        act[i * used * ff..(i + 1) * used * ff],
                        ones[k].0[..],
                        "trial {trial}: expert act m {m} input {k} at row {i}"
                    );
                    assert_eq!(
                        out[i * h..(i + 1) * h],
                        ones[k].1[..],
                        "trial {trial}: expert out m {m} input {k} at row {i}"
                    );
                }
            }
        }
    }
}

/// The narrow embedding gather: ids below `low` read their rows, ids from
/// `spec` on read the rows after them, an id between (or past the table)
/// reads zeros.
#[test]
fn narrow_embedding_reads_its_rows_and_zeros_between() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(85);
    let (h, low, spec, vocab) = (64usize, 10usize, 30usize, 36usize);
    let n = low + (vocab - spec);
    let raw = random_blocks(&mut rng, GgmlType::Bf16, n * h);
    let table = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, h, n).unwrap();
    let cw = decode(GgmlType::Bf16, &raw);
    let ids: Vec<u32> = vec![0, 9, 10, 29, 30, 35, 36, 5];
    let tids =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ids), &[ids.len()], DType::U32)
            .unwrap();
    let out = Tensor::zeros(&ctx, &[ids.len() * h], DType::BF16).unwrap();
    run(&ctx, |p| {
        embed_narrow_bf16(&ctx, p, &table, low, spec, &tids, &out, ids.len()).unwrap()
    });
    let got = out.to_f32().unwrap();
    for (r, &id) in ids.iter().enumerate() {
        let id = id as usize;
        let row = if id < low {
            Some(id)
        } else if id >= spec && id < vocab {
            Some(low + id - spec)
        } else {
            None
        };
        let want: Vec<f32> = match row {
            Some(k) => cw[k * h..(k + 1) * h].to_vec(),
            None => vec![0.0; h],
        };
        assert_eq!(got[r * h..(r + 1) * h], want[..], "id {id}");
    }
}

/// The draft pass's draws: a draw equal to the next input takes that
/// input's staged row (also when the narrow table lacks it), any other
/// draw (the last row's always) its narrow row or zeros.
#[test]
fn draws_take_the_next_inputs_staged_row_or_their_narrow_row() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(87);
    let (h, low, spec, vocab) = (64usize, 10usize, 30usize, 36usize);
    let n = low + (vocab - spec);
    let raw = random_blocks(&mut rng, GgmlType::Bf16, n * h);
    let table = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, h, n).unwrap();
    let cw = decode(GgmlType::Bf16, &raw);
    let inputs: Vec<u32> = vec![3, 20, 31, 7];
    let draws: Vec<u32> = vec![20, 31, 8, 21];
    let m = inputs.len();
    let staged_rows: Vec<f32> =
        (0..m * h).map(|_| bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32()).collect();
    let staged = Tensor::from_f32_as_bf16(&ctx, &staged_rows, &[m, h]).unwrap();
    let u32s = |v: &[u32]| {
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(v), &[v.len()], DType::U32)
            .unwrap()
    };
    let (tdraws, tinputs) = (u32s(&draws), u32s(&inputs));
    let out = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    run(&ctx, |p| {
        embed_draws_bf16(
            &ctx, p, &table, low, spec, &tdraws, &tinputs, &staged, &out, m,
        )
        .unwrap()
    });
    let got = out.to_f32().unwrap();
    let narrow = |id: usize| match id {
        _ if id < low => cw[id * h..(id + 1) * h].to_vec(),
        _ if id >= spec && id < vocab => {
            cw[(low + id - spec) * h..(low + id - spec + 1) * h].to_vec()
        }
        _ => vec![0.0; h],
    };
    // Rows 0 and 1 are accepted drafts (20 is outside the narrow rows);
    // row 2 is not; row 3 is the last.
    let want = [
        staged_rows[h..2 * h].to_vec(),
        staged_rows[2 * h..3 * h].to_vec(),
        narrow(8),
        narrow(21),
    ];
    for (r, w) in want.iter().enumerate() {
        assert_eq!(got[r * h..(r + 1) * h], w[..], "row {r}");
    }
}

/// The packed down kernel (`m <= 4`, 640 activations) gives a row the same
/// bits wherever it sits in a call, for every down type it takes (the Q2
/// file's Q2_K, the draft head's MXFP4, Q8_0) and for slot counts that end
/// a row's last round with one, two or three slots: each row of an m-row
/// call against the one-row call of that row, eight inputs each.
#[test]
fn packed_down_rows_equal_one_row_calls_for_every_tail_and_type() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(86);
    let (h, ff, experts) = (2560usize, 640usize, 12usize);
    let bits = |t: &Tensor| {
        t.to_f32().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    for (dty, d_cols) in
        [(GgmlType::Q2K, 768usize), (GgmlType::Mxfp4, 640), (GgmlType::Q8_0, 640)]
    {
        let raw = random_blocks(&mut rng, dty, experts * h * d_cols);
        let wd = QWeight::from_bytes(&ctx, &raw, dty, d_cols, experts * h).unwrap();
        for used in [1usize, 2, 3, 5, 10] {
            for _ in 0..8 {
                let act: Vec<f32> = (0..4 * used * ff)
                    .map(|_| bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32())
                    .collect();
                let so: Vec<f32> = (0..4 * h)
                    .map(|_| bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32())
                    .collect();
                let sel: Vec<u32> =
                    (0..4 * used).map(|_| rng.gen_range(0..experts as u32)).collect();
                let scores: Vec<f32> =
                    (0..4 * used).map(|_| rng.gen_range(0.0..0.3)).collect();
                let sg: Vec<f32> = (0..4).map(|_| rng.gen_range(-2.0..2.0)).collect();
                let down = |rows: &[usize]| {
                    let m = rows.len();
                    let pick = |v: &[f32], w: usize| -> Vec<f32> {
                        rows.iter()
                            .flat_map(|&k| v[k * w..(k + 1) * w].to_vec())
                            .collect()
                    };
                    let sel_m: Vec<u32> = rows
                        .iter()
                        .flat_map(|&k| sel[k * used..(k + 1) * used].to_vec())
                        .collect();
                    let tact = Tensor::from_f32_as_bf16(
                        &ctx,
                        &pick(&act, used * ff),
                        &[m * used * ff],
                    )
                    .unwrap();
                    let tso = Tensor::from_f32_as_bf16(&ctx, &pick(&so, h), &[m * h])
                        .unwrap();
                    let tsel = Tensor::from_bytes(
                        &ctx,
                        bytemuck::cast_slice(&sel_m),
                        &[m * used],
                        DType::U32,
                    )
                    .unwrap();
                    let tsc = Tensor::from_f32(&ctx, &pick(&scores, used), &[m * used])
                        .unwrap();
                    let tsg = Tensor::from_f32(&ctx, &pick(&sg, 1), &[m]).unwrap();
                    let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
                    run(&ctx, |p| {
                        let shared = Some(SharedAdd { out: &tso, gate: &tsg });
                        moe_down(
                            &ctx, p, &wd, ff, h, &tact, &tsel, &tsc, shared, &out, m,
                            used,
                        )
                        .unwrap();
                    });
                    bits(&out)
                };
                let ones: Vec<Vec<u32>> = (0..4).map(|k| down(&[k])).collect();
                for m in 1..=4usize {
                    for shift in 0..m {
                        let rows: Vec<usize> =
                            (0..m).map(|i| (i + shift) % m).collect();
                        let out = down(&rows);
                        for (i, &k) in rows.iter().enumerate() {
                            assert_eq!(
                                out[i * h..(i + 1) * h],
                                ones[k][..],
                                "{dty:?} used {used} m {m}: input {k} at row {i}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Every Qwen4-35B-A3B tier quant type across GEMV (`Q5_K`, `Q6_K`, `IQ4_NL`,
/// `IQ4_XS`), dequant (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `Q5_1`),
/// quantized embeddings (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_NL`), MoE
/// gate/up (all 13 types,
/// both paired `K=512` and single `K=256`), and MoE down (all 13 types, both
/// Qwen4 `F=512` `down2` packed and `F=256` generic, even & odd `used`,
/// `m = 1..=4`) matches the CPU reference.
#[test]
fn qwen4_tier_types_gemv_dequant_embed_and_moe_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4035);

    // 1. New GEMV types (m = 1, 2, 4).
    for ty in [GgmlType::Q5K, GgmlType::Q6K, GgmlType::Iq4Nl, GgmlType::Iq4Xs] {
        let (rows, cols) = (37usize, 256usize);
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let cw = decode(ty, &raw);
        let qw = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        for m in [1usize, 2, 4] {
            let (xv, tx) = bf16_input(&ctx, &mut rng, m * cols);
            let ty_out = Tensor::zeros(&ctx, &[m * rows], DType::F32).unwrap();
            run(&ctx, |p| gemv(&ctx, p, &qw, &tx, &ty_out, m).unwrap());
            let got = ty_out.to_f32().unwrap();
            let mut want = vec![0.0f32; m * rows];
            for i in 0..m {
                for r in 0..rows {
                    want[i * rows + r] =
                        (0..cols).map(|c| cw[r * cols + c] * xv[i * cols + c]).sum();
                }
            }
            assert_close(&got, &want, 1e-3, 1e-4);
        }
    }

    // 2. New dequant types (bit-exact BF16 round-trip against CPU dequantize).
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Q5_1,
    ] {
        let (rows, cols) = (7usize, 256usize);
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let cw = decode(ty, &raw);
        let qw = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let out = Tensor::zeros(&ctx, &[rows * cols], DType::BF16).unwrap();
        run(&ctx, |p| dequant_bf16(&ctx, p, &qw, &out).unwrap());
        let got: Vec<u16> = out
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| bf16::from_f32(*v).to_bits())
            .collect();
        let want: Vec<u16> = cw.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        assert_eq!(got, want, "dequant {ty:?}");
    }

    // 3. Quantized embeddings: full, narrow, and verify draws.
    for ty in
        [GgmlType::Q8_0, GgmlType::Q6K, GgmlType::Q5K, GgmlType::Q4K, GgmlType::Iq4Nl]
    {
        let (h, low, spec, vocab) = (256usize, 6usize, 18usize, 22usize);
        let n = low + (vocab - spec);
        let raw = random_blocks(&mut rng, ty, n * h);
        let cw: Vec<u16> =
            decode(ty, &raw).iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let table = QWeight::from_bytes(&ctx, &raw, ty, h, n).unwrap();
        let ids: Vec<u32> = vec![0, 5, 6, 17, 18, 21, 99];
        let tids = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&ids),
            &[ids.len()],
            DType::U32,
        )
        .unwrap();

        // Full embed (clamps out-of-range id to n - 1).
        let out = Tensor::zeros(&ctx, &[ids.len() * h], DType::BF16).unwrap();
        run(&ctx, |p| embed_bf16(&ctx, p, &table, &tids, &out, ids.len()).unwrap());
        let got: Vec<u16> = out
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| bf16::from_f32(*v).to_bits())
            .collect();
        for (r, &id) in ids.iter().enumerate() {
            let row = (id as usize).min(n - 1);
            assert_eq!(
                got[r * h..(r + 1) * h],
                cw[row * h..(row + 1) * h],
                "embed {ty:?} row {r}"
            );
        }

        // Narrow embed (zeros between low and spec, and past vocab).
        let out_n = Tensor::zeros(&ctx, &[ids.len() * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            embed_narrow_bf16(&ctx, p, &table, low, spec, &tids, &out_n, ids.len())
                .unwrap()
        });
        let got_n: Vec<u16> = out_n
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| bf16::from_f32(*v).to_bits())
            .collect();
        let narrow = |id: usize| -> Vec<u16> {
            if id < low {
                cw[id * h..(id + 1) * h].to_vec()
            } else if id >= spec && id < vocab {
                cw[(low + id - spec) * h..(low + id - spec + 1) * h].to_vec()
            } else {
                vec![0u16; h]
            }
        };
        for (r, &id) in ids.iter().enumerate() {
            assert_eq!(
                got_n[r * h..(r + 1) * h],
                narrow(id as usize)[..],
                "embed_narrow {ty:?} id {id}"
            );
        }

        // Verify draws: accepted draft copies staged row, others read narrow table.
        let inputs: Vec<u32> = vec![1, 12, 19, 4];
        let draws: Vec<u32> = vec![12, 19, 3, 12];
        let m = inputs.len();
        let (staged_f, staged) = bf16_input(&ctx, &mut rng, m * h);
        let staged_u16: Vec<u16> =
            staged_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let tdraws =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&draws), &[m], DType::U32)
                .unwrap();
        let tinputs =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&inputs), &[m], DType::U32)
                .unwrap();
        let out_d = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            embed_draws_bf16(
                &ctx, p, &table, low, spec, &tdraws, &tinputs, &staged, &out_d, m,
            )
            .unwrap()
        });
        let got_d: Vec<u16> = out_d
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| bf16::from_f32(*v).to_bits())
            .collect();
        assert_eq!(got_d[0..h], staged_u16[h..2 * h], "draws {ty:?} row 0");
        assert_eq!(got_d[h..2 * h], staged_u16[2 * h..3 * h], "draws {ty:?} row 1");
        assert_eq!(got_d[2 * h..3 * h], narrow(3)[..], "draws {ty:?} row 2");
        assert_eq!(got_d[3 * h..4 * h], narrow(12)[..], "draws {ty:?} row 3");
    }

    // 4. All 13 gate/up expert types (paired K=512 and single K=256).
    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q6K,
        GgmlType::Q5K,
        GgmlType::Q4K,
        GgmlType::Iq4Xs,
        GgmlType::Iq4Nl,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq2S,
        GgmlType::Iq2Xs,
        GgmlType::Iq2Xxs,
        GgmlType::Iq1M,
        GgmlType::Iq1S,
        GgmlType::Bf16,
    ] {
        for k in [256usize, 512] {
            let (experts, ff, m, used) = (4usize, 32usize, 2usize, 3usize);
            let raw_g = random_blocks(&mut rng, ty, experts * ff * k);
            let raw_u = random_blocks(&mut rng, ty, experts * ff * k);
            let cg = decode(ty, &raw_g);
            let cu = decode(ty, &raw_u);
            let wg = QWeight::from_bytes(&ctx, &raw_g, ty, k, experts * ff).unwrap();
            let wu = QWeight::from_bytes(&ctx, &raw_u, ty, k, experts * ff).unwrap();
            let (xv, tx) = bf16_input(&ctx, &mut rng, m * k);
            let sel: Vec<u32> = (0..m * used).map(|s| (s % experts) as u32).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[m * used],
                DType::U32,
            )
            .unwrap();
            let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act, m, used).unwrap()
            });
            let got = act.to_f32().unwrap();
            let mut want = vec![0.0f32; m * used * ff];
            for slot in 0..m * used {
                let i = slot / used;
                let e = sel[slot] as usize;
                for r in 0..ff {
                    let row = (e * ff + r) * k;
                    let g: f32 = (0..k).map(|c| cg[row + c] * xv[i * k + c]).sum();
                    let u: f32 = (0..k).map(|c| cu[row + c] * xv[i * k + c]).sum();
                    let g = bf16::from_f32(g).to_f32();
                    let u = bf16::from_f32(u).to_f32();
                    let sv = g / (1.0 + (-g).exp());
                    want[slot * ff + r] = bf16::from_f32(sv * u).to_f32();
                }
            }
            assert_close(&got, &want, 2e-2, 2e-3);
        }
    }

    // 5. All 13 down expert types: Qwen4 F=512 (down2 packed) and F=256 (generic).
    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q6K,
        GgmlType::Q5K,
        GgmlType::Q4K,
        GgmlType::Q2K,
        GgmlType::Iq4Xs,
        GgmlType::Iq4Nl,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq2S,
        GgmlType::Iq2Xs,
        GgmlType::Iq2Xxs,
        GgmlType::Mxfp4,
        GgmlType::Bf16,
    ] {
        for (ff, used, m) in [(512usize, 8usize, 2usize), (512, 3, 3), (256, 3, 2)] {
            let (experts, h) = (8usize, 64usize);
            let raw = random_blocks(&mut rng, ty, experts * h * ff);
            let cd = decode(ty, &raw);
            let wd = QWeight::from_bytes(&ctx, &raw, ty, ff, experts * h).unwrap();
            let (act_v, tact) = bf16_input(&ctx, &mut rng, m * used * ff);
            let (sh_v, tsh) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> =
                (0..m * used).map(|s| ((s * 3 + 1) % experts) as u32).collect();
            let scores: Vec<f32> =
                (0..m * used).map(|_| rng.gen_range(0.05..0.3)).collect();
            let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.5..1.5)).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[m * used],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[m * used]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_down(
                    &ctx,
                    p,
                    &wd,
                    ff,
                    h,
                    &tact,
                    &tsel,
                    &tsc,
                    Some(SharedAdd { out: &tsh, gate: &tsg }),
                    &out,
                    m,
                    used,
                )
                .unwrap()
            });
            let got = out.to_f32().unwrap();
            let mut want = vec![0.0f32; m * h];
            for i in 0..m {
                let gate = 1.0 / (1.0 + (-sg[i]).exp());
                for r in 0..h {
                    let mut c = 0.0f32;
                    for s in 0..used {
                        let slot = i * used + s;
                        let e = sel[slot] as usize;
                        let row = (e * h + r) * ff;
                        let dot: f32 =
                            (0..ff).map(|j| cd[row + j] * act_v[slot * ff + j]).sum();
                        c += scores[slot] * bf16::from_f32(dot).to_f32();
                    }
                    c += gate * sh_v[i * h + r];
                    want[i * h + r] = bf16::from_f32(c).to_f32();
                }
            }
            assert_close(&got, &want, 2e-2, 2e-3);
        }
    }
}

/// On GPUs with matrix units (M5), grouped MoE prefill (`moe_grouped`) agrees
/// with the decode gathers across every new Qwen4-35B-A3B tier type in both
/// 64-row and 128-row tiles.
#[test]
fn qwen4_grouped_experts_match_gathers_for_all_tier_types() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4036);
    let (k, ff, h, experts, used) = (256usize, 512usize, 128usize, 4usize, 2usize);
    for (gu_ty, down_ty) in [
        (GgmlType::Iq1M, GgmlType::Iq2Xxs),
        (GgmlType::Iq4Nl, GgmlType::Iq4Nl),
        (GgmlType::Q6K, GgmlType::Q6K),
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q5K, GgmlType::Q4K),
        (GgmlType::Iq4Xs, GgmlType::Iq3Xxs),
        (GgmlType::Iq2S, GgmlType::Iq2Xs),
        (GgmlType::Iq1S, GgmlType::Mxfp4),
        (GgmlType::Bf16, GgmlType::Bf16),
    ] {
        assert!(moe_grouped_supports(gu_ty, down_ty));
        let raw_g = random_blocks(&mut rng, gu_ty, experts * ff * k);
        let raw_u = random_blocks(&mut rng, gu_ty, experts * ff * k);
        let raw_d = random_blocks(&mut rng, down_ty, experts * h * ff);
        let wg = QWeight::from_bytes(&ctx, &raw_g, gu_ty, k, experts * ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, gu_ty, k, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, down_ty, ff, experts * h).unwrap();

        // Test both r64 (m=16, pairs=32 < 48*4) and r128 (m=200, pairs=400 ->
        // 100 pairs/expert >= 97 so all four r128 subgroups produce output).
        for m in [16usize, 200] {
            let pairs = m * used;
            let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
            let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
            let scores: Vec<f32> =
                (0..pairs).map(|_| rng.gen_range(0.1..0.5)).collect();
            let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
            let act_ref = Tensor::zeros(&ctx, &[pairs * ff], DType::BF16).unwrap();
            let out_ref = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let out_grp = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act_ref, m, used)
                    .unwrap();
                p.memory_barrier().unwrap();
                moe_down(
                    &ctx,
                    p,
                    &wd,
                    ff,
                    h,
                    &act_ref,
                    &tsel,
                    &tsc,
                    Some(SharedAdd { out: &tsh, gate: &tsg }),
                    &out_ref,
                    m,
                    used,
                )
                .unwrap();
                moe_grouped(
                    &ctx,
                    p,
                    &wg,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_grp,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            let (w, g) = (out_ref.to_f32().unwrap(), out_grp.to_f32().unwrap());
            let rms =
                (w.iter().zip(&g).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
                    / w.len() as f64)
                    .sqrt();
            let out_rms = (w.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / w.len() as f64)
                .sqrt();
            // Same tolerance as `grouped_experts_match_the_gathers`: the paths
            // round the gate/up product to bfloat16 after sums in different
            // orders, so element errors scale with `out_rms` (measured <= 0.55%
            // RMS across all quantized pairs, exact for BF16).
            assert_close(&g, &w, 0.06 * out_rms as f32, 1.0 / 128.0);
            assert!(
                rms <= 0.01 * out_rms,
                "{gu_ty:?}/{down_ty:?} m {m}: rms diff {rms} of {out_rms}"
            );
        }
    }
}

/// Every Vulkan kernel dispatched by the non-matrix-unit (M4) Qwen4-35B-A3B
/// forward path must avoid BFloat16/CooperativeMatrix SPIR-V capabilities.
#[cfg(target_os = "linux")]
#[test]
fn non_matrix_unit_qwen4_spirv_has_no_matrix_capabilities() {
    let kernels = [
        "gemm_bf16_nt_scalar",
        "gemm_bf16_nt_bias_scalar",
        "qg_gemv_q8_0_m1",
        "qg_gemv_q6_k_m1",
        "qg_gemv_q5_k_m1",
        "qg_gemv_q4_k_m1",
        "qg_gemv_iq4_nl_m1",
        "qg_gemv_iq4_xs_m1",
        "qg_gemv_iq4_xs_m2",
        "qg_gemv_iq4_xs_m3",
        "qg_gemv_iq4_xs_m4",
        "qg_gemv_bf16_m1",
        "qg_gemv_f16_m1",
        "qg_gemv_f32_m1",
        "qg_dequant_q8_0",
        "qg_dequant_q6_k",
        "qg_dequant_q5_k",
        "qg_dequant_q4_k",
        "qg_dequant_iq4_nl",
        "qg_dequant_iq4_xs",
        "qg_dequant_q5_1",
        "qg_embed_bf16",
        "qg_embed_q4_k",
        "qg_embed_iq4_nl",
        "qg_embed_narrow_q4_k",
        "qg_embed_draws_q4_k",
        "qg_moe_gate_up2_iq1_m",
        "qg_moe_gate_up2_iq4_nl",
        "qg_moe_gate_up2_q6_k",
        "qg_moe_gate_up2_q8_0",
        "qg_moe_down2_iq2_xxs",
        "qg_moe_down2_iq4_nl",
        "qg_moe_down2_q6_k",
        "qg_moe_down2_q8_0",
        "qg_hc_read_down_f16",
        "qg_hc_read_up_mix_f16",
        "qg_hc_read_down_bf16",
        "qg_hc_read_down_bf16_m4",
        "qg_hc_read_up_mix_bf16",
        "qg_hc_read_up_mix_bf16_m4",
        "qg_hc_read_down_q8_0",
        "qg_hc_read_down_q8_0_m4",
        "qg_hc_read_up_mix_q8_0",
        "qg_hc_read_up_mix_q8_0_m4",
        "qg_hc_read_up_mix_q8_0_m5",
        "qg_hc_read_up_mix_q8_0_m8",
        "qg_hc_read_up_mix_q8_0_i8",
        "qg_hc_read_up_mix_q8_0_i8_m5",
        "qg_hc_read_up_mix_q8_0_i8_m8",
        "qg_hc_read_up_mix_q4_k",
        "qg_hc_read_up_mix_q4_k_m4",
        "qg_hc_read_up_mix_q4_k_m5",
        "qg_hc_read_up_mix_q4_k_m8",
        "qg_hc_read_up_mix_q5_k",
        "qg_hc_read_up_mix_q5_k_m5",
        "qg_hc_read_up_mix_q5_k_m8",
        "qg_hc_read_up_mix_q6_k",
        "qg_hc_read_up_mix_q6_k_m5",
        "qg_hc_read_up_mix_q6_k_m8",
        "qg_g16_gemv_q4_k_m1",
        "qg_g16_gemv_q4_k_m4",
        "qg_g16_gemv_q4_k_m5",
        "qg_g16_gemv_q4_k_m6",
        "qg_g16_gemv_q4_k_m7",
        "qg_g16_gemv_q4_k_m8",
        "qg_g16_gemv_q5_k_m1",
        "qg_g16_gemv_q5_k_m5",
        "qg_g16_gemv_q5_k_m6",
        "qg_g16_gemv_q5_k_m7",
        "qg_g16_gemv_q5_k_m8",
        "qg_g16_gemv_q5_k_k4_i8_r2_m1",
        "qg_g16_gemv_q5_k_k4_i8_r2_m2",
        "qg_g16_gemv_q5_k_k4_i8_r2_m3",
        "qg_g16_gemv_q5_k_k4_i8_r2_m4",
        "qg_g16_gemv_q5_k_k4_i8_r2_m5",
        "qg_g16_gemv_q5_k_k4_i8_r2_m6",
        "qg_g16_gemv_q5_k_k4_i8_r2_m7",
        "qg_g16_gemv_q5_k_k4_i8_r2_m8",
        "qg_g16_gemv_q6_k_m1",
        "qg_g16_gemv_q6_k_m5",
        "qg_g16_gemv_q6_k_m6",
        "qg_g16_gemv_q6_k_m7",
        "qg_g16_gemv_q6_k_m8",
        "qg_g16_gemv_q6_k_k4_i8_r2_m1",
        "qg_g16_gemv_q6_k_k4_i8_r2_m2",
        "qg_g16_gemv_q6_k_k4_i8_r2_m3",
        "qg_g16_gemv_q6_k_k4_i8_r2_m4",
        "qg_g16_gemv_q6_k_k4_i8_r2_m5",
        "qg_g16_gemv_q6_k_k4_i8_r2_m6",
        "qg_g16_gemv_q6_k_k4_i8_r2_m7",
        "qg_g16_gemv_q6_k_k4_i8_r2_m8",
        "qg_g16_gemv_q8_0_m1",
        "qg_g16_gemv_q8_0_m4",
        "qg_g16_gemv_q8_0_m5",
        "qg_g16_gemv_q8_0_m6",
        "qg_g16_gemv_q8_0_m7",
        "qg_g16_gemv_q8_0_m8",
        "qg_g16_gemv_q8_0_i8_m1",
        "qg_g16_gemv_q8_0_i8_m4",
        "qg_g16_gemv_q8_0_i8_m5",
        "qg_g16_gemv_q8_0_i8_m6",
        "qg_g16_gemv_q8_0_i8_m7",
        "qg_g16_gemv_q8_0_i8_m8",
        "qg_g16_gemv_f32_m1",
        "qg_g16_gemv_f32_m4",
        "qg_g16_gemv_f32_m5",
        "qg_g16_gemv_f32_m6",
        "qg_g16_gemv_f32_m7",
        "qg_g16_gemv_f32_m8",
        "qg_g16_gemv_bf16_m1",
        "qg_g16_gemv_bf16_narrow_m1",
        "qg_g16_gemv_bf16_narrow_m4",
        "qg_g16_gemv_bf16_narrow_m5",
        "qg_g16_gemv_bf16_narrow_m6",
        "qg_g16_gemv_bf16_narrow_m7",
        "qg_g16_gemv_bf16_narrow_m8",
        "qg_g16_gemv_bf16_m5",
        "qg_g16_gemv_bf16_m6",
        "qg_g16_gemv_bf16_m7",
        "qg_g16_gemv_bf16_m8",
        "qg_g16_moe_gate_up_iq2_xxs",
        "qg_g16_moe_gate_up_iq1_m",
        "qg_g16_moe_gate_up_iq2_xs",
        "qg_g16_moe_gate_up_iq2_s",
        "qg_g16_moe_gate_up_iq1_s",
        "qg_g16_moe_gate_up2_q8_0",
        "qg_g16_moe_gate_up2_q8_0_i8",
        "qg_g16_moe_down_iq2_xxs",
        "qg_g16_moe_down_iq2_xs",
        "qg_g16_moe_down_iq2_s",
        "qg_sgemm_q4_k",
        "qg_sgemm_q5_k",
        "qg_sgemm_q6_k",
        "qg_sgemm_q8_0",
        "qg_sgemm_bf16",
        "qg_sgemm_f16",
        "qg_sgemm_f32",
        "qg_sgemm_iq4_nl",
        "qg_sgemm_iq4_xs",
        "qg_sgemm_small_iq4_xs",
        "qg_sgemm_small_q4_k",
        "qg_sgemm_small_q5_k",
        "qg_sgemm_small_q6_k",
        "qg_sgemm_small_q8_0",
        "qg_sgemm_small_bf16",
        "qg_sgemm_small_f16",
        "qg_sgemm_small_f32",
        "qg_sgemm_small_iq4_nl",
        "qg_moe_group",
        "qg_moe_group_slots",
        "qg_moe_group_small",
        "qg_moe_group_slots_small",
        "qg_moe_combine",
        "qg_g16_moe_gate_up_grouped_iq2_xxs",
        "qg_g16_moe_gate_up_grouped_iq1_m",
        "qg_g16_moe_gate_up_grouped_iq2_xs",
        "sdpa_rows_split_q8",
        "sdpa_rows_split_combine_bits",
        "qg_g16_moe_gate_up_grouped_iq2_s",
        "qg_g16_moe_gate_up_grouped_iq1_s",
        "qg_g16_moe_gate_up_grouped_iq4_xs",
        "qg_g16_moe_gate_up_grouped_q4_k",
        "qg_g16_moe_gate_up_grouped_q5_k",
        "qg_g16_moe_down_grouped_iq2_xxs",
        "qg_g16_moe_down_grouped_iq2_xs",
        "qg_g16_moe_down_grouped_iq2_s",
        "qg_g16_moe_down_grouped_iq4_xs",
        "qg_g16_moe_down_grouped_q4_k",
        "qg_g16_moe_down_grouped_q5_k",
        "qg_g16_moe_down2_q8_0",
        "qg_g16_moe_down2_q8_0_i8",
        "qg_g16_moe_gate_up2_q4_k",
        "qg_g16_moe_gate_up2_q5_k",
        "qg_g16_moe_gate_up2_iq4_xs",
        "qg_g16_moe_down2_q4_k",
        "qg_g16_moe_down2_q5_k",
        "qg_g16_moe_down2_iq4_xs",
        "qg_hc_read_down_q8_0_r1",
        "qg_hc_read_down_q8_0_r1_m2",
        "qg_hc_read_down_q8_0_r1_m3",
        "qg_hc_read_down_q8_0_r1_m4",
        "qg_hc_read_down_q8_0_r1_m5",
        "qg_hc_read_down_q8_0_r1_m6",
        "qg_hc_read_down_q8_0_r1_m7",
        "qg_hc_read_down_q8_0_r1_m8",
        "qg_hc_read_down_q8_0_r1_i8",
        "qg_hc_read_down_q8_0_r1_i8_m2",
        "qg_hc_read_down_q8_0_r1_i8_m3",
        "qg_hc_read_down_q8_0_r1_i8_m4",
        "qg_hc_read_down_q8_0_r1_i8_m5",
        "qg_hc_read_down_q8_0_r1_i8_m6",
        "qg_hc_read_down_q8_0_r1_i8_m7",
        "qg_hc_read_down_q8_0_r1_i8_m8",
        "qg_hc_read_up_mix_bf16_m5",
        "qg_hc_read_up_mix_bf16_m6",
        "qg_hc_read_up_mix_bf16_m7",
        "qg_hc_read_up_mix_bf16_m8",
        "qg_hc_inject_rmsnorm_inj_q8_0",
        "qg_rmsnorm_grouped_inj_q8_0",
        "qg_hc_inject_rmsnorm_fast",
        "qg_rmsnorm_grouped_fast",
        "qg_hc_down_silu_q8_0_i8_m3",
        "qg_hc_down_silu_q8_0_i8_m4",
        "qg_hc_down_silu_q8_0_i8_m6",
        "qg_hc_down_silu_q8_0_i8_m8",
        "qg_hc_up_mix_hn_q8_0_i8_m3",
        "qg_hc_up_mix_hn_q8_0_i8_m4",
        "qg_hc_up_mix_hn_q8_0_i8_m6",
        "qg_hc_up_mix_hn_q8_0_i8_m8",
        "qg_hc_up_mix_hn_bf16_m3",
        "qg_hc_up_mix_hn_bf16_m4",
        "qg_hc_up_mix_hn_bf16_m6",
        "qg_hc_up_mix_hn_bf16_m8",
        "qg_g16_moe_gate_up_grouped_q8_0_i8",
        "qg_g16_moe_down_grouped_q8_0_i8",
        "qg_g16_gemv_q4_g64_sets_m1",
        "qg_quantize_affine_q4_g64_q6_k",
        "qg_quantize_affine_q4_g64_q8_0",
        "qg_quantize_affine_q4_g64_bf16",
        "qg_quantize_affine_q4_g64_f16",
        "qg_moe_combine_vec8",
        "qg_sgemm_moe_gate_up_iq2_xxs",
        "qg_sgemm_moe_gate_up_iq1_m",
        "qg_sgemm_moe_gate_up_iq2_xs",
        "qg_sgemm_moe_gate_up_iq2_s",
        "qg_sgemm_moe_gate_up_iq1_s",
        "qg_sgemm_moe_gate_up_q4_k",
        "qg_sgemm_moe_gate_up_q5_k",
        "qg_sgemm_moe_gate_up_q6_k",
        "qg_sgemm_moe_gate_up_q8_0",
        "qg_sgemm_moe_gate_up_iq4_nl",
        "qg_sgemm_moe_gate_up_iq4_xs",
        "qg_sgemm_moe_gate_up_iq3_xxs",
        "qg_sgemm_moe_gate_up_iq3_s",
        "qg_sgemm_moe_gate_up_bf16",
        "qg_sgemm_moe_down_iq2_xxs",
        "qg_sgemm_moe_down_iq2_xs",
        "qg_sgemm_moe_down_iq2_s",
        "qg_sgemm_moe_down_q2_k",
        "qg_sgemm_moe_down_q4_k",
        "qg_sgemm_moe_down_q5_k",
        "qg_sgemm_moe_down_q6_k",
        "qg_sgemm_moe_down_q8_0",
        "qg_sgemm_moe_down_iq4_nl",
        "qg_sgemm_moe_down_iq4_xs",
        "qg_sgemm_moe_down_iq3_xxs",
        "qg_sgemm_moe_down_iq3_s",
        "qg_sgemm_moe_down_mxfp4",
        "qg_sgemm_moe_down_bf16",
        "rmsnorm_bf16",
        "rmsnorm_grouped_bf16",
        "silu_scaled_bf16",
        "hc_mix_bf16",
        "hc_inject_bf16",
        "hc_inject_bf16_vec8",
        "hc_broadcast_bf16",
        "add_bf16",
        "silu_mul_bf16",
        "sigmoid_mul_bf16",
        "split_cols_bf16",
        "ple_gate_value_bf16",
        "ple_conv1d_prefill_bf16",
        "ple_conv1d_prefill_tiled_bf16",
        "ple_conv1d_step_bf16",
        "ple_decode_fused_bf16",
        "gdn_step_gated",
        "gdn_step_regscan",
        "gdn_qk_l2norm",
        "gdn_gates",
        "gdn_prefill_regscan",
        "gdn_verify_regscan",
        "conv1d_step_bf16",
        "conv1d_prefill_bf16",
        "conv1d_prefill_bf16_vec4",
        "conv_window_rollback_bf16",
        "gated_rmsnorm_bf16",
        "gated_rmsnorm_bf16_sg",
        "qsa_prep_q_bf16",
        "qsa_scatter_keys_bf16",
        "qsa_block_keys_bf16",
        "qsa_scores_f32",
        "qsa_select_blocks",
        "qsa_attn_split_bf16",
        "qsa_attn_split_q8",
        "rope_neox_bf16",
        "split_q_gate_bf16",
        "scatter_kv_bf16_bits",
        "scatter_kv_q8",
        "q_norm_rope_split_decode_bf16",
        "k_norm_rope_scatter_decode_bf16",
        "k_norm_rope_scatter_decode_q8",
        "sdpa_decode_split64_bf16_bits",
        "sdpa_decode_split64_q8",
        "sdpa_decode_single_q8_gate",
        "sdpa_decode_combine_bits",
        "sdpa_decode_combine_bf16_gate_bits",
        "sdpa_prefill_rows",
        "moe_router_topk_e8",
        "moe_router_topk_rows_e8",
    ];
    for name in kernels {
        let bytes = crate::metal::kernel_spirv(name).unwrap_or_else(|| {
            panic!("kernel {name} missing from Vulkan SPIR-V table")
        });
        assert!(
            !crate::metal::spirv_needs_matrix_units(bytes).unwrap(),
            "kernel {name} declares a matrix-unit/bfloat16 SPIR-V capability"
        );
    }
    // Non-Int8 biased-FP16 Q8_0 fallbacks and non-i8 kernels must declare
    // neither `Int8` (39) nor `StorageBuffer8BitAccess` (4448) so devices
    // without `shaderInt8` stay on their non-Int8 paths.
    for name in [
        "qg_g16_moe_gate_up2_q8_0",
        "qg_g16_moe_down2_q8_0",
        "qg_g16_gemv_q8_0_m1",
        "qg_g16_gemv_q8_0_m8",
        "qg_g16_gemv_f32_m1",
        "qg_g16_gemv_f32_m8",
        "qg_g16_gemv_q4_k_m8",
        "qg_g16_gemv_q5_k_m8",
        "qg_g16_gemv_q6_k_m8",
        "qg_hc_read_up_mix_q8_0",
        "qg_hc_read_up_mix_q8_0_m8",
        "qg_g16_moe_gate_up_grouped_iq4_xs",
        "qg_g16_moe_gate_up_grouped_q4_k",
        "qg_g16_moe_gate_up_grouped_q5_k",
        "qg_g16_moe_down_grouped_iq4_xs",
        "qg_g16_moe_down_grouped_q4_k",
        "qg_g16_moe_down_grouped_q5_k",
    ] {
        let bytes = crate::metal::kernel_spirv(name).unwrap();
        let caps = crate::metal::spirv_declared_capabilities(bytes).unwrap();
        assert!(
            !caps.contains(&39) && !caps.contains(&4448),
            "fallback kernel {name} unexpectedly declares Int8/StorageBuffer8BitAccess: {caps:?}"
        );
    }
}

#[test]
fn sgemm_part_matches_cpu_for_every_type_and_column_offset() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7131);
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Bf16,
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
    ] {
        assert!(sgemm_supports_type(ty));
        let k = 256usize;
        // Exercise both small-N K-split (m=73, n0=131, n1=37 -> <16 64x128 WGs)
        // and the 64x128 tile (m=129, n0=1024 -> >=16 WGs).
        for (m, n0, n1) in [(73usize, 131usize, 37usize), (129, 1024, 17)] {
            let ldy = n0 + n1;
            let raw0 = random_blocks(&mut rng, ty, n0 * k);
            let raw1 = random_blocks(&mut rng, ty, n1 * k);
            let w0 = QWeight::from_bytes(&ctx, &raw0, ty, k, n0).unwrap();
            let w1 = QWeight::from_bytes(&ctx, &raw1, ty, k, n1).unwrap();
            let c0 = decode(ty, &raw0);
            let c1 = decode(ty, &raw1);
            let (x, tx) = bf16_input(&ctx, &mut rng, m * k);
            for out_dtype in [DType::BF16, DType::F32] {
                let y = Tensor::zeros(&ctx, &[m, ldy], out_dtype).unwrap();
                run(&ctx, |p| {
                    sgemm_part(&ctx, p, &tx, &w0, &y, m, k, ldy, 0).unwrap();
                    sgemm_part(&ctx, p, &tx, &w1, &y, m, k, ldy, n0).unwrap();
                });
                let got = y.to_f32().unwrap();
                let mut expect = Vec::with_capacity(m * ldy);
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    for n in 0..n0 {
                        expect.push(dot(&c0[n * k..(n + 1) * k], xr));
                    }
                    for n in 0..n1 {
                        expect.push(dot(&c1[n * k..(n + 1) * k], xr));
                    }
                }
                let rms = (got
                    .iter()
                    .zip(&expect)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / got.len() as f64)
                    .sqrt();
                let out_rms =
                    (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                        / expect.len() as f64)
                        .sqrt();
                let rel_tol = if out_dtype == DType::BF16 { 5e-3 } else { 2e-3 };
                assert!(
                    rms <= rel_tol * out_rms.max(1e-6),
                    "sgemm {ty:?} {out_dtype:?} {m}x{ldy}: rms {rms} of {out_rms}"
                );
                assert_close(&got, &expect, 0.03 * out_rms as f32 + 1e-3, 1.5e-2);
            }
        }
    }
}

/// An IQ4_XS block may scale its weights past FP16 (a scale of 100 times a
/// factor of 31 times a code of 127): both tiles then replay in FP32 and
/// still give the CPU's sums, also next to blocks that stayed in range.
#[test]
fn sgemm_part_iq4_xs_scales_beyond_fp16_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7140);
    let ty = GgmlType::Iq4Xs;
    let k = 512usize;
    for (m, n) in [(19usize, 43usize), (129, 1024)] {
        let mut raw = random_blocks(&mut rng, ty, n * k);
        for blk in raw.chunks_exact_mut(ty.block_bytes()).step_by(3) {
            put_f16(blk, 0, 100.0);
        }
        let dec = decode(ty, &raw);
        assert!(dec.iter().any(|w| w.abs() > 65_504.0), "no weight past FP16");
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let (x, tx) = bf16_input(&ctx, &mut rng, m * k);
        let y = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        run(&ctx, |p| sgemm_part(&ctx, p, &tx, &w, &y, m, k, n, 0).unwrap());
        let got = y.to_f32().unwrap();
        // Weight rows differ by orders of magnitude, so each output column is
        // held to its own size.
        for (c, wr) in dec.chunks_exact(k).enumerate() {
            let want: Vec<f32> = x.chunks_exact(k).map(|xr| dot(wr, xr)).collect();
            let col: Vec<f32> = (0..m).map(|r| got[r * n + c]).collect();
            let rms = (want.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / m as f64)
                .sqrt();
            assert_close(&col, &want, 0.02 * rms as f32, 5e-3);
        }
    }
}

/// Which tile `sgemm_part` takes, for each type, GPU class, `m` and `N`.
#[test]
fn sgemm_select_takes_the_small_m8_tile_up_to_16_rows() {
    // Type, its kernel suffix, and whether it has `_m8` / `_f16_m8` kernels.
    let types = [
        (GgmlType::Q4K, "q4_k", true, true),
        (GgmlType::Q5K, "q5_k", true, true),
        (GgmlType::Q6K, "q6_k", true, true),
        (GgmlType::Q8_0, "q8_0", true, true),
        (GgmlType::Iq4Nl, "iq4_nl", true, true),
        (GgmlType::Bf16, "bf16", true, false),
        (GgmlType::F16, "f16", false, false),
        (GgmlType::F32, "f32", false, false),
        (GgmlType::Iq4Xs, "iq4_xs", false, false),
    ];
    // `m`, then the `N` of the sweep that take the 16x32 tile: by workgroup
    // count alone, and with the 16-row rule.
    let all: &[usize] = &[512, 2048, 4096, 6656];
    let rows: [(usize, &[usize], &[usize]); 7] = [
        (1, &[512], all),
        (8, &[512], all),
        (9, &[512], all),
        (16, &[512], all),
        (17, &[512], &[512]),
        (32, &[512], &[512]),
        (64, &[512], &[512]),
    ];
    let k = 2048;
    for (ty, suffix, has_bf16, has_f16) in types {
        for (m, by_count, by_rows) in rows {
            for &n in all {
                // GPU class: takes `_f16_m8`, takes `_m8`.
                for (f16_m8, bf16_m8) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let tail = if f16_m8 && has_f16 {
                        "_f16_m8"
                    } else if bf16_m8 && has_bf16 {
                        "_m8"
                    } else {
                        ""
                    };
                    for m16 in [false, true] {
                        let small = if m16 && !tail.is_empty() {
                            by_rows.contains(&n)
                        } else {
                            by_count.contains(&n)
                        };
                        let tile = if small { "small_" } else { "" };
                        let (name, got) =
                            sgemm_select(ty, m, n, k, f16_m8, bf16_m8, m16).unwrap();
                        assert_eq!(
                            (name, got),
                            (format!("qg_sgemm_{tile}{suffix}{tail}").as_str(), small),
                            "{ty:?} {m}x{n}x{k} f16={f16_m8} bf16={bf16_m8} m16={m16}"
                        );
                        assert!(
                            crate::metal::kernel_spirv(name).is_some(),
                            "kernel {name} is not built"
                        );
                    }
                }
            }
        }
    }
    // Below K = 256 the K-split has too little to share: always the wide tile.
    for (k, small) in [(32, false), (128, false), (224, false), (256, true)] {
        assert_eq!(
            sgemm_select(GgmlType::Q8_0, 16, 2048, k, false, true, true).unwrap().1,
            small,
            "K = {k}"
        );
    }
    assert!(sgemm_select(GgmlType::Q2K, 16, 2048, k, true, true, true).is_none());
}

/// Up to 16 rows of a wide projection (`N >= 2048`) against the CPU, with a
/// partial last tile, a column offset and, where blocks allow, K % 64 == 32.
#[test]
fn sgemm_part_up_to_16_rows_of_wide_projections_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7141);
    let (n, off) = (2053usize, 3usize);
    let ldy = n + 8;
    let f16_m8 = ctx.matrix8_f16() && ctx.max_workgroup_invocations() >= 256;
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Bf16,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
    ] {
        let k = if ty.block_values() == 256 { 512usize } else { 288 };
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let dec = decode(ty, &raw);
        for m in [1usize, 9, 16] {
            let (x, tx) = bf16_input(&ctx, &mut rng, m * k);
            let expect: Vec<f32> = x
                .chunks_exact(k)
                .flat_map(|xr| dec.chunks_exact(k).map(move |wr| dot(wr, xr)))
                .collect();
            let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / expect.len() as f64)
                .sqrt();
            for use_f16 in [false, true] {
                if use_f16 && !(f16_m8 && sgemm_m8_f16_name(ty, true).is_some()) {
                    continue;
                }
                for dtype in [DType::BF16, DType::F32] {
                    let y = Tensor::zeros(&ctx, &[m, ldy], dtype).unwrap();
                    run(&ctx, |p| {
                        let part = if use_f16 { sgemm_part_m8_f16 } else { sgemm_part };
                        part(&ctx, p, &tx, &w, &y, m, k, ldy, off).unwrap();
                    });
                    let got = y.to_f32().unwrap();
                    for (row, want) in got.chunks_exact(ldy).zip(expect.chunks_exact(n))
                    {
                        let (before, rest) = row.split_at(off);
                        let (part, after) = rest.split_at(n);
                        assert!(
                            before.iter().chain(after).all(|&v| v == 0.0),
                            "{ty:?} {dtype:?} m={m} wrote outside its columns"
                        );
                        assert_close(part, want, 0.03 * out_rms as f32 + 1e-3, 1.5e-2);
                    }
                }
            }
        }
    }
}

#[test]
fn sgemm_part_small_odd_k_tail_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7139);
    // K = 288 exercises K >= 256 with K % 64 == 32 on the 2-way K-split small tile.
    let (m, n, k) = (19usize, 43usize, 288usize);
    for ty in [GgmlType::Q8_0, GgmlType::Bf16, GgmlType::Iq4Nl] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let dec = decode(ty, &raw);
        let (x, tx) = bf16_input(&ctx, &mut rng, m * k);
        for out_dtype in [DType::BF16, DType::F32] {
            let y = Tensor::zeros(&ctx, &[m, n], out_dtype).unwrap();
            run(&ctx, |p| sgemm_part(&ctx, p, &tx, &w, &y, m, k, n, 0).unwrap());
            let got = y.to_f32().unwrap();
            let mut expect = Vec::with_capacity(m * n);
            for r in 0..m {
                let xr = &x[r * k..(r + 1) * k];
                for c in 0..n {
                    expect.push(dot(&dec[c * k..(c + 1) * k], xr));
                }
            }
            let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / expect.len() as f64)
                .sqrt();
            assert_close(&got, &expect, 0.03 * out_rms as f32 + 1e-3, 1.5e-2);
        }
    }
}

#[test]
fn sgemm_part_bf16_m8_range_fallback_preserves_bf16_range() {
    let ctx = ctx();
    // Covers both wide (ceil(512/128)*ceil(256/64) = 16 >= 16) and small
    // (ceil(32/128)*ceil(16/64) = 1 < 16, K >= 256) BF16 m8 paths.
    for (m, n, k) in [(256usize, 512usize, 64usize), (16usize, 32usize, 256usize)] {
        // Overflow beyond FP16 max (65504): W = 131072.0, X = 0.25 -> dot = 131072 * 0.25 * k.
        let w_hi: Vec<u8> = (0..n * k)
            .flat_map(|_| half::bf16::from_f32(131072.0).to_le_bytes())
            .collect();
        let w = QWeight::from_bytes(&ctx, &w_hi, GgmlType::Bf16, k, n).unwrap();
        let x = vec![0.25f32; m * k];
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, k]).unwrap();
        let y = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        run(&ctx, |p| sgemm_part(&ctx, p, &tx, &w, &y, m, k, n, 0).unwrap());
        let got = y.to_f32().unwrap();
        let expect = 131072.0f32 * 0.25f32 * k as f32;
        assert!(
            got.iter().all(|&v| v == expect),
            "BF16 overflow fallback mismatch ({m}x{n}x{k}): got[0]={}, expect={expect}",
            got[0]
        );

        // Uniformly subnormal-in-FP16 weights: W = 1e-20, X = 1.0 -> must not flush to 0.
        let w_val = half::bf16::from_f32(1e-20f32).to_f32();
        let w_lo: Vec<u8> = (0..n * k)
            .flat_map(|_| half::bf16::from_f32(w_val).to_le_bytes())
            .collect();
        let w_sub = QWeight::from_bytes(&ctx, &w_lo, GgmlType::Bf16, k, n).unwrap();
        let x1 = vec![1.0f32; m * k];
        let tx1 = Tensor::from_f32_as_bf16(&ctx, &x1, &[m, k]).unwrap();
        let y_sub = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        run(&ctx, |p| sgemm_part(&ctx, p, &tx1, &w_sub, &y_sub, m, k, n, 0).unwrap());
        let got_sub = y_sub.to_f32().unwrap();
        let expect_sub = w_val * k as f32;
        assert!(
            got_sub.iter().all(|&v| (v - expect_sub).abs() <= expect_sub * 1e-2),
            "BF16 subnormal fallback mismatch ({m}x{n}x{k}): got[0]={:e}, expect={expect_sub:e}",
            got_sub[0]
        );

        // Mixed-range BF16 columns (row 0 = 2^-32, row 1 = 1.0): native BF16
        // must preserve row 0 without flushing to zero.
        let w_tiny = 2.0f32.powi(-32);
        let mut w_mix = Vec::with_capacity(n * k * 2);
        for row in 0..n {
            let v = if row == 0 { w_tiny } else { 1.0f32 };
            let bytes = half::bf16::from_f32(v).to_le_bytes();
            for _ in 0..k {
                w_mix.extend_from_slice(&bytes);
            }
        }
        let w_m = QWeight::from_bytes(&ctx, &w_mix, GgmlType::Bf16, k, n).unwrap();
        let y_m = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        run(&ctx, |p| sgemm_part(&ctx, p, &tx1, &w_m, &y_m, m, k, n, 0).unwrap());
        let got_m = y_m.to_f32().unwrap();
        let expect_row0 = w_tiny * k as f32;
        for r in 0..m {
            assert_eq!(got_m[r * n], expect_row0, "mixed-range col 0 flushed at r={r}");
            assert_eq!(
                got_m[r * n + 1],
                k as f32,
                "mixed-range col 1 mismatch at r={r}"
            );
        }

        // Quantized Q8_0 with mixed-range BF16 activations (row 0 = 2^-25,
        // row 1 = 1.0) must trigger exact F32 replay and preserve row 0.
        let mut q8_bytes = Vec::with_capacity(n * (k / 32) * 34);
        let one_f16 = half::f16::from_f32(1.0).to_le_bytes();
        for _ in 0..n * (k / 32) {
            q8_bytes.extend_from_slice(&one_f16);
            q8_bytes.extend_from_slice(&[1u8; 32]);
        }
        let w_q8 = QWeight::from_bytes(&ctx, &q8_bytes, GgmlType::Q8_0, k, n).unwrap();
        let x_tiny = 2.0f32.powi(-25);
        let mut x_mix = vec![1.0f32; m * k];
        x_mix[..k].fill(x_tiny);
        let tx_mix = Tensor::from_f32_as_bf16(&ctx, &x_mix, &[m, k]).unwrap();
        let y_q8 = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
        run(&ctx, |p| sgemm_part(&ctx, p, &tx_mix, &w_q8, &y_q8, m, k, n, 0).unwrap());
        let got_q8 = y_q8.to_f32().unwrap();
        let expect_q8_r0 = x_tiny * k as f32;
        assert!(
            (got_q8[0] - expect_q8_r0).abs() <= expect_q8_r0 * 1e-2,
            "Q8_0 sub-FP16 X fallback mismatch ({m}x{n}x{k}): got={:e}, expect={expect_q8_r0:e}",
            got_q8[0]
        );
        assert_eq!(got_q8[n], k as f32, "Q8_0 row 1 mismatch ({m}x{n}x{k})");
    }

    // Isolated within-row mixed-range BF16 activations (ZERO uniformly-small rows
    // in the tile, isolating the selective per-output FP32 readback path) against
    // unit-scale Q8_0 weights across both wide (256x512x256) and small (16x32x256)
    // dispatch shapes, testing BOTH native BF16 `_m8` and FP16 `_f16_m8`:
    //   - r % 4 == 0: [1.0, 2^-32, 0, ...]            -> exact 2^-32 (FTZ underflow)
    //   - r % 4 == 1: [1.0, 1.5 * 2^-24, 0, ...]      -> exact 1.5 * 2^-24 (subnormal loss)
    //   - r % 4 == 2: [1.0, 1.25 * 2^-23, 0, ...]     -> exact 1.25 * 2^-23 (0x1.4p-23)
    //   - r % 4 == 3: [1.0, 1.25 * 2^-16, 0, ...]     -> exact 1.25 * 2^-16 ([2^-17, 2^-14))
    //   - Normal-range weight row [1, 0, 0, ...] in col 1 stays exact (1.0).
    for (m, n, k) in [(256usize, 512usize, 256usize), (16usize, 32usize, 256usize)] {
        let blocks = k / 32;
        let one_f16 = half::f16::from_f32(1.0).to_le_bytes();
        let mut q8_bytes = vec![0u8; n * blocks * 34];
        for row in 0..n {
            let base = row * blocks * 34;
            q8_bytes[base..base + 2].copy_from_slice(&one_f16);
            if row == 1 {
                q8_bytes[base + 2] = 1u8;
            } else {
                q8_bytes[base + 3] = 1u8;
            }
        }
        let w_q8 = QWeight::from_bytes(&ctx, &q8_bytes, GgmlType::Q8_0, k, n).unwrap();
        let tinies: [f32; 4] = [
            2.0f32.powi(-32),
            1.5f32 * 2.0f32.powi(-24),
            1.25f32 * 2.0f32.powi(-23),
            1.25f32 * 2.0f32.powi(-16),
        ];
        let mut x_vals = vec![0.0f32; m * k];
        for r in 0..m {
            x_vals[r * k] = 1.0;
            x_vals[r * k + 1] = tinies[r % tinies.len()];
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[m, k]).unwrap();
        for use_f16 in [false, true] {
            if use_f16 && (!ctx.matrix8_f16() || ctx.max_workgroup_invocations() < 256)
            {
                continue;
            }
            let ty = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            run(&ctx, |p| {
                if use_f16 {
                    sgemm_part_m8_f16(&ctx, p, &tx, &w_q8, &ty, m, k, n, 0).unwrap();
                } else {
                    sgemm_part(&ctx, p, &tx, &w_q8, &ty, m, k, n, 0).unwrap();
                }
            });
            let got = ty.to_f32().unwrap();
            for r in 0..m {
                let want_c0 = tinies[r % tinies.len()];
                assert_eq!(
                    got[r * n],
                    want_c0,
                    "Q8_0 isolated mixed-range (f16={use_f16}) col 0 ({m}x{n}x{k}) r={r}: got={:e}, want={want_c0:e}",
                    got[r * n]
                );
                assert_eq!(
                    got[r * n + 1],
                    1.0,
                    "Q8_0 isolated mixed-range (f16={use_f16}) col 1 ({m}x{n}x{k}) r={r}"
                );
            }
        }
    }
    // Standalone uniformly-small tile filled exclusively with 1.25 * 2^-23
    // (0x1.4p-23) against a single unit-scale Q8_0 weight of 1 across both wide
    // and small shapes, for both native BF16 `_m8` and FP16 `_f16_m8`.
    for (m, n, k) in [(256usize, 512usize, 256usize), (16usize, 32usize, 256usize)] {
        let blocks = k / 32;
        let one_f16 = half::f16::from_f32(1.0).to_le_bytes();
        let mut q8_bytes = vec![0u8; n * blocks * 34];
        for row in 0..n {
            let base = row * blocks * 34;
            q8_bytes[base..base + 2].copy_from_slice(&one_f16);
            q8_bytes[base + 2] = 1u8;
        }
        let w_q8 = QWeight::from_bytes(&ctx, &q8_bytes, GgmlType::Q8_0, k, n).unwrap();
        let tiny = 1.25f32 * 2.0f32.powi(-23);
        let x_vals = vec![tiny; m * k];
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[m, k]).unwrap();
        for use_f16 in [false, true] {
            if use_f16 && (!ctx.matrix8_f16() || ctx.max_workgroup_invocations() < 256)
            {
                continue;
            }
            let ty = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            run(&ctx, |p| {
                if use_f16 {
                    sgemm_part_m8_f16(&ctx, p, &tx, &w_q8, &ty, m, k, n, 0).unwrap();
                } else {
                    sgemm_part(&ctx, p, &tx, &w_q8, &ty, m, k, n, 0).unwrap();
                }
            });
            let got = ty.to_f32().unwrap();
            for (i, &v) in got.iter().enumerate() {
                assert_eq!(
                    v, tiny,
                    "Q8_0 uniformly-small 0x1.4p-23 (f16={use_f16}) ({m}x{n}x{k}) at {i}: got={v:e}, want={tiny:e}"
                );
            }
        }
    }
    // Exercise all 5 quantized `_f16_m8` types (wide + small) against CPU reference.
    if ctx.matrix8_f16() && ctx.max_workgroup_invocations() >= 256 {
        let mut rng = StdRng::seed_from_u64(0x97_f16);
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Nl,
        ] {
            for (m, n, k) in
                [(256usize, 512usize, 256usize), (16usize, 32usize, 256usize)]
            {
                let raw = random_blocks(&mut rng, ty, n * k);
                let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
                let cw = decode(ty, &raw);
                let (x_vals, tx) = bf16_input(&ctx, &mut rng, m * k);
                let out = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
                run(&ctx, |p| {
                    sgemm_part_m8_f16(&ctx, p, &tx, &w, &out, m, k, n, 0).unwrap()
                });
                let got = out.to_f32().unwrap();
                let mut want = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        want[r * n + c] =
                            dot(&cw[c * k..(c + 1) * k], &x_vals[r * k..(r + 1) * k]);
                    }
                }
                let rms = (got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / got.len() as f64)
                    .sqrt();
                let out_rms = (want.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                    / want.len() as f64)
                    .sqrt();
                assert!(
                    rms <= 2e-3 * out_rms.max(1e-6),
                    "sgemm_f16_m8 {ty:?} {m}x{n}x{k}: rms {rms} of {out_rms}"
                );
                assert_close(&got, &want, 0.03 * out_rms as f32 + 1e-3, 1.5e-2);
            }
        }
    }
}

#[test]
fn moe_grouped_sgemm_matches_gathers_across_tile_regimes() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7132);
    let (k, ff, h, experts, used) = (256usize, 512usize, 130usize, 4usize, 2usize);
    for (gu_ty, down_ty, down_cols) in [
        (GgmlType::Iq2Xxs, GgmlType::Iq2Xs, ff),
        (GgmlType::Iq1M, GgmlType::Iq2S, ff),
        (GgmlType::Iq2S, GgmlType::Iq2Xxs, ff),
        (GgmlType::Iq1S, GgmlType::Mxfp4, ff),
        (GgmlType::Iq3Xxs, GgmlType::Iq3Xxs, ff),
        (GgmlType::Iq3Xxs, GgmlType::Iq3S, ff),
        (GgmlType::Iq3S, GgmlType::Iq3Xxs, ff),
        (GgmlType::Q4K, GgmlType::Q2K, ff + 256),
        (GgmlType::Q5K, GgmlType::Q4K, ff),
        (GgmlType::Q6K, GgmlType::Q5K, ff),
        (GgmlType::Q8_0, GgmlType::Q6K, ff),
        (GgmlType::Iq4Nl, GgmlType::Q8_0, ff),
        (GgmlType::Iq4Xs, GgmlType::Iq4Nl, ff),
        (GgmlType::Bf16, GgmlType::Iq4Xs, ff),
        (GgmlType::Bf16, GgmlType::Bf16, ff),
    ] {
        assert!(moe_grouped_sgemm_supports(gu_ty, down_ty));
        let raw_g = random_blocks(&mut rng, gu_ty, experts * ff * k);
        let raw_u = random_blocks(&mut rng, gu_ty, experts * ff * k);
        let raw_d = random_blocks(&mut rng, down_ty, experts * h * down_cols);
        let wg = QWeight::from_bytes(&ctx, &raw_g, gu_ty, k, experts * ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, gu_ty, k, experts * ff).unwrap();
        let wd =
            QWeight::from_bytes(&ctx, &raw_d, down_ty, down_cols, experts * h).unwrap();
        // Exercise all three tile regimes (`<=4` `qsm_expert_4`, `5..=8`
        // `qsm_expert_8`, `9..=32` `qsm_tile_32`) plus multi-tile `>32`.
        for m in [6usize, 14, 24, 48, 100] {
            let pairs = m * used;
            let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
            let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
            let scores: Vec<f32> =
                (0..pairs).map(|_| rng.gen_range(0.1..0.5)).collect();
            let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
            let act_ref = Tensor::zeros(&ctx, &[pairs * ff], DType::BF16).unwrap();
            let out_ref = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let out_grp = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, h).unwrap();
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act_ref, m, used)
                    .unwrap();
                p.memory_barrier().unwrap();
                moe_down(
                    &ctx,
                    p,
                    &wd,
                    ff,
                    h,
                    &act_ref,
                    &tsel,
                    &tsc,
                    Some(SharedAdd { out: &tsh, gate: &tsg }),
                    &out_ref,
                    m,
                    used,
                )
                .unwrap();
                moe_grouped_sgemm(
                    &ctx,
                    p,
                    &wg,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_grp,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            let (w, g) = (out_ref.to_f32().unwrap(), out_grp.to_f32().unwrap());
            let rms =
                (w.iter().zip(&g).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
                    / w.len() as f64)
                    .sqrt();
            let out_rms = (w.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / w.len() as f64)
                .sqrt();
            assert_close(&g, &w, 0.06 * out_rms as f32, 1.0 / 128.0);
            assert!(
                rms <= 0.01 * out_rms,
                "sgemm_moe {gu_ty:?}/{down_ty:?} m {m}: rms diff {rms} of {out_rms}"
            );
        }
    }
}

#[test]
fn hc_read_q8_0_matches_cpu_and_is_row_count_invariant() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7133);
    let (h, g, r, ni) = (128usize, 4usize, 256usize, 5usize);
    let wide = g * h;
    let eps = 1e-6f32;
    let w_bias = 1.0f32;

    let (norm_v, t_norm) = bf16_input(&ctx, &mut rng, wide);
    let raw_down = random_blocks(&mut rng, GgmlType::Q8_0, r * wide);
    let raw_inj = random_blocks(&mut rng, GgmlType::Q8_0, ni * wide);
    let w_down = QWeight::from_bytes(&ctx, &raw_down, GgmlType::Q8_0, wide, r).unwrap();
    let w_inj = QWeight::from_bytes(&ctx, &raw_inj, GgmlType::Q8_0, wide, ni).unwrap();
    let (c_down, c_inj) =
        (decode(GgmlType::Q8_0, &raw_down), decode(GgmlType::Q8_0, &raw_inj));
    let max_m = if ctx.shader_int8() { GEMV_MAX_ROWS_WIDE } else { GEMV_MAX_ROWS };
    let (hyper_all, t_hyper_all) = bf16_input(&ctx, &mut rng, max_m * wide);

    for up_ty in
        [GgmlType::Bf16, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K]
    {
        let raw_up = random_blocks(&mut rng, up_ty, wide * r);
        let w_up = QWeight::from_bytes(&ctx, &raw_up, up_ty, r, wide).unwrap();
        let c_up = decode(up_ty, &raw_up);

        let mut single_mixed = Vec::new();
        let mut single_inj = Vec::new();
        for row in 0..max_m {
            let th = t_hyper_all.view(row * wide, &[wide]).unwrap();
            let td = Tensor::zeros(&ctx, &[r], DType::BF16).unwrap();
            let ti = Tensor::zeros(&ctx, &[ni], DType::BF16).unwrap();
            let tr = Tensor::zeros(&ctx, &[g], DType::F32).unwrap();
            let tm = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
            run(&ctx, |p| {
                hc_read_gguf(
                    &ctx,
                    p,
                    &th,
                    &t_norm,
                    &w_down,
                    Some(&w_inj),
                    &w_up,
                    &td,
                    &ti,
                    &tr,
                    &tm,
                    h,
                    g,
                    eps,
                    w_bias,
                    1,
                )
                .unwrap();
            });
            let hx = &hyper_all[row * wide..(row + 1) * wide];
            let mut hn = vec![0f32; wide];
            let mut invs = vec![0f32; g];
            for s in 0..g {
                let ss: f64 =
                    hx[s * h..(s + 1) * h].iter().map(|&v| f64::from(v).powi(2)).sum();
                invs[s] = 1.0 / ((ss / h as f64) as f32 + eps).sqrt();
                for j in 0..h {
                    hn[s * h + j] =
                        hx[s * h + j] * invs[s] * (w_bias + norm_v[s * h + j]);
                }
            }
            let mut act = vec![0f32; r];
            for i in 0..r {
                let d =
                    round_bf16(dot(&c_down[i * wide..(i + 1) * wide], &hn)) / g as f32;
                act[i] = round_bf16(d / (1.0 + (-d).exp()));
            }
            let expect_inj: Vec<f32> = (0..ni)
                .map(|i| round_bf16(dot(&c_inj[i * wide..(i + 1) * wide], &hn)))
                .collect();
            assert_close(&tr.to_f32().unwrap(), &invs, 1e-4, 1e-4);
            assert_close(&td.to_f32().unwrap(), &act, 1e-2, 2e-2);
            assert_close(&ti.to_f32().unwrap(), &expect_inj, 1e-2, 2e-2);
            // Evaluate the up+mix stage against the GPU's own rounded `td` so
            // a 1-ULP BF16 rounding tie in `down` does not amplify across the
            // 256-wide quantized `up` dot before sigmoid.
            let gpu_act = td.to_f32().unwrap();
            let mut expect_mixed = vec![0f32; h];
            for (j, mixed) in expect_mixed.iter_mut().enumerate() {
                let mut acc = 0f32;
                for s in 0..g {
                    let idx = s * h + j;
                    let logit =
                        round_bf16(dot(&c_up[idx * r..(idx + 1) * r], &gpu_act));
                    let gate = 1.0 / (1.0 + (-logit).exp());
                    acc += gate * round_bf16(hn[idx]);
                }
                *mixed = round_bf16(acc / g as f32);
            }
            assert_close(&tm.to_f32().unwrap(), &expect_mixed, 1e-2, 2e-2);
            single_mixed.extend_from_slice(tm.raw_bytes());
            single_inj.extend_from_slice(ti.raw_bytes());
        }
        // Verify m = 2..=max_m matches m = 1 bit-for-bit on every row.
        for m in 2..=max_m {
            let th = t_hyper_all.view(0, &[m * wide]).unwrap();
            let td = Tensor::zeros(&ctx, &[m * r], DType::BF16).unwrap();
            let ti = Tensor::zeros(&ctx, &[m * ni], DType::BF16).unwrap();
            let tr = Tensor::zeros(&ctx, &[m * g], DType::F32).unwrap();
            let tm = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            run(&ctx, |p| {
                hc_read_gguf(
                    &ctx,
                    p,
                    &th,
                    &t_norm,
                    &w_down,
                    Some(&w_inj),
                    &w_up,
                    &td,
                    &ti,
                    &tr,
                    &tm,
                    h,
                    g,
                    eps,
                    w_bias,
                    m,
                )
                .unwrap();
            });
            assert_eq!(
                tm.raw_bytes(),
                &single_mixed[..m * h * 2],
                "hc_read Q8_0/{up_ty:?} mixed m={m}"
            );
            assert_eq!(
                ti.raw_bytes(),
                &single_inj[..m * ni * 2],
                "hc_read Q8_0/{up_ty:?} inj m={m}"
            );
        }
    }
    // Also exercise G < 4 (G = 2) with inject = None.
    let (h2, g2, r2) = (128usize, 2usize, 256usize);
    let wide2 = g2 * h2;
    let (norm2, t_norm2) = bf16_input(&ctx, &mut rng, wide2);
    let raw_down2 = random_blocks(&mut rng, GgmlType::Q8_0, r2 * wide2);
    let raw_up2 = random_blocks(&mut rng, GgmlType::Q4K, wide2 * r2);
    let w_down2 =
        QWeight::from_bytes(&ctx, &raw_down2, GgmlType::Q8_0, wide2, r2).unwrap();
    let w_up2 = QWeight::from_bytes(&ctx, &raw_up2, GgmlType::Q4K, r2, wide2).unwrap();
    let (c_down2, c_up2) =
        (decode(GgmlType::Q8_0, &raw_down2), decode(GgmlType::Q4K, &raw_up2));
    let (hx2, th2) = bf16_input(&ctx, &mut rng, wide2);
    let td2 = Tensor::zeros(&ctx, &[r2], DType::BF16).unwrap();
    let ti2 = Tensor::zeros(&ctx, &[1], DType::BF16).unwrap();
    let tr2 = Tensor::zeros(&ctx, &[g2], DType::F32).unwrap();
    let tm2 = Tensor::zeros(&ctx, &[h2], DType::BF16).unwrap();
    run(&ctx, |p| {
        hc_read_gguf(
            &ctx, p, &th2, &t_norm2, &w_down2, None, &w_up2, &td2, &ti2, &tr2, &tm2,
            h2, g2, eps, w_bias, 1,
        )
        .unwrap();
    });
    let mut hn2 = vec![0f32; wide2];
    let mut invs2 = vec![0f32; g2];
    for s in 0..g2 {
        let ss: f64 =
            hx2[s * h2..(s + 1) * h2].iter().map(|&v| f64::from(v).powi(2)).sum();
        invs2[s] = 1.0 / ((ss / h2 as f64) as f32 + eps).sqrt();
        for j in 0..h2 {
            hn2[s * h2 + j] = hx2[s * h2 + j] * invs2[s] * (w_bias + norm2[s * h2 + j]);
        }
    }
    let act2: Vec<f32> = (0..r2)
        .map(|i| {
            let d =
                round_bf16(dot(&c_down2[i * wide2..(i + 1) * wide2], &hn2)) / g2 as f32;
            round_bf16(d / (1.0 + (-d).exp()))
        })
        .collect();
    assert_close(&tr2.to_f32().unwrap(), &invs2, 1e-4, 1e-4);
    assert_close(&td2.to_f32().unwrap(), &act2, 1e-2, 2e-2);
    let gpu_act2 = td2.to_f32().unwrap();
    let mut expect_m2 = vec![0f32; h2];
    for (j, mixed) in expect_m2.iter_mut().enumerate() {
        let mut acc = 0f32;
        for s in 0..g2 {
            let idx = s * h2 + j;
            let logit = round_bf16(dot(&c_up2[idx * r2..(idx + 1) * r2], &gpu_act2));
            let gate = 1.0 / (1.0 + (-logit).exp());
            acc += gate * round_bf16(hn2[idx]);
        }
        *mixed = round_bf16(acc / g2 as f32);
    }
    assert_close(&tm2.to_f32().unwrap(), &expect_m2, 1e-2, 2e-2);
}

#[test]
fn fp16_gemm_and_moe_fall_back_to_f32_on_out_of_range_inputs_and_weights() {
    let ctx = ctx();
    // 1. Dense sgemm_part (both small and 64x128 tiles): BF16 activation 131072
    //    multiplied by weight 0.25 must produce 32768, not 16376 from clamping.
    for (m, n, k) in [(8usize, 64usize, 256usize), (128, 256, 256)] {
        let mut w_vals = vec![0.0f32; n * k];
        for r in 0..n {
            w_vals[r * k] = 0.25;
        }
        let w_raw: Vec<u8> =
            w_vals.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let w = QWeight::from_bytes(&ctx, &w_raw, GgmlType::Bf16, k, n).unwrap();
        let mut x_vals = vec![0.0f32; m * k];
        for r in 0..m {
            x_vals[r * k] = 131_072.0;
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[m * k]).unwrap();
        let ty = Tensor::zeros(&ctx, &[m * n], DType::F32).unwrap();
        run(&ctx, |p| sgemm_part(&ctx, p, &tx, &w, &ty, m, k, n, 0).unwrap());
        let got = ty.to_f32().unwrap();
        for (i, &v) in got.iter().enumerate() {
            assert!(
                (v - 32_768.0).abs() <= 1.0,
                "sgemm {m}x{n}x{k} overflow fallback at {i}: got {v}, want 32768"
            );
        }
    }

    // 2. Grouped MoE: (a) BF16 activation 131072 triggers F32 fallback across
    //    tile regimes; (b) MXFP4 weight with tiny scale 2^-32 (ex = 95) x
    //    activation 32768 (2^15) -> 2^-17 (not flushed to 0 in FP16);
    //    (c) undersized sc.down scratch is rejected before dispatch.
    let (k, ff, h, experts, used) = (32usize, 32usize, 32usize, 2usize, 1usize);
    let mut wg_vals = vec![0.0f32; experts * ff * k];
    let mut wu_vals = vec![0.0f32; experts * ff * k];
    for e in 0..experts {
        for r in 0..ff {
            // gate = 2^-12 -> 131072 * 2^-12 = 32 (silu(32) = 32);
            // up = 2^-7 -> 131072 * 2^-7 = 1024; act = 32 * 1024 = 32768 (2^15).
            wg_vals[(e * ff + r) * k] = 1.0 / 4096.0;
            wu_vals[(e * ff + r) * k] = 1.0 / 128.0;
        }
    }
    let to_bf16_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&f| bf16::from_f32(f).to_le_bytes()).collect()
    };
    let wg = QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&wg_vals),
        GgmlType::Bf16,
        k,
        experts * ff,
    )
    .unwrap();
    let wu = QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&wu_vals),
        GgmlType::Bf16,
        k,
        experts * ff,
    )
    .unwrap();
    // MXFP4 block: ex = 95 (scale = 2^-32) + nibble 0 = 0x02 (1.0), rest 0.
    // Product with act[0] = 32768 (2^15) is 2^-17 (exact in BF16).
    let mut wd_raw = vec![0u8; experts * h * 17];
    for row in 0..(experts * h) {
        wd_raw[row * 17] = 95u8;
        wd_raw[row * 17 + 1] = 0x02u8;
    }
    let wd =
        QWeight::from_bytes(&ctx, &wd_raw, GgmlType::Mxfp4, ff, experts * h).unwrap();
    let expect = (2.0f32).powi(-17);
    for m in [4usize, 12, 70] {
        let pairs = m * used;
        let mut x_vals = vec![0.0f32; m * k];
        for r in 0..m {
            x_vals[r * k] = 131_072.0;
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[m * k]).unwrap();
        let tsh = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sel: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
        let scores = vec![1.0f32; pairs];
        let sg = vec![0.0f32; m];
        let tsel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
                .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
        let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &out,
                &sc,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        for (i, &v) in got.iter().enumerate() {
            assert!(
                (v - expect).abs() <= expect * 0.02,
                "moe_grouped_sgemm fallback m={m} at {i}: got {v}, want {expect}"
            );
        }
        let small_sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h / 2).unwrap();
        let mut err = None;
        run(&ctx, |p| {
            err = moe_grouped_sgemm(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &out,
                &small_sc,
                None,
                m,
                used,
                experts,
            )
            .err();
        });
        assert!(err.is_some(), "undersized sc.down should be rejected");
    }

    // 3. IQ1_S with tiny FP16 subnormal scale `d = 2^-24` (0x0001):
    //    decoded weights where grid == 0 equal `+0.125 * d = +2^-27`, which
    //    flush to zero in FP16 even though their product with an in-range
    //    FP16/BF16 activation `32768.0` (`2^15`) is `2^-12` (representable).
    //    Explicit scale-range check must trigger FP32 fallback.
    let (k_iq, ff_iq, h_iq, e_iq, u_iq) = (256usize, 32usize, 32usize, 1usize, 1usize);
    let mut iq1s_raw = vec![0u8; e_iq * ff_iq * 50];
    for row in 0..(e_iq * ff_iq) {
        iq1s_raw[row * 50] = 0x01;
        iq1s_raw[row * 50 + 1] = 0x00;
        for j in 0..32 {
            iq1s_raw[row * 50 + 2 + j] = j as u8;
        }
    }
    let wg_iq =
        QWeight::from_bytes(&ctx, &iq1s_raw, GgmlType::Iq1S, k_iq, e_iq * ff_iq)
            .unwrap();
    // Dequant row 0 to BF16 (exact exponent range for 2^-27) and activate only
    // columns whose weight is strictly in (0, 2^-24) so FP16 would flush every
    // active weight to zero while every activation stays in FP16 range (32768).
    let mut w0_f32 = vec![0.0f32; k_iq];
    dequantize(GgmlType::Iq1S, &iq1s_raw[..50], &mut w0_f32).unwrap();
    let mut x_row = vec![0.0f32; k_iq];
    let mut active = 0usize;
    for i in 0..k_iq {
        if w0_f32[i] > 0.0 && w0_f32[i] < (2.0f32).powi(-24) {
            x_row[i] = 32_768.0;
            active += 1;
        }
    }
    assert!(active > 0, "IQ1_S block with d=2^-24 must contain +2^-27 entries");
    let mut wd_iq_vals = vec![0.0f32; e_iq * h_iq * ff_iq];
    for r in 0..h_iq {
        wd_iq_vals[r * ff_iq] = 1024.0;
    }
    let wd_iq = QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&wd_iq_vals),
        GgmlType::Bf16,
        ff_iq,
        e_iq * h_iq,
    )
    .unwrap();
    let m_iq = 4usize;
    let mut x_iq_vals = Vec::with_capacity(m_iq * k_iq);
    for _ in 0..m_iq {
        x_iq_vals.extend_from_slice(&x_row);
    }
    let tx_iq = Tensor::from_f32_as_bf16(&ctx, &x_iq_vals, &[m_iq * k_iq]).unwrap();
    let tsh_iq = Tensor::zeros(&ctx, &[m_iq * h_iq], DType::BF16).unwrap();
    let tsel_iq = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&vec![0u32; m_iq * u_iq]),
        &[m_iq * u_iq],
        DType::U32,
    )
    .unwrap();
    let tsc_iq =
        Tensor::from_f32(&ctx, &vec![1.0f32; m_iq * u_iq], &[m_iq * u_iq]).unwrap();
    let tsg_iq = Tensor::from_f32(&ctx, &vec![0.0f32; m_iq], &[m_iq]).unwrap();
    let sc_iq = MoeGroupScratch::new(&ctx, m_iq * u_iq, e_iq, ff_iq, h_iq).unwrap();
    let out_grp = Tensor::zeros(&ctx, &[m_iq * h_iq], DType::BF16).unwrap();
    let act_ref = Tensor::zeros(&ctx, &[m_iq * u_iq * ff_iq], DType::BF16).unwrap();
    let out_ref = Tensor::zeros(&ctx, &[m_iq * h_iq], DType::BF16).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm(
            &ctx,
            p,
            &wg_iq,
            &wg_iq,
            &wd_iq,
            ff_iq,
            h_iq,
            &tx_iq,
            &tsel_iq,
            &tsc_iq,
            SharedAdd { out: &tsh_iq, gate: &tsg_iq },
            &out_grp,
            &sc_iq,
            None,
            m_iq,
            u_iq,
            e_iq,
        )
        .unwrap();
        moe_gate_up(
            &ctx, p, &wg_iq, &wg_iq, ff_iq, &tx_iq, &tsel_iq, &act_ref, m_iq, u_iq,
        )
        .unwrap();
        p.memory_barrier().unwrap();
        moe_down(
            &ctx,
            p,
            &wd_iq,
            ff_iq,
            h_iq,
            &act_ref,
            &tsel_iq,
            &tsc_iq,
            Some(SharedAdd { out: &tsh_iq, gate: &tsg_iq }),
            &out_ref,
            m_iq,
            u_iq,
        )
        .unwrap();
    });
    let got_iq = out_grp.to_f32().unwrap();
    let want_iq = out_ref.to_f32().unwrap();
    assert!(want_iq[0].abs() > 1e-3, "expected nonzero IQ1_S tiny-scale reference");
    assert_close(&got_iq, &want_iq, 1e-2, 1e-2);
}

fn assert_g16_verify_grouped_moe_bit_exact(cases: &[(GgmlType, GgmlType, usize)]) {
    let ctx = ctx();
    if !use_g16_kernels(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7135);
    let (k, ff, experts, used) = (512usize, 512usize, 10usize, 8usize);
    for &(gu_ty, down_ty, h) in cases {
        if (gu_ty == GgmlType::Q8_0 || down_ty == GgmlType::Q8_0) && !ctx.shader_int8()
        {
            continue;
        }
        assert!(moe_verify_grouped_supports_ctx(&ctx, gu_ty, down_ty));
        let raw_g = random_blocks(&mut rng, gu_ty, experts * ff * k);
        let raw_u = random_blocks(&mut rng, gu_ty, experts * ff * k);
        let raw_d = random_blocks(&mut rng, down_ty, experts * h * ff);
        let wg = QWeight::from_bytes(&ctx, &raw_g, gu_ty, k, experts * ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, gu_ty, k, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, down_ty, ff, experts * h).unwrap();
        for m in [2usize, 3, 4, 6, 8] {
            let pairs = m * used;
            let (x, tx) = bf16_input(&ctx, &mut rng, m * k);
            let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
            // Distinct experts per row with heavy overlap across rows (cnt up to 8,
            // splitting across CAP = 4 tiles for m >= 5).
            let mut sel = Vec::with_capacity(pairs);
            for row in 0..m {
                for s in 0..used {
                    sel.push(((row + s) % experts) as u32);
                }
            }
            let scores: Vec<f32> =
                (0..pairs).map(|_| rng.gen_range(0.05..0.4)).collect();
            let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.5..1.5)).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
            let mut ref_activations = Vec::with_capacity(pairs * ff * 2);
            let mut ref_bytes = Vec::with_capacity(m * h * 2);
            for row in 0..m {
                let tx1 = tx.view(row * k, &[k]).unwrap();
                let tsel1 = tsel.view(row * used, &[used]).unwrap();
                let tsc1 = tsc.view(row * used, &[used]).unwrap();
                let tsh1 = tsh.view(row * h, &[h]).unwrap();
                let tsg1 = tsg.view(row, &[1]).unwrap();
                let act1 = Tensor::zeros(&ctx, &[used * ff], DType::BF16).unwrap();
                let out1 = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    moe_gate_up(&ctx, p, &wg, &wu, ff, &tx1, &tsel1, &act1, 1, used)
                        .unwrap();
                    p.memory_barrier().unwrap();
                    moe_down(
                        &ctx,
                        p,
                        &wd,
                        ff,
                        h,
                        &act1,
                        &tsel1,
                        &tsc1,
                        Some(SharedAdd { out: &tsh1, gate: &tsg1 }),
                        &out1,
                        1,
                        used,
                    )
                    .unwrap();
                });
                ref_activations.extend_from_slice(act1.raw_bytes());
                ref_bytes.extend_from_slice(out1.raw_bytes());
            }
            let out_grp = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();
            run(&ctx, |p| {
                moe_verify_grouped(
                    &ctx,
                    p,
                    &wg,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_grp,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            // A rounded down projection can hide a mismatched expert.
            // Check each routed activation before the weighted reduction.
            crate::cpu_ref::assert_same_bits::<2>(
                sc.act.raw_bytes(),
                &ref_activations,
                format_args!("grouped gate/up {gu_ty:?} m={m} vs m=1 ungrouped"),
            );
            crate::cpu_ref::assert_same_bits::<2>(
                out_grp.raw_bytes(),
                ref_bytes.as_slice(),
                format_args!(
                    "verify grouped {gu_ty:?}/{down_ty:?} m={m} vs m=1 ungrouped"
                ),
            );
            let two_scales = |ty| {
                matches!(
                    ty,
                    GgmlType::Iq1M
                        | GgmlType::Iq2S
                        | GgmlType::Iq2Xs
                        | GgmlType::Iq3Xxs
                        | GgmlType::Iq3S
                )
            };
            if m == 4 && (two_scales(gu_ty) || two_scales(down_ty)) {
                // Expert 3 occurs in all four rows. Check both projections
                // independently of decode, including the two conditional rows.
                let rows = |ty: GgmlType, raw: &[u8], count: usize| {
                    let size = count / ty.block_values() * ty.block_bytes();
                    decode(ty, &raw[3 * size..4 * size])
                };
                let gate = rows(gu_ty, &raw_g, ff * k);
                let up = rows(gu_ty, &raw_u, ff * k);
                let down = rows(down_ty, &raw_d, h * ff);
                let act = sc.act.to_f32().unwrap();
                let projected = sc.down.to_f32().unwrap();
                for (row, input) in x.chunks_exact(k).enumerate() {
                    let slot = row * used + (3 - row);
                    assert_eq!(sel[slot], 3);
                    let got = &act[slot * ff..(slot + 1) * ff];
                    let expected: Vec<_> = gate
                        .chunks_exact(k)
                        .zip(up.chunks_exact(k))
                        .map(|(g, u)| {
                            let g = round_bf16(dot(g, input));
                            let u = round_bf16(dot(u, input));
                            round_bf16((g / (1.0 + (-g).exp())) * u)
                        })
                        .collect();
                    assert_close(got, &expected, 2e-2, 2e-3);
                    let expected: Vec<_> = down
                        .chunks_exact(ff)
                        .map(|w| round_bf16(dot(w, got)))
                        .collect();
                    assert_close(
                        &projected[slot * h..(slot + 1) * h],
                        &expected,
                        2e-2,
                        2e-3,
                    );
                }
            }
            // Also verify ungrouped multi-row `moe_gate_up` + `moe_down` at m=2..=8
            // (covering `qg_g16_moe_down2_{q4_k,q5_k,iq4_xs}`) matches m=1 bit-for-bit.
            if matches!(down_ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Iq4Xs) {
                let act_m = Tensor::zeros(&ctx, &[pairs * ff], DType::BF16).unwrap();
                let out_m = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act_m, m, used)
                        .unwrap();
                    p.memory_barrier().unwrap();
                    moe_down(
                        &ctx,
                        p,
                        &wd,
                        ff,
                        h,
                        &act_m,
                        &tsel,
                        &tsc,
                        Some(SharedAdd { out: &tsh, gate: &tsg }),
                        &out_m,
                        m,
                        used,
                    )
                    .unwrap();
                });
                crate::cpu_ref::assert_same_bits::<2>(
                    out_m.raw_bytes(),
                    ref_bytes.as_slice(),
                    format_args!(
                        "ungrouped {gu_ty:?}/{down_ty:?} m={m} vs m=1 ungrouped"
                    ),
                );
            }
        }
    }
}

#[test]
fn g16_verify_grouped_moe_is_bit_exact_with_ungrouped() {
    assert_g16_verify_grouped_moe_bit_exact(&[
        (GgmlType::Iq2Xxs, GgmlType::Iq2Xs, 130),
        (GgmlType::Iq1M, GgmlType::Iq2S, 130),
        (GgmlType::Iq2S, GgmlType::Iq2Xxs, 130),
        (GgmlType::Iq2Xs, GgmlType::Iq2Xxs, 130),
        (GgmlType::Iq1S, GgmlType::Iq2S, 130),
        (GgmlType::Iq3Xxs, GgmlType::Iq3S, 130),
        (GgmlType::Iq3S, GgmlType::Iq3Xxs, 130),
        (GgmlType::Iq4Xs, GgmlType::Q4K, 130),
        (GgmlType::Q4K, GgmlType::Q5K, 130),
        (GgmlType::Q5K, GgmlType::Iq4Xs, 130),
        (GgmlType::Q8_0, GgmlType::Q8_0, 130),
    ]);
}

#[test]
fn g16_verify_grouped_moe_iq3_is_bit_exact_with_ungrouped() {
    assert_g16_verify_grouped_moe_bit_exact(&[
        (GgmlType::Iq3Xxs, GgmlType::Iq3S, 130),
        (GgmlType::Iq3S, GgmlType::Iq3Xxs, 130),
    ]);
}

#[test]
fn g16_verify_grouped_moe_iq2_s_is_bit_exact_with_ungrouped() {
    assert_g16_verify_grouped_moe_bit_exact(&[(GgmlType::Iq2S, GgmlType::Iq2S, 130)]);
}

/// One workgroup of the IQ4_XS down kernel holds 64 rows in passes of four:
/// below one pass, a pass short of a workgroup, exactly one, two rows into the
/// next, and two workgroups with a tail. (Even sizes only, because the helper
/// views per-row BF16 slices at 4-byte alignment; odd tails are covered in
/// `g16_moe_down_grouped_iq4_xs_matches_cpu`.)
#[test]
fn g16_verify_grouped_moe_iq4_xs_is_bit_exact_with_ungrouped() {
    assert_g16_verify_grouped_moe_bit_exact(&[
        (GgmlType::Iq4Xs, GgmlType::Iq4Xs, 2),
        (GgmlType::Iq4Xs, GgmlType::Iq4Xs, 60),
        (GgmlType::Iq4Xs, GgmlType::Iq4Xs, 64),
        (GgmlType::Iq4Xs, GgmlType::Iq4Xs, 66),
        (GgmlType::Iq4Xs, GgmlType::Iq4Xs, 130),
    ]);
}

/// Every output of the grouped IQ4_XS down kernel against the CPU decoder. The
/// grouped and ungrouped kernels do the same arithmetic, so a fault they share
/// passes the bit-exact tests. Sixteen lanes split a row into groups of 32
/// weights: `ff = 256` leaves half of the lanes idle, 512 gives each lane one
/// group, and 768 gives the first eight a second one. The tiles hold one to
/// four slots, and the last three rows start a second workgroup. The second
/// run skips an expert and must overwrite what the first run left in its slots.
#[test]
fn g16_moe_down_grouped_iq4_xs_matches_cpu() {
    let ctx = ctx();
    if !use_g16_kernels(&ctx) {
        return;
    }
    const SKIPPED: usize = 3;
    let mut rng = StdRng::seed_from_u64(7141);
    let ty = GgmlType::Iq4Xs;
    let (k, h, experts, used) = (256usize, 67usize, 10usize, 8usize);
    let mut slot_of: Vec<u32> = (0..experts as u32).collect();
    slot_of[SKIPPED] = u32::MAX;
    let tslot = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&slot_of),
        &[experts],
        DType::U32,
    )
    .unwrap();
    for ff in [256usize, 512, 768] {
        let raw_g = random_blocks(&mut rng, ty, experts * ff * k);
        let raw_u = random_blocks(&mut rng, ty, experts * ff * k);
        let raw_d = random_blocks(&mut rng, ty, experts * h * ff);
        let wg = QWeight::from_bytes(&ctx, &raw_g, ty, k, experts * ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, ty, k, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, ty, ff, experts * h).unwrap();
        let down = decode(ty, &raw_d);
        for m in [2usize, 4] {
            let pairs = m * used;
            let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
            let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> =
                (0..pairs).map(|i| ((i / used + i % used) % experts) as u32).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &vec![0.1f32; pairs], &[pairs]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &vec![0.0f32; m], &[m]).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();
            for slots in [None, Some(&tslot)] {
                run(&ctx, |p| {
                    moe_verify_grouped(
                        &ctx,
                        p,
                        &wg,
                        &wu,
                        &wd,
                        ff,
                        h,
                        &tx,
                        &tsel,
                        &tsc,
                        SharedAdd { out: &tsh, gate: &tsg },
                        &out,
                        &sc,
                        slots,
                        m,
                        used,
                        experts,
                    )
                    .unwrap();
                });
                // The activations are read back, so only the down kernel counts.
                let act = sc.act.to_f32().unwrap();
                let got = sc.down.to_f32().unwrap();
                for (slot, &e) in sel.iter().enumerate() {
                    let e = e as usize;
                    let x = &act[slot * ff..(slot + 1) * ff];
                    for r in 0..h {
                        let got = got[slot * h + r];
                        let case = format!("ff={ff} m={m} slot={slot} row={r}");
                        if slots.is_some() && e == SKIPPED {
                            assert_eq!(got, 0.0, "{case}: skipped expert");
                            continue;
                        }
                        let w = &down[(e * h + r) * ff..(e * h + r + 1) * ff];
                        let want = round_bf16(dot(w, x));
                        // One BF16 step, and F32 rounding relative to the terms
                        // because they nearly cancel in some rows.
                        let terms: f32 =
                            w.iter().zip(x).map(|(w, x)| (w * x).abs()).sum();
                        let tol = want.abs() / 128.0 + 2e-6 * terms;
                        assert!(
                            (got - want).abs() <= tol,
                            "{case}: got {got}, want {want} (tol {tol})"
                        );
                    }
                }
            }
        }
    }
}

/// Slot-table indirection (`qg_moe_group_slots`) in `moe_verify_grouped` and
/// `moe_grouped_sgemm` matches resident weights bit-for-bit even when the slab
/// has more slots than `experts` (shuffled into high slot indices).
#[test]
fn gguf_grouped_slot_indirection_matches_resident() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7136);
    let (k, ff, h, experts, used) = (256usize, 256usize, 128usize, 8usize, 4usize);
    let slab_slots = 24usize;
    let gu_ty = GgmlType::Iq2Xxs;
    let down_ty = GgmlType::Iq2Xs;
    let raw_g = random_blocks(&mut rng, gu_ty, experts * ff * k);
    let raw_u = random_blocks(&mut rng, gu_ty, experts * ff * k);
    let raw_d = random_blocks(&mut rng, down_ty, experts * h * ff);
    let wg = QWeight::from_bytes(&ctx, &raw_g, gu_ty, k, experts * ff).unwrap();
    let wu = QWeight::from_bytes(&ctx, &raw_u, gu_ty, k, experts * ff).unwrap();
    let wd = QWeight::from_bytes(&ctx, &raw_d, down_ty, ff, experts * h).unwrap();

    // Place the 8 experts at non-contiguous slots inside a 24-slot slab.
    let slot_map: [u32; 8] = [21, 3, 17, 0, 14, 9, 23, 6];
    let g_pe = raw_g.len() / experts;
    let u_pe = raw_u.len() / experts;
    let d_pe = raw_d.len() / experts;
    let mut slab_g = vec![0u8; slab_slots * g_pe];
    let mut slab_u = vec![0u8; slab_slots * u_pe];
    let mut slab_d = vec![0u8; slab_slots * d_pe];
    for (e, &s) in slot_map.iter().enumerate() {
        let s = s as usize;
        slab_g[s * g_pe..(s + 1) * g_pe]
            .copy_from_slice(&raw_g[e * g_pe..(e + 1) * g_pe]);
        slab_u[s * u_pe..(s + 1) * u_pe]
            .copy_from_slice(&raw_u[e * u_pe..(e + 1) * u_pe]);
        slab_d[s * d_pe..(s + 1) * d_pe]
            .copy_from_slice(&raw_d[e * d_pe..(e + 1) * d_pe]);
    }
    let sg_w = QWeight::from_bytes(&ctx, &slab_g, gu_ty, k, slab_slots * ff).unwrap();
    let su_w = QWeight::from_bytes(&ctx, &slab_u, gu_ty, k, slab_slots * ff).unwrap();
    let sd_w = QWeight::from_bytes(&ctx, &slab_d, down_ty, ff, slab_slots * h).unwrap();
    let t_slot_of = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&slot_map),
        &[experts],
        DType::U32,
    )
    .unwrap();

    for m in [3usize, 10] {
        let pairs = m * used;
        let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
        let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
        let sel: Vec<u32> =
            (0..pairs).map(|i| ((i * 3 + 1) % experts) as u32).collect();
        let scores: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.05..0.5)).collect();
        let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let tsel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
                .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
        let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
        let out_res = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let out_sl = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();
        run(&ctx, |p| {
            if m <= 4 {
                moe_verify_grouped(
                    &ctx,
                    p,
                    &wg,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_res,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
                moe_verify_grouped(
                    &ctx,
                    p,
                    &sg_w,
                    &su_w,
                    &sd_w,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_sl,
                    &sc,
                    Some(&t_slot_of),
                    m,
                    used,
                    experts,
                )
                .unwrap();
            } else {
                moe_grouped_sgemm(
                    &ctx,
                    p,
                    &wg,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_res,
                    &sc,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
                moe_grouped_sgemm(
                    &ctx,
                    p,
                    &sg_w,
                    &su_w,
                    &sd_w,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_sl,
                    &sc,
                    Some(&t_slot_of),
                    m,
                    used,
                    experts,
                )
                .unwrap();
            }
        });
        assert_eq!(
            out_sl.raw_bytes(),
            out_res.raw_bytes(),
            "slot-indirected grouped MoE m={m} differs from resident"
        );
    }

    // Unmapped (`u32::MAX`) and out-of-range (`>= n_slots`) slot_of entries
    // must produce exact zero expert contribution (shared-only output) without
    // reading out of bounds on both verify-grouped and sgemm-grouped paths.
    let bad_slot_of: Vec<u32> = (0..experts)
        .map(|e| if e % 2 == 0 { u32::MAX } else { slab_slots as u32 + 5 })
        .collect();
    let t_bad_slot = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&bad_slot_of),
        &[experts],
        DType::U32,
    )
    .unwrap();
    for m in [3usize, 12] {
        let pairs = m * used;
        let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
        let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
        let sel: Vec<u32> = (0..pairs).map(|i| (i % experts) as u32).collect();
        let scores: Vec<f32> = (0..pairs).map(|_| 1.0).collect();
        let sg = vec![0.0f32; m]; // sigmoid(0) = 0.5
        let tsel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
                .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
        let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();
        let out_bad = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            if m <= 4 {
                moe_verify_grouped(
                    &ctx,
                    p,
                    &sg_w,
                    &su_w,
                    &sd_w,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_bad,
                    &sc,
                    Some(&t_bad_slot),
                    m,
                    used,
                    experts,
                )
                .unwrap();
            } else {
                moe_grouped_sgemm(
                    &ctx,
                    p,
                    &sg_w,
                    &su_w,
                    &sd_w,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &out_bad,
                    &sc,
                    Some(&t_bad_slot),
                    m,
                    used,
                    experts,
                )
                .unwrap();
            }
        });
        let sh_vals = tsh.to_f32().unwrap();
        let expect: Vec<f32> = sh_vals.iter().map(|&v| round_bf16(0.5 * v)).collect();
        assert_close(&out_bad.to_f32().unwrap(), &expect, 1e-4, 1e-4);
    }
}

#[test]
fn g16_gemv_and_moe_decode_are_row_count_invariant() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7134);
    for ty in
        [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Bf16]
    {
        let (cols, rows) = (512usize, 64usize);
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let (_, tx_all) = bf16_input(&ctx, &mut rng, 4 * cols);
        let mut single = Vec::new();
        for row in 0..4usize {
            let tx = tx_all.view(row * cols, &[cols]).unwrap();
            let ty_out = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
            run(&ctx, |p| gemv(&ctx, p, &w, &tx, &ty_out, 1).unwrap());
            single.extend_from_slice(ty_out.raw_bytes());
        }
        for m in 2..=4usize {
            let tx = tx_all.view(0, &[m * cols]).unwrap();
            let ty_out = Tensor::zeros(&ctx, &[m * rows], DType::F32).unwrap();
            run(&ctx, |p| gemv(&ctx, p, &w, &tx, &ty_out, m).unwrap());
            assert_eq!(
                ty_out.raw_bytes(),
                &single[..m * rows * 4],
                "gemv {ty:?} m={m} differs from m=1"
            );
        }
    }
    // Check IQ down2/g16_down row-count invariance for F=512 across m=1..=4.
    let (ff, h, experts, used) = (512usize, 64usize, 4usize, 8usize);
    for ty in [GgmlType::Iq2Xxs, GgmlType::Iq2Xs, GgmlType::Iq2S] {
        let raw = random_blocks(&mut rng, ty, experts * h * ff);
        let wd = QWeight::from_bytes(&ctx, &raw, ty, ff, experts * h).unwrap();
        let (_, tact_all) = bf16_input(&ctx, &mut rng, 4 * used * ff);
        let sel: Vec<u32> = (0..4 * used).map(|i| (i % experts) as u32).collect();
        let scores: Vec<f32> = (0..4 * used).map(|_| rng.gen_range(0.1..0.5)).collect();
        let tsel_all = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[4 * used],
            DType::U32,
        )
        .unwrap();
        let tsc_all = Tensor::from_f32(&ctx, &scores, &[4 * used]).unwrap();
        let mut single = Vec::new();
        for row in 0..4usize {
            let ta = tact_all.view(row * used * ff, &[used * ff]).unwrap();
            let ts = tsel_all.view(row * used, &[used]).unwrap();
            let tc = tsc_all.view(row * used, &[used]).unwrap();
            let out = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_down(&ctx, p, &wd, ff, h, &ta, &ts, &tc, None, &out, 1, used)
                    .unwrap()
            });
            single.extend_from_slice(out.raw_bytes());
        }
        for m in 2..=4usize {
            let ta = tact_all.view(0, &[m * used * ff]).unwrap();
            let ts = tsel_all.view(0, &[m * used]).unwrap();
            let tc = tsc_all.view(0, &[m * used]).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_down(&ctx, p, &wd, ff, h, &ta, &ts, &tc, None, &out, m, used)
                    .unwrap()
            });
            assert_eq!(
                out.raw_bytes(),
                &single[..m * h * 2],
                "moe_down {ty:?} m={m} differs from m=1"
            );
        }
    }
}

/// Cover every (grid, sign) pair, including both halves of the packed IQ2_XS
/// and IQ2_S tables. IQ2_XXS and IQ2_XS store seven sign bits and derive the
/// eighth from parity; IQ2_S stores all eight, so half of its sign bytes have
/// a bit 7 that differs from the parity bit. Unit scales and integer
/// activations keep all products and partial sums exact in f32, so even the
/// final BF16 rounding can be checked against the GGUF CPU decoder.
#[test]
fn g16_iq2_patterns_match_cpu_exactly() {
    let ctx = ctx();
    if !use_g16_moe(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(71388);
    let ff = 256;
    let x: Vec<f32> = (0..ff).map(|_| rng.gen_range(-8..=8) as f32).collect();
    let act = Tensor::from_f32_as_bf16(&ctx, &x, &[ff]).unwrap();
    let sel = Tensor::zeros(&ctx, &[1], DType::U32).unwrap();
    let score = Tensor::from_f32(&ctx, &[1.0], &[1]).unwrap();
    for (ty, grids, sign_bits) in [
        (GgmlType::Iq2Xxs, 256usize, 7),
        (GgmlType::Iq2Xs, 512, 7),
        (GgmlType::Iq2S, 1024, 8),
    ] {
        let patterns = grids << sign_bits;
        let h = patterns / 32;
        let mut raw = vec![0u8; h * ty.block_bytes()];
        for (r, block) in raw.chunks_exact_mut(ty.block_bytes()).enumerate() {
            put_f16(block, 0, 1.0);
            for ib in 0..8 {
                let mut signs = 0u32;
                for l in 0..4 {
                    // An odd stride permutes this power-of-two range.
                    let i = ((r * 32 + ib * 4 + l) * 32009) % patterns;
                    let at = 2 + ib * 8;
                    match ty {
                        GgmlType::Iq2Xxs => {
                            block[at + l] = i as u8;
                            signs |= ((i >> 8) as u32) << (7 * l);
                        }
                        GgmlType::Iq2Xs => {
                            let p = at + 2 * l;
                            block[p..p + 2].copy_from_slice(&(i as u16).to_le_bytes());
                        }
                        _ => {
                            // Low grid bytes, sign bytes, then two high grid
                            // bits per group. Zero scale nibbles mean one.
                            block[2 + 4 * ib + l] = i as u8;
                            block[34 + 4 * ib + l] = (i >> 10) as u8;
                            block[66 + ib] |= (((i >> 8) & 3) as u8) << (2 * l);
                        }
                    }
                }
                if ty == GgmlType::Iq2Xxs {
                    let at = 6 + ib * 8;
                    block[at..at + 4].copy_from_slice(&signs.to_le_bytes());
                }
            }
        }
        let w = QWeight::from_bytes(&ctx, &raw, ty, ff, h).unwrap();
        let out = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_down(&ctx, p, &w, ff, h, &act, &sel, &score, None, &out, 1, 1).unwrap();
        });
        let cpu = decode(ty, &raw);
        let got = out.to_f32().unwrap();
        for (r, row) in cpu.chunks_exact(ff).enumerate() {
            let want = round_bf16(dot(row, &x));
            assert_eq!(got[r].to_bits(), want.to_bits(), "{ty:?} row {r}");
        }
    }
}

/// Fused BF16 hyper-connection read (`hc_read_gguf` with BF16 down/inject/up)
/// matches the f32 CPU reference and is bit-exact across `m = 1..=4`.
#[test]
fn hc_read_bf16_matches_cpu_and_is_row_count_invariant() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7162);
    let (h, g, r, ni) = (128usize, 4usize, 256usize, 5usize);
    let wide = g * h;
    let eps = 1e-6f32;
    let w_bias = 1.0f32;

    let (norm_v, t_norm) = bf16_input(&ctx, &mut rng, wide);
    let raw_down = random_blocks(&mut rng, GgmlType::Bf16, r * wide);
    let raw_inj = random_blocks(&mut rng, GgmlType::Bf16, ni * wide);
    let raw_up = random_blocks(&mut rng, GgmlType::Bf16, wide * r);
    let w_down = QWeight::from_bytes(&ctx, &raw_down, GgmlType::Bf16, wide, r).unwrap();
    let w_inj = QWeight::from_bytes(&ctx, &raw_inj, GgmlType::Bf16, wide, ni).unwrap();
    let w_up = QWeight::from_bytes(&ctx, &raw_up, GgmlType::Bf16, r, wide).unwrap();
    let (c_down, c_inj, c_up) = (
        decode(GgmlType::Bf16, &raw_down),
        decode(GgmlType::Bf16, &raw_inj),
        decode(GgmlType::Bf16, &raw_up),
    );
    let (hyper_all, t_hyper_all) = bf16_input(&ctx, &mut rng, 4 * wide);

    let mut single_mixed = Vec::new();
    let mut single_inj = Vec::new();
    for row in 0..4usize {
        let th = t_hyper_all.view(row * wide, &[wide]).unwrap();
        let td = Tensor::zeros(&ctx, &[r], DType::BF16).unwrap();
        let ti = Tensor::zeros(&ctx, &[ni], DType::BF16).unwrap();
        let tr = Tensor::zeros(&ctx, &[g], DType::F32).unwrap();
        let tm = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_read_gguf(
                &ctx,
                p,
                &th,
                &t_norm,
                &w_down,
                Some(&w_inj),
                &w_up,
                &td,
                &ti,
                &tr,
                &tm,
                h,
                g,
                eps,
                w_bias,
                1,
            )
            .unwrap();
        });
        let hx = &hyper_all[row * wide..(row + 1) * wide];
        let mut hn = vec![0f32; wide];
        let mut invs = vec![0f32; g];
        for s in 0..g {
            let ss: f64 =
                hx[s * h..(s + 1) * h].iter().map(|&v| f64::from(v).powi(2)).sum();
            invs[s] = 1.0 / ((ss / h as f64) as f32 + eps).sqrt();
            for j in 0..h {
                hn[s * h + j] = hx[s * h + j] * invs[s] * (w_bias + norm_v[s * h + j]);
            }
        }
        let mut act = vec![0f32; r];
        for i in 0..r {
            let d = round_bf16(dot(&c_down[i * wide..(i + 1) * wide], &hn)) / g as f32;
            act[i] = round_bf16(d / (1.0 + (-d).exp()));
        }
        let expect_inj: Vec<f32> = (0..ni)
            .map(|i| round_bf16(dot(&c_inj[i * wide..(i + 1) * wide], &hn)))
            .collect();
        assert_close(&tr.to_f32().unwrap(), &invs, 1e-4, 1e-4);
        assert_close(&td.to_f32().unwrap(), &act, 1e-2, 2e-2);
        assert_close(&ti.to_f32().unwrap(), &expect_inj, 1e-2, 2e-2);
        let gpu_act = td.to_f32().unwrap();
        let mut expect_mixed = vec![0f32; h];
        for (j, mixed) in expect_mixed.iter_mut().enumerate() {
            let mut acc = 0f32;
            for s in 0..g {
                let idx = s * h + j;
                let logit = round_bf16(dot(&c_up[idx * r..(idx + 1) * r], &gpu_act));
                let sig = 1.0 / (1.0 + (-logit).exp());
                acc += sig * round_bf16(hn[idx]);
            }
            *mixed = round_bf16(acc / g as f32);
        }
        assert_close(&tm.to_f32().unwrap(), &expect_mixed, 1e-2, 2e-2);
        single_mixed.extend_from_slice(tm.raw_bytes());
        single_inj.extend_from_slice(ti.raw_bytes());
    }
    for m in 2..=4usize {
        let th = t_hyper_all.view(0, &[m * wide]).unwrap();
        let td = Tensor::zeros(&ctx, &[m * r], DType::BF16).unwrap();
        let ti = Tensor::zeros(&ctx, &[m * ni], DType::BF16).unwrap();
        let tr = Tensor::zeros(&ctx, &[m * g], DType::F32).unwrap();
        let tm = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_read_gguf(
                &ctx,
                p,
                &th,
                &t_norm,
                &w_down,
                Some(&w_inj),
                &w_up,
                &td,
                &ti,
                &tr,
                &tm,
                h,
                g,
                eps,
                w_bias,
                m,
            )
            .unwrap();
        });
        assert_eq!(
            tm.raw_bytes(),
            &single_mixed[..m * h * 2],
            "hc_read_bf16 mixed m={m} differs from m=1"
        );
        assert_eq!(
            ti.raw_bytes(),
            &single_inj[..m * ni * 2],
            "hc_read_bf16 inj m={m} differs from m=1"
        );
    }
}

/// Fused matrix-unit prefill hyper-connection up-projection + stream mix
/// (`hc_up_mix_prefill_bf16`) matches the f32 CPU reference across K64, K16
/// tail, and ragged row counts.
#[cfg(target_os = "linux")]
#[test]
fn hc_up_mix_prefill_bf16_matches_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7163);
    for (m, h, g, r) in [
        (17usize, 64usize, 4usize, 64usize),
        (19, 64, 2, 64),
        (32, 64, 4, 80),
        (65, 128, 4, 256),
    ] {
        let wide = g * h;
        let (act_v, t_act) = bf16_input(&ctx, &mut rng, m * r);
        let (hn_v, t_hn) = bf16_input(&ctx, &mut rng, m * wide);
        let raw_up = random_blocks(&mut rng, GgmlType::Bf16, wide * r);
        let w_up = QWeight::from_bytes(&ctx, &raw_up, GgmlType::Bf16, r, wide).unwrap();
        let c_up = decode(GgmlType::Bf16, &raw_up);
        let t_mixed = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();

        run(&ctx, |p| {
            hc_up_mix_prefill_bf16(&ctx, p, &t_act, &w_up, &t_hn, &t_mixed, m, h, g)
                .unwrap();
        });

        let mut expect = vec![0f32; m * h];
        for row in 0..m {
            let a_row = &act_v[row * r..(row + 1) * r];
            let h_row = &hn_v[row * wide..(row + 1) * wide];
            for j in 0..h {
                let mut acc = 0f32;
                for s in 0..g {
                    let idx = s * h + j;
                    let logit = round_bf16(dot(&c_up[idx * r..(idx + 1) * r], a_row));
                    let sig = 1.0 / (1.0 + (-logit).exp());
                    acc += sig * h_row[idx];
                }
                expect[row * h + j] = round_bf16(acc / g as f32);
            }
        }
        assert_close(&t_mixed.to_f32().unwrap(), &expect, 2e-2, 2e-2);
    }
}

/// `hc_up_mix_prefill_bf16` at Qwen4's prefill shape. Prints the median and
/// best ms a call and an FNV-1a hash of the output bits: compare two full test
/// binaries (base and head), interleaved, so the Rust dispatch grid matches
/// the embedded SPIR-V. Equal hashes mean the builds are bit-identical on this
/// input.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn hc_up_mix_prefill_bf16_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7164);
    let (h, g, r) = (2048usize, 4usize, 256usize);
    let wide = g * h;
    let raw_up = random_blocks(&mut rng, GgmlType::Bf16, wide * r);
    let w_up = QWeight::from_bytes(&ctx, &raw_up, GgmlType::Bf16, r, wide).unwrap();
    for m in [128usize, 512, 2048] {
        let (_, t_act) = bf16_input(&ctx, &mut rng, m * r);
        let (_, t_hn) = bf16_input(&ctx, &mut rng, m * wide);
        let t_mixed = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
        let calls = 8192 / m;
        let mut ms = Vec::new();
        for rep in 0..40 {
            let pass = ctx.begin().unwrap();
            for _ in 0..calls {
                hc_up_mix_prefill_bf16(
                    &ctx, &pass, &t_act, &w_up, &t_hn, &t_mixed, m, h, g,
                )
                .unwrap();
            }
            let t = std::time::Instant::now();
            pass.commit_wait().unwrap();
            // The GPU clock ramps up over the first passes.
            if rep >= 10 {
                ms.push(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
            }
        }
        ms.sort_by(f64::total_cmp);
        let hash =
            t_mixed.to_f32().unwrap().iter().fold(0xcbf2_9ce4_8422_2325u64, |a, v| {
                (a ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3)
            });
        eprintln!(
            "AB hc_up_mix_bf16 m={m} median {:.4} best {:.4} ms hash {hash:016x}",
            ms[ms.len() / 2],
            ms[0]
        );
    }
}

/// Fused 8x8x8 BF16 cooperative-matrix prefill hyper-connection up-projection +
/// stream mix (`hc_up_mix_prefill_m8`) matches the f32 CPU reference for Q8_0
/// and BF16 weights across ragged row counts, `G < 4`, and scale-overflow
/// replay.
#[cfg(target_os = "linux")]
#[test]
fn hc_up_mix_prefill_m8_matches_cpu() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_bf16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7165);
    for ty in [GgmlType::Q8_0, GgmlType::Bf16] {
        for (m, h, g, r) in
            [(17usize, 32usize, 4usize, 64usize), (65, 64, 4, 256), (33, 64, 3, 96)]
        {
            let wide = g * h;
            let (act_v, t_act) = bf16_input(&ctx, &mut rng, m * r);
            let (hn_v, t_hn) = bf16_input(&ctx, &mut rng, m * wide);
            let raw_up = random_blocks(&mut rng, ty, wide * r);
            let w_up = QWeight::from_bytes(&ctx, &raw_up, ty, r, wide).unwrap();
            let c_up = decode(ty, &raw_up);
            let t_mixed = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();

            run(&ctx, |p| {
                hc_up_mix_prefill_m8(&ctx, p, &t_act, &w_up, &t_hn, &t_mixed, m, h, g)
                    .unwrap();
            });

            let mut expect = vec![0f32; m * h];
            for row in 0..m {
                let a_row = &act_v[row * r..(row + 1) * r];
                let h_row = &hn_v[row * wide..(row + 1) * wide];
                for j in 0..h {
                    let mut acc = 0f32;
                    for s in 0..g {
                        let idx = s * h + j;
                        let logit =
                            round_bf16(dot(&c_up[idx * r..(idx + 1) * r], a_row));
                        let sig = 1.0 / (1.0 + (-logit).exp());
                        acc += sig * h_row[idx];
                    }
                    expect[row * h + j] = round_bf16(acc / g as f32);
                }
            }
            assert_close(&t_mixed.to_f32().unwrap(), &expect, 2e-2, 2e-2);
        }
    }
}

/// Fused 8x8x8 BF16 cooperative-matrix prefill hyper-connection down-projection
/// and scaled SiLU (`hc_down_silu_prefill_m8`, 32x128 tile) matches the f32 CPU
/// reference for Q8_0 and BF16 weights across ragged M and R shapes.
#[cfg(target_os = "linux")]
#[test]
fn hc_down_silu_prefill_m8_matches_cpu() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_bf16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7166);
    for ty in [GgmlType::Q8_0, GgmlType::Bf16] {
        for (m, r, k, inv_g) in
            [(17usize, 130usize, 128usize, 0.25f32), (65, 256, 512, 0.25f32)]
        {
            let (hn_v, t_hn) = bf16_input(&ctx, &mut rng, m * k);
            let raw_down = random_blocks(&mut rng, ty, r * k);
            let w_down = QWeight::from_bytes(&ctx, &raw_down, ty, k, r).unwrap();
            let c_down = decode(ty, &raw_down);
            let t_act = Tensor::zeros(&ctx, &[m, r], DType::BF16).unwrap();

            run(&ctx, |p| {
                hc_down_silu_prefill_m8(&ctx, p, &t_hn, &w_down, &t_act, m, inv_g)
                    .unwrap();
            });

            let mut expect = vec![0f32; m * r];
            for row in 0..m {
                let h_row = &hn_v[row * k..(row + 1) * k];
                for j in 0..r {
                    let d = round_bf16(dot(&c_down[j * k..(j + 1) * k], h_row)) * inv_g;
                    expect[row * r + j] = round_bf16(d / (1.0 + (-d).exp()));
                }
            }
            assert_close(&t_act.to_f32().unwrap(), &expect, 2e-2, 2e-2);
        }
    }
}

/// 256-TG `Q8_0` decode/verify routed gate+up (`qg_g16_moe_gate_up2_q8_0`)
/// matches the f32 CPU reference and is bit-exact across `m = 1..=4`.
#[test]
fn moe_gate_up_q8_0_matches_cpu_and_is_row_count_invariant() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7164);
    let (k, ff, experts, used) = (512usize, 128usize, 6usize, 4usize);
    let raw_g = random_blocks(&mut rng, GgmlType::Q8_0, experts * ff * k);
    let raw_u = random_blocks(&mut rng, GgmlType::Q8_0, experts * ff * k);
    let wg =
        QWeight::from_bytes(&ctx, &raw_g, GgmlType::Q8_0, k, experts * ff).unwrap();
    let wu =
        QWeight::from_bytes(&ctx, &raw_u, GgmlType::Q8_0, k, experts * ff).unwrap();
    let (cg, cu) = (decode(GgmlType::Q8_0, &raw_g), decode(GgmlType::Q8_0, &raw_u));
    let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 4 * k);
    let sel: Vec<u32> = (0..4 * used).map(|i| (i % experts) as u32).collect();
    let tsel_all =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[4 * used], DType::U32)
            .unwrap();

    let mut single = Vec::new();
    for row in 0..4usize {
        let tx = tx_all.view(row * k, &[k]).unwrap();
        let ts = tsel_all.view(row * used, &[used]).unwrap();
        let act = Tensor::zeros(&ctx, &[used * ff], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &ts, &act, 1, used).unwrap()
        });
        let x = &x_all[row * k..(row + 1) * k];
        let mut expect = vec![0f32; used * ff];
        for s in 0..used {
            let e = sel[row * used + s] as usize;
            for f in 0..ff {
                let r = e * ff + f;
                let g = dot(&cg[r * k..(r + 1) * k], x);
                let u = dot(&cu[r * k..(r + 1) * k], x);
                expect[s * ff + f] = round_bf16((g / (1.0 + (-g).exp())) * u);
            }
        }
        assert_close(&act.to_f32().unwrap(), &expect, 2e-2, 2e-2);
        single.extend_from_slice(act.raw_bytes());
    }
    for m in 2..=4usize {
        let tx = tx_all.view(0, &[m * k]).unwrap();
        let ts = tsel_all.view(0, &[m * used]).unwrap();
        let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &ts, &act, m, used).unwrap()
        });
        assert_eq!(
            act.raw_bytes(),
            &single[..m * used * ff * 2],
            "moe_gate_up Q8_0 m={m} differs from m=1"
        );
    }
}

#[test]
fn moe_down_q8_0_matches_cpu_and_is_row_count_invariant() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7165);
    // Cover even and odd `used`, full and partial final 4-row workgroup (`H`),
    // out-of-range expert ID clamping, and None / F32 / BF16 shared gates.
    for (h, used, clamp_last) in [(128usize, 4usize, false), (126usize, 3usize, true)] {
        let (ff, experts) = (512usize, 6usize);
        let raw_d = random_blocks(&mut rng, GgmlType::Q8_0, experts * h * ff);
        let wd =
            QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q8_0, ff, experts * h).unwrap();
        let cd = decode(GgmlType::Q8_0, &raw_d);
        let max_m = 8usize;
        let (act_all, tact_all) = bf16_input(&ctx, &mut rng, max_m * used * ff);
        let mut sel: Vec<u32> =
            (0..max_m * used).map(|i| (i % experts) as u32).collect();
        if clamp_last {
            // Exercise out-of-range expert ID clamping to `experts - 1`.
            sel[used - 1] = (experts + 5) as u32;
            sel[3 * used + 1] = (experts + 11) as u32;
            sel[7 * used + 2] = (experts + 17) as u32;
        }
        let scores: Vec<f32> =
            (0..max_m * used).map(|_| rng.gen_range(0.05..0.4)).collect();
        let (sh_out_all, tsh_out_all) = bf16_input(&ctx, &mut rng, max_m * h);
        let sh_gate_f32: Vec<f32> =
            (0..max_m).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let sh_gate_bf16: Vec<f32> =
            sh_gate_f32.iter().map(|&v| round_bf16(v)).collect();
        let tsel_all = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[max_m * used],
            DType::U32,
        )
        .unwrap();
        let tsc_all = Tensor::from_f32(&ctx, &scores, &[max_m * used]).unwrap();
        let tsh_gate_f32 = Tensor::from_f32(&ctx, &sh_gate_f32, &[max_m]).unwrap();
        let tsh_gate_bf16 =
            Tensor::from_f32_as_bf16(&ctx, &sh_gate_f32, &[max_m]).unwrap();

        for shared_mode in [0u8, 1u8, 2u8] {
            let mut single = Vec::new();
            for row in 0..max_m {
                let ta = tact_all.view(row * used * ff, &[used * ff]).unwrap();
                let ts = tsel_all.view(row * used, &[used]).unwrap();
                let tsc = tsc_all.view(row * used, &[used]).unwrap();
                let tsh_o = tsh_out_all.view(row * h, &[h]).unwrap();
                let tsh_g = match shared_mode {
                    1 => Some(tsh_gate_f32.view(row, &[1]).unwrap()),
                    2 => Some(
                        Tensor::from_f32_as_bf16(&ctx, &[sh_gate_f32[row]], &[1])
                            .unwrap(),
                    ),
                    _ => None,
                };
                let shared = tsh_g.as_ref().map(|g| SharedAdd { out: &tsh_o, gate: g });
                let out = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    moe_down(&ctx, p, &wd, ff, h, &ta, &ts, &tsc, shared, &out, 1, used)
                        .unwrap()
                });
                let mut expect = vec![0f32; h];
                let sh_w = match shared_mode {
                    1 => 1.0 / (1.0 + (-sh_gate_f32[row]).exp()),
                    2 => 1.0 / (1.0 + (-sh_gate_bf16[row]).exp()),
                    _ => 0.0,
                };
                for (c, exp) in expect.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for s in 0..used {
                        let e = (sel[row * used + s] as usize).min(experts - 1);
                        let r = e * h + c;
                        let a_slice =
                            &act_all[(row * used + s) * ff..(row * used + s + 1) * ff];
                        let v = round_bf16(dot(&cd[r * ff..(r + 1) * ff], a_slice));
                        acc += scores[row * used + s] * v;
                    }
                    if shared_mode != 0 {
                        acc += sh_w * sh_out_all[row * h + c];
                    }
                    *exp = round_bf16(acc);
                }
                assert_close(&out.to_f32().unwrap(), &expect, 2e-2, 2e-2);
                single.extend_from_slice(out.raw_bytes());
            }
            for m in [2usize, 3, 4, 6, 8] {
                let ta = tact_all.view(0, &[m * used * ff]).unwrap();
                let ts = tsel_all.view(0, &[m * used]).unwrap();
                let tsc = tsc_all.view(0, &[m * used]).unwrap();
                let tsh_o = tsh_out_all.view(0, &[m * h]).unwrap();
                let tsh_g = match shared_mode {
                    1 => Some(tsh_gate_f32.view(0, &[m]).unwrap()),
                    2 => Some(tsh_gate_bf16.view(0, &[m]).unwrap()),
                    _ => None,
                };
                let shared = tsh_g.as_ref().map(|g| SharedAdd { out: &tsh_o, gate: g });
                let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    moe_down(&ctx, p, &wd, ff, h, &ta, &ts, &tsc, shared, &out, m, used)
                        .unwrap()
                });
                assert_eq!(
                    out.raw_bytes(),
                    &single[..m * h * 2],
                    "moe_down Q8_0 h={h} used={used} shared_mode={shared_mode} m={m} differs from m=1"
                );
            }
        }
    }
}

#[test]
fn wide_gemv_m5_to_m8_matches_m1_bit_for_bit() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(8192);
    let (k, max_m) = (512usize, 8usize);
    let (_, tx_all) = bf16_input(&ctx, &mut rng, max_m * k);
    for (ty, n) in [
        (GgmlType::Q4K, 128usize),
        (GgmlType::Q5K, 128usize),
        (GgmlType::Q6K, 128usize),
        (GgmlType::Q8_0, 128usize),
        (GgmlType::F32, 128usize),
        (GgmlType::Bf16, 128usize),
        (GgmlType::Bf16, 768usize),
    ] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let mut single = Vec::new();
        for row in 0..max_m {
            let tx = tx_all.view(row * k, &[k]).unwrap();
            let y = Tensor::zeros(&ctx, &[n], DType::F32).unwrap();
            run(&ctx, |p| gemv_sets(&ctx, p, &tx, &[(&w, &y)], 1, k, None).unwrap());
            single.extend_from_slice(y.raw_bytes());
        }
        for m in [5usize, 6, 7, 8] {
            assert!(gemv_supports_wide(&ctx, ty, k, n, m));
            let tx = tx_all.view(0, &[m * k]).unwrap();
            let y = Tensor::zeros(&ctx, &[m * n], DType::F32).unwrap();
            run(&ctx, |p| gemv_sets(&ctx, p, &tx, &[(&w, &y)], m, k, None).unwrap());
            assert_eq!(
                y.raw_bytes(),
                &single[..m * n * 4],
                "wide GEMV {ty:?} n={n} m={m} differs from m=1"
            );
        }
    }
}

/// Non-matrix-unit `moe_grouped_sgemm` keeps deterministic stable expert
/// grouping: 65 pairs routed to one expert with an out-of-range activation
/// (triggering FP32 fallback on its 64-row tile) must produce bit-identical
/// output across repeated runs.
#[test]
fn moe_grouped_sgemm_with_65_pairs_and_oob_activation_is_deterministic() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(7166);
    let (m, used, experts, k, ff, h) =
        (65usize, 1usize, 4usize, 256usize, 64usize, 64usize);
    let pairs = m * used;
    let raw_g = random_blocks(&mut rng, GgmlType::Q8_0, experts * ff * k);
    let raw_u = random_blocks(&mut rng, GgmlType::Q8_0, experts * ff * k);
    let raw_d = random_blocks(&mut rng, GgmlType::Q8_0, experts * h * ff);
    let wg =
        QWeight::from_bytes(&ctx, &raw_g, GgmlType::Q8_0, k, experts * ff).unwrap();
    let wu =
        QWeight::from_bytes(&ctx, &raw_u, GgmlType::Q8_0, k, experts * ff).unwrap();
    let wd =
        QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q8_0, ff, experts * h).unwrap();
    let (mut x_vals, _) = bf16_input(&ctx, &mut rng, m * k);
    // Out-of-range FP16 activation on row 0 forces the first 64-row tile into
    // FP32 fallback while row 64 sits alone in the tail tile.
    x_vals[0] = 1e5;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[m * k]).unwrap();
    let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
    let sel = vec![0u32; pairs];
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
            .unwrap();
    let scores = vec![0.5f32; pairs];
    let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();
    let sg = vec![0.0f32; m];
    let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
    let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, h).unwrap();

    let run_once = || -> Vec<u8> {
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &out,
                &sc,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        out.raw_bytes().to_vec()
    };
    let first = run_once();
    for iter in 1..6 {
        let again = run_once();
        assert_eq!(again, first, "moe_grouped_sgemm drifted on iteration {iter}");
    }
}

#[test]
fn moe_grouped_sgemm_rounds_up_to_bf16_before_swiglu() {
    let ctx = ctx();
    let (k, ff, h, experts, used) = (64usize, 64usize, 64usize, 1usize, 1usize);
    let mut gate_f = vec![0.0f32; ff * k];
    let mut up_f = vec![0.0f32; ff * k];
    // Row 0: gate dot = 1.0, up dot = 1.0 + 3/1024 = 1.0029296875.
    // Rounding up to BF16 gives 1.0 -> bf16(silu(1.0) * 1.0) == 0.73046875,
    // whereas skipping the BF16 round gives 0.734375.
    gate_f[0] = 1.0;
    up_f[0] = 1.0;
    up_f[1] = 1.0;
    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    };
    let wg = QWeight::from_bytes(&ctx, &to_bf16_bytes(&gate_f), GgmlType::Bf16, k, ff)
        .unwrap();
    let wu = QWeight::from_bytes(&ctx, &to_bf16_bytes(&up_f), GgmlType::Bf16, k, ff)
        .unwrap();
    let wd = QWeight::from_bytes(
        &ctx,
        &to_bf16_bytes(&vec![0.0f32; h * ff]),
        GgmlType::Bf16,
        ff,
        h,
    )
    .unwrap();

    for m in [1usize, 6, 10] {
        let mut x_vals = vec![0.0f32; m * k];
        for r in 0..m {
            x_vals[r * k] = 1.0;
            x_vals[r * k + 1] = 3.0 / 1024.0;
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[m * k]).unwrap();
        let tsh = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sel = vec![0u32; m * used];
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[m * used],
            DType::U32,
        )
        .unwrap();
        let tsc = Tensor::from_f32(&ctx, &vec![1.0f32; m * used], &[m * used]).unwrap();
        let tsg = Tensor::from_f32(&ctx, &vec![0.0f32; m], &[m]).unwrap();
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, m * used, experts, ff, h).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &out,
                &sc,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let act = sc.act.to_f32().unwrap();
        for r in 0..m {
            assert_eq!(
                act[r * ff],
                0.73046875f32,
                "m={m} row={r}: expected BF16-rounded up product 0.73046875"
            );
        }
    }
}

#[test]
fn q4_k_and_q5_k_sgemm_and_moe_preserve_exact_zero_weights() {
    let ctx = ctx();
    let (k, n) = (256usize, 256usize);
    // d = dmin = 1 + 2^-10 (0x3c01), scale = 3, min = 9, q = 3:
    // exact FP32 value is (3 * d) * 3 - (9 * d) == 0.0, whereas rounding
    // scale and min separately to FP16 before FMA yields 2^-8.
    let mut blk_q4 = [0u8; 144];
    blk_q4[0..2].copy_from_slice(&0x3c01u16.to_le_bytes());
    blk_q4[2..4].copy_from_slice(&0x3c01u16.to_le_bytes());
    blk_q4[4..8].fill(3);
    blk_q4[8..12].fill(9);
    blk_q4[12..16].fill(0x93);
    blk_q4[16..144].fill(0x33);
    let raw_q4: Vec<u8> =
        std::iter::repeat_n(&blk_q4[..], n).flatten().copied().collect();

    let mut blk_q5 = [0u8; 176];
    blk_q5[0..2].copy_from_slice(&0x3c01u16.to_le_bytes());
    blk_q5[2..4].copy_from_slice(&0x3c01u16.to_le_bytes());
    blk_q5[4..8].fill(3);
    blk_q5[8..12].fill(9);
    blk_q5[12..16].fill(0x93);
    blk_q5[48..176].fill(0x33);
    let raw_q5: Vec<u8> =
        std::iter::repeat_n(&blk_q5[..], n).flatten().copied().collect();

    for (ty, raw) in [(GgmlType::Q4K, &raw_q4), (GgmlType::Q5K, &raw_q5)] {
        let w = QWeight::from_bytes(&ctx, raw, ty, k, n).unwrap();
        let mut x_vals = vec![0.0f32; 16 * k];
        for r in 0..16 {
            x_vals[r * k] = 1.0;
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[16 * k]).unwrap();
        let out = Tensor::zeros(&ctx, &[16 * n], DType::BF16).unwrap();
        run(&ctx, |p| {
            sgemm_part(&ctx, p, &tx, &w, &out, 16, k, n, 0).unwrap();
        });
        for (idx, &v) in out.to_f32().unwrap().iter().enumerate() {
            assert_eq!(v, 0.0, "{ty:?} dense sgemm index {idx} must stay exact zero");
        }

        // Also check grouped MoE across both small-tile and 32-row regimes.
        let raw_d = vec![0u8; n * (k / 256) * ty.block_bytes()];
        let wd = QWeight::from_bytes(&ctx, &raw_d, ty, n, k).unwrap();
        for m in [1usize, 10] {
            let mut mx = vec![0.0f32; m * k];
            for r in 0..m {
                mx[r * k] = 1.0;
            }
            let tmx = Tensor::from_f32_as_bf16(&ctx, &mx, &[m * k]).unwrap();
            let tsh = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
            let sel = vec![0u32; m];
            let tsel =
                Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[m], DType::U32)
                    .unwrap();
            let tsc = Tensor::from_f32(&ctx, &vec![1.0f32; m], &[m]).unwrap();
            let tsg = Tensor::from_f32(&ctx, &vec![0.0f32; m], &[m]).unwrap();
            let mout = Tensor::zeros(&ctx, &[m * k], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, m, 1, n, k).unwrap();
            run(&ctx, |p| {
                moe_grouped_sgemm(
                    &ctx,
                    p,
                    &w,
                    &w,
                    &wd,
                    n,
                    k,
                    &tmx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tsh, gate: &tsg },
                    &mout,
                    &sc,
                    None,
                    m,
                    1,
                    1,
                )
                .unwrap();
            });
            for (idx, &v) in sc.act.to_f32().unwrap().iter().enumerate() {
                assert_eq!(
                    v, 0.0,
                    "{ty:?} grouped MoE m={m} act[{idx}] must stay exact zero"
                );
            }
        }
    }
}

/// Check the padded Q4_K ping-pong tile against its unpadded fallback.
/// The first N tile uses BF16 operands. The last tile must replay in FP32.
#[test]
fn sgemm_part_m8_q4k_pad_matches_cpu_and_t64_bits() {
    let ctx = ctx();
    if !ctx.matrix8_bf16()
        || !ctx.matrix8_f16()
        || !ctx.shader_int8()
        || ctx.max_workgroup_invocations() < 256
        || ctx.max_workgroup_shared_memory() < Q4K_M8_PAD_BYTES
    {
        return;
    }

    let mut rng = StdRng::seed_from_u64(7188);
    let (m, n, k) = (67usize, 69usize, 768usize);
    let (ldx, ldy, off) = (k + 8, n + 6, 3);
    let ty = GgmlType::Q4K;
    let mut raw = random_blocks(&mut rng, ty, n * k);
    let last = &mut raw[(n - 1) * ty.row_bytes(k).unwrap()..];
    last.fill(0);
    let mut x: Vec<_> =
        (0..m * ldx).map(|_| round_bf16(rng.gen_range(-1.0..1.0))).collect();
    // The very last high nibble has a scale above the FP32 replay threshold.
    // Rounding 2050 to BF16 would cancel the preceding block to zero.
    for (block, scale, sign) in [(1, 2048.0, 1.0), (2, 2050.0, -1.0)] {
        let base = block * ty.block_bytes();
        put_f16(last, base, scale);
        last[base + 15] = 1;
        last[base + 143] = 0x10;
        x[block * 256 + 255] = sign;
    }
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, ldx]).unwrap();
    let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
    let mut weights = decode(ty, &raw);
    for v in &mut weights[..64 * k] {
        *v = round_bf16(*v);
    }
    let packed: Vec<_> =
        x.chunks_exact(ldx).flat_map(|row| row[..k].iter().copied()).collect();
    let expect = crate::cpu_ref::gemm_nt(&packed, &weights, m, k, n);
    assert_eq!(expect[n - 1], -2.0);
    for dtype in [DType::BF16, DType::F32] {
        let dispatch = |name: &'static str| {
            let y = Tensor::zeros(&ctx, &[m, ldy], dtype).unwrap();
            run(&ctx, |p| {
                sgemm_part_dispatch(
                    &ctx,
                    p,
                    name,
                    false,
                    &tx,
                    &w,
                    &y,
                    m,
                    ldx,
                    ldy,
                    off,
                    usize::from(dtype == DType::BF16),
                )
                .unwrap();
            });
            y.to_f32().unwrap()
        };
        let base = dispatch("qg_sgemm_q4_k_m8_t64");
        let name = "qg_sgemm_q4_k_m8_pad_t64";
        let got = dispatch(name);
        for (i, (a, b)) in got.iter().zip(&base).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} {dtype:?} at {i}");
        }
        for (row, target) in got.chunks_exact(ldy).zip(expect.chunks_exact(n)) {
            assert!(row[..off].iter().chain(&row[off + n..]).all(|&v| v == 0.0));
            assert_close(&row[off..off + n], target, 5e-3, 5e-3);
        }
    }
}

#[test]
fn sgemm_part_m8_partial_n_col_off_and_f32_precision_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(8319);

    // 1. Direct _m8 coverage (!small: k=128 < 256, and also k=256 with
    //    n.div_ceil(128) * m.div_ceil(64) >= 16) with partial M, partial N
    //    (N % 128 != 0), and non-zero y_col_off.
    let (m, n, k, y_col_off, ldy) = (67usize, 1029usize, 256usize, 19usize, 1064usize);
    let (x_bf, tx) = bf16_input(&ctx, &mut rng, m * k);

    for ty in [
        GgmlType::Q8_0,
        GgmlType::Bf16,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Nl,
    ] {
        let raw = random_blocks(&mut rng, ty, n * k);
        let w = QWeight::from_bytes(&ctx, &raw, ty, k, n).unwrap();
        let w_f32 = decode(ty, &raw);

        let sentinel = 123.5f32;
        let out = Tensor::from_f32(&ctx, &vec![sentinel; m * ldy], &[m * ldy]).unwrap();
        run(&ctx, |p| {
            sgemm_part(&ctx, p, &tx, &w, &out, m, k, ldy, y_col_off).unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut active_got = Vec::with_capacity(m * n);
        let mut expect = Vec::with_capacity(m * n);
        for row in 0..m {
            let xr = &x_bf[row * k..(row + 1) * k];
            for col in 0..ldy {
                let g = got[row * ldy + col];
                if col < y_col_off || col >= y_col_off + n {
                    assert_eq!(
                        g,
                        sentinel,
                        "{ty:?} clobbered outside [{y_col_off}, {})",
                        y_col_off + n
                    );
                    continue;
                }
                let nc = col - y_col_off;
                active_got.push(g);
                expect.push(dot(&w_f32[nc * k..(nc + 1) * k], xr));
            }
        }
        let rms = (active_got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / active_got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 2e-3 * out_rms.max(1e-6),
            "{ty:?} partial-N {m}x{n}: rms {rms} of {out_rms}"
        );
        assert_close(&active_got, &expect, 0.03 * out_rms as f32 + 1e-3, 1.5e-2);
    }

    // 2. F32 weights must preserve FP32 precision for out-of-FP16-range values
    //    that would cancel if narrowed to BF16: [65536.0, -65537.0] . [1, 1] = -1.0.
    let mut w_f32_vals = vec![0.0f32; 32];
    w_f32_vals[0] = 65536.0;
    w_f32_vals[1] = -65537.0;
    let w_f32 = QWeight::from_bytes(
        &ctx,
        bytemuck::cast_slice(&w_f32_vals),
        GgmlType::F32,
        32,
        1,
    )
    .unwrap();
    let mut x1 = vec![0.0f32; 32];
    x1[0] = 1.0;
    x1[1] = 1.0;
    let tx1 = Tensor::from_f32_as_bf16(&ctx, &x1, &[32]).unwrap();
    let out1 = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();
    run(&ctx, |p| {
        sgemm_part(&ctx, p, &tx1, &w_f32, &out1, 1, 32, 1, 0).unwrap();
    });
    assert_eq!(out1.to_f32().unwrap()[0], -1.0);

    // 3. Q8_0 out-of-range scales (1024 and 1025 with quants +64 and -64) must
    //    trigger exact FP32 fallback on _m8 rather than narrowing to BF16:
    //    1024*64 + 1025*(-64) = 65536 - 65600 = -64.0.
    let mut q8_raw = vec![0u8; 2 * 34];
    q8_raw[0..2].copy_from_slice(&half::f16::from_f32(1024.0).to_bits().to_le_bytes());
    q8_raw[2] = 64i8 as u8;
    q8_raw[34..36]
        .copy_from_slice(&half::f16::from_f32(1025.0).to_bits().to_le_bytes());
    q8_raw[36] = (-64i8) as u8;
    let w_q8 = QWeight::from_bytes(&ctx, &q8_raw, GgmlType::Q8_0, 64, 1).unwrap();
    let mut x_q8 = vec![0.0f32; 64];
    x_q8[0] = 1.0;
    x_q8[32] = 1.0;
    let tx_q8 = Tensor::from_f32_as_bf16(&ctx, &x_q8, &[64]).unwrap();
    let out_q8 = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();
    run(&ctx, |p| {
        sgemm_part(&ctx, p, &tx_q8, &w_q8, &out_q8, 1, 64, 1, 0).unwrap();
    });
    assert_eq!(out_q8.to_f32().unwrap()[0], -64.0);
}

#[test]
fn moe_grouped_sgemm_m8_covers_all_types_skipped_expert_and_q8_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x9408_4032);
    let (experts, used, m) = (4usize, 2usize, 18usize);
    let pairs = m * used;
    let sel: Vec<u32> = (0..pairs)
        .map(|i| {
            if i < 20 {
                0
            } else if i < 28 {
                1
            } else {
                (i % experts) as u32
            }
        })
        .collect();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
            .unwrap();
    let scores: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.1..0.9)).collect();
    let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();

    // 1. All 10 supported quant types across gate_up + down, including partial
    //    N % 128 != 0 (ff = 132 / 260, hidden = 260 / 320) and skipped expert
    //    slot_of = 0xffffffffu zeroing.
    for (gu_ty, dn_ty, ff, hidden, down_cols) in [
        (GgmlType::Iq4Nl, GgmlType::Iq4Nl, 132usize, 288usize, 160usize),
        (GgmlType::Iq4Xs, GgmlType::Mxfp4, 132, 256, 160),
        (GgmlType::Q4K, GgmlType::Q5K, 256, 256, 256),
        (GgmlType::Q6K, GgmlType::Q8_0, 256, 256, 256),
        (GgmlType::Bf16, GgmlType::Bf16, 132, 288, 160),
        (GgmlType::Iq3Xxs, GgmlType::Iq3S, 132, 256, 256),
        (GgmlType::Iq3S, GgmlType::Iq3Xxs, 132, 256, 256),
    ] {
        let gate_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let up_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let down_raw = random_blocks(&mut rng, dn_ty, experts * hidden * down_cols);
        let w_gate =
            QWeight::from_bytes(&ctx, &gate_raw, gu_ty, hidden, experts * ff).unwrap();
        let w_up =
            QWeight::from_bytes(&ctx, &up_raw, gu_ty, hidden, experts * ff).unwrap();
        let w_down =
            QWeight::from_bytes(&ctx, &down_raw, dn_ty, down_cols, experts * hidden)
                .unwrap();
        let gate_f = decode(gu_ty, &gate_raw);
        let up_f = decode(gu_ty, &up_raw);
        let down_f = decode(dn_ty, &down_raw);

        let (x_bf, tx) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_bf, tsh) = bf16_input(&ctx, &mut rng, m * hidden);
        let sgate: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let tsg = Tensor::from_f32(&ctx, &sgate, &[m]).unwrap();
        let out = Tensor::zeros(&ctx, &[m * hidden], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &w_gate,
                &w_up,
                &w_down,
                ff,
                hidden,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &out,
                &sc,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut expect = vec![0.0f32; m * hidden];
        for r in 0..m {
            let xr = &x_bf[r * hidden..(r + 1) * hidden];
            let sg_w = 1.0 / (1.0 + (-sgate[r]).exp());
            for o in 0..hidden {
                expect[r * hidden + o] = sg_w * sh_bf[r * hidden + o];
            }
            for u_idx in 0..used {
                let p_idx = r * used + u_idx;
                let e = sel[p_idx] as usize;
                let mut act = vec![0.0f32; down_cols];
                for f in 0..ff {
                    let g = half::bf16::from_f32(dot(
                        &gate_f[((e * ff + f) * hidden)..][..hidden],
                        xr,
                    ))
                    .to_f32();
                    let u = half::bf16::from_f32(dot(
                        &up_f[((e * ff + f) * hidden)..][..hidden],
                        xr,
                    ))
                    .to_f32();
                    act[f] =
                        half::bf16::from_f32((g / (1.0 + (-g).exp())) * u).to_f32();
                }
                for o in 0..hidden {
                    let d = half::bf16::from_f32(dot(
                        &down_f[((e * hidden + o) * down_cols)..][..down_cols],
                        &act,
                    ))
                    .to_f32();
                    expect[r * hidden + o] += scores[p_idx] * d;
                }
            }
        }
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        // Native BF16 operands (7-bit mantissa) across two chained matmuls + SwiGLU
        // can reach ~0.55% RMS on high-precision Q6_K/Q8_0 weights; keep 0.5% for FP16.
        let tol = if ctx.matrix8_bf16() { 1.0e-2 } else { 5e-3 };
        assert!(
            rms <= tol * out_rms.max(1e-6),
            "moe_m8 ({gu_ty:?}/{dn_ty:?}): rms {rms} of {out_rms}"
        );
    }

    // 2. Skipped expert (slot_of[e] == 0xffffffffu) zeroes sc.act and sc.down.
    let (s_ff, s_h) = (64usize, 64usize);
    let z_raw = random_blocks(&mut rng, GgmlType::Q8_0, s_ff * s_h);
    let w_one = QWeight::from_bytes(&ctx, &z_raw, GgmlType::Q8_0, s_h, s_ff).unwrap();
    let (_, tx_s) = bf16_input(&ctx, &mut rng, 4 * s_h);
    let sel_s = vec![1u32; 4]; // expert 1 -> unmapped (u32::MAX)
    let tsel_s =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel_s), &[4], DType::U32)
            .unwrap();
    let slot_of = vec![0u32, u32::MAX];
    let tslot =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&slot_of), &[2], DType::U32)
            .unwrap();
    let sc_s = MoeGroupScratch::new(&ctx, 4, 2, s_ff, s_h).unwrap();
    // Pre-fill sc_s.act and sc_s.down with non-zero BF16 sentinels (1.5 = 0x3fc0).
    let fill_act = vec![0x3fc0u16; sc_s.act.numel()];
    let fill_down = vec![0x3fc0u16; sc_s.down.numel()];
    sc_s.act.write_bytes(bytemuck::cast_slice(&fill_act)).unwrap();
    sc_s.down.write_bytes(bytemuck::cast_slice(&fill_down)).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx,
            p,
            &w_one,
            &w_one,
            &w_one,
            s_ff,
            s_h,
            &tx_s,
            &tsel_s,
            &sc_s,
            Some(&tslot),
            4,
            1,
            2,
        )
        .unwrap();
    });
    for (idx, &v) in sc_s.act.to_f32().unwrap().iter().enumerate() {
        assert_eq!(v, 0.0, "skipped expert sc.act[{idx}] must be zero");
    }
    for (idx, &v) in sc_s.down.to_f32().unwrap().iter().enumerate() {
        assert_eq!(v, 0.0, "skipped expert sc.down[{idx}] must be zero");
    }

    // 3. Q8_0 finite-operand K-step overflow recovery:
    //    d=[1024, 1025, 1], q=[63, -63, 63], x=2 at k=0,32,64 -> 0.0 (not -2.0).
    let (qk, qn, qm) = (128usize, 64usize, 10usize);
    let mut q8_raw = vec![0u8; qn * (qk / 32) * 34];
    q8_raw[0..2].copy_from_slice(&half::f16::from_f32(1024.0).to_bits().to_le_bytes());
    q8_raw[2] = 63i8 as u8;
    q8_raw[34..36]
        .copy_from_slice(&half::f16::from_f32(1025.0).to_bits().to_le_bytes());
    q8_raw[36] = (-63i8) as u8;
    q8_raw[68..70].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    q8_raw[70] = 63i8 as u8;
    let w_q8 = QWeight::from_bytes(&ctx, &q8_raw, GgmlType::Q8_0, qk, qn).unwrap();
    let mut x_q8 = vec![0.0f32; qm * qk];
    for r in 0..qm {
        x_q8[r * qk] = 2.0;
        x_q8[r * qk + 32] = 2.0;
        x_q8[r * qk + 64] = 2.0;
    }
    let tx_q8 = Tensor::from_f32_as_bf16(&ctx, &x_q8, &[qm * qk]).unwrap();
    let sel_q8 = vec![0u32; qm];
    let tsel_q8 =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel_q8), &[qm], DType::U32)
            .unwrap();
    let sc_q8 = MoeGroupScratch::new(&ctx, qm, 1, qn, qk).unwrap();
    let w_q8_dn = QWeight::from_bytes(
        &ctx,
        &vec![0u8; qk * (qn / 32) * 34],
        GgmlType::Q8_0,
        qn,
        qk,
    )
    .unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx, p, &w_q8, &w_q8, &w_q8_dn, qn, qk, &tx_q8, &tsel_q8, &sc_q8, None,
            qm, 1, 1,
        )
        .unwrap();
    });
    let act_q8 = sc_q8.act.to_f32().unwrap();
    for r in 0..qm {
        assert_eq!(act_q8[r * qn], 0.0, "row {r} Q8_0 MoE overflow recovery failed");
    }

    // 4. BF16 subnormal/underflow recovery (< 2^-24) on both X and W_bf16,
    //    Q8_0 activation underflow (in-range d=256), and Q8_0 in-range-scale
    //    K-step product overflow (max_w * max_x * 32 >= 65504).
    let f32_to_bf16_u16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let make_bf16_w = |col0_vals: &[(usize, f32)]| -> QWeight {
        let mut raw = vec![0u16; qn * qk];
        for &(k, v) in col0_vals {
            raw[k] = f32_to_bf16_u16(v);
        }
        QWeight::from_bytes(&ctx, bytemuck::cast_slice(&raw), GgmlType::Bf16, qk, qn)
            .unwrap()
    };
    let w_bf16_dn =
        QWeight::from_bytes(&ctx, &vec![0u8; qk * qn * 2], GgmlType::Bf16, qn, qk)
            .unwrap();
    let w_gate_16 = make_bf16_w(&[(32, 1.0)]);

    // 4a. X[0] = 2^-30, W_up[0] = 2^15 -> up = 2^-15, silu(16)*up = 2^-11.
    let w_up_hi = make_bf16_w(&[(0, 32768.0)]);
    let mut x_sub = vec![0.0f32; qm * qk];
    for r in 0..qm {
        x_sub[r * qk] = 2.0f32.powi(-30);
        x_sub[r * qk + 32] = 16.0;
    }
    let tx_sub = Tensor::from_f32_as_bf16(&ctx, &x_sub, &[qm * qk]).unwrap();
    let sc_sub = MoeGroupScratch::new(&ctx, qm, 1, qn, qk).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx, p, &w_gate_16, &w_up_hi, &w_bf16_dn, qn, qk, &tx_sub, &tsel_q8,
            &sc_sub, None, qm, 1, 1,
        )
        .unwrap();
    });
    let expected_sub = 2.0f32.powi(-11);
    let act_sub = sc_sub.act.to_f32().unwrap();
    for r in 0..qm {
        assert!(
            (act_sub[r * qn] - expected_sub).abs() <= expected_sub * 0.02,
            "row {r} BF16 X underflow recovery: got {}, expected {expected_sub}",
            act_sub[r * qn]
        );
    }

    // 4b. Swapped: W_up[0] = 2^-30, X[0] = 2^15 -> up = 2^-15, silu(16)*up = 2^-11.
    let w_up_sub = make_bf16_w(&[(0, 2.0f32.powi(-30))]);
    let mut x_hi = vec![0.0f32; qm * qk];
    for r in 0..qm {
        x_hi[r * qk] = 32768.0;
        x_hi[r * qk + 32] = 16.0;
    }
    let tx_hi = Tensor::from_f32_as_bf16(&ctx, &x_hi, &[qm * qk]).unwrap();
    let sc_wsub = MoeGroupScratch::new(&ctx, qm, 1, qn, qk).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx, p, &w_gate_16, &w_up_sub, &w_bf16_dn, qn, qk, &tx_hi, &tsel_q8,
            &sc_wsub, None, qm, 1, 1,
        )
        .unwrap();
    });
    let act_wsub = sc_wsub.act.to_f32().unwrap();
    for r in 0..qm {
        assert!(
            (act_wsub[r * qn] - expected_sub).abs() <= expected_sub * 0.02,
            "row {r} BF16 W underflow recovery: got {}, expected {expected_sub}",
            act_wsub[r * qn]
        );
    }

    // 4c. Q8_0 in-range scale d=256, q=127 (w=32512) with X[0..31] = 2^-25 -> up ~ 0.0310.
    let mut q8_sub_raw = vec![0u8; qn * (qk / 32) * 34];
    q8_sub_raw[0..2]
        .copy_from_slice(&half::f16::from_f32(256.0).to_bits().to_le_bytes());
    q8_sub_raw[2..34].fill(127u8);
    let w_q8_sub =
        QWeight::from_bytes(&ctx, &q8_sub_raw, GgmlType::Q8_0, qk, qn).unwrap();
    let mut q8_gate16_raw = vec![0u8; qn * (qk / 32) * 34];
    q8_gate16_raw[34..36]
        .copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    q8_gate16_raw[36] = 16u8;
    let w_q8_gate16 =
        QWeight::from_bytes(&ctx, &q8_gate16_raw, GgmlType::Q8_0, qk, qn).unwrap();
    let mut x_q8_sub = vec![0.0f32; qm * qk];
    for r in 0..qm {
        for k in 0..32 {
            x_q8_sub[r * qk + k] = 2.0f32.powi(-25);
        }
        x_q8_sub[r * qk + 32] = 1.0;
    }
    let tx_q8_sub = Tensor::from_f32_as_bf16(&ctx, &x_q8_sub, &[qm * qk]).unwrap();
    let sc_q8_sub = MoeGroupScratch::new(&ctx, qm, 1, qn, qk).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx,
            p,
            &w_q8_gate16,
            &w_q8_sub,
            &w_q8_dn,
            qn,
            qk,
            &tx_q8_sub,
            &tsel_q8,
            &sc_q8_sub,
            None,
            qm,
            1,
            1,
        )
        .unwrap();
    });
    let expected_q8_sub = 16.0 * (32.0 * 32512.0 * 2.0f32.powi(-25));
    let act_q8_sub = sc_q8_sub.act.to_f32().unwrap();
    for r in 0..qm {
        assert!(
            (act_q8_sub[r * qn] - expected_q8_sub).abs() <= expected_q8_sub * 0.02,
            "row {r} Q8_0 X underflow recovery: got {}, expected {expected_q8_sub}",
            act_q8_sub[r * qn]
        );
    }

    // 4d. Q8_0 in-range scale d=64 (<= 511), q[0..15]=+64, q[16..31]=-64,
    //     X[0..15]=2.015625, X[16..31]=2.0 -> up=1024, silu(16)*up=16384
    //     (exercises max_w * max_x * 32 >= 65504 full-K FP32 replay).
    let mut q8_prod_raw = vec![0u8; qn * (qk / 32) * 34];
    q8_prod_raw[0..2]
        .copy_from_slice(&half::f16::from_f32(64.0).to_bits().to_le_bytes());
    q8_prod_raw[2..18].fill(64u8);
    q8_prod_raw[18..34].fill((-64i8) as u8);
    let w_q8_prod =
        QWeight::from_bytes(&ctx, &q8_prod_raw, GgmlType::Q8_0, qk, qn).unwrap();
    let mut x_q8_prod = vec![0.0f32; qm * qk];
    for r in 0..qm {
        for k in 0..16 {
            x_q8_prod[r * qk + k] = 2.015625;
            x_q8_prod[r * qk + 16 + k] = 2.0;
        }
        x_q8_prod[r * qk + 32] = 1.0;
    }
    let tx_q8_prod = Tensor::from_f32_as_bf16(&ctx, &x_q8_prod, &[qm * qk]).unwrap();
    let sc_q8_prod = MoeGroupScratch::new(&ctx, qm, 1, qn, qk).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx,
            p,
            &w_q8_gate16,
            &w_q8_prod,
            &w_q8_dn,
            qn,
            qk,
            &tx_q8_prod,
            &tsel_q8,
            &sc_q8_prod,
            None,
            qm,
            1,
            1,
        )
        .unwrap();
    });
    let act_q8_prod = sc_q8_prod.act.to_f32().unwrap();
    for r in 0..qm {
        assert!(
            (act_q8_prod[r * qn] - 16384.0).abs() <= 256.0,
            "row {r} Q8_0 in-range-scale product overflow recovery: got {}, expected 16384.0",
            act_q8_prod[r * qn]
        );
    }

    // 4e. Mixed flagged/unflagged cancelling K-steps (in-order accumulator parity):
    //     step 0: +512 and a 2^-30 activation paired with 0 (flagged)
    //     step 1: -512 (unflagged) -> cancels step 0 to 0 in order
    //     step 2: 2^-30 * 1024 = 2^-20 (flagged)
    //     step 3: 0 (plus w_gate[96]=8, x[96]=2 -> silu(16)=16, keeping
    //             max_w * max_x * 32 = 512 * 2 * 32 = 32768 < 65504 on up)
    //     In-order result: silu(16) * 2^-20 = 2^-16; out-of-order would cancel
    //     (512 + 2^-20) - 512 to 0.
    let w_gate_m = make_bf16_w(&[(96, 8.0)]);
    let w_up_m = make_bf16_w(&[(0, 512.0), (32, -512.0), (64, 1024.0)]);
    let mut x_m = vec![0.0f32; 32 * qk];
    for r in 0..32 {
        x_m[r * qk] = 1.0;
        x_m[r * qk + 1] = 2.0f32.powi(-30);
        x_m[r * qk + 32] = 1.0;
        x_m[r * qk + 64] = 2.0f32.powi(-30);
        x_m[r * qk + 96] = 2.0;
    }
    let tx_m = Tensor::from_f32_as_bf16(&ctx, &x_m, &[32 * qk]).unwrap();
    let tsel_m =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[0u32; 32]), &[32], DType::U32)
            .unwrap();
    let sc_m = MoeGroupScratch::new(&ctx, 32, 1, qn, qk).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx, p, &w_gate_m, &w_up_m, &w_bf16_dn, qn, qk, &tx_m, &tsel_m, &sc_m,
            None, 32, 1, 1,
        )
        .unwrap();
    });
    let expected_m = 2.0f32.powi(-16);
    let act_m = sc_m.act.to_f32().unwrap();
    for r in 0..32 {
        assert!(
            (act_m[r * qn] - expected_m).abs() <= expected_m * 0.02,
            "row {r} mixed flagged/unflagged in-order replay: got {}, expected {expected_m}",
            act_m[r * qn]
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn iq4_moe_decode_spirv_has_no_float16_capability() {
    const CAP_FLOAT16: u32 = 9;
    let kernels = [
        "qg_moe_gate_up_iq4_xs",
        "qg_moe_gate_up2_iq4_xs",
        "qg_moe_down_iq4_xs",
        "qg_moe_down2_iq4_xs",
        "qg_moe_gate_up_iq4_nl",
        "qg_moe_gate_up2_iq4_nl",
        "qg_moe_down_iq4_nl",
        "qg_moe_down2_iq4_nl",
    ];
    for name in kernels {
        let bytes = crate::metal::kernel_spirv(name).unwrap_or_else(|| {
            panic!("kernel {name} missing from Vulkan SPIR-V table")
        });
        assert!(
            !crate::metal::spirv_needs_matrix_units(bytes).unwrap(),
            "kernel {name} declares a matrix-unit/bfloat16 SPIR-V capability"
        );
        assert!(bytes.len() >= 20 && bytes.len().is_multiple_of(4));
        let mut at = 20;
        while at + 8 <= bytes.len() {
            let first = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let cap = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
            if first & 0xffff != 17 || (first >> 16) != 2 {
                break;
            }
            assert_ne!(
                cap, CAP_FLOAT16,
                "kernel {name} must not declare OpCapability Float16"
            );
            at += 8;
        }
    }
}

#[test]
fn iq4_moe_decode_scales_before_product_without_overflow() {
    let ctx = ctx();
    let (k, n) = (256usize, 8usize);
    // BF16 activation 2^126 (0x7e80), FP16 scale 2^-14 (0x0400), code 15
    // (LUT value 113): scale-before-product gives finite 113 * 2^112 (~5.8673e35),
    // whereas unscaled dot before scaling overflows to inf (and inf * 0 -> NaN).
    let expected = 113.0f32 * 2.0f32.powi(112);

    // IQ4_NL: 8 blocks of 18 bytes per row; block 0 has d = 2^-14, q[0] = 15 (113).
    // w_one has block 1 (x[32] = 1.0) with d = 1.0 (0x3c00), q[0] = 8 (+1).
    let mut row_nl = vec![0u8; (k / 32) * 18];
    row_nl[0..2].copy_from_slice(&0x0400u16.to_le_bytes());
    row_nl[2] = 0x0f;
    let raw_nl: Vec<u8> =
        std::iter::repeat_n(&row_nl[..], n).flatten().copied().collect();

    let mut row_nl_one = vec![0u8; (k / 32) * 18];
    row_nl_one[18..20].copy_from_slice(&0x3c00u16.to_le_bytes());
    row_nl_one[20] = 0x08;
    let raw_nl_one: Vec<u8> =
        std::iter::repeat_n(&row_nl_one[..], n).flatten().copied().collect();

    // IQ4_XS: 1 block of 136 bytes per row; sh = 0xAAAA sets ls[ib] = 32 (dl = 0)
    // for every sub-block; sl = 0x01 sets ls[0] = 33 (dl[0] = +d), q[0] = 15 (113).
    let mut row_xs = [0u8; 136];
    row_xs[0..2].copy_from_slice(&0x0400u16.to_le_bytes());
    row_xs[2..4].copy_from_slice(&0xaaaau16.to_le_bytes());
    row_xs[4] = 0x01; // ls[0] = 33 -> dl[0] = +d, ls[1..7] = 32 -> dl = 0
    row_xs[8] = 0x0f;
    let raw_xs: Vec<u8> =
        std::iter::repeat_n(&row_xs[..], n).flatten().copied().collect();

    let mut row_xs_one = [0u8; 136];
    row_xs_one[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    row_xs_one[2..4].copy_from_slice(&0xaaaau16.to_le_bytes());
    row_xs_one[4] = 0x10; // ls[1] = 33 -> dl[1] = +1.0, ls[0,2..7] = 32 -> dl = 0
    row_xs_one[24] = 0x08; // ib=1, byte 0, low nibble = 8 (+1)
    let raw_xs_one: Vec<u8> =
        std::iter::repeat_n(&row_xs_one[..], n).flatten().copied().collect();

    let mut x_vals = vec![0.0f32; k];
    x_vals[0] = 2.0f32.powi(126);
    x_vals[32] = 1.0;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_vals, &[k]).unwrap();
    let sel = Tensor::from_bytes(&ctx, bytemuck::cast_slice(&[0u32]), &[1], DType::U32)
        .unwrap();
    let scores = Tensor::from_f32(&ctx, &[1.0f32], &[1]).unwrap();

    for (ty, raw, raw_one) in [
        (GgmlType::Iq4Nl, &raw_nl, &raw_nl_one),
        (GgmlType::Iq4Xs, &raw_xs, &raw_xs_one),
    ] {
        let w = QWeight::from_bytes(&ctx, raw, ty, k, n).unwrap();
        let w_one = QWeight::from_bytes(&ctx, raw_one, ty, k, n).unwrap();

        let down_out = Tensor::zeros(&ctx, &[n], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_down(&ctx, p, &w, k, n, &tx, &sel, &scores, None, &down_out, 1, 1)
                .unwrap();
        });
        for (idx, &v) in down_out.to_f32().unwrap().iter().enumerate() {
            assert!(
                v.is_finite() && (v - expected).abs() <= expected * 0.02,
                "{ty:?} moe_down[{idx}] = {v}, expected ~{expected}"
            );
        }

        // gate = 1.0, up = ~5.8673e35 -> silu(1.0) * up (~4.289e35), finite.
        let exp_gu = (1.0f32 / (1.0f32 + (-1.0f32).exp())) * expected;
        let gu_out = Tensor::zeros(&ctx, &[n], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &w_one, &w, n, &tx, &sel, &gu_out, 1, 1).unwrap();
        });
        for (idx, &v) in gu_out.to_f32().unwrap().iter().enumerate() {
            assert!(
                v.is_finite() && (v - exp_gu).abs() <= exp_gu * 0.02,
                "{ty:?} moe_gate_up(one, w)[{idx}] = {v}, expected ~{exp_gu}"
            );
        }

        // gate = ~5.8673e35, up = 1.0 -> silu(gate) * 1.0 (~5.8673e35), finite.
        let gu_out2 = Tensor::zeros(&ctx, &[n], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &w, &w_one, n, &tx, &sel, &gu_out2, 1, 1).unwrap();
        });
        for (idx, &v) in gu_out2.to_f32().unwrap().iter().enumerate() {
            assert!(
                v.is_finite() && (v - expected).abs() <= expected * 0.02,
                "{ty:?} moe_gate_up(w, one)[{idx}] = {v}, expected ~{expected}"
            );
        }
    }
}

#[test]
fn hc_inject_rmsnorm_inj_q8_0_matches_unfused_and_cpu() {
    use crate::kernels::hc::{hc_inject_bf16, rmsnorm_grouped_bf16};

    let ctx = MetalContext::new().unwrap();
    let eps = 1e-6f32;
    let w_bias = 1.0f32;

    for (h, g, m) in [(128usize, 4usize, 5usize), (2048usize, 4usize, 17usize)] {
        let wide = g * h;
        let hyper_init: Vec<f32> =
            (0..m * wide).map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05).collect();
        let branch_v: Vec<f32> =
            (0..m * h).map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.04).collect();
        let prev_inj_v: Vec<f32> =
            (0..m * g).map(|i| (((i * 13 + 1) % 19) as f32 - 9.0) * 0.15).collect();
        let norm_v: Vec<f32> =
            (0..wide).map(|i| (((i * 5 + 2) % 17) as f32 - 8.0) * 0.03).collect();

        // Build Q8_0 inject weights [g, wide].
        let mut raw_inj = Vec::with_capacity(g * (wide / 32) * 34);
        let mut inj_f32 = Vec::with_capacity(g * wide);
        for row in 0..g {
            for b in 0..(wide / 32) {
                let d_f16 = half::f16::from_f32(
                    0.01 + ((row * 31 + b * 7) % 13) as f32 * 0.004,
                );
                let d = d_f16.to_f32();
                raw_inj.extend_from_slice(&d_f16.to_bits().to_le_bytes());
                for j in 0..32 {
                    let q = (((row * 17 + b * 23 + j * 5) % 19) as i32 - 9) as i8;
                    raw_inj.push(q as u8);
                    inj_f32.push(d * f32::from(q));
                }
            }
        }
        let inj_w =
            QWeight::from_bytes(&ctx, &raw_inj, GgmlType::Q8_0, wide, g).unwrap();

        // Reference: unfused hc_inject_bf16 + rmsnorm_grouped_bf16 + CPU dot for inj.
        let t_hyper_ref =
            Tensor::from_f32_as_bf16(&ctx, &hyper_init, &[m, wide]).unwrap();
        let t_branch = Tensor::from_f32_as_bf16(&ctx, &branch_v, &[m, h]).unwrap();
        let t_prev_ref = Tensor::from_f32_as_bf16(&ctx, &prev_inj_v, &[m, g]).unwrap();
        let t_norm = Tensor::from_f32_as_bf16(&ctx, &norm_v, &[wide]).unwrap();
        let t_hn_ref = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_inject_bf16(&ctx, p, &t_hyper_ref, &t_branch, &t_prev_ref, h, g)
                .unwrap();
            p.memory_barrier().unwrap();
            rmsnorm_grouped_bf16(
                &ctx,
                p,
                &t_hyper_ref,
                &t_norm,
                &t_hn_ref,
                h,
                g,
                eps,
                w_bias,
            )
            .unwrap();
        });

        // Fused transition with in-place prev_inj == out_inj aliasing.
        let t_hyper_fused =
            Tensor::from_f32_as_bf16(&ctx, &hyper_init, &[m, wide]).unwrap();
        let t_inj_fused = Tensor::from_f32_as_bf16(&ctx, &prev_inj_v, &[m, g]).unwrap();
        let t_hn_fused = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_inject_rmsnorm_inj_q8_0(
                &ctx,
                p,
                &t_hyper_fused,
                &t_branch,
                &t_inj_fused,
                &t_norm,
                &inj_w,
                &t_hn_fused,
                &t_inj_fused,
                h,
                g,
                eps,
                w_bias,
                m,
            )
            .unwrap();
        });

        assert_eq!(
            t_hyper_fused.raw_bytes(),
            t_hyper_ref.raw_bytes(),
            "fused hyper must be bit-identical to hc_inject_bf16 (h={h}, m={m})"
        );
        assert_eq!(
            t_hn_fused.raw_bytes(),
            t_hn_ref.raw_bytes(),
            "fused hn must be bit-identical to rmsnorm_grouped_bf16 (h={h}, m={m})"
        );
        let hn_vals = t_hn_ref.to_f32().unwrap();
        let got_inj = t_inj_fused.to_f32().unwrap();
        for r in 0..m {
            for o in 0..g {
                let mut ref_dot = 0.0f64;
                for c in 0..wide {
                    ref_dot += f64::from(hn_vals[r * wide + c])
                        * f64::from(inj_f32[o * wide + c]);
                }
                let expected = half::bf16::from_f32(ref_dot as f32).to_f32();
                let diff = (got_inj[r * g + o] - expected).abs();
                let tol = expected.abs() * 0.01 + 1e-3;
                assert!(
                    diff <= tol,
                    "fused inj[{r},{o}] h={h}: got={} expected={expected} diff={diff}",
                    got_inj[r * g + o]
                );
            }
        }

        // Also test rmsnorm_grouped_inj_q8_0 (no preceding inject).
        let t_hn_only = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
        let t_inj_only = Tensor::zeros(&ctx, &[m, g], DType::BF16).unwrap();
        run(&ctx, |p| {
            rmsnorm_grouped_inj_q8_0(
                &ctx,
                p,
                &t_hyper_ref,
                &t_norm,
                &inj_w,
                &t_hn_only,
                &t_inj_only,
                h,
                g,
                eps,
                w_bias,
                m,
            )
            .unwrap();
        });
        assert_eq!(t_hn_only.raw_bytes(), t_hn_ref.raw_bytes());
        assert_eq!(t_inj_only.raw_bytes(), t_inj_fused.raw_bytes());

        // Compare against the staged dequant_q8_0 -> BF16 -> matmul path as well:
        // fused keeps exact F32 `d * q` precision (matching decode), so it agrees
        // with the BF16-rounded staged GEMM within BF16 weight rounding tolerance.
        let t_w_bf16 = Tensor::zeros(&ctx, &[g, wide], DType::BF16).unwrap();
        let t_inj_staged = Tensor::zeros(&ctx, &[m, g], DType::BF16).unwrap();
        run(&ctx, |p| {
            dequant_bf16(&ctx, p, &inj_w, &t_w_bf16).unwrap();
            p.memory_barrier().unwrap();
            crate::kernels::gemm::gemm_bf16_nt_prefill(
                &ctx,
                p,
                &t_hn_ref,
                &t_w_bf16,
                &t_inj_staged,
            )
            .unwrap();
        });
        let staged_inj = t_inj_staged.to_f32().unwrap();
        for (idx, (&fused, &staged)) in got_inj.iter().zip(&staged_inj).enumerate() {
            let tol = staged.abs() * 0.02 + 2e-2;
            assert!(
                (fused - staged).abs() <= tol,
                "fused vs staged inj[{idx}] h={h}: fused={fused} staged={staged}"
            );
        }
    }

    // Unequal-stride overlapping prev_inj/out_inj (g = 2, ni = 4, m = 2) must be rejected.
    {
        let (h, g, ni, m) = (64usize, 2usize, 4usize, 2usize);
        let wide = g * h;
        let raw_inj = vec![0u8; ni * (wide / 32) * 34];
        let inj_w =
            QWeight::from_bytes(&ctx, &raw_inj, GgmlType::Q8_0, wide, ni).unwrap();
        let t_hyper = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
        let t_branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
        let t_norm = Tensor::zeros(&ctx, &[wide], DType::BF16).unwrap();
        let t_hn = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
        let t_aliased = Tensor::zeros(&ctx, &[m, ni], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        let err = hc_inject_rmsnorm_inj_q8_0(
            &ctx, &pass, &t_hyper, &t_branch, &t_aliased, &t_norm, &inj_w, &t_hn,
            &t_aliased, h, g, eps, w_bias, m,
        );
        assert!(err.is_err(), "unequal-stride prev_inj/out_inj alias must be rejected");

        // Output overlapping read-only norm weights must also be rejected.
        let t_norm_alias = t_hn.view(0, &[wide]).unwrap();
        let t_prev = Tensor::zeros(&ctx, &[m, g], DType::BF16).unwrap();
        let t_out_inj = Tensor::zeros(&ctx, &[m, ni], DType::BF16).unwrap();
        assert!(
            hc_inject_rmsnorm_inj_q8_0(
                &ctx,
                &pass,
                &t_hyper,
                &t_branch,
                &t_prev,
                &t_norm_alias,
                &inj_w,
                &t_hn,
                &t_out_inj,
                h,
                g,
                eps,
                w_bias,
                m,
            )
            .is_err(),
            "out_hn overlapping norm must be rejected"
        );
        assert!(
            rmsnorm_grouped_inj_q8_0(
                &ctx,
                &pass,
                &t_hyper,
                &t_norm_alias,
                &inj_w,
                &t_hn,
                &t_out_inj,
                h,
                g,
                eps,
                w_bias,
                m,
            )
            .is_err(),
            "rmsnorm_grouped_inj_q8_0 out_hn overlapping norm must be rejected"
        );
    }
}

#[test]
fn g16_gemv_q8_r16_and_bf16_narrow_match_cpu_and_m1_to_m4_bitwise() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x9901_4080);

    // 1. Q8_0 16-lane/row GEMV across small/exact/odd K and multi-set outputs,
    // verifying CPU accuracy and bit-identical m=1 vs m=4 results.
    for (n0, n1, k) in
        [(33usize, 17usize, 32usize), (64, 49, 512), (129, 33, 544), (256, 64, 2048)]
    {
        let mut x_raw = vec![0.0f32; 4 * k];
        for v in &mut x_raw {
            *v = round_bf16(rng.gen_range(-1.5..1.5));
        }
        let make_q8 = |rows: usize, rng: &mut StdRng| -> (QWeight, Vec<f32>) {
            let nb = k / 32;
            let mut raw = Vec::with_capacity(rows * nb * 34);
            let mut ref_w = Vec::with_capacity(rows * k);
            for _ in 0..rows * nb {
                let d_f16 = half::f16::from_f32(rng.gen_range(0.005..0.05));
                let d = d_f16.to_f32();
                raw.extend_from_slice(&d_f16.to_le_bytes());
                for _ in 0..32 {
                    let q: i8 = rng.gen_range(-127..=127);
                    raw.push(q as u8);
                    ref_w.push(d * q as f32);
                }
            }
            (QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, rows).unwrap(), ref_w)
        };
        let (w0, ref0) = make_q8(n0, &mut rng);
        let (w1, ref1) = make_q8(n1, &mut rng);
        let tx4 = Tensor::from_f32_as_bf16(&ctx, &x_raw, &[4, k]).unwrap();
        let y0_m4 = Tensor::zeros(&ctx, &[4, n0], DType::F32).unwrap();
        let y1_m4 = Tensor::zeros(&ctx, &[4, n1], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemv_sets(&ctx, p, &tx4, &[(&w0, &y0_m4), (&w1, &y1_m4)], 4, k, None)
                .unwrap()
        });
        let got0_m4 = y0_m4.to_f32().unwrap();
        let got1_m4 = y1_m4.to_f32().unwrap();

        for row in 0..4 {
            let tx1 =
                Tensor::from_f32_as_bf16(&ctx, &x_raw[row * k..(row + 1) * k], &[1, k])
                    .unwrap();
            let y0_m1 = Tensor::zeros(&ctx, &[1, n0], DType::F32).unwrap();
            let y1_m1 = Tensor::zeros(&ctx, &[1, n1], DType::BF16).unwrap();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &tx1, &[(&w0, &y0_m1), (&w1, &y1_m1)], 1, k, None)
                    .unwrap()
            });
            let got0_m1 = y0_m1.to_f32().unwrap();
            let got1_m1 = y1_m1.to_f32().unwrap();
            assert_eq!(
                &got0_m4[row * n0..(row + 1) * n0],
                &got0_m1[..],
                "Q8_0 m=4 vs m=1 F32 bit-drift at row={row} k={k}"
            );
            assert_eq!(
                &got1_m4[row * n1..(row + 1) * n1],
                &got1_m1[..],
                "Q8_0 m=4 vs m=1 BF16 bit-drift at row={row} k={k}"
            );
            let xr = &x_raw[row * k..(row + 1) * k];
            let cpu0: Vec<f32> =
                (0..n0).map(|r| dot(&ref0[r * k..(r + 1) * k], xr)).collect();
            let cpu1: Vec<f32> = (0..n1)
                .map(|r| round_bf16(dot(&ref1[r * k..(r + 1) * k], xr)))
                .collect();
            assert_close(&got0_m1, &cpu0, 1e-2, 2e-2);
            assert_close(&got1_m1, &cpu1, 2e-2, 3e-2);
        }
    }

    // 2. Narrow BF16 32-lane/row GEMV (N <= 640, K >= 512) across exact 512,
    // 32-tail (544), 256-tail (768), and 2048, plus multi-set (512 + 128 = 640).
    for (n0, n1, k) in
        [(33usize, 17usize, 512usize), (256, 33, 544), (128, 65, 768), (512, 128, 2048)]
    {
        let mut x_raw = vec![0.0f32; 4 * k];
        for v in &mut x_raw {
            *v = round_bf16(rng.gen_range(-1.0..1.0));
        }
        let make_bf = |rows: usize, rng: &mut StdRng| -> (QWeight, Vec<f32>) {
            let vals: Vec<f32> =
                (0..rows * k).map(|_| round_bf16(rng.gen_range(-1.0..1.0))).collect();
            let bytes: Vec<u8> =
                vals.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
            (QWeight::from_bytes(&ctx, &bytes, GgmlType::Bf16, k, rows).unwrap(), vals)
        };
        let (w0, ref0) = make_bf(n0, &mut rng);
        let (w1, ref1) = make_bf(n1, &mut rng);
        let tx4 = Tensor::from_f32_as_bf16(&ctx, &x_raw, &[4, k]).unwrap();
        let y0_m4 = Tensor::zeros(&ctx, &[4, n0], DType::F32).unwrap();
        let y1_m4 = Tensor::zeros(&ctx, &[4, n1], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemv_sets(&ctx, p, &tx4, &[(&w0, &y0_m4), (&w1, &y1_m4)], 4, k, None)
                .unwrap()
        });
        let got0_m4 = y0_m4.to_f32().unwrap();
        let got1_m4 = y1_m4.to_f32().unwrap();

        for row in 0..4 {
            let tx1 =
                Tensor::from_f32_as_bf16(&ctx, &x_raw[row * k..(row + 1) * k], &[1, k])
                    .unwrap();
            let y0_m1 = Tensor::zeros(&ctx, &[1, n0], DType::F32).unwrap();
            let y1_m1 = Tensor::zeros(&ctx, &[1, n1], DType::BF16).unwrap();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &tx1, &[(&w0, &y0_m1), (&w1, &y1_m1)], 1, k, None)
                    .unwrap()
            });
            let got0_m1 = y0_m1.to_f32().unwrap();
            let got1_m1 = y1_m1.to_f32().unwrap();
            assert_eq!(
                &got0_m4[row * n0..(row + 1) * n0],
                &got0_m1[..],
                "BF16 narrow m=4 vs m=1 F32 bit-drift at row={row} k={k}"
            );
            assert_eq!(
                &got1_m4[row * n1..(row + 1) * n1],
                &got1_m1[..],
                "BF16 narrow m=4 vs m=1 BF16 bit-drift at row={row} k={k}"
            );
            let xr = &x_raw[row * k..(row + 1) * k];
            let cpu0: Vec<f32> =
                (0..n0).map(|r| dot(&ref0[r * k..(r + 1) * k], xr)).collect();
            let cpu1: Vec<f32> = (0..n1)
                .map(|r| round_bf16(dot(&ref1[r * k..(r + 1) * k], xr)))
                .collect();
            assert_close(&got0_m1, &cpu0, 1e-2, 2e-2);
            assert_close(&got1_m1, &cpu1, 2e-2, 3e-2);
        }
    }
}

/// Deterministic `qg_moe_group` and `qg_moe_group_slots` (24-slice `uint16_t`
/// fast path for `E <= 256 && 256 <= n <= 65534`, plus fallback outside those
/// bounds) must produce bit-identical pair order and tile descriptors to a CPU
/// stable counting sort across every boundary and workgroup stride.
#[test]
fn moe_group_sliced_matches_cpu_stable_sort_across_boundaries() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x24_65534);
    type SlicedCase = (usize, usize, usize, bool, usize, Option<u32>);
    let cases: &[SlicedCase] = &[
        (255, 256, 32, false, 1024, None), // below sliced threshold (fallback)
        (256, 256, 32, false, 1024, None), // exact sliced entry
        (4096, 256, 32, false, 1024, None), // 512p regime
        (16384, 256, 32, false, 1024, None), // 2048p regime
        (4096, 256, 32, true, 1024, None), // slots indirection
        (4096, 256, 32, false, 64, None),  // low workgroup stride < 128
        (65534, 1, 64, false, 1024, Some(0)), // max single even expert (no 16-bit carry)
        (65534, 2, 64, false, 1024, Some(1)), // max single odd expert (high 16-bit lane)
        (65535, 16, 64, false, 1024, None),   // above 65534 (fallback)
        (512, 257, 32, false, 1024, None),    // E > 256 (fallback)
        (4096, 154, 32, false, 1024, None),   // pruned expert counts
        (4096, 255, 32, true, 1024, None),    // pruned, odd, slots indirection
    ];
    for &(n, experts, cap, use_slots, max_wg, fixed_e) in cases {
        let sel: Vec<u32> = (0..n)
            .map(|i| match fixed_e {
                Some(e) => e,
                None if i % 97 == 0 => (experts + 5) as u32, // OOB clamp check
                None => rng.gen_range(0..experts as u32),
            })
            .collect();
        let n_slots = experts.div_ceil(2).max(1);
        let slot_vec: Vec<u32> =
            (0..experts)
                .map(|e| {
                    if e % 3 == 0 { (n_slots + 1) as u32 } else { (e % n_slots) as u32 }
                })
                .collect();

        // CPU stable counting sort reference.
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); experts];
        for (p, &raw_e) in sel.iter().enumerate() {
            let e = (raw_e as usize).min(experts - 1);
            buckets[e].push(p as u32);
        }
        let mut want_pairs = Vec::with_capacity(n);
        let mut want_tiles = Vec::new();
        for (e, b) in buckets.iter().enumerate() {
            let at = want_pairs.len() as u32;
            want_pairs.extend_from_slice(b);
            let id = if use_slots {
                if !b.is_empty() && (slot_vec[e] as usize) < n_slots {
                    slot_vec[e]
                } else {
                    u32::MAX
                }
            } else {
                e as u32
            };
            let mut s = 0usize;
            while s < b.len() {
                want_tiles.push(id);
                want_tiles.push(at + s as u32);
                want_tiles.push(cap.min(b.len() - s) as u32);
                s += cap;
            }
        }
        let want_tc = (want_tiles.len() / 3) as u32;

        let u32_bytes = |xs: &[u32]| -> Vec<u8> {
            xs.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let t_sel =
            Tensor::from_bytes(&ctx, &u32_bytes(&sel), &[n], DType::U32).unwrap();
        let t_slots = use_slots.then(|| {
            Tensor::from_bytes(&ctx, &u32_bytes(&slot_vec), &[experts], DType::U32)
                .unwrap()
        });
        let sc = MoeGroupScratch::new(&ctx, n, experts, 1, 1).unwrap();
        run(&ctx, |p| {
            dispatch_moe_group(
                &ctx,
                p,
                &t_sel,
                &sc,
                t_slots.as_ref(),
                n,
                experts,
                n_slots,
                cap,
                max_wg,
                false,
            )
            .unwrap();
        });
        let got_pairs = sc.pairs.to_u32().unwrap();
        let got_tc = sc.tile_count.to_u32().unwrap()[0];
        let got_tiles = sc.tiles.to_u32().unwrap();
        assert_eq!(
            got_tc, want_tc,
            "tile_count mismatch (n={n}, E={experts}, slots={use_slots}, max_wg={max_wg})"
        );
        assert_eq!(
            &got_tiles[..want_tiles.len()],
            &want_tiles[..],
            "tiles mismatch (n={n}, E={experts}, slots={use_slots}, max_wg={max_wg})"
        );
        assert_eq!(
            got_pairs, want_pairs,
            "pairs mismatch (n={n}, E={experts}, slots={use_slots}, max_wg={max_wg})"
        );
    }
}

#[test]
fn moe_kquant_and_iq4_xs_stream_match_cpu_across_row_counts() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x9902_5120);

    // 1. Streaming gate_up2 (Q4_K, Q5_K, IQ4_XS): odd F, m = 1 and m = 4,
    //    k = 512 (single sb iteration) and k = 1024 (multi-iteration sb += 2).
    for k in [512usize, 1024usize] {
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Iq4Xs] {
            let (ff, experts, used) = (37usize, 5usize, 3usize);
            let raw_g = random_blocks(&mut rng, ty, experts * ff * k);
            let raw_u = random_blocks(&mut rng, ty, experts * ff * k);
            let wg = QWeight::from_bytes(&ctx, &raw_g, ty, k, experts * ff).unwrap();
            let wu = QWeight::from_bytes(&ctx, &raw_u, ty, k, experts * ff).unwrap();
            let cg = decode(ty, &raw_g);
            let cu = decode(ty, &raw_u);
            let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 4 * k);
            let sel: Vec<u32> =
                (0..4 * used).map(|i| ((i * 3 + 1) % experts) as u32).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[4 * used],
                DType::U32,
            )
            .unwrap();

            for m in [1usize, 4usize] {
                let tx = tx_all.view(0, &[m * k]).unwrap();
                let ts = tsel.view(0, &[m * used]).unwrap();
                let out = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
                run(&ctx, |p| {
                    moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &ts, &out, m, used).unwrap()
                });
                let got = out.to_f32().unwrap();
                let mut want = vec![0.0f32; m * used * ff];
                for slot in 0..m * used {
                    let row = slot / used;
                    let e = sel[slot] as usize;
                    let xr = &x_all[row * k..(row + 1) * k];
                    for r in 0..ff {
                        let off = (e * ff + r) * k;
                        let g = round_bf16(dot(&cg[off..off + k], xr));
                        let u = round_bf16(dot(&cu[off..off + k], xr));
                        want[slot * ff + r] = round_bf16((g / (1.0 + (-g).exp())) * u);
                    }
                }
                assert_close(&got, &want, 2e-2, 4e-2);
            }
        }
    }

    // 2. Streaming down2 (Q4_K, Q5_K): F = 512, odd H and odd/even used,
    // with and without shared expert (F32 and BF16 gates), m = 1 and m = 4.
    for ty in [GgmlType::Q4K, GgmlType::Q5K] {
        for (h, used) in [(130usize, 7usize), (64usize, 8usize)] {
            let (ff, experts) = (512usize, 6usize);
            let raw_d = random_blocks(&mut rng, ty, experts * h * ff);
            let wd = QWeight::from_bytes(&ctx, &raw_d, ty, ff, experts * h).unwrap();
            let cd = decode(ty, &raw_d);
            let (act_all, tact_all) = bf16_input(&ctx, &mut rng, 4 * used * ff);
            let sel: Vec<u32> =
                (0..4 * used).map(|i| ((i * 5 + 2) % experts) as u32).collect();
            let scores: Vec<f32> =
                (0..4 * used).map(|_| rng.gen_range(0.05..0.3)).collect();
            let (sh_all, tsh_all) = bf16_input(&ctx, &mut rng, 4 * h);
            let sg_f32: Vec<f32> = (0..4).map(|_| rng.gen_range(-1.5..1.5)).collect();
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[4 * used],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[4 * used]).unwrap();
            let tsg_f32 = Tensor::from_f32(&ctx, &sg_f32, &[4]).unwrap();
            let tsg_bf16 = Tensor::from_f32_as_bf16(&ctx, &sg_f32, &[4]).unwrap();

            for (m, shared_mode) in [(1usize, 0u8), (4, 1), (4, 2)] {
                let ta = tact_all.view(0, &[m * used * ff]).unwrap();
                let ts = tsel.view(0, &[m * used]).unwrap();
                let sc = tsc.view(0, &[m * used]).unwrap();
                let sh_o = tsh_all.view(0, &[m * h]).unwrap();
                let sh_g = match shared_mode {
                    1 => Some(tsg_f32.view(0, &[m]).unwrap()),
                    2 => Some(tsg_bf16.view(0, &[m]).unwrap()),
                    _ => None,
                };
                let shared = sh_g.as_ref().map(|g| SharedAdd { out: &sh_o, gate: g });
                let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    moe_down(&ctx, p, &wd, ff, h, &ta, &ts, &sc, shared, &out, m, used)
                        .unwrap()
                });
                let got = out.to_f32().unwrap();
                let mut want = vec![0.0f32; m * h];
                for row in 0..m {
                    for r in 0..h {
                        let mut acc = 0.0f32;
                        for s in 0..used {
                            let slot = row * used + s;
                            let e = sel[slot] as usize;
                            let off = (e * h + r) * ff;
                            let a_off = slot * ff;
                            acc += scores[slot]
                                * round_bf16(dot(
                                    &cd[off..off + ff],
                                    &act_all[a_off..a_off + ff],
                                ));
                        }
                        if shared_mode > 0 {
                            let gl = if shared_mode == 2 {
                                round_bf16(sg_f32[row])
                            } else {
                                sg_f32[row]
                            };
                            acc += (1.0 / (1.0 + (-gl).exp())) * sh_all[row * h + r];
                        }
                        want[row * h + r] = round_bf16(acc);
                    }
                }
                assert_close(&got, &want, 2e-2, 4e-2);
            }
        }
    }

    // 3. Per-weight scale-before-product exact zero-weight cancellation for
    //    Q4_K and Q5_K at k = 512 (`qg_moe_gate_up2_{q4_k,q5_k}`):
    //    gate block has d = dm = 65504, sc0 = 1, m0 = 3, q = 3 -> w = 0 exactly.
    //    With X[0] = 128, X[4] = 2^-17 and up = 1/128 at those columns, the
    //    stored activation must be exact 0.0 (not nonzero from separated sums).
    for ty in [GgmlType::Q4K, GgmlType::Q5K] {
        let (k, ff) = (512usize, 1usize);
        let blk_bytes = if ty == GgmlType::Q4K { 144usize } else { 176usize };
        let q_off = if ty == GgmlType::Q4K { 16usize } else { 48usize };
        let mut raw_g = vec![0u8; 2 * blk_bytes];
        let mut raw_u = vec![0u8; 2 * blk_bytes];
        let max_f16 = half::f16::from_f32(65504.0).to_le_bytes();
        let inv128_f16 = half::f16::from_f32(1.0 / 128.0).to_le_bytes();
        raw_g[0..2].copy_from_slice(&max_f16);
        raw_g[2..4].copy_from_slice(&max_f16);
        raw_g[4] = 1u8; // sc0 = 1
        raw_g[8] = 3u8; // m0 = 3
        raw_g[q_off..q_off + 32].fill(0x03u8); // low nibbles = 3 -> 65504*1*3 - 65504*3 = 0
        raw_u[0..2].copy_from_slice(&inv128_f16);
        raw_u[4] = 1u8;
        raw_u[q_off..q_off + 32].fill(0x01u8); // w_up = 1/128
        let wg = QWeight::from_bytes(&ctx, &raw_g, ty, k, ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, ty, k, ff).unwrap();
        let mut x = vec![0.0f32; k];
        x[0] = 128.0;
        x[4] = 2.0f32.powi(-17);
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).unwrap();
        let sel = [0u32];
        let tsel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[1], DType::U32)
                .unwrap();
        let out = Tensor::zeros(&ctx, &[ff], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &out, 1, 1).unwrap()
        });
        let got = out.to_f32().unwrap()[0];
        assert_eq!(
            got, 0.0,
            "{ty:?} zero-weight gate_up2 must return exact 0.0, got {got}"
        );
    }

    // 4. Scale-before-product non-overflow and 0 * Inf -> NaN prevention at
    //    k = 512 (`qg_moe_gate_up2_{iq4_xs,q4_k,q5_k}`):
    //    - IQ4_XS: X[0] = 2^126, d = 2^-14, ls = 33 (dl = 2^-14), q[0] = 15 (113)
    //      must stay finite (no pre-scale overflow); ls = 32 (dl = 0), q[0] = 0 (-127)
    //      must return exact 0.0 (no 0 * -Inf = NaN).
    //    - Q4_K / Q5_K: X[0..8] = 2^126, d = 2^-14, sc0 = 1, dm = 0, q[0] = 15/31
    //      must stay finite; sc0 = 0, dm = 0 must return exact 0.0 (no NaN).
    {
        let (k, ff) = (512usize, 2usize);
        let mut raw_g = vec![0u8; ff * 2 * 136];
        let mut raw_u = vec![0u8; ff * 2 * 136];
        let d_small = half::f16::from_f32(2.0f32.powi(-14)).to_le_bytes();
        let d_one = half::f16::from_f32(1.0).to_le_bytes();
        // Gate rows 0 & 1: all 8 sub-blocks default to ls = 32 (dl = 0.0 via
        // scales_h = 0xaaaa), except sub-block 1 (ls = 33 -> dl = 1.0) picking
        // X[32] = 1.0 with code 8 (+1.0). Sub-block 0 exercises 0 * Inf = 0 on X[0]=2^126.
        for r in 0..ff {
            let gb = r * 2 * 136;
            raw_g[gb..gb + 2].copy_from_slice(&d_one);
            raw_g[gb + 2..gb + 4].copy_from_slice(&0xaaaau16.to_le_bytes());
            raw_g[gb + 4] = 0x10u8; // ib0 low4 = 0 (ls=32), ib1 low4 = 1 (ls=33)
            raw_g[gb + 8] = 0x00u8; // ib0 q[0] = 0 (-127) with dl = 0.0
            raw_g[gb + 8 + 16] = 0x08u8; // ib1 q[0] (k=32) = 8 (+1.0) -> gate = 1.0
        }
        // Up row 0: ib0 d = 2^-14, ls = 33 (dl = 2^-14), q[0] = 15 (+113) -> up = 113 * 2^112 (finite!).
        // All other sub-blocks have ls = 32 (dl = 0.0).
        let ub0 = 0;
        raw_u[ub0..ub0 + 2].copy_from_slice(&d_small);
        raw_u[ub0 + 2..ub0 + 4].copy_from_slice(&0xaaaau16.to_le_bytes());
        raw_u[ub0 + 4] = 0x01u8; // ib0 ls = 33
        raw_u[ub0 + 8] = 0x0fu8; // q[0] = 15 (+113)
        // Up row 1: all sub-blocks ls = 32 (dl = 0.0), q[0] = 0 (-127) -> exact 0.0 (no NaN!).
        let ub1 = 2 * 136;
        raw_u[ub1..ub1 + 2].copy_from_slice(&d_small);
        raw_u[ub1 + 2..ub1 + 4].copy_from_slice(&0xaaaau16.to_le_bytes());
        raw_u[ub1 + 4] = 0x00u8;
        raw_u[ub1 + 8] = 0x00u8;
        let wg = QWeight::from_bytes(&ctx, &raw_g, GgmlType::Iq4Xs, k, ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, GgmlType::Iq4Xs, k, ff).unwrap();
        let mut x = vec![0.0f32; k];
        x[0] = 2.0f32.powi(126);
        x[32] = 1.0;
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).unwrap();
        let sel = [0u32];
        let tsel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[1], DType::U32)
                .unwrap();
        let out = Tensor::zeros(&ctx, &[ff], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &out, 1, 1).unwrap()
        });
        let got = out.to_f32().unwrap();
        let expect0 =
            round_bf16((1.0 / (1.0 + (-1.0f32).exp())) * (113.0 * 2.0f32.powi(112)));
        assert!(
            got[0].is_finite() && (got[0] - expect0).abs() <= expect0 * 0.02,
            "IQ4_XS k=512 scale-before-product overflow: got[0]={:e}, expect={expect0:e}",
            got[0]
        );
        assert_eq!(
            got[1], 0.0,
            "IQ4_XS k=512 dl=0 must return 0.0 (not NaN), got {}",
            got[1]
        );
    }
    for ty in [GgmlType::Q4K, GgmlType::Q5K] {
        let (k, ff) = (512usize, 2usize);
        let blk_bytes = if ty == GgmlType::Q4K { 144usize } else { 176usize };
        let q_off = if ty == GgmlType::Q4K { 16usize } else { 48usize };
        let mut raw_g = vec![0u8; ff * 2 * blk_bytes];
        let mut raw_u = vec![0u8; ff * 2 * blk_bytes];
        let d_one = half::f16::from_f32(1.0).to_le_bytes();
        let d_small = half::f16::from_f32(2.0f32.powi(-14)).to_le_bytes();
        // Gate rows 0 & 1: sub-block 0 has sc0 = 0, m0 = 0 (zero weights on X[0..8] = 2^126!),
        // sub-block 1 (k=32..63) has sc1 = 1, q[32] = 1 -> gate = 1.0 on X[32] = 1.0.
        for r in 0..ff {
            let gb = r * 2 * blk_bytes;
            raw_g[gb..gb + 2].copy_from_slice(&d_one);
            raw_g[gb + 5] = 1u8; // sc1 = 1 (sub-block 1 = high nibbles of qs[0..32])
            raw_g[gb + q_off] = 0x10u8; // high nibble at index 0 (k=32) = 1 -> gate = 1.0
        }
        // Up row 0: d = 2^-14, sc0 = 1, dm = 0, q[0] = 15 (Q4K) or 31 (Q5K) -> finite 15/31 * 2^112.
        raw_u[0..2].copy_from_slice(&d_small);
        raw_u[4] = 1u8; // sc0 = 1
        raw_u[q_off] = 0x0fu8; // low nibble = 15
        if ty == GgmlType::Q5K {
            raw_u[16] = 0x01u8; // high bit 0 for k=0 -> q[0] = 31
        }
        // Up row 1: d = 2^-14, sc0 = 0, dm = 0 with 8 lanes of X = 2^126 -> exact 0.0 (no NaN!).
        let ub1 = 2 * blk_bytes;
        raw_u[ub1..ub1 + 2].copy_from_slice(&d_small);
        raw_u[ub1 + q_off..ub1 + q_off + 8].fill(0x0fu8);
        let wg = QWeight::from_bytes(&ctx, &raw_g, ty, k, ff).unwrap();
        let wu = QWeight::from_bytes(&ctx, &raw_u, ty, k, ff).unwrap();
        let mut x = vec![0.0f32; k];
        x[..8].fill(2.0f32.powi(126));
        x[32] = 1.0;
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[k]).unwrap();
        let sel = [0u32];
        let tsel =
            Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[1], DType::U32)
                .unwrap();
        let out = Tensor::zeros(&ctx, &[ff], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &out, 1, 1).unwrap()
        });
        let got = out.to_f32().unwrap();
        let q0 = if ty == GgmlType::Q4K { 15.0f32 } else { 31.0f32 };
        let expect0 =
            round_bf16((1.0 / (1.0 + (-1.0f32).exp())) * (q0 * 2.0f32.powi(112)));
        assert!(
            got[0].is_finite() && (got[0] - expect0).abs() <= expect0 * 0.02,
            "{ty:?} k=512 scale-before-product overflow: got[0]={:e}, expect={expect0:e}",
            got[0]
        );
        assert_eq!(
            got[1], 0.0,
            "{ty:?} k=512 sc=0 must return 0.0 (not NaN), got {}",
            got[1]
        );
    }
}

#[test]
fn moe_grouped_sgemm_m8_preserves_fp16_cancellation_and_subnormal_replay() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() {
        return;
    }
    // 1. Q4_K and Q5_K FP16-exact cancellation across two superblocks (K=512):
    //    d0 = 32.0, d1 = 32.0625, scale = 1, min = 0, code = 1, x[0] = +1, x[256] = -1
    //    -> 32.0 - 32.0625 = -0.0625 (exact in FP16; would round to 0 in BF16).
    let (m, used, experts, ff, k) = (4usize, 1usize, 1usize, 32usize, 512usize);
    let sel = vec![0u32; m];
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[m], DType::U32).unwrap();
    let mut x = vec![0.0f32; m * k];
    for r in 0..m {
        x[r * k] = 1.0;
        x[r * k + 256] = -1.0;
    }
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m * k]).unwrap();
    for ty in [GgmlType::Q4K, GgmlType::Q5K] {
        let bb = ty.block_bytes();
        let qs_off = if ty == GgmlType::Q4K { 16usize } else { 48usize };
        let mut gu_raw = vec![0u8; ff * 2 * bb];
        let mut up_raw = vec![0u8; ff * 2 * bb];
        for r in 0..ff {
            // Superblock 0: d = 32.0, sc[0] = 1, m[0] = 0, q[0] = 1 -> w[0] = +32.0
            let b0 = (r * 2) * bb;
            put_f16(&mut gu_raw, b0, 32.0);
            gu_raw[b0 + 4] = 1;
            gu_raw[b0 + qs_off] = 1;
            // Superblock 1: d = 32.0625, sc[0] = 1, m[0] = 0, q[0] = 1 -> w[256] = +32.0625
            let b1 = (r * 2 + 1) * bb;
            put_f16(&mut gu_raw, b1, 32.0625);
            gu_raw[b1 + 4] = 1;
            gu_raw[b1 + qs_off] = 1;
            // Up: w[0] = 1.0, rest 0 -> up dot = 1.0
            put_f16(&mut up_raw, b0, 1.0);
            up_raw[b0 + 4] = 1;
            up_raw[b0 + qs_off] = 1;
        }
        let w_gate = QWeight::from_bytes(&ctx, &gu_raw, ty, k, ff).unwrap();
        let w_up = QWeight::from_bytes(&ctx, &up_raw, ty, k, ff).unwrap();
        let w_dn = QWeight::from_bytes(&ctx, &vec![0u8; k * 2 * bb], ty, k, k).unwrap();
        let sc = MoeGroupScratch::new(&ctx, m, experts, k, k).unwrap();
        let f16_pipe_name = if ty == GgmlType::Q4K {
            "qg_sgemm_moe_gate_up_q4_k_m8"
        } else {
            "qg_sgemm_moe_gate_up_q5_k_m8"
        };
        let f16_pipe = ctx.pipeline(f16_pipe_name, SOURCE, MslVersion::V3_1).unwrap();
        let max_tiles = m.div_ceil(32) + experts;
        run(&ctx, |p| {
            dispatch_moe_group(
                &ctx, p, &tsel, &sc, None, m, experts, experts, 32, 1024, false,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            for (pass_mode, w) in [(0u32, &w_gate), (1u32, &w_up)] {
                p.dispatch_at(
                    &f16_pipe,
                    &[
                        tx.binding(),
                        w.t.binding(),
                        sc.act.binding(),
                        sc.pairs.binding(),
                        sc.tiles.binding(),
                        sc.tile_count.binding(),
                        sc.act.binding(),
                    ],
                    &[
                        &(ff as u32).to_le_bytes(),
                        &(k as u32).to_le_bytes(),
                        &(w.row_bytes as u32).to_le_bytes(),
                        &(used as u32).to_le_bytes(),
                        &(k as u32).to_le_bytes(),
                        &(k as u32).to_le_bytes(),
                        &pass_mode.to_le_bytes(),
                    ],
                    Grid::Threadgroups {
                        groups: (ff.div_ceil(128), max_tiles, 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
                p.memory_barrier().unwrap();
            }
        });
        let got_act = sc.act.to_f32().unwrap();
        let g = -0.0625f32;
        let expect = half::bf16::from_f32(g / (1.0 + (-g).exp())).to_f32();
        for r in 0..m {
            assert_eq!(
                got_act[r * k],
                expect,
                "{ty:?} FP16 cancellation mismatch at r={r}: got={:e}, want={expect:e}",
                got_act[r * k]
            );
        }

        // 2. Exact zero-weight cancellation with non-FP16-exact d*sc:
        //    d = dm = 1 + 2^-10, sc = 3, m = 9, q = 3 -> (d*3)*3 - d*9 = 0.0.
        //    Verified on both routed dispatch (native BF16 when matrix8_bf16) and FP16 fallback.
        let mut z_raw = vec![0u8; ff * 2 * bb];
        let d_val = 1.0f32 + 2.0f32.powi(-10);
        for r in 0..ff {
            let b0 = (r * 2) * bb;
            put_f16(&mut z_raw, b0, d_val);
            put_f16(&mut z_raw, b0 + 2, d_val);
            z_raw[b0 + 4] = 3; // sc[0] = 3
            z_raw[b0 + 8] = 9; // m[0] = 9
            z_raw[b0 + qs_off] = 3; // q[0] = 3 -> 3*3 - 9 = 0
        }
        let w_zero = QWeight::from_bytes(&ctx, &z_raw, ty, k, ff).unwrap();
        let sc_z = MoeGroupScratch::new(&ctx, m, experts, k, k).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm_routed(
                &ctx, p, &w_zero, &w_up, &w_dn, ff, k, &tx, &tsel, &sc_z, None, m,
                used, experts,
            )
            .unwrap();
        });
        let got_z = sc_z.act.to_f32().unwrap();
        for r in 0..m {
            assert_eq!(
                got_z[r * k],
                0.0,
                "{ty:?} routed exact zero-weight cancellation failed at r={r}: got={:e}",
                got_z[r * k]
            );
        }
        let sc_zf = MoeGroupScratch::new(&ctx, m, experts, k, k).unwrap();
        run(&ctx, |p| {
            dispatch_moe_group(
                &ctx, p, &tsel, &sc_zf, None, m, experts, experts, 32, 1024, false,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            for (pass_mode, w) in [(0u32, &w_zero), (1u32, &w_up)] {
                p.dispatch_at(
                    &f16_pipe,
                    &[
                        tx.binding(),
                        w.t.binding(),
                        sc_zf.act.binding(),
                        sc_zf.pairs.binding(),
                        sc_zf.tiles.binding(),
                        sc_zf.tile_count.binding(),
                        sc_zf.act.binding(),
                    ],
                    &[
                        &(ff as u32).to_le_bytes(),
                        &(k as u32).to_le_bytes(),
                        &(w.row_bytes as u32).to_le_bytes(),
                        &(used as u32).to_le_bytes(),
                        &(k as u32).to_le_bytes(),
                        &(k as u32).to_le_bytes(),
                        &pass_mode.to_le_bytes(),
                    ],
                    Grid::Threadgroups {
                        groups: (ff.div_ceil(128), max_tiles, 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
                p.memory_barrier().unwrap();
            }
        });
        let got_zf = sc_zf.act.to_f32().unwrap();
        for r in 0..m {
            assert_eq!(
                got_zf[r * k],
                0.0,
                "{ty:?} FP16 fallback exact zero-weight cancellation failed at r={r}: got={:e}",
                got_zf[r * k]
            );
        }
    }
}

#[test]
fn moe_grouped_sgemm_bm8_64_covers_all_types_skipped_expert_and_overflow() {
    let ctx = ctx();
    if ctx.matrix_units() || !ctx.matrix8_f16() || !ctx.matrix8_bf16() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x9464_6401);
    // m = 70, used = 1, experts = 1 -> pairs = 70 >= 48 * experts, producing one
    // full 64-row tile plus a 6-row partial tail tile on the native BF16 `_bm8_64` path.
    let (experts, used, m) = (1usize, 1usize, 70usize);
    let pairs = m * used;
    let sel = vec![0u32; pairs];
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
            .unwrap();
    let scores: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.1..0.9)).collect();
    let tsc = Tensor::from_f32(&ctx, &scores, &[pairs]).unwrap();

    for (gu_ty, dn_ty, ff, hidden, down_cols) in [
        (GgmlType::Iq4Nl, GgmlType::Iq4Nl, 132usize, 288usize, 160usize),
        (GgmlType::Iq4Xs, GgmlType::Mxfp4, 132, 256, 160),
        (GgmlType::Q4K, GgmlType::Q5K, 256, 256, 256),
        (GgmlType::Q6K, GgmlType::Q8_0, 256, 256, 256),
        (GgmlType::Bf16, GgmlType::Bf16, 132, 288, 160),
        (GgmlType::Iq3Xxs, GgmlType::Iq3Xxs, 132, 256, 256),
    ] {
        let gate_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let up_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let down_raw = random_blocks(&mut rng, dn_ty, experts * hidden * down_cols);
        let w_gate =
            QWeight::from_bytes(&ctx, &gate_raw, gu_ty, hidden, experts * ff).unwrap();
        let w_up =
            QWeight::from_bytes(&ctx, &up_raw, gu_ty, hidden, experts * ff).unwrap();
        let w_down =
            QWeight::from_bytes(&ctx, &down_raw, dn_ty, down_cols, experts * hidden)
                .unwrap();
        let gate_f = decode(gu_ty, &gate_raw);
        let up_f = decode(gu_ty, &up_raw);
        let down_f = decode(dn_ty, &down_raw);

        let (x_bf, tx) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_bf, tsh) = bf16_input(&ctx, &mut rng, m * hidden);
        let sgate: Vec<f32> = (0..m).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let tsg = Tensor::from_f32(&ctx, &sgate, &[m]).unwrap();
        let out = Tensor::zeros(&ctx, &[m * hidden], DType::BF16).unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm(
                &ctx,
                p,
                &w_gate,
                &w_up,
                &w_down,
                ff,
                hidden,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &out,
                &sc,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut expect = vec![0.0f32; m * hidden];
        for r in 0..m {
            let xr = &x_bf[r * hidden..(r + 1) * hidden];
            let sg_w = 1.0 / (1.0 + (-sgate[r]).exp());
            for o in 0..hidden {
                expect[r * hidden + o] = sg_w * sh_bf[r * hidden + o];
            }
            let mut act = vec![0.0f32; down_cols];
            for f in 0..ff {
                let g = half::bf16::from_f32(dot(&gate_f[f * hidden..][..hidden], xr))
                    .to_f32();
                let u = half::bf16::from_f32(dot(&up_f[f * hidden..][..hidden], xr))
                    .to_f32();
                act[f] = half::bf16::from_f32((g / (1.0 + (-g).exp())) * u).to_f32();
            }
            for o in 0..hidden {
                let d = half::bf16::from_f32(dot(
                    &down_f[o * down_cols..][..down_cols],
                    &act,
                ))
                .to_f32();
                expect[r * hidden + o] += scores[r] * d;
            }
        }
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 1.2e-2 * out_rms.max(1e-6),
            "moe_bm8_64 ({gu_ty:?}/{dn_ty:?}): rms {rms} of {out_rms}"
        );
    }

    // 2. Q8_0 large-scale FP32 replay on 64-row tile (m = 70, full 64 + 6-row tail):
    //    d=[1024, 1025, 1], q=[63, -63, 63], x=2 at k=0,32,64 -> 0.0.
    let (qk, qn) = (128usize, 64usize);
    let mut q8_raw = vec![0u8; qn * (qk / 32) * 34];
    q8_raw[0..2].copy_from_slice(&half::f16::from_f32(1024.0).to_bits().to_le_bytes());
    q8_raw[2] = 63i8 as u8;
    q8_raw[34..36]
        .copy_from_slice(&half::f16::from_f32(1025.0).to_bits().to_le_bytes());
    q8_raw[36] = (-63i8) as u8;
    q8_raw[68..70].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    q8_raw[70] = 63i8 as u8;
    let w_q8 = QWeight::from_bytes(&ctx, &q8_raw, GgmlType::Q8_0, qk, qn).unwrap();
    let w_q8_dn = QWeight::from_bytes(
        &ctx,
        &vec![0u8; qk * (qn / 32) * 34],
        GgmlType::Q8_0,
        qn,
        qk,
    )
    .unwrap();
    let mut x_q8 = vec![0.0f32; m * qk];
    for r in 0..m {
        x_q8[r * qk] = 2.0;
        x_q8[r * qk + 32] = 2.0;
        x_q8[r * qk + 64] = 2.0;
    }
    let tx_q8 = Tensor::from_f32_as_bf16(&ctx, &x_q8, &[m * qk]).unwrap();
    let sc_q8 = MoeGroupScratch::new(&ctx, m, 1, qn, qk).unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx, p, &w_q8, &w_q8, &w_q8_dn, qn, qk, &tx_q8, &tsel, &sc_q8, None, m, 1,
            1,
        )
        .unwrap();
    });
    let act_q8 = sc_q8.act.to_f32().unwrap();
    for r in 0..m {
        assert_eq!(act_q8[r * qn], 0.0, "row {r} Q8_0 bm8_64 overflow replay failed");
    }

    // 2b. Q8_0 FP32 replay with large BF16 x (2^127), q = 2, small normal scale d = 2^-10:
    //     applying d before accumulation yields finite 2^118 rather than overflowing to +inf.
    let d_small = half::f16::from_f32(2.0f32.powi(-10)).to_bits().to_le_bytes();
    let mut q8_dn_fin = vec![0u8; qk * (qn / 32) * 34];
    q8_dn_fin[0..2].copy_from_slice(&d_small);
    q8_dn_fin[2] = 2u8;
    let w_q8_dn_fin =
        QWeight::from_bytes(&ctx, &q8_dn_fin, GgmlType::Q8_0, qn, qk).unwrap();
    let sc_fin = MoeGroupScratch::new(&ctx, m, 1, qn, qk).unwrap();
    let mut act_huge = vec![0.0f32; m * qn];
    for r in 0..m {
        act_huge[r * qn] = 2.0f32.powi(127);
    }
    sc_fin
        .act
        .write_bytes(bytemuck::cast_slice(
            &act_huge
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_bits())
                .collect::<Vec<_>>(),
        ))
        .unwrap();
    let max_t = m.div_ceil(64) + 1;
    for (kname, tile_rows) in [
        ("qg_sgemm_moe_down_q8_0_m8", 32usize),
        ("qg_sgemm_moe_down_q8_0_bm8_64", 64usize),
    ] {
        let dn_pipe = ctx.pipeline(kname, SOURCE, MslVersion::V3_1).unwrap();
        let mt = m.div_ceil(tile_rows) + 1;
        run(&ctx, |p| {
            dispatch_moe_group(
                &ctx, p, &tsel, &sc_fin, None, m, 1, 1, tile_rows, 1024, false,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            p.dispatch_at(
                &dn_pipe,
                &[
                    sc_fin.act.binding(),
                    w_q8_dn_fin.t.binding(),
                    sc_fin.down.binding(),
                    sc_fin.pairs.binding(),
                    sc_fin.tiles.binding(),
                    sc_fin.tile_count.binding(),
                    w_q8_dn_fin.t.binding(),
                ],
                &[
                    &(qk as u32).to_le_bytes(),
                    &(qn as u32).to_le_bytes(),
                    &(w_q8_dn_fin.row_bytes as u32).to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &(qn as u32).to_le_bytes(),
                    &(qk as u32).to_le_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (qk.div_ceil(128), mt, 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let got_dn = sc_fin.down.to_f32().unwrap();
        let want_dn = half::bf16::from_f32(2.0f32.powi(118)).to_f32();
        for r in 0..m {
            assert_eq!(
                got_dn[r * qk],
                want_dn,
                "row {r} {kname} FP32 replay must stay finite (2^118)"
            );
        }
    }
    let _ = max_t;

    // 3. Skipped expert zeroing on 64-row tile (pairs = 100 >= 48 * 2).
    let (sm, s_ff, s_h) = (100usize, 64usize, 64usize);
    let z_raw = random_blocks(&mut rng, GgmlType::Q8_0, s_ff * s_h);
    let w_one = QWeight::from_bytes(&ctx, &z_raw, GgmlType::Q8_0, s_h, s_ff).unwrap();
    let (_, tx_s) = bf16_input(&ctx, &mut rng, sm * s_h);
    let sel_s = vec![1u32; sm];
    let tsel_s =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel_s), &[sm], DType::U32)
            .unwrap();
    let slot_of = vec![0u32, u32::MAX];
    let tslot =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&slot_of), &[2], DType::U32)
            .unwrap();
    let sc_s = MoeGroupScratch::new(&ctx, sm, 2, s_ff, s_h).unwrap();
    sc_s.act
        .write_bytes(bytemuck::cast_slice(&vec![0x3fc0u16; sc_s.act.numel()]))
        .unwrap();
    sc_s.down
        .write_bytes(bytemuck::cast_slice(&vec![0x3fc0u16; sc_s.down.numel()]))
        .unwrap();
    run(&ctx, |p| {
        moe_grouped_sgemm_routed(
            &ctx,
            p,
            &w_one,
            &w_one,
            &w_one,
            s_ff,
            s_h,
            &tx_s,
            &tsel_s,
            &sc_s,
            Some(&tslot),
            sm,
            1,
            2,
        )
        .unwrap();
    });
    for (idx, &v) in sc_s.act.to_f32().unwrap().iter().enumerate() {
        assert_eq!(v, 0.0, "bm8_64 skipped expert sc.act[{idx}] must be zero");
    }
    for (idx, &v) in sc_s.down.to_f32().unwrap().iter().enumerate() {
        assert_eq!(v, 0.0, "bm8_64 skipped expert sc.down[{idx}] must be zero");
    }
}

#[test]
fn moe_grouped_sgemm_routed_with_steps_matches_bm8_64() {
    let ctx = ctx();
    if ctx.matrix_units()
        || !ctx.matrix8_f16()
        || !ctx.matrix8_bf16()
        || ctx.max_workgroup_invocations() < 256
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x51e7_64b8_u64);
    let (m, used, experts, ff, hidden) = (70usize, 2usize, 2usize, 256usize, 256usize);
    // 140 >= 48 * 2 -> selects the 64-row _bm8_64 path, except for IQ3_S, which
    // has no 64-row kernel and keeps its pair on the 32-row _bm8 path.
    let pairs = m * used;
    let (_, tx) = bf16_input(&ctx, &mut rng, m * hidden);
    let sel: Vec<u32> = (0..pairs).map(|i| ((i * 7 + 1) % experts) as u32).collect();
    let tsel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel), &[pairs], DType::U32)
            .unwrap();

    for (gu_ty, dn_ty) in [
        (GgmlType::Iq4Xs, GgmlType::Q4K),
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Iq3Xxs, GgmlType::Iq3S),
    ] {
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * ff);
        let wg =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let wu =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let wd =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, ff, experts * hidden).unwrap();

        let sc_ref = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
        run(&ctx, |p| {
            moe_grouped_sgemm_routed(
                &ctx, p, &wg, &wu, &wd, ff, hidden, &tx, &tsel, &sc_ref, None, m, used,
                experts,
            )
            .unwrap();
        });
        let want_down = sc_ref.down.to_f32().unwrap();

        let sc_step = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
        let mut stages = 0usize;
        let pass = ctx.begin().unwrap();
        let pass = moe_grouped_sgemm_routed_with_steps(
            &ctx,
            pass,
            &wg,
            &wu,
            &wd,
            ff,
            hidden,
            &tx,
            &tsel,
            &sc_step,
            None,
            m,
            used,
            experts,
            |p| {
                stages += 1;
                Ok(p)
            },
        )
        .unwrap();
        pass.commit_wait().unwrap();
        assert_eq!(stages, 3, "expected 3 stage callbacks for ({gu_ty:?}/{dn_ty:?})");
        assert_eq!(
            sc_step.down.to_f32().unwrap(),
            want_down,
            "routed_with_steps must match routed on BF16 tiles ({gu_ty:?}/{dn_ty:?})"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn quantize_affine_q4_g64_roundtrips_all_supported_types() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x51a4_0064);
    let (rows, cols) = (37usize, 512usize);
    let (x_cpu, x_gpu) = bf16_input(&ctx, &mut rng, cols);
    for ty in [GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Bf16, GgmlType::F16] {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        let w_cpu = decode(ty, &raw);
        let qw = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
        let q4 = quantize_affine_q4_g64(&ctx, &qw).unwrap();
        assert_eq!(q4.bits, 4);
        assert_eq!(q4.group_size, 64);
        assert_eq!(q4.out_features(), rows);
        assert_eq!(q4.in_features(), cols);

        let y_q4 = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
        run(&ctx, |p| {
            crate::kernels::quant::gemv_quant(&ctx, p, &q4, &x_gpu, &y_q4).unwrap();
        });
        let got = y_q4.to_f32().unwrap();

        let mut ref_norm = 0.0f32;
        let mut err_norm = 0.0f32;
        for r in 0..rows {
            // Exact CPU affine-Q4 (group_size = 64) reference over CPU-decoded weights.
            let mut expected_q4 = 0.0f32;
            for g in 0..(cols / 64) {
                let slice = &w_cpu[r * cols + g * 64..r * cols + (g + 1) * 64];
                let mn = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let bias = bf16::from_f32(mn).to_f32();
                let scale = bf16::from_f32((mx - bias).max(0.0) / 15.0).to_f32();
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for (j, &v) in slice.iter().enumerate() {
                    let q = ((v - bias) * inv).round_ties_even().clamp(0.0, 15.0);
                    let wq = scale * q + bias;
                    expected_q4 += wq * x_cpu[g * 64 + j];
                }
            }
            let err = (got[r] - expected_q4).abs();
            ref_norm += expected_q4 * expected_q4;
            err_norm += err * err;
        }
        let rmse_rel = err_norm.sqrt() / ref_norm.sqrt().max(1e-6);
        assert!(
            rmse_rel < 5e-3,
            "{ty:?} quantize_affine_q4_g64 vs CPU affine-Q4 rel RMSE {rmse_rel:.5}"
        );
    }
}

/// Direct zero-shared-memory `W * A^T` Q8_0 INT8 prefill GEMM (`gemm_q8_0_i8_sets`)
/// matches the f32 CPU reference across ragged/aligned M, N, K, multi-part column
/// splits, multi-set projections, and NaN/Inf activation sanitization.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_0_i8_sets_matches_cpu_across_shapes_and_multi_part() {
    let ctx = ctx();
    if !i8_dense_enabled(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9401);

    // 1. Single-set & multi-part ragged/aligned shapes (M = 17, 64, 130; K = 64, 256).
    for (m, k, part_ns) in [
        (17usize, 64usize, vec![70usize]),
        (64, 256, vec![64, 130]),
        (130, 128, vec![256, 256]),
    ] {
        let total_n: usize = part_ns.iter().sum();
        let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx.view(0, &[m, k]).unwrap();
        let mut parts = Vec::new();
        let mut w_cpu = Vec::with_capacity(total_n * k);
        for &pn in &part_ns {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, pn * k);
            w_cpu.extend_from_slice(&decode(GgmlType::Q8_0, &raw));
            parts.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, pn).unwrap());
        }
        let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, total_n], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
        });

        let mut expect = vec![0f32; m * total_n];
        for r in 0..m {
            for c in 0..total_n {
                expect[r * total_n + c] =
                    dot(&x_cpu[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
            }
        }
        let got = out.to_f32().unwrap();
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 1.2e-2 * out_rms.max(1e-6),
            "gemm_q8_0_i8 ({m}x{total_n}x{k}): rms {rms} of {out_rms}"
        );
    }

    // 2. Multi-set sharing one activation quantization (e.g. gate + up) + NaN/Inf sanitization.
    let (m, k, n0, n1) = (35usize, 128usize, 64usize, 96usize);
    let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * k);
    x_cpu[0] = f32::NAN;
    x_cpu[1] = f32::INFINITY;
    x_cpu[2] = f32::NEG_INFINITY;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, k]).unwrap();
    let x_clean: Vec<f32> =
        x_cpu.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect();
    let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, n0 * k);
    let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, n1 * k);
    let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q8_0, k, n0).unwrap();
    let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q8_0, k, n1).unwrap();
    let c0 = decode(GgmlType::Q8_0, &raw0);
    let c1 = decode(GgmlType::Q8_0, &raw1);
    let out0 = Tensor::zeros(&ctx, &[m, n0], DType::BF16).unwrap();
    let out1 = Tensor::zeros(&ctx, &[m, n1], DType::BF16).unwrap();
    let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
    let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let s0 = [w0];
    let s1 = [w1];
    run(&ctx, |p| {
        gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&s0, &out0), (&s1, &out1)], &scratch)
            .unwrap();
    });
    for (label, got_t, w_cpu, n) in [("set0", &out0, &c0, n0), ("set1", &out1, &c1, n1)]
    {
        let got = got_t.to_f32().unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{label} produced non-finite output"
        );
        let mut expect = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                expect[r * n + c] =
                    dot(&x_clean[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
            }
        }
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 1.2e-2 * out_rms.max(1e-6),
            "gemm_q8_0_i8 {label}: rms {rms} of {out_rms}"
        );
    }
}

/// Tiny representable normal BF16 groups (below 1e-30, all the way down to
/// BF16/F32 min normal 2^-126) and large normal groups must be preserved
/// accurately by `quant_bf16_to_i8_g32_b` + `qg_gemm_q8_0_nt_nax_i8_direct`.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_0_i8_preserves_tiny_representable_bf16_groups() {
    let ctx = ctx();
    if !i8_dense_enabled(&ctx) {
        return;
    }
    let (m, n, k) = (16usize, 16usize, 64usize);
    // Q8_0 matrix with scale = 1.0 (fp16 0x3c00) and all bytes = +1.
    let blocks_per_row = k / 32;
    let mut raw = Vec::with_capacity(n * blocks_per_row * 34);
    for _ in 0..(n * blocks_per_row) {
        raw.extend_from_slice(&0x3c00u16.to_le_bytes());
        raw.extend_from_slice(&[1u8; 32]);
    }
    let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
    let parts = [w];
    let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
    let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();

    // K=64 * (val * 1.0 * 1) = 64 * val = 2^6 * val.
    let cases: &[(u16, u16, &str)] = &[
        (0x0000, 0x0000, "zero"),
        (0x0e00, 0x1100, "2^-99 -> 2^-93"),
        (0x0d80, 0x1080, "2^-100 -> 2^-94"),
        (0x8d80, 0x9080, "-2^-100 -> -2^-94"),
        (0x0080, 0x0380, "2^-126 (min normal bf16) -> 2^-120"),
        (0x8080, 0x8380, "-2^-126 (min normal bf16) -> -2^-120"),
        (0x7680, 0x7980, "2^110 -> 2^116"),
    ];
    for &(in_bits, expect_bits, label) in cases {
        let mut x_bytes = Vec::with_capacity(m * k * 2);
        for _ in 0..(m * k) {
            x_bytes.extend_from_slice(&in_bits.to_le_bytes());
        }
        let tx = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();
        tx.write_bytes(&x_bytes).unwrap();
        let out = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
        });
        let got_f32 = out.to_f32().unwrap();
        for (idx, &v) in got_f32.iter().enumerate() {
            let got = (v.to_bits() >> 16) as u16;
            assert_eq!(
                got, expect_bits,
                "gemm_q8_0_i8 {label} elem {idx}: got 0x{got:04x}, expected 0x{expect_bits:04x}"
            );
        }
    }
}

/// The `M <= 16` single-tile kernel (`qg_gemm_q8_0_nt_nax_i8_direct_m16`)
/// produces bit-for-bit identical BF16 output to the 64x64 general kernel
/// (`qg_gemm_q8_0_nt_nax_i8_direct`) across ragged/aligned `M <= 16`, odd/even
/// `N` and `c_col_off`, and multi-part outputs.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_0_i8_sets_m16_matches_direct_bitwise() {
    let ctx = ctx();
    if !i8_dense_enabled(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9402);
    let q_pipe =
        ctx.pipeline("quant_bf16_to_i8_g32_b", SOURCE, MslVersion::V4_0).unwrap();
    let ref_pipe = ctx
        .pipeline("qg_gemm_q8_0_nt_nax_i8_direct", SOURCE, MslVersion::V4_0)
        .unwrap();

    for (m, k, part_ns) in [
        (1usize, 64usize, vec![17usize]),
        (7, 96, vec![15, 19]),
        (15, 128, vec![33, 64]),
        (16, 256, vec![64, 130]),
    ] {
        let total_n: usize = part_ns.iter().sum();
        let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx.view(0, &[m, k]).unwrap();
        let mut parts = Vec::new();
        let mut w_cpu = Vec::with_capacity(total_n * k);
        for &pn in &part_ns {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, pn * k);
            w_cpu.extend_from_slice(&decode(GgmlType::Q8_0, &raw));
            parts.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, pn).unwrap());
        }
        let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out_m16 = Tensor::zeros(&ctx, &[m, total_n], DType::BF16).unwrap();
        let out_ref = Tensor::zeros(&ctx, &[m, total_n], DType::BF16).unwrap();

        run(&ctx, |p| {
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&parts, &out_m16)], &scratch).unwrap();
        });
        run(&ctx, |p| {
            let (aq_b, am_b) = i8_g32_b_bindings(&scratch, m, k).unwrap();
            p.dispatch_at(
                &q_pipe,
                &[tx.binding(), aq_b, am_b],
                &[&u32_bytes(m), &u32_bytes(k)],
                Grid::Threadgroups {
                    groups: (k / 32, m.div_ceil(16), 1),
                    threadgroup: (128, 1, 1),
                },
            )
            .unwrap();
            p.level_barrier(&[&scratch]).unwrap();
            let mut off = 0usize;
            for part in &parts {
                p.dispatch_at(
                    &ref_pipe,
                    &[aq_b, am_b, part.t.binding(), out_ref.binding()],
                    &[
                        &u32_bytes(m),
                        &u32_bytes(part.rows),
                        &u32_bytes(k),
                        &u32_bytes(part.row_bytes),
                        &u32_bytes(total_n),
                        &u32_bytes(off),
                    ],
                    Grid::Threadgroups {
                        groups: (part.rows.div_ceil(64), m.div_ceil(64), 1),
                        threadgroup: (128, 1, 1),
                    },
                )
                .unwrap();
                off += part.rows;
            }
            p.level_barrier(&[&out_ref]).unwrap();
        });

        let got = out_m16.to_f32().unwrap();
        let ref_got = out_ref.to_f32().unwrap();
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let ref_bits: Vec<u32> = ref_got.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, ref_bits, "m16 vs direct mismatch at {m}x{total_n}x{k}");

        let mut expect = vec![0f32; m * total_n];
        for r in 0..m {
            for c in 0..total_n {
                expect[r * total_n + c] =
                    dot(&x_cpu[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
            }
        }
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 1.2e-2 * out_rms.max(1e-6),
            "gemm_q8_0_i8 m16 ({m}x{total_n}x{k}): rms {rms} of {out_rms}"
        );
    }
}

/// Repacks `raw` Q8_0 blocks on the GPU into a `Q8_0NaxTile16x32` QWeight.
#[cfg(target_os = "linux")]
fn repack_q8_0(ctx: &MetalContext, raw: &[u8], k: usize, n: usize) -> QWeight {
    let src = QWeight::from_bytes(ctx, raw, GgmlType::Q8_0, k, n).unwrap();
    let mut dst = None;
    run(ctx, |p| {
        dst = Some(crate::kernels::glm53::repack_q8_0_nax_tile(ctx, p, &src).unwrap());
    });
    dst.unwrap()
}

fn rms_rel(got: &[f32], expect: &[f32]) -> f64 {
    let rms =
        (got.iter().zip(expect).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
            / got.len() as f64)
            .sqrt();
    let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
        / expect.len() as f64)
        .sqrt();
    rms / out_rms.max(1e-6)
}

#[cfg(target_os = "linux")]
fn expect_gemm(x_cpu: &[f32], w_cpu: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut expect = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            expect[r * n + c] =
                dot(&x_cpu[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
        }
    }
    expect
}

/// Repacked `Q8_0NaxTile16x32` prefill GEMM (`gemm_q8_0_i8_sets` with
/// repacked parts) matches the f32 CPU reference across ragged M/N/K,
/// multi-part column splits, multi-set projections, and oversized output
/// buffers with sentinels in the unused columns.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_0_i8_sets_repacked_matches_cpu_across_shapes() {
    let ctx = ctx();
    if !i8_dense_enabled(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9501);
    for (m, k, part_ns) in [
        (1usize, 64usize, vec![17usize]),
        (15, 128, vec![33, 64]),
        (16, 256, vec![64, 130]),
        (17, 64, vec![70]),
        (64, 256, vec![64, 130]),
        (65, 512, vec![48, 80]),
        (129, 256, vec![16, 32, 48]),
        (512, 2048, vec![2048]),
    ] {
        let total_n: usize = part_ns.iter().sum();
        let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx.view(0, &[m, k]).unwrap();
        let mut parts = Vec::new();
        let mut w_cpu = Vec::with_capacity(total_n * k);
        for &pn in &part_ns {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, pn * k);
            w_cpu.extend_from_slice(&decode(GgmlType::Q8_0, &raw));
            parts.push(repack_q8_0(&ctx, &raw, k, pn));
        }
        let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        // Oversized flat buffer: the 8 sentinel elements past the
        // `m * total_n` output region must survive untouched.
        let out_full = Tensor::from_f32_as_bf16(
            &ctx,
            &vec![123.5f32; m * total_n + 8],
            &[m * total_n + 8],
        )
        .unwrap();
        let out = out_full.view(0, &[m, total_n]).unwrap();
        run(&ctx, |p| {
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
        });
        let got_full = out_full.to_f32().unwrap();
        for (idx, &v) in got_full[m * total_n..].iter().enumerate() {
            assert_eq!(v, 123.5, "sentinel {idx} overwritten at {m}x{total_n}x{k}");
        }
        let got: Vec<f32> = got_full[..m * total_n].to_vec();
        let expect = expect_gemm(&x_cpu, &w_cpu, m, total_n, k);
        assert!(
            rms_rel(&got, &expect) <= 1.2e-2,
            "repacked gemm_q8_0_i8 ({m}x{total_n}x{k}): rel rms {}",
            rms_rel(&got, &expect)
        );
    }

    // Multi-set sharing one activation quantization (gate + up), NaN sanitization.
    let (m, k, n0, n1) = (35usize, 128usize, 64usize, 96usize);
    let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * k);
    x_cpu[0] = f32::NAN;
    x_cpu[1] = f32::INFINITY;
    x_cpu[2] = f32::NEG_INFINITY;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, k]).unwrap();
    let x_clean: Vec<f32> =
        x_cpu.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect();
    let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, n0 * k);
    let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, n1 * k);
    let w0 = repack_q8_0(&ctx, &raw0, k, n0);
    let w1 = repack_q8_0(&ctx, &raw1, k, n1);
    let c0 = decode(GgmlType::Q8_0, &raw0);
    let c1 = decode(GgmlType::Q8_0, &raw1);
    let out0 = Tensor::zeros(&ctx, &[m, n0], DType::BF16).unwrap();
    let out1 = Tensor::zeros(&ctx, &[m, n1], DType::BF16).unwrap();
    let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
    let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let s0 = [w0];
    let s1 = [w1];
    run(&ctx, |p| {
        gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&s0, &out0), (&s1, &out1)], &scratch)
            .unwrap();
    });
    for (label, got_t, w_cpu, n) in [("set0", &out0, &c0, n0), ("set1", &out1, &c1, n1)]
    {
        let got = got_t.to_f32().unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{label} produced non-finite output"
        );
        let expect = expect_gemm(&x_clean, w_cpu, m, n, k);
        assert!(
            rms_rel(&got, &expect) <= 1.2e-2,
            "repacked gemm_q8_0_i8 {label}: rel rms {}",
            rms_rel(&got, &expect)
        );
    }

    // Mixed raw + repacked parts in one output: both halves must be correct.
    let (m, k, n_raw, n_rep) = (48usize, 256usize, 40usize, 56usize);
    let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * k);
    let tx = tx.view(0, &[m, k]).unwrap();
    let raw_raw = random_blocks(&mut rng, GgmlType::Q8_0, n_raw * k);
    let raw_rep = random_blocks(&mut rng, GgmlType::Q8_0, n_rep * k);
    let w_raw = QWeight::from_bytes(&ctx, &raw_raw, GgmlType::Q8_0, k, n_raw).unwrap();
    let w_rep = repack_q8_0(&ctx, &raw_rep, k, n_rep);
    let w_cpu: Vec<f32> = decode(GgmlType::Q8_0, &raw_raw)
        .into_iter()
        .chain(decode(GgmlType::Q8_0, &raw_rep))
        .collect();
    let out = Tensor::zeros(&ctx, &[m, n_raw + n_rep], DType::BF16).unwrap();
    let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
    let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let parts = [w_raw, w_rep];
    run(&ctx, |p| {
        gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
    });
    let got = out.to_f32().unwrap();
    let expect = expect_gemm(&x_cpu, &w_cpu, m, n_raw + n_rep, k);
    assert!(
        rms_rel(&got, &expect) <= 1.2e-2,
        "mixed raw+repacked gemm_q8_0_i8: rel rms {}",
        rms_rel(&got, &expect)
    );
}

/// The repacked MatA quantizer preserves tiny representable BF16 groups and
/// zeroes NaN groups exactly like the raw MatB quantizer.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q8_0_i8_sets_repacked_preserves_tiny_bf16_groups() {
    let ctx = ctx();
    if !i8_dense_enabled(&ctx) {
        return;
    }
    let (m, n, k) = (16usize, 16usize, 64usize);
    let blocks_per_row = k / 32;
    let mut raw = Vec::with_capacity(n * blocks_per_row * 34);
    for _ in 0..(n * blocks_per_row) {
        raw.extend_from_slice(&0x3c00u16.to_le_bytes());
        raw.extend_from_slice(&[1u8; 32]);
    }
    let w = repack_q8_0(&ctx, &raw, k, n);
    let parts = [w];
    let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
    let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
    let cases: &[(u16, u16, &str)] = &[
        (0x0000, 0x0000, "zero"),
        (0x0e00, 0x1100, "2^-99 -> 2^-93"),
        (0x0d80, 0x1080, "2^-100 -> 2^-94"),
        (0x8d80, 0x9080, "-2^-100 -> -2^-94"),
        (0x0080, 0x0380, "2^-126 (min normal bf16) -> 2^-120"),
        (0x8080, 0x8380, "-2^-126 (min normal bf16) -> -2^-120"),
        (0x7680, 0x7980, "2^110 -> 2^116"),
        (0x7fc0, 0x0000, "NaN -> 0"),
    ];
    for &(in_bits, expect_bits, label) in cases {
        let mut x_bytes = Vec::with_capacity(m * k * 2);
        for _ in 0..(m * k) {
            x_bytes.extend_from_slice(&in_bits.to_le_bytes());
        }
        let tx = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();
        tx.write_bytes(&x_bytes).unwrap();
        let out = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
        });
        let got_f32 = out.to_f32().unwrap();
        for (idx, &v) in got_f32.iter().enumerate() {
            let got = (v.to_bits() >> 16) as u16;
            assert_eq!(
                got, expect_bits,
                "repacked {label} elem {idx}: got 0x{got:04x}, expected 0x{expect_bits:04x}"
            );
        }
    }
}

/// Repacked BF16 decode GEMV (`qg_gemv_q8_0_repacked_bf16`) matches the CPU
/// reference for m = 1..=8, multi-set, BF16 and F32 outputs, and strided
/// outputs.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_0_repacked_bf16_matches_cpu() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9601);
    for m in [1usize, 2, 3, 4, 5, 8] {
        for (k, n) in [(256usize, 37usize), (512, 64), (2048, 128)] {
            let (x_cpu, tx_flat) = bf16_input(&ctx, &mut rng, m * k);
            let tx = tx_flat.view(0, &[m, k]).unwrap();
            let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
            let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
            let w0 = repack_q8_0(&ctx, &raw0, k, n);
            let w1 = repack_q8_0(&ctx, &raw1, k, n);
            let c0 = decode(GgmlType::Q8_0, &raw0);
            let c1 = decode(GgmlType::Q8_0, &raw1);
            // Strided BF16 output for set 0, strided F32 output for set 1.
            let stride = n + 5;
            let out0 = Tensor::zeros(&ctx, &[m * stride], DType::BF16).unwrap();
            let out1 = Tensor::zeros(&ctx, &[m * stride], DType::F32).unwrap();
            let sets: Vec<(&QWeight, &Tensor)> = vec![(&w0, &out0), (&w1, &out1)];
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &tx, &sets, m, k, Some(stride)).unwrap();
            });
            let got0 = out0.to_f32().unwrap();
            let got1 = out1.to_f32().unwrap();
            let exp0 = expect_gemm(&x_cpu, &c0, m, n, k);
            let exp1 = expect_gemm(&x_cpu, &c1, m, n, k);
            let got0_flat: Vec<f32> = (0..m)
                .flat_map(|r| got0[r * stride..r * stride + n].iter().copied())
                .collect();
            let got1_flat: Vec<f32> = (0..m)
                .flat_map(|r| got1[r * stride..r * stride + n].iter().copied())
                .collect();
            assert!(
                rms_rel(&got0_flat, &exp0) <= 1.2e-2,
                "repacked gemv m={m} k={k} n={n} BF16: rel rms {}",
                rms_rel(&got0_flat, &exp0)
            );
            assert!(
                rms_rel(&got1_flat, &exp1) <= 5e-3,
                "repacked gemv m={m} k={k} n={n} F32: rel rms {}",
                rms_rel(&got1_flat, &exp1)
            );
        }
    }
}

/// Repacked BF16 decode GEMV (`qg_gemv_q8_0_repacked_bf16*`) is bit-for-bit
/// row-invariant across `m = 1..=8` (all three variants `_m1`, `_m4`, and wide
/// use the same 4-subgroup split-K accumulation and reduction order).
#[cfg(target_os = "linux")]
#[test]
fn q8_0_repacked_bf16_gemv_is_row_invariant_m1_to_m8() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9602);
    for (k, n) in [(512usize, 37usize), (2048, 128)] {
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let w = repack_q8_0(&ctx, &raw, k, n);
        let (_, x) = bf16_input(&ctx, &mut rng, 8 * k);
        for out_ty in [DType::BF16, DType::F32] {
            let one: Vec<Vec<f32>> = (0..8)
                .map(|i| {
                    let xi = x.view(i * k, &[1, k]).unwrap();
                    let y = Tensor::zeros(&ctx, &[n], out_ty).unwrap();
                    run(&ctx, |p| {
                        gemv_sets(&ctx, p, &xi, &[(&w, &y)], 1, k, None).unwrap();
                    });
                    y.to_f32().unwrap()
                })
                .collect();
            for m in 2..=8usize {
                let xm = x.view(0, &[m, k]).unwrap();
                let y = Tensor::zeros(&ctx, &[m * n], out_ty).unwrap();
                run(&ctx, |p| {
                    gemv_sets(&ctx, p, &xm, &[(&w, &y)], m, k, None).unwrap();
                });
                let got = y.to_f32().unwrap();
                for i in 0..m {
                    let bad = (0..n)
                        .filter(|&c| got[i * n + c].to_bits() != one[i][c].to_bits())
                        .count();
                    assert_eq!(
                        bad, 0,
                        "repacked gemv k={k} n={n} {out_ty:?} m={m} row={i}: {bad} of {n} differ"
                    );
                }
            }
        }
    }
}

/// Interleaved ABBA microbench (prefill raw vs repacked, decode m=1/m=4 raw
/// vs repacked). Timing only; each timed pass batches several small
/// dispatches (well under the 500 ms watchdog limit) so the measurement is
/// kernel-bound rather than sync-overhead-bound.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn gemm_q8_0_i8_repacked_abba_microbench() {
    let ctx = ctx();
    if !i8_dense_enabled(&ctx) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9701);
    // Times `reps` dispatches of `f` in one pass; returns per-dispatch secs.
    let timed_pass = |reps: usize, f: &dyn Fn(&ComputePass<'_>)| -> f64 {
        let t0 = std::time::Instant::now();
        let pass = ctx.begin().expect("pass");
        for _ in 0..reps {
            f(&pass);
        }
        pass.commit_wait().expect("commit");
        t0.elapsed().as_secs_f64() / reps as f64
    };
    let stats = |mut v: Vec<f64>| -> (f64, f64) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[0], v[v.len() / 2])
    };

    // Prefill: single set, K=2048.
    for (m, n) in [(512usize, 2048usize), (512, 6144), (2048, 4096), (4096, 6144)] {
        let k = 2048usize;
        let (_, tx_flat) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx_flat.view(0, &[m, k]).unwrap();
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let w_raw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
        let w_rep = repack_q8_0(&ctx, &raw, k, n);
        let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        let run_raw = |p: &ComputePass<'_>| {
            let s = [w_raw.clone()];
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&s, &out)], &scratch).unwrap();
        };
        let run_rep = |p: &ComputePass<'_>| {
            let s = [w_rep.clone()];
            gemm_q8_0_i8_sets(&ctx, p, &tx, &[(&s, &out)], &scratch).unwrap();
        };
        for _ in 0..3 {
            timed_pass(1, &run_raw);
            timed_pass(1, &run_rep);
        }
        let mut raw_t = Vec::new();
        let mut rep_t = Vec::new();
        for round in 0..20 {
            if round % 2 == 0 {
                raw_t.push(timed_pass(5, &run_raw));
                rep_t.push(timed_pass(5, &run_rep));
            } else {
                rep_t.push(timed_pass(5, &run_rep));
                raw_t.push(timed_pass(5, &run_raw));
            }
        }
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let (r_min, r_med) = stats(raw_t);
        let (p_min, p_med) = stats(rep_t);
        eprintln!(
            "prefill M={m} N={n} K={k}: raw min {:.3} ms ({:.1} TF/s) med {:.3} ms ({:.1} TF/s); repacked min {:.3} ms ({:.1} TF/s) med {:.3} ms ({:.1} TF/s)",
            r_min * 1e3,
            flops / r_min / 1e12,
            r_med * 1e3,
            flops / r_med / 1e12,
            p_min * 1e3,
            flops / p_min / 1e12,
            p_med * 1e3,
            flops / p_med / 1e12
        );
    }

    // Decode: single set, K=2048, m=1 and m=4.
    for (m, n) in [(1usize, 2048usize), (1, 6144), (4, 2048), (4, 6144)] {
        let k = 2048usize;
        let (_, tx_flat) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx_flat.view(0, &[m, k]).unwrap();
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let w_raw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
        let w_rep = repack_q8_0(&ctx, &raw, k, n);
        let out = Tensor::zeros(&ctx, &[m * n], DType::BF16).unwrap();
        let run_raw = |p: &ComputePass<'_>| {
            gemv_sets(&ctx, p, &tx, &[(&w_raw, &out)], m, k, None).unwrap();
        };
        let run_rep = |p: &ComputePass<'_>| {
            gemv_sets(&ctx, p, &tx, &[(&w_rep, &out)], m, k, None).unwrap();
        };
        for _ in 0..3 {
            timed_pass(1, &run_raw);
            timed_pass(1, &run_rep);
        }
        let mut raw_t = Vec::new();
        let mut rep_t = Vec::new();
        for round in 0..20 {
            if round % 2 == 0 {
                raw_t.push(timed_pass(20, &run_raw));
                rep_t.push(timed_pass(20, &run_rep));
            } else {
                rep_t.push(timed_pass(20, &run_rep));
                raw_t.push(timed_pass(20, &run_raw));
            }
        }
        let raw_bytes = n * (k / 32) * 34;
        let rep_bytes = n.div_ceil(16) * (k / 32) * 544;
        let (r_min, r_med) = stats(raw_t);
        let (p_min, p_med) = stats(rep_t);
        eprintln!(
            "decode m={m} N={n} K={k}: raw min {:.1} us ({:.0} GB/s) med {:.1} us ({:.0} GB/s); repacked min {:.1} us ({:.0} GB/s) med {:.1} us ({:.0} GB/s)",
            r_min * 1e6,
            raw_bytes as f64 / r_min / 1e9,
            r_med * 1e6,
            raw_bytes as f64 / r_med / 1e9,
            p_min * 1e6,
            rep_bytes as f64 / p_min / 1e9,
            p_med * 1e6,
            rep_bytes as f64 / p_med / 1e9
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn hc_read_fast_q8_0_matches_unfused_across_m3_to_m8() {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x4c_fa57);
    let (h, g, r_dim) = (256usize, 4usize, 64usize);
    let wide = g * h;
    let (eps, w_bias) = (1e-6f32, 1.0f32);
    let inv_g = 1.0f32 / g as f32;
    let (_, norm_t) = bf16_input(&ctx, &mut rng, wide);
    let down_raw = random_blocks(&mut rng, GgmlType::Q8_0, r_dim * wide);
    let inj_raw = random_blocks(&mut rng, GgmlType::Q8_0, g * wide);
    let down =
        QWeight::from_bytes(&ctx, &down_raw, GgmlType::Q8_0, wide, r_dim).unwrap();
    let inj = QWeight::from_bytes(&ctx, &inj_raw, GgmlType::Q8_0, wide, g).unwrap();

    for up_ty in [GgmlType::Q8_0, GgmlType::Bf16] {
        let up_raw = random_blocks(&mut rng, up_ty, wide * r_dim);
        let up = QWeight::from_bytes(&ctx, &up_raw, up_ty, r_dim, wide).unwrap();
        for m in [1usize, 2, 3, 4, 5, 6, 8] {
            for with_branch in [false, true] {
                let (hyper_v, hyper_ref) = bf16_input(&ctx, &mut rng, m * wide);
                let hyper_fast =
                    Tensor::from_f32_as_bf16(&ctx, &hyper_v, &[m, wide]).unwrap();
                let (_, branch) = bf16_input(&ctx, &mut rng, m * h);
                let (prev_inj_v, out_inj_ref) = bf16_input(&ctx, &mut rng, m * g);
                let out_inj_fast =
                    Tensor::from_f32_as_bf16(&ctx, &prev_inj_v, &[m, g]).unwrap();

                // Reference: exact unfused BF16-`out_hn` HC pipeline.
                let hn_ref = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
                let down_ref = Tensor::zeros(&ctx, &[m, r_dim], DType::BF16).unwrap();
                let act_ref = Tensor::zeros(&ctx, &[m, r_dim], DType::BF16).unwrap();
                let up_ref = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
                let mixed_ref = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    if with_branch {
                        crate::kernels::hc::hc_inject_bf16(
                            &ctx,
                            p,
                            &hyper_ref,
                            &branch,
                            &out_inj_ref,
                            h,
                            g,
                        )
                        .unwrap();
                        p.level_barrier(&[&hyper_ref]).unwrap();
                    }
                    crate::kernels::hc::rmsnorm_grouped_bf16(
                        &ctx, p, &hyper_ref, &norm_t, &hn_ref, h, g, eps, w_bias,
                    )
                    .unwrap();
                    p.level_barrier(&[&hn_ref]).unwrap();
                    gemv(&ctx, p, &down, &hn_ref, &down_ref, m).unwrap();
                    gemv(&ctx, p, &inj, &hn_ref, &out_inj_ref, m).unwrap();
                    p.level_barrier(&[&down_ref, &out_inj_ref]).unwrap();
                    crate::kernels::hc::silu_scaled_bf16(
                        &ctx, p, &down_ref, &act_ref, inv_g,
                    )
                    .unwrap();
                    p.level_barrier(&[&act_ref]).unwrap();
                    gemv(&ctx, p, &up, &act_ref, &up_ref, m).unwrap();
                    p.level_barrier(&[&up_ref]).unwrap();
                    crate::kernels::hc::hc_mix_bf16(
                        &ctx, p, &up_ref, &hn_ref, &mixed_ref, h, g,
                    )
                    .unwrap();
                });

                let out_hn = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
                let out_act = Tensor::zeros(&ctx, &[m, r_dim], DType::BF16).unwrap();
                let mixed_fast = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
                run(&ctx, |p| {
                    hc_read_fast_q8_0(
                        &ctx,
                        p,
                        &hyper_fast,
                        with_branch.then_some(&branch),
                        &norm_t,
                        &down,
                        Some(&inj),
                        &up,
                        &out_hn,
                        &out_act,
                        &out_inj_fast,
                        &mixed_fast,
                        h,
                        g,
                        eps,
                        w_bias,
                        m,
                    )
                    .unwrap();
                });

                assert_close(
                    &mixed_fast.to_f32().unwrap(),
                    &mixed_ref.to_f32().unwrap(),
                    5e-3,
                    5e-3,
                );
                assert_close(
                    &out_inj_fast.to_f32().unwrap(),
                    &out_inj_ref.to_f32().unwrap(),
                    5e-3,
                    5e-3,
                );
                assert_eq!(
                    hyper_fast.to_f32().unwrap(),
                    hyper_ref.to_f32().unwrap(),
                    "hc_read_fast_q8_0 hyper update mismatch up={up_ty:?} m={m} branch={with_branch}"
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gemv_affine_q4_g64_sets_matches_quant_gemv() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x9464_1337);
    let (n0, n1, k) = (99usize, 37usize, 512usize);
    let (_, x) = bf16_input(&ctx, &mut rng, k);
    let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, n0 * k);
    let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, n1 * k);
    let qw0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q8_0, k, n0).unwrap();
    let qw1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q8_0, k, n1).unwrap();
    let q0 = quantize_affine_q4_g64(&ctx, &qw0).unwrap();
    let q1 = quantize_affine_q4_g64(&ctx, &qw1).unwrap();

    let ref0 = Tensor::zeros(&ctx, &[n0], DType::F32).unwrap();
    let ref1 = Tensor::zeros(&ctx, &[n1], DType::F32).unwrap();
    let fast0 = Tensor::zeros(&ctx, &[n0], DType::F32).unwrap();
    let fast1 = Tensor::zeros(&ctx, &[n1], DType::F32).unwrap();
    run(&ctx, |p| {
        crate::kernels::quant::gemv_quant(&ctx, p, &q0, &x, &ref0).unwrap();
        crate::kernels::quant::gemv_quant(&ctx, p, &q1, &x, &ref1).unwrap();
        gemv_affine_q4_g64_sets(&ctx, p, &x, &[(&q0, &fast0), (&q1, &fast1)]).unwrap();
    });
    assert_close(&fast0.to_f32().unwrap(), &ref0.to_f32().unwrap(), 1e-4, 1e-4);
    assert_close(&fast1.to_f32().unwrap(), &ref1.to_f32().unwrap(), 1e-4, 1e-4);

    // Indirect dispatch with active vs zeroed workgroups.
    let ind_on = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[
            gemv_affine_q4_g64_sets_groups_x(&[(&q0, &fast0)]) as u32,
            1u32,
            1u32,
        ]),
        &[3],
        DType::U32,
    )
    .unwrap();
    let ind_off = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&[0u32, 1u32, 1u32]),
        &[3],
        DType::U32,
    )
    .unwrap();
    let out_on = Tensor::zeros(&ctx, &[n0], DType::F32).unwrap();
    let out_off = Tensor::from_f32(&ctx, &vec![42.0f32; n0], &[n0]).unwrap();
    run(&ctx, |p| {
        gemv_affine_q4_g64_sets_indirect(&ctx, p, &x, &[(&q0, &out_on)], &ind_on)
            .unwrap();
        gemv_affine_q4_g64_sets_indirect(&ctx, p, &x, &[(&q0, &out_off)], &ind_off)
            .unwrap();
    });
    assert_close(&out_on.to_f32().unwrap(), &ref0.to_f32().unwrap(), 1e-4, 1e-4);
    assert!(out_off.to_f32().unwrap().iter().all(|&v| v == 42.0));
}

#[cfg(target_os = "linux")]
#[test]
fn gemv_sets_mixed_q8_bf16_matches_separate() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9004);
    let k = 2048usize;
    let (n_q8, n_bf0, n_bf1) = (1024usize, 256usize, 1usize);
    let raw_q8 = random_blocks(&mut rng, GgmlType::Q8_0, n_q8 * k);
    let raw_bf0 = random_blocks(&mut rng, GgmlType::Bf16, n_bf0 * k);
    let raw_bf1 = random_blocks(&mut rng, GgmlType::Bf16, n_bf1 * k);
    let w_q8 = QWeight::from_bytes(&ctx, &raw_q8, GgmlType::Q8_0, k, n_q8).unwrap();
    let w_bf0 = QWeight::from_bytes(&ctx, &raw_bf0, GgmlType::Bf16, k, n_bf0).unwrap();
    let w_bf1 = QWeight::from_bytes(&ctx, &raw_bf1, GgmlType::Bf16, k, n_bf1).unwrap();

    for m in [1usize, 2, 4, 6] {
        let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
        let y_q8_ref = Tensor::zeros(&ctx, &[m, n_q8], DType::BF16).unwrap();
        let y_bf0_ref = Tensor::zeros(&ctx, &[m, n_bf0], DType::F32).unwrap();
        let y_bf1_ref = Tensor::zeros(&ctx, &[m, n_bf1], DType::F32).unwrap();
        let y_q8_mix = Tensor::zeros(&ctx, &[m, n_q8], DType::BF16).unwrap();
        let y_bf0_mix = Tensor::zeros(&ctx, &[m, n_bf0], DType::F32).unwrap();
        let y_bf1_mix = Tensor::zeros(&ctx, &[m, n_bf1], DType::F32).unwrap();
        run(&ctx, |p| {
            gemv(&ctx, p, &w_q8, &tx, &y_q8_ref, m).unwrap();
            gemv(&ctx, p, &w_bf0, &tx, &y_bf0_ref, m).unwrap();
            gemv(&ctx, p, &w_bf1, &tx, &y_bf1_ref, m).unwrap();
            gemv_sets(
                &ctx,
                p,
                &tx,
                &[(&w_bf0, &y_bf0_mix), (&w_q8, &y_q8_mix), (&w_bf1, &y_bf1_mix)],
                m,
                k,
                None,
            )
            .unwrap();
        });
        assert_eq!(y_q8_ref.contents(), y_q8_mix.contents(), "m={m} q8");
        assert_close(
            &y_bf0_mix.to_f32().unwrap(),
            &y_bf0_ref.to_f32().unwrap(),
            1e-4,
            1e-4,
        );
        assert_close(
            &y_bf1_mix.to_f32().unwrap(),
            &y_bf1_ref.to_f32().unwrap(),
            1e-4,
            1e-4,
        );
    }
}

/// Blocks 0 and 32 cancel in one lane before it meets lane 16. A single
/// running sum over blocks 0, 16, 32 would lose the term in block 16.
#[cfg(target_os = "linux")]
#[test]
fn gemv_sets_mixed_q8_preserves_32_lane_cancellation() {
    let ctx = ctx();
    if !ctx.shader_int8()
        || !g16_kernels_enabled()
        || (ctx.matrix_units() && cmat_q8_0_auto_allowed(1))
    {
        return;
    }
    for (n, blocks) in [(15, 33), (16, 33), (33, 33), (33, 49)] {
        // Mixed dispatch needs at least 32 total rows for m <= 4.
        let other_rows = if n < 32 { 17 } else { 1 };
        let k = blocks * 32;
        let mut raw = vec![1u8; n * blocks * 34];
        for (i, block) in raw.chunks_exact_mut(34).enumerate() {
            put_f16(block, 0, 1.0 + (i / blocks % 2) as f32);
        }
        let q8 = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
        let w = decode(GgmlType::Q8_0, &raw);
        let mut x = vec![0.0; k];
        x[0] = 1.0;
        x[16 * 32] = f32::from_bits(0x3380_0000); // 2^-24
        x[32 * 32] = -1.0;
        if blocks == 49 {
            x[48 * 32] = x[16 * 32];
        }
        if n < 16 {
            // Narrow sets keep the original 16-lane accumulation. Cancel
            // blocks 0 and 16 first so an unconditional rotation loses 2^-24.
            x.swap(16 * 32, 32 * 32);
        }
        let expected: Vec<_> = w.chunks_exact(k).map(|row| dot(row, &x)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x.repeat(8), &[8, k]).unwrap();
        for ty in [GgmlType::Bf16, GgmlType::F32] {
            let zeros = vec![0u8; other_rows * k * ty.block_bytes()];
            let other = QWeight::from_bytes(&ctx, &zeros, ty, k, other_rows).unwrap();
            for m in 1..=GEMV_MAX_ROWS_WIDE {
                let single = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
                let mixed = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
                let extra = Tensor::zeros(&ctx, &[m, other_rows], DType::F32).unwrap();
                run(&ctx, |p| {
                    if n >= 16 {
                        gemv(&ctx, p, &q8, &tx, &single, m).unwrap();
                    }
                    gemv_sets(
                        &ctx,
                        p,
                        &tx,
                        &[(&other, &extra), (&q8, &mixed)],
                        m,
                        k,
                        None,
                    )
                    .unwrap();
                });
                let case = format!("{ty:?} m={m} k={k} n={n}");
                assert_eq!(mixed.to_f32().unwrap(), expected.repeat(m), "{case}");
                if n >= 16 {
                    assert_eq!(mixed.contents(), single.contents(), "{case}");
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q8_cancellation_and_overflow_match_base_order() {
    let ctx = MetalContext::new().expect("metal context");
    let (k, n) = (32usize, 32usize);
    // One Q8_0 block per row: f16 scale 1.0 (0x3c00) and 32 weights of +1.
    let mut raw_q8 = Vec::with_capacity(n * 34);
    for _ in 0..n {
        raw_q8.extend_from_slice(&0x3c00u16.to_le_bytes());
        raw_q8.extend_from_slice(&[1u8; 32]);
    }
    let w_q8 = QWeight::from_bytes(&ctx, &raw_q8, GgmlType::Q8_0, k, n).unwrap();
    let raw_bf = vec![0u8; n * k * 2];
    let w_bf = QWeight::from_bytes(&ctx, &raw_bf, GgmlType::Bf16, k, n).unwrap();

    let two_m24 = f32::from_bits(0x3380_0000); // 2^-24 (exact in BF16 and F32)
    let two_127 = f32::from_bits(0x7f00_0000); // 2^127 (exact in BF16 and F32)

    let mut w1 = vec![0.0f32; k];
    w1[0] = 1.0;
    w1[1] = two_m24;
    w1[8] = -1.0;

    let mut w2 = vec![0.0f32; k];
    w2[0] = two_127;
    w2[1] = two_127;
    w2[8] = -two_127;
    w2[9] = -two_127;
    w2[2] = 1.0;

    let mut w3 = vec![0.0f32; k];
    w3[0] = two_127;
    w3[4] = two_127;
    w3[8] = -two_127;
    w3[12] = -two_127;
    w3[2] = 1.0;

    let cases: &[(&str, &[f32], f32)] = &[
        ("cancellation_2m24", &w1, two_m24),
        ("overflow_cancel_lane01", &w2, 1.0),
        ("overflow_cancel_s0_s1", &w3, 1.0),
    ];

    for &(label, vec_x, expected) in cases {
        for m in [1usize, 2, 4, 5, 8] {
            let mut x_all = Vec::with_capacity(m * k);
            for _ in 0..m {
                x_all.extend_from_slice(vec_x);
            }
            let tx = Tensor::from_f32_as_bf16(&ctx, &x_all, &[m, k]).unwrap();
            let y_q8 = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            let y_mix = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            let y_bf = Tensor::zeros(&ctx, &[m, n], DType::F32).unwrap();
            run(&ctx, |p| {
                gemv(&ctx, p, &w_q8, &tx, &y_q8, m).unwrap();
                gemv_sets(&ctx, p, &tx, &[(&w_q8, &y_mix), (&w_bf, &y_bf)], m, k, None)
                    .unwrap();
            });
            for (tag, got) in [
                ("gemv", y_q8.to_f32().unwrap()),
                ("gemv_sets_mixed", y_mix.to_f32().unwrap()),
            ] {
                for (idx, &v) in got.iter().enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        expected.to_bits(),
                        "{label} m={m} {tag} idx={idx}: got {v} (0x{:08x}) expected {expected} (0x{:08x})",
                        v.to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gemv_sets_mixed_q8_f32_matches_separate() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9012);
    let k = 2048usize;
    let (n_q8, n_f0, n_f1) = (1024usize, 256usize, 1usize);
    let raw_q8 = random_blocks(&mut rng, GgmlType::Q8_0, n_q8 * k);
    let raw_f0 = random_blocks(&mut rng, GgmlType::F32, n_f0 * k);
    let raw_f1 = random_blocks(&mut rng, GgmlType::F32, n_f1 * k);
    let w_q8 = QWeight::from_bytes(&ctx, &raw_q8, GgmlType::Q8_0, k, n_q8).unwrap();
    let w_f0 = QWeight::from_bytes(&ctx, &raw_f0, GgmlType::F32, k, n_f0).unwrap();
    let w_f1 = QWeight::from_bytes(&ctx, &raw_f1, GgmlType::F32, k, n_f1).unwrap();

    for m in [1usize, 2, 4, 6, 8] {
        let (_, tx) = bf16_input(&ctx, &mut rng, m * k);
        let y_q8_ref = Tensor::zeros(&ctx, &[m, n_q8], DType::BF16).unwrap();
        let y_f0_ref = Tensor::zeros(&ctx, &[m, n_f0], DType::F32).unwrap();
        let y_f1_ref = Tensor::zeros(&ctx, &[m, n_f1], DType::F32).unwrap();
        let y_q8_mix = Tensor::zeros(&ctx, &[m, n_q8], DType::BF16).unwrap();
        let y_f0_mix = Tensor::zeros(&ctx, &[m, n_f0], DType::F32).unwrap();
        let y_f1_mix = Tensor::zeros(&ctx, &[m, n_f1], DType::F32).unwrap();
        run(&ctx, |p| {
            gemv(&ctx, p, &w_q8, &tx, &y_q8_ref, m).unwrap();
            gemv_sets(
                &ctx,
                p,
                &tx,
                &[(&w_f0, &y_f0_ref), (&w_f1, &y_f1_ref)],
                m,
                k,
                None,
            )
            .unwrap();
            gemv_sets(
                &ctx,
                p,
                &tx,
                &[(&w_f0, &y_f0_mix), (&w_q8, &y_q8_mix), (&w_f1, &y_f1_mix)],
                m,
                k,
                None,
            )
            .unwrap();
        });
        assert_eq!(y_q8_ref.contents(), y_q8_mix.contents(), "m={m} q8");
        assert_eq!(y_f0_ref.contents(), y_f0_mix.contents(), "m={m} f32_0");
        assert_eq!(y_f1_ref.contents(), y_f1_mix.contents(), "m={m} f32_1");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn hc_read_fast_q5_k_and_bf16_match_unfused() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x4c_5b16);
    let (eps, w_bias) = (1e-6f32, 1.0f32);

    for (h, g, r_dim, ms) in [
        (256usize, 4usize, 256usize, &[1usize, 2, 4, 8][..]),
        (2048usize, 4usize, 256usize, &[1usize, 2, 4, 8][..]),
    ] {
        let wide = g * h;
        let inv_g = 1.0f32 / g as f32;
        let (_, norm_t) = bf16_input(&ctx, &mut rng, wide);
        for ty in [GgmlType::Q5K, GgmlType::Bf16, GgmlType::Q8_0] {
            if ty == GgmlType::Q8_0 && !ctx.shader_int8() {
                continue;
            }
            if ty == GgmlType::Q5K && h == 2048 {
                // Q5_K at h=2048 only needs m=1..2 to stay fast.
            }
            let down_raw = random_blocks(&mut rng, ty, r_dim * wide);
            let inj_raw = random_blocks(&mut rng, ty, g * wide);
            let up_raw = random_blocks(&mut rng, ty, wide * r_dim);
            let down = QWeight::from_bytes(&ctx, &down_raw, ty, wide, r_dim).unwrap();
            let inj = QWeight::from_bytes(&ctx, &inj_raw, ty, wide, g).unwrap();
            let up = QWeight::from_bytes(&ctx, &up_raw, ty, r_dim, wide).unwrap();
            for &m in ms {
                if ty == GgmlType::Q5K && h == 2048 && m > 2 {
                    continue;
                }
                for with_branch in [false, true] {
                    let (hyper_v, hyper_ref) = bf16_input(&ctx, &mut rng, m * wide);
                    let hyper_fast =
                        Tensor::from_f32_as_bf16(&ctx, &hyper_v, &[m, wide]).unwrap();
                    let (_, branch) = bf16_input(&ctx, &mut rng, m * h);
                    let (prev_inj_v, out_inj_ref) = bf16_input(&ctx, &mut rng, m * g);
                    let out_inj_fast =
                        Tensor::from_f32_as_bf16(&ctx, &prev_inj_v, &[m, g]).unwrap();

                    let hn_ref = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
                    let down_ref =
                        Tensor::zeros(&ctx, &[m, r_dim], DType::BF16).unwrap();
                    let act_ref =
                        Tensor::zeros(&ctx, &[m, r_dim], DType::BF16).unwrap();
                    let up_ref = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
                    let mixed_ref = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
                    run(&ctx, |p| {
                        if with_branch {
                            crate::kernels::hc::hc_inject_bf16(
                                &ctx,
                                p,
                                &hyper_ref,
                                &branch,
                                &out_inj_ref,
                                h,
                                g,
                            )
                            .unwrap();
                            p.level_barrier(&[&hyper_ref]).unwrap();
                        }
                        crate::kernels::hc::rmsnorm_grouped_bf16(
                            &ctx, p, &hyper_ref, &norm_t, &hn_ref, h, g, eps, w_bias,
                        )
                        .unwrap();
                        p.level_barrier(&[&hn_ref]).unwrap();
                        for row in 0..m {
                            let hnr = hn_ref.view(row * wide, &[1, wide]).unwrap();
                            let dr = down_ref.view(row * r_dim, &[1, r_dim]).unwrap();
                            let ir = out_inj_ref.view(row * g, &[1, g]).unwrap();
                            gemv(&ctx, p, &down, &hnr, &dr, 1).unwrap();
                            gemv(&ctx, p, &inj, &hnr, &ir, 1).unwrap();
                        }
                        p.level_barrier(&[&down_ref, &out_inj_ref]).unwrap();
                        crate::kernels::hc::silu_scaled_bf16(
                            &ctx, p, &down_ref, &act_ref, inv_g,
                        )
                        .unwrap();
                        p.level_barrier(&[&act_ref]).unwrap();
                        for row in 0..m {
                            let ar = act_ref.view(row * r_dim, &[1, r_dim]).unwrap();
                            let ur = up_ref.view(row * wide, &[1, wide]).unwrap();
                            gemv(&ctx, p, &up, &ar, &ur, 1).unwrap();
                        }
                        p.level_barrier(&[&up_ref]).unwrap();
                        crate::kernels::hc::hc_mix_bf16(
                            &ctx, p, &up_ref, &hn_ref, &mixed_ref, h, g,
                        )
                        .unwrap();
                    });

                    let out_hn = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
                    let out_act =
                        Tensor::zeros(&ctx, &[m, r_dim], DType::BF16).unwrap();
                    let mixed_fast = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
                    run(&ctx, |p| {
                        hc_read_fast_q8_0(
                            &ctx,
                            p,
                            &hyper_fast,
                            with_branch.then_some(&branch),
                            &norm_t,
                            &down,
                            Some(&inj),
                            &up,
                            &out_hn,
                            &out_act,
                            &out_inj_fast,
                            &mixed_fast,
                            h,
                            g,
                            eps,
                            w_bias,
                            m,
                        )
                        .unwrap();
                    });

                    assert_close(
                        &mixed_fast.to_f32().unwrap(),
                        &mixed_ref.to_f32().unwrap(),
                        5e-3,
                        5e-3,
                    );
                    assert_close(
                        &out_inj_fast.to_f32().unwrap(),
                        &out_inj_ref.to_f32().unwrap(),
                        5e-3,
                        5e-3,
                    );
                    assert_eq!(
                        hyper_fast.to_f32().unwrap(),
                        hyper_ref.to_f32().unwrap(),
                        "hc_read_fast hyper mismatch ty={ty:?} h={h} m={m} branch={with_branch}"
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn g16_moe_bf16_matches_cpu_across_row_counts() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0xbf16_00e0);
    let (h, ff, experts) = (2048usize, 512usize, 4usize);
    let gty = GgmlType::Bf16;
    let raw_g = random_blocks(&mut rng, gty, experts * ff * h);
    let raw_u = random_blocks(&mut rng, gty, experts * ff * h);
    let raw_d = random_blocks(&mut rng, gty, experts * h * ff);
    let wg = QWeight::from_bytes(&ctx, &raw_g, gty, h, experts * ff).unwrap();
    let wu = QWeight::from_bytes(&ctx, &raw_u, gty, h, experts * ff).unwrap();
    let wd = QWeight::from_bytes(&ctx, &raw_d, gty, ff, experts * h).unwrap();
    let (cg, cu, cd) = (decode(gty, &raw_g), decode(gty, &raw_u), decode(gty, &raw_d));

    for (m, used) in [(1usize, 8usize), (4, 8)] {
        let (x, tx) = bf16_input(&ctx, &mut rng, m * h);
        let sel: Vec<u32> =
            (0..m * used).map(|_| rng.gen_range(0..experts as u32)).collect();
        let scores: Vec<f32> = (0..m * used).map(|_| rng.gen_range(0.0..0.5)).collect();
        let (so, tso) = bf16_input(&ctx, &mut rng, m * h);
        let sg: Vec<f32> = (0..m).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[sel.len()],
            DType::U32,
        )
        .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
        let tsg = Tensor::from_f32(&ctx, &sg, &[m]).unwrap();
        let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();

        for with_shared in [false, true] {
            run(&ctx, |p| {
                moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
                p.memory_barrier().unwrap();
                let shared = with_shared.then_some(SharedAdd { out: &tso, gate: &tsg });
                moe_down(&ctx, p, &wd, ff, h, &act, &tsel, &tsc, shared, &out, m, used)
                    .unwrap();
            });
            let (eact, eout) = cpu_moe(
                &cg,
                &cu,
                &cd,
                ff,
                &x,
                &sel,
                &scores,
                with_shared.then_some((so.as_slice(), sg.as_slice())),
                (m, used, ff, h),
            );
            assert_close(&act.to_f32().unwrap(), &eact, 2e-3, 1.6e-2);
            assert_close(&out.to_f32().unwrap(), &eout, 2e-2, 2e-2);
        }
    }
}

/// Biased-FP16 streaming Q6_K MoE decode (`qg_g16_moe_gate_up2_q6_k` /
/// `qg_g16_moe_down2_q6_k`) and deduplicated grouped verify MoE
/// (`qg_g16_moe_gate_up_grouped_q6_k` / `qg_g16_moe_down_grouped_q6_k`)
/// match the f32 CPU reference and are bit-identical across `m = 1` and
/// `m = 2, 4, 6, 8`, including `slot_of` indirection and skipped experts.
#[test]
fn q6_k_g16_decode_and_grouped_verify_moe_match_cpu_and_m1() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(9402);
    let (h, ff, experts, used) = (256usize, 512usize, 6usize, 4usize);
    let max_m = GEMV_MAX_ROWS_WIDE;

    let raw_g = random_blocks(&mut rng, GgmlType::Q6K, experts * ff * h);
    let raw_u = random_blocks(&mut rng, GgmlType::Q6K, experts * ff * h);
    let raw_d = random_blocks(&mut rng, GgmlType::Q6K, experts * h * ff);
    let wg = QWeight::from_bytes(&ctx, &raw_g, GgmlType::Q6K, h, experts * ff).unwrap();
    let wu = QWeight::from_bytes(&ctx, &raw_u, GgmlType::Q6K, h, experts * ff).unwrap();
    let wd = QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q6K, ff, experts * h).unwrap();
    let cg = decode(GgmlType::Q6K, &raw_g);
    let cu = decode(GgmlType::Q6K, &raw_u);
    let cd = decode(GgmlType::Q6K, &raw_d);

    let (x_all, tx_all) = bf16_input(&ctx, &mut rng, max_m * h);
    let (sh_all, tsh_all) = bf16_input(&ctx, &mut rng, max_m * h);
    let gate_all: Vec<f32> = (0..max_m).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let tgate_all = Tensor::from_f32(&ctx, &gate_all, &[max_m]).unwrap();
    let sel_all: Vec<u32> = (0..max_m)
        .flat_map(|r| (0..used).map(move |s| ((s + (r & 1)) % experts) as u32))
        .collect();
    let sc_all: Vec<f32> = (0..max_m * used).map(|_| rng.gen_range(0.1..0.4)).collect();
    let tsel_all = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&sel_all),
        &[max_m * used],
        DType::U32,
    )
    .unwrap();
    let tsc_all = Tensor::from_f32(&ctx, &sc_all, &[max_m * used]).unwrap();

    // 1. m = 1 streaming decode matches CPU reference.
    let mut single_bytes = Vec::new();
    for row in 0..max_m {
        let tx = tx_all.view(row * h, &[h]).unwrap();
        let ts = tsel_all.view(row * used, &[used]).unwrap();
        let tc = tsc_all.view(row * used, &[used]).unwrap();
        let tsh = tsh_all.view(row * h, &[h]).unwrap();
        let tg = tgate_all.view(row, &[1]).unwrap();
        let act = Tensor::zeros(&ctx, &[used * ff], DType::BF16).unwrap();
        let out = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_gate_up(&ctx, p, &wg, &wu, ff, &tx, &ts, &act, 1, used).unwrap();
            p.memory_barrier().unwrap();
            moe_down(
                &ctx,
                p,
                &wd,
                ff,
                h,
                &act,
                &ts,
                &tc,
                Some(SharedAdd { out: &tsh, gate: &tg }),
                &out,
                1,
                used,
            )
            .unwrap();
        });
        let xv = &x_all[row * h..(row + 1) * h];
        let sig_sh = 1.0 / (1.0 + (-gate_all[row]).exp());
        let mut expect = vec![0f32; h];
        for s in 0..used {
            let e = sel_all[row * used + s] as usize;
            let mut a_cpu = vec![0f32; ff];
            for j in 0..ff {
                let g =
                    round_bf16(dot(&cg[(e * ff + j) * h..(e * ff + j + 1) * h], xv));
                let u =
                    round_bf16(dot(&cu[(e * ff + j) * h..(e * ff + j + 1) * h], xv));
                a_cpu[j] = round_bf16((g / (1.0 + (-g).exp())) * u);
            }
            let w = sc_all[row * used + s];
            for o in 0..h {
                let d = round_bf16(dot(
                    &cd[(e * h + o) * ff..(e * h + o + 1) * ff],
                    &a_cpu,
                ));
                expect[o] += w * d;
            }
        }
        for o in 0..h {
            expect[o] = round_bf16(expect[o] + sig_sh * sh_all[row * h + o]);
        }
        assert_close(&out.to_f32().unwrap(), &expect, 5e-2, 2e-2);
        single_bytes.extend_from_slice(out.raw_bytes());
    }

    // 2. Grouped verify Q6_K matches m = 1 across m = 2, 4, 6, 8 (bit-exact when enabled).
    if use_verify_grouped_moe_for(&ctx, GgmlType::Q6K, GgmlType::Q6K, 2) {
        let scratch = MoeGroupScratch::new(&ctx, max_m * used, experts, ff, h).unwrap();
        for m in [2usize, 4, 6, 8] {
            let tx = tx_all.view(0, &[m * h]).unwrap();
            let ts = tsel_all.view(0, &[m * used]).unwrap();
            let tc = tsc_all.view(0, &[m * used]).unwrap();
            let tsh = tsh_all.view(0, &[m * h]).unwrap();
            let tg = tgate_all.view(0, &[m]).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_verify_grouped(
                    &ctx,
                    p,
                    &wg,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &ts,
                    &tc,
                    SharedAdd { out: &tsh, gate: &tg },
                    &out,
                    &scratch,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            assert_eq!(
                out.raw_bytes(),
                &single_bytes[..m * h * 2],
                "grouped Q6_K verify m={m} differs from m=1"
            );
        }

        // 3. Skipped expert (`slot_of[e] == u32::MAX`) contributes zero (only shared remains).
        let slot_of = vec![u32::MAX; experts];
        let tslot = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&slot_of),
            &[experts],
            DType::U32,
        )
        .unwrap();
        let m = 4usize;
        let tx = tx_all.view(0, &[m * h]).unwrap();
        let ts = tsel_all.view(0, &[m * used]).unwrap();
        let tc = tsc_all.view(0, &[m * used]).unwrap();
        let tsh = tsh_all.view(0, &[m * h]).unwrap();
        let tg = tgate_all.view(0, &[m]).unwrap();
        let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_verify_grouped(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &ts,
                &tc,
                SharedAdd { out: &tsh, gate: &tg },
                &out,
                &scratch,
                Some(&tslot),
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut expect = vec![0f32; m * h];
        for row in 0..m {
            let sig = 1.0 / (1.0 + (-gate_all[row]).exp());
            for o in 0..h {
                expect[row * h + o] = round_bf16(sig * sh_all[row * h + o]);
            }
        }
        assert_close(&got, &expect, 1e-4, 1e-4);
    }
}

/// Fused wide hyper-connection read with Q8_0 down/inject/up (`m = 5..=8`)
/// matches `m = 1` bit-for-bit.
#[test]
fn hc_read_q8_0_wide_m5_to_m8_matches_m1_bit_for_bit() {
    let ctx = ctx();
    if !(ctx.matrix_units() && ctx.shader_int8()) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9403);
    let (h, g, r, ni) = (128usize, 4usize, 256usize, 5usize);
    let wide = g * h;
    let eps = 1e-6f32;
    let w_bias = 1.0f32;
    let max_m = GEMV_MAX_ROWS_WIDE;

    let (_, t_norm) = bf16_input(&ctx, &mut rng, wide);
    let raw_down = random_blocks(&mut rng, GgmlType::Q8_0, r * wide);
    let raw_inj = random_blocks(&mut rng, GgmlType::Q8_0, ni * wide);
    let raw_up = random_blocks(&mut rng, GgmlType::Q8_0, wide * r);
    let w_down = QWeight::from_bytes(&ctx, &raw_down, GgmlType::Q8_0, wide, r).unwrap();
    let w_inj = QWeight::from_bytes(&ctx, &raw_inj, GgmlType::Q8_0, wide, ni).unwrap();
    let w_up = QWeight::from_bytes(&ctx, &raw_up, GgmlType::Q8_0, r, wide).unwrap();
    let (_, t_hyper_all) = bf16_input(&ctx, &mut rng, max_m * wide);

    let mut single_mixed = Vec::new();
    let mut single_inj = Vec::new();
    for row in 0..max_m {
        let th = t_hyper_all.view(row * wide, &[wide]).unwrap();
        let td = Tensor::zeros(&ctx, &[r], DType::BF16).unwrap();
        let ti = Tensor::zeros(&ctx, &[ni], DType::BF16).unwrap();
        let tr = Tensor::zeros(&ctx, &[g], DType::F32).unwrap();
        let tm = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_read_gguf(
                &ctx,
                p,
                &th,
                &t_norm,
                &w_down,
                Some(&w_inj),
                &w_up,
                &td,
                &ti,
                &tr,
                &tm,
                h,
                g,
                eps,
                w_bias,
                1,
            )
            .unwrap();
        });
        single_mixed.extend_from_slice(tm.raw_bytes());
        single_inj.extend_from_slice(ti.raw_bytes());
    }
    for m in 5..=max_m {
        let th = t_hyper_all.view(0, &[m * wide]).unwrap();
        let td = Tensor::zeros(&ctx, &[m * r], DType::BF16).unwrap();
        let ti = Tensor::zeros(&ctx, &[m * ni], DType::BF16).unwrap();
        let tr = Tensor::zeros(&ctx, &[m * g], DType::F32).unwrap();
        let tm = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
        run(&ctx, |p| {
            hc_read_gguf(
                &ctx,
                p,
                &th,
                &t_norm,
                &w_down,
                Some(&w_inj),
                &w_up,
                &td,
                &ti,
                &tr,
                &tm,
                h,
                g,
                eps,
                w_bias,
                m,
            )
            .unwrap();
        });
        assert_eq!(
            tm.raw_bytes(),
            &single_mixed[..m * h * 2],
            "hc_read_q8_0 mixed m={m} differs from m=1"
        );
        assert_eq!(
            ti.raw_bytes(),
            &single_inj[..m * ni * 2],
            "hc_read_q8_0 inj m={m} differs from m=1"
        );
    }
}

/// Fused router top-k + expert grouping (`qg_moe_router_topk_group_e8` and
/// `_slots_e8`) matches unfused `moe_router_topk_rows` + `dispatch_moe_group`
/// bit-for-bit across `m = 2..=8` and both `renorm` settings, for the published
/// 256 experts and pruned counts (rows of an odd count start off a word, and 8
/// experts leave the router nothing to drop).
#[cfg(target_os = "linux")]
#[test]
fn moe_router_topk_group_e8_matches_unfused() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x2026_1207);
    for e in [256usize, 192, 154, 128, 255, 8] {
        check_router_topk_group_e8(&ctx, &mut rng, e);
    }
}

#[cfg(target_os = "linux")]
fn check_router_topk_group_e8(ctx: &MetalContext, rng: &mut StdRng, e: usize) {
    let (k, cap) = (8usize, 4usize);
    let slot_map: Vec<u32> =
        (0..e as u32).map(|i| if i % 7 == 0 { 999 } else { i % 64 }).collect();
    let t_slot_of =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&slot_map), &[e], DType::U32)
            .unwrap();
    for m in 2..=8usize {
        let (_, t_logits_1d) = bf16_input(ctx, rng, m * e);
        let t_logits = t_logits_1d.view(0, &[m, e]).unwrap();
        for renorm in [false, true] {
            for use_slots in [false, true] {
                let ref_idx = Tensor::zeros(ctx, &[m, k], DType::U32).unwrap();
                let ref_sc = Tensor::zeros(ctx, &[m, k], DType::F32).unwrap();
                let ref_grp = MoeGroupScratch::new(ctx, m * k, e, 512, 64).unwrap();
                let fused_idx = Tensor::zeros(ctx, &[m, k], DType::U32).unwrap();
                let fused_sc = Tensor::zeros(ctx, &[m, k], DType::F32).unwrap();
                let fused_grp = MoeGroupScratch::new(ctx, m * k, e, 512, 64).unwrap();
                let slot_of = use_slots.then_some(&t_slot_of);
                let n_slots = if use_slots { 64 } else { e };
                run(ctx, |p| {
                    crate::kernels::moe::moe_router_topk_rows(
                        ctx, p, &t_logits, &ref_idx, &ref_sc, renorm,
                    )
                    .unwrap();
                    p.memory_barrier().unwrap();
                    dispatch_moe_group(
                        ctx,
                        p,
                        &ref_idx,
                        &ref_grp,
                        slot_of,
                        m * k,
                        e,
                        n_slots,
                        cap,
                        256,
                        false,
                    )
                    .unwrap();
                    moe_router_topk_group_e8(
                        ctx,
                        p,
                        &t_logits,
                        &fused_idx,
                        &fused_sc,
                        &fused_grp,
                        slot_of.map(|t| (t, n_slots)),
                        m,
                        e,
                        k,
                        renorm,
                        cap,
                    )
                    .unwrap();
                });
                assert_eq!(
                    fused_idx.to_u32().unwrap(),
                    ref_idx.to_u32().unwrap(),
                    "idx E={e} m={m} renorm={renorm} slots={use_slots}"
                );
                if renorm {
                    assert_eq!(
                        fused_sc.raw_bytes(),
                        ref_sc.raw_bytes(),
                        "scores E={e} m={m} renorm=true slots={use_slots}"
                    );
                } else {
                    assert_close(
                        &fused_sc.to_f32().unwrap(),
                        &ref_sc.to_f32().unwrap(),
                        1e-6,
                        1e-6,
                    );
                }
                let ref_tc = ref_grp.tile_count.to_u32().unwrap()[0] as usize;
                let fused_tc = fused_grp.tile_count.to_u32().unwrap()[0] as usize;
                assert_eq!(
                    fused_tc, ref_tc,
                    "tile_count E={e} m={m} renorm={renorm} slots={use_slots}"
                );
                assert_eq!(
                    &fused_grp.tiles.to_u32().unwrap()[..fused_tc * 3],
                    &ref_grp.tiles.to_u32().unwrap()[..ref_tc * 3],
                    "tiles E={e} m={m} renorm={renorm} slots={use_slots}"
                );
                assert_eq!(
                    &fused_grp.pairs.to_u32().unwrap()[..m * k],
                    &ref_grp.pairs.to_u32().unwrap()[..m * k],
                    "pairs E={e} m={m} renorm={renorm} slots={use_slots}"
                );
            }
        }
    }
}

/// Fused SwiGLU + Q8_0 GEMV (`gemv_q8_0_from_swiglu`) matches unfused
/// `silu_mul_bf16` + `gemv_sets` across `m = 1..=8`: bit-for-bit on G16 when
/// `gemv_sets` uses the same G16 Q8_0 reduction order, and within BF16
/// rounding (plus bit-for-bit row invariance across `m = 1..=8`) when
/// `gemv_sets` routes through exact-F32 NAX `qg_cmat_q8_0`.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_0_from_swiglu_matches_unfused() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x2026_1208);
    let (n, k) = (64usize, 512usize);
    let raw_w = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
    let w = QWeight::from_bytes(&ctx, &raw_w, GgmlType::Q8_0, k, n).unwrap();
    let (_, t_gate_all) = bf16_input(&ctx, &mut rng, GEMV_MAX_ROWS_WIDE * k);
    let (_, t_up_all) = bf16_input(&ctx, &mut rng, GEMV_MAX_ROWS_WIDE * k);
    let mut ref_m1_rows: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_WIDE);
    for r in 0..GEMV_MAX_ROWS_WIDE {
        let g_r = t_gate_all.view(r * k, &[1, k]).unwrap();
        let u_r = t_up_all.view(r * k, &[1, k]).unwrap();
        let y_r = Tensor::zeros(&ctx, &[1, n], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemv_q8_0_from_swiglu(&ctx, p, &g_r, &u_r, &w, &y_r, 1).unwrap();
        });
        ref_m1_rows.push(y_r.raw_bytes().to_vec());
    }
    for m in 1..=GEMV_MAX_ROWS_WIDE {
        let t_gate = t_gate_all.view(0, &[m, k]).unwrap();
        let t_up = t_up_all.view(0, &[m, k]).unwrap();
        let t_act = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();
        let y_ref = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        let y_fused = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        run(&ctx, |p| {
            crate::kernels::elementwise::silu_mul_bf16(&ctx, p, &t_gate, &t_up, &t_act)
                .unwrap();
            p.memory_barrier().unwrap();
            gemv_sets(&ctx, p, &t_act, &[(&w, &y_ref)], m, k, None).unwrap();
            gemv_q8_0_from_swiglu(&ctx, p, &t_gate, &t_up, &w, &y_fused, m).unwrap();
        });
        let fused_bytes = y_fused.raw_bytes();
        for (r, want_row) in ref_m1_rows.iter().enumerate().take(m) {
            assert_eq!(
                &fused_bytes[r * n * 2..(r + 1) * n * 2],
                want_row.as_slice(),
                "gemv_q8_0_from_swiglu m={m} row={r} not bit-exact with m=1"
            );
        }
        if (ctx.matrix_units() && cmat_q8_0_auto_allowed(m)) || ctx.shader_int8() {
            assert_close(
                &y_fused.to_f32().unwrap(),
                &y_ref.to_f32().unwrap(),
                2e-2,
                2e-2,
            );
        } else {
            assert_eq!(fused_bytes, y_ref.raw_bytes(), "gemv_q8_0_from_swiglu m={m}");
        }
    }
}

/// Fused Q8_0 GEMV + HC inject (`gemv_q8_0_hc_inject`) matches unfused
/// `gemv_sets` + `hc_inject_bf16` across `m = 1..=8`: bit-for-bit on G16 when
/// `gemv_sets` uses the same G16 Q8_0 reduction order, and within BF16
/// rounding (plus bit-for-bit row invariance across `m = 1..=8`) when
/// `gemv_sets` routes through exact-F32 NAX `qg_cmat_q8_0`.
#[cfg(target_os = "linux")]
#[test]
fn gemv_q8_0_hc_inject_matches_unfused() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x2026_1209);
    let (h, k, g) = (64usize, 256usize, 4usize);
    let raw_w = random_blocks(&mut rng, GgmlType::Q8_0, h * k);
    let w = QWeight::from_bytes(&ctx, &raw_w, GgmlType::Q8_0, k, h).unwrap();
    let (_, t_x_all) = bf16_input(&ctx, &mut rng, GEMV_MAX_ROWS_WIDE * k);
    let (_, t_inj_all) = bf16_input(&ctx, &mut rng, GEMV_MAX_ROWS_WIDE * g);
    let (h_vals_all, _) = bf16_input(&ctx, &mut rng, GEMV_MAX_ROWS_WIDE * g * h);
    let mut ref_m1_rows: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_WIDE);
    for r in 0..GEMV_MAX_ROWS_WIDE {
        let x_r = t_x_all.view(r * k, &[1, k]).unwrap();
        let inj_r = t_inj_all.view(r * g, &[1, g]).unwrap();
        let h_r = Tensor::from_f32_as_bf16(
            &ctx,
            &h_vals_all[r * g * h..(r + 1) * g * h],
            &[1, g * h],
        )
        .unwrap();
        run(&ctx, |p| {
            gemv_q8_0_hc_inject(
                &ctx,
                p,
                &x_r,
                &w,
                HcInjectTarget { hyper: &h_r, inj: &inj_r, g },
                1,
            )
            .unwrap();
        });
        ref_m1_rows.push(h_r.raw_bytes().to_vec());
    }
    for m in 1..=GEMV_MAX_ROWS_WIDE {
        let t_x = t_x_all.view(0, &[m, k]).unwrap();
        let t_inj = t_inj_all.view(0, &[m, g]).unwrap();
        let t_hyper_ref =
            Tensor::from_f32_as_bf16(&ctx, &h_vals_all[..m * g * h], &[m, g * h])
                .unwrap();
        let t_hyper_fused =
            Tensor::from_f32_as_bf16(&ctx, &h_vals_all[..m * g * h], &[m, g * h])
                .unwrap();
        let t_branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemv_sets(&ctx, p, &t_x, &[(&w, &t_branch)], m, k, None).unwrap();
            p.memory_barrier().unwrap();
            crate::kernels::hc::hc_inject_bf16(
                &ctx,
                p,
                &t_hyper_ref,
                &t_branch,
                &t_inj,
                h,
                g,
            )
            .unwrap();
            gemv_q8_0_hc_inject(
                &ctx,
                p,
                &t_x,
                &w,
                HcInjectTarget { hyper: &t_hyper_fused, inj: &t_inj, g },
                m,
            )
            .unwrap();
        });
        let fused_bytes = t_hyper_fused.raw_bytes();
        let row_bytes = g * h * 2;
        for (r, want_row) in ref_m1_rows.iter().enumerate().take(m) {
            assert_eq!(
                &fused_bytes[r * row_bytes..(r + 1) * row_bytes],
                want_row.as_slice(),
                "gemv_q8_0_hc_inject m={m} row={r} not bit-exact with m=1"
            );
        }
        if (ctx.matrix_units() && cmat_q8_0_auto_allowed(m)) || ctx.shader_int8() {
            assert_close(
                &t_hyper_fused.to_f32().unwrap(),
                &t_hyper_ref.to_f32().unwrap(),
                2e-2,
                2e-2,
            );
        } else {
            assert_eq!(
                fused_bytes,
                t_hyper_ref.raw_bytes(),
                "gemv_q8_0_hc_inject m={m}"
            );
        }
    }
}

/// Fused MoE down/combine + HC inject (`moe_down_hc_inject` and
/// `moe_verify_grouped_hc_inject`) match unfused `moe_down`/`moe_verify_grouped`
/// + `hc_inject_bf16` bit-for-bit.
#[cfg(target_os = "linux")]
#[test]
fn moe_hc_inject_epilogues_match_unfused() {
    let ctx = MetalContext::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x2026_1210);
    let (experts, ff, h, used, g) = (8usize, 512usize, 64usize, 4usize, 4usize);
    let raw_g = random_blocks(&mut rng, GgmlType::Q6K, experts * ff * 256);
    let raw_u = random_blocks(&mut rng, GgmlType::Q6K, experts * ff * 256);
    let raw_d = random_blocks(&mut rng, GgmlType::Q6K, experts * h * ff);
    let wg =
        QWeight::from_bytes(&ctx, &raw_g, GgmlType::Q6K, 256, experts * ff).unwrap();
    let wu =
        QWeight::from_bytes(&ctx, &raw_u, GgmlType::Q6K, 256, experts * ff).unwrap();
    let wd = QWeight::from_bytes(&ctx, &raw_d, GgmlType::Q6K, ff, experts * h).unwrap();

    // 1. moe_down_hc_inject (m = 1, 2)
    for m in [1usize, 2] {
        let (_, tact) = bf16_input(&ctx, &mut rng, m * used * ff);
        let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
        let (_, tsg) = bf16_input(&ctx, &mut rng, m);
        let (_, tinj) = bf16_input(&ctx, &mut rng, m * g);
        let (hv, t_hyper_ref) = bf16_input(&ctx, &mut rng, m * g * h);
        let t_hyper_fused = Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).unwrap();
        let sel: Vec<u32> =
            (0..m * used).map(|s| ((s * 3 + 1) % experts) as u32).collect();
        let scores: Vec<f32> =
            (0..m * used).map(|_| rng.gen_range(0.05..0.4)).collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[m * used],
            DType::U32,
        )
        .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[m * used]).unwrap();
        let t_branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_down(
                &ctx,
                p,
                &wd,
                ff,
                h,
                &tact,
                &tsel,
                &tsc,
                Some(SharedAdd { out: &tsh, gate: &tsg }),
                &t_branch,
                m,
                used,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            crate::kernels::hc::hc_inject_bf16(
                &ctx,
                p,
                &t_hyper_ref,
                &t_branch,
                &tinj,
                h,
                g,
            )
            .unwrap();
            moe_down_hc_inject(
                &ctx,
                p,
                &wd,
                ff,
                h,
                &tact,
                &tsel,
                &tsc,
                Some(SharedAdd { out: &tsh, gate: &tsg }),
                HcInjectTarget { hyper: &t_hyper_fused, inj: &tinj, g },
                m,
                used,
            )
            .unwrap();
        });
        assert_eq!(
            t_hyper_fused.raw_bytes(),
            t_hyper_ref.raw_bytes(),
            "moe_down_hc_inject m={m}"
        );
    }

    // 2. moe_verify_grouped_hc_inject (m = 2, 3, 4)
    for m in 2..=4usize {
        let (_, tx) = bf16_input(&ctx, &mut rng, m * 256);
        let (_, tsh) = bf16_input(&ctx, &mut rng, m * h);
        let (_, tsg) = bf16_input(&ctx, &mut rng, m);
        let (_, tinj) = bf16_input(&ctx, &mut rng, m * g);
        let (hv, t_hyper_ref) = bf16_input(&ctx, &mut rng, m * g * h);
        let t_hyper_fused = Tensor::from_f32_as_bf16(&ctx, &hv, &[m, g * h]).unwrap();
        let sel: Vec<u32> =
            (0..m * used).map(|s| ((s * 5 + 1) % experts) as u32).collect();
        let scores: Vec<f32> =
            (0..m * used).map(|_| rng.gen_range(0.05..0.4)).collect();
        let tsel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel),
            &[m * used],
            DType::U32,
        )
        .unwrap();
        let tsc = Tensor::from_f32(&ctx, &scores, &[m * used]).unwrap();
        let t_branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
        let sc_ref = MoeGroupScratch::new(&ctx, m * used, experts, ff, h).unwrap();
        let sc_fused = MoeGroupScratch::new(&ctx, m * used, experts, ff, h).unwrap();
        run(&ctx, |p| {
            moe_verify_grouped(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &t_branch,
                &sc_ref,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
            p.memory_barrier().unwrap();
            crate::kernels::hc::hc_inject_bf16(
                &ctx,
                p,
                &t_hyper_ref,
                &t_branch,
                &tinj,
                h,
                g,
            )
            .unwrap();
            moe_verify_grouped_hc_inject(
                &ctx,
                p,
                &wg,
                &wu,
                &wd,
                ff,
                h,
                &tx,
                &tsel,
                &tsc,
                SharedAdd { out: &tsh, gate: &tsg },
                &t_branch,
                &sc_fused,
                None,
                m,
                used,
                experts,
                false,
                HcInjectTarget { hyper: &t_hyper_fused, inj: &tinj, g },
            )
            .unwrap();
        });
        assert_eq!(
            t_hyper_fused.raw_bytes(),
            t_hyper_ref.raw_bytes(),
            "moe_verify_grouped_hc_inject m={m}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn qg_cmat_bf16_matches_cpu_and_is_row_invariant_m1_to_m16() {
    let ctx = ctx();
    if !ctx.matrix_units() || !cmat_bf16_enabled() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xC4A7_BF16);

    // Threshold selection must depend strictly on each weight's rows (never on m).
    for m in 1..=GEMV_MAX_ROWS_CMAT {
        assert_eq!(cmat_bf16_variant(1023).0, "qg_cmat_bf16_n16_sk8");
        assert_eq!(cmat_bf16_variant(1024).0, "qg_cmat_bf16_n16_sk4");
        assert_eq!(cmat_bf16_variant(4096).0, "qg_cmat_bf16_n16_sk4");
        assert_eq!(cmat_bf16_variant(6144).0, "qg_cmat_bf16_n16_sk4");
        assert_eq!(cmat_bf16_variant(16383).0, "qg_cmat_bf16_n16_sk4");
        assert_eq!(cmat_bf16_variant(16384).0, "qg_cmat_bf16_n32_sg4");
        assert!(gemv_supports_wide(&ctx, GgmlType::Bf16, 2048, 256, m));
    }
    assert!(!gemv_supports_wide(
        &ctx,
        GgmlType::Bf16,
        2048,
        256,
        GEMV_MAX_ROWS_CMAT + 1
    ));
    assert!(!gemv_supports_wide(&ctx, GgmlType::Bf16, 96, 256, 9));
    assert!(!gemv_supports_wide(&ctx, GgmlType::Q8_0, 2048, 256, 9));

    struct Case {
        label: &'static str,
        k: usize,
        x_stride_pad: usize,
        y_stride_pad: Option<usize>,
        rows: &'static [usize],
        out_dtypes: &'static [DType],
        expected_kernel: &'static str,
        check_cpu_rows: usize,
    }
    let cases = [
        Case {
            label: "n16_sk8_k64_zero_iter_subgroups",
            k: 64,
            x_stride_pad: 0,
            y_stride_pad: None,
            rows: &[256],
            out_dtypes: &[DType::BF16],
            expected_kernel: "qg_cmat_bf16_n16_sk8",
            check_cpu_rows: 256,
        },
        Case {
            label: "n16_sk8_tail_f32",
            k: 256,
            x_stride_pad: 16,
            y_stride_pad: Some(7),
            rows: &[333],
            out_dtypes: &[DType::F32],
            expected_kernel: "qg_cmat_bf16_n16_sk8",
            check_cpu_rows: 333,
        },
        Case {
            label: "n16_sk8_4sets_mixed_out_and_strides",
            k: 128,
            x_stride_pad: 24,
            y_stride_pad: Some(11),
            rows: &[113, 256, 65, 19],
            out_dtypes: &[DType::BF16, DType::F32, DType::BF16, DType::F32],
            expected_kernel: "qg_cmat_bf16_n16_sk8",
            check_cpu_rows: 256,
        },
        Case {
            label: "n16_sk4_3sets_tail",
            k: 128,
            x_stride_pad: 8,
            y_stride_pad: None,
            rows: &[1025, 1117, 1024],
            out_dtypes: &[DType::BF16, DType::BF16, DType::F32],
            expected_kernel: "qg_cmat_bf16_n16_sk4",
            check_cpu_rows: 517,
        },
        Case {
            label: "n16_sk4_4097_tail",
            k: 64,
            x_stride_pad: 0,
            y_stride_pad: Some(5),
            rows: &[4097],
            out_dtypes: &[DType::BF16],
            expected_kernel: "qg_cmat_bf16_n16_sk4",
            check_cpu_rows: 4097,
        },
        Case {
            label: "n32_sg4_tail_f32_and_bf16",
            k: 64,
            x_stride_pad: 0,
            y_stride_pad: None,
            rows: &[16385],
            out_dtypes: &[DType::F32],
            expected_kernel: "qg_cmat_bf16_n32_sg4",
            check_cpu_rows: 16385,
        },
    ];

    for case in cases {
        let k = case.k;
        let x_stride = k + case.x_stride_pad;
        let max_n = case.rows.iter().copied().max().unwrap();
        let y_stride = case.y_stride_pad.map(|p| max_n + p);

        let mut ws = Vec::with_capacity(case.rows.len());
        let mut ws_f32 = Vec::with_capacity(case.rows.len());
        for &n in case.rows {
            let raw = random_blocks(&mut rng, GgmlType::Bf16, n * k);
            let w_f32 = decode(GgmlType::Bf16, &raw);
            let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, k, n).unwrap();
            ws.push(w);
            ws_f32.push(w_f32);
        }

        // Prepare 16 activation rows with explicit stride padding.
        let mut x_host = vec![0.0f32; GEMV_MAX_ROWS_CMAT * x_stride];
        for r in 0..GEMV_MAX_ROWS_CMAT {
            for c in 0..k {
                x_host[r * x_stride + c] =
                    bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32();
            }
        }
        let x_all =
            Tensor::from_f32_as_bf16(&ctx, &x_host, &[GEMV_MAX_ROWS_CMAT * x_stride])
                .unwrap();

        // Run m = 1 for every row r in 0..16 as the bit-exact reference.
        let mut ref_bytes: Vec<Vec<Vec<u8>>> =
            vec![Vec::with_capacity(GEMV_MAX_ROWS_CMAT); case.rows.len()];
        for r in 0..GEMV_MAX_ROWS_CMAT {
            let x_r = x_all.view(r * x_stride, &[k]).unwrap();
            let ys: Vec<Tensor> = case
                .rows
                .iter()
                .zip(case.out_dtypes)
                .map(|(&n, &dt)| Tensor::zeros(&ctx, &[n], dt).unwrap())
                .collect();
            let sets: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys).collect();
            let sel = cmat_bf16_select(&ctx, &sets, &x_r, 1, x_stride)
                .expect("cmat_bf16_select must match");
            assert_eq!(sel.0, case.expected_kernel, "{} m=1", case.label);
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &x_r, &sets, 1, x_stride, y_stride).unwrap();
            });
            for (s, (y, &dt)) in ys.iter().zip(case.out_dtypes).enumerate() {
                let n = case.rows[s];
                let bytes = y.raw_bytes();
                let elem_bytes = if dt == DType::BF16 { 2 } else { 4 };
                ref_bytes[s].push(bytes[..n * elem_bytes].to_vec());

                // CPU parity check on the m = 1 reference rows.
                let vals = y.to_f32().unwrap();
                let x_row = &x_host[r * x_stride..r * x_stride + k];
                let check_n = n.min(case.check_cpu_rows);
                for col in 0..check_n {
                    let want = dot(&ws_f32[s][col * k..(col + 1) * k], x_row);
                    let got = vals[col];
                    let tol = if dt == DType::BF16 {
                        2.0 * (want.abs() * (1.0 / 128.0)).max(1e-5)
                    } else {
                        1e-4 + 1e-5 * want.abs()
                    };
                    assert!(
                        (got - want).abs() <= tol,
                        "{} set={s} r={r} col={col} dt={dt:?}: got={got} want={want} tol={tol}",
                        case.label
                    );
                }
            }
        }

        // Run m = 2..=16 and assert strict bit-exact row invariance against m = 1.
        for m in 2..=GEMV_MAX_ROWS_CMAT {
            let ys: Vec<Tensor> = case
                .rows
                .iter()
                .zip(case.out_dtypes)
                .map(|(&n, &dt)| {
                    let stride = y_stride.unwrap_or(n);
                    Tensor::zeros(&ctx, &[m * stride], dt).unwrap()
                })
                .collect();
            let sets: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys).collect();
            let sel = cmat_bf16_select(&ctx, &sets, &x_all, m, x_stride)
                .expect("cmat_bf16_select must match");
            assert_eq!(sel.0, case.expected_kernel, "{} m={m}", case.label);
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &x_all, &sets, m, x_stride, y_stride).unwrap();
            });
            for (s, (y, &dt)) in ys.iter().zip(case.out_dtypes).enumerate() {
                let n = case.rows[s];
                let stride = y_stride.unwrap_or(n);
                let elem_bytes = if dt == DType::BF16 { 2 } else { 4 };
                let got_all = y.raw_bytes();
                for (r, expected) in ref_bytes[s][..m].iter().enumerate() {
                    let off = r * stride * elem_bytes;
                    let got_row = &got_all[off..off + n * elem_bytes];
                    assert_eq!(
                        got_row,
                        expected.as_slice(),
                        "{} set={s} m={m} r={r} dt={dt:?}: not bit-exact with m=1",
                        case.label
                    );
                }
            }
        }
    }

    // Verify gemv_sets_groups_x + gemv_sets_indirect matches direct gemv_sets bit-for-bit.
    let (k, n0, n1, m) = (128usize, 333usize, 100usize, 7usize);
    let raw0 = random_blocks(&mut rng, GgmlType::Bf16, n0 * k);
    let raw1 = random_blocks(&mut rng, GgmlType::Bf16, n1 * k);
    let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Bf16, k, n0).unwrap();
    let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Bf16, k, n1).unwrap();
    let (_, x) = bf16_input(&ctx, &mut rng, m * k);
    let y0_dir = Tensor::zeros(&ctx, &[m * n0], DType::BF16).unwrap();
    let y1_dir = Tensor::zeros(&ctx, &[m * n1], DType::F32).unwrap();
    let y0_ind = Tensor::zeros(&ctx, &[m * n0], DType::BF16).unwrap();
    let y1_ind = Tensor::zeros(&ctx, &[m * n1], DType::F32).unwrap();
    let sets_dir = [(&w0, &y0_dir), (&w1, &y1_dir)];
    let sets_ind = [(&w0, &y0_ind), (&w1, &y1_ind)];
    let gx = gemv_sets_groups_x(&ctx, &x, &sets_dir, m, k).unwrap();
    let ind_args = [gx as u32, 1u32, 1u32];
    let ind =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&ind_args), &[3], DType::U32)
            .unwrap();
    run(&ctx, |p| {
        gemv_sets(&ctx, p, &x, &sets_dir, m, k, None).unwrap();
        gemv_sets_indirect(&ctx, p, &x, &sets_ind, m, k, None, &ind).unwrap();
    });
    assert_eq!(y0_ind.raw_bytes(), y0_dir.raw_bytes(), "indirect bf16 set 0");
    assert_eq!(y1_ind.raw_bytes(), y1_dir.raw_bytes(), "indirect f32 set 1");

    // Verify grouped-vs-separate bit-exact invariance across mixed split-K
    // tiers covering every boundary: (512, 2048) spans n16_sk8 + n16_sk4, and
    // (4096, 16384) spans n16_sk4 + n32_sg4.
    let (km, mm) = (128usize, 4usize);
    let (_, xm) = bf16_input(&ctx, &mut rng, mm * km);
    for (label, na, nb) in
        [("sk8_sk4", 512usize, 2048usize), ("sk4_sg4", 4096usize, 16384usize)]
    {
        assert_ne!(
            cmat_bf16_variant(na),
            cmat_bf16_variant(nb),
            "mixed-tier case {label} must span distinct variants"
        );
        let rawa = random_blocks(&mut rng, GgmlType::Bf16, na * km);
        let rawb = random_blocks(&mut rng, GgmlType::Bf16, nb * km);
        let wa = QWeight::from_bytes(&ctx, &rawa, GgmlType::Bf16, km, na).unwrap();
        let wb = QWeight::from_bytes(&ctx, &rawb, GgmlType::Bf16, km, nb).unwrap();
        let ya_grp = Tensor::zeros(&ctx, &[mm * na], DType::BF16).unwrap();
        let yb_grp = Tensor::zeros(&ctx, &[mm * nb], DType::BF16).unwrap();
        let ya_sep = Tensor::zeros(&ctx, &[mm * na], DType::BF16).unwrap();
        let yb_sep = Tensor::zeros(&ctx, &[mm * nb], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemv_sets(&ctx, p, &xm, &[(&wa, &ya_grp), (&wb, &yb_grp)], mm, km, None)
                .unwrap();
            gemv_sets(&ctx, p, &xm, &[(&wa, &ya_sep)], mm, km, None).unwrap();
            gemv_sets(&ctx, p, &xm, &[(&wb, &yb_sep)], mm, km, None).unwrap();
        });
        assert_eq!(
            ya_grp.raw_bytes(),
            ya_sep.raw_bytes(),
            "mixed-tier {label} grouped vs separate set a"
        );
        assert_eq!(
            yb_grp.raw_bytes(),
            yb_sep.raw_bytes(),
            "mixed-tier {label} grouped vs separate set b"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn qg_cmat_bf16_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xBF16_7131);
    let repeat = timing_repeat();
    let shapes = [
        ("BF16 256x2048", 2048usize, 256usize),
        ("BF16 2048x2048", 2048, 2048),
        ("BF16 4096x2048", 2048, 4096),
        ("BF16 6144x2048", 2048, 6144),
        ("BF16 16384x2048", 2048, 16384),
        ("BF16 32768x2048", 2048, 32768),
        ("BF16 151936x2048", 2048, 151936),
    ];
    for (label, k, n) in shapes {
        let copies = if n >= 32768 { 1 } else { 4 };
        let ws: Vec<QWeight> = (0..copies)
            .map(|_| {
                let raw = random_blocks(&mut rng, GgmlType::Bf16, n * k);
                QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, k, n).unwrap()
            })
            .collect();
        let (cmat_name, cmat_rpt, cmat_tg) = cmat_bf16_variant(n);
        let cmat_pipe = ctx.pipeline(cmat_name, SOURCE, MslVersion::V3_1).unwrap();
        let cmat_groups = n.div_ceil(cmat_rpt);
        let bytes = (n * k * 2) as f64;
        for m in [1usize, 2, 3, 4, 8, 16] {
            let (_, x) = bf16_input(&ctx, &mut rng, m * k);
            let y = Tensor::zeros(&ctx, &[m * n], DType::BF16).unwrap();
            let p_k = u32_bytes(k);
            let p_m = u32_bytes(m);
            let p_n = u32_bytes(n);
            let p_0 = u32_bytes(0);
            let p_bf = u32_bytes(1);
            let cmat_params: [&[u8]; 9] =
                [&p_k, &p_m, &p_n, &p_0, &p_0, &p_0, &p_k, &p_0, &p_bf];
            let per_cmat = best_pass(&ctx, repeat, |p, r| {
                let wb = ws[r % copies].t.binding();
                let bindings = [
                    x.binding(),
                    wb,
                    x.binding(),
                    x.binding(),
                    x.binding(),
                    y.binding(),
                    x.binding(),
                    x.binding(),
                    x.binding(),
                ];
                p.dispatch_at(
                    &cmat_pipe,
                    &bindings,
                    &cmat_params,
                    Grid::Threadgroups {
                        groups: (cmat_groups, 1, 1),
                        threadgroup: (cmat_tg, 1, 1),
                    },
                )
                .unwrap();
            });
            if m <= GEMV_MAX_ROWS_WIDE {
                let (g16_name, g16_rpt, g16_tg) = g16_gemv_name(
                    GgmlType::Bf16,
                    k,
                    m,
                    n,
                    true,
                    ctx.shader_int8(),
                    ctx.matrix_units(),
                    ctx.is_m5_ultra(),
                )
                .unwrap();
                let g16_pipe =
                    ctx.pipeline(g16_name, SOURCE, MslVersion::V3_1).unwrap();
                let g16_groups = n.div_ceil(g16_rpt);
                let p_rb = u32_bytes(k * 2);
                let p_sp = u32_bytes(1);
                let g16_params: [&[u8]; 13] = [
                    &p_k, &p_rb, &p_0, &p_0, &p_0, &p_n, &p_0, &p_0, &p_0, &p_k, &p_0,
                    &p_bf, &p_sp,
                ];
                let per_g16 = best_pass(&ctx, repeat, |p, r| {
                    let wb = ws[r % copies].t.binding();
                    let bindings = [
                        x.binding(),
                        wb,
                        x.binding(),
                        x.binding(),
                        x.binding(),
                        y.binding(),
                        x.binding(),
                        x.binding(),
                        x.binding(),
                    ];
                    p.dispatch_at(
                        &g16_pipe,
                        &bindings,
                        &g16_params,
                        Grid::Threadgroups {
                            groups: (g16_groups, 1, 1),
                            threadgroup: (g16_tg, 1, 1),
                        },
                    )
                    .unwrap();
                });
                println!(
                    "{label:18} m={m:2}  cmat({cmat_name}): {:6.1} us ({:5.1} GB/s)  g16({g16_name}): {:6.1} us ({:5.1} GB/s)  speedup={:.2}x",
                    per_cmat * 1e6,
                    bytes / per_cmat / 1e9,
                    per_g16 * 1e6,
                    bytes / per_g16 / 1e9,
                    per_g16 / per_cmat,
                );
            } else {
                println!(
                    "{label:18} m={m:2}  cmat({cmat_name}): {:6.1} us ({:5.1} GB/s)",
                    per_cmat * 1e6,
                    bytes / per_cmat / 1e9,
                );
            }
        }
    }
}

/// Regression test for `moe_ffn::project_mat` (`gguf_project_mat`) when `m = 6`
/// on a BF16 weight with `k % 64 == 0`, `rows = 512`, F32 output, and padded
/// (non-contiguous, 16-byte-aligned) `row_bytes != cols * 2`:
/// `gemv_supports_part` rejects single-pass wide/CMAT dispatch and
/// `gguf_project_mat` must fall back cleanly to 4-row chunks rather than
/// failing with `Err("GEMV of 6 rows")`.
#[cfg(target_os = "linux")]
#[test]
fn gguf_project_mat_bf16_noncontiguous_m6_falls_back_cleanly() {
    let ctx = ctx();
    if !ctx.matrix_units() || !cmat_bf16_enabled() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xB616_0006);
    let (m, k, rows) = (6usize, 4096usize, 512usize);
    let raw = random_blocks(&mut rng, GgmlType::Bf16, rows * k);
    let w_f32 = decode(GgmlType::Bf16, &raw);
    let row_bytes = k * 2 + 16;
    let mut padded = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        padded[r * row_bytes..r * row_bytes + k * 2]
            .copy_from_slice(&raw[r * k * 2..(r + 1) * k * 2]);
    }
    let wt = Tensor::from_bytes(&ctx, &padded, &[padded.len()], DType::I8).unwrap();
    let w = QWeight {
        t: wt,
        ty: GgmlType::Bf16,
        cols: k,
        rows,
        row_bytes,
        layout: crate::kernels::glm53::QWeightLayout::RowMajor,
        mlx: None,
        lora: None,
        reduction: Default::default(),
    };

    let (x_f32, x_t) = bf16_input(&ctx, &mut rng, m * k);
    let a = x_t.view(0, &[m, k]).unwrap();
    assert!(!gemv_supports_part(&ctx, &w, &a, m));

    let lin = crate::weights::LinearWeights::Gguf(crate::weights::GgufLinear {
        parts: vec![w],
    });
    let c = Tensor::zeros(&ctx, &[m * rows], DType::F32).unwrap();
    let scratch = Tensor::zeros(&ctx, &[64], DType::BF16).unwrap();
    run(&ctx, |p| {
        crate::moe_ffn::project_mat(&ctx, p, &a, &lin, &c, &scratch).unwrap();
    });
    let got = c.to_f32().unwrap();
    for i in 0..m {
        let x_row = &x_f32[i * k..(i + 1) * k];
        for col in 0..rows {
            let want = dot(&w_f32[col * k..(col + 1) * k], x_row);
            let tol = 1e-4 + 1e-5 * want.abs();
            assert!(
                (got[i * rows + col] - want).abs() <= tol,
                "row={i} col={col}: got={} want={want} tol={tol}",
                got[i * rows + col]
            );
        }
    }

    // Also verify mixed-tier `qwen_gguf::gemv_sets` rejects an invalid later
    // output before encoding the earlier split-K tier.
    let w_sk8 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, 256 * 256),
        GgmlType::Bf16,
        256,
        256,
    )
    .unwrap();
    let w_sk4 = QWeight::from_bytes(
        &ctx,
        &random_blocks(&mut rng, GgmlType::Bf16, 1024 * 256),
        GgmlType::Bf16,
        256,
        1024,
    )
    .unwrap();
    let (_, x256) = bf16_input(&ctx, &mut rng, 4 * 256);
    let sentinel = vec![-7.25f32; 4 * 256];
    let y_sk8 = Tensor::from_f32(&ctx, &sentinel, &[4 * 256]).unwrap();
    let y_short = Tensor::zeros(&ctx, &[16], DType::F32).unwrap();
    let mut err_seen = false;
    run(&ctx, |p| {
        err_seen = gemv_sets(
            &ctx,
            p,
            &x256,
            &[(&w_sk8, &y_sk8), (&w_sk4, &y_short)],
            4,
            256,
            None,
        )
        .is_err();
    });
    assert!(err_seen, "expected short-output error across mixed cmat_bf16 tiers");
    assert_eq!(
        y_sk8.to_f32().unwrap(),
        sentinel,
        "sk8 tier must not encode before validating sk4 tier output"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn qg_cmat_q8_0_matches_cpu_and_is_row_invariant_m1_to_m16() {
    let ctx = ctx();
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
        || !cmat_q8_0_enabled()
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xC4A7_0800);

    // Threshold selection must depend strictly on each weight's rows (never on m).
    for m in 1..=GEMV_MAX_ROWS_CMAT {
        assert_eq!(
            cmat_q8_0_variant(&ctx, 1023).0,
            if ctx.max_workgroup_invocations() >= 512 {
                "qg_cmat_q8_0_n16_sk16"
            } else {
                "qg_cmat_q8_0_n16_sk8"
            }
        );
        assert_eq!(cmat_q8_0_variant(&ctx, 1024).0, "qg_cmat_q8_0_n16_sk4");
        assert_eq!(cmat_q8_0_variant(&ctx, 4096).0, "qg_cmat_q8_0_n16_sk4");
        assert_eq!(cmat_q8_0_variant(&ctx, 6144).0, "qg_cmat_q8_0_n16_sk4");
        assert_eq!(cmat_q8_0_variant(&ctx, 16383).0, "qg_cmat_q8_0_n16_sk4");
        assert_eq!(cmat_q8_0_variant(&ctx, 16384).0, "qg_cmat_q8_0_n16_sk4");
        assert!(cmat_q8_0_eligible_type(&ctx, GgmlType::Q8_0, 64, 256, m, 64));
        assert!(cmat_q8_0_eligible_type(&ctx, GgmlType::Q8_0, 96, 256, m, 100));
    }
    assert!(!cmat_q8_0_eligible_type(&ctx, GgmlType::Q8_0, 32, 256, 1, 32));
    assert!(!cmat_q8_0_eligible_type(&ctx, GgmlType::Q8_0, 64, 256, 1, 66));
    assert!(!cmat_q8_0_eligible_type(
        &ctx,
        GgmlType::Q8_0,
        64,
        256,
        GEMV_MAX_ROWS_CMAT + 1,
        64
    ));
    assert!(!cmat_q8_0_eligible_type(&ctx, GgmlType::Bf16, 64, 256, 1, 64));

    struct Case {
        label: &'static str,
        k: usize,
        x_stride_pad: usize,
        y_stride_pad: Option<usize>,
        rows: &'static [usize],
        out_dtypes: &'static [DType],
        expected_kernel: &'static str,
        check_cpu_rows: usize,
    }
    let cases = [
        Case {
            label: "q8_n16_sk8_k64_zero_iter_subgroups",
            k: 64,
            x_stride_pad: 0,
            y_stride_pad: None,
            rows: &[256],
            out_dtypes: &[DType::BF16],
            expected_kernel: if ctx.max_workgroup_invocations() >= 512 {
                "qg_cmat_q8_0_n16_sk16"
            } else {
                "qg_cmat_q8_0_n16_sk8"
            },
            check_cpu_rows: 256,
        },
        Case {
            label: "q8_n16_sk8_k96_strided4_tail_f32",
            k: 96,
            x_stride_pad: 4,
            y_stride_pad: Some(7),
            rows: &[333],
            out_dtypes: &[DType::F32],
            expected_kernel: if ctx.max_workgroup_invocations() >= 512 {
                "qg_cmat_q8_0_n16_sk16"
            } else {
                "qg_cmat_q8_0_n16_sk8"
            },
            check_cpu_rows: 333,
        },
        Case {
            label: "q8_n16_sk8_4sets_mixed_out_and_strides",
            k: 128,
            x_stride_pad: 12,
            y_stride_pad: Some(11),
            rows: &[113, 256, 65, 19],
            out_dtypes: &[DType::BF16, DType::F32, DType::BF16, DType::F32],
            expected_kernel: if ctx.max_workgroup_invocations() >= 512 {
                "qg_cmat_q8_0_n16_sk16"
            } else {
                "qg_cmat_q8_0_n16_sk8"
            },
            check_cpu_rows: 256,
        },
        Case {
            label: "q8_n16_sk8_k544_multi_iter_f32",
            k: 544,
            x_stride_pad: 0,
            y_stride_pad: None,
            rows: &[256],
            out_dtypes: &[DType::F32],
            expected_kernel: if ctx.max_workgroup_invocations() >= 512 {
                "qg_cmat_q8_0_n16_sk16"
            } else {
                "qg_cmat_q8_0_n16_sk8"
            },
            check_cpu_rows: 256,
        },
        Case {
            label: "q8_n16_sk4_k544_multi_iter_f32",
            k: 544,
            x_stride_pad: 4,
            y_stride_pad: None,
            rows: &[1024],
            out_dtypes: &[DType::F32],
            expected_kernel: "qg_cmat_q8_0_n16_sk4",
            check_cpu_rows: 256,
        },
        Case {
            label: "q8_n16_sk4_2048_strided4",
            k: 128,
            x_stride_pad: 4,
            y_stride_pad: None,
            rows: &[2048],
            out_dtypes: &[DType::BF16],
            expected_kernel: "qg_cmat_q8_0_n16_sk4",
            check_cpu_rows: 517,
        },
        Case {
            label: "q8_n16_sk4_4097_tail_mixed_out",
            k: 64,
            x_stride_pad: 0,
            y_stride_pad: Some(5),
            rows: &[4097, 1025],
            out_dtypes: &[DType::BF16, DType::F32],
            expected_kernel: "qg_cmat_q8_0_n16_sk4",
            check_cpu_rows: 4097,
        },
        Case {
            label: "q8_n16_sk4_16385_tail_f32",
            k: 64,
            x_stride_pad: 0,
            y_stride_pad: None,
            rows: &[16385],
            out_dtypes: &[DType::F32],
            expected_kernel: "qg_cmat_q8_0_n16_sk4",
            check_cpu_rows: 16385,
        },
        Case {
            label: "q8_n16_sk4_16385_tail_bf16_strided4",
            k: 96,
            x_stride_pad: 4,
            y_stride_pad: Some(3),
            rows: &[16385],
            out_dtypes: &[DType::BF16],
            expected_kernel: "qg_cmat_q8_0_n16_sk4",
            check_cpu_rows: 517,
        },
    ];

    for case in cases {
        let k = case.k;
        let x_stride = k + case.x_stride_pad;
        let max_n = case.rows.iter().copied().max().unwrap();
        let y_stride = case.y_stride_pad.map(|p| max_n + p);

        let mut ws = Vec::with_capacity(case.rows.len());
        let mut ws_f32 = Vec::with_capacity(case.rows.len());
        for &n in case.rows {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
            // Exact-F32 scale path: int8 weights are exact in BF16 and the
            // per-block FP16 scale is applied in FP32, so GPU results match
            // exact FP32 Q8_0 decode without BF16 weight rounding.
            let w_f32: Vec<f32> = decode(GgmlType::Q8_0, &raw);
            let w = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
            ws.push(w);
            ws_f32.push(w_f32);
        }

        // Prepare 16 BF16 activation rows with explicit stride padding.
        let mut x_host = vec![0.0f32; GEMV_MAX_ROWS_CMAT * x_stride];
        for r in 0..GEMV_MAX_ROWS_CMAT {
            for c in 0..k {
                x_host[r * x_stride + c] =
                    bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32();
            }
        }
        let x_all =
            Tensor::from_f32_as_bf16(&ctx, &x_host, &[GEMV_MAX_ROWS_CMAT * x_stride])
                .unwrap();

        // Run m = 1 for every row r in 0..16 as the bit-exact reference.
        let mut ref_bytes: Vec<Vec<Vec<u8>>> =
            vec![Vec::with_capacity(GEMV_MAX_ROWS_CMAT); case.rows.len()];
        for r in 0..GEMV_MAX_ROWS_CMAT {
            let x_r = x_all.view(r * x_stride, &[k]).unwrap();
            let ys: Vec<Tensor> = case
                .rows
                .iter()
                .zip(case.out_dtypes)
                .map(|(&n, &dt)| Tensor::zeros(&ctx, &[n], dt).unwrap())
                .collect();
            let sets: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys).collect();
            let sel = cmat_q8_0_select(&ctx, &sets, &x_r, 1, x_stride)
                .expect("cmat_q8_0_select must match");
            assert_eq!(sel.0, case.expected_kernel, "{} m=1", case.label);
            run(&ctx, |p| {
                assert!(
                    dispatch_cmat_q8_0_sets(
                        &ctx, p, &x_r, &sets, 1, x_stride, y_stride
                    )
                    .unwrap()
                );
            });
            for (s, (y, &dt)) in ys.iter().zip(case.out_dtypes).enumerate() {
                let n = case.rows[s];
                let bytes = y.raw_bytes();
                let elem_bytes = if dt == DType::BF16 { 2 } else { 4 };
                ref_bytes[s].push(bytes[..n * elem_bytes].to_vec());

                // CPU parity check against exact-F32 Q8_0 weights with BF16 X.
                let vals = y.to_f32().unwrap();
                let x_row = &x_host[r * x_stride..r * x_stride + k];
                let check_n = n.min(case.check_cpu_rows);
                for col in 0..check_n {
                    let want = dot(&ws_f32[s][col * k..(col + 1) * k], x_row);
                    let got = vals[col];
                    let tol = if dt == DType::BF16 {
                        2.0 * (want.abs() * (1.0 / 128.0)).max(1e-5)
                    } else {
                        1e-4 + 1e-5 * want.abs()
                    };
                    assert!(
                        (got - want).abs() <= tol,
                        "{} set={s} r={r} col={col} dt={dt:?}: got={got} want={want} tol={tol}",
                        case.label
                    );
                }
            }
        }

        // Run m = 2..=16 and assert strict bit-exact row invariance against m = 1.
        for m in 2..=GEMV_MAX_ROWS_CMAT {
            let ys: Vec<Tensor> = case
                .rows
                .iter()
                .zip(case.out_dtypes)
                .map(|(&n, &dt)| {
                    let stride = y_stride.unwrap_or(n);
                    Tensor::zeros(&ctx, &[m * stride], dt).unwrap()
                })
                .collect();
            let sets: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys).collect();
            let sel = cmat_q8_0_select(&ctx, &sets, &x_all, m, x_stride)
                .expect("cmat_q8_0_select must match");
            assert_eq!(sel.0, case.expected_kernel, "{} m={m}", case.label);
            run(&ctx, |p| {
                if cmat_q8_0_auto_allowed(m) {
                    // Auto-routed m values must go through gemv_sets directly.
                    gemv_sets(&ctx, p, &x_all, &sets, m, x_stride, y_stride).unwrap();
                } else {
                    assert!(
                        dispatch_cmat_q8_0_sets(
                            &ctx, p, &x_all, &sets, m, x_stride, y_stride
                        )
                        .unwrap()
                    );
                }
            });
            for (s, (y, &dt)) in ys.iter().zip(case.out_dtypes).enumerate() {
                let n = case.rows[s];
                let stride = y_stride.unwrap_or(n);
                let elem_bytes = if dt == DType::BF16 { 2 } else { 4 };
                let got_all = y.raw_bytes();
                for (r, expected) in ref_bytes[s][..m].iter().enumerate() {
                    let off = r * stride * elem_bytes;
                    let got_row = &got_all[off..off + n * elem_bytes];
                    assert_eq!(
                        got_row,
                        expected.as_slice(),
                        "{} set={s} m={m} r={r} dt={dt:?}: not bit-exact with m=1",
                        case.label
                    );
                }
            }
        }
    }

    // Verify grouped-vs-separate bit-exact invariance across mixed split-K
    // tiers: (512, 2048) spans n16_sk16 + n16_sk4.
    let (km, mm) = (128usize, 4usize);
    let (_, xm) = bf16_input(&ctx, &mut rng, mm * km);
    {
        let (label, na, nb) = ("sk16_sk4", 512usize, 2048usize);
        assert_ne!(
            cmat_q8_0_variant(&ctx, na),
            cmat_q8_0_variant(&ctx, nb),
            "mixed-tier case {label} must span distinct variants"
        );
        let rawa = random_blocks(&mut rng, GgmlType::Q8_0, na * km);
        let rawb = random_blocks(&mut rng, GgmlType::Q8_0, nb * km);
        let wa = QWeight::from_bytes(&ctx, &rawa, GgmlType::Q8_0, km, na).unwrap();
        let wb = QWeight::from_bytes(&ctx, &rawb, GgmlType::Q8_0, km, nb).unwrap();
        let ya_grp = Tensor::zeros(&ctx, &[mm * na], DType::BF16).unwrap();
        let yb_grp = Tensor::zeros(&ctx, &[mm * nb], DType::BF16).unwrap();
        let ya_sep = Tensor::zeros(&ctx, &[mm * na], DType::BF16).unwrap();
        let yb_sep = Tensor::zeros(&ctx, &[mm * nb], DType::BF16).unwrap();
        run(&ctx, |p| {
            assert!(
                dispatch_cmat_q8_0_sets(
                    &ctx,
                    p,
                    &xm,
                    &[(&wa, &ya_grp), (&wb, &yb_grp)],
                    mm,
                    km,
                    None
                )
                .unwrap()
            );
            assert!(
                dispatch_cmat_q8_0_sets(&ctx, p, &xm, &[(&wa, &ya_sep)], mm, km, None)
                    .unwrap()
            );
            assert!(
                dispatch_cmat_q8_0_sets(&ctx, p, &xm, &[(&wb, &yb_sep)], mm, km, None)
                    .unwrap()
            );
        });
        assert_eq!(
            ya_grp.raw_bytes(),
            ya_sep.raw_bytes(),
            "mixed-tier {label} grouped vs separate set a"
        );
        assert_eq!(
            yb_grp.raw_bytes(),
            yb_sep.raw_bytes(),
            "mixed-tier {label} grouped vs separate set b"
        );
    }

    // Verify y_row_stride = Some(0) is normalized to per-set N (not rejected or zero-strided).
    let (k0, n0, m0) = (64usize, 256usize, 3usize);
    let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, n0 * k0);
    let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q8_0, k0, n0).unwrap();
    let (_, x0) = bf16_input(&ctx, &mut rng, m0 * k0);
    let y0_none = Tensor::zeros(&ctx, &[m0 * n0], DType::BF16).unwrap();
    let y0_zero = Tensor::zeros(&ctx, &[m0 * n0], DType::BF16).unwrap();
    run(&ctx, |p| {
        assert!(
            dispatch_cmat_q8_0_sets(&ctx, p, &x0, &[(&w0, &y0_none)], m0, k0, None)
                .unwrap()
        );
        assert!(
            dispatch_cmat_q8_0_sets(&ctx, p, &x0, &[(&w0, &y0_zero)], m0, k0, Some(0))
                .unwrap()
        );
    });
    assert_eq!(
        y0_zero.raw_bytes(),
        y0_none.raw_bytes(),
        "y_row_stride=Some(0) must match None"
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn qg_cmat_q8_0_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() || ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x0800_7131);
    let repeat = timing_repeat();
    let shapes = [
        ("Q8_0 256x2048", 2048usize, 256usize),
        ("Q8_0 2048x2048", 2048, 2048),
        ("Q8_0 4096x2048", 2048, 4096),
        ("Q8_0 6144x2048", 2048, 6144),
        ("Q8_0 16384x2048", 2048, 16384),
        ("Q8_0 151936x2048", 2048, 151936),
    ];
    for (label, k, n) in shapes {
        let copies = if n >= 32768 { 1 } else { 4 };
        let ws: Vec<QWeight> = (0..copies)
            .map(|_| {
                let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
                QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap()
            })
            .collect();
        let (cmat_name, cmat_rpt, cmat_tg) = cmat_q8_0_variant(&ctx, n);
        let cmat_pipe = ctx.pipeline(cmat_name, SOURCE, MslVersion::V3_1).unwrap();
        let cmat_groups = n.div_ceil(cmat_rpt);
        let row_bytes = (k / 32) * 34;
        let bytes = (n * row_bytes) as f64;
        for m in [1usize, 2, 4, 6, 8, 16] {
            let (_, x) = bf16_input(&ctx, &mut rng, m * k);
            let y = Tensor::zeros(&ctx, &[m * n], DType::BF16).unwrap();
            let p_k = u32_bytes(k);
            let p_m = u32_bytes(m);
            let p_rb = u32_bytes(row_bytes);
            let p_n = u32_bytes(n);
            let p_0 = u32_bytes(0);
            let p_bf = u32_bytes(1);
            let cmat_params: [&[u8]; 10] =
                [&p_k, &p_m, &p_rb, &p_n, &p_0, &p_0, &p_0, &p_k, &p_0, &p_bf];
            let per_cmat = best_pass(&ctx, repeat, |p, r| {
                let wb = ws[r % copies].t.binding();
                let bindings = [
                    x.binding(),
                    wb,
                    x.binding(),
                    x.binding(),
                    x.binding(),
                    y.binding(),
                    x.binding(),
                    x.binding(),
                    x.binding(),
                ];
                p.dispatch_at(
                    &cmat_pipe,
                    &bindings,
                    &cmat_params,
                    Grid::Threadgroups {
                        groups: (cmat_groups, 1, 1),
                        threadgroup: (cmat_tg, 1, 1),
                    },
                )
                .unwrap();
            });
            if m <= GEMV_MAX_ROWS_WIDE {
                let (g16_name, g16_rpt, g16_tg) = g16_gemv_name(
                    GgmlType::Q8_0,
                    k,
                    m,
                    n,
                    true,
                    ctx.shader_int8(),
                    ctx.matrix_units(),
                    ctx.is_m5_ultra(),
                )
                .unwrap();
                let g16_pipe =
                    ctx.pipeline(g16_name, SOURCE, MslVersion::V3_1).unwrap();
                let g16_groups = n.div_ceil(g16_rpt);
                let p_sp = u32_bytes(1);
                let g16_params: [&[u8]; 13] = [
                    &p_k, &p_rb, &p_0, &p_0, &p_0, &p_n, &p_0, &p_0, &p_0, &p_k, &p_0,
                    &p_bf, &p_sp,
                ];
                let per_g16 = best_pass(&ctx, repeat, |p, r| {
                    let wb = ws[r % copies].t.binding();
                    let bindings = [
                        x.binding(),
                        wb,
                        x.binding(),
                        x.binding(),
                        x.binding(),
                        y.binding(),
                        x.binding(),
                        x.binding(),
                        x.binding(),
                    ];
                    p.dispatch_at(
                        &g16_pipe,
                        &bindings,
                        &g16_params,
                        Grid::Threadgroups {
                            groups: (g16_groups, 1, 1),
                            threadgroup: (g16_tg, 1, 1),
                        },
                    )
                    .unwrap();
                });
                println!(
                    "{label:18} m={m:2}  cmat({cmat_name}): {:6.1} us ({:5.1} GB/s)  g16({g16_name}): {:6.1} us ({:5.1} GB/s)  speedup={:.2}x",
                    per_cmat * 1e6,
                    bytes / per_cmat / 1e9,
                    per_g16 * 1e6,
                    bytes / per_g16 / 1e9,
                    per_g16 / per_cmat,
                );
            } else {
                println!(
                    "{label:18} m={m:2}  cmat({cmat_name}): {:6.1} us ({:5.1} GB/s)",
                    per_cmat * 1e6,
                    bytes / per_cmat / 1e9,
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn qg_cmat_hc_matches_cpu_and_is_row_invariant_m1_to_m16() {
    let ctx = ctx();
    if !ctx.matrix_units()
        || ctx.max_workgroup_invocations() < 256
        || cmat_hc_mode() == CmatHcMode::Off
    {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xC4A7_4C01);
    let (eps, w_bias) = (1e-6f32, 1.0f32);

    struct HcCase {
        label: &'static str,
        h: usize,
        g: usize,
        r: usize,
        ni: usize,
        down_ty: GgmlType,
        up_ty: GgmlType,
    }
    let cases = [
        HcCase {
            label: "qwen4_q8_bf16_g4_inj4",
            h: 256,
            g: 4,
            r: 64,
            ni: 4,
            down_ty: GgmlType::Q8_0,
            up_ty: GgmlType::Bf16,
        },
        HcCase {
            label: "q8_bf16_g3_no_inj",
            h: 96,
            g: 3,
            r: 64,
            ni: 0,
            down_ty: GgmlType::Q8_0,
            up_ty: GgmlType::Bf16,
        },
        HcCase {
            label: "q8_bf16_g1_inj1",
            h: 64,
            g: 1,
            r: 64,
            ni: 1,
            down_ty: GgmlType::Q8_0,
            up_ty: GgmlType::Bf16,
        },
        HcCase {
            label: "q8_q8_g4_r32_inj3",
            h: 64,
            g: 4,
            r: 32,
            ni: 3,
            down_ty: GgmlType::Q8_0,
            up_ty: GgmlType::Q8_0,
        },
        HcCase {
            label: "bf16_bf16_g4_r64_inj4",
            h: 128,
            g: 4,
            r: 64,
            ni: 4,
            down_ty: GgmlType::Bf16,
            up_ty: GgmlType::Bf16,
        },
    ];

    for case in cases {
        let wide = case.g * case.h;
        let inv_g = 1.0f32 / case.g as f32;
        let raw_down = random_blocks(&mut rng, case.down_ty, case.r * wide);
        let down_f32 = decode(case.down_ty, &raw_down);
        let w_down =
            QWeight::from_bytes(&ctx, &raw_down, case.down_ty, wide, case.r).unwrap();

        let (w_inj, inj_f32) = if case.ni > 0 {
            let raw_inj = random_blocks(&mut rng, case.down_ty, case.ni * wide);
            let f32_v = decode(case.down_ty, &raw_inj);
            let w = QWeight::from_bytes(&ctx, &raw_inj, case.down_ty, wide, case.ni)
                .unwrap();
            (Some(w), Some(f32_v))
        } else {
            (None, None)
        };

        let raw_up = random_blocks(&mut rng, case.up_ty, wide * case.r);
        let up_f32 = decode(case.up_ty, &raw_up);
        let w_up =
            QWeight::from_bytes(&ctx, &raw_up, case.up_ty, case.r, wide).unwrap();

        let (_, norm) = bf16_input(&ctx, &mut rng, wide);
        let mut hyper_host = Vec::with_capacity(GEMV_MAX_ROWS_CMAT * wide);
        for _ in 0..GEMV_MAX_ROWS_CMAT * wide {
            hyper_host.push(bf16::from_f32(rng.gen_range(-1.0..1.0)).to_f32());
        }
        let hyper_all =
            Tensor::from_f32_as_bf16(&ctx, &hyper_host, &[GEMV_MAX_ROWS_CMAT, wide])
                .unwrap();

        let out_hn_chk =
            Tensor::zeros(&ctx, &[GEMV_MAX_ROWS_CMAT, wide], DType::BF16).unwrap();
        let out_act_chk =
            Tensor::zeros(&ctx, &[GEMV_MAX_ROWS_CMAT, case.r], DType::BF16).unwrap();
        assert_eq!(
            hc_read_fast_max_rows(
                &ctx,
                &w_down,
                &w_up,
                w_inj.as_ref(),
                &out_hn_chk,
                &out_act_chk,
                case.h,
                case.g,
            ),
            GEMV_MAX_ROWS_CMAT,
            "{} must qualify for m=16 NAX HC",
            case.label
        );

        // Run m = 1 for all 16 rows as the bit-exact reference and check CPU parity.
        let mut ref_act: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_CMAT);
        let mut ref_inj: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_CMAT);
        let mut ref_mixed: Vec<Vec<u8>> = Vec::with_capacity(GEMV_MAX_ROWS_CMAT);
        for row in 0..GEMV_MAX_ROWS_CMAT {
            let hyper_r = hyper_all.view(row * wide, &[1, wide]).unwrap();
            let out_hn = Tensor::zeros(&ctx, &[1, wide], DType::BF16).unwrap();
            let out_act = Tensor::zeros(&ctx, &[1, case.r], DType::BF16).unwrap();
            let out_inj =
                Tensor::zeros(&ctx, &[1, case.ni.max(1)], DType::BF16).unwrap();
            let mixed = Tensor::zeros(&ctx, &[1, case.h], DType::BF16).unwrap();
            run(&ctx, |p| {
                hc_read_fast_q8_0(
                    &ctx,
                    p,
                    &hyper_r,
                    None,
                    &norm,
                    &w_down,
                    w_inj.as_ref(),
                    &w_up,
                    &out_hn,
                    &out_act,
                    &out_inj,
                    &mixed,
                    case.h,
                    case.g,
                    eps,
                    w_bias,
                    1,
                )
                .unwrap();
            });
            ref_act.push(out_act.raw_bytes().to_vec());
            ref_inj.push(out_inj.raw_bytes()[..case.ni * 2].to_vec());
            ref_mixed.push(mixed.raw_bytes().to_vec());

            // Check CPU parity against the exact `out_hn` produced by Step 1.
            let hn_vals = out_hn.to_f32().unwrap();
            let act_vals = out_act.to_f32().unwrap();
            let mut act_cpu = vec![0.0f32; case.r];
            for o in 0..case.r {
                let s = dot(&down_f32[o * wide..(o + 1) * wide], &hn_vals);
                let v = bf16::from_f32(s).to_f32() * inv_g;
                act_cpu[o] = bf16::from_f32(v / (1.0 + (-v).exp())).to_f32();
                let tol = (act_cpu[o].abs() * 0.02).max(2e-2);
                assert!(
                    (act_vals[o] - act_cpu[o]).abs() <= tol,
                    "{} row={row} act[{o}]: got={} want={} tol={tol}",
                    case.label,
                    act_vals[o],
                    act_cpu[o]
                );
            }
            if let Some(ref f32_v) = inj_f32 {
                let inj_vals = out_inj.to_f32().unwrap();
                for o in 0..case.ni {
                    let want =
                        bf16::from_f32(dot(&f32_v[o * wide..(o + 1) * wide], &hn_vals))
                            .to_f32();
                    let tol = (want.abs() * 0.02).max(2e-2);
                    assert!(
                        (inj_vals[o] - want).abs() <= tol,
                        "{} row={row} inj[{o}]: got={} want={} tol={tol}",
                        case.label,
                        inj_vals[o],
                        want
                    );
                }
            }
            let mixed_vals = mixed.to_f32().unwrap();
            for (col, &got_mix) in mixed_vals.iter().enumerate().take(case.h) {
                let mut sum = 0.0f32;
                for g in 0..case.g {
                    let idx = g * case.h + col;
                    let logit =
                        dot(&up_f32[idx * case.r..(idx + 1) * case.r], &act_vals);
                    let w = 1.0 / (1.0 + (-bf16::from_f32(logit).to_f32()).exp());
                    sum += w * hn_vals[idx];
                }
                let want = bf16::from_f32(sum * inv_g).to_f32();
                let tol = (want.abs() * 0.02).max(2e-2);
                assert!(
                    (got_mix - want).abs() <= tol,
                    "{} row={row} mixed[{col}]: got={got_mix} want={want} tol={tol}",
                    case.label,
                );
            }
        }

        // Verify strict bit-for-bit row invariance across m = 2..=16.
        for m in [2usize, 3, 4, 5, 7, 8, 9, 12, 16] {
            let hyper_m = hyper_all.view(0, &[m, wide]).unwrap();
            let out_hn = Tensor::zeros(&ctx, &[m, wide], DType::BF16).unwrap();
            let out_act = Tensor::zeros(&ctx, &[m, case.r], DType::BF16).unwrap();
            let out_inj =
                Tensor::zeros(&ctx, &[m, case.ni.max(1)], DType::BF16).unwrap();
            let mixed = Tensor::zeros(&ctx, &[m, case.h], DType::BF16).unwrap();
            run(&ctx, |p| {
                hc_read_fast_q8_0(
                    &ctx,
                    p,
                    &hyper_m,
                    None,
                    &norm,
                    &w_down,
                    w_inj.as_ref(),
                    &w_up,
                    &out_hn,
                    &out_act,
                    &out_inj,
                    &mixed,
                    case.h,
                    case.g,
                    eps,
                    w_bias,
                    m,
                )
                .unwrap();
            });
            let act_bytes = out_act.raw_bytes();
            let inj_bytes = out_inj.raw_bytes();
            let mix_bytes = mixed.raw_bytes();
            for r in 0..m {
                assert_eq!(
                    &act_bytes[r * case.r * 2..(r + 1) * case.r * 2],
                    ref_act[r].as_slice(),
                    "{} m={m} row={r} act not bit-exact with m=1",
                    case.label
                );
                if case.ni > 0 {
                    assert_eq!(
                        &inj_bytes[r * case.ni * 2..(r + 1) * case.ni * 2],
                        ref_inj[r].as_slice(),
                        "{} m={m} row={r} inj not bit-exact with m=1",
                        case.label
                    );
                }
                assert_eq!(
                    &mix_bytes[r * case.h * 2..(r + 1) * case.h * 2],
                    ref_mixed[r].as_slice(),
                    "{} m={m} row={r} mixed not bit-exact with m=1",
                    case.label
                );
            }
        }
    }

    // Verify sk16 and sk32 Q8_0 down kernels both match CPU parity (and sk16
    // runs cleanly even when the default mode picks sk32).
    if ctx.max_workgroup_invocations() >= 1024 {
        let (h, g, r, ni, m) = (128usize, 4usize, 64usize, 4usize, 8usize);
        let wide = g * h;
        let inv_g = 1.0f32 / g as f32;
        let raw_down = random_blocks(&mut rng, GgmlType::Q8_0, r * wide);
        let raw_inj = random_blocks(&mut rng, GgmlType::Q8_0, ni * wide);
        let w_down =
            QWeight::from_bytes(&ctx, &raw_down, GgmlType::Q8_0, wide, r).unwrap();
        let w_inj =
            QWeight::from_bytes(&ctx, &raw_inj, GgmlType::Q8_0, wide, ni).unwrap();
        let (_, hn) = bf16_input(&ctx, &mut rng, m * wide);
        let act_sk16 = Tensor::zeros(&ctx, &[m, r], DType::BF16).unwrap();
        let inj_sk16 = Tensor::zeros(&ctx, &[m, ni], DType::BF16).unwrap();
        let act_sk32 = Tensor::zeros(&ctx, &[m, r], DType::BF16).unwrap();
        let inj_sk32 = Tensor::zeros(&ctx, &[m, ni], DType::BF16).unwrap();
        let p_sk16 = ctx
            .pipeline("qg_cmat_hc_down_silu_q8_0_n8_sk16", SOURCE, MslVersion::V3_1)
            .unwrap();
        let p_sk32 = ctx
            .pipeline("qg_cmat_hc_down_silu_q8_0_n8_sk32", SOURCE, MslVersion::V3_1)
            .unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &p_sk16,
                &[
                    hn.binding(),
                    w_down.t.binding(),
                    w_inj.t.binding(),
                    act_sk16.binding(),
                    inj_sk16.binding(),
                ],
                &[
                    &u32_bytes(wide),
                    &u32_bytes(r),
                    &u32_bytes(ni),
                    &u32_bytes(m),
                    &u32_bytes(w_down.row_bytes),
                    &u32_bytes(w_inj.row_bytes),
                    &inv_g.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (r.div_ceil(8) + ni.div_ceil(8), 1, 1),
                    threadgroup: (512, 1, 1),
                },
            )
            .unwrap();
            p.dispatch_at(
                &p_sk32,
                &[
                    hn.binding(),
                    w_down.t.binding(),
                    w_inj.t.binding(),
                    act_sk32.binding(),
                    inj_sk32.binding(),
                ],
                &[
                    &u32_bytes(wide),
                    &u32_bytes(r),
                    &u32_bytes(ni),
                    &u32_bytes(m),
                    &u32_bytes(w_down.row_bytes),
                    &u32_bytes(w_inj.row_bytes),
                    &inv_g.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (r.div_ceil(8) + ni.div_ceil(8), 1, 1),
                    threadgroup: (1024, 1, 1),
                },
            )
            .unwrap();
        });
        assert_close(
            &act_sk16.to_f32().unwrap(),
            &act_sk32.to_f32().unwrap(),
            2e-2,
            2e-2,
        );
        assert_close(
            &inj_sk16.to_f32().unwrap(),
            &inj_sk32.to_f32().unwrap(),
            2e-2,
            2e-2,
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn qg_cmat_hc_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() || ctx.max_workgroup_invocations() < 1024 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x4C_7131);
    let repeat = timing_repeat();
    let (h, g, r, ni) = (2048usize, 4usize, 256usize, 4usize);
    let wide = g * h;
    let inv_g = 1.0f32 / g as f32;
    let copies = 4usize;

    let downs_q8: Vec<QWeight> = (0..copies)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, r * wide);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, wide, r).unwrap()
        })
        .collect();
    let injs_q8: Vec<QWeight> = (0..copies)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Q8_0, ni * wide);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, wide, ni).unwrap()
        })
        .collect();
    let downs_bf16: Vec<QWeight> = (0..copies)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Bf16, r * wide);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, wide, r).unwrap()
        })
        .collect();
    let injs_bf16: Vec<QWeight> = (0..copies)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Bf16, ni * wide);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, wide, ni).unwrap()
        })
        .collect();
    let ups_bf16: Vec<QWeight> = (0..copies)
        .map(|_| {
            let raw = random_blocks(&mut rng, GgmlType::Bf16, wide * r);
            QWeight::from_bytes(&ctx, &raw, GgmlType::Bf16, r, wide).unwrap()
        })
        .collect();

    let p_down_sk32 = ctx
        .pipeline("qg_cmat_hc_down_silu_q8_0_n8_sk32", SOURCE, MslVersion::V3_1)
        .unwrap();
    let p_down_sk16 = ctx
        .pipeline("qg_cmat_hc_down_silu_q8_0_n8_sk16", SOURCE, MslVersion::V3_1)
        .unwrap();
    let p_down_bf16 = ctx
        .pipeline("qg_cmat_hc_down_silu_bf16_n8_sk16", SOURCE, MslVersion::V3_1)
        .unwrap();
    let p_up_bf =
        ctx.pipeline("qg_cmat_hc_up_mix_hn_bf16", SOURCE, MslVersion::V3_1).unwrap();

    let q8_down_bytes = ((r + ni) * downs_q8[0].row_bytes) as f64;
    let bf_down_bytes = ((r + ni) * downs_bf16[0].row_bytes) as f64;
    let bf_up_bytes = (wide * ups_bf16[0].row_bytes) as f64;

    for m in [1usize, 4, 8, 16] {
        let (_, hn) = bf16_input(&ctx, &mut rng, m * wide);
        let (_, act_in) = bf16_input(&ctx, &mut rng, m * r);
        let out_act = Tensor::zeros(&ctx, &[m, r], DType::BF16).unwrap();
        let out_inj = Tensor::zeros(&ctx, &[m, ni], DType::BF16).unwrap();
        let mixed = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();

        let t_sk32 = best_pass(&ctx, repeat, |p, i| {
            let c = i % copies;
            p.dispatch_at(
                &p_down_sk32,
                &[
                    hn.binding(),
                    downs_q8[c].t.binding(),
                    injs_q8[c].t.binding(),
                    out_act.binding(),
                    out_inj.binding(),
                ],
                &[
                    &u32_bytes(wide),
                    &u32_bytes(r),
                    &u32_bytes(ni),
                    &u32_bytes(m),
                    &u32_bytes(downs_q8[c].row_bytes),
                    &u32_bytes(injs_q8[c].row_bytes),
                    &inv_g.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (r.div_ceil(8) + ni.div_ceil(8), 1, 1),
                    threadgroup: (1024, 1, 1),
                },
            )
            .unwrap();
        });
        let t_sk16 = best_pass(&ctx, repeat, |p, i| {
            let c = i % copies;
            p.dispatch_at(
                &p_down_sk16,
                &[
                    hn.binding(),
                    downs_q8[c].t.binding(),
                    injs_q8[c].t.binding(),
                    out_act.binding(),
                    out_inj.binding(),
                ],
                &[
                    &u32_bytes(wide),
                    &u32_bytes(r),
                    &u32_bytes(ni),
                    &u32_bytes(m),
                    &u32_bytes(downs_q8[c].row_bytes),
                    &u32_bytes(injs_q8[c].row_bytes),
                    &inv_g.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (r.div_ceil(8) + ni.div_ceil(8), 1, 1),
                    threadgroup: (512, 1, 1),
                },
            )
            .unwrap();
        });
        let t_dbf16 = best_pass(&ctx, repeat, |p, i| {
            let c = i % copies;
            p.dispatch_at(
                &p_down_bf16,
                &[
                    hn.binding(),
                    downs_bf16[c].t.binding(),
                    injs_bf16[c].t.binding(),
                    out_act.binding(),
                    out_inj.binding(),
                ],
                &[
                    &u32_bytes(wide),
                    &u32_bytes(r),
                    &u32_bytes(ni),
                    &u32_bytes(m),
                    &u32_bytes(downs_bf16[c].row_bytes),
                    &u32_bytes(injs_bf16[c].row_bytes),
                    &inv_g.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (r.div_ceil(8) + ni.div_ceil(8), 1, 1),
                    threadgroup: (512, 1, 1),
                },
            )
            .unwrap();
        });
        let t_ubf = best_pass(&ctx, repeat, |p, i| {
            let c = i % copies;
            p.dispatch_at(
                &p_up_bf,
                &[
                    act_in.binding(),
                    ups_bf16[c].t.binding(),
                    hn.binding(),
                    mixed.binding(),
                ],
                &[
                    &u32_bytes(h),
                    &u32_bytes(g),
                    &u32_bytes(r),
                    &u32_bytes(m),
                    &u32_bytes(ups_bf16[c].row_bytes),
                    &inv_g.to_ne_bytes(),
                ],
                Grid::Threadgroups {
                    groups: (h.div_ceil(16), 1, 1),
                    threadgroup: (128, 1, 1),
                },
            )
            .unwrap();
        });

        if m <= GEMV_MAX_ROWS_WIDE {
            const G16_DOWN_Q8: [&str; 8] = [
                "qg_hc_down_silu_q8_0_i8_m1",
                "qg_hc_down_silu_q8_0_i8_m2",
                "qg_hc_down_silu_q8_0_i8_m3",
                "qg_hc_down_silu_q8_0_i8_m4",
                "qg_hc_down_silu_q8_0_i8_m5",
                "qg_hc_down_silu_q8_0_i8_m6",
                "qg_hc_down_silu_q8_0_i8_m7",
                "qg_hc_down_silu_q8_0_i8_m8",
            ];
            const G16_UP_BF16: [&str; 8] = [
                "qg_hc_up_mix_hn_bf16_m1",
                "qg_hc_up_mix_hn_bf16_m2",
                "qg_hc_up_mix_hn_bf16_m3",
                "qg_hc_up_mix_hn_bf16_m4",
                "qg_hc_up_mix_hn_bf16_m5",
                "qg_hc_up_mix_hn_bf16_m6",
                "qg_hc_up_mix_hn_bf16_m7",
                "qg_hc_up_mix_hn_bf16_m8",
            ];
            let g16_down_q8 =
                ctx.pipeline(G16_DOWN_Q8[m - 1], SOURCE, MslVersion::V3_1).unwrap();
            let g16_up_bf =
                ctx.pipeline(G16_UP_BF16[m - 1], SOURCE, MslVersion::V3_1).unwrap();
            let t_g16_dq8 = best_pass(&ctx, repeat, |p, i| {
                let c = i % copies;
                p.dispatch_at(
                    &g16_down_q8,
                    &[
                        hn.binding(),
                        downs_q8[c].t.binding(),
                        injs_q8[c].t.binding(),
                        out_act.binding(),
                        out_inj.binding(),
                    ],
                    &[
                        &u32_bytes(wide),
                        &u32_bytes(r),
                        &u32_bytes(ni),
                        &u32_bytes(downs_q8[c].row_bytes),
                        &u32_bytes(injs_q8[c].row_bytes),
                        &inv_g.to_ne_bytes(),
                    ],
                    Grid::Threadgroups {
                        groups: (r + ni, 1, 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
            });
            let t_g16_ubf = best_pass(&ctx, repeat, |p, i| {
                let c = i % copies;
                p.dispatch_at(
                    &g16_up_bf,
                    &[
                        act_in.binding(),
                        ups_bf16[c].t.binding(),
                        hn.binding(),
                        mixed.binding(),
                    ],
                    &[
                        &u32_bytes(h),
                        &u32_bytes(g),
                        &u32_bytes(r),
                        &u32_bytes(ups_bf16[c].row_bytes),
                        &inv_g.to_ne_bytes(),
                    ],
                    Grid::Threadgroups {
                        groups: (h.div_ceil(8), 1, 1),
                        threadgroup: (256, 1, 1),
                    },
                )
                .unwrap();
            });
            println!(
                "HC down Q8_0 m={m:2}: sk32={:5.1}us ({:5.1} GB/s) sk16={:5.1}us ({:5.1} GB/s) g16={:5.1}us ({:5.1} GB/s)  sk32_vs_g16={:.2}x",
                t_sk32 * 1e6,
                q8_down_bytes / t_sk32 / 1e9,
                t_sk16 * 1e6,
                q8_down_bytes / t_sk16 / 1e9,
                t_g16_dq8 * 1e6,
                q8_down_bytes / t_g16_dq8 / 1e9,
                t_g16_dq8 / t_sk32,
            );
            println!(
                "HC up   BF16 m={m:2}: cmat={:5.1}us ({:5.1} GB/s) g16={:5.1}us ({:5.1} GB/s)  speedup={:.2}x",
                t_ubf * 1e6,
                bf_up_bytes / t_ubf / 1e9,
                t_g16_ubf * 1e6,
                bf_up_bytes / t_g16_ubf / 1e9,
                t_g16_ubf / t_ubf,
            );
            println!(
                "HC down BF16 m={m:2}: sk16={:5.1}us ({:5.1} GB/s)",
                t_dbf16 * 1e6,
                bf_down_bytes / t_dbf16 / 1e9,
            );
        } else {
            println!(
                "HC down Q8_0 m={m:2}: sk32={:5.1}us ({:5.1} GB/s) sk16={:5.1}us ({:5.1} GB/s) | down BF16 sk16={:5.1}us ({:5.1} GB/s) | up BF16={:5.1}us ({:5.1} GB/s)",
                t_sk32 * 1e6,
                q8_down_bytes / t_sk32 / 1e9,
                t_sk16 * 1e6,
                q8_down_bytes / t_sk16 / 1e9,
                t_dbf16 * 1e6,
                bf_down_bytes / t_dbf16 / 1e9,
                t_ubf * 1e6,
                bf_up_bytes / t_ubf / 1e9,
            );
        }
    }
}

/// Direct zero-SMEM Q4_K INT8 dense prefill GEMM (`gemm_q4_k_i8_sets`, both
/// `_m16` and 64x64 direct) vs f32 CPU reference over ragged/aligned shapes,
/// multi-part outputs, NaN/Inf propagation, and `amax <= 2^-100` zeroing.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q4_k_i8_sets_matches_cpu_and_propagates_nan() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9501);
    for (m, k, part_ns) in [
        (1usize, 256usize, vec![17usize]),
        (7, 256, vec![33, 64]),
        (16, 512, vec![64]),
        (17, 256, vec![70]),
        (64, 512, vec![64, 130]),
        (65, 512, vec![64, 130]),
        (512, 256, vec![130]),
        (1024, 256, vec![192]),
    ] {
        let total_n: usize = part_ns.iter().sum();
        let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * k);
        x_cpu[0] = f32::NAN;
        if m > 1 {
            for v in &mut x_cpu[(m - 1) * k..m * k] {
                *v = crate::cpu_ref::INT8_ACT_MIN_AMAX;
            }
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, k]).unwrap();
        let mut parts = Vec::new();
        let mut w_cpu = Vec::with_capacity(total_n * k);
        for &pn in &part_ns {
            let raw = random_blocks(&mut rng, GgmlType::Q4K, pn * k);
            w_cpu.extend_from_slice(&decode(GgmlType::Q4K, &raw));
            parts.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, pn).unwrap());
        }
        let need = gemm_q4_k_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, total_n], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemm_q4_k_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
        });
        let got = out.to_f32().unwrap();
        assert!(
            got[..total_n].iter().all(|v| v.is_nan()),
            "q4_k_i8 ({m}x{total_n}x{k}): NaN row 0 did not propagate"
        );
        if m > 1 {
            assert!(
                got[(m - 1) * total_n..m * total_n].iter().all(|&v| v == 0.0),
                "q4_k_i8 ({m}x{total_n}x{k}): 2^-100 row did not zero"
            );
            let x_ref = crate::cpu_ref::quant_dequant_i8_g32_splash(&x_cpu, k);
            let mut expect = vec![0f32; (m - 1) * total_n];
            for r in 1..m {
                for c in 0..total_n {
                    expect[(r - 1) * total_n + c] =
                        dot(&x_ref[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
                }
            }
            let got_mid = &got[total_n..(m - 1) * total_n];
            let exp_mid = &expect[..(m - 2) * total_n];
            if !got_mid.is_empty() {
                let rms = (got_mid
                    .iter()
                    .zip(exp_mid)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / got_mid.len() as f64)
                    .sqrt();
                let out_rms =
                    (exp_mid.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                        / exp_mid.len() as f64)
                        .sqrt();
                assert!(
                    rms <= 1.5e-2 * out_rms.max(1e-6),
                    "q4_k_i8 ({m}x{total_n}x{k}): rms {rms} of {out_rms}"
                );
            }
        }
    }
}

/// Direct INT8 NAX `Q5_K` dense GEMM (`gemm_q5_k_i8_sets`, covering `direct_m16`,
/// `direct`, and `m128`) against the Splash INT8 CPU reference across odd/large
/// M, multi-part outputs, NaN propagation, and `2^-100` underflow zeroing.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q5_k_i8_sets_matches_cpu_and_propagates_nan() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9505);
    for (m, k, part_ns) in [
        (1usize, 256usize, vec![17usize]),
        (13, 256, vec![33, 64]),
        (48, 512, vec![64, 130]),
        (135, 256, vec![130]),
        (260, 512, vec![64, 128]),
    ] {
        let total_n: usize = part_ns.iter().sum();
        let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * k);
        x_cpu[0] = f32::NAN;
        if m > 1 {
            for v in &mut x_cpu[(m - 1) * k..m * k] {
                *v = crate::cpu_ref::INT8_ACT_MIN_AMAX;
            }
        }
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, k]).unwrap();
        let mut parts = Vec::new();
        let mut w_cpu = Vec::with_capacity(total_n * k);
        for &pn in &part_ns {
            let raw = random_blocks(&mut rng, GgmlType::Q5K, pn * k);
            w_cpu.extend_from_slice(&decode(GgmlType::Q5K, &raw));
            parts.push(QWeight::from_bytes(&ctx, &raw, GgmlType::Q5K, k, pn).unwrap());
        }
        let need = gemm_q5_k_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, total_n], DType::BF16).unwrap();
        run(&ctx, |p| {
            gemm_q5_k_i8_sets(&ctx, p, &tx, &[(&parts, &out)], &scratch).unwrap();
        });
        let got = out.to_f32().unwrap();
        assert!(
            got[..total_n].iter().all(|v| v.is_nan()),
            "q5_k_i8 ({m}x{total_n}x{k}): NaN row 0 did not propagate"
        );
        if m > 1 {
            assert!(
                got[(m - 1) * total_n..m * total_n].iter().all(|&v| v == 0.0),
                "q5_k_i8 ({m}x{total_n}x{k}): 2^-100 row did not zero"
            );
            let x_ref = crate::cpu_ref::quant_dequant_i8_g32_splash(&x_cpu, k);
            let mut expect = vec![0f32; (m - 1) * total_n];
            for r in 1..m {
                for c in 0..total_n {
                    expect[(r - 1) * total_n + c] =
                        dot(&x_ref[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
                }
            }
            let got_mid = &got[total_n..(m - 1) * total_n];
            let exp_mid = &expect[..(m - 2) * total_n];
            if !got_mid.is_empty() {
                let rms = (got_mid
                    .iter()
                    .zip(exp_mid)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / got_mid.len() as f64)
                    .sqrt();
                let out_rms =
                    (exp_mid.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                        / exp_mid.len() as f64)
                        .sqrt();
                assert!(
                    rms <= 1.5e-2 * out_rms.max(1e-6),
                    "q5_k_i8 ({m}x{total_n}x{k}): rms {rms} of {out_rms}"
                );
            }
        }
    }
}

/// Direct validation of 80-core 64x64 (`qg_gemm_q4_k_nt_nax_i8_m64_sg8`) and
/// 64x128 (`qg_gemm_q8_0_nt_nax_i8_m128`) INT8 NAX kernels against CPU reference.
#[cfg(target_os = "linux")]
#[test]
fn gemm_q4_k_m64_sg8_and_q8_0_m128_i8_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9506);

    // 1. qg_gemm_q4_k_nt_nax_i8_m64_sg8 across partial and multi-tile shapes.
    for (m, n, k) in [(65usize, 130usize, 256usize), (135, 192, 512)] {
        let (x_cpu, tx1d) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx1d.view(0, &[m, k]).unwrap();
        let raw = random_blocks(&mut rng, GgmlType::Q4K, n * k);
        let w_cpu = decode(GgmlType::Q4K, &raw);
        let qw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q4K, k, n).unwrap();
        let need = gemm_q4_k_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        let gemm_pipe = ctx
            .pipeline("qg_gemm_q4_k_nt_nax_i8_m64_sg8", SOURCE, MslVersion::V4_0)
            .unwrap();
        run(&ctx, |p| {
            let (aq_b, sx_b, qs_b) = crate::kernels::quant::quant_bf16_to_i8_g32_b_qs(
                &ctx, p, &tx, &scratch,
            )
            .unwrap();
            p.level_barrier(&[&scratch]).unwrap();
            let p_m = u32_bytes(m);
            let p_n = u32_bytes(n);
            let p_k = u32_bytes(k);
            let p_rb = u32_bytes(qw.row_bytes);
            let p_ldc = u32_bytes(n);
            let p_off = u32_bytes(0);
            p.dispatch_at(
                &gemm_pipe,
                &[aq_b, sx_b, qs_b, qw.t.binding(), out.binding()],
                &[&p_m, &p_n, &p_k, &p_rb, &p_ldc, &p_off],
                Grid::Threadgroups {
                    groups: (n.div_ceil(64), m.div_ceil(64), 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let x_ref = crate::cpu_ref::quant_dequant_i8_g32_splash(&x_cpu, k);
        let mut expect = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                expect[r * n + c] =
                    dot(&x_ref[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
            }
        }
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 1.5e-2 * out_rms.max(1e-6),
            "q4_k_m64_sg8 ({m}x{n}x{k}): rms {rms} of {out_rms}"
        );
    }

    // 2. qg_gemm_q8_0_nt_nax_i8_m128 across partial and multi-tile shapes.
    for (m, n, k) in [(135usize, 130usize, 128usize), (260, 192, 256)] {
        let (x_cpu, tx1d) = bf16_input(&ctx, &mut rng, m * k);
        let tx = tx1d.view(0, &[m, k]).unwrap();
        let raw = random_blocks(&mut rng, GgmlType::Q8_0, n * k);
        let w_cpu = decode(GgmlType::Q8_0, &raw);
        let qw = QWeight::from_bytes(&ctx, &raw, GgmlType::Q8_0, k, n).unwrap();
        let need = gemm_q8_0_i8_scratch_bytes(m, k).unwrap();
        let scratch = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, n], DType::BF16).unwrap();
        let (aq_b, sx_b) = i8_g32_b_bindings(&scratch, m, k).unwrap();
        let quant_pipe =
            ctx.pipeline("quant_bf16_to_i8_g32_b", SOURCE, MslVersion::V4_0).unwrap();
        let gemm_pipe = ctx
            .pipeline("qg_gemm_q8_0_nt_nax_i8_m128", SOURCE, MslVersion::V4_0)
            .unwrap();
        run(&ctx, |p| {
            let p_m = u32_bytes(m);
            let p_k = u32_bytes(k);
            p.dispatch_at(
                &quant_pipe,
                &[tx.binding(), aq_b, sx_b],
                &[&p_m, &p_k],
                Grid::Threadgroups {
                    groups: (k / 32, m.div_ceil(16), 1),
                    threadgroup: (128, 1, 1),
                },
            )
            .unwrap();
            p.level_barrier(&[&scratch]).unwrap();
            let p_n = u32_bytes(n);
            let p_rb = u32_bytes(qw.row_bytes);
            let p_ldc = u32_bytes(n);
            let p_off = u32_bytes(0);
            p.dispatch_at(
                &gemm_pipe,
                &[aq_b, sx_b, qw.t.binding(), out.binding()],
                &[&p_m, &p_n, &p_k, &p_rb, &p_ldc, &p_off],
                Grid::Threadgroups {
                    groups: (n.div_ceil(64), m.div_ceil(128), 1),
                    threadgroup: (256, 1, 1),
                },
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let x_ref = crate::cpu_ref::quant_dequant_i8_g32_splash(&x_cpu, k);
        let mut expect = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                expect[r * n + c] =
                    dot(&x_ref[r * k..(r + 1) * k], &w_cpu[c * k..(c + 1) * k]);
            }
        }
        let rms = (got
            .iter()
            .zip(&expect)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        let out_rms = (expect.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
            / expect.len() as f64)
            .sqrt();
        assert!(
            rms <= 1.5e-2 * out_rms.max(1e-6),
            "q8_0_m128 ({m}x{n}x{k}): rms {rms} of {out_rms}"
        );
    }
}

/// Grouped MoE INT8 NAX prefill (`moe_grouped_i8`) for `Q8_0`, `Q4_K`, and
/// mixed `Q4_K` gate/up + `Q8_0` down against the f32 CPU reference, plus NaN
/// row propagation and `slot_of` unmapped sentinel handling.
#[cfg(target_os = "linux")]
#[test]
fn moe_grouped_i8_q8_0_and_q4_k_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(9502);
    for (gu_ty, dn_ty) in [
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q4K, GgmlType::Q4K),
        (GgmlType::Q4K, GgmlType::Q8_0),
        (GgmlType::Q5K, GgmlType::Q5K),
        (GgmlType::Q5K, GgmlType::Q4K),
    ] {
        let (m, used, experts, ff, hidden) =
            (35usize, 2usize, 4usize, 256usize, 256usize);
        let pairs = m * used;
        let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * hidden);
        x_cpu[0] = f32::NAN;
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, hidden]).unwrap();
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * ff);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, ff, experts * hidden).unwrap();
        let g_dec = decode(gu_ty, &g_raw);
        let u_dec = decode(gu_ty, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);
        let sel_cpu: Vec<u32> =
            (0..pairs).map(|p| ((p * 3 + p / used) % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes(m, hidden).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                None,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        assert!(
            got[..hidden].iter().all(|v| v.is_nan()),
            "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?}): NaN row 0 did not propagate"
        );
        let mut sq = 0.0f64;
        let mut norm = 0.0f64;
        for r in 1..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            let mut acc = vec![0.0f32; hidden];
            for s in 0..used {
                let p = r * used + s;
                let e = sel_cpu[p] as usize;
                let sc_w = scores_cpu[p];
                let mut act = vec![0.0f32; ff];
                for j in 0..ff {
                    let gv = dot(
                        &x_cpu[r * hidden..(r + 1) * hidden],
                        &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                    );
                    let uv = dot(
                        &x_cpu[r * hidden..(r + 1) * hidden],
                        &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                    );
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                for c in 0..hidden {
                    let dv = dot(
                        &act,
                        &d_dec[(e * hidden + c) * ff..(e * hidden + c + 1) * ff],
                    );
                    acc[c] += sc_w * dv;
                }
            }
            for c in 0..hidden {
                let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
                let actual = got[r * hidden + c];
                sq += f64::from(actual - expect).powi(2);
                norm += f64::from(expect).powi(2);
            }
        }
        let rms = (sq / ((m - 1) * hidden) as f64).sqrt();
        let out_rms = (norm / ((m - 1) * hidden) as f64).sqrt();
        assert!(
            rms <= 2.5e-2 * out_rms.max(1e-6),
            "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?}): rms {rms} of {out_rms}"
        );
    }
}

/// Grouped MoE INT8 NAX prefill for `Q2_K` (`moe_grouped_i8` covering all
/// pairs involving `Q2_K`, including padded `down_cols > ff`, plus
/// `moe_grouped_mixed_down_i8` for Qwen3.8-Flash-Next-Q2's `IQ2_XXS` gate/up +
/// padded `Q2_K` down) against the exact GGML `Q2_K` dequant + Splash INT8
/// CPU reference, with NaN row propagation.
#[cfg(target_os = "linux")]
#[test]
fn moe_grouped_i8_q2_k_and_mixed_iq2_xxs_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let quant_g = |src: &[f32], gsz: usize| -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; src.len()];
        let mut sx = vec![0f32; src.len() / gsz];
        for (g, chunk) in src.chunks_exact(gsz).enumerate() {
            let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                let s = amax / 127.0;
                let inv = 127.0 / amax;
                sx[g] = s;
                for (i, &v) in chunk.iter().enumerate() {
                    q[g * gsz + i] =
                        (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                }
            }
        }
        (q, sx)
    };
    let dot_i8_g = |qa: &[i8], sxa: &[f32], w: &[f32], gsz: usize| -> f32 {
        let mut acc = 0.0f64;
        for g in 0..(qa.len() / gsz) {
            let s = f64::from(sxa[g]);
            let mut sum = 0.0f64;
            for i in 0..gsz {
                sum += f64::from(qa[g * gsz + i]) * f64::from(w[g * gsz + i]);
            }
            acc += s * sum;
        }
        acc as f32
    };

    let mut rng = StdRng::seed_from_u64(9503);
    for (gu_ty, dn_ty, ff, down_cols) in [
        (GgmlType::Q2K, GgmlType::Q2K, 256usize, 256usize),
        (GgmlType::Q2K, GgmlType::Q4K, 256, 256),
        (GgmlType::Q2K, GgmlType::Q8_0, 256, 256),
        (GgmlType::Q4K, GgmlType::Q2K, 256, 256),
        (GgmlType::Q8_0, GgmlType::Q2K, 256, 256),
        (GgmlType::Q2K, GgmlType::Q2K, 256, 512),
    ] {
        let (m, used, experts, hidden) = (35usize, 2usize, 4usize, 256usize);
        let pairs = m * used;
        let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * hidden);
        x_cpu[0] = f32::NAN;
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, hidden]).unwrap();
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * down_cols);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, down_cols, experts * hidden)
                .unwrap();
        let g_dec = decode(gu_ty, &g_raw);
        let u_dec = decode(gu_ty, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);
        let sel_cpu: Vec<u32> =
            (0..pairs).map(|p| ((p * 3 + p / used) % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                None,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        assert!(
            got[..hidden].iter().all(|v| v.is_nan()),
            "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?} ff={ff}/{down_cols}): NaN row 0 did not propagate"
        );
        let mut sq = 0.0f64;
        let mut norm = 0.0f64;
        let gu_gsz = if gu_ty == GgmlType::Q2K { 16usize } else { 32usize };
        let dn_gsz = if dn_ty == GgmlType::Q2K { 16usize } else { 32usize };
        for r in 1..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            let (xq, xs) = quant_g(&x_cpu[r * hidden..(r + 1) * hidden], gu_gsz);
            let mut acc = vec![0.0f32; hidden];
            for s in 0..used {
                let p = r * used + s;
                let e = sel_cpu[p] as usize;
                let sc_w = scores_cpu[p];
                let mut act = vec![0.0f32; ff];
                for j in 0..ff {
                    let gv = dot_i8_g(
                        &xq,
                        &xs,
                        &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                        gu_gsz,
                    );
                    let uv = dot_i8_g(
                        &xq,
                        &xs,
                        &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                        gu_gsz,
                    );
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let (aq, asx) = quant_g(&act, dn_gsz);
                for (c, acc_c) in acc.iter_mut().enumerate().take(hidden) {
                    let d_row = (e * hidden + c) * down_cols;
                    let dv = dot_i8_g(&aq, &asx, &d_dec[d_row..d_row + ff], dn_gsz);
                    *acc_c += sc_w * dv;
                }
            }
            for c in 0..hidden {
                let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
                let actual = got[r * hidden + c];
                sq += f64::from(actual - expect).powi(2);
                norm += f64::from(expect).powi(2);
            }
        }
        let rms = (sq / ((m - 1) * hidden) as f64).sqrt();
        let out_rms = (norm / ((m - 1) * hidden) as f64).sqrt();
        assert!(
            rms <= 2.5e-2 * out_rms.max(1e-6),
            "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?} ff={ff}/{down_cols}): rms {rms} of {out_rms}"
        );
    }

    // Qwen3.8-Flash-Next-Q2 layout: IQ2_XXS gate/up + padded Q2_K down
    // (ff = 640, down_cols = 768) through moe_grouped_mixed_down_i8.
    let (m, used, experts, ff, down_cols, hidden) =
        (35usize, 2usize, 4usize, 640usize, 768usize, 256usize);
    let pairs = m * used;
    let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * hidden);
    x_cpu[0] = f32::NAN;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, hidden]).unwrap();
    let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
    let d_raw = random_blocks(&mut rng, GgmlType::Q2K, experts * hidden * down_cols);
    let gate =
        QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
            .unwrap();
    let up = QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
        .unwrap();
    let down =
        QWeight::from_bytes(&ctx, &d_raw, GgmlType::Q2K, down_cols, experts * hidden)
            .unwrap();
    let g_dec = decode(GgmlType::Iq2Xxs, &g_raw);
    let u_dec = decode(GgmlType::Iq2Xxs, &u_raw);
    let d_dec = decode(GgmlType::Q2K, &d_raw);
    let sel_cpu: Vec<u32> =
        (0..pairs).map(|p| ((p * 3 + p / used) % experts) as u32).collect();
    let scores_cpu: Vec<f32> = (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
    let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
    let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
    let t_sel =
        Tensor::from_bytes(&ctx, bytemuck::cast_slice(&sel_cpu), &[pairs], DType::U32)
            .unwrap();
    let t_scores = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&scores_cpu),
        &[pairs],
        DType::F32,
    )
    .unwrap();
    let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
    let need_act = moe_grouped_mixed_down_i8_act_bytes(pairs, ff).unwrap();
    let act_i8 = Tensor::zeros(&ctx, &[need_act.div_ceil(4)], DType::U32).unwrap();
    let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
    run(&ctx, |p| {
        moe_grouped_mixed_down_i8(
            &ctx,
            p,
            &gate,
            &up,
            &down,
            ff,
            hidden,
            &tx,
            &t_sel,
            &t_scores,
            SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
            &out,
            &sc,
            &act_i8,
            None,
            m,
            used,
            experts,
        )
        .unwrap();
    });
    let got = out.to_f32().unwrap();
    assert!(
        got[..hidden].iter().all(|v| v.is_nan()),
        "moe_grouped_mixed_down_i8 (IQ2_XXS/Q2_K): NaN row 0 did not propagate"
    );
    let mut sq = 0.0f64;
    let mut norm = 0.0f64;
    for r in 1..m {
        let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
        let mut acc = vec![0.0f32; hidden];
        for s in 0..used {
            let p = r * used + s;
            let e = sel_cpu[p] as usize;
            let sc_w = scores_cpu[p];
            let mut act = vec![0.0f32; ff];
            for j in 0..ff {
                let gv = round_bf16(dot(
                    &x_cpu[r * hidden..(r + 1) * hidden],
                    &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                ));
                let uv = round_bf16(dot(
                    &x_cpu[r * hidden..(r + 1) * hidden],
                    &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                ));
                act[j] = round_bf16((gv / (1.0 + (-gv).exp())) * uv);
            }
            let (aq, asx) = quant_g(&act, 16);
            for (c, acc_c) in acc.iter_mut().enumerate().take(hidden) {
                let d_row = (e * hidden + c) * down_cols;
                let dv = dot_i8_g(&aq, &asx, &d_dec[d_row..d_row + ff], 16);
                *acc_c += sc_w * dv;
            }
        }
        for c in 0..hidden {
            let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
            let actual = got[r * hidden + c];
            sq += f64::from(actual - expect).powi(2);
            norm += f64::from(expect).powi(2);
        }
    }
    let rms = (sq / ((m - 1) * hidden) as f64).sqrt();
    let out_rms = (norm / ((m - 1) * hidden) as f64).sqrt();
    assert!(
        rms <= 2.5e-2 * out_rms.max(1e-6),
        "moe_grouped_mixed_down_i8 (IQ2_XXS/Q2_K ff={ff}/{down_cols}): rms {rms} of {out_rms}"
    );
}

/// Fused `IQ2_XXS` 2x INT8 NAX grouped MoE prefill (`moe_grouped_i8`) for
/// Qwen3.8-Flash-Next-Q2's `(IQ2_XXS, Q2_K)` layout with padded `down_cols > ff`
/// (`ff = 640, down_cols = 768`) plus `(IQ2_XXS, Q8_0)` and `(IQ2_XXS, Q4_K)`
/// (`_g32` output variant) against the exact GGML `IQ2_XXS` + Splash INT8 CPU
/// reference, including NaN row propagation.
#[cfg(target_os = "linux")]
#[test]
fn moe_grouped_i8_iq2_xxs_matches_cpu() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let quant_g = |src: &[f32], gsz: usize| -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; src.len()];
        let mut sx = vec![0f32; src.len() / gsz];
        for (g, chunk) in src.chunks_exact(gsz).enumerate() {
            let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                let s = amax / 127.0;
                let inv = 127.0 / amax;
                sx[g] = s;
                for (i, &v) in chunk.iter().enumerate() {
                    q[g * gsz + i] =
                        (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                }
            }
        }
        (q, sx)
    };
    let dot_i8_g = |qa: &[i8], sxa: &[f32], w: &[f32], gsz: usize| -> f32 {
        let mut acc = 0.0f64;
        for g in 0..(qa.len() / gsz) {
            let s = f64::from(sxa[g]);
            let mut sum = 0.0f64;
            for i in 0..gsz {
                sum += f64::from(qa[g * gsz + i]) * f64::from(w[g * gsz + i]);
            }
            acc += s * sum;
        }
        acc as f32
    };

    let mut rng = StdRng::seed_from_u64(9504);
    for (dn_ty, ff, down_cols) in [
        (GgmlType::Q2K, 640usize, 768usize),
        (GgmlType::Q8_0, 256usize, 256usize),
        (GgmlType::Q4K, 256usize, 256usize),
    ] {
        let (m, used, experts, hidden) = (35usize, 2usize, 4usize, 256usize);
        let pairs = m * used;
        let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * hidden);
        x_cpu[0] = f32::NAN;
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, hidden]).unwrap();
        let g_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, GgmlType::Iq2Xxs, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * down_cols);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
                .unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, GgmlType::Iq2Xxs, hidden, experts * ff)
                .unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, down_cols, experts * hidden)
                .unwrap();
        let g_dec = decode(GgmlType::Iq2Xxs, &g_raw);
        let u_dec = decode(GgmlType::Iq2Xxs, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);
        let sel_cpu: Vec<u32> =
            (0..pairs).map(|p| ((p * 3 + p / used) % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes_for(m, hidden, GgmlType::Iq2Xxs).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                None,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        assert!(
            got[..hidden].iter().all(|v| v.is_nan()),
            "moe_grouped_i8 (IQ2_XXS/{dn_ty:?} ff={ff}/{down_cols}): NaN row 0 did not propagate"
        );
        let dn_gsz = if dn_ty == GgmlType::Q2K { 16usize } else { 32usize };
        let mut sq = 0.0f64;
        let mut norm = 0.0f64;
        for r in 1..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            let (xq, xs) = quant_g(&x_cpu[r * hidden..(r + 1) * hidden], 32);
            let mut acc = vec![0.0f32; hidden];
            for s in 0..used {
                let p = r * used + s;
                let e = sel_cpu[p] as usize;
                let sc_w = scores_cpu[p];
                let mut act = vec![0.0f32; ff];
                for j in 0..ff {
                    let gv = dot_i8_g(
                        &xq,
                        &xs,
                        &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                        32,
                    );
                    let uv = dot_i8_g(
                        &xq,
                        &xs,
                        &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                        32,
                    );
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let (aq, asx) = quant_g(&act, dn_gsz);
                for (c, acc_c) in acc.iter_mut().enumerate().take(hidden) {
                    let d_row = (e * hidden + c) * down_cols;
                    let dv = dot_i8_g(&aq, &asx, &d_dec[d_row..d_row + ff], dn_gsz);
                    *acc_c += sc_w * dv;
                }
            }
            for c in 0..hidden {
                let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
                let actual = got[r * hidden + c];
                sq += f64::from(actual - expect).powi(2);
                norm += f64::from(expect).powi(2);
            }
        }
        let rms = (sq / ((m - 1) * hidden) as f64).sqrt();
        let out_rms = (norm / ((m - 1) * hidden) as f64).sqrt();
        assert!(
            rms <= 2.5e-2 * out_rms.max(1e-6),
            "moe_grouped_i8 (IQ2_XXS/{dn_ty:?} ff={ff}/{down_cols}): rms {rms} of {out_rms}"
        );
    }
}

/// Grouped MoE INT8 NAX prefill (`moe_grouped_i8`) for `IQ4_XS` and `Q6_K`:
/// covers Qwen4-35B-A3B-UD-Q4_K_M's exact `(IQ4_XS, Q5_K)` and `(Q5_K, Q6_K)`
/// pairs, cross-pair `(Q6_K, IQ4_XS)`, `_g16` pairings with `Q2_K` down,
/// padded `ff < down_cols` tails, non-finite (`NaN`/`+Inf`/`-Inf`) row
/// propagation, odd row counts spanning multiple 64-pair tiles, duplicate
/// single-expert routing, and zero-route / unmapped `slot_of` sentinels.
#[cfg(target_os = "linux")]
#[test]
fn moe_grouped_i8_iq4_xs_and_q6_k_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    assert!(moe_grouped_i8_supports(GgmlType::Iq4Xs, GgmlType::Q5K));
    assert!(moe_grouped_i8_supports(GgmlType::Q5K, GgmlType::Q6K));
    assert!(moe_grouped_i8_supports(GgmlType::Q6K, GgmlType::Iq4Xs));
    assert!(moe_grouped_i8_supports(GgmlType::Iq4Xs, GgmlType::Iq4Xs));
    assert!(moe_grouped_i8_supports(GgmlType::Q6K, GgmlType::Q6K));

    let quant_g = |src: &[f32], gsz: usize| -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; src.len()];
        let mut sx = vec![0f32; src.len() / gsz];
        for (g, chunk) in src.chunks_exact(gsz).enumerate() {
            let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                let s = amax / 127.0;
                let inv = 127.0 / amax;
                sx[g] = s;
                for (i, &v) in chunk.iter().enumerate() {
                    q[g * gsz + i] =
                        (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                }
            }
        }
        (q, sx)
    };
    let dot_i8_g = |qa: &[i8], sxa: &[f32], w: &[f32], gsz: usize| -> f32 {
        let mut acc = 0.0f64;
        for g in 0..(qa.len() / gsz) {
            let s = f64::from(sxa[g]);
            let mut sum = 0.0f64;
            for i in 0..gsz {
                sum += f64::from(qa[g * gsz + i]) * f64::from(w[g * gsz + i]);
            }
            acc += s * sum;
        }
        acc as f32
    };

    let mut rng = StdRng::seed_from_u64(9505);
    // 1. Main type pairs + padded tail + odd row counts + non-finite propagation.
    for (gu_ty, dn_ty, m, used, experts, ff, down_cols, hidden) in [
        // Exact UD-Q4_K_M pairs (inter=512, hidden=512 / 256).
        (
            GgmlType::Iq4Xs,
            GgmlType::Q5K,
            35usize,
            2usize,
            4usize,
            512usize,
            512usize,
            512usize,
        ),
        (GgmlType::Q5K, GgmlType::Q6K, 35, 2, 4, 512, 512, 512),
        // Cross-pair exercising Q6_K gate_up + IQ4_XS down.
        (GgmlType::Q6K, GgmlType::Iq4Xs, 37, 2, 4, 256, 256, 256),
        // Padded tail (ff < down_cols) for both IQ4_XS and Q6_K down.
        (GgmlType::Iq4Xs, GgmlType::Q6K, 19, 2, 4, 320, 512, 256),
        (GgmlType::Q6K, GgmlType::Iq4Xs, 19, 2, 4, 320, 512, 256),
        // _g16 gate_up variants paired with Q2_K down.
        (GgmlType::Iq4Xs, GgmlType::Q2K, 17, 2, 4, 256, 256, 256),
        (GgmlType::Q6K, GgmlType::Q2K, 17, 2, 4, 256, 256, 256),
    ] {
        let pairs = m * used;
        let (mut x_cpu, _) = bf16_input(&ctx, &mut rng, m * hidden);
        // Inject NaN in row 0, +Inf in row 1, -Inf in row 2 (all must propagate).
        x_cpu[0] = f32::NAN;
        x_cpu[hidden + 17] = f32::INFINITY;
        x_cpu[2 * hidden + 63] = f32::NEG_INFINITY;
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_cpu, &[m, hidden]).unwrap();
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * down_cols);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, down_cols, experts * hidden)
                .unwrap();
        let g_dec = decode(gu_ty, &g_raw);
        let u_dec = decode(gu_ty, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);
        let sel_cpu: Vec<u32> =
            (0..pairs).map(|p| ((p * 3 + p / used) % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                None,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        for bad_row in 0..3 {
            assert!(
                got[bad_row * hidden..(bad_row + 1) * hidden]
                    .iter()
                    .all(|v| v.is_nan()),
                "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?} ff={ff}/{down_cols}): non-finite row {bad_row} did not propagate as NaN"
            );
        }
        let dn_gsz = if dn_ty == GgmlType::Q2K { 16usize } else { 32usize };
        let mut sq_f32 = 0.0f64;
        let mut sq_i8 = 0.0f64;
        let mut norm = 0.0f64;
        for r in 3..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            let (xq, xs) = quant_g(&x_cpu[r * hidden..(r + 1) * hidden], 32);
            let mut acc_f32 = vec![0.0f32; hidden];
            let mut acc_i8 = vec![0.0f32; hidden];
            for s in 0..used {
                let p = r * used + s;
                let e = sel_cpu[p] as usize;
                let sc_w = scores_cpu[p];
                let mut act_f32 = vec![0.0f32; ff];
                let mut act_i8 = vec![0.0f32; ff];
                for j in 0..ff {
                    let g_row =
                        &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden];
                    let u_row =
                        &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden];
                    let gv_f = dot(&x_cpu[r * hidden..(r + 1) * hidden], g_row);
                    let uv_f = dot(&x_cpu[r * hidden..(r + 1) * hidden], u_row);
                    act_f32[j] = (gv_f / (1.0 + (-gv_f).exp())) * uv_f;
                    let gv_i = dot_i8_g(&xq, &xs, g_row, 32);
                    let uv_i = dot_i8_g(&xq, &xs, u_row, 32);
                    act_i8[j] = (gv_i / (1.0 + (-gv_i).exp())) * uv_i;
                }
                let (aq, asx) = quant_g(&act_i8, dn_gsz);
                for c in 0..hidden {
                    let d_row = (e * hidden + c) * down_cols;
                    acc_f32[c] += sc_w * dot(&act_f32, &d_dec[d_row..d_row + ff]);
                    acc_i8[c] +=
                        sc_w * dot_i8_g(&aq, &asx, &d_dec[d_row..d_row + ff], dn_gsz);
                }
            }
            for c in 0..hidden {
                let sh = sg * sh_out_cpu[r * hidden + c];
                let expect_f32 = acc_f32[c] + sh;
                let expect_i8 = acc_i8[c] + sh;
                let actual = got[r * hidden + c];
                sq_f32 += f64::from(actual - expect_f32).powi(2);
                sq_i8 += f64::from(actual - expect_i8).powi(2);
                norm += f64::from(expect_f32).powi(2);
            }
        }
        let n_elem = ((m - 3) * hidden) as f64;
        let rms_f32 = (sq_f32 / n_elem).sqrt();
        let rms_i8 = (sq_i8 / n_elem).sqrt();
        let out_rms = (norm / n_elem).sqrt();
        assert!(
            rms_i8 <= 5e-3 * out_rms.max(1e-6),
            "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?} ff={ff}/{down_cols}): i8-ref rms {rms_i8} of {out_rms}"
        );
        assert!(
            rms_f32 <= 2.5e-2 * out_rms.max(1e-6),
            "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?} ff={ff}/{down_cols}): f32-ref rms {rms_f32} of {out_rms}"
        );
    }

    // 2. Edge cases: odd row count m=1, duplicate-expert overflow across >1 tile
    //    (m=67 -> 134 pairs = 3 tiles; m=135 -> 270 pairs = 5 tiles, all routed
    //    to expert 0), and zero-route / unmapped `slot_of` sentinels (`u32::MAX`).
    for (gu_ty, dn_ty) in [
        (GgmlType::Iq4Xs, GgmlType::Q5K),
        (GgmlType::Q5K, GgmlType::Q6K),
        (GgmlType::Q6K, GgmlType::Iq4Xs),
        (GgmlType::Q4K, GgmlType::Q5K),
        (GgmlType::Q8_0, GgmlType::Q8_0),
    ] {
        let (experts, ff, hidden) = (4usize, 256usize, 256usize);
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * ff);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, ff, experts * hidden).unwrap();
        let g_dec = decode(gu_ty, &g_raw);
        let u_dec = decode(gu_ty, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);

        // 2a. Odd single-row (m=1) and multi-tile duplicate-expert overflow
        //     (m=67 -> 134 pairs, m=135 -> 270 pairs, all -> e=0).
        for (m, used, dup_all) in
            [(1usize, 2usize, false), (67usize, 2usize, true), (135usize, 2usize, true)]
        {
            let pairs = m * used;
            let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * hidden);
            let sel_cpu: Vec<u32> = if dup_all {
                vec![0u32; pairs]
            } else {
                (0..pairs).map(|p| (p % experts) as u32).collect()
            };
            let scores_cpu: Vec<f32> =
                (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
            let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
            let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
            let t_sel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel_cpu),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let t_scores = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scores_cpu),
                &[pairs],
                DType::F32,
            )
            .unwrap();
            let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
            let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
            let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
            let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_grouped_i8(
                    &ctx,
                    p,
                    &gate,
                    &up,
                    &down,
                    ff,
                    hidden,
                    &tx,
                    &t_sel,
                    &t_scores,
                    SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                    &out,
                    &sc,
                    &x_i8,
                    None,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            let got = out.to_f32().unwrap();
            let mut sq = 0.0f64;
            let mut norm = 0.0f64;
            for r in 0..m {
                let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
                let (xq, xs) = quant_g(&x_cpu[r * hidden..(r + 1) * hidden], 32);
                let mut acc = vec![0.0f32; hidden];
                for s in 0..used {
                    let p = r * used + s;
                    let e = sel_cpu[p] as usize;
                    let sc_w = scores_cpu[p];
                    let mut act = vec![0.0f32; ff];
                    for j in 0..ff {
                        let gv = dot_i8_g(
                            &xq,
                            &xs,
                            &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                            32,
                        );
                        let uv = dot_i8_g(
                            &xq,
                            &xs,
                            &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                            32,
                        );
                        act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                    let (aq, asx) = quant_g(&act, 32);
                    for (c, acc_c) in acc.iter_mut().enumerate().take(hidden) {
                        let d_row = (e * hidden + c) * ff;
                        *acc_c +=
                            sc_w * dot_i8_g(&aq, &asx, &d_dec[d_row..d_row + ff], 32);
                    }
                }
                for c in 0..hidden {
                    let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
                    let actual = got[r * hidden + c];
                    sq += f64::from(actual - expect).powi(2);
                    norm += f64::from(expect).powi(2);
                }
            }
            let rms = (sq / (m * hidden) as f64).sqrt();
            let out_rms = (norm / (m * hidden) as f64).sqrt();
            assert!(
                rms <= 5e-3 * out_rms.max(1e-6),
                "moe_grouped_i8 ({gu_ty:?}/{dn_ty:?} m={m} dup={dup_all}): rms {rms} of {out_rms}"
            );
        }

        // 2b. Zero-route / unmapped `slot_of` sentinels: every expert unmapped
        //     (`u32::MAX`) must contribute 0 and return pure shared_out * sigmoid(gate).
        let (m, used) = (17usize, 2usize);
        let pairs = m * used;
        let (_, tx) = bf16_input(&ctx, &mut rng, m * hidden);
        let sel_cpu: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let slot_map = vec![u32::MAX; experts];
        let t_slot_of = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&slot_map),
            &[experts],
            DType::U32,
        )
        .unwrap();
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                Some(&t_slot_of),
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut expect = Vec::with_capacity(m * hidden);
        for r in 0..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            for c in 0..hidden {
                expect.push(round_bf16(sg * sh_out_cpu[r * hidden + c]));
            }
        }
        assert_close(&got, &expect, 2e-2, 2e-2);
    }
}

/// Regression coverage for K256 superblock reuse in `qwen_gguf_moe_i8.comp`:
/// exercises multi-superblock `K = 512` and `K = 2048` (plus non-256-multiple
/// `ff = 320` on `down_cols = 512`), exact `63`/`64`/`65`-pair tile boundaries
/// with duplicate single-expert routing, and partial skipped `slot_of` maps
/// (`u32::MAX` sentinels interleaved with live slots) across `Q4_K`, `Q5_K`,
/// `IQ4_XS`, and `Q6_K`.
#[cfg(target_os = "linux")]
#[test]
fn moe_grouped_i8_k256_superblock_boundaries_match_cpu() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        return;
    }
    let quant_g32 = |src: &[f32]| -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; src.len()];
        let mut sx = vec![0f32; src.len() / 32];
        for (g, chunk) in src.chunks_exact(32).enumerate() {
            let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                let s = amax / 127.0;
                let inv = 127.0 / amax;
                sx[g] = s;
                for (i, &v) in chunk.iter().enumerate() {
                    q[g * 32 + i] =
                        (v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
                }
            }
        }
        (q, sx)
    };
    let dot_i8_g32 = |qa: &[i8], sxa: &[f32], w: &[f32]| -> f32 {
        let mut acc = 0.0f64;
        for g in 0..(qa.len() / 32) {
            let s = f64::from(sxa[g]);
            let mut sum = 0.0f64;
            for i in 0..32 {
                sum += f64::from(qa[g * 32 + i]) * f64::from(w[g * 32 + i]);
            }
            acc += s * sum;
        }
        acc as f32
    };

    let mut rng = StdRng::seed_from_u64(9506);

    // 1. Multi-superblock K=512 (2x K256) and K=2048 (8x K256), plus padded
    //    ff=320 (< down_cols=512) covering all 4 K256-reused formats.
    for (gu_ty, dn_ty, hidden, ff, down_cols) in [
        (GgmlType::Q4K, GgmlType::Q5K, 2048usize, 512usize, 512usize),
        (GgmlType::Q5K, GgmlType::Q6K, 2048, 512, 512),
        (GgmlType::Iq4Xs, GgmlType::Q5K, 2048, 512, 512),
        (GgmlType::Q6K, GgmlType::Iq4Xs, 512, 512, 512),
        (GgmlType::Q4K, GgmlType::Q4K, 512, 320, 512),
        (GgmlType::Q5K, GgmlType::Q5K, 512, 320, 512),
    ] {
        let (m, used, experts) = (17usize, 2usize, 2usize);
        let pairs = m * used;
        let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * hidden);
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * down_cols);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, down_cols, experts * hidden)
                .unwrap();
        let g_dec = decode(gu_ty, &g_raw);
        let u_dec = decode(gu_ty, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);
        let sel_cpu: Vec<u32> =
            (0..pairs).map(|p| ((p + p / used) % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, down_cols, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                None,
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut sq = 0.0f64;
        let mut norm = 0.0f64;
        for r in 0..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            let (xq, xs) = quant_g32(&x_cpu[r * hidden..(r + 1) * hidden]);
            let mut acc = vec![0.0f32; hidden];
            for s in 0..used {
                let p = r * used + s;
                let e = sel_cpu[p] as usize;
                let sc_w = scores_cpu[p];
                let mut act = vec![0.0f32; ff];
                for j in 0..ff {
                    let gv = dot_i8_g32(
                        &xq,
                        &xs,
                        &g_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                    );
                    let uv = dot_i8_g32(
                        &xq,
                        &xs,
                        &u_dec[(e * ff + j) * hidden..(e * ff + j + 1) * hidden],
                    );
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let (aq, asx) = quant_g32(&act);
                for (c, acc_c) in acc.iter_mut().enumerate().take(hidden) {
                    let d_row = (e * hidden + c) * down_cols;
                    *acc_c += sc_w * dot_i8_g32(&aq, &asx, &d_dec[d_row..d_row + ff]);
                }
            }
            for c in 0..hidden {
                let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
                let actual = got[r * hidden + c];
                sq += f64::from(actual - expect).powi(2);
                norm += f64::from(expect).powi(2);
            }
        }
        let rms = (sq / (m * hidden) as f64).sqrt();
        let out_rms = (norm / (m * hidden) as f64).sqrt();
        assert!(
            rms <= 5e-3 * out_rms.max(1e-6),
            "moe_grouped_i8 k256 ({gu_ty:?}/{dn_ty:?} h={hidden} ff={ff}/{down_cols}): rms {rms} of {out_rms}"
        );
    }

    // 2. Exact 63/64/65-pair tile boundaries with duplicate-expert routing and
    //    partial skipped `slot_of` sentinels across Q4_K, Q5_K, IQ4_XS, Q6_K.
    for (gu_ty, dn_ty) in [
        (GgmlType::Q4K, GgmlType::Q5K),
        (GgmlType::Q5K, GgmlType::Q6K),
        (GgmlType::Iq4Xs, GgmlType::Q5K),
        (GgmlType::Q6K, GgmlType::Iq4Xs),
    ] {
        let (experts, hidden, ff) = (4usize, 512usize, 256usize);
        let g_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let u_raw = random_blocks(&mut rng, gu_ty, experts * ff * hidden);
        let d_raw = random_blocks(&mut rng, dn_ty, experts * hidden * ff);
        let gate =
            QWeight::from_bytes(&ctx, &g_raw, gu_ty, hidden, experts * ff).unwrap();
        let up =
            QWeight::from_bytes(&ctx, &u_raw, gu_ty, hidden, experts * ff).unwrap();
        let down =
            QWeight::from_bytes(&ctx, &d_raw, dn_ty, ff, experts * hidden).unwrap();
        let g_dec = decode(gu_ty, &g_raw);
        let u_dec = decode(gu_ty, &u_raw);
        let d_dec = decode(dn_ty, &d_raw);

        // 2a. 63, 64, and 65 total pairs all routed to duplicate expert 0.
        for (m, used) in [(21usize, 3usize), (32usize, 2usize), (13usize, 5usize)] {
            let pairs = m * used;
            assert!(pairs == 63 || pairs == 64 || pairs == 65);
            let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * hidden);
            let sel_cpu = vec![0u32; pairs];
            let scores_cpu: Vec<f32> =
                (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
            let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
            let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
            let t_sel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel_cpu),
                &[pairs],
                DType::U32,
            )
            .unwrap();
            let t_scores = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&scores_cpu),
                &[pairs],
                DType::F32,
            )
            .unwrap();
            let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
            let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
            let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
            let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_grouped_i8(
                    &ctx,
                    p,
                    &gate,
                    &up,
                    &down,
                    ff,
                    hidden,
                    &tx,
                    &t_sel,
                    &t_scores,
                    SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                    &out,
                    &sc,
                    &x_i8,
                    None,
                    None,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            let got = out.to_f32().unwrap();
            let mut sq = 0.0f64;
            let mut norm = 0.0f64;
            for r in 0..m {
                let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
                let (xq, xs) = quant_g32(&x_cpu[r * hidden..(r + 1) * hidden]);
                let mut act = vec![0.0f32; ff];
                for j in 0..ff {
                    let gv = dot_i8_g32(&xq, &xs, &g_dec[j * hidden..(j + 1) * hidden]);
                    let uv = dot_i8_g32(&xq, &xs, &u_dec[j * hidden..(j + 1) * hidden]);
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let (aq, asx) = quant_g32(&act);
                let score_sum: f32 = scores_cpu[r * used..(r + 1) * used].iter().sum();
                for c in 0..hidden {
                    let dv = dot_i8_g32(&aq, &asx, &d_dec[c * ff..(c + 1) * ff]);
                    let expect = score_sum * dv + sg * sh_out_cpu[r * hidden + c];
                    let actual = got[r * hidden + c];
                    sq += f64::from(actual - expect).powi(2);
                    norm += f64::from(expect).powi(2);
                }
            }
            let rms = (sq / (m * hidden) as f64).sqrt();
            let out_rms = (norm / (m * hidden) as f64).sqrt();
            assert!(
                rms <= 5e-3 * out_rms.max(1e-6),
                "moe_grouped_i8 boundary ({gu_ty:?}/{dn_ty:?} pairs={pairs}): rms {rms} of {out_rms}"
            );
        }

        // 2b. Partial skipped `slot_of` slots: experts 0 and 2 unmapped
        //     (`u32::MAX`), experts 1 and 3 mapped to physical slots 0 and 1.
        let (m, used) = (33usize, 2usize);
        let pairs = m * used;
        let (x_cpu, tx) = bf16_input(&ctx, &mut rng, m * hidden);
        let sel_cpu: Vec<u32> = (0..pairs).map(|p| (p % experts) as u32).collect();
        let scores_cpu: Vec<f32> =
            (0..pairs).map(|_| rng.gen_range(0.1f32..0.9)).collect();
        let (sh_out_cpu, t_sh_out) = bf16_input(&ctx, &mut rng, m * hidden);
        let (sh_gate_cpu, t_sh_gate) = bf16_input(&ctx, &mut rng, m);
        let slot_map = [u32::MAX, 0u32, u32::MAX, 1u32];
        let t_slot_of = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&slot_map),
            &[experts],
            DType::U32,
        )
        .unwrap();
        let t_sel = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&sel_cpu),
            &[pairs],
            DType::U32,
        )
        .unwrap();
        let t_scores = Tensor::from_bytes(
            &ctx,
            bytemuck::cast_slice(&scores_cpu),
            &[pairs],
            DType::F32,
        )
        .unwrap();
        let sc = MoeGroupScratch::new(&ctx, pairs, experts, ff, hidden).unwrap();
        let need_x = moe_grouped_i8_x_bytes_for(m, hidden, gu_ty).unwrap();
        let x_i8 = Tensor::zeros(&ctx, &[need_x.div_ceil(4)], DType::U32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, hidden], DType::BF16).unwrap();
        run(&ctx, |p| {
            moe_grouped_i8(
                &ctx,
                p,
                &gate,
                &up,
                &down,
                ff,
                hidden,
                &tx,
                &t_sel,
                &t_scores,
                SharedAdd { out: &t_sh_out, gate: &t_sh_gate },
                &out,
                &sc,
                &x_i8,
                Some(&t_slot_of),
                None,
                m,
                used,
                experts,
            )
            .unwrap();
        });
        let got = out.to_f32().unwrap();
        let mut sq = 0.0f64;
        let mut norm = 0.0f64;
        for r in 0..m {
            let sg = 1.0 / (1.0 + (-sh_gate_cpu[r]).exp());
            let (xq, xs) = quant_g32(&x_cpu[r * hidden..(r + 1) * hidden]);
            let mut acc = vec![0.0f32; hidden];
            for s in 0..used {
                let p = r * used + s;
                let e = sel_cpu[p] as usize;
                let slot = slot_map[e];
                if slot == u32::MAX {
                    continue;
                }
                let sl = slot as usize;
                let sc_w = scores_cpu[p];
                let mut act = vec![0.0f32; ff];
                for j in 0..ff {
                    let gv = dot_i8_g32(
                        &xq,
                        &xs,
                        &g_dec[(sl * ff + j) * hidden..(sl * ff + j + 1) * hidden],
                    );
                    let uv = dot_i8_g32(
                        &xq,
                        &xs,
                        &u_dec[(sl * ff + j) * hidden..(sl * ff + j + 1) * hidden],
                    );
                    act[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let (aq, asx) = quant_g32(&act);
                for (c, acc_c) in acc.iter_mut().enumerate().take(hidden) {
                    let d_row = (sl * hidden + c) * ff;
                    *acc_c += sc_w * dot_i8_g32(&aq, &asx, &d_dec[d_row..d_row + ff]);
                }
            }
            for c in 0..hidden {
                let expect = acc[c] + sg * sh_out_cpu[r * hidden + c];
                let actual = got[r * hidden + c];
                sq += f64::from(actual - expect).powi(2);
                norm += f64::from(expect).powi(2);
            }
        }
        let rms = (sq / (m * hidden) as f64).sqrt();
        let out_rms = (norm / (m * hidden) as f64).sqrt();
        assert!(
            rms <= 5e-3 * out_rms.max(1e-6),
            "moe_grouped_i8 partial slot_of ({gu_ty:?}/{dn_ty:?}): rms {rms} of {out_rms}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q4_k_r4_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4049);
    let expect_rows = |c: &[f32], cols: usize, n_rows: usize, x: &[f32], m: usize| {
        let mut e = Vec::with_capacity(m * n_rows);
        for i in 0..m {
            let xi = &x[i * cols..(i + 1) * cols];
            for n in 0..n_rows {
                e.push(dot(&c[n * cols..(n + 1) * cols], xi));
            }
        }
        e
    };
    let dispatch_q4k_r4 = |name: &'static str,
                           rows_per_tg: usize,
                           tg_threads: usize,
                           tx: &Tensor,
                           sets: &[(&QWeight, &Tensor)],
                           k: usize,
                           _m: usize| {
        let mut groups = 0usize;
        let mut bf_mask = 0usize;
        for (s, &(w, y)) in sets.iter().enumerate() {
            if y.dtype() == DType::BF16 {
                bf_mask |= 1 << s;
            }
            groups += w.rows.div_ceil(rows_per_tg);
        }
        let mut bindings = vec![tx.binding()];
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(w, _)| w.t.binding()));
        }
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(_, y)| y.binding()));
        }
        let row_bytes =
            |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
        let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
        let p_k = u32_bytes(k);
        let p_rb0 = row_bytes(0);
        let p_rb1 = row_bytes(1);
        let p_rb2 = row_bytes(2);
        let p_rb3 = row_bytes(3);
        let p_r0 = rows(0);
        let p_r1 = rows(1);
        let p_r2 = rows(2);
        let p_r3 = rows(3);
        let p_xs = u32_bytes(k);
        let p_ys = u32_bytes(0);
        let p_bf = u32_bytes(bf_mask);
        let p_sp = u32_bytes(1);
        let params: [&[u8]; 13] = [
            &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs,
            &p_ys, &p_bf, &p_sp,
        ];
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &pipeline,
                &bindings,
                &params,
                Grid::Threadgroups {
                    groups: (groups, 1, 1),
                    threadgroup: (tg_threads, 1, 1),
                },
            )
            .unwrap();
        });
    };

    for cols in [256usize, 512, 2560] {
        let ns = [33usize, 257, 512];
        let raw0 = random_blocks(&mut rng, GgmlType::Q4K, ns[0] * cols);
        let raw1 = random_blocks(&mut rng, GgmlType::Q4K, ns[1] * cols);
        let raw2 = random_blocks(&mut rng, GgmlType::Q4K, ns[2] * cols);
        let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q4K, cols, ns[0]).unwrap();
        let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q4K, cols, ns[1]).unwrap();
        let w2 = QWeight::from_bytes(&ctx, &raw2, GgmlType::Q4K, cols, ns[2]).unwrap();
        let c0 = decode(GgmlType::Q4K, &raw0);
        let c1 = decode(GgmlType::Q4K, &raw1);
        let c2 = decode(GgmlType::Q4K, &raw2);
        let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 8 * cols);
        let mut row0_ref_r4: Option<Vec<u32>> = None;
        let mut row0_routed_q4k: Option<Vec<u32>> = None;

        for m in 1..=8usize {
            let x = &x_all[..m * cols];
            let tx = tx_all.view(0, &[m * cols]).unwrap();
            let e0 = expect_rows(&c0, cols, ns[0], x, m);
            let e1 = expect_rows(&c1, cols, ns[1], x, m);
            let e2 = expect_rows(&c2, cols, ns[2], x, m);

            let variants: Vec<(&str, usize, usize)> = if m <= 4 {
                vec![
                    (
                        match m {
                            1 => "qg_g16_gemv_q4_k_r2_m1",
                            2 => "qg_g16_gemv_q4_k_r2_m2",
                            3 => "qg_g16_gemv_q4_k_r2_m3",
                            4 => "qg_g16_gemv_q4_k_r2_m4",
                            _ => unreachable!(),
                        },
                        8,
                        32,
                    ),
                    (
                        match m {
                            1 => "qg_g16_gemv_q4_k_r4_m1",
                            2 => "qg_g16_gemv_q4_k_r4_m2",
                            3 => "qg_g16_gemv_q4_k_r4_m3",
                            4 => "qg_g16_gemv_q4_k_r4_m4",
                            _ => unreachable!(),
                        },
                        16,
                        32,
                    ),
                    (
                        match m {
                            1 => "qg_g16_gemv_q4_k_r4_sg4_m1",
                            2 => "qg_g16_gemv_q4_k_r4_sg4_m2",
                            3 => "qg_g16_gemv_q4_k_r4_sg4_m3",
                            4 => "qg_g16_gemv_q4_k_r4_sg4_m4",
                            _ => unreachable!(),
                        },
                        64,
                        128,
                    ),
                ]
            } else {
                vec![(
                    match m {
                        5 => "qg_g16_gemv_q4_k_r4_m5",
                        6 => "qg_g16_gemv_q4_k_r4_m6",
                        7 => "qg_g16_gemv_q4_k_r4_m7",
                        8 => "qg_g16_gemv_q4_k_r4_m8",
                        _ => unreachable!(),
                    },
                    16,
                    32,
                )]
            };

            // Verify single-set and 3-set mixed BF16/F32 outputs on both r4 variants.
            for (name, rpt, tg) in variants {
                let y_single = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
                dispatch_q4k_r4(name, rpt, tg, &tx, &[(&w0, &y_single)], cols, m);
                let got_single = y_single.to_f32().unwrap();
                assert_close(&got_single, &e0, 1e-4, 1e-4);

                let bits: Vec<u32> =
                    got_single[..ns[0]].iter().map(|v| v.to_bits()).collect();
                match &row0_ref_r4 {
                    Some(prev) => assert_eq!(&bits, prev, "{name} K={cols} m={m} row0"),
                    None => row0_ref_r4 = Some(bits),
                }

                let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
                let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
                let y2 = Tensor::zeros(&ctx, &[m * ns[2]], DType::BF16).unwrap();
                dispatch_q4k_r4(
                    name,
                    rpt,
                    tg,
                    &tx,
                    &[(&w0, &y0), (&w1, &y1), (&w2, &y2)],
                    cols,
                    m,
                );
                assert_close(&y0.to_f32().unwrap(), &e0, 1e-3, 8e-3);
                assert_close(&y1.to_f32().unwrap(), &e1, 1e-4, 1e-4);
                assert_close(&y2.to_f32().unwrap(), &e2, 1e-3, 8e-3);
            }

            // Also verify gemv_sets routes Q4_K cleanly with mixed BF16/F32 outputs.
            let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
            let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
            let y2 = Tensor::zeros(&ctx, &[m * ns[2]], DType::BF16).unwrap();
            run(&ctx, |p| {
                gemv_sets(
                    &ctx,
                    p,
                    &tx,
                    &[(&w0, &y0), (&w1, &y1), (&w2, &y2)],
                    m,
                    cols,
                    None,
                )
                .unwrap();
            });
            assert_close(&y0.to_f32().unwrap(), &e0, 1e-3, 8e-3);
            let y1_f32 = y1.to_f32().unwrap();
            assert_close(&y1_f32, &e1, 1e-4, 1e-4);
            let routed_bits: Vec<u32> =
                y1_f32[..ns[1]].iter().map(|v| v.to_bits()).collect();
            match &row0_routed_q4k {
                Some(prev) => {
                    assert_eq!(&routed_bits, prev, "gemv_sets Q4_K K={cols} m={m} row0")
                }
                None => row0_routed_q4k = Some(routed_bits),
            }
            assert_close(&y2.to_f32().unwrap(), &e2, 1e-3, 8e-3);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q8_0_r1_r2_i8_matches_cpu_and_r4_i8() {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4063);
    let expect_rows = |c: &[f32], cols: usize, n_rows: usize, x: &[f32], m: usize| {
        let mut e = Vec::with_capacity(m * n_rows);
        for i in 0..m {
            let xi = &x[i * cols..(i + 1) * cols];
            for n in 0..n_rows {
                e.push(dot(&c[n * cols..(n + 1) * cols], xi));
            }
        }
        e
    };
    let dispatch_q8 = |name: &'static str,
                       rows_per_tg: usize,
                       tg_threads: usize,
                       tx: &Tensor,
                       sets: &[(&QWeight, &Tensor)],
                       k: usize| {
        let mut groups = 0usize;
        let mut bf_mask = 0usize;
        for (s, &(w, y)) in sets.iter().enumerate() {
            if y.dtype() == DType::BF16 {
                bf_mask |= 1 << s;
            }
            groups += w.rows.div_ceil(rows_per_tg);
        }
        let mut bindings = vec![tx.binding()];
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(w, _)| w.t.binding()));
        }
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(_, y)| y.binding()));
        }
        let rb = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
        let rn = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
        let p_k = u32_bytes(k);
        let (p_rb0, p_rb1, p_rb2, p_rb3) = (rb(0), rb(1), rb(2), rb(3));
        let (p_r0, p_r1, p_r2, p_r3) = (rn(0), rn(1), rn(2), rn(3));
        let p_xs = u32_bytes(k);
        let p_ys = u32_bytes(0);
        let p_bf = u32_bytes(bf_mask);
        let p_sp = u32_bytes(1);
        let params: [&[u8]; 13] = [
            &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs,
            &p_ys, &p_bf, &p_sp,
        ];
        let pipe = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &pipe,
                &bindings,
                &params,
                Grid::Threadgroups {
                    groups: (groups, 1, 1),
                    threadgroup: (tg_threads, 1, 1),
                },
            )
            .unwrap();
        });
    };

    const R1_NAMES: [&str; 8] = [
        "qg_g16_gemv_q8_0_r1_i8_m1",
        "qg_g16_gemv_q8_0_r1_i8_m2",
        "qg_g16_gemv_q8_0_r1_i8_m3",
        "qg_g16_gemv_q8_0_r1_i8_m4",
        "qg_g16_gemv_q8_0_r1_i8_m5",
        "qg_g16_gemv_q8_0_r1_i8_m6",
        "qg_g16_gemv_q8_0_r1_i8_m7",
        "qg_g16_gemv_q8_0_r1_i8_m8",
    ];
    const R2_NAMES: [&str; 8] = [
        "qg_g16_gemv_q8_0_r2_i8_m1",
        "qg_g16_gemv_q8_0_r2_i8_m2",
        "qg_g16_gemv_q8_0_r2_i8_m3",
        "qg_g16_gemv_q8_0_r2_i8_m4",
        "qg_g16_gemv_q8_0_r2_i8_m5",
        "qg_g16_gemv_q8_0_r2_i8_m6",
        "qg_g16_gemv_q8_0_r2_i8_m7",
        "qg_g16_gemv_q8_0_r2_i8_m8",
    ];
    const R4_NAMES: [&str; 8] = [
        "qg_g16_gemv_q8_0_r4_i8_m1",
        "qg_g16_gemv_q8_0_r4_i8_m2",
        "qg_g16_gemv_q8_0_r4_i8_m3",
        "qg_g16_gemv_q8_0_r4_i8_m4",
        "qg_g16_gemv_q8_0_r4_i8_m5",
        "qg_g16_gemv_q8_0_r4_i8_m6",
        "qg_g16_gemv_q8_0_r4_i8_m7",
        "qg_g16_gemv_q8_0_r4_i8_m8",
    ];

    for cols in [256usize, 512, 2048] {
        let ns = [35usize, 131];
        let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, ns[0] * cols);
        let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, ns[1] * cols);
        let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q8_0, cols, ns[0]).unwrap();
        let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q8_0, cols, ns[1]).unwrap();
        let c0 = decode(GgmlType::Q8_0, &raw0);
        let c1 = decode(GgmlType::Q8_0, &raw1);
        let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 8 * cols);
        let mut row0_ref: Option<Vec<u32>> = None;

        for m in 1..=8usize {
            let x = &x_all[..m * cols];
            let tx = tx_all.view(0, &[m * cols]).unwrap();
            let e0 = expect_rows(&c0, cols, ns[0], x, m);
            let e1 = expect_rows(&c1, cols, ns[1], x, m);

            for (name, rpt, tg) in [
                (R4_NAMES[m - 1], 8usize, 64usize),
                (R2_NAMES[m - 1], 4usize, 64usize),
                (R1_NAMES[m - 1], 4usize, 128usize),
            ] {
                let y_single = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
                dispatch_q8(name, rpt, tg, &tx, &[(&w0, &y_single)], cols);
                let got_single = y_single.to_f32().unwrap();
                assert_close(&got_single, &e0, 1e-4, 1e-4);

                let bits: Vec<u32> =
                    got_single[..ns[0]].iter().map(|v| v.to_bits()).collect();
                match &row0_ref {
                    Some(prev) => assert_eq!(&bits, prev, "{name} K={cols} m={m} row0"),
                    None => row0_ref = Some(bits),
                }

                let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
                let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
                dispatch_q8(name, rpt, tg, &tx, &[(&w0, &y0), (&w1, &y1)], cols);
                assert_close(&y0.to_f32().unwrap(), &e0, 1e-3, 8e-3);
                assert_close(&y1.to_f32().unwrap(), &e1, 1e-4, 1e-4);
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q4_k_k4_i8_matches_cpu_and_invariant_m1_to_m8() {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(4071);
    let expect_rows = |c: &[f32], cols: usize, n_rows: usize, x: &[f32], m: usize| {
        let mut e = Vec::with_capacity(m * n_rows);
        for i in 0..m {
            let xi = &x[i * cols..(i + 1) * cols];
            for n in 0..n_rows {
                e.push(dot(&c[n * cols..(n + 1) * cols], xi));
            }
        }
        e
    };
    let dispatch_k4_i8 = |name: &'static str,
                          rows_per_tg: usize,
                          tg_threads: usize,
                          tx: &Tensor,
                          sets: &[(&QWeight, &Tensor)],
                          k: usize| {
        let mut groups = 0usize;
        let mut bf_mask = 0usize;
        for (s, &(w, y)) in sets.iter().enumerate() {
            if y.dtype() == DType::BF16 {
                bf_mask |= 1 << s;
            }
            groups += w.rows.div_ceil(rows_per_tg);
        }
        let mut bindings = vec![tx.binding()];
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(w, _)| w.t.binding()));
        }
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(_, y)| y.binding()));
        }
        let rb = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
        let rn = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
        let p_k = u32_bytes(k);
        let (p_rb0, p_rb1, p_rb2, p_rb3) = (rb(0), rb(1), rb(2), rb(3));
        let (p_r0, p_r1, p_r2, p_r3) = (rn(0), rn(1), rn(2), rn(3));
        let p_xs = u32_bytes(k);
        let p_ys = u32_bytes(0);
        let p_bf = u32_bytes(bf_mask);
        let p_sp = u32_bytes(1);
        let params: [&[u8]; 13] = [
            &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs,
            &p_ys, &p_bf, &p_sp,
        ];
        let pipe = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &pipe,
                &bindings,
                &params,
                Grid::Threadgroups {
                    groups: (groups, 1, 1),
                    threadgroup: (tg_threads, 1, 1),
                },
            )
            .unwrap();
        });
    };

    const R2_NAMES: [&str; 8] = [
        "qg_g16_gemv_q4_k_k4_i8_r2_m1",
        "qg_g16_gemv_q4_k_k4_i8_r2_m2",
        "qg_g16_gemv_q4_k_k4_i8_r2_m3",
        "qg_g16_gemv_q4_k_k4_i8_r2_m4",
        "qg_g16_gemv_q4_k_k4_i8_r2_m5",
        "qg_g16_gemv_q4_k_k4_i8_r2_m6",
        "qg_g16_gemv_q4_k_k4_i8_r2_m7",
        "qg_g16_gemv_q4_k_k4_i8_r2_m8",
    ];
    for cols in [256usize, 512, 2560, 4096] {
        let ns = [35usize, 131];
        let raw0 = random_blocks(&mut rng, GgmlType::Q4K, ns[0] * cols);
        let raw1 = random_blocks(&mut rng, GgmlType::Q4K, ns[1] * cols);
        let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q4K, cols, ns[0]).unwrap();
        let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q4K, cols, ns[1]).unwrap();
        let c0 = decode(GgmlType::Q4K, &raw0);
        let c1 = decode(GgmlType::Q4K, &raw1);
        let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 8 * cols);
        let mut row0_ref: Option<Vec<u32>> = None;

        for m in 1..=8usize {
            let x = &x_all[..m * cols];
            let tx = tx_all.view(0, &[m * cols]).unwrap();
            let e0 = expect_rows(&c0, cols, ns[0], x, m);
            let e1 = expect_rows(&c1, cols, ns[1], x, m);

            let (name, rpt, tg) = (R2_NAMES[m - 1], 4usize, 64usize);
            let y_single = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
            dispatch_k4_i8(name, rpt, tg, &tx, &[(&w0, &y_single)], cols);
            let got_single = y_single.to_f32().unwrap();
            assert_close(&got_single, &e0, 1e-4, 1e-4);

            if m >= 2 {
                for sg in [4usize, 8] {
                    let y_sg = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
                    dispatch_k4_i8(name, 2 * sg, 32 * sg, &tx, &[(&w0, &y_sg)], cols);
                    assert_eq!(
                        y_sg.raw_bytes(),
                        y_single.raw_bytes(),
                        "{name} sg={sg} K={cols} m={m} differs from sg=2"
                    );
                }
            }

            let bits: Vec<u32> =
                got_single[..ns[0]].iter().map(|v| v.to_bits()).collect();
            match &row0_ref {
                Some(prev) => assert_eq!(&bits, prev, "{name} K={cols} m={m} row0"),
                None => row0_ref = Some(bits),
            }

            let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
            let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
            dispatch_k4_i8(name, rpt, tg, &tx, &[(&w0, &y0), (&w1, &y1)], cols);
            assert_close(&y0.to_f32().unwrap(), &e0, 1e-3, 8e-3);
            assert_close(&y1.to_f32().unwrap(), &e1, 1e-4, 1e-4);
        }
    }

    // Exact zero-weight cancellation: d = dm = 65504, sc0 = 1, m0 = 3, q = 3 -> w = 0.
    let mut blk = vec![0u8; 144];
    let f16_max = half::f16::from_f32(65504.0).to_le_bytes();
    blk[0..2].copy_from_slice(&f16_max);
    blk[2..4].copy_from_slice(&f16_max);
    blk[4] = 1;
    blk[8] = 3;
    for b in &mut blk[16..48] {
        *b = 0x03;
    }
    let w_zero = QWeight::from_bytes(&ctx, &blk, GgmlType::Q4K, 256, 1).unwrap();
    let mut x_cancel = vec![0.0f32; 256];
    x_cancel[0] = 128.0;
    x_cancel[4] = 2.0f32.powi(-17);
    let tx_cancel = Tensor::from_f32_as_bf16(&ctx, &x_cancel, &[256]).unwrap();
    let y_cancel = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();
    dispatch_k4_i8(R2_NAMES[0], 4, 64, &tx_cancel, &[(&w_zero, &y_cancel)], 256);
    assert_eq!(
        y_cancel.to_f32().unwrap()[0],
        0.0,
        "Q4_K k4_i8_r2 must cancel zero weights exactly"
    );
}

/// `Q5_K` and `Q6_K` take the `k4_i8_r2` kernels only with `shaderInt8` and
/// without matrix units. Every other device keeps the kernels it had, and so
/// does `Q4_K`, whose `k4_i8_r2` kernels stay on GPUs with matrix units.
#[cfg(target_os = "linux")]
#[test]
fn k4_i8_gemv_route_has_its_edges() {
    let name = |ty, k, m, rows, int8, matrix_units| {
        g16_gemv_name(ty, k, m, rows, true, int8, matrix_units, false).map(|(n, ..)| n)
    };
    // (type, shaderInt8, matrix units, kernel at m = 1, kernel at m = 8)
    for (ty, int8, matrix_units, m1, m8) in [
        (
            GgmlType::Q5K,
            true,
            false,
            "qg_g16_gemv_q5_k_k4_i8_r2_m1",
            "qg_g16_gemv_q5_k_k4_i8_r2_m8",
        ),
        (GgmlType::Q5K, false, false, "qg_g16_gemv_q5_k_m1", "qg_g16_gemv_q5_k_m8"),
        (GgmlType::Q5K, true, true, "qg_g16_gemv_q5_k_m1", "qg_g16_gemv_q5_k_m8"),
        (
            GgmlType::Q6K,
            true,
            false,
            "qg_g16_gemv_q6_k_k4_i8_r2_m1",
            "qg_g16_gemv_q6_k_k4_i8_r2_m8",
        ),
        (GgmlType::Q6K, false, false, "qg_g16_gemv_q6_k_m1", "qg_g16_gemv_q6_k_m8"),
        (GgmlType::Q6K, true, true, "qg_g16_gemv_q6_k_m1", "qg_g16_gemv_q6_k_m8"),
        (
            GgmlType::Q4K,
            true,
            false,
            "qg_g16_gemv_q4_k_r4_sg4_m1",
            "qg_g16_gemv_q4_k_r4_m8",
        ),
        (
            GgmlType::Q4K,
            true,
            true,
            "qg_g16_gemv_q4_k_k4_i8_r2_m1",
            "qg_g16_gemv_q4_k_k4_i8_r2_m8",
        ),
    ] {
        for rows in [1usize, 31, 32, 1023, 1024] {
            for k in [256usize, 2048, 4096] {
                let case = format!(
                    "{ty:?} int8={int8} matrix_units={matrix_units} rows={rows} k={k}"
                );
                assert_eq!(
                    name(ty, k, 1, rows, int8, matrix_units),
                    Some(m1),
                    "{case}"
                );
                assert_eq!(
                    name(ty, k, 8, rows, int8, matrix_units),
                    Some(m8),
                    "{case}"
                );
            }
        }
        assert_eq!(name(ty, 2048 + 32, 1, 64, int8, matrix_units), None);
        assert_eq!(name(ty, 2048, 9, 64, int8, matrix_units), None);
        // The one predicate behind `gemv_sets`, `gemv_sets_groups_x` and
        // `gemv_supports_wide`.
        assert_eq!(
            g16_k4_i8_eligible(ty, 4096, int8, matrix_units),
            ty != GgmlType::Q4K && int8 && !matrix_units,
            "{ty:?} int8={int8} matrix_units={matrix_units}"
        );
    }
}

/// Dispatches one `k4_i8_r2` kernel by name with `sg` subgroups (two weight rows
/// each) per workgroup, whatever route the device would take.
#[cfg(target_os = "linux")]
fn dispatch_k4_i8_r2(
    ctx: &MetalContext,
    name: &'static str,
    sg: usize,
    tx: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    k: usize,
    x_row_stride: usize,
) {
    let mut groups = 0usize;
    let mut bf_mask = 0usize;
    for (s, &(w, y)) in sets.iter().enumerate() {
        if y.dtype() == DType::BF16 {
            bf_mask |= 1 << s;
        }
        groups += w.rows.div_ceil(2 * sg);
    }
    let mut bindings = vec![tx.binding()];
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(tx.binding(), |(w, _)| w.t.binding()));
    }
    for s in 0..4 {
        bindings.push(sets.get(s).map_or(tx.binding(), |(_, y)| y.binding()));
    }
    let rb = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
    let rn = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
    let p_k = u32_bytes(k);
    let (p_rb0, p_rb1, p_rb2, p_rb3) = (rb(0), rb(1), rb(2), rb(3));
    let (p_r0, p_r1, p_r2, p_r3) = (rn(0), rn(1), rn(2), rn(3));
    let p_xs = u32_bytes(x_row_stride);
    let p_ys = u32_bytes(0);
    let p_bf = u32_bytes(bf_mask);
    let p_sp = u32_bytes(1);
    let params: [&[u8]; 13] = [
        &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs, &p_ys,
        &p_bf, &p_sp,
    ];
    let pipe = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
    run(ctx, |p| {
        p.dispatch_at(
            &pipe,
            &bindings,
            &params,
            Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (32 * sg, 1, 1) },
        )
        .unwrap();
    });
}

/// `names[m - 1]` against the CPU for `m = 1..=8`. Row 0 has the same bits at
/// every `m`, subgroup count, X stride and set count. Where the device routes
/// `ty` here, `gemv_sets` gives those bits too, also for one output row and for
/// few rows of 4096 values, which the generic kernels took before.
#[cfg(target_os = "linux")]
fn check_k4_i8_r2_gemv(ty: GgmlType, names: [&'static str; 8], seed: u64) {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let expect_rows = |c: &[f32], cols: usize, n_rows: usize, x: &[f32], m: usize| {
        let mut e = Vec::with_capacity(m * n_rows);
        for xi in x.chunks_exact(cols).take(m) {
            for wn in c.chunks_exact(cols).take(n_rows) {
                e.push(dot(wn, xi));
            }
        }
        e
    };
    for cols in [256usize, 512, 2560, 4096] {
        let ns = [1usize, 35, 131];
        let raw = ns.map(|n| random_blocks(&mut rng, ty, n * cols));
        let w: Vec<QWeight> = raw
            .iter()
            .zip(ns)
            .map(|(r, n)| QWeight::from_bytes(&ctx, r, ty, cols, n).unwrap())
            .collect();
        let c: Vec<Vec<f32>> = raw.iter().map(|r| decode(ty, r)).collect();
        let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 8 * cols);
        // The same rows `cols + 4` apart: not a multiple of 8, so the shader
        // reads X through its 8-byte fallback.
        let stride = cols + 4;
        let mut x_strided = vec![0.0f32; 8 * stride];
        for r in 0..8 {
            x_strided[r * stride..r * stride + cols]
                .copy_from_slice(&x_all[r * cols..(r + 1) * cols]);
        }
        let tx_strided =
            Tensor::from_f32_as_bf16(&ctx, &x_strided, &[8 * stride]).unwrap();
        let mut row0_ref: Option<Vec<u32>> = None;

        for m in 1..=8usize {
            let name = names[m - 1];
            let tx = tx_all.view(0, &[m * cols]).unwrap();
            let e: Vec<Vec<f32>> =
                (0..3).map(|s| expect_rows(&c[s], cols, ns[s], &x_all, m)).collect();
            let one_set = |s: usize, sg: usize| {
                let y = Tensor::zeros(&ctx, &[m * ns[s]], DType::F32).unwrap();
                dispatch_k4_i8_r2(&ctx, name, sg, &tx, &[(&w[s], &y)], cols, cols);
                y
            };
            let y_n1 = one_set(0, 2);
            assert_close(&y_n1.to_f32().unwrap(), &e[0], 1e-4, 1e-4);
            let y_single = one_set(1, 2);
            let got = y_single.to_f32().unwrap();
            assert_close(&got, &e[1], 1e-4, 1e-4);

            let bits: Vec<u32> = got[..ns[1]].iter().map(|v| v.to_bits()).collect();
            match &row0_ref {
                Some(prev) => assert_eq!(&bits, prev, "{name} K={cols} row 0"),
                None => row0_ref = Some(bits),
            }
            for sg in [1usize, 4, 8] {
                assert_eq!(
                    one_set(1, sg).raw_bytes(),
                    y_single.raw_bytes(),
                    "{name} K={cols} sg={sg} differs from sg=2"
                );
            }

            let y_strided = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
            let txs = tx_strided.view(0, &[m * stride]).unwrap();
            let strided_set = [(&w[1], &y_strided)];
            dispatch_k4_i8_r2(&ctx, name, 2, &txs, &strided_set, cols, stride);
            assert_eq!(
                y_strided.raw_bytes(),
                y_single.raw_bytes(),
                "{name} K={cols} X stride {stride} differs"
            );

            let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
            let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
            let y2 = Tensor::zeros(&ctx, &[m * ns[2]], DType::BF16).unwrap();
            let three_sets = [(&w[0], &y0), (&w[1], &y1), (&w[2], &y2)];
            dispatch_k4_i8_r2(&ctx, name, 2, &tx, &three_sets, cols, cols);
            assert_close(&y0.to_f32().unwrap(), &e[0], 1e-3, 8e-3);
            assert_eq!(y1.raw_bytes(), y_single.raw_bytes(), "{name} K={cols} 3 sets");
            assert_close(&y2.to_f32().unwrap(), &e[2], 1e-3, 8e-3);

            if g16_kernels_enabled() && !ctx.matrix_units() {
                for (s, direct) in [(0usize, &y_n1), (1, &y_single)] {
                    assert!(gemv_supports_wide(&ctx, ty, cols, ns[s], m));
                    let y = Tensor::zeros(&ctx, &[m * ns[s]], DType::F32).unwrap();
                    run(&ctx, |p| {
                        gemv_sets(&ctx, p, &tx, &[(&w[s], &y)], m, cols, None).unwrap();
                    });
                    assert_eq!(
                        y.raw_bytes(),
                        direct.raw_bytes(),
                        "gemv_sets {ty:?} K={cols} N={} m={m} is not {name}",
                        ns[s]
                    );
                }
            }
        }
    }
    // GPUs with matrix units still refuse 5..=8 rows of this shape in one pass.
    if g16_kernels_enabled() {
        assert_eq!(gemv_supports_wide(&ctx, ty, 4096, 35, 8), !ctx.matrix_units());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q5_k_k4_i8_matches_cpu_and_invariant_m1_to_m8() {
    check_k4_i8_r2_gemv(
        GgmlType::Q5K,
        [
            "qg_g16_gemv_q5_k_k4_i8_r2_m1",
            "qg_g16_gemv_q5_k_k4_i8_r2_m2",
            "qg_g16_gemv_q5_k_k4_i8_r2_m3",
            "qg_g16_gemv_q5_k_k4_i8_r2_m4",
            "qg_g16_gemv_q5_k_k4_i8_r2_m5",
            "qg_g16_gemv_q5_k_k4_i8_r2_m6",
            "qg_g16_gemv_q5_k_k4_i8_r2_m7",
            "qg_g16_gemv_q5_k_k4_i8_r2_m8",
        ],
        4073,
    );
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    // A weight that is exactly zero with its fifth bit set: d = dm = 65504,
    // scale 1, min 19, q = 3 | 16 = 19.
    let mut blk = vec![0u8; 176];
    put_f16(&mut blk, 0, 65504.0);
    put_f16(&mut blk, 2, 65504.0);
    blk[4] = 1;
    blk[8] = 19;
    blk[16..48].fill(0x01);
    blk[48..80].fill(0x03);
    let w = QWeight::from_bytes(&ctx, &blk, GgmlType::Q5K, 256, 1).unwrap();
    let mut x = vec![0.0f32; 256];
    x[0] = 128.0;
    x[4] = 2.0f32.powi(-17);
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[256]).unwrap();
    let y = Tensor::zeros(&ctx, &[1], DType::F32).unwrap();
    let name = "qg_g16_gemv_q5_k_k4_i8_r2_m1";
    dispatch_k4_i8_r2(&ctx, name, 2, &tx, &[(&w, &y)], 256, 256);
    assert_eq!(y.to_f32().unwrap()[0], 0.0, "zero Q5_K weights must cancel exactly");
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q6_k_k4_i8_matches_cpu_and_invariant_m1_to_m8() {
    check_k4_i8_r2_gemv(
        GgmlType::Q6K,
        [
            "qg_g16_gemv_q6_k_k4_i8_r2_m1",
            "qg_g16_gemv_q6_k_k4_i8_r2_m2",
            "qg_g16_gemv_q6_k_k4_i8_r2_m3",
            "qg_g16_gemv_q6_k_k4_i8_r2_m4",
            "qg_g16_gemv_q6_k_k4_i8_r2_m5",
            "qg_g16_gemv_q6_k_k4_i8_r2_m6",
            "qg_g16_gemv_q6_k_k4_i8_r2_m7",
            "qg_g16_gemv_q6_k_k4_i8_r2_m8",
        ],
        4079,
    );
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    // X[0] = 2^126. Row 0 is all q = 32, exact zeros. Row 1 has q[0] = 63 with
    // d = 2^-14: 31 * 2^112 is finite only if the scale comes before X.
    let mut blks = vec![0u8; 2 * 210];
    for blk in blks.chunks_exact_mut(210) {
        blk[128..192].fill(0xaa);
        blk[192..208].fill(1);
    }
    put_f16(&mut blks, 208, 1.0);
    blks[210] = 0x0f;
    blks[210 + 128] = 0xab;
    put_f16(&mut blks, 210 + 208, 2.0f32.powi(-14));
    let w = QWeight::from_bytes(&ctx, &blks, GgmlType::Q6K, 256, 2).unwrap();
    let mut x = vec![0.0f32; 256];
    x[0] = 2.0f32.powi(126);
    let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[256]).unwrap();
    let y = Tensor::zeros(&ctx, &[2], DType::F32).unwrap();
    let name = "qg_g16_gemv_q6_k_k4_i8_r2_m1";
    dispatch_k4_i8_r2(&ctx, name, 2, &tx, &[(&w, &y)], 256, 256);
    let got = y.to_f32().unwrap();
    let want = 31.0 * 2.0f32.powi(112);
    assert_eq!(got[0], 0.0, "Q6_K q = 32 must stay exactly zero");
    assert!((got[1] - want).abs() <= want * 1e-5, "got {}, want {want}", got[1]);
}

/// A context whose GPU runs the `Cm8F32` GEMVs, or `None`. An Apple G13..G16
/// must run them unless a switch turns them off, so that the tests below cannot
/// pass there by doing nothing.
fn cm8_ctx() -> Option<MetalContext> {
    let ctx = ctx();
    let runs = trunk_gemv_reduction(&ctx, true) == GemvReduction::Cm8F32;
    // `g16` is false under `LILY_G16_KERNELS=0`.
    if ctx.g16() && !ctx.matrix_units() && crate::kernels::linear::qg_cm8_enabled() {
        assert!(runs, "an Apple G13..G16 without the Cm8F32 GEMVs");
    }
    if !runs {
        eprintln!("skipping: this GPU does not run the Cm8F32 GEMVs");
    }
    runs.then_some(ctx)
}

/// Random `ty` rows on the GPU that take the `Cm8F32` GEMVs, and on the CPU.
fn cm8_weight(
    ctx: &MetalContext,
    rng: &mut StdRng,
    ty: GgmlType,
    cols: usize,
    rows: usize,
) -> (QWeight, Vec<f32>) {
    let raw = random_blocks(rng, ty, rows * cols);
    let mut w = QWeight::from_bytes(ctx, &raw, ty, cols, rows).unwrap();
    w.reduction = GemvReduction::Cm8F32;
    (w, decode(ty, &raw))
}

/// Bits of `y = w x` for `m` rows of `x`, `cols` apart, by whichever kernel
/// [`gemv_sets`] selects.
fn cm8_gemv_bits(ctx: &MetalContext, w: &QWeight, x: &Tensor, m: usize) -> Vec<u32> {
    let y = Tensor::zeros(ctx, &[m * w.rows], DType::F32).unwrap();
    run(ctx, |p| gemv(ctx, p, w, x, &y, m).unwrap());
    y.to_f32().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// The kernels of [`CM8_MIN_ROWS`] to eight rows.
const CM8_TYPES: [(GgmlType, [&str; 5]); 2] = [
    (
        GgmlType::Q5K,
        [
            "qg_cm8_gemv_q5_k_m4",
            "qg_cm8_gemv_q5_k_m5",
            "qg_cm8_gemv_q5_k_m6",
            "qg_cm8_gemv_q5_k_m7",
            "qg_cm8_gemv_q5_k_m8",
        ],
    ),
    (
        GgmlType::Q6K,
        [
            "qg_cm8_gemv_q6_k_m4",
            "qg_cm8_gemv_q6_k_m5",
            "qg_cm8_gemv_q6_k_m6",
            "qg_cm8_gemv_q6_k_m7",
            "qg_cm8_gemv_q6_k_m8",
        ],
    ),
];

/// Each output is within 1e-4 of the CPU's, relative to the output or, where
/// its terms cancel, to a hundredth of the sum of their magnitudes. `N` = 1,
/// 35 and 131 end in partial tiles, whose spare rows must not be written.
#[test]
fn cm8_gemv_matches_cpu() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1229);
    for (ty, _) in CM8_TYPES {
        for (cols, rows) in
            [(256usize, 1usize), (512, 131), (2048, 35), (2048, 131), (4096, 64)]
        {
            let (w, c) = cm8_weight(&ctx, &mut rng, ty, cols, rows);
            for m in CM8_MIN_ROWS..=8 {
                let (x, tx) = bf16_input(&ctx, &mut rng, m * cols);
                const GUARD: usize = 40;
                let y = Tensor::from_f32(
                    &ctx,
                    &vec![f32::NAN; m * rows + GUARD],
                    &[m * rows + GUARD],
                )
                .unwrap();
                run(&ctx, |p| gemv(&ctx, p, &w, &tx, &y, m).unwrap());
                let got = y.to_f32().unwrap();
                assert!(
                    got[m * rows..].iter().all(|v| v.is_nan()),
                    "{ty:?} {rows}x{cols} m={m} wrote past its output"
                );
                for i in 0..m {
                    let xi = &x[i * cols..(i + 1) * cols];
                    for n in 0..rows {
                        let wn = &c[n * cols..(n + 1) * cols];
                        let want = dot(wn, xi);
                        let size: f32 =
                            wn.iter().zip(xi).map(|(a, b)| (a * b).abs()).sum();
                        let g = got[i * rows + n];
                        assert!(
                            (g - want).abs() <= 1e-4 * want.abs().max(0.01 * size),
                            "{ty:?} {rows}x{cols} m={m} row {i} output {n}: {g} for {want}"
                        );
                    }
                }
            }
        }
    }
}

/// Up to four weights of different heights in one dispatch, into bfloat16 and
/// f32, with rows of `x` and `y` further apart than they are long.
#[cfg(target_os = "linux")]
#[test]
fn cm8_gemv_sets_match_single_dispatches() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1230);
    let (cols, xs, ys) = (512usize, 512 + 8, 140usize);
    let heights = [131usize, 32, 1, 70];
    for (ty, _) in CM8_TYPES {
        let ws = heights.map(|n| cm8_weight(&ctx, &mut rng, ty, cols, n).0);
        for m in [4usize, 6, 8] {
            let (_, tx) = bf16_input(&ctx, &mut rng, m * xs);
            let ys_t: Vec<Tensor> = (0..4)
                .map(|s| {
                    let dt = if s % 2 == 0 { DType::F32 } else { DType::BF16 };
                    Tensor::zeros(&ctx, &[m * ys], dt).unwrap()
                })
                .collect();
            let sets: Vec<(&QWeight, &Tensor)> = ws.iter().zip(&ys_t).collect();
            assert!(cm8_select(&ctx, &sets, &tx, m, xs).is_some());
            assert_eq!(
                gemv_sets_groups_x(&ctx, &tx, &sets, m, xs).unwrap(),
                heights.iter().map(|n| n.div_ceil(32)).sum::<usize>()
            );
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &tx, &sets, m, xs, Some(ys)).unwrap();
            });
            for (s, (w, y)) in sets.iter().enumerate() {
                let got = y.to_f32().unwrap();
                let alone = Tensor::zeros(&ctx, &[m * ys], DType::F32).unwrap();
                run(&ctx, |p| {
                    gemv_sets(&ctx, p, &tx, &[(*w, &alone)], m, xs, Some(ys)).unwrap();
                });
                let alone = alone.to_f32().unwrap();
                for i in 0..m {
                    for n in 0..w.rows {
                        let mut want = alone[i * ys + n];
                        if y.dtype() == DType::BF16 {
                            want = round_bf16(want);
                        }
                        assert_eq!(
                            got[i * ys + n].to_bits(),
                            want.to_bits(),
                            "{ty:?} m={m} set {s} row {i} output {n}"
                        );
                    }
                }
            }
        }
    }
}

/// The two sides of [`CM8_MIN_ROWS`]: from 4 to 8 rows a row has the same bits
/// at every row count, and with 1 to 3 rows a tagged weight computes what an
/// untagged one does.
#[test]
fn cm8_gemv_is_row_count_invariant() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1231);
    for (ty, _) in CM8_TYPES {
        for (cols, rows) in [(512usize, 131usize), (2048, 131), (4096, 64)] {
            let (w, _) = cm8_weight(&ctx, &mut rng, ty, cols, rows);
            let mut standard = w.clone();
            standard.reduction = GemvReduction::Standard;
            let (_, tx) = bf16_input(&ctx, &mut rng, 8 * cols);
            let all = cm8_gemv_bits(&ctx, &w, &tx, 8);
            for m in 1..=8 {
                let got = cm8_gemv_bits(&ctx, &w, &tx, m);
                let want = if m < CM8_MIN_ROWS {
                    cm8_gemv_bits(&ctx, &standard, &tx, m)
                } else {
                    all[..m * rows].to_vec()
                };
                let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                assert_eq!(
                    (got.len(), off),
                    (want.len(), 0),
                    "{ty:?} {rows}x{cols}: m={m}"
                );
            }
        }
    }
}

/// A row has the same bits wherever it stands among the rows of its dispatch:
/// each window of four rows against the same rows of all eight.
#[test]
fn cm8_gemv_is_row_position_invariant() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1232);
    let (cols, rows) = (2048usize, 131usize);
    for (ty, _) in CM8_TYPES {
        let (w, _) = cm8_weight(&ctx, &mut rng, ty, cols, rows);
        let (_, tx) = bf16_input(&ctx, &mut rng, 8 * cols);
        let full = cm8_gemv_bits(&ctx, &w, &tx, 8);
        for i in 0..=8 - CM8_MIN_ROWS {
            let window = tx.view(i * cols, &[CM8_MIN_ROWS * cols]).unwrap();
            let got = cm8_gemv_bits(&ctx, &w, &window, CM8_MIN_ROWS);
            assert_eq!(
                got,
                full[i * rows..(i + CM8_MIN_ROWS) * rows],
                "{ty:?} from {i}"
            );
        }
    }
}

/// Only weights tagged `Cm8F32` take its kernels, for four to eight rows. Fewer
/// or more rows, or a row of `x` off 16 bytes, go back to the `Standard` ones.
#[test]
fn cm8_gemv_is_selected_by_the_weight_and_its_input() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1233);
    let (cols, rows) = (512usize, 40usize);
    for (ty, names) in CM8_TYPES {
        let (w, _) = cm8_weight(&ctx, &mut rng, ty, cols, rows);
        let mut standard = w.clone();
        standard.reduction = GemvReduction::Standard;
        let (_, tx) = bf16_input(&ctx, &mut rng, 16 * cols);
        let y = Tensor::zeros(&ctx, &[16 * rows], DType::F32).unwrap();
        for (i, name) in names.into_iter().enumerate() {
            let m = i + CM8_MIN_ROWS;
            assert_eq!(
                cm8_select(&ctx, &[(&w, &y)], &tx, m, cols),
                Some((name, 32, 64))
            );
            assert_eq!(cm8_select(&ctx, &[(&standard, &y)], &tx, m, cols), None);
            assert_eq!(cm8_select(&ctx, &[(&w, &y)], &tx, m, cols + 4), None);
        }
        for m in [0, 1, 2, 3, 9] {
            assert_eq!(cm8_select(&ctx, &[(&w, &y)], &tx, m, cols), None, "m={m}");
        }

        let off = tx.view(4, &[4 * cols]).unwrap();
        assert_eq!(cm8_select(&ctx, &[(&w, &y)], &off, 4, cols), None);
        assert_eq!(
            cm8_gemv_bits(&ctx, &w, &off, 4),
            cm8_gemv_bits(&ctx, &standard, &off, 4)
        );

        // Summed two ways in one dispatch, a weight would change its bits with
        // the company it is in.
        let y2 = Tensor::zeros(&ctx, &[rows], DType::F32).unwrap();
        let pass = ctx.begin().unwrap();
        let sets = [(&w, &y), (&standard, &y2)];
        let mixed = gemv_sets(&ctx, &pass, &tx, &sets, 1, cols, None);
        assert!(mixed.is_err(), "{ty:?} sets of two reductions");
    }
}

/// A weight must start, and its rows must follow each other, on what the kernels
/// load at once: 16 bytes for `Q5_K`, 2 for `Q6_K`. [`Tensor::view`] makes no view
/// off 4 bytes, so the odd and the 2-byte offsets are checked here only.
#[test]
fn cm8_rows_are_aligned_to_the_loads() {
    for (ty, align) in [(GgmlType::Q5K, 16usize), (GgmlType::Q6K, 2)] {
        let bytes = ty.row_bytes(512).unwrap();
        for by in 0..=32usize {
            let want = by.is_multiple_of(align);
            assert_eq!(cm8_rows_aligned(ty, by, bytes), want, "{ty:?} at {by}");
            assert_eq!(cm8_rows_aligned(ty, 0, bytes + by), want, "{ty:?} rows +{by}");
        }
    }
    let q4_k = GgmlType::Q4K;
    assert!(!cm8_rows_aligned(q4_k, 0, q4_k.row_bytes(512).unwrap()));
}

/// Activations that are not bfloat16 and weights off the alignment of the loads
/// go to the `Standard` kernels, and one such weight takes its whole set along.
#[test]
fn cm8_gemv_refuses_other_dtypes_and_unaligned_weights() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1234);
    let (cols, rows, m) = (512usize, 40usize, CM8_MIN_ROWS);
    let (_, x) = bf16_input(&ctx, &mut rng, m * cols);
    let y = Tensor::zeros(&ctx, &[m * rows], DType::F32).unwrap();
    let takes = |sets: &[&QWeight], x: &Tensor| {
        let sets: Vec<(&QWeight, &Tensor)> = sets.iter().map(|&w| (w, &y)).collect();
        cm8_select(&ctx, &sets, x, m, cols).is_some()
    };
    for (ty, _) in CM8_TYPES {
        let raw = random_blocks(&mut rng, ty, rows * cols);
        // The same rows, `by` bytes into their buffer.
        let at = |by: usize| {
            let bytes = [vec![0u8; by], raw.clone()].concat();
            let all =
                Tensor::from_bytes(&ctx, &bytes, &[bytes.len()], DType::I8).unwrap();
            let t = all.view(by, &[raw.len()]).unwrap();
            let mut w = QWeight::new(t, ty, cols, rows).unwrap();
            w.reduction = GemvReduction::Cm8F32;
            w
        };
        let w = at(0);
        assert!(takes(&[&w], &x));
        for dtype in [DType::F32, DType::F16] {
            let other = Tensor::zeros(&ctx, &[m * cols], dtype).unwrap();
            assert!(!takes(&[&w], &other), "{ty:?} with {dtype:?} activations");
        }

        let mut standard = w.clone();
        standard.reduction = GemvReduction::Standard;
        let standard = cm8_gemv_bits(&ctx, &standard, &x, m);
        let cm8 = cm8_gemv_bits(&ctx, &w, &x, m);
        for by in [4usize, 8, 12, 16] {
            let off = at(by);
            let aligned = ty == GgmlType::Q6K || by == 16;
            assert_eq!(cm8_reads_weight(&off), aligned, "{ty:?} at {by}");
            assert_eq!(takes(&[&off], &x), aligned, "{ty:?} at {by}");
            assert_eq!(takes(&[&w, &off], &x), aligned, "{ty:?} set with one at {by}");
            let want = if aligned { &cm8 } else { &standard };
            assert_eq!(&cm8_gemv_bits(&ctx, &off, &x, m), want, "{ty:?} at {by}");
        }
        for by in [1usize, 2, 8, 16] {
            let mut apart = w.clone();
            apart.row_bytes += by;
            let aligned = by == 16 || (ty == GgmlType::Q6K && by != 1);
            assert_eq!(takes(&[&apart], &x), aligned, "{ty:?} rows +{by}");
        }
    }
}

/// Where [`CM8_MIN_ROWS`] belongs: Qwen4-35B-A3B's `Q5_K` and `Q6_K` trunk shapes
/// under both reductions, interleaved (ABBA) over four weight copies. `Cm8F32`
/// does the work of eight rows at every row count, so its 4-row kernel stands in
/// for the 2 and 3 rows it is not built for.
#[test]
#[ignore = "timing only"]
fn cm8_row_split_timing() {
    let Some(ctx) = cm8_ctx() else { return };
    let mut rng = StdRng::seed_from_u64(1235);
    let repeat = timing_repeat();
    let shapes = [
        ("attn_qkv_gate Q5_K 12288x2048", GgmlType::Q5K, 2048usize, 12288usize),
        ("attn_q Q6_K 8192x2048", GgmlType::Q6K, 2048, 8192),
        ("ssm_out Q6_K 2048x4096", GgmlType::Q6K, 4096, 2048),
    ];
    for (label, ty, cols, rows) in shapes {
        let ws: Vec<[QWeight; 2]> = (0..4)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                let standard = QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap();
                let mut cm8 = standard.clone();
                cm8.reduction = GemvReduction::Cm8F32;
                [standard, cm8]
            })
            .collect();
        let (_, x) = bf16_input(&ctx, &mut rng, 8 * cols);
        let y = Tensor::zeros(&ctx, &[8 * rows], DType::BF16).unwrap();
        for m in 2..=8usize {
            let mut times: [Vec<f64>; 2] = Default::default();
            for round in 0..10usize {
                let first = round % 2;
                for arm in [first, 1 - first, 1 - first, first] {
                    let rows_in = if arm == 1 { m.max(CM8_MIN_ROWS) } else { m };
                    times[arm].push(timed_batch(&ctx, repeat, |p, r| {
                        gemv(&ctx, p, &ws[r % ws.len()][arm], &x, &y, rows_in).unwrap();
                    }));
                }
            }
            let [(_, standard), (_, cm8)] = times.map(min_median);
            println!(
                "CM8_SPLIT {label} m={m} standard_us={:.1} cm8_us={:.1} speedup={:.3}",
                standard * 1e6,
                cm8 * 1e6,
                standard / cm8
            );
        }
    }
}

/// Sessions with drafts take `Cm8F32` on every Apple G13..G16 unless a switch
/// turns it off. Those without drafts and GPUs with matrix units keep `Standard`.
#[test]
fn cm8_reduction_is_for_speculative_sessions() {
    let ctx = ctx();
    assert_eq!(trunk_gemv_reduction(&ctx, false), GemvReduction::Standard);
    // `g16` is false under `LILY_G16_KERNELS=0`.
    let takes =
        ctx.g16() && !ctx.matrix_units() && crate::kernels::linear::qg_cm8_enabled();
    let want = if takes { GemvReduction::Cm8F32 } else { GemvReduction::Standard };
    assert_eq!(trunk_gemv_reduction(&ctx, true), want);
}

#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q8_0_r2_matches_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(4051);
    let expect_rows = |c: &[f32], cols: usize, n_rows: usize, x: &[f32], m: usize| {
        let mut e = Vec::with_capacity(m * n_rows);
        for i in 0..m {
            let xi = &x[i * cols..(i + 1) * cols];
            for n in 0..n_rows {
                e.push(dot(&c[n * cols..(n + 1) * cols], xi));
            }
        }
        e
    };
    let dispatch_q8_r2 = |name: &'static str,
                          tx: &Tensor,
                          sets: &[(&QWeight, &Tensor)],
                          k: usize,
                          _m: usize| {
        let rows_per_tg = 32usize;
        let tg_threads = 128usize;
        let mut groups = 0usize;
        let mut bf_mask = 0usize;
        for (s, &(w, y)) in sets.iter().enumerate() {
            if y.dtype() == DType::BF16 {
                bf_mask |= 1 << s;
            }
            groups += w.rows.div_ceil(rows_per_tg);
        }
        let mut bindings = vec![tx.binding()];
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(w, _)| w.t.binding()));
        }
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(_, y)| y.binding()));
        }
        let row_bytes =
            |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
        let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
        let p_k = u32_bytes(k);
        let p_rb0 = row_bytes(0);
        let p_rb1 = row_bytes(1);
        let p_rb2 = row_bytes(2);
        let p_rb3 = row_bytes(3);
        let p_r0 = rows(0);
        let p_r1 = rows(1);
        let p_r2 = rows(2);
        let p_r3 = rows(3);
        let p_xs = u32_bytes(k);
        let p_ys = u32_bytes(0);
        let p_bf = u32_bytes(bf_mask);
        let p_sp = u32_bytes(1);
        let params: [&[u8]; 13] = [
            &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs,
            &p_ys, &p_bf, &p_sp,
        ];
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &pipeline,
                &bindings,
                &params,
                Grid::Threadgroups {
                    groups: (groups, 1, 1),
                    threadgroup: (tg_threads, 1, 1),
                },
            )
            .unwrap();
        });
    };

    for cols in [1024usize, 2560] {
        let ns = [33usize, 129, 257];
        let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, ns[0] * cols);
        let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, ns[1] * cols);
        let raw2 = random_blocks(&mut rng, GgmlType::Q8_0, ns[2] * cols);
        let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q8_0, cols, ns[0]).unwrap();
        let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q8_0, cols, ns[1]).unwrap();
        let w2 = QWeight::from_bytes(&ctx, &raw2, GgmlType::Q8_0, cols, ns[2]).unwrap();
        let c0 = decode(GgmlType::Q8_0, &raw0);
        let c1 = decode(GgmlType::Q8_0, &raw1);
        let c2 = decode(GgmlType::Q8_0, &raw2);
        let (x_all, tx_all) = bf16_input(&ctx, &mut rng, 8 * cols);
        let mut row0_ref: Option<Vec<u32>> = None;
        let mut row0_routed_ref: Option<Vec<u32>> = None;

        for m in [1usize, 2, 3, 4, 5, 8] {
            let name = match m {
                1 => "qg_g16_gemv_q8_0_r2_m1",
                2 => "qg_g16_gemv_q8_0_r2_m2",
                3 => "qg_g16_gemv_q8_0_r2_m3",
                4 => "qg_g16_gemv_q8_0_r2_m4",
                5 => "qg_g16_gemv_q8_0_r2_m5",
                8 => "qg_g16_gemv_q8_0_r2_m8",
                _ => unreachable!(),
            };
            let x = &x_all[..m * cols];
            let tx = tx_all.view(0, &[m * cols]).unwrap();
            let e0 = expect_rows(&c0, cols, ns[0], x, m);
            let e1 = expect_rows(&c1, cols, ns[1], x, m);
            let e2 = expect_rows(&c2, cols, ns[2], x, m);

            let y_single = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
            dispatch_q8_r2(name, &tx, &[(&w0, &y_single)], cols, m);
            let got_single = y_single.to_f32().unwrap();
            assert_close(&got_single, &e0, 1e-4, 1e-4);

            let bits: Vec<u32> =
                got_single[..ns[0]].iter().map(|v| v.to_bits()).collect();
            match &row0_ref {
                Some(prev) => assert_eq!(&bits, prev, "{name} K={cols} m={m} row0"),
                None => row0_ref = Some(bits),
            }

            let y_routed = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &tx, &[(&w0, &y_routed)], m, cols, None).unwrap();
            });
            let routed_bits: Vec<u32> = y_routed.to_f32().unwrap()[..ns[0]]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            match &row0_routed_ref {
                Some(prev) => {
                    assert_eq!(&routed_bits, prev, "gemv_sets Q8_0 K={cols} m={m} row0")
                }
                None => row0_routed_ref = Some(routed_bits),
            }

            let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
            let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
            let y2 = Tensor::zeros(&ctx, &[m * ns[2]], DType::BF16).unwrap();
            dispatch_q8_r2(name, &tx, &[(&w0, &y0), (&w1, &y1), (&w2, &y2)], cols, m);
            assert_close(&y0.to_f32().unwrap(), &e0, 1e-3, 8e-3);
            assert_close(&y1.to_f32().unwrap(), &e1, 1e-4, 1e-4);
            assert_close(&y2.to_f32().unwrap(), &e2, 1e-3, 8e-3);
        }
    }
}

/// Per-dispatch wall time (s) of `reps` encodings of `f` in one pass.
fn timed_batch(
    ctx: &MetalContext,
    reps: usize,
    f: impl Fn(&ComputePass<'_>, usize),
) -> f64 {
    let pass = ctx.begin().unwrap();
    for r in 0..reps {
        f(&pass, r);
    }
    let t = std::time::Instant::now();
    pass.commit_wait().unwrap();
    t.elapsed().as_secs_f64() / reps as f64
}

fn min_median(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if v.len() % 2 == 1 {
        v[v.len() / 2]
    } else {
        (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0
    };
    (v[0], med)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep the timing probe in shader binding and parameter order."
)]
fn hc_down_dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    hyper: &Tensor,
    norm: &Tensor,
    down: &QWeight,
    inj: &QWeight,
    out_down: &Tensor,
    out_inj: &Tensor,
    inv_rms: &Tensor,
    h: usize,
    g: usize,
    r: usize,
    ni: usize,
    eps: f32,
    w_bias: f32,
) {
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
    pass.dispatch_at(
        &pipeline,
        &[
            hyper.binding(),
            norm.binding(),
            down.t.binding(),
            inj.t.binding(),
            out_down.binding(),
            out_inj.binding(),
            inv_rms.binding(),
        ],
        &[
            &u32_bytes(h),
            &u32_bytes(g),
            &u32_bytes(r),
            &u32_bytes(ni),
            &eps.to_ne_bytes(),
            &w_bias.to_ne_bytes(),
            &u32_bytes(down.row_bytes),
            &u32_bytes(inj.row_bytes),
        ],
        Grid::Threadgroups { groups: (r + ni, 1, 1), threadgroup: (32 * g, 1, 1) },
    )
    .unwrap();
}

/// ABBA (25 rounds, 256 reps/batch, 4 rotating weight copies) interleaved
/// A/B of the Qwen4-35B decode HC down read at the real shape H=2048,
/// G=4, R=256, NI=4: baseline `qg_hc_read_down_q8_0_r1` vs `*_i8`, at
/// m=1 and m=4. Reports min and median per dispatch plus effective GB/s
/// (weight bytes only).
#[test]
#[ignore = "timing only"]
fn hc_qwen4_abba_timing() {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xA77A_2048);
    let (h, g, r, ni) = (2048usize, 4usize, 256usize, 4usize);
    let wide = g * h;
    let (eps, w_bias) = (1e-6f32, 1.0f32);
    let (_, t_norm) = bf16_input(&ctx, &mut rng, wide);
    let copies: Vec<(QWeight, QWeight)> = (0..4)
        .map(|_| {
            let d = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, GgmlType::Q8_0, r * wide),
                GgmlType::Q8_0,
                wide,
                r,
            )
            .unwrap();
            let i = QWeight::from_bytes(
                &ctx,
                &random_blocks(&mut rng, GgmlType::Q8_0, ni * wide),
                GgmlType::Q8_0,
                wide,
                ni,
            )
            .unwrap();
            (d, i)
        })
        .collect();
    let down_bytes = ((r + ni) * copies[0].0.row_bytes) as f64;
    for m in [1usize, 4] {
        let (_, t_hyper) = bf16_input(&ctx, &mut rng, m * wide);
        let t_down = Tensor::zeros(&ctx, &[m * r], DType::BF16).unwrap();
        let t_inj = Tensor::zeros(&ctx, &[m * ni], DType::BF16).unwrap();
        let t_rms = Tensor::zeros(&ctx, &[m * g], DType::F32).unwrap();
        let (down_a, down_b) = match m {
            1 => ("qg_hc_read_down_q8_0_r1", "qg_hc_read_down_q8_0_r1_i8"),
            _ => ("qg_hc_read_down_q8_0_r1_m4", "qg_hc_read_down_q8_0_r1_i8_m4"),
        };
        let mut down_a_t = Vec::new();
        let mut down_b_t = Vec::new();
        for round in 0..25 {
            let order: [&str; 4] = if round % 2 == 0 {
                ["a", "b", "b", "a"]
            } else {
                ["b", "a", "a", "b"]
            };
            for who in order {
                if who == "a" {
                    down_a_t.push(timed_batch(&ctx, 256, |p, ri| {
                        hc_down_dispatch(
                            &ctx,
                            p,
                            down_a,
                            &t_hyper,
                            &t_norm,
                            &copies[ri % copies.len()].0,
                            &copies[ri % copies.len()].1,
                            &t_down,
                            &t_inj,
                            &t_rms,
                            h,
                            g,
                            r,
                            ni,
                            eps,
                            w_bias,
                        )
                    }));
                } else {
                    down_b_t.push(timed_batch(&ctx, 256, |p, ri| {
                        hc_down_dispatch(
                            &ctx,
                            p,
                            down_b,
                            &t_hyper,
                            &t_norm,
                            &copies[ri % copies.len()].0,
                            &copies[ri % copies.len()].1,
                            &t_down,
                            &t_inj,
                            &t_rms,
                            h,
                            g,
                            r,
                            ni,
                            eps,
                            w_bias,
                        )
                    }));
                }
            }
        }
        let (da_min, da_med) = min_median(down_a_t);
        let (db_min, db_med) = min_median(down_b_t);
        println!(
            "HC m={m} down base({down_a}): min {:.1} us med {:.1} us ({:.1} GB/s min) | i8({down_b}): min {:.1} us med {:.1} us ({:.1} GB/s min) speedup_min {:.3}x",
            da_min * 1e6,
            da_med * 1e6,
            down_bytes / da_min / 1e9,
            db_min * 1e6,
            db_med * 1e6,
            down_bytes / db_min / 1e9,
            da_min / db_min,
        );
    }
}

/// CPU parity and strict `m = 1..=8` bitwise row-0 invariance for
/// `qg_g16_gemv_q8_0_r4_i8_m1..m8` (including multi-set mixed BF16/F32 outputs
/// and both 16-byte-aligned `RO_U32x4` and unaligned `U32x2` fallback paths).
#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q8_0_r4_i8_matches_cpu_and_is_row0_invariant() {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5A84_1808);
    let expect_rows = |c: &[f32],
                       cols: usize,
                       n_rows: usize,
                       x: &[f32],
                       x_stride: usize,
                       m: usize| {
        let mut e = Vec::with_capacity(m * n_rows);
        for i in 0..m {
            let xi = &x[i * x_stride..i * x_stride + cols];
            for n in 0..n_rows {
                e.push(dot(&c[n * cols..(n + 1) * cols], xi));
            }
        }
        e
    };
    const NAMES: [&str; GEMV_MAX_ROWS_WIDE] = [
        "qg_g16_gemv_q8_0_r4_i8_m1",
        "qg_g16_gemv_q8_0_r4_i8_m2",
        "qg_g16_gemv_q8_0_r4_i8_m3",
        "qg_g16_gemv_q8_0_r4_i8_m4",
        "qg_g16_gemv_q8_0_r4_i8_m5",
        "qg_g16_gemv_q8_0_r4_i8_m6",
        "qg_g16_gemv_q8_0_r4_i8_m7",
        "qg_g16_gemv_q8_0_r4_i8_m8",
    ];
    let dispatch_r4 = |name: &'static str,
                       tx: &Tensor,
                       sets: &[(&QWeight, &Tensor)],
                       k: usize,
                       x_stride: usize| {
        let mut groups = 0usize;
        let mut bf_mask = 0usize;
        for (s, &(w, y)) in sets.iter().enumerate() {
            if y.dtype() == DType::BF16 {
                bf_mask |= 1 << s;
            }
            groups += w.rows.div_ceil(8);
        }
        let mut bindings = vec![tx.binding()];
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(w, _)| w.t.binding()));
        }
        for s in 0..4 {
            bindings.push(sets.get(s).map_or(tx.binding(), |(_, y)| y.binding()));
        }
        let row_bytes =
            |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.row_bytes));
        let rows = |s: usize| u32_bytes(sets.get(s).map_or(0, |(w, _)| w.rows));
        let p_k = u32_bytes(k);
        let p_rb0 = row_bytes(0);
        let p_rb1 = row_bytes(1);
        let p_rb2 = row_bytes(2);
        let p_rb3 = row_bytes(3);
        let p_r0 = rows(0);
        let p_r1 = rows(1);
        let p_r2 = rows(2);
        let p_r3 = rows(3);
        let p_xs = u32_bytes(x_stride);
        let p_ys = u32_bytes(0);
        let p_bf = u32_bytes(bf_mask);
        let p_sp = u32_bytes(1);
        let params: [&[u8]; 13] = [
            &p_k, &p_rb0, &p_rb1, &p_rb2, &p_rb3, &p_r0, &p_r1, &p_r2, &p_r3, &p_xs,
            &p_ys, &p_bf, &p_sp,
        ];
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
        run(&ctx, |p| {
            p.dispatch_at(
                &pipeline,
                &bindings,
                &params,
                Grid::Threadgroups { groups: (groups, 1, 1), threadgroup: (64, 1, 1) },
            )
            .unwrap();
        });
    };

    for cols in [256usize, 512, 1024] {
        let ns = [17usize, 33, 64];
        let raw0 = random_blocks(&mut rng, GgmlType::Q8_0, ns[0] * cols);
        let raw1 = random_blocks(&mut rng, GgmlType::Q8_0, ns[1] * cols);
        let raw2 = random_blocks(&mut rng, GgmlType::Q8_0, ns[2] * cols);
        let w0 = QWeight::from_bytes(&ctx, &raw0, GgmlType::Q8_0, cols, ns[0]).unwrap();
        let w1 = QWeight::from_bytes(&ctx, &raw1, GgmlType::Q8_0, cols, ns[1]).unwrap();
        let w2 = QWeight::from_bytes(&ctx, &raw2, GgmlType::Q8_0, cols, ns[2]).unwrap();
        let c0 = decode(GgmlType::Q8_0, &raw0);
        let c1 = decode(GgmlType::Q8_0, &raw1);
        let c2 = decode(GgmlType::Q8_0, &raw2);

        // Test both 16B-aligned (x_stride=cols, x_off=0) and 4B-aligned fallback
        // (x_stride=cols+4, x_off=2 elements = 4 bytes).
        for (x_stride, x_off) in [(cols, 0usize), (cols + 4, 2usize)] {
            let (x_pad, tx_pad) =
                bf16_input(&ctx, &mut rng, x_off + GEMV_MAX_ROWS_WIDE * x_stride);
            let x_all = &x_pad[x_off..];
            let tx_all = tx_pad.view(x_off, &[GEMV_MAX_ROWS_WIDE * x_stride]).unwrap();
            let mut row0_ref: Option<Vec<u32>> = None;

            for m in 1..=GEMV_MAX_ROWS_WIDE {
                let x = &x_all[..m * x_stride];
                let tx = tx_all.view(0, &[m * x_stride]).unwrap();
                let e0 = expect_rows(&c0, cols, ns[0], x, x_stride, m);
                let e1 = expect_rows(&c1, cols, ns[1], x, x_stride, m);
                let e2 = expect_rows(&c2, cols, ns[2], x, x_stride, m);

                let y_single = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
                dispatch_r4(NAMES[m - 1], &tx, &[(&w0, &y_single)], cols, x_stride);
                let got_single = y_single.to_f32().unwrap();
                assert_close(&got_single, &e0, 1e-4, 1e-4);

                let bits: Vec<u32> =
                    got_single[..ns[0]].iter().map(|v| v.to_bits()).collect();
                match &row0_ref {
                    Some(prev) => assert_eq!(
                        &bits, prev,
                        "r4_i8 K={cols} stride={x_stride} off={x_off} m={m} row0"
                    ),
                    None => row0_ref = Some(bits),
                }

                // Multi-set mixed BF16/F32 outputs.
                let y0 = Tensor::zeros(&ctx, &[m * ns[0]], DType::BF16).unwrap();
                let y1 = Tensor::zeros(&ctx, &[m * ns[1]], DType::F32).unwrap();
                let y2 = Tensor::zeros(&ctx, &[m * ns[2]], DType::BF16).unwrap();
                dispatch_r4(
                    NAMES[m - 1],
                    &tx,
                    &[(&w0, &y0), (&w1, &y1), (&w2, &y2)],
                    cols,
                    x_stride,
                );
                assert_close(&y0.to_f32().unwrap(), &e0, 1e-3, 8e-3);
                assert_close(&y1.to_f32().unwrap(), &e1, 1e-4, 1e-4);
                assert_close(&y2.to_f32().unwrap(), &e2, 1e-3, 8e-3);

                // Verify routed gemv_sets matches r4_i8 bit-for-bit when cmat is not forced.
                if !cmat_q8_0_auto_allowed(m) {
                    let yr = Tensor::zeros(&ctx, &[m * ns[0]], DType::F32).unwrap();
                    run(&ctx, |p| {
                        gemv_sets(&ctx, p, &tx, &[(&w0, &yr)], m, x_stride, None)
                            .unwrap();
                    });
                    assert_eq!(
                        yr.raw_bytes(),
                        y_single.raw_bytes(),
                        "gemv_sets K={cols} stride={x_stride} off={x_off} m={m} != r4_i8"
                    );
                }
            }
        }
    }
}

/// Check all eight verify widths against the CPU and each row in isolation.
/// At 1025 outputs the dispatch crosses from R4 to the single-output kernel
/// at five rows and exercises the partial final workgroup in both paths.
#[cfg(target_os = "linux")]
#[test]
fn g16_gemv_q8_0_r4_i8_hc_inject_matches_unfused_and_is_row_invariant() {
    let ctx = ctx();
    if !ctx.shader_int8() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x5A84_1809);
    let (h, k, g) = (1025usize, 2080usize, 4usize);
    let raw_w = random_blocks(&mut rng, GgmlType::Q8_0, h * k);
    let w = QWeight::from_bytes(&ctx, &raw_w, GgmlType::Q8_0, k, h).unwrap();
    let w_f32 = decode(GgmlType::Q8_0, &raw_w);
    let (x_vals_all, t_x_all) = bf16_input(&ctx, &mut rng, 8 * k);
    let (inj_vals_all, t_inj_all) = bf16_input(&ctx, &mut rng, 8 * g);
    let (h_vals_all, _) = bf16_input(&ctx, &mut rng, 8 * g * h);

    let mut ref_m1_rows: Vec<Vec<u8>> = Vec::with_capacity(8);
    for r in 0..8usize {
        let x_r = t_x_all.view(r * k, &[1, k]).unwrap();
        let inj_r = t_inj_all.view(r * g, &[1, g]).unwrap();
        let h_r = Tensor::from_f32_as_bf16(
            &ctx,
            &h_vals_all[r * g * h..(r + 1) * g * h],
            &[1, g * h],
        )
        .unwrap();
        run(&ctx, |p| {
            gemv_q8_0_hc_inject(
                &ctx,
                p,
                &x_r,
                &w,
                HcInjectTarget { hyper: &h_r, inj: &inj_r, g },
                1,
            )
            .unwrap();
        });
        ref_m1_rows.push(h_r.raw_bytes().to_vec());
    }

    let inv_g = 1.0f32 / g as f32;
    for m in 1..=8usize {
        let t_x = t_x_all.view(0, &[m, k]).unwrap();
        let t_inj = t_inj_all.view(0, &[m, g]).unwrap();
        let t_hyper_fused =
            Tensor::from_f32_as_bf16(&ctx, &h_vals_all[..m * g * h], &[m, g * h])
                .unwrap();
        run(&ctx, |p| {
            gemv_q8_0_hc_inject(
                &ctx,
                p,
                &t_x,
                &w,
                HcInjectTarget { hyper: &t_hyper_fused, inj: &t_inj, g },
                m,
            )
            .unwrap();
        });
        let fused_bytes = t_hyper_fused.raw_bytes();
        let row_bytes = g * h * 2;
        for (r, want_row) in ref_m1_rows.iter().enumerate().take(m) {
            assert_eq!(
                &fused_bytes[r * row_bytes..(r + 1) * row_bytes],
                want_row.as_slice(),
                "r4_i8_hc_inject m={m} row={r} not bit-exact with m=1"
            );
        }
        if !cmat_q8_0_auto_allowed(m) {
            let t_branch = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
            let t_hyper_ref =
                Tensor::from_f32_as_bf16(&ctx, &h_vals_all[..m * g * h], &[m, g * h])
                    .unwrap();
            run(&ctx, |p| {
                gemv_sets(&ctx, p, &t_x, &[(&w, &t_branch)], m, k, None).unwrap();
                p.memory_barrier().unwrap();
                crate::kernels::hc::hc_inject_bf16(
                    &ctx,
                    p,
                    &t_hyper_ref,
                    &t_branch,
                    &t_inj,
                    h,
                    g,
                )
                .unwrap();
            });
            assert_eq!(
                fused_bytes,
                t_hyper_ref.raw_bytes(),
                "r4_i8_hc_inject m={m} != unfused r4_i8 + hc_inject_bf16"
            );
        }
        let mut cpu_ref = Vec::with_capacity(m * g * h);
        for i in 0..m {
            let xi = &x_vals_all[i * k..(i + 1) * k];
            let y_i: Vec<f32> = (0..h)
                .map(|n| round_bf16(dot(&w_f32[n * k..(n + 1) * k], xi)))
                .collect();
            for s in 0..g {
                let logit = inj_vals_all[i * g + s] * inv_g;
                let weight = 2.0f32 / (1.0f32 + (-logit).exp());
                for n in 0..h {
                    let hval = h_vals_all[(i * g + s) * h + n];
                    cpu_ref.push(round_bf16(hval + y_i[n] * weight));
                }
            }
        }
        assert_close(&t_hyper_fused.to_f32().unwrap(), &cpu_ref, 2e-2, 2e-2);
    }
}

// A 16-lane reduction loses the small term before cancellation. The
// 32-lane GEMV first cancels blocks 0 and 32, then adds block 16.
#[cfg(target_os = "linux")]
#[test]
fn q8_hc_verify_width_preserves_cancellation() {
    let ctx = ctx();
    if !ctx.shader_int8() || !hc_epilogue_enabled() || !g16_kernels_enabled() {
        return;
    }
    let (k, g) = (4096usize, 4usize);
    let small = 2.0_f32.powi(-24);
    let mut row = vec![0.0; k];
    row[0] = 1.0;
    row[512] = small;
    row[1024] = -1.0;
    let mut packed = vec![0u8; k / 32 * 34];
    for b in [0, 16, 32] {
        put_f16(&mut packed, b * 34, 1.0);
        packed[b * 34 + 2] = 1;
    }
    let x = Tensor::from_f32_as_bf16(&ctx, &row.repeat(8), &[8, k]).unwrap();
    let inj = Tensor::zeros(&ctx, &[8, g], DType::BF16).unwrap();
    for n in [1023, 1024, 2048] {
        let w =
            QWeight::from_bytes(&ctx, &packed.repeat(n), GgmlType::Q8_0, k, n).unwrap();
        for m in [1, 4, 5, 8] {
            let hyper = Tensor::zeros(&ctx, &[m, g * n], DType::BF16).unwrap();
            run(&ctx, |p| {
                gemv_q8_0_hc_inject(
                    &ctx,
                    p,
                    &x,
                    &w,
                    HcInjectTarget { hyper: &hyper, inj: &inj, g },
                    m,
                )
                .unwrap();
            });
            assert!(hyper.to_f32().unwrap().iter().all(|&v| v == small), "m={m} n={n}");
        }
    }
}

/// Interleaved (25 rounds, 256 reps/batch, 4 rotating weight copies)
/// A/B of `qg_cmat_q8_0_n16_sk8` vs `*_sk16` vs `*_sk4` at decode shapes
/// (K=2048/2560, N=512..1024), m=1 and m=4.
#[test]
#[ignore = "timing only"]
fn cmat_q8_0_sk8_abba_timing() {
    let ctx = ctx();
    if !ctx.matrix_units() || ctx.max_workgroup_invocations() < 256 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0xC8A7_2048);
    for (k, n) in
        [(2048usize, 512usize), (2048, 768), (2048, 1024), (2560, 512), (2560, 1024)]
    {
        let row_bytes = (k / 32) * 34;
        let bytes = (n * row_bytes) as f64;
        let ws: Vec<QWeight> = (0..4)
            .map(|_| {
                QWeight::from_bytes(
                    &ctx,
                    &random_blocks(&mut rng, GgmlType::Q8_0, n * k),
                    GgmlType::Q8_0,
                    k,
                    n,
                )
                .unwrap()
            })
            .collect();
        let p_k = u32_bytes(k);
        let p_rb = u32_bytes(row_bytes);
        let p_n = u32_bytes(n);
        let p_0 = u32_bytes(0);
        let p_bf = u32_bytes(1);
        for m in [1usize, 4] {
            let (_, x) = bf16_input(&ctx, &mut rng, m * k);
            let y = Tensor::zeros(&ctx, &[m * n], DType::BF16).unwrap();
            let p_m = u32_bytes(m);
            let params: [&[u8]; 10] =
                [&p_k, &p_m, &p_rb, &p_n, &p_0, &p_0, &p_0, &p_k, &p_0, &p_bf];
            let groups = n.div_ceil(16);
            let dispatch = |ctx: &MetalContext,
                            pass: &ComputePass<'_>,
                            name: &'static str,
                            tg: usize,
                            ri: usize| {
                let pipe = ctx.pipeline(name, SOURCE, MslVersion::V3_1).unwrap();
                let bindings = [
                    x.binding(),
                    ws[ri % ws.len()].t.binding(),
                    x.binding(),
                    x.binding(),
                    x.binding(),
                    y.binding(),
                    x.binding(),
                    x.binding(),
                    x.binding(),
                ];
                pass.dispatch_at(
                    &pipe,
                    &bindings,
                    &params,
                    Grid::Threadgroups {
                        groups: (groups, 1, 1),
                        threadgroup: (tg, 1, 1),
                    },
                )
                .unwrap();
            };
            let variants: [(&str, usize); 3] = [
                ("qg_cmat_q8_0_n16_sk8", 256),
                ("qg_cmat_q8_0_n16_sk16", 512),
                ("qg_cmat_q8_0_n16_sk4", 128),
            ];
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
            for round in 0..25 {
                // Rotate starting variant each round (interleaved A/B).
                for off in 0..variants.len() {
                    let vi = (off + round) % variants.len();
                    let (name, tg) = variants[vi];
                    times[vi].push(timed_batch(&ctx, 256, |p, ri| {
                        dispatch(&ctx, p, name, tg, ri)
                    }));
                }
            }
            for (vi, (name, _tg)) in variants.iter().enumerate() {
                let (mn, med) = min_median(times[vi].clone());
                println!(
                    "CMAT K={k} N={n} m={m} {name}: min {:.1} us med {:.1} us ({:.1} GB/s min)",
                    mn * 1e6,
                    med * 1e6,
                    bytes / mn / 1e9,
                );
            }
        }
    }
}

/// Shared GGUF Q4_K / Q8_0 decode micro-benchmark for `hillclimb.py` covering
/// real Qwen3.5-4B Q4_K (`H=2560`, `m=1` and `m=6` for `d=5`) and Q8_0 shapes
/// across `LILY_QG_Q4K_MODE`, `LILY_QG_Q4K_SG`, `LILY_QG_Q8_R`, and
/// `LILY_QG_Q8_SG`.
#[test]
#[ignore = "timing only"]
fn qwen_gguf_decode_hillclimb_timing() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(0x9600_7100);
    let iters: usize = std::env::var("LILY_HILLCLIMB_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);

    let cases: [(&str, GgmlType, usize, usize, usize); 8] = [
        ("q35_q4k_in_10240x2560_m1", GgmlType::Q4K, 2560, 10240, 1),
        ("q35_q4k_mlp_up_9216x2560_m1", GgmlType::Q4K, 2560, 9216, 1),
        ("q35_q4k_mlp_dn_2560x9216_m1", GgmlType::Q4K, 9216, 2560, 1),
        ("q35_q4k_mlp_up_9216x2560_m6", GgmlType::Q4K, 2560, 9216, 6),
        ("q35_q4k_mlp_dn_2560x9216_m6", GgmlType::Q4K, 9216, 2560, 6),
        ("q8_dense_10240x2560_m1", GgmlType::Q8_0, 2560, 10240, 1),
        ("q8_dense_2560x6144_m1", GgmlType::Q8_0, 6144, 2560, 1),
        ("q8_dense_10240x2560_m6", GgmlType::Q8_0, 2560, 10240, 6),
    ];

    let mut q4k_us = 0.0f64;
    let mut q4k_bytes = 0.0f64;
    let mut q8_us = 0.0f64;
    let mut q8_bytes = 0.0f64;

    for (label, ty, cols, rows, m) in cases {
        let copies = 4usize;
        let ws: Vec<QWeight> = (0..copies)
            .map(|_| {
                let raw = random_blocks(&mut rng, ty, rows * cols);
                QWeight::from_bytes(&ctx, &raw, ty, cols, rows).unwrap()
            })
            .collect();
        let (_, x) = bf16_input(&ctx, &mut rng, m * cols);
        let y = Tensor::zeros(&ctx, &[m * rows], DType::BF16).unwrap();

        let mut best_us = f64::INFINITY;
        for _ in 0..3 {
            let pass = ctx.begin_concurrent().unwrap();
            for i in 0..iters {
                gemv(&ctx, &pass, &ws[i % copies], &x, &y, m).unwrap();
                pass.level_barrier(&[&y]).unwrap();
            }
            let t0 = std::time::Instant::now();
            let done = pass.commit().unwrap().wait_retain().unwrap();
            let secs = done
                .timing()
                .ok()
                .map(|t| t.gpu_end_secs - t.gpu_start_secs)
                .filter(|&s| s > 0.0)
                .unwrap_or_else(|| t0.elapsed().as_secs_f64());
            best_us = best_us.min(secs * 1e6 / iters as f64);
        }
        let bytes = (ws[0].row_bytes * rows) as f64;
        let gbps = bytes / (best_us * 1e3);
        eprintln!("HILLCLIMB_METRIC name={label} us={best_us:.3} gbps={gbps:.2}");
        if ty == GgmlType::Q4K {
            q4k_us += best_us;
            q4k_bytes += bytes;
        } else {
            q8_us += best_us;
            q8_bytes += bytes;
        }
    }
    eprintln!(
        "HILLCLIMB_METRIC name=q4k_total us={q4k_us:.3} gbps={:.2}",
        q4k_bytes / (q4k_us * 1e3)
    );
    eprintln!(
        "HILLCLIMB_METRIC name=q8_total us={q8_us:.3} gbps={:.2}",
        q8_bytes / (q8_us * 1e3)
    );
    let total_us = q4k_us + q8_us;
    eprintln!(
        "HILLCLIMB_METRIC name=total us={total_us:.3} gbps={:.2}",
        (q4k_bytes + q8_bytes) / (total_us * 1e3)
    );
}

/// Small shapes make all six up decoders cheap to compare with the CPU,
/// including both tile sizes and K-block formats absent from the model.
#[test]
fn relu2_route_edges_match_cpu() {
    use GgmlType::{Bf16, Iq4Nl, Q4K, Q5K, Q6K, Q8_0};

    let ctx = ctx();
    if !ctx.matrix_units() {
        eprintln!("no matrix units: checking per-slot ReLU² only");
    }
    for ty in [Q8_0, Iq4Nl, Bf16, Q4K, Q5K, Q6K] {
        assert!(moe_up_relu2_supports(ty));
        assert!(moe_grouped_relu2_supports(ty, Q8_0));
        check_relu2_edge(&ctx, ty, Q8_0, 1, 256, 64, false, false);
        if ctx.matrix_units() {
            // One slot and two experts: the 48-pairs-per-expert switch
            // falls exactly between 95 and 96 rows.
            for m in [2, 15, 95, 96] {
                check_relu2_edge(&ctx, ty, Q8_0, m, 256, 64, true, false);
            }
        }
    }
    assert!(!moe_up_relu2_supports(GgmlType::F32));
    assert!(!moe_grouped_relu2_supports(Q8_0, GgmlType::F32));
    for (h, ff) in [(32, 64), (64, 32), (64, 96), (96, 64), (64, 64)] {
        check_relu2_edge(&ctx, Q8_0, Q8_0, 2, h, ff, false, false);
    }
    if ctx.matrix_units() {
        check_relu2_edge(&ctx, Q8_0, Q8_0, 2, 64, 64, true, false);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn relu2_route_edges_int8_match_cpu() {
    use GgmlType::{Bf16, Iq4Nl, Iq4Xs, Q4K, Q5K, Q6K, Q8_0};

    let ctx = ctx();
    assert!(!moe_grouped_relu2_i8_supports(Bf16, Q8_0));
    assert!(!moe_grouped_relu2_i8_supports(Q8_0, Bf16));
    if !ctx.matrix16_int8() {
        eprintln!("no INT8 matrix units: skipping ReLU² INT8");
        return;
    }
    for up in [Q8_0, Iq4Nl] {
        for down in [Q8_0, Iq4Nl, Q4K, Q5K, Q6K, Iq4Xs] {
            assert!(moe_grouped_relu2_i8_supports(up, down));
            let ff = down.block_values().max(64);
            check_relu2_edge(&ctx, up, down, 16, 256, ff, true, true);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_relu2_edge(
    ctx: &MetalContext,
    ut: GgmlType,
    dt: GgmlType,
    m: usize,
    h: usize,
    ff: usize,
    grouped: bool,
    int8: bool,
) {
    let mut rng = StdRng::seed_from_u64(425);
    let experts = 2;
    let u = random_blocks(&mut rng, ut, experts * ff * h);
    let d = random_blocks(&mut rng, dt, experts * h * ff);
    let up = QWeight::from_bytes(ctx, &u, ut, h, experts * ff).unwrap();
    let down = QWeight::from_bytes(ctx, &d, dt, ff, experts * h).unwrap();
    let (x, tx) = bf16_input(ctx, &mut rng, m * h);
    // Skew routing so the larger tile actually writes beyond row 64.
    let sel: Vec<_> = (0..m).map(|i| u32::from(i % 5 == 0)).collect();
    let ids =
        Tensor::from_bytes(ctx, bytemuck::cast_slice(&sel), &[m], DType::U32).unwrap();
    let scores = vec![0.75; m];
    let ts = Tensor::from_f32(ctx, &scores, &[m]).unwrap();
    let (shared, tsh) = bf16_input(ctx, &mut rng, m * h);
    let gate = Tensor::from_f32(ctx, &vec![20.0; m], &[m]).unwrap();
    let add = SharedAdd { out: &tsh, gate: &gate };
    let sc = MoeGroupScratch::new(ctx, m, experts, ff, h).unwrap();
    let out = Tensor::zeros(ctx, &[m * h], DType::BF16).unwrap();
    #[cfg(target_os = "linux")]
    let scratch = int8.then(|| {
        let n = moe_grouped_i8_x_bytes_for(m, h, ut).unwrap();
        Tensor::zeros(ctx, &[n], DType::I8).unwrap()
    });
    run(ctx, |p| {
        #[cfg(target_os = "linux")]
        if let Some(buf) = &scratch {
            return moe_grouped_relu2_i8(
                ctx, p, &up, &down, ff, h, &tx, &ids, &ts, add, &out, &sc, buf, m, 1,
                experts,
            )
            .unwrap();
        }
        if grouped {
            let (_, _, r128) = validate_moe_grouped_routed(
                &up, &up, &down, ff, h, &tx, &ids, &sc, None, m, 1, experts, false,
            )
            .unwrap();
            assert_eq!(r128, m >= 96);
            moe_grouped_relu2(
                ctx, p, &up, &down, ff, h, &tx, &ids, &ts, add, &out, &sc, m, 1,
                experts,
            )
            .unwrap();
        } else {
            moe_up_relu2(ctx, p, &up, ff, &tx, &ids, &sc.act, m, 1).unwrap();
            p.memory_barrier().unwrap();
            moe_down(ctx, p, &down, ff, h, &sc.act, &ids, &ts, Some(add), &out, m, 1)
                .unwrap();
        }
    });
    let weights = |ty, raw: &[u8]| {
        let w = decode(ty, raw);
        if grouped && !int8 { crate::cpu_ref::round_bf16(&w) } else { w }
    };
    let (act, expected) = crate::cpu_ref::relu2_experts(
        &x,
        &weights(ut, &u),
        &weights(dt, &d),
        &sel,
        &scores,
        &shared,
        (h, ff, 1),
        int8,
    );
    let check = |label, got: Vec<f32>, want: &[f32]| {
        let err = rms_rel(&got, want);
        assert!(
            err <= 0.01,
            "{label} {ut:?}/{dt:?} m={m} h={h} ff={ff} grouped={grouped} int8={int8}: relative RMS {err}"
        );
    };
    if !int8 {
        check("activation", sc.act.to_f32().unwrap(), &act);
    }
    check("output", out.to_f32().unwrap(), &expected);
}

/// Nemotron-H's ungated experts: `moe_up_relu2` is the CPU's relu(bf16(up
/// row · x))² per slot, and `moe_down` sums it with a unit-gated shared
/// output at hidden 2688 / FF 1856 (neither a multiple of 512).
#[test]
fn ungated_relu2_experts_match_cpu() {
    let ctx = ctx();
    let mut rng = StdRng::seed_from_u64(2688);
    let (h, ff, experts) = (2688usize, 1856usize, 4usize);
    for ty in [GgmlType::Q8_0, GgmlType::Iq4Nl, GgmlType::Bf16] {
        let raw_u = random_blocks(&mut rng, ty, experts * ff * h);
        let raw_d = random_blocks(&mut rng, ty, experts * h * ff);
        let wu = QWeight::from_bytes(&ctx, &raw_u, ty, h, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, ty, ff, experts * h).unwrap();
        let (cu, cd) = (decode(ty, &raw_u), decode(ty, &raw_d));
        for (m, used) in [(1usize, 3usize), (5, 2)] {
            let (x, tx) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> =
                (0..m * used).map(|_| rng.gen_range(0..experts as u32)).collect();
            let scores: Vec<f32> =
                (0..m * used).map(|_| rng.gen_range(0.0..0.5)).collect();
            let (so, tso) = bf16_input(&ctx, &mut rng, m * h);
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[sel.len()],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
            let open = Tensor::from_f32(&ctx, &vec![20.0f32; m], &[m]).unwrap();
            let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
            let out = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            run(&ctx, |p| {
                moe_up_relu2(&ctx, p, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
                p.memory_barrier().unwrap();
                let shared = Some(SharedAdd { out: &tso, gate: &open });
                moe_down(&ctx, p, &wd, ff, h, &act, &tsel, &tsc, shared, &out, m, used)
                    .unwrap();
            });
            let gact = act.to_f32().unwrap();
            let mut eact = vec![0f32; m * used * ff];
            for slot in 0..m * used {
                let (i, e) = (slot / used, sel[slot] as usize);
                for r in 0..ff {
                    let row = (e * ff + r) * h;
                    let u = round_bf16(dot(&cu[row..row + h], &x[i * h..(i + 1) * h]))
                        .max(0.0);
                    eact[slot * ff + r] = round_bf16(u * u);
                }
            }
            assert_close(&gact, &eact, 2e-3, 1.6e-2);
            let gout = out.to_f32().unwrap();
            for i in 0..m {
                for r in 0..h {
                    let mut c = so[i * h + r];
                    let mut slack = 0f32;
                    for s in 0..used {
                        let slot = i * used + s;
                        let row = (sel[slot] as usize * h + r) * ff;
                        let v =
                            dot(&cd[row..row + ff], &gact[slot * ff..(slot + 1) * ff]);
                        c += scores[slot] * round_bf16(v);
                        slack += scores[slot] * v.abs() / 128.0;
                    }
                    let (g, e) = (gout[i * h + r], round_bf16(c));
                    assert!(
                        (g - e).abs() <= 2e-3 + 1.6e-2 * e.abs() + slack,
                        "{ty:?} m {m} out[{i}][{r}]: {g} vs {e}"
                    );
                }
            }
        }
    }
}

/// Nemotron-H's ungated experts grouped by expert on the matrix units
/// (`moe_grouped_relu2`, the prefill path): the activations are the CPU's
/// relu(up · x)² over the weights rounded to bfloat (the GEMM's operands),
/// and the combined output agrees with the per-slot kernels
/// (`moe_up_relu2` + `moe_down`) up to that rounding. Hidden 2688 / FF 1856
/// (29 tiles of 64, not a multiple of 128), m from a handful of rows to past
/// the 128-row tile switch.
#[test]
fn grouped_ungated_relu2_experts_match_cpu_and_per_slot() {
    let ctx = ctx();
    if !ctx.matrix_units() {
        eprintln!("no matrix units: grouped ungated experts not run");
        return;
    }
    let mut rng = StdRng::seed_from_u64(1856);
    let (h, ff, experts, used) = (2688usize, 1856usize, 8usize, 6usize);
    for ty in [GgmlType::Iq4Nl, GgmlType::Q8_0, GgmlType::Bf16] {
        let raw_u = random_blocks(&mut rng, ty, experts * ff * h);
        let raw_d = random_blocks(&mut rng, ty, experts * h * ff);
        let wu = QWeight::from_bytes(&ctx, &raw_u, ty, h, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, ty, ff, experts * h).unwrap();
        let cu: Vec<f32> = decode(ty, &raw_u).into_iter().map(round_bf16).collect();
        for m in [3usize, 41, 300] {
            let (x, tx) = bf16_input(&ctx, &mut rng, m * h);
            // Distinct experts per row, as the router picks them.
            let sel: Vec<u32> = (0..m)
                .flat_map(|_| {
                    let mut e: Vec<u32> = (0..experts as u32).collect();
                    for i in 0..used {
                        let j = rng.gen_range(i..experts);
                        e.swap(i, j);
                    }
                    e.truncate(used);
                    e
                })
                .collect();
            let scores: Vec<f32> =
                (0..m * used).map(|_| rng.gen_range(0.0..0.5)).collect();
            let (_, tso) = bf16_input(&ctx, &mut rng, m * h);
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[sel.len()],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
            let open = Tensor::from_f32(&ctx, &vec![20.0f32; m], &[m]).unwrap();
            let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
            let want = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let got = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, m * used, experts, ff, h).unwrap();
            run(&ctx, |p| {
                moe_up_relu2(&ctx, p, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
                p.memory_barrier().unwrap();
                let shared = Some(SharedAdd { out: &tso, gate: &open });
                moe_down(
                    &ctx, p, &wd, ff, h, &act, &tsel, &tsc, shared, &want, m, used,
                )
                .unwrap();
                moe_grouped_relu2(
                    &ctx,
                    p,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tso, gate: &open },
                    &got,
                    &sc,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            let gact = sc.act.to_f32().unwrap();
            let gact = &gact[..m * used * ff];
            // Compared in u = sqrt(act) space: the matrix units' sums of
            // 2688 products land within 0.4% of the dot products' RMS of the
            // CPU's (measured worst 0.21% for Q8_0, RMS 0.13%), plus the
            // bfloat roundings of u and of its square (2^-8 relative each).
            let mut eu = vec![0f32; m * used * ff];
            for slot in 0..m * used {
                let (i, e) = (slot / used, sel[slot] as usize);
                for r in 0..ff {
                    let row = (e * ff + r) * h;
                    eu[slot * ff + r] = dot(&cu[row..row + h], &x[i * h..(i + 1) * h]);
                }
            }
            let u_rms = (eu.iter().map(|u| f64::from(*u).powi(2)).sum::<f64>()
                / eu.len() as f64)
                .sqrt();
            let mut sq = 0f64;
            for (j, (&g, &u)) in gact.iter().zip(&eu).enumerate() {
                let (gu, wu) = (g.sqrt(), u.max(0.0));
                let tol = 4e-3 * u_rms as f32 + wu / 64.0;
                assert!(
                    (gu - wu).abs() <= tol,
                    "{ty:?} m {m} act {j}: sqrt {gu} vs relu(u) {wu} (tol {tol})"
                );
                sq += f64::from(gu - wu).powi(2);
            }
            let act_rms = (sq / eu.len() as f64).sqrt();
            eprintln!(
                "{ty:?} m {m}: act rms diff (u space) {act_rms:.3e} of u rms {u_rms:.3e}"
            );
            assert!(act_rms <= 2e-3 * u_rms, "{ty:?} m {m}: act rms diff {act_rms}");
            let (w, g) = (want.to_f32().unwrap(), got.to_f32().unwrap());
            let rms =
                (w.iter().zip(&g).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
                    / w.len() as f64)
                    .sqrt();
            let out_rms = (w.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / w.len() as f64)
                .sqrt();
            eprintln!("{ty:?} m {m}: rms diff {rms:.3e} of rms {out_rms:.3e}");
            // Same budget as `grouped_experts_match_the_gathers`: the down
            // GEMM's bfloat weights and other summation order.
            assert_close(&g, &w, 0.06 * out_rms as f32, 1.0 / 128.0);
            assert!(rms <= 0.01 * out_rms, "{ty:?} m {m}: rms diff {rms} of {out_rms}");
        }
    }
}

/// The INT8 form of the grouped ungated experts (`moe_grouped_relu2_i8`,
/// M5 prefill) agrees with the per-slot kernels (checked against the CPU in
/// `ungated_relu2_experts_match_cpu`) up to its activations' rounding to
/// int8 codes per 32 values, at hidden 2688 / FF 1856, for IQ4_NL and Q8_0
/// experts and a mixed pair, from one tile to many.
#[cfg(target_os = "linux")]
#[test]
fn grouped_ungated_relu2_i8_experts_match_per_slot() {
    let ctx = ctx();
    if !ctx.matrix16_int8() {
        eprintln!("no INT8 matrix units: grouped INT8 ungated experts not run");
        return;
    }
    let mut rng = StdRng::seed_from_u64(2026);
    let (h, ff, experts, used) = (2688usize, 1856usize, 8usize, 6usize);
    for (ut, dt) in [
        (GgmlType::Iq4Nl, GgmlType::Iq4Nl),
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q8_0, GgmlType::Iq4Nl),
    ] {
        let raw_u = random_blocks(&mut rng, ut, experts * ff * h);
        let raw_d = random_blocks(&mut rng, dt, experts * h * ff);
        let wu = QWeight::from_bytes(&ctx, &raw_u, ut, h, experts * ff).unwrap();
        let wd = QWeight::from_bytes(&ctx, &raw_d, dt, ff, experts * h).unwrap();
        for m in [16usize, 41, 300] {
            let (_, tx) = bf16_input(&ctx, &mut rng, m * h);
            let sel: Vec<u32> = (0..m)
                .flat_map(|_| {
                    let mut e: Vec<u32> = (0..experts as u32).collect();
                    for i in 0..used {
                        let j = rng.gen_range(i..experts);
                        e.swap(i, j);
                    }
                    e.truncate(used);
                    e
                })
                .collect();
            let scores: Vec<f32> =
                (0..m * used).map(|_| rng.gen_range(0.0..0.5)).collect();
            let (_, tso) = bf16_input(&ctx, &mut rng, m * h);
            let tsel = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&sel),
                &[sel.len()],
                DType::U32,
            )
            .unwrap();
            let tsc = Tensor::from_f32(&ctx, &scores, &[scores.len()]).unwrap();
            let open = Tensor::from_f32(&ctx, &vec![20.0f32; m], &[m]).unwrap();
            let act = Tensor::zeros(&ctx, &[m * used * ff], DType::BF16).unwrap();
            let want = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let got = Tensor::zeros(&ctx, &[m * h], DType::BF16).unwrap();
            let sc = MoeGroupScratch::new(&ctx, m * used, experts, ff, h).unwrap();
            let x_bytes = moe_grouped_i8_x_bytes_for(m, h, ut).unwrap();
            let x_i8 = Tensor::zeros(&ctx, &[x_bytes.div_ceil(4)], DType::U32).unwrap();
            run(&ctx, |p| {
                moe_up_relu2(&ctx, p, &wu, ff, &tx, &tsel, &act, m, used).unwrap();
                p.memory_barrier().unwrap();
                let shared = Some(SharedAdd { out: &tso, gate: &open });
                moe_down(
                    &ctx, p, &wd, ff, h, &act, &tsel, &tsc, shared, &want, m, used,
                )
                .unwrap();
                moe_grouped_relu2_i8(
                    &ctx,
                    p,
                    &wu,
                    &wd,
                    ff,
                    h,
                    &tx,
                    &tsel,
                    &tsc,
                    SharedAdd { out: &tso, gate: &open },
                    &got,
                    &sc,
                    &x_i8,
                    m,
                    used,
                    experts,
                )
                .unwrap();
            });
            let (w, g) = (want.to_f32().unwrap(), got.to_f32().unwrap());
            let rms =
                (w.iter().zip(&g).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>()
                    / w.len() as f64)
                    .sqrt();
            let out_rms = (w.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>()
                / w.len() as f64)
                .sqrt();
            let worst =
                w.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!(
                "{ut:?}/{dt:?} m {m}: rms diff {rms:.3e} of rms {out_rms:.3e}, worst {worst:.3e}"
            );
            assert_close(&g, &w, 0.06 * out_rms as f32, 1.0 / 128.0);
            assert!(
                rms <= 0.01 * out_rms,
                "{ut:?}/{dt:?} m {m}: rms diff {rms} of {out_rms}"
            );
        }
    }
}
